"""Temporal analytics over the knowledge graph: technique drift and trending.

Two questions an analyst asks of an intel feed that a static graph can't
answer: *what's surging right now* (techniques whose mention rate is rising)
and *is the feed itself drifting* (are we ingesting a different threat mix
than last week — model-monitoring for the CTI side, mirroring the IDS
benign-drift detector). Both are computed from report publish/ingest times
with no extra storage.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from sentinel.db.models import AttackTechnique, ReportTechnique, ThreatReport

# Smoothing strength for the mention-rate ratio, chosen to sit in the same range as the
# weekly counts themselves (single digits). See `trending_techniques` for what k=1 did.
_PRIOR_STRENGTH = 3.0

# Mentions in the recent window below which a technique is noise, not a trend. On the shipped
# corpus 68 of 91 first-appearances were mentioned exactly once, and at k=1 each of those
# outranked most techniques with real history — a board built from single mentions.
_MIN_RECENT_MENTIONS = 3


@dataclass(frozen=True)
class TrendingTechnique:
    technique_id: str
    name: str | None
    recent_count: int
    prior_count: int
    lift: float  # recent rate / prior rate, smoothed by _PRIOR_STRENGTH


def _naive(ts: datetime) -> datetime:
    # SQLite drops tzinfo on round-trip while Postgres keeps it; normalize so
    # window comparisons never mix naive and aware datetimes.
    return ts.replace(tzinfo=None) if ts.tzinfo is not None else ts


def _report_times(session: Session) -> dict[str, datetime]:
    # Key off publication time, not when we happened to ingest: a bulk one-shot
    # ingest stamps every row with ~the same ingested_at (no temporal spread),
    # whereas `published` reflects the real timeline the analytics describe.
    # Fall back to ingested_at when a feed omits a publish date.
    rows = session.execute(
        select(ThreatReport.report_id, ThreatReport.published, ThreatReport.ingested_at)
    )
    return {report_id: _naive(published or ingested) for report_id, published, ingested in rows}


def trending_techniques(
    session: Session,
    now: datetime | None = None,
    window_days: int = 7,
    top_k: int = 15,
) -> list[TrendingTechnique]:
    """Techniques whose mention rate in the last `window_days` exceeds the prior window.

    Lift = (recent + k) / (prior + k), so a technique appearing 8x this week and 0x before
    outranks one steady at 6/6, without a two-mention novelty outranking a real surge.

    `k` is not 1. Add-one smoothing was the obvious choice and it silently broke the panel:
    weekly mention counts here top out around 8, so at k=1 a technique with `prior=0` scores
    `recent+1` while anything with history is divided down toward 1. Measured on the shipped
    corpus, **all fifteen** rows had `prior=0` — a technique mentioned twice (lift 3.0) beat
    one that went 2 -> 5 (lift 2.0), and 68 single-mention techniques outscored almost every
    technique with real history. So the column headed "vs last" was structurally always zero,
    and the ranking rewarded obscurity.

    Two changes: a prior strength comparable to the counts themselves, and a floor on recent
    mentions so one-off tags cannot be a trend at all. First appearances still dominate this
    corpus afterwards, because it genuinely contains far more of them than of established
    techniques — that is a fact about the feed, and `prior_count` now reports it honestly
    instead of being hidden behind a lift multiplier the ranking guaranteed.
    """
    times = _report_times(session)
    now = _naive(now) if now else max(times.values(), default=datetime.now())
    recent_cut = now - timedelta(days=window_days)
    prior_cut = now - timedelta(days=2 * window_days)

    recent: dict[str, int] = {}
    prior: dict[str, int] = {}
    edges = session.execute(select(ReportTechnique.report_id, ReportTechnique.technique_id))
    for report_id, technique_id in edges:
        ts = times.get(report_id)
        if ts is None:
            continue
        if ts >= recent_cut:
            recent[technique_id] = recent.get(technique_id, 0) + 1
        elif ts >= prior_cut:
            prior[technique_id] = prior.get(technique_id, 0) + 1

    names = {
        tid: name
        for tid, name in session.execute(select(AttackTechnique.technique_id, AttackTechnique.name))
    }
    trending = [
        TrendingTechnique(
            technique_id=technique_id,
            name=names.get(technique_id),
            recent_count=recent.get(technique_id, 0),
            prior_count=prior.get(technique_id, 0),
            lift=(recent.get(technique_id, 0) + _PRIOR_STRENGTH)
            / (prior.get(technique_id, 0) + _PRIOR_STRENGTH),
        )
        for technique_id in set(recent) | set(prior)
        if recent.get(technique_id, 0) >= _MIN_RECENT_MENTIONS
    ]
    trending.sort(key=lambda t: (t.lift, t.recent_count), reverse=True)
    return trending[:top_k]


@dataclass(frozen=True)
class DriftReport:
    population_stability_index: float
    verdict: str  # "stable" | "moderate" | "significant"
    top_shifts: list[tuple[str, float]]  # (source, recent_share - prior_share)


def _smoothed_shares(
    recent: dict[str, float], prior: dict[str, float], alpha: float = 0.5
) -> tuple[dict[str, float], dict[str, float]]:
    """Additive (Jeffreys) smoothing of two count distributions over their union.

    PSI's term ``(r - p)·ln(r/p)`` blows up when a source appears in one window
    but is absent in the other: its share → 0, the log → ∞, and a single new or
    departed feed can push the index into the double digits. Real CTI feeds add
    and drop sources constantly, so we smooth counts by ``alpha`` over the shared
    key set before normalizing — an unseen source gets a small share proportional
    to the data instead of an arbitrary 1e-6 floor that inflates PSI without bound.
    """
    keys = set(recent) | set(prior)
    if not keys:
        return {}, {}
    recent_total = sum(recent.values()) + alpha * len(keys)
    prior_total = sum(prior.values()) + alpha * len(keys)
    recent_share = {k: (recent.get(k, 0.0) + alpha) / recent_total for k in keys}
    prior_share = {k: (prior.get(k, 0.0) + alpha) / prior_total for k in keys}
    return recent_share, prior_share


def _psi(recent: dict[str, float], prior: dict[str, float]) -> float:
    """Population Stability Index over two (smoothed) categorical distributions."""
    total = 0.0
    for key in set(recent) | set(prior):
        r = recent.get(key, 0.0)
        p = prior.get(key, 0.0)
        if r > 0.0 and p > 0.0:
            total += (r - p) * math.log(r / p)
    return total


def feed_drift(
    session: Session,
    now: datetime | None = None,
    window_days: int = 7,
) -> DriftReport:
    """PSI of the report-source mix, recent window vs the prior window.

    PSI is the standard model-monitoring drift score: < 0.1 stable, 0.1-0.25
    moderate, > 0.25 significant. Applied here to the *source* distribution,
    it flags when the feed composition shifts (a source goes quiet, a new one
    floods) — the CTI analogue of the IDS benign-traffic drift the conformal
    controller handles.
    """
    times = _report_times(session)
    now = _naive(now) if now else max(times.values(), default=datetime.now())
    recent_cut = now - timedelta(days=window_days)
    prior_cut = now - timedelta(days=2 * window_days)

    rows = session.execute(select(ThreatReport.report_id, ThreatReport.source))
    recent_counts: dict[str, float] = {}
    prior_counts: dict[str, float] = {}
    for report_id, source in rows:
        ts = times.get(report_id)
        if ts is None:
            continue
        if ts >= recent_cut:
            recent_counts[source] = recent_counts.get(source, 0.0) + 1
        elif ts >= prior_cut:
            prior_counts[source] = prior_counts.get(source, 0.0) + 1

    recent_share, prior_share = _smoothed_shares(recent_counts, prior_counts)
    psi = _psi(recent_share, prior_share)
    verdict = "stable" if psi < 0.1 else "moderate" if psi < 0.25 else "significant"
    shifts = sorted(
        (
            (s, recent_share.get(s, 0.0) - prior_share.get(s, 0.0))
            for s in set(recent_share) | set(prior_share)
        ),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )
    return DriftReport(population_stability_index=psi, verdict=verdict, top_shifts=shifts[:5])


def briefing_lines(
    trending: Sequence[TrendingTechnique], drift: DriftReport, n_campaigns: int, n_kev: int
) -> list[str]:
    """Plain-text intelligence briefing from the analytics — the SOC handoff."""
    lines = ["# SENTINEL daily threat briefing", ""]
    lines.append(
        f"- Feed status: **{drift.verdict}** "
        f"(source-mix PSI {drift.population_stability_index:.3f})"
    )
    lines.append(f"- {n_campaigns} active campaigns; {n_kev} involve actively-exploited (KEV) CVEs")
    if trending:
        lines.append("")
        lines.append("## Trending techniques (last window vs prior)")
        for t in trending[:5]:
            name = t.name or t.technique_id
            # "was 0, lift x9.0" reads as a measured ninefold rise; it is a smoothing
            # constant applied to a technique that has no prior rate to rise from.
            change = (
                "first appearance in this window"
                if t.prior_count == 0
                else f"was {t.prior_count}, lift x{t.lift:.1f}"
            )
            lines.append(f"- **{t.technique_id} {name}** — {t.recent_count} mentions ({change})")
    if drift.verdict != "stable" and drift.top_shifts:
        lines.append("")
        lines.append("## Feed composition shift")
        for source, delta in drift.top_shifts[:3]:
            arrow = "up" if delta > 0 else "down"
            lines.append(f"- `{source}` {arrow} {abs(delta) * 100:.0f} pts of feed share")
    return lines
