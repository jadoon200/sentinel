from datetime import datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from sentinel.correlate.trending import briefing_lines, feed_drift, trending_techniques
from sentinel.db.base import Base
from sentinel.db.models import AttackTechnique, ReportTechnique, ThreatReport


def _seed(session: Session, now: datetime) -> None:
    session.add(AttackTechnique(technique_id="T1190", name="Exploit Public-Facing App"))
    session.add(AttackTechnique(technique_id="T1566", name="Phishing"))
    # T1190 surges this week; T1566 steady; sources shift otx -> rss.
    rows = [
        ("r1", "otx", now - timedelta(days=1), "T1190"),
        ("r2", "rss", now - timedelta(days=2), "T1190"),
        ("r3", "rss", now - timedelta(days=3), "T1190"),
        ("r4", "rss", now - timedelta(days=10), "T1566"),
        ("r5", "otx", now - timedelta(days=11), "T1566"),
        ("r6", "otx", now - timedelta(days=12), "T1190"),
    ]
    for rid, src, ts, tech in rows:
        session.add(ThreatReport(report_id=rid, source=src, title=rid, ingested_at=ts))
        session.add(
            ReportTechnique(
                report_id=rid, technique_id=tech, score=0.5, corroborations=1, method="t"
            )
        )
    session.commit()


def test_trending_surfaces_the_surging_technique() -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    now = datetime(2026, 6, 12).astimezone()
    with Session(engine) as session:
        _seed(session, now)
        trending = trending_techniques(session, now=now, window_days=7)

    assert trending[0].technique_id == "T1190"
    assert trending[0].recent_count == 3 and trending[0].prior_count == 1


def test_thin_novelties_cannot_crowd_out_a_technique_with_history() -> None:
    """One-off tags are not a trend, and a real surge must be able to reach the board.

    Add-one smoothing made `prior=0` near-unbeatable at these count sizes. On the shipped
    corpus all fifteen rows had no prior mentions, and 68 techniques mentioned exactly once
    outscored almost everything with real history — so the column headed "vs last" was
    structurally always zero.
    """
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    now = datetime(2026, 6, 12).astimezone()
    with Session(engine) as session:
        session.add(AttackTechnique(technique_id="T1190", name="Surging, with history"))
        session.add(AttackTechnique(technique_id="T1566", name="Novel, well attested"))
        rows = [
            # T1190: 2 mentions last window -> 5 this one. A genuine acceleration.
            *[(f"a{i}", "rss", now - timedelta(days=1), "T1190") for i in range(5)],
            *[(f"b{i}", "rss", now - timedelta(days=10), "T1190") for i in range(2)],
            # T1566: new, and mentioned enough times to mean something.
            *[(f"c{i}", "rss", now - timedelta(days=2), "T1566") for i in range(4)],
        ]
        # Twenty single-mention first-appearances — the noise that used to fill the board.
        rows += [(f"n{i}", "rss", now - timedelta(days=2), f"T90{i:02d}") for i in range(20)]
        for rid, src, ts, tech in rows:
            session.add(ThreatReport(report_id=rid, source=src, title=rid, ingested_at=ts))
            session.add(
                ReportTechnique(
                    report_id=rid, technique_id=tech, score=0.5, corroborations=1, method="t"
                )
            )
        session.commit()
        trending = trending_techniques(session, now=now, window_days=7)

    ranked = [t.technique_id for t in trending]
    assert ranked == ["T1566", "T1190"], f"single mentions must not rank at all, got {ranked}"
    surge = next(t for t in trending if t.technique_id == "T1190")
    assert surge.recent_count == 5 and surge.prior_count == 2
    assert surge.lift > 1.0, "an acceleration must still read as a lift"


def test_feed_drift_flags_source_shift() -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    now = datetime(2026, 6, 12).astimezone()
    with Session(engine) as session:
        _seed(session, now)
        drift = feed_drift(session, now=now, window_days=7)

    # recent window is rss-heavy, prior was otx-heavy -> non-zero PSI
    assert drift.population_stability_index > 0.0
    assert drift.top_shifts[0][0] in {"rss", "otx"}


def test_feed_drift_stays_bounded_on_full_source_swap() -> None:
    """A complete source turnover used to blow PSI past 25 (zero-bin log); additive
    smoothing keeps it finite and in a sane range while still flagging significant."""
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    now = datetime(2026, 6, 12).astimezone()
    with Session(engine) as session:
        session.add(AttackTechnique(technique_id="T1190", name="Exploit Public-Facing App"))
        # Prior window is all "otx"; recent window is all "newsrc" — total swap.
        rows = [
            ("p1", "otx", now - timedelta(days=10)),
            ("p2", "otx", now - timedelta(days=11)),
            ("n1", "newsrc", now - timedelta(days=1)),
            ("n2", "newsrc", now - timedelta(days=2)),
        ]
        for rid, src, ts in rows:
            session.add(ThreatReport(report_id=rid, source=src, title=rid, ingested_at=ts))
            session.add(
                ReportTechnique(
                    report_id=rid, technique_id="T1190", score=0.5, corroborations=1, method="t"
                )
            )
        session.commit()
        drift = feed_drift(session, now=now, window_days=7)

    assert drift.verdict == "significant"  # the shift is real and flagged
    assert 0.0 < drift.population_stability_index < 6.0  # finite, not the old ~27


def test_briefing_lines_render() -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    now = datetime(2026, 6, 12).astimezone()
    with Session(engine) as session:
        _seed(session, now)
        trending = trending_techniques(session, now=now)
        drift = feed_drift(session, now=now)
        lines = briefing_lines(trending, drift, n_campaigns=2, n_kev=1)

    text = "\n".join(lines)
    assert "daily threat briefing" in text
    assert "T1190" in text
