import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api";

const SAMPLE =
  "The actor sent a spearphishing email with a malicious Excel attachment. Once macros were " +
  "enabled it ran a PowerShell script that downloaded a Cobalt Strike beacon over HTTPS and " +
  "established persistence with a scheduled task.";

const conf = (s: number) => (s >= 0.6 ? "good" : s >= 0.45 ? "mid" : "bad");

function MapperTryIt() {
  const [text, setText] = useState(SAMPLE);
  const map = useMutation({ mutationFn: () => api.mapTechniques(text) });
  // Name the retriever this deployment actually runs. The slim public image ships no
  // SecureBERT and answers from BM25 alone, so a fixed "SecureBERT + lexical" label
  // credited the hosted demo with a model it never loads.
  const stats = useQuery({ queryKey: ["stats"], queryFn: api.stats, staleTime: 5 * 60_000 });
  const lexicalOnly = stats.data?.mapper_backend === "lexical";
  return (
    <section className="panel">
      <h2>Try the ATT&CK mapper — paste a threat report</h2>
      <p className="muted" style={{ marginTop: 0 }}>
        The same zero-shot retriever that tags every ingested report, run live on your text. It
        compares each sentence against 697 ATT&CK technique descriptions and ranks the closest
        matches. It inspects only the text you paste — it does <b>not</b> fetch or scan any URL.
      </p>
      {stats.data && (
        <p className="muted" style={{ marginTop: 0 }}>
          {lexicalOnly ? (
            <>
              <b>On this deployment:</b> BM25 lexical retrieval only. The free tier is too small
              for the ~GB SecureBERT encoder, so these are real matches from the weaker half of
              the hybrid — run SENTINEL locally for the full SecureBERT + lexical retriever.
            </>
          ) : (
            <>
              <b>On this deployment:</b> the full hybrid — SecureBERT embeddings reranked with
              BM25 lexical retrieval.
            </>
          )}
        </p>
      )}
      <textarea
        className="mapper-input"
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={4}
        placeholder="Paste a paragraph from a threat report…"
      />
      <div className="mapper-bar">
        <button onClick={() => map.mutate()} disabled={map.isPending || text.trim().length < 8}>
          <i className="ti ti-wand" aria-hidden="true" />
          &nbsp;{map.isPending ? "Mapping…" : "Map to ATT&CK"}
        </button>
        <span className="hint">
          {map.isPending ? "first run loads the model (~20s)" : "zero-shot over 697 techniques"}
        </span>
      </div>
      {map.error && (
        <p className="error" style={{ padding: "6px 0" }}>
          {map.error instanceof ApiError && map.error.status === 503
            ? "The mapper is loaded but couldn't serve this request — it sheds load rather than " +
              "exhausting memory. Try again in a moment."
            : "mapper unreachable — is the API (`make api`) running?"}
        </p>
      )}
      {map.data && map.data.length === 0 && (
        <p className="muted">No techniques cleared the bar — try a longer, more specific paragraph.</p>
      )}
      {map.data && map.data.length > 0 && (
        <div style={{ marginTop: 4 }}>
          {map.data.map((t) => (
            <div key={t.technique_id} className="map-row">
              <span className="badge tech">{t.technique_id}</span>
              <div className="map-main">
                <div>
                  {t.url ? (
                    <a className="navlink" href={t.url} target="_blank" rel="noreferrer">
                      {t.name}
                    </a>
                  ) : (
                    t.name
                  )}
                </div>
                {t.tactics.length > 0 && <div className="hint">{t.tactics.join(" · ")}</div>}
              </div>
              <div className="map-conf">
                <div className="fix-bar" style={{ width: 72 }}>
                  <div
                    className={`fix-fill fix-${conf(t.score)}`}
                    style={{ width: `${Math.round(t.score * 100)}%` }}
                  />
                </div>
                <span className={`fix-val fix-${conf(t.score)}`}>{t.score.toFixed(2)}</span>
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

const detectors = [
  ["Supervised LightGBM", "known attack families", "seen families ≈ 1.0", "ti-target"],
  ["Benign-only autoencoder", "unseen-family anomalies", "Infiltration 0.84 · DDoS 0.71", "ti-wave-sine"],
  ["Per-host sequence model", "slow web attacks", "XSS 1.00 · brute-force ~0.96", "ti-timeline"],
  ["Host-profile fan-out", "scans & sweeps", "PortScan 0.998", "ti-affiliate"],
  ["Beacon dispersion", "C2 beacons", "Bot 5/5 @1.6% FPR*", "ti-radar-2"],
];

const fixes: [string, string, string, "bad" | "mid" | "good"][] = [
  // 0.000 is the seed-13 value; across 12 seeds this baseline is 0.393 ± 0.388 on
  // brute-force (see the note below). DoS and Bot genuinely stay at ~0 on every seed.
  ["baseline (train 2017)", "0.393 ± 0.388", "0.942 ± 0.082", "bad"],
  ["CORAL covariance alignment", "0.000", "0.56", "bad"],
  ["transfer-stable features", "0.000", "0.01", "bad"],
  ["target-trained autoencoder", "0.000", "0.81", "mid"],
  ["benign quantile space", "0.502", "0.989", "mid"],
  // Brute-force only — the family this table measures. Naming it prevents the row below
  // being read as a cross-family result, which is exactly how an earlier revision of this
  // panel came to claim "100 labels is enough" for all three.
  ["few-shot: +50 (brute-force)", "0.811 ± 0.386", "0.992 ± 0.016", "mid"],
  ["few-shot: +100 (brute-force)", "0.999 ± 0.003", "0.9999 ± 0.0001", "good"],
  ["few-shot: +200 (DoS)", "0.963 ± 0.046", "0.996 ± 0.002", "good"],
  ["few-shot: +200 (Bot)", "0.966 ± 0.053", "0.997 ± 0.003", "good"],
];

// SQLi payload detector — F1, within-corpus vs cross-corpus (the honest test).
const sqliEval: [string, string][] = [
  ["within-corpus (avg of 2 sources)", "0.997"],
  ["cross-corpus: HTTP params → Kaggle", "0.984"],
  ["cross-corpus: Kaggle → HTTP params", "0.998"],
];

export function ReportCard() {
  return (
    <>
      <section className="panel callout">
        <h2>
          <i className="ti ti-alert-triangle" aria-hidden="true" style={{ color: "var(--warn)" }} />
          &nbsp;The honest result
        </h2>
        <p>
          Trained on one network the IDS scores a perfect <b>1.0000</b> AUC. On a{" "}
          <i>different</i> network it still ranks attacks (0.940) but at any usable threshold it
          either floods you (100% recall at 23% false alarms) or goes blind (
          <b style={{ color: "var(--bad)" }}>0%</b> recall). The platform's value is that it knows
          exactly where its models break — because it measured it.
        </p>
      </section>

      <MapperTryIt />

      <section className="panel">
        <h2>Can we beat the transfer failure? Five fixes, measured</h2>
        <p className="muted" style={{ marginTop: 0 }}>
          recall at a target-calibrated 1% false-positive rate, 2017 → 2018
        </p>
        {fixes.map(([name, recall, auc, kind]) => (
          <div key={name} className="fix-row">
            <span className="fix-name">{name}</span>
            <div className="fix-bar">
              <div className={`fix-fill fix-${kind}`} style={{ width: `${parseFloat(recall) * 100}%` }} />
            </div>
            <span className={`fix-val fix-${kind}`}>recall {recall}</span>
            <span className="hint">AUC {auc}</span>
          </div>
        ))}
        <p style={{ marginBottom: 8 }}>
          None of the label-free tricks generalizes. Benign quantile space narrows brute-force to
          0.502 mean recall, but it is seed-sensitive (±0.355) and falls to 0.033 on DoS / 0.001 on
          Bot; alignment, feature pruning, and the target-trained autoencoder also fail across
          families. What works consistently: <b style={{ color: "var(--good)" }}>~200 labelled flows</b>{" "}
          from the target network (100 is enough for brute-force alone), verified on held-out data
          across three attack families at twelve seeds each. Fifty gets you there on a good seed and
          nowhere on a bad one — see the corrections below.
        </p>
        <div className="xfam">
          {/* Multi-seed (12) at each family's stable budget — the earlier row showed the
              single-seed value at 50 labels, which is where the overstatement started. */}
          {[
            ["DoS", "0.05", "0.963 ± 0.046", "200 labels, bagged"],
            ["Bot", "0.00", "0.966 ± 0.053", "200 labels"],
            ["Brute-force", "0.00", "0.999 ± 0.003", "100 labels"],
          ].map(([fam, before, after, budget]) => (
            <div key={fam} className="xfam-row">
              <span className="xfam-name">{fam}</span>
              <span className="fix-bad">recall {before}</span>
              <i className="ti ti-arrow-right" aria-hidden="true" />
              <span className="fix-good">recall {after}</span>
              <span className="hint">{budget}</span>
            </div>
          ))}
        </div>
        <p style={{ marginBottom: 8 }}>
          Even Bot — where the blind 2017 model ranks <i>worse than a coin flip</i> (AUC 0.40) — is
          recovered to AUC 0.997. Cross-network transfer is a <i>few-shot</i> problem: the
          unsupervised detectors surface candidates, an analyst confirms ~200, the model adapts.
        </p>
        <p className="muted" style={{ marginBottom: 8 }}>
          <b>Corrected twice after re-running with more seeds.</b> This panel used to report
          brute-force few-shot recall as 0.948 ± 0.103 over <i>five</i> seeds. Twelve seeds
          reproduce those five and then find two that collapse to <b>0.000</b> — the honest figure
          at 50 labels is <b>0.811 ± 0.386</b>. Two causes, separated by scoring one model at three
          thresholds: on one collapse the model itself is worse (AUC 0.946, no threshold saves it),
          on the other the model is fine (AUC 0.988) and a single tail quantile threw the detection
          away — a bootstrap-averaged threshold on the same scores recovers 0.989, and is now what
          calibration uses.
        </p>
        <p className="muted" style={{ marginBottom: 8 }}>
          The second correction is to the first: an earlier version of this note said "at 100 labels
          the instability disappears", which was brute-force generalised to everything — the same
          too-few-samples mistake in a new place. Measuring all three families at twelve seeds,
          <b> DoS and Bot are still unstable at 100</b> (0.780 ± 0.372 and 0.877 ± 0.280, both with
          a seed at 0.000). They steady at <b>~200</b> (DoS 0.963 ± 0.046 bagged, Bot 0.966 ± 0.053),
          where AUC also tightens to ~0.997 ± 0.003. Below that the <i>model</i> is unstable and no
          calibration helps; above it the residue is threshold noise, which is what bagging removes.
          The published DoS 0.839 / Bot 0.993 were <b>single seeds</b>. Budget by family: 100 for
          brute-force, ~200 for the rest.
        </p>
        <p className="muted" style={{ marginBottom: 8 }}>
          <b>And the "collapse to 0.000" is two different things.</b> Measured over 12 seeds with no
          adaptation at all: for <b>DoS and Bot the collapse is real and total</b> — AUC 0.525 and
          0.503, i.e. the 2017 model cannot order 2018 attacks above benign <i>at all</i>, on every
          seed, which is why only labels help. For <b>brute-force it is overstated</b>: only 5 of 12
          seeds return 0.000, the rest return 0.356–1.000 unadapted, and AUC is a healthy 0.942 —
          the ranking transfers and only the boundary is a coin flip. Those recall values are
          quantised (0.000 / 0.356 / 0.750 / 1.000) because the day's two sub-campaigns score in
          tight clusters, so one small shift flips a whole campaign — the same tool fingerprint the
          audit below identifies, and the reason mean ± std flatters a bimodal quantity here.
        </p>
        <p className="muted" style={{ marginBottom: 8 }}>
          <b>A sixth label-free fix was tried and failed: self-training.</b> Since the source model
          ranks brute-force well (AUC 0.94) but places its boundary badly, pseudo-labelling its own
          most/least suspicious target flows should fix the boundary with no analyst. It does not:
          recall moves 0.393 → 0.430 (noise) while <b>AUC falls 0.942 → 0.796</b>, degrading on 10 of
          12 seeds. On one seed a perfect transfer (recall 1.000, AUC 0.9997) became recall 0.044,
          AUC 0.475 — worse than chance — with pseudo-label precision 0.985, so it is not label
          noise but the model learning its own prior. Six families tried; none generalises.
        </p>
        <p className="muted" style={{ marginBottom: 8 }}>
          Why brute-force looks near-perfect at that budget — audited twice. The best seed reaches
          0.99997 (7 of 228,569 held-out attacks missed). It is not split leakage
          (the score survives full content-level dedup) and not a pipeline bug (scrambled test
          labels score at chance, AUC 0.499) — but the family is close to one-feature separable
          in-domain: <code>Fwd Seg Size Min</code> takes exactly one constant value per attack tool
          (32 for SSH, 40 for FTP) against 8/20 for 99.4% of benign traffic, which reads as a
          scripted-tool artifact rather than attacker tradecraft. Nor is it a temporal-robustness
          result: a chronological split holds forward only because that day's two sub-campaigns
          share that fingerprint, and drops to 0.53 reversed. Read it as “few-shot works, report
          the range”; details in docs/EVAL.md.
        </p>
        <p className="muted" style={{ marginBottom: 0 }}>
          And the budget is small, but <b>100 is the stable point, not 50</b> — at 50 labels recall
          is a coin flip across seeds; at 100 it is 0.999 ± 0.003. We also tried <i>active</i> learning — labelling the flows the blind model is
          least sure about — and it <b>underperforms random</b>: a transfer-collapsed model's
          confidence can't pick informative flows, so random balanced sampling wins.
        </p>
      </section>

      <section className="panel">
        <h2>Five detectors, complementary by design</h2>
        {detectors.map(([name, role, score, icon]) => (
          <div key={name} className="roster-row">
            <i className={`ti ${icon}`} aria-hidden="true" />
            <div className="roster-main">
              <div>{name}</div>
              <div className="hint">catches {role}</div>
            </div>
            <div className="roster-score">{score}</div>
          </div>
        ))}
        <p className="muted" style={{ marginBottom: 0 }}>
          *Beacon: catches the CIC Bot (5/5) but is <b>ARES-specific</b> — cross-validation on
          CTU-13 (7 botnet families, 1,470 channels) gives 0.010, so it does <i>not</i> generalize
          (a measured limitation). Technique mapper: zero-shot over 697 ATT&CK techniques, parent
          hit@5 0.690 on 10,411 TRAM sentences. Autoencoder backend: MLX, 3.3× faster than torch at
          recall parity (10 seeds).
        </p>
      </section>

      <section className="panel">
        <h2>SQL injection — recognized by its payload signature</h2>
        <p className="muted" style={{ marginTop: 0 }}>
          CIC-IDS2017 has 12 SQLi flows, none in training; the <i>unsupervised</i> flow detectors
          miss them entirely (benign-looking on volume/timing), and a calibrated supervised model
          only flags the 12 within-dataset flows as "attack-ish." Robust, SQLi-<i>specific</i>
          detection needs the request <i>payload</i> — a different modality: a payload (WAF-style)
          detector, character n-grams + logistic regression over HTTP request strings, mapped to
          T1190.
        </p>
        <p className="muted" style={{ marginTop: 0, marginBottom: 8 }}>
          F1, validated <b>cross-corpus</b> — train on one public payload source, test on another —
          the same generalization bar as the IDS cross-network eval:
        </p>
        {sqliEval.map(([name, f1]) => (
          <div key={name} className="fix-row">
            <span className="fix-name">{name}</span>
            <div className="fix-bar">
              <div className="fix-fill fix-good" style={{ width: `${Number(f1) * 100}%` }} />
            </div>
            <span className="fix-val fix-good">F1 {f1}</span>
          </div>
        ))}
        <p className="muted" style={{ marginBottom: 0 }}>
          Honest scope: this inspects payloads, not flows — it complements the flow ensemble rather
          than fixing it. It's wired in via a WAF replay: scored requests become T1190 alerts that
          fuse with campaigns and appear in the threat feed, like any flow detection.
        </p>
      </section>

      <section className="panel">
        <h2>How a correlation is scored — not just a shared tag</h2>
        <p className="muted" style={{ marginTop: 0 }}>
          The platform is named for <i>fusion</i>. A network alert and a real-world campaign
          "match" when they share an ATT&CK technique — but sharing a <i>common</i> tag (brute
          force, in nearly every campaign) means little, while sharing a <i>rare</i> one
          (supply-chain) is strong evidence. Each match gets a transparent strength so the feed
          ranks meaningful correlations, not coincidences:
        </p>
        {(
          [
            ["specificity", "how rare the shared technique is across the feed (IDF rarity)", "ti-fingerprint"],
            ["recency", "how recently the campaign was reported (30-day half-life decay)", "ti-clock"],
            ["corroboration", "how many ingested reports back the campaign's technique", "ti-stack-2"],
          ] as [string, string, string][]
        ).map(([name, desc, icon]) => (
          <div key={name} className="roster-row">
            <i className={`ti ${icon}`} aria-hidden="true" />
            <div className="roster-main">
              <div>{name}</div>
              <div className="hint">{desc}</div>
            </div>
          </div>
        ))}
        <p style={{ marginBottom: 8 }}>
          strength = (specificity × recency × corroboration)<sup>1/3</sup> — conjunctive, so a weak
          factor drags the whole score down. A match must be rare <b>and</b> recent <b>and</b>{" "}
          corroborated to rank high.
        </p>
        <div className="xfam">
          <div className="xfam-row">
            <span className="xfam-name">specific + recent + corroborated</span>
            <span className="fix-good">strength 0.89</span>
          </div>
          <div className="xfam-row">
            <span className="xfam-name">generic + stale shared tag</span>
            <span className="fix-bad">strength ≈ 0</span>
          </div>
        </div>
        <p className="muted" style={{ marginBottom: 0 }}>
          Honest scope: the factor weights and half-life are chosen heuristics, not learned from
          labelled correlations — trust the <i>ranking</i>, not the absolute number.
        </p>
      </section>
    </>
  );
}
