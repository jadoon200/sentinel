# Roadmap

| Milestone | Status |
|---|---|
| Repo scaffold, Docker Compose (Postgres/MLflow), CI, NVD + CISA KEV ingesters | ✅ done |
| NLP extraction + ATT&CK mapping, knowledge graph schema, OTX + RSS ingesters | ✅ done |
| IDS models on CIC-IDS2017 (LightGBM baseline → autoencoder) with MLflow, flow-replay service | ✅ done |
| Fusion/correlation engine, FastAPI endpoints (dashboard superseded by React/TS frontend below) | ✅ done |
| React/TS frontend — question-led four-tab storyline (Threat feed / Landscape / Model report card / Calibrate) | ✅ done |
| Cross-network label selection (WS3) — six strategies across three families and five budgets | ✅ done — no general winner; stratified retained for score coverage |
| Few-shot onboarding calibration (WS2) — frozen pack, gated API, isolated tables, fourth dashboard tab | ✅ done locally — 50 accurate DoS labels: recall 0.0161 → 0.9415; slim public deploy follow-up |
| Polish: README + model card (demo video / blog post dropped — the dashboard's explainer views carry the how-it-works story) | ✅ done |

The fusion milestone originally scoped a Streamlit dashboard; it was dropped in
favour of the React/TypeScript frontend built in the next milestone. The
frontend's "SEA map" sub-item was not built. Polish: model card shipped
(`docs/MODEL_CARD.md`) and the README refreshed; demo video and blog post were
dropped in favour of the dashboard's explainer views.

## Beyond the roadmap

Research extensions that exceeded the original plan, all recorded in
[docs/EVAL.md](EVAL.md):

- **Five-detector IDS ensemble** — supervised LightGBM, benign-only
  autoencoder, per-host sequence model, host-profile fan-out detector, and the
  beacon-dispersion detector; each covers a different attack family, and together
  they cover 7/7 unseen Thu–Fri families at recall ≥0.93 (`make eval-ensemble`).
- **Conformal alert-budget control** — split-conformal p-values with a
  label-free online controller that holds the alert rate at target through
  benign drift (1.10% FPR where the static p99 threshold drifts to 5.96%), wired
  into the flow-replay service as the `--conformal` operating mode.
- **Cross-dataset generalization eval** — train CIC-IDS2017, test
  CSE-CIC-IDS2018; the project's headline honesty result.
- **Cross-network transfer fix** — the headline. A 2017-trained IDS detects
  nothing on a different network at any usable threshold. No label-free fix
  generalizes: benign quantile-space alignment narrows brute-force to recall
  0.502 ± 0.355, but falls to 0.033 on DoS and 0.001 on Bot; CORAL,
  transfer-stable features, quantile transport, and a target-trained
  autoencoder also fail to recover a usable operating point across families.
  About 50 labelled target flows recover 0.95–0.99 recall across three attack
  families (brute-force, DoS, Bot) on contamination-free held-out splits.
  Cross-network IDS transfer is a few-shot labelling problem
  (`sentinel/ids/domain_adapt.py`). The multi-seed label-selection study
  (`make eval-label-efficiency`) compares balanced-random oracle,
  random-blind, active, coreset, cluster, and score-stratified sampling. No
  selector beats deployable random-blind by the pre-registered margin on at
  least two families: cluster qualifies only for Bot at N=50, stratified only
  for brute-force at N=10, and active/coreset never do. Stratified remains the
  WS2 default for guaranteed score-spectrum coverage, not superior recall.
- **Few-shot calibration workflow** — the measured transfer fix is now an
  operator-facing product path: build a frozen Parquet pack, label 50
  score-stratified flows in the fourth dashboard tab, retrain, and reveal the
  held-out result. On the representative DoS pack, 50 accurate labels lift
  recall **0.0161 → 0.9415** at 0.0008 FPR (AUC 0.9852); one deliberate wrong
  label lowers recall to 0.834, so label noise is exposed rather than hidden.
  The isolated `/calibration/*` routes are default-off; packaging the pack and
  validating dependencies/RAM on the slim public image remain follow-up work.
- **Deep fusion scoring** — the headline join, hardened past set overlap. Each
  alert↔campaign match is scored by a calibrated fusion strength = technique
  rarity (IDF over the report corpus) × campaign recency (age decay) ×
  corroboration, combined as a geometric mean with every component exposed for
  explainability (`sentinel/correlate/fusion.py`). Answers the reviewer's
  "lots of campaigns involve DoS — why is this match meaningful?" with a number.
- **Host-fusion threat rollups** — the dashboard's fusion unit: per-flow alerts
  roll up into per-host threats joined to CTI campaigns, with detector
  agreement, unioned ATT&CK techniques, and a transparent risk score scaled by
  the best campaign's fusion strength.
- **SQL injection — flow ceiling → payload detector.** SQLi is invisible to
  every flow detector (12 flows, none in training, indistinguishable from benign
  HTTP — a feature ceiling), so it gets a different modality: a char-n-gram +
  logistic-regression payload (WAF) detector (`ids/sqli.py`, T1190) validated
  cross-corpus at F1 0.984/0.998 on two free public payload sources. Wired into
  the platform via a WAF replay (`make waf-replay`) → T1190 alerts that fuse with
  campaigns and surface in the dashboard.
- **Beacon detection — periodicity negative → dispersion fix (CIC) → CTU-13
  negative.** Three periodicity attempts only *ranked* Bot (AUC ≤0.83, recall
  ≤0.056). Re-framing to per-channel **data-size dispersion** (`ids/beacon.py`)
  lifts CIC Bot recall to 5/5 @~1.6% FPR (AUC 0.995) — ARES mixes empty polls and
  data tasking, so its byte-size CV is extreme. But cross-validation on **CTU-13**
  (7 botnet families, 1,470 channels, `make eval-beacon-ctu13`) shows it **does
  not generalize** (0.010): the signature is ARES-specific (other botnets beacon
  with uniform sizes). A characterized win on CIC, with a measured limitation.
- **Hybrid BM25 + dense technique mapper** — reciprocal-rank fusion with
  procedure-enriched docs, beating the cross-encoder rerank at bi-encoder cost.
- **Temporal analytics** — trending techniques, feed drift (PSI, additively
  smoothed), daily briefing; windowed on publish date so a one-shot ingest
  still yields a real timeline.
- **Multi-source CTI ingestion** — 28 keyless RSS/Atom feeds (vendor research +
  CERTs) with per-publisher provenance, browser-UA fetching, and a cron-friendly
  `make refresh` (ingest → enrich → replay). A refresh pulls ~600 reports across
  ~29 sources; OTX adds label-bearing pulses once a free key is set.
- **ATT&CK Navigator export** — alert/campaign technique coverage as a
  Navigator layer.
