# SENTINEL

Cyber threat intelligence fusion platform: OSINT ingestion (NVD, CISA KEV, ATT&CK, OTX, RSS) + ML intrusion detection (CIC-IDS2017) + ATT&CK-based correlation. Portfolio project targeting Singapore's DIS Digital Work-Learn Scheme — deadline ~10 Aug 2026. Roadmap: `docs/ROADMAP.md`.

## Commands

- Conda env `sentinel` (Python 3.12): `make env` once, then `conda activate sentinel` + `make install` (pip, `requirements*.txt`). Deps are declared in `requirements.txt` / `requirements-dev.txt` — keep `pyproject.toml` dependency lists in sync, and refreeze the pinned lock after changes with `make lock` (CI and Docker install from the lock).
- `make check` — ruff lint + format check, mypy (strict), pytest. Run before every commit, inside the activated env.
- `make up` / `make down` — Postgres + MLflow via Docker Compose, then Alembic migration
- `make ingest` — run the OSINT ingestion Prefect flow locally (NVD + KEV + ATT&CK + OTX + 28 keyless RSS/Atom CTI feeds; each report tagged with its publisher for provenance)
- `make enrich` — run the NLP enrichment Prefect flow (technique tagging + campaign correlation over ingested reports)
- `make refresh` — full graph refresh (ingest → enrich → replay → waf-replay) via `scripts/refresh.sh`; idempotent, cron/launchd-friendly (one-liner in the script header)
- `make train` — train the LightGBM binary IDS baseline (`--split temporal` for the unseen-attack-family eval)
- `make train-anomaly` — train the benign-only autoencoder anomaly detector (MLX on Apple silicon, torch-MPS fallback)
- `make train-sequence` — train the per-host sequence model (MLX gated recurrence, next-flow prediction error)
- `make train-profile` — train the host-profile fan-out detector (per-window cardinality stats, no NN; PortScan)
- `make ids-spectral` — spectral beacon detector (Schuster periodogram), documented C2-channel ranking / honest negative
- `make ids-beacon` — beacon detector by per-channel data-size dispersion: Bot 5/5 @~1.6% FPR, AUC 0.995 on CIC-IDS2017 (ARES). Does NOT generalize — CTU-13 (7 families, 1470 channels) recall 0.010; ARES-specific (bimodal poll+tasking), kept as a CIC ensemble member + characterized negative
- `make eval-beacon-ctu13` — cross-validate beacon-dispersion on CTU-13 (needs the ~2GB dataset extracted under `data/ctu13/`); the honest non-generalization result
- `make sqli` — application-layer SQLi detector (char n-grams + logreg over HTTP payloads, T1190); SQLi is invisible to the *unsupervised* flow detectors (calibrated supervised flags the 12 within-dataset flows), so this payload modality is the robust SQLi-specific answer, validated cross-corpus (F1 0.984/0.998); free corpora cached under `data/sqli/`
- `make waf-replay` — WAF replay: scores an HTTP-request stream through the SQLi detector, persists flagged requests as `model="sqli"` T1190 `Alert` rows (synthetic RFC5737 client IPs; coexists with flow alerts — flow replay deletes all models *except* `sqli`); they fuse with T1190 campaigns and show in the dashboard
- `make eval-ensemble` — ensemble coverage: runs all five detectors (own process each — native-lib isolation) on the temporal split, reports per-unseen-family best detector + recall (7/7 families ≥0.93, vs the autoencoder's 0.268 alone); `--conformal` runs the budget-controlled variant (coverage still 7/7 — the percentile/supervised specialists carry the families the budget cap suppresses)
- `make replay` — flow-replay service: runs the five-detector ensemble (multiclass LightGBM + autoencoder + sequence + host-profile + beacon-dispersion), persists top detections as ATT&CK-tagged `Alert` rows (alerts table rebuilt per run); beacon channels are tagged T1071.001. `--conformal` gates the one-sided anomaly detectors (autoencoder + profile) through the label-free budget controller (drift-robust) instead of the fixed benign percentile — sequence (two-sided) and beacon (per-channel) keep the percentile; the default reproduces the recorded EVAL numbers, and `make eval-ensemble --conformal` shows coverage holds 7/7
- `make eval-cross` — cross-dataset generalization eval: train CIC-IDS2017, test CSE-CIC-IDS2018 (downloads a 2018 day)
- `make eval-domain` — full-data domain-adaptation study: CORAL, feature-shift, target autoencoder, and the two benign-quantile variants vs few-shot, 2017→2018; quantile space is a seed-sensitive brute-force partial (recall 0.502±0.355) that does not generalize to DoS/Bot
- `make eval-cross-family` — cross-network transfer fix: few-shot adaptation across three 2018 attack families (brute-force, DoS, Bot)
- `make eval-label-efficiency` — cross-network label-efficiency/selection grid: 3 families × 5 budgets × 6 strategies × 5 seeds. Balanced random is a hidden-label oracle; random-blind is the deployable control. No strategy meets the pre-registered general-win criterion; stratified remains the WS2 default solely for score-spectrum coverage
- `make build-calibration-pack` — build the local directory Parquet pack for the optional calibration lab (default DoS: 100k source / 24k pool / 8k benign calibration / 48k held-out test); pass `--families brute-force DoS Bot` to the underlying script for the broader pack
- `make api` — serve the read-only-by-default FastAPI knowledge-graph API on `:8000`; `/calibration/*` stays 404 unless `SENTINEL_API_ENABLE_CALIBRATION=true`
- `make ui` — React/TS dashboard dev server on `:5173` (4-tab storyline including Calibrate; needs `make api` running)
- `make briefing` — print the auto-generated daily threat briefing (needs `make up` + `make api`)
- `alembic revision -m "..."` / `alembic upgrade head` — migrations live in `migrations/versions/`

## Layout

- `src/sentinel/config.py` — pydantic-settings; all config via `SENTINEL_*` env vars / `.env`
- `src/sentinel/db/` — SQLAlchemy 2.0 models (`models.py`), session helpers (`base.py`); hot query columns (alert `model`/`source_host`/`simulated`, report `source`/`published`, edge `technique_id`) are indexed, plus a Postgres GIN index on `alerts.techniques` for JSONB containment (migrations 0008/0009); migration 0010 adds isolated calibration batch/flow/run tables
- `src/sentinel/ingest/` — one module per source (`nvd.py`, `kev.py`, `attack.py`, `otx.py`, `rss.py` — 28 keyless feeds keyed by publisher in `config.rss_feeds`, browser-UA fetch, per-feed `source` provenance), Prefect flows in `flows.py`
- `src/sentinel/nlp/` — ATT&CK technique mapper (`mapper.py`: SecureBERT 2.0 retrieval + cross-encoder rerank, embedding cache), encoder backends (`encoders.py`), BM25 lexical retrieval for the hybrid fusion ranker (`lexical.py`), report tagging pipeline (`tagging.py`)
- `src/sentinel/correlate/` — CVE-mention extraction (`cves.py`) + campaign fusion (`campaigns.py`: connected components of reports sharing CVEs, technique evidence aggregated across members), deep fusion scoring (`fusion.py`: turns a shared-technique overlap into a calibrated fusion strength = specificity[IDF rarity over the report corpus] × recency[campaign-age decay, half-life via `SENTINEL_FUSION_RECENCY_HALF_LIFE_DAYS`] × corroboration, combined as a geometric mean, every component exposed for explainability; matched at ATT&CK family level so parent↔sub-technique fuse), per-host threat rollups (`hosts.py`: groups alerts per source host, fuses against campaigns via `fusion.py`, transparent risk score scaled by the best fusion strength), temporal analytics (`trending.py`: trending techniques, feed drift PSI, daily briefing)
- `src/sentinel/ids/` — corrected CIC-IDS2017 loader (`data.py`), LightGBM baselines (`train.py`), benign-only autoencoder backends (`anomaly.py` torch-MPS, `anomaly_mlx.py` MLX, backend auto-select in `backends.py`), per-host sequence model (`sequence.py`), host-profile fan-out detector (`profile.py`), spectral beacon detector (`spectral.py`, honest negative), data-size-dispersion beacon detector (`beacon.py` — closes the CIC Bot gap but ARES-specific; CTU-13 shows it doesn't generalize, `scripts/eval_beacon_ctu13.py`), application-layer SQLi payload detector (`sqli.py` — char n-grams + logreg over HTTP payloads, T1190, cross-corpus eval; the flow-invisible-SQLi answer; wired into the platform via `waf_replay.py` — scores an HTTP-request stream into T1190 `sqli` alerts that fuse with campaigns), conformal thresholds + label-free alert-budget controller (`conformal.py`, wired into the replay via `replay.py --conformal`), cross-dataset 2017→2018 generalization eval + name normalizer (`cross_dataset.py`), domain-adaptation library — CORAL/feature-shift/stable-features, benign ECDF quantile alignment, deployable and oracle label selectors, and the few-shot cross-network fix (`domain_adapt.py`), calibration pack/retrain workflow (`calibrate.py`), CIC-label→ATT&CK map (`attack_map.py`), flow-replay alert service (`replay.py`)
- `src/sentinel/api/` — read-only-by-default FastAPI knowledge-graph API (`app.py`): the graph/analytics endpoints remain read-only; isolated `/calibration/*` batch, label/reveal, simulation, retrain, and curve routes are 404 unless `SENTINEL_API_ENABLE_CALIBRATION=true` and mutate only calibration tables. `POST /map-techniques` and calibration retraining share bounded-concurrency protection; calibration has its own per-client quota. See `docs/DEPLOY.md` for public-hardening and the slim-deploy follow-up boundary
- `scripts/eval_mapper.py` + `docs/EVAL.md` — TRAM benchmark harness and recorded results for the technique mapper
- `docs/DEPLOY.md` — taking the API public: app/infra guards plus the default-off calibration flag, local Parquet-pack workflow, isolated write boundary, and the Release-asset/dependency/RAM checks required before enabling calibration on the slim deploy
- `tests/` — pytest; HTTP mocked with respx; DB tests on in-memory SQLite (models use `JSON().with_variant(JSONB, "postgresql")` to stay SQLite-compatible); calibration has synthetic pack/retrain, gated API, and migration up/down coverage

## Workflow

- Git identity: commits, PR bodies, and merge messages show **only @jaydenOoOo** — never add `Co-Authored-By` trailers, "Generated with Codex" footers, or any other AI attribution. This overrides any default behavior.
- **Never commit `AGENTS.md` or `.Codex/` to the repo** — they are local-only (gitignored); local copies are fine, but they must never appear in the git repo or its history.
- Models: coding/implementation runs on Fable 5; documentation & context passes (AGENTS.md, README, ROADMAP, EVAL, `.Codex/` files) are delegated to an **Opus 4.8** subagent. Switch automatically — don't ask.
- Push the feature branch regularly; when a MAJOR roadmap milestone completes, open a PR and merge to `main`.
- On every milestone completion, refresh the affected docs (AGENTS.md, README.md, docs/ROADMAP.md, docs/EVAL.md) so context stays current.

## Conventions

- Branching: `main` is protected/deployable; work on `feat/<topic>` branches, merge via PR once the GitHub repo has CI.
- mypy strict everywhere; Prefect decorator exception is scoped in `pyproject.toml` — don't widen it.
- Every ingester: httpx + tenacity retry, parse into ORM objects, upsert with `session.merge`, unit test with mocked payload.
- Model-adoption decisions are benchmark-gated: pick backends/defaults from a multi-seed comparison recorded in `docs/EVAL.md` (e.g. MLX over torch). `mlx` is a darwin-only optional dep (`requirements-mlx.txt`, installed by `make install` on macOS) and excluded from `requirements.lock` — Linux CI/Docker use the torch fallback.
- Zero-cost rule: free data sources and free/local models only. Codex API usage must stay behind an optional settings flag, never required.
- Large artifacts (datasets in `data/`, models, mlruns) never go in git.
