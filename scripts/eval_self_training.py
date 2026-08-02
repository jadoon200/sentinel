"""Label-free transfer by self-training: can the source model's own ranking replace labels?

`docs/EVAL.md` records that every label-free fix tried so far returns ~0.000 recall on the
target network — CORAL, transfer-stable features, a target-trained autoencoder, quantile
transport and benign quantile space. It also records *why* the baseline fails, and the two
facts do not sit comfortably together:

    scores rank attacks above benign (ROC-AUC 0.93 on brute-force) but far below the
    threshold calibrated on seen attacks

A model whose ranking is that good has not failed to *detect*; it has failed to *place a
boundary*. Self-training turns the first into the second without an analyst: score the target
pool with the source model, take its most and least suspicious flows as pseudo-attack and
pseudo-benign, retrain on source labels plus those pseudo-labels, and let the refit move the
boundary into target space. No target ground truth is read at any point.

None of the tried methods is from this family, so this is a genuine gap rather than a
re-run. Honest either way: pseudo-labels inherit the source model's mistakes, and if the
ranking is too weak the refit trains on its own errors and gets worse. That is a real
possible outcome and is reported as one.

Protocol matches scripts/diagnose_threshold_variance.py (disjoint pool/test split, half the
benign pool reserved for calibration, threshold from calibration benign only, recall at 1%
FPR on held-out test). `--budget` is the number of pseudo-labels, so it is directly
comparable to the labelled few-shot budget of the same size.

Usage:
    python scripts/eval_self_training.py --family brute-force --budget 200 --seeds 12
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import lightgbm
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from sentinel.config import get_settings
from sentinel.ids.calibrate import bagged_threshold
from sentinel.ids.cross_dataset import canonical_columns, load_2018_day, shared_feature_xy
from sentinel.ids.train import DEFAULT_PARAMS, train_lightgbm

DAYS = {
    "brute-force": "Wednesday-14-02-2018",
    "DoS": "Thursday-15-02-2018",
    "Bot": "Friday-02-03-2018",
}


def _fit(x_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> lightgbm.Booster:
    a, b, ya, yb = train_test_split(
        pd.DataFrame(x_tr), y_tr, test_size=0.2, random_state=seed, stratify=y_tr
    )
    return train_lightgbm(a, ya, b, yb, params={**DEFAULT_PARAMS, "seed": seed})


def _scores(model: lightgbm.Booster, x: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(pd.DataFrame(x)))


def _recall_at(scores: np.ndarray, y: np.ndarray, thr: float) -> float:
    return float((scores > thr)[y == 1].mean())


def _fpr_at(scores: np.ndarray, y: np.ndarray, thr: float) -> float:
    return float((scores > thr)[y == 0].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="brute-force", choices=list(DAYS))
    ap.add_argument("--budget", type=int, default=200, help="pseudo-labels per class")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    settings = get_settings()
    d2017 = settings.ids_data_dir
    src = pd.read_csv(d2017 / "Tuesday-WorkingHours.csv", low_memory=False, skipinitialspace=True)
    src.columns = src.columns.str.strip()
    src = canonical_columns(src)
    if len(src) > 100_000:
        src = src.sample(100_000, random_state=args.seed).reset_index(drop=True)

    tgt = load_2018_day(d2017.parent / "cicids2018" / f"{DAYS[args.family]}.csv")
    is_atk = tgt["label"].str.upper() != "BENIGN"
    ben = tgt[~is_atk].sample(min((~is_atk).sum(), 40_000), random_state=args.seed)
    atk = tgt[is_atk].sample(min(is_atk.sum(), 40_000), random_state=args.seed)
    tgt = pd.concat([ben, atk]).reset_index(drop=True)
    x17, x18, y17, y18, _ = shared_feature_xy(src, tgt)
    y17a, y18a = y17.to_numpy(), y18.to_numpy()

    pool_idx, test_idx = train_test_split(
        np.arange(len(x18)), test_size=0.6, random_state=args.seed, stratify=y18a
    )
    median18 = np.nanmedian(x18.iloc[pool_idx].to_numpy(dtype=float), axis=0)

    def fill(frame: pd.DataFrame) -> np.ndarray:
        v = frame.to_numpy(dtype=float)
        return np.where(np.isnan(v), median18, v)

    src_x, target_all = fill(x17), fill(x18)
    x_test, y_test = target_all[test_idx], y18a[test_idx]
    pool_ben = pool_idx[y18a[pool_idx] == 0]
    cal_idx = pool_ben[: len(pool_ben) // 2]
    # Everything the method may look at, unlabelled: the adaptation pool minus the flows
    # reserved for calibration. Ground truth for these is read ONLY to score the experiment.
    adapt_idx = np.setdiff1d(pool_idx, cal_idx)

    print(f"family={args.family}  pseudo-labels={args.budget}/class  alpha={args.alpha}")
    print(f"adaptation pool: {len(adapt_idx)} unlabelled   test: {len(test_idx)}")
    print()
    print(
        f"{'seed':>5} {'base r':>7} {'self r':>7} {'delta':>7}"
        f" {'base AUC':>9} {'self AUC':>9} {'pseudo prec':>12}"
    )

    rows: dict[str, list[float]] = {"base": [], "self": [], "auc0": [], "auc1": [], "prec": []}
    for off in range(args.seeds):
        run_seed = args.seed + off

        # --- baseline: source-only model, target-benign-calibrated threshold -------------
        base = _fit(src_x, y17a, run_seed)
        s_cal0 = _scores(base, target_all[cal_idx])
        s_test0 = _scores(base, x_test)
        thr0 = bagged_threshold(s_cal0, args.alpha, seed=run_seed)
        r0 = _recall_at(s_test0, y_test, thr0)
        auc0 = float(roc_auc_score(y_test, s_test0))

        # --- self-training: the source model's own ranking supplies the labels -----------
        s_adapt = _scores(base, target_all[adapt_idx])
        order = np.argsort(-s_adapt, kind="stable")
        n = min(args.budget, len(order) // 2)
        pseudo_atk = adapt_idx[order[:n]]  # most suspicious -> pseudo-attack
        pseudo_ben = adapt_idx[order[-n:]]  # least suspicious -> pseudo-benign
        take = np.concatenate([pseudo_atk, pseudo_ben])
        pseudo_y = np.concatenate([np.ones(n, dtype=np.int64), np.zeros(n, dtype=np.int64)])
        # Ground truth used for reporting only — never fed to the model.
        precision = float((y18a[pseudo_atk] == 1).mean())

        model = _fit(
            np.vstack([src_x, target_all[take]]),
            np.concatenate([y17a, pseudo_y]),
            run_seed,
        )
        s_cal1 = _scores(model, target_all[cal_idx])
        s_test1 = _scores(model, x_test)
        thr1 = bagged_threshold(s_cal1, args.alpha, seed=run_seed)
        r1 = _recall_at(s_test1, y_test, thr1)
        auc1 = float(roc_auc_score(y_test, s_test1))

        rows["base"].append(r0)
        rows["self"].append(r1)
        rows["auc0"].append(auc0)
        rows["auc1"].append(auc1)
        rows["prec"].append(precision)
        print(
            f"{run_seed:>5} {r0:>7.3f} {r1:>7.3f} {r1 - r0:>+7.3f}"
            f" {auc0:>9.4f} {auc1:>9.4f} {precision:>12.3f}"
        )

    print()
    for name, vals in rows.items():
        a = np.asarray(vals)
        print(f"  {name:>5}: mean {a.mean():.4f}  std {a.std(ddof=1):.4f}  min {a.min():.3f}")
    delta = np.asarray(rows["self"]) - np.asarray(rows["base"])
    wins = int((delta > 0.01).sum())
    print()
    print(
        f"  self-training beat the baseline on {wins}/{len(delta)} seeds"
        f"  (mean delta {delta.mean():+.3f})"
    )
    fpr = _fpr_at(s_test1, y_test, thr1)
    print(f"  final FPR check (last seed): {fpr:.4f} against alpha={args.alpha}")


if __name__ == "__main__":
    main()
