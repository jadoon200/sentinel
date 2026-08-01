"""Is the few-shot recall spread a model problem or a threshold problem?

`docs/EVAL.md` reports few-shot recall at 1% FPR as 0.948 +/- 0.103 with one seed at 0.742,
and asserts the ranking is stable while the calibrated threshold is not. The label-efficiency
sweep hints the same way: recall at N=200 (0.943 +/- 0.114) is *worse* than at N=100
(1.000 +/- 0.000), and a model given more labels should not get worse.

This separates the two. For each seed it reports, on the same fitted model and the same test
split:

  - **AUC** — threshold-free ranking quality.
  - **naive** — recall at `np.quantile(benign_cal, 1 - alpha)`, what the sweep uses today.
  - **conformal** — recall at the split-conformal order statistic `ceil((n+1)(1-alpha))`,
    the finite-sample-valid threshold the project already implements in `ids/conformal.py`
    but does not use in this evaluation.
  - **bagged** — recall at the mean of the naive quantile over bootstrap resamples of the
    calibration set, which attacks the *estimator's* variance directly.

If AUC is tight while the recall columns swing, the spread is threshold placement and the fix
belongs in calibration, not in the model.

Usage: python scripts/diagnose_threshold_variance.py --family brute-force --budget 50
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


def thr_naive(cal: np.ndarray, alpha: float) -> float:
    return float(np.quantile(cal, 1 - alpha))


def thr_conformal(cal: np.ndarray, alpha: float) -> float:
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest calibration score.

    Guarantees P(benign scored above threshold) <= alpha in finite samples, unlike the plain
    empirical quantile. Slightly more conservative, so it trades a little recall for a
    false-positive rate that is actually the one advertised.
    """
    s = np.sort(cal)
    n = len(s)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    return float(s[min(k, n) - 1])


def thr_bagged(cal: np.ndarray, alpha: float, b: int = 200, seed: int = 0) -> float:
    """Mean of the empirical quantile over bootstrap resamples of the calibration set.

    The tail quantile is estimated from few points, so a single draw is noisy; averaging the
    estimator over resamples reduces its variance without needing more data.
    """
    rng = np.random.default_rng(seed)
    n = len(cal)
    qs = [float(np.quantile(cal[rng.integers(0, n, n)], 1 - alpha)) for _ in range(b)]
    return float(np.mean(qs))


def _recall(scores: np.ndarray, y: np.ndarray, thr: float) -> float:
    return float((scores > thr)[y == 1].mean())


def _fpr(scores: np.ndarray, y: np.ndarray, thr: float) -> float:
    return float((scores > thr)[y == 0].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="brute-force", choices=list(DAYS))
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    settings = get_settings()
    d2017 = settings.ids_data_dir
    # Same source slice and cap as scripts/eval_label_efficiency.py, so the numbers here are
    # comparable to the sweep this is diagnosing rather than a differently-built experiment.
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
    pool_atk = pool_idx[y18a[pool_idx] == 1]
    cal_idx = pool_ben[: len(pool_ben) // 2]
    select_ben = pool_ben[len(pool_ben) // 2 :]

    print(f"family={args.family}  N={args.budget}  alpha={args.alpha}")
    print(f"calibration benign flows: {len(cal_idx)}   test flows: {len(test_idx)}")
    print()
    print(f"{'seed':>5} {'AUC':>7} {'naive':>8} {'conformal':>10} {'bagged':>8} {'fpr(naive)':>11}")

    rows: dict[str, list[float]] = {"auc": [], "naive": [], "conformal": [], "bagged": []}
    for off in range(args.seeds):
        run_seed = args.seed + off
        rng = np.random.default_rng(run_seed)
        n_attack = args.budget // 2
        take = np.concatenate(
            [
                rng.choice(pool_atk, n_attack, replace=False),
                rng.choice(select_ben, args.budget - n_attack, replace=False),
            ]
        )
        model = _fit(
            np.vstack([src_x, target_all[take]]),
            np.concatenate([y17a, y18a[take]]),
            run_seed,
        )
        s_test = _scores(model, x_test)
        s_cal = _scores(model, target_all[cal_idx])
        auc = float(roc_auc_score(y_test, s_test))
        t_n, t_c, t_b = (
            thr_naive(s_cal, args.alpha),
            thr_conformal(s_cal, args.alpha),
            thr_bagged(s_cal, args.alpha, seed=run_seed),
        )
        r_n, r_c, r_b = (
            _recall(s_test, y_test, t_n),
            _recall(s_test, y_test, t_c),
            _recall(s_test, y_test, t_b),
        )
        rows["auc"].append(auc)
        rows["naive"].append(r_n)
        rows["conformal"].append(r_c)
        rows["bagged"].append(r_b)
        print(
            f"{run_seed:>5} {auc:>7.4f} {r_n:>8.3f} {r_c:>10.3f} {r_b:>8.3f}"
            f" {_fpr(s_test, y_test, t_n):>11.4f}"
        )

    print()
    for name, vals in rows.items():
        a = np.asarray(vals)
        print(f"  {name:>9}: mean {a.mean():.4f}  std {a.std(ddof=1):.4f}  min {a.min():.3f}")


if __name__ == "__main__":
    main()
