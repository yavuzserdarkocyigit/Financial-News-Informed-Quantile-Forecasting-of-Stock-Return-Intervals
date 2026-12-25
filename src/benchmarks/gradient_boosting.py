"""LightGBM quantile regression on the last session's features.

One booster per quantile level, pooled over stocks, with early stopping on the validation pinball loss.
Crossed quantiles are sorted. The fit is deterministic; the forecasts are written under every seed name.

Runs: lgbm-news, lgbm-nonews

Usage:
    python src/benchmarks/gradient_boosting.py
    python src/benchmarks/gradient_boosting.py --no-news
"""
import argparse
import os
import sys

import lightgbm as lgb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from train import load_dataset, save_predictions

PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
ROUNDS, PATIENCE = 3000, 100


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=C.DATASET)
    ap.add_argument("--no-news", action="store_true")
    ap.add_argument("--stocks", type=int, default=0, help="use only the first N stocks (quick run)")
    ap.add_argument("--seeds", default=",".join(map(str, C.SEEDS)), help="seed names the forecasts are written under")
    ap.add_argument("--preds-dir", default=C.PREDS_DIR)
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    args = ap.parse_args()
    blob = load_dataset(args.data, args.stocks)
    X = blob["Xp"][:, -1].float().numpy()
    if not args.no_news:
        X = np.concatenate([X, blob["Xn"][:, -1].float().numpy()], axis=1)
    y = 100 * blob["y"].numpy().astype(np.float64)
    tr, va = blob["split"] == "train", blob["split"] == "val"
    P = np.zeros((len(y), len(C.QUANTILES)))
    for j, q in enumerate(C.QUANTILES):
        dtr = lgb.Dataset(X[tr], y[tr])
        b = lgb.train({**PARAMS, "alpha": q, "num_threads": args.workers}, dtr, num_boost_round=ROUNDS,
                      valid_sets=[lgb.Dataset(X[va], y[va], reference=dtr)],
                      callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
        P[:, j] = b.predict(X, num_iteration=b.best_iteration)
        print(f"  quantile {q:<5} trees {b.best_iteration:>4}  validation pinball "
              f"{b.best_score['valid_0']['quantile'] / 100:.6f}", flush=True)
    arm = "lgbm-nonews" if args.no_news else "lgbm-news"
    save_predictions(blob, np.sort(P, axis=1) / 100, args.preds_dir,
                     [C.run_name(arm, s) for s in args.seeds.split(",")])


if __name__ == "__main__":
    main()
