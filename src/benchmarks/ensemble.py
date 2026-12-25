"""Forecast combination of the four quantile learners.

Equal-weight mean of every quantile over the reference model, linear quantile regression, LightGBM and the
quantile neural network, separately per seed and with or without news. The combined quantiles are sorted and
later calibrated like those of any single model. No further training.

Runs: ensemble-news, ensemble-nonews

Usage:
    python src/benchmarks/ensemble.py
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from sessions import tickers_with

MEMBERS = {"news": ["news", "lqr-news", "lgbm-news", "qnn-news"],
           "nonews": ["nonews", "lqr-nonews", "lgbm-nonews", "qnn-nonews"]}


def combine(args):
    tk, seeds, preds_dir, out_dir = args
    for arm, members in MEMBERS.items():
        for s in seeds:
            frames = [pd.read_parquet(C.pred_file(preds_dir, tk, C.run_name(m, s))) for m in members]
            frames = [f.assign(Date=pd.to_datetime(f["Date"])).set_index("Date").sort_index() for f in frames]
            idx = frames[0].index
            for f in frames[1:]:
                idx = idx.intersection(f.index)
            out = frames[0].loc[idx].copy()
            out[C.QCOLS] = np.sort(np.mean([f.loc[idx, C.QCOLS].to_numpy(float) for f in frames], axis=0), axis=1)
            out.reset_index().to_parquet(C.pred_file(out_dir, tk, C.run_name(f"ensemble-{arm}", s)), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default=",".join(map(str, C.SEEDS)))
    ap.add_argument("--preds-dir", default=C.PREDS_DIR)
    ap.add_argument("--out-dir", default="", help="default: --preds-dir")
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    out_dir = args.out_dir or args.preds_dir
    os.makedirs(out_dir, exist_ok=True)
    tks = tickers_with(args.preds_dir, C.run_name("qnn-news", seeds[0]))
    with Pool(args.workers) as pool:
        pool.map(combine, [(tk, seeds, args.preds_dir, out_dir) for tk in tks])
    print(f"[ensemble] {len(tks)} stocks x {len(seeds)} seeds, with and without news -> {out_dir}")


if __name__ == "__main__":
    main()
