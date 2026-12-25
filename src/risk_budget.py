"""Risk-budget exercise.

Every day the same total loss reserve is split across the stocks of an equally weighted long or short book in
proportion to a forecaster's predicted loss; the total is that of the no-news model. The uncovered loss of a
stock is the part of its realized loss that exceeds its reserve, in basis points of the position. Forecasters:
the news-aware and no-news models (seed-averaged 95% bounds) and the volatility of the last 20 returns.
C-C uses the close-to-close models, O-C the open-to-close models issued after the open.

Usage:
    python src/risk_budget.py
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
from paired_stats import boot_idx
from sessions import add_common_args, available, bounds, load_preds, news_flags, save_csv, tickers_with

TARGETS = {"C-C": ("news", "nonews"), "O-C": ("oc-news", "oc-nonews")}
METHODS = ["news", "nonews", "vol20"]
SCOPES = [("All", lambda d: np.ones(len(d), bool)), ("Event", lambda d: d["event"].to_numpy()),
          ("News", lambda d: d["news"].to_numpy()), ("No news", lambda d: ~d["news"].to_numpy())]


def stock_job(args):
    tk, arms, seeds, preds_dir, news_dir = args
    p = pd.read_parquet(C.pred_file(preds_dir, tk, C.run_name(arms[0], seeds[0])), columns=["Date", "y"])
    ret = pd.Series(np.expm1(p["y"].to_numpy(float)), index=pd.to_datetime(p["Date"])).sort_index()
    vol = ret.rolling(20).std().shift(1)
    runs = {(a, s): load_preds(C.pred_file(preds_dir, tk, C.run_name(a, s))) for a in arms for s in seeds}
    dates = pd.DatetimeIndex(runs[(arms[0], seeds[0])][1]["Date"])
    d = pd.DataFrame({"ret": ret.reindex(dates), "vol20": vol.reindex(dates)}, index=dates)
    d = d.join(news_flags(tk, dates, news_dir))
    for arm, name in zip(arms, METHODS):
        for stage in ("cal", "raw"):
            b = np.mean([bounds(*runs[(arm, s)], "p95", stage) for s in seeds], axis=0)
            d[f"{name}|{stage}|long"] = np.clip(-np.expm1(b[0]), 0, None)            # predicted loss per position
            d[f"{name}|{stage}|short"] = np.clip(np.expm1(b[1]), 0, None)
    return d.rename_axis("Date").reset_index()


def uncovered(d, stage, book):
    """Loss beyond the reserve (bp) of every stock-session and method; same total reserve per day."""
    cols = {"vol20": "vol20", **{m: f"{m}|{stage}|{book}" for m in ("news", "nonews")}}
    mean = d.groupby("Date")[list(cols.values())].transform("mean")
    loss = d["ret"] * (-1 if book == "long" else 1)
    return pd.DataFrame({m: 1e4 * (loss - d[c] / mean[c] * mean[cols["nonews"]]).clip(lower=0) for m, c in cols.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_args(ap)
    args = ap.parse_args()
    rows = []
    for target, arms in TARGETS.items():
        if len(available(arms, args.seeds, args.preds_dir)) < 2:
            print(f"[risk] no predictions for {target}, skipped"); continue
        jobs = [(tk, arms, args.seeds, args.preds_dir, args.news_dir)
                for tk in tickers_with(args.preds_dir, C.run_name(arms[0], args.seeds[0]))]
        with Pool(args.workers) as pool:
            d = pd.concat(pool.map(stock_job, jobs), ignore_index=True).dropna().reset_index(drop=True)
        for book in ("long", "short"):
            for stage in ("cal", "raw"):
                u = uncovered(d, stage, book)
                for scope, sel in SCOPES:
                    m = sel(d)
                    g = u[m].groupby(d.loc[m, "Date"]).mean()
                    diff = (g["news"] - g["nonews"]).to_numpy()
                    boot = [diff[i].mean() for i in boot_idx(len(diff), 21, 2000, np.random.default_rng(0))]
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    rows.append({"target": target, "book": book, "intervals": stage.upper(), "scope": scope,
                                 **g[METHODS].mean(), "news_vs_nonews%": 100 * diff.mean() / g["nonews"].mean(),
                                 "diff_bp": diff.mean(), "ci_lo": lo, "ci_hi": hi})
    T = pd.DataFrame(rows)
    print(f"\n[risk] uncovered loss in bp of the position, seeds {args.seeds}")
    print(T.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    save_csv(T, args.out_dir, "risk_budget.csv")


if __name__ == "__main__":
    main()
