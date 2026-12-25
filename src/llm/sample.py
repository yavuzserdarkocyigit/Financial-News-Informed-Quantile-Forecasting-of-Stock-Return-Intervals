"""Stratified sample of the language-model comparison.

    stocks       12 per quintile of the 2018-2019 share of sessions with news, SPY excluded (60 stocks)
    test         100 dates shared by all stocks, allocated to the test years in proportion to trading days
    validation   100 random 2018-2019 sessions per stock, used for calibration only

Output: sample.parquet, one row per stock-session. The sampled stocks are listed in data/llm_tickers.txt.

Usage:
    python src/llm/sample.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from sessions import load_preds, tickers_with


def session_news(news_dir, tk):
    d = pd.read_parquet(C.news_file(news_dir, tk), columns=["Date", "has_news", "ev_hi"])
    return d.set_index(pd.to_datetime(d["Date"])).drop(columns="Date")


def draw_stocks(tickers, news_dir, per_group, rng):
    share = pd.Series({t: session_news(news_dir, t).loc["2018-01-01":"2019-12-31", "has_news"].mean() for t in tickers})
    group = pd.qcut(share.rank(method="first"), 5, labels=False)
    return {t: g + 1 for g in range(5) for t in rng.choice(group.index[group == g].to_numpy(), per_group, replace=False)}


def draw_dates(common, n, rng):
    """n dates, allocated to years in proportion to their trading days (largest remainders)."""
    common = pd.Series(sorted(common))
    years = common.dt.year.value_counts().sort_index()
    quota = n * years / years.sum()
    k = np.floor(quota).astype(int)
    k[(quota - k).sort_values(ascending=False).index[:n - k.sum()]] += 1
    return sorted(pd.Timestamp(x) for y, m in k.items()
                  for x in rng.choice(common[common.dt.year == y].to_numpy(), m, replace=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--stocks-per-group", type=int, default=12)
    ap.add_argument("--test-days", type=int, default=100)
    ap.add_argument("--val-days", type=int, default=100)
    ap.add_argument("--preds-dir", default=C.PREDS_DIR)
    ap.add_argument("--news-dir", default=C.NEWS_DIR)
    ap.add_argument("--llm-dir", default=C.LLM_DIR)
    args = ap.parse_args()
    rng, run = np.random.default_rng(args.seed), C.run_name("news", C.SEEDS[0])
    tickers = [t for t in tickers_with(args.preds_dir, run) if t != "SPY"]
    group = draw_stocks(tickers, args.news_dir, args.stocks_per_group, rng)
    preds = {t: load_preds(C.pred_file(args.preds_dir, t, run)) for t in group}
    test_dates = draw_dates(set.intersection(*(set(t["Date"]) for _, t in preds.values())), args.test_days, rng)
    parts = []
    for tk, (v, t) in preds.items():
        val_dates = sorted(rng.choice(v["Date"].to_numpy(), min(args.val_days, len(v)), replace=False))
        nw = session_news(args.news_dir, tk)
        for split, d, dates in (("test", t, test_dates), ("val", v, val_dates)):
            s = d.set_index("Date").loc[dates, ["y"]].join(nw)
            parts.append(s.rename_axis("Date").reset_index().assign(ticker=tk, split=split, group=group[tk]))
    S = pd.concat(parts, ignore_index=True)
    S["event"] = S.pop("ev_hi").fillna(0) > 0
    S["has_news"] = S["has_news"].fillna(0) > 0
    os.makedirs(args.llm_dir, exist_ok=True)
    S.to_parquet(os.path.join(args.llm_dir, "sample.parquet"), index=False)
    T = S[S["split"] == "test"]
    print(f"[sample] {len(group)} stocks x {T['Date'].nunique()} test dates: {len(T):,} test sessions "
          f"({int(T['event'].sum())} event) and {len(S) - len(T):,} validation sessions")
    print("stocks: " + " ".join(sorted(group)))


if __name__ == "__main__":
    main()
