"""Sample composition, returns by news condition and corpus statistics.

Sample: dates and stock-sessions per split and the share with eligible pre-open news and with event news.
Returns: test sessions by news condition, with the standard deviation of the return and the share of moves
beyond 5%. Corpus: unique articles of 2010-2025 after filtering, the share without a usable body and the
share published before the open of a trading day.

Usage:
    python src/data_summary.py
"""
import argparse
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import config as C
from news_features import OPEN_SECONDS, article_id, read_articles
from sessions import save_csv

TAG_RE = re.compile(r"<[^>]+>")
FLAGS = {"has_news": "with news", "ev_hi": "event", "ev_earn": "earnings", "ev_analyst": "analyst",
         "ev_corp": "corporate", "ev_macro": "regulatory/macro"}


def session_table(data, news_dir):
    """One row per stock-session of the dataset: split, return and the news flags."""
    b = torch.load(data, weights_only=False)
    d = pd.DataFrame({"ticker": np.asarray(b["tickers"])[b["stock_id"].numpy()], "Date": pd.to_datetime(b["dates"]),
                      "split": b["split"], "y": b["y"].numpy()})
    nw = pd.concat([pd.read_parquet(C.news_file(news_dir, t), columns=["Date", *FLAGS]).assign(ticker=t)
                    for t in b["tickers"]])
    d = d.merge(nw.assign(Date=pd.to_datetime(nw["Date"])), on=["ticker", "Date"], how="left")
    d[list(FLAGS)] = d[list(FLAGS)].fillna(0.0) > 0
    return d.rename(columns=FLAGS)


def corpus_job(args):
    """(id, has a body, published before the open, New York date) of one stock's articles."""
    tk, benzinga_dir = args
    r = [(article_id(a), bool(TAG_RE.sub(" ", str(a.get("body") or "")).strip()), str(a["published"]))
         for a in read_articles(benzinga_dir, tk)
         if str(a.get("title") or "").strip() and "2010" <= str(a.get("published") or "")[:4] <= "2025"]
    d = pd.DataFrame(r, columns=["id", "body", "published"])
    et = pd.to_datetime(d.pop("published"), utc=True).dt.tz_convert("America/New_York")
    return d.assign(second=et.dt.hour * 3600 + et.dt.minute * 60 + et.dt.second,
                    date=et.dt.tz_localize(None).dt.normalize())


def corpus_table(tickers, benzinga_dir, workers):
    """Unique filtered articles of the panel stocks."""
    with Pool(workers) as pool:
        return pd.concat(pool.map(corpus_job, [(t, benzinga_dir) for t in tickers])).drop_duplicates("id")


def trading_days(prices_dir):
    return set(pd.to_datetime(pd.read_csv(f"{prices_dir}/gspc.csv", usecols=["Date"])["Date"]).dt.normalize())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=C.DATASET)
    ap.add_argument("--news-dir", default=C.NEWS_DIR)
    ap.add_argument("--benzinga-dir", default=C.BENZINGA_DIR)
    ap.add_argument("--prices-dir", default=C.PRICES_DIR)
    ap.add_argument("--out-dir", default=C.RESULTS_DIR)
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    args = ap.parse_args()
    d = session_table(args.data, args.news_dir)
    comp = pd.DataFrame([{"split": s, "dates": g["Date"].nunique(), "stock-sessions": len(g),
                          "with news%": 100 * g["with news"].mean(), "with event%": 100 * g["event"].mean()}
                         for s, g in d.groupby("split", sort=False)])
    print(f"\n[summary] sample: {d['ticker'].nunique()} stocks")
    print(comp.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    t = d[d["split"] == "test"]
    rows = {"No news": ~t["with news"], "News, no event": t["with news"] & ~t["event"], "Event": t["event"],
            **{f"  {c}": t[c] for c in list(FLAGS.values())[2:]}}
    ret = pd.DataFrame([{"session type": k, "stock-sessions": int(m.sum()), "std%": 100 * t.loc[m, "y"].std(),
                         "large moves%": 100 * (t.loc[m, "y"].abs() > np.log(1.05)).mean()} for k, m in rows.items()])
    print("\n[summary] returns by news condition")
    print(ret.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    sd = t.groupby(["ticker", "event"])["y"].std().unstack().dropna()
    print(f"returns are more dispersed on event sessions for {int((sd[True] > sd[False]).sum())} of {len(sd)} stocks")
    save_csv(comp, args.out_dir, "sample.csv"); save_csv(ret, args.out_dir, "returns_by_news.csv")

    a = corpus_table(d["ticker"].unique(), args.benzinga_dir, args.workers)
    pre = a["date"].isin(trading_days(args.prices_dir)) & (a["second"] < OPEN_SECONDS)
    print(f"\n[summary] corpus: {len(a):,} unique articles, {100 * (1 - a['body'].mean()):.1f}% without a body, "
          f"{100 * pre.mean():.1f}% published before the open of a trading day")


if __name__ == "__main__":
    main()
