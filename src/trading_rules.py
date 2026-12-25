"""Sentiment-based long-short rules.

Each day the rule is long stocks with positive and short stocks with negative news sentiment (sign), or long the
top and short the bottom quintile (quintile), equally weighted within each leg.
    Panel A   pre-open news of day d: close-to-close, overnight gap and open-to-close return of day d. Only
              the last can be earned after the news is known.
    Panel B   news published between 09:30 and 15:45 ET on day d, positions opened at the close of d.
Days need at least five stocks per leg and, for quintiles, 25 eligible stocks. Stocks are screened only on prices
known when the position is opened. Returns are gross, in basis points per day.

Usage:
    python src/trading_rules.py
"""
import argparse
import os
import sqlite3
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
from news_features import collect_articles
from paired_stats import boot_idx
from sessions import save_csv

OPEN, ENTRY = 9 * 3600 + 30 * 60, 15 * 3600 + 45 * 60
RETURNS = {"A": ["close-to-close", "overnight gap", "open-to-close"],
           "B": ["same-day open-to-close", "overnight", "next close-to-close"]}
TRADABLE = {"A": "open-to-close", "B": "overnight"}


def prices(tk, prices_dir):
    """Adjusted open and close, and whether the session has a valid price bar."""
    px = pd.read_csv(os.path.join(prices_dir, f"{tk.lower()}.csv"))
    px["Date"] = pd.to_datetime(px["Date"]).dt.normalize()
    px = px.sort_values("Date").drop_duplicates("Date", keep="last").set_index("Date")
    px = px[["Open", "High", "Low", "Close", "Adj Close"]].apply(pd.to_numeric, errors="coerce")
    close = px["Adj Close"]
    return px["Open"] * close / px["Close"], close, px["High"] > px["Low"], px["Open"] > 0


def panel_a(args):
    tk, prices_dir, news_dir, _ = args
    op, close, moved, has_open = prices(tk, prices_dir)
    d = pd.DataFrame({"close-to-close": close / close.shift(1) - 1, "overnight gap": op / close.shift(1) - 1,
                      "open-to-close": close / op - 1})[moved.shift(1, fill_value=False) & has_open]
    nw = pd.read_parquet(C.news_file(news_dir, tk), columns=["Date", "has_news", "title_pos", "title_neg", "sent_signed"])
    d = d.join(nw.set_index(pd.to_datetime(nw["Date"])).drop(columns="Date"), how="inner")
    d = d[d["has_news"] > 0].assign(headline=lambda x: x["title_pos"] - x["title_neg"], full=lambda x: x["sent_signed"])
    return d[RETURNS["A"] + ["headline", "full"]].dropna(subset=RETURNS["A"]).rename_axis("Date").reset_index()


def panel_b(args):
    """Returns after day d, and the day's articles published between the open and 15:45."""
    tk, prices_dir, _, benzinga_dir = args
    op, close, moved, has_open = prices(tk, prices_dir)
    op = op.where(has_open)
    r = pd.DataFrame({"same-day open-to-close": close / op - 1, "overnight": op.shift(-1) / close - 1,
                      "next close-to-close": close.shift(-1) / close - 1})[moved & has_open].dropna()
    art = collect_articles(benzinga_dir, tk)
    if art.empty:
        return None
    et = pd.to_datetime(art["published"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
    sec = et.dt.hour * 3600 + et.dt.minute * 60 + et.dt.second
    art["Date"] = et.dt.tz_localize(None).dt.normalize()
    art = art.loc[(sec >= OPEN) & (sec < ENTRY) & (art["bid"] > 0), ["Date", "bid"]]
    return art.merge(r.rename_axis("Date").reset_index(), on="Date").assign(ticker=tk)


def article_sentiment(db_path):
    con = sqlite3.connect(db_path)
    s = pd.read_sql("SELECT benzinga_id AS bid, title_negative, title_positive, title_sentiment, body_sentiment "
                    "FROM scores", con)
    con.close()
    s["bid"] = pd.to_numeric(s["bid"], errors="coerce")
    s = s.dropna(subset=["bid"]).astype({"bid": "int64"}).drop_duplicates("bid")
    return pd.DataFrame({"bid": s["bid"], "headline": s["title_positive"] - s["title_negative"],
                         "full": (s["title_sentiment"] + s["body_sentiment"]) / 2})


def long_short(d, signal, ret, rule):
    """Daily return of the long minus the short leg."""
    if rule == "sign":
        short, long_ = d[signal] < 0, d[signal] > 0
    else:
        g = d.groupby("Date")[signal]
        rank, enough = g.rank(pct=True), g.transform("size") >= 25
        short, long_ = (rank <= 0.2) & enough, (rank > 0.8) & enough
    legs = [d[m].groupby("Date")[ret].agg(["mean", "size"]) for m in (long_, short)]
    x = legs[0].join(legs[1], lsuffix="_long", rsuffix="_short", how="inner")
    x = x[(x["size_long"] >= 5) & (x["size_short"] >= 5)]
    return (x["mean_long"] - x["mean_short"]).dropna()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tickers-file", default=C.TICKERS_FILE)
    ap.add_argument("--panels", default="A,B")
    ap.add_argument("--prices-dir", default=C.PRICES_DIR)
    ap.add_argument("--news-dir", default=C.NEWS_DIR)
    ap.add_argument("--benzinga-dir", default=C.BENZINGA_DIR)
    ap.add_argument("--finbert-db", default=C.FINBERT_DB)
    ap.add_argument("--out-dir", default=C.RESULTS_DIR)
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    args = ap.parse_args()
    jobs = [(tk, args.prices_dir, args.news_dir, args.benzinga_dir) for tk in C.read_tickers(args.tickers_file)]
    rows = []
    for name in args.panels.split(","):
        with Pool(args.workers) as pool:
            d = pd.concat(pool.map(panel_a if name == "A" else panel_b, jobs), ignore_index=True)
        if name == "B":                                          # articles -> stock-days
            d = d.merge(article_sentiment(args.finbert_db), on="bid")
            d = d.groupby(["ticker", "Date"])[RETURNS["B"] + ["headline", "full"]].mean().reset_index()
        d = d[(d["Date"] > C.VAL_END) & (d["Date"] <= C.TEST_END)]
        for signal in ("headline", "full"):
            for rule in ("sign", "quintile"):
                for ret in RETURNS[name]:
                    x = 1e4 * long_short(d, signal, ret, rule)
                    boot = [x.to_numpy()[i].mean() for i in boot_idx(len(x), 21, 2000, np.random.default_rng(0))]
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    rows.append({"panel": name, "sentiment": signal, "rule": rule, "return": ret, "bp_per_day": x.mean(),
                                 "ci_lo": lo, "ci_hi": hi, "days": len(x),
                                 "break_even_bp": x.mean() / 4 if ret == TRADABLE[name] and x.mean() > 0 else np.nan})
    T = pd.DataFrame(rows)
    print("\n[trading] gross long-short returns, 2020-2025")
    print(T.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    save_csv(T, args.out_dir, "trading_rules.csv")


if __name__ == "__main__":
    main()
