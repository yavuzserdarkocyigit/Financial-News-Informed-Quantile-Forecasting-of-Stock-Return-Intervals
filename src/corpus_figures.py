"""Descriptive figures of the news corpus.

    tokens          article-body length in FinBERT tokens, on a random sample of articles
    time            publication time in half-hour bins (US Eastern)
    coverage        share of stock-sessions with news and with event news, by year
    concentration   concentration of test-period articles across stocks

Usage:
    python src/corpus_figures.py --figs tokens,time,coverage,concentration
"""
import argparse
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from data_collection.finbert_scores import clean_body
from data_summary import corpus_table, session_table, trading_days
from news_features import OPEN_SECONDS, article_id, read_articles
from plotting import BLUE, ORANGE, save

INK = "#52514e"
CLOSE_SECONDS = 16 * 3600


def tokens(args):
    """Reservoir sample of the unique articles, tokenized without truncation."""
    from transformers import AutoTokenizer
    rng, seen, sample = random.Random(2026), set(), []
    for tk in C.read_tickers(args.tickers_file):
        for a in read_articles(args.benzinga_dir, tk):
            bid = article_id(a)
            if bid in seen or not str(a.get("title") or "").strip() or not "2010" <= str(a.get("published"))[:4] <= "2025":
                continue
            seen.add(bid)
            if len(sample) < args.sample:
                sample.append(a.get("body"))
            elif (j := rng.randrange(len(seen))) < args.sample:
                sample[j] = a.get("body")
    bodies = [b for b in map(clean_body, sample) if b]
    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    n = np.array([len(x) for i in range(0, len(bodies), 2000)
                  for x in tok(bodies[i:i + 2000], truncation=False, verbose=False)["input_ids"]])
    print(f"\n[corpus] {len(sample):,} sampled articles, {len(n):,} with a body: median {np.median(n):.0f} tokens, "
          f"{100 * (n <= 512).mean():.1f}% within 512 tokens")
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.hist(np.clip(n, 0, 1499), bins=np.arange(0, 1525, 25), color=BLUE, edgecolor="white", linewidth=0.6,
            weights=np.full(len(n), 100 / len(n)))
    for v, lab in ((256, "256"), (512, "512 (FinBERT limit)")):
        ax.axvline(v, color="black", lw=0.9, ls="--")
        ax.text(v + 12, ax.get_ylim()[1] * 0.92, lab, fontsize=8.5, va="top")
    ax.set(xlim=(0, 1500), xlabel="Article body length (FinBERT tokens; last bin includes longer bodies)",
           ylabel="Articles with a body (%)")
    ax.grid(axis="x", visible=False)
    save(fig, args.out_dir, "body_tokens")


def time(args):
    a = corpus_table(C.read_tickers(args.tickers_file), args.benzinga_dir, args.workers)
    trading, s = a["date"].isin(trading_days(args.prices_dir)), a["second"]
    share = {"Before the open": trading & (s < OPEN_SECONDS),
             "Regular trading hours": trading & (s >= OPEN_SECONDS) & (s < CLOSE_SECONDS),
             "After the close": trading & (s >= CLOSE_SECONDS)}
    pct = 100 * np.bincount((s // 1800).astype(int), minlength=48) / len(a)
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.axvspan(9.5, 16, color="#f1f0ec", lw=0, zorder=0)
    ax.bar(np.arange(48) / 2 + 0.25, pct, 0.5, color=BLUE, edgecolor="white", linewidth=0.6)
    top = pct.max() * 1.18
    for v, lab in ((9.5, "open"), (16, "close")):
        ax.axvline(v, color="black", lw=0.9, ls="--")
        ax.text(v + 0.1, top * 0.97, lab, fontsize=8.5, va="top")
    for x, (lab, m) in zip((4.75, 12.75, 20), share.items()):
        print(f"[corpus] {lab.lower()} on a trading day: {100 * m.mean():.1f}%")
        ax.text(x, top * 0.8, f"{lab}\n{100 * m.mean():.1f}%", ha="center", fontsize=8.5)
    ax.set(xlim=(0, 24), ylim=(0, top), xticks=range(0, 25, 3), xticklabels=[f"{h:02d}:00" for h in range(0, 25, 3)],
           xlabel="Publication time (U.S. Eastern Time, half-hour bins)", ylabel="Articles (%)")
    ax.grid(axis="x", visible=False)
    save(fig, args.out_dir, "time_of_day")


def coverage(args):
    d = session_table(args.data, args.news_dir)
    g = 100 * d.groupby(d["Date"].dt.year)[["with news", "event"]].mean()
    print("\n[corpus] stock-sessions with news by year (%)")
    print(g.round(1).T.to_string())
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.axvspan(2017.5, 2019.5, color="#f1f0ec", lw=0, zorder=0)
    for x, lab in ((2013.5, "Training"), (2018.5, "Validation"), (2022.5, "Test")):
        ax.text(x, 26, lab, ha="center", fontsize=8.5, color=INK)
    ax.plot(g.index, g["with news"], "-o", color=BLUE, lw=1.6, ms=4.5, label="Any eligible news")
    ax.plot(g.index, g["event"], "-s", color=ORANGE, lw=1.6, ms=4.5, label="Event news")
    ax.set(xlim=(2009.5, 2025.5), ylim=(0, 28), xticks=range(2010, 2026, 2), ylabel="Stock-sessions (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", ncol=2)
    save(fig, args.out_dir, "coverage_by_year")


def concentration(args):
    count, share = [], []
    for tk in C.read_tickers(args.tickers_file):
        nw = pd.read_parquet(C.news_file(args.news_dir, tk), columns=["Date", "n_log", "has_news"])
        nw = nw[(pd.to_datetime(nw["Date"]) > C.VAL_END) & (pd.to_datetime(nw["Date"]) <= C.TEST_END)]
        count.append(np.expm1(nw["n_log"]).sum()); share.append(100 * nw["has_news"].mean())
    a = np.sort(count)[::-1]
    x, y = 100 * np.arange(1, len(a) + 1) / len(a), 100 * np.cumsum(a) / a.sum()
    k = int(np.ceil(0.1 * len(a))) - 1
    print(f"\n[corpus] the top 10% of stocks account for {y[k]:.0f}% of the test-period articles; "
          f"the median stock has news on {np.median(share):.1f}% of its sessions")
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot([0, 100], [0, 100], "--", color=INK, lw=0.8)
    ax.plot(x, y, color=BLUE, lw=1.8)
    ax.plot(x[k], y[k], "o", ms=6, color=BLUE, mec="white", mew=1.5, zorder=3)
    ax.annotate(f"Top 10% of stocks:\n{y[k]:.0f}% of articles", (x[k], y[k]), xytext=(22, 40), fontsize=8.5,
                arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6})
    ax.text(62, 52, "Equal coverage", fontsize=8.5, color=INK, rotation=33)
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Stocks, ranked by number of articles (%)",
           ylabel="Cumulative share of articles (%)")
    save(fig, args.out_dir, "concentration")


def main():
    figs = {f.__name__: f for f in (tokens, time, coverage, concentration)}
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--figs", default=",".join(figs))
    ap.add_argument("--sample", type=int, default=100_000, help="articles in the token-length sample")
    ap.add_argument("--tickers-file", default=C.TICKERS_FILE)
    ap.add_argument("--data", default=C.DATASET)
    ap.add_argument("--news-dir", default=C.NEWS_DIR)
    ap.add_argument("--benzinga-dir", default=C.BENZINGA_DIR)
    ap.add_argument("--prices-dir", default=C.PRICES_DIR)
    ap.add_argument("--out-dir", default=C.FIGURES_DIR)
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    args = ap.parse_args()
    for f in args.figs.split(","):
        figs[f](args)


if __name__ == "__main__":
    main()
