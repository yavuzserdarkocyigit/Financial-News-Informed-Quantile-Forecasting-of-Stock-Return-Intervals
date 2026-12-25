"""Result figures.

    cases       calibrated 95% intervals around four earnings sessions, first seed
    skew        band skew by news tone and width change of each side (raw 95% intervals)
    var         2.5% VaR breach rates; reads var_backtest.csv of src/var_backtest.py
    quantiles   pinball-loss reduction by quantile; reads quantile_gain.csv of src/compare.py

Usage:
    python src/figures.py --figs cases,skew,var,quantiles
"""
import argparse
import os
from multiprocessing import Pool

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from news_features import assign_sessions, collect_articles
from plotting import BLUE, BLUE_L, GREY, ORANGE, minus, save
from sessions import available, bounds, load_preds, news_flags, tickers_with

CASES = [("NKE", "2023-12-22"), ("CRM", "2024-05-30"), ("ANET", "2021-11-02"), ("RMD", "2024-04-26")]
TONES = {"NEG": "Negative tone", "NEU": "Neutral tone", "POS": "Positive tone"}


# ---------------------------------------------------------------------------------------- cases
def cases(args):
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.0))
    for ax, (tk, day) in zip(axes.ravel(), CASES):
        runs = {a: load_preds(C.pred_file(args.preds_dir, tk, C.run_name(a, args.seeds[0]))) for a in ("news", "nonews")}
        t, dates = runs["news"][1], pd.DatetimeIndex(runs["news"][1]["Date"])
        j = dates.get_loc(pd.Timestamp(day))
        w = slice(max(0, j - 10), j + 9)
        px, d = t["price"].to_numpy(float)[w], dates[w]
        lof, hif = (px * np.exp(b[w]) for b in bounds(*runs["news"], "p95", "cal"))
        lon, hin = (px * np.exp(b[w]) for b in bounds(*runs["nonews"], "p95", "cal"))
        real = px * np.exp(t["y"].to_numpy(float)[w])
        ax.axvspan(dates[j] - pd.Timedelta(hours=14), dates[j] + pd.Timedelta(hours=14), color="#e6e6e6", lw=0, zorder=0)
        ax.fill_between(d, lof, hif, color=BLUE_L, lw=0, label="News-aware interval")
        ax.plot(d, lof, color=BLUE, lw=0.8); ax.plot(d, hif, color=BLUE, lw=0.8)
        ax.plot(d, lon, "--", color=ORANGE, lw=1.2, label="No-news interval"); ax.plot(d, hin, "--", color=ORANGE, lw=1.2)
        ax.plot(d, real, "-o", color="black", ms=2.8, lw=1.0, label="Realized close")
        ax.plot([dates[j]], [real[j - w.start]], "o", color="black", ms=7, zorder=5)
        days = np.sort(pd.concat([r["Date"] for r in runs["news"]]).to_numpy("datetime64[ns]"))
        n = int((assign_sessions(collect_articles(args.benzinga_dir, tk), days)["sess"] == dates[j]).sum())
        ret = 100 * np.expm1(t["y"].iloc[j])
        ax.set_title(minus(f"{tk}, {dates[j].day} {dates[j]:%b %Y}: {ret:+.1f}%, {n} articles"), loc="left")
        ax.set_ylabel("Price ($)")
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.6)
    save(fig, args.out_dir, "case_studies")


# ---------------------------------------------------------------------------------------- skew
def side_job(args):
    """Mean distance of the raw 95% bounds below and above the median, per arm, seed and tone, of one stock."""
    tk, arms, seeds, preds_dir, news_dir = args
    rows = []
    for a in arms:
        for s in seeds:
            _, t = load_preds(C.pred_file(preds_dir, tk, C.run_name(a, s)))
            sent = news_flags(tk, pd.DatetimeIndex(t["Date"]), news_dir)["sent"].to_numpy()
            tone = np.where(sent < -C.SENT_THR, "NEG", np.where(sent > C.SENT_THR, "POS", "NEU"))
            d = pd.DataFrame({"tone": tone, "lower": t["q50"] - t["q025"], "upper": t["q975"] - t["q50"]})
            g = d.groupby("tone").agg(lower=("lower", "mean"), upper=("upper", "mean"), sessions=("lower", "size"))
            rows.append(g.reset_index().assign(arm=a, seed=s, ticker=tk))
    return pd.concat(rows)


def skew(args):
    arms = available(["news", "nonews", "placebo"], args.seeds, args.preds_dir)
    jobs = [(tk, arms, args.seeds, args.preds_dir, args.news_dir)
            for tk in tickers_with(args.preds_dir, C.run_name("news", args.seeds[0]))]
    with Pool(args.workers) as pool:
        d = pd.concat(pool.map(side_job, jobs), ignore_index=True)
    m = d.groupby(["arm", "tone"])[["lower", "upper"]].mean()
    m["skew"] = (m["upper"] - m["lower"]) / (m["upper"] + m["lower"])
    m["sessions"] = d[d["seed"] == args.seeds[0]].groupby(["arm", "tone"])["sessions"].sum()
    print("\n[figures] raw 95% distances from the median and band skew")
    print(m.to_string(float_format=lambda v: f"{v:.4f}"))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(3)
    a1.axhline(0, color="black", lw=0.8)
    for arm, col, lab in (("nonews", ORANGE, "No-news model"), ("news", BLUE, "News-aware model")):
        y = m.loc[arm, "skew"].reindex(TONES)
        a1.plot(x, y, "-o", color=col, lw=1.6, ms=6, label=lab)
        for k, (xi, v) in enumerate(zip(x, y)):
            up = (arm == "news") == (k == 2)
            a1.annotate(minus(f"{v:+.3f}"), (xi, v), textcoords="offset points", xytext=(0, 7 if up else -13),
                        ha="center", fontsize=7.5, color=col)
    a1.set(xticks=x, xticklabels=TONES.values(), xlim=(-0.4, 2.4), ylim=(-0.1, 0.04), ylabel="Band skew")
    a1.set_title("(a) Band skew by pre-open news tone", loc="left")
    a1.text(2.38, 0.035, "upside-heavy", ha="right", va="top", fontsize=7, color=GREY, style="italic")
    a1.text(2.38, -0.095, "downside-heavy", ha="right", va="bottom", fontsize=7, color=GREY, style="italic")
    a1.legend(loc="upper left", fontsize=7.5)
    for off, side, col, lab in ((-0.18, "lower", "#7fa9e3", "Lower side (below median)"),
                                (0.18, "upper", BLUE, "Upper side (above median)")):
        chg = 100 * (m.loc["news", side] / m.loc["nonews", side] - 1).reindex(TONES)
        a2.bar(x + off, chg, 0.36, color=col, label=lab)
        for xi, v in zip(x + off, chg):
            a2.text(xi, v + (1 if v >= 0 else -1), minus(f"{v:+.0f}%"), ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=7.5)
    a2.axhline(0, color="black", lw=0.8)
    a2.set(xticks=x, xticklabels=TONES.values(), ylim=(-12, 42), ylabel="Width change vs. no-news model (%)")
    a2.set_title("(b) How news changes each side of the interval", loc="left")
    a2.legend(loc="upper center", fontsize=7.5)
    a2.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, args.out_dir, "band_skew")


# ---------------------------------------------------------------------------------------- var
def var(args):
    d = pd.read_csv(os.path.join(args.results_dir, "var_backtest.csv"))
    d = d[d["level"] == "2.5%"]
    order = ["Reference model, news", "Linear QR, news", "LightGBM, news", "QNN, news", "QRLSTM-SA, news",
             "Reference model, no news", "GJR-GARCH-X", "GJR-GARCH", "Historical simulation", "Gaussian", "EWMA"]
    order = [m for m in order if m in set(d["method"])]
    color = {"Reference model, news": BLUE, "Reference model, no news": ORANGE}
    cols = [color.get(m, "#8db4ea" if m.endswith(", news") else "#5f5f5f" if "GARCH" in m else "#b5b5b5") for m in order]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.65), sharey=True)
    y = np.arange(len(order))[::-1]
    panels = [("lower", "NEG", "(a) Lower bound, negative-news sessions"),
              ("upper", "POS", "(b) Upper bound, positive-news sessions")]
    for ax, (tail, regime, title) in zip(axes, panels):
        v = d[(d["tail"] == tail) & (d["sessions"] == regime)].set_index("method")["breach%"].reindex(order)
        ax.barh(y, v, color=cols, height=0.62)
        for yi, vi in zip(y, v):
            ax.text(max(vi, 2.5) + 0.15, yi, f"{vi:.2f}", va="center", fontsize=7.5)
        ax.axvline(2.5, color="black", ls="--", lw=0.9)
        ax.set(xlim=(0, 9), xlabel="Breach rate (%)", yticks=y, yticklabels=order)
        ax.set_title(title, loc="left")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, args.out_dir, "var_breaches")


# ---------------------------------------------------------------------------------------- quantiles
def quantiles(args):
    d = pd.read_csv(os.path.join(args.results_dir, "quantile_gain.csv"))
    x, labels = np.arange(len(C.QUANTILES)), ["1", "2.5", "5", "50\n(median)", "95", "97.5", "99"]
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    for off, scope, lab, col in ((-0.19, "Event", "Event sessions", BLUE), (0.19, "All", "All sessions", "#9cbfec")):
        v = d[d["scope"] == scope].set_index("quantile")["reduction%"].reindex(C.QUANTILES)
        ax.bar(x + off, v, 0.38, color=col, label=lab)
        if scope == "Event":
            for xi, vi in zip(x + off, v):
                ax.text(xi, max(vi, 0) + 0.6, f"{vi:.1f}" if vi < 1 else f"{vi:.0f}", ha="center", fontsize=7.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set(xticks=x, xticklabels=labels, xlabel="Quantile level (%)", ylim=(-1, 29),
           ylabel="Reduction in pinball\nloss from news (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2)
    save(fig, args.out_dir, "quantile_gain")


def main():
    figs = {f.__name__: f for f in (cases, skew, var, quantiles)}
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--figs", default=",".join(figs))
    ap.add_argument("--seeds", default=C.SEEDS, type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--preds-dir", default=C.PREDS_DIR)
    ap.add_argument("--news-dir", default=C.NEWS_DIR)
    ap.add_argument("--benzinga-dir", default=C.BENZINGA_DIR)
    ap.add_argument("--results-dir", default=C.RESULTS_DIR)
    ap.add_argument("--out-dir", default=C.FIGURES_DIR)
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    args = ap.parse_args()
    for f in args.figs.split(","):
        figs[f](args)


if __name__ == "__main__":
    main()
