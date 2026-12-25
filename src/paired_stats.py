"""Paired comparison of two model arms on the same stock-sessions, overall and by year.

The loss of each arm is averaged over seeds and then over the stocks of each date, giving two daily series per
scope (all, event and non-event sessions). Reported per scope:
    loss        mean of the daily series
    change %    mean daily difference relative to the mean loss of the reference arm
    95% CI      moving-block bootstrap over dates (21-session blocks, 2,000 resamples)
    p           two-sided Newey-West test (12 lags) of a zero mean difference
Losses: calibrated and raw 95% Winkler score, and the mean pinball loss of the seven raw quantiles.

Usage:
    python src/paired_stats.py                                    # news vs no news
    python src/paired_stats.py --arms oc-news,oc-nonews           # open-to-close target
    python src/paired_stats.py --arms lqr-news,news               # any two arms
"""
import argparse
from math import erfc, sqrt

import numpy as np
import pandas as pd

from sessions import add_common_args, daily, panel, save_csv

LOSSES = {"CAL": "p95_cal_wink", "RAW": "p95_raw_wink", "PINBALL": "pinball"}
SCOPES = [("All", lambda d: np.ones(len(d), bool)), ("Event", lambda d: d["event"].to_numpy()),
          ("Non-event", lambda d: ~d["event"].to_numpy())]


def boot_idx(n, block, reps, rng):
    starts = np.arange(max(n - block + 1, 1)); k = int(np.ceil(n / block))
    for _ in range(reps):
        yield (rng.choice(starts, k)[:, None] + np.arange(block)[None, :]).ravel()[:n]


def change_ci(ma, mb, block=21, reps=2000, seed=0):
    """Percentage change of the daily means and its moving-block bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    boot = [100 * (ma[ix] - mb[ix]).mean() / mb[ix].mean() for ix in boot_idx(len(ma), block, reps, rng)]
    return 100 * (ma - mb).mean() / mb.mean(), np.percentile(boot, [2.5, 97.5])


def newey_west_p(x, lags=12):
    """Two-sided p-value of mean(x) = 0 with a Bartlett-kernel HAC variance."""
    x = np.asarray(x, float); n = len(x); u = x - x.mean()
    s = u @ u / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return 1.0 if s <= 0 else erfc(abs(x.mean() / sqrt(s / n)) / sqrt(2))


def compare(d, a, b):
    """Paired statistics of loss column a against the reference column b on the rows of d."""
    g = daily(d, [a, b])
    ma, mb = g[a].to_numpy(), g[b].to_numpy()
    chg, ci = change_ci(ma, mb)
    return {"dates": len(g), "sessions": len(d), "loss_ref": mb.mean(), "loss": ma.mean(), "change%": chg,
            "ci_lo%": ci[0], "ci_hi%": ci[1], "p": newey_west_p(ma - mb)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="news,nonews", help="compared arm, reference arm")
    add_common_args(ap)
    args = ap.parse_args()
    a, b = args.arms.split(",")
    d = panel([a, b], args.seeds, list(LOSSES.values()), args.preds_dir, args.news_dir, args.workers)
    rows = []
    for loss, m in LOSSES.items():
        for scope, sel in SCOPES:
            x = d[sel(d)]
            rows.append({"loss_name": loss, "scope": scope, "year": "all", **compare(x, f"{a}|{m}", f"{b}|{m}")})
            if loss == "CAL" and scope != "Non-event":
                rows += [{"loss_name": loss, "scope": scope, "year": yr, **compare(dy, f"{a}|{m}", f"{b}|{m}")}
                         for yr, dy in x.groupby(x["Date"].dt.year)]
    T = pd.DataFrame(rows)
    print(f"\n[paired] {a} vs {b}, seeds {args.seeds} (negative = {a} better)")
    print(T.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    s = d.groupby("ticker")[[f"{a}|p95_cal_wink", f"{b}|p95_cal_wink"]].mean()
    print(f"\n{a} has the lower calibrated Winkler score for {int((s.iloc[:, 0] < s.iloc[:, 1]).sum())} of {len(s)} stocks")
    save_csv(T, args.out_dir, f"paired_{a}_vs_{b}.csv")


if __name__ == "__main__":
    main()
