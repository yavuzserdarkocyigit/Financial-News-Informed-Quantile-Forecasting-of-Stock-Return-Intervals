"""Value-at-Risk backtest of both interval tails.

The bounds of the 95% and 98% intervals are one-step 2.5% and 1% VaR thresholds for long (lower) and short
(upper) positions. Rates are reported on negative-news sessions for the lower tail, on positive-news sessions
for the upper tail and on all sessions, as means of stock-level rates over stocks with at least ten such
sessions. Quantile learners and GJR-GARCH models are calibrated. Three classical benchmarks use the preceding
252 returns without calibration: historical simulation, a Gaussian model and EWMA (decay 0.94).

Confidence intervals resample 21-session blocks of dates. `score` is the pinball loss of the threshold;
`score_vs_ref%` compares the news-aware reference model with the row's method (negative = reference better).

Usage:
    python src/var_backtest.py
"""
import argparse
from multiprocessing import Pool
from statistics import NormalDist

import numpy as np
import pandas as pd

import config as C
from sessions import (MIN_REGIME, add_common_args, available, bound_metrics, load_preds, news_flags, save_csv,
                      seed_mean, tickers_with)

FORECASTERS = {"news": "Reference model, news", "nonews": "Reference model, no news", "lqr-news": "Linear QR, news",
               "lgbm-news": "LightGBM, news", "qnn-news": "QNN, news", "qrlstm-adapted-news": "QRLSTM-SA, news",
               "garch": "GJR-GARCH", "garchx": "GJR-GARCH-X"}
CLASSICAL = {"historical": "Historical simulation", "gaussian": "Gaussian", "ewma": "EWMA"}
LEVELS = [("2.5%", "p95", 0.95), ("1%", "p98", 0.98)]
TAILS = [("lower", "NEG", "lo"), ("lower", "all", "lo"), ("upper", "POS", "hi"), ("upper", "all", "hi")]
KEYS = [f"{lv}_{k}" for _, lv, _ in LEVELS for k in ("lo", "hi", "lo_score", "hi_score")]


def classical_bounds(y, alpha):
    """(lower, upper) thresholds of the three benchmarks, each known at the previous close."""
    s = pd.Series(y)
    z = NormalDist().inv_cdf(1 - alpha)
    roll = s.rolling(252, min_periods=100)
    mu, sd = roll.mean().shift(1), roll.std().shift(1)
    ewma = s.pow(2).ewm(alpha=0.06).mean().pow(0.5).shift(1)
    return {"historical": (roll.quantile(alpha).shift(1), roll.quantile(1 - alpha).shift(1)),
            "gaussian": (mu - z * sd, mu + z * sd), "ewma": (-z * ewma, z * ewma)}


def stock_job(args):
    """(sentiment, metric array: method x key x date) of one stock."""
    tk, arms, seeds, preds_dir, news_dir = args
    v, t = load_preds(C.pred_file(preds_dir, tk, C.run_name("news", seeds[0])))
    dates = pd.DatetimeIndex(t["Date"])
    metrics = [k.replace("_", "_cal_", 1) for k in KEYS]
    X = [seed_mean(tk, a, seeds, metrics, preds_dir).reindex(dates).to_numpy().T for a in arms]
    y, n = np.r_[v["y"], t["y"]], len(v)
    out = {m: {} for m in CLASSICAL}
    for _, lv, cov in LEVELS:
        for m, (lo, hi) in classical_bounds(y, (1 - cov) / 2).items():
            b = bound_metrics(y[n:], lo.to_numpy()[n:], hi.to_numpy()[n:], cov)
            out[m].update({f"{lv}_{k}": x for k, x in b.items()})
    X += [np.stack([out[m][k] for k in KEYS]) for m in CLASSICAL]
    return dates, news_flags(tk, dates, news_dir)["sent"].to_numpy(), np.stack(X)


def block_weights(n, block=21, reps=2000, seed=0):
    """How often each date enters each bootstrap sample (dates x resamples)."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, int(np.ceil(n / block))))
    W = np.zeros((n, reps))
    for r in range(reps):
        ix = (starts[r][:, None] + np.arange(block)).ravel()[:n]
        W[:, r] = np.bincount(ix, minlength=n)
    return W


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_args(ap)
    args = ap.parse_args()
    arms = available(FORECASTERS, args.seeds, args.preds_dir)
    tks = tickers_with(args.preds_dir, C.run_name("news", args.seeds[0]))
    with Pool(args.workers) as pool:
        res = pool.map(stock_job, [(tk, arms, args.seeds, args.preds_dir, args.news_dir) for tk in tks])
    dates = res[0][0]
    assert all(r[0].equals(dates) for r in res), "stocks must share the test dates"
    sent, X = np.stack([r[1] for r in res]), np.stack([r[2] for r in res])          # X: stock, method, key, date
    methods = arms + list(CLASSICAL)
    label = {**FORECASTERS, **CLASSICAL}
    regimes = {"NEG": sent < -C.SENT_THR, "POS": sent > C.SENT_THR, "all": np.ones(sent.shape, bool)}
    W = block_weights(len(dates))

    def stock_mean(m, key, mask):
        """Mean over stocks of the stock-level mean: point value and bootstrap draws."""
        x = X[:, m, KEYS.index(key)]
        ok = mask & np.isfinite(x)
        keep = mask.sum(1) >= MIN_REGIME
        num, den = np.where(ok, x, 0.0)[keep], ok[keep].astype(float)
        nb, db = num @ W, den @ W
        draws = np.nanmean(np.divide(nb, db, out=np.full_like(nb, np.nan), where=db > 0), axis=0)
        return np.mean(num.sum(1) / den.sum(1)), draws, int(keep.sum())

    rows = []
    for lname, lv, _ in LEVELS:
        for tail, regime, side in TAILS:
            ref = None
            for m, name in enumerate(methods):
                br, br_d, n = stock_mean(m, f"{lv}_{side}", regimes[regime])
                qs, qs_d, _ = stock_mean(m, f"{lv}_{side}_score", regimes[regime])
                ref = ref or (qs, qs_d)
                ci, ci_s = np.percentile(100 * br_d, [2.5, 97.5]), np.percentile(100 * (ref[1] / qs_d - 1), [2.5, 97.5])
                rows.append({"level": lname, "tail": tail, "sessions": regime, "stocks": n, "method": label[name],
                             "breach%": 100 * br, "ci_lo": ci[0], "ci_hi": ci[1], "score": qs,
                             "score_vs_ref%": 100 * (ref[0] / qs - 1), "score_lo": ci_s[0], "score_hi": ci_s[1]})
    T = pd.DataFrame(rows)
    show = T.assign(col=T["level"] + " " + T["sessions"] + " " + T["tail"]).pivot(index="method", columns="col",
                                                                                 values="breach%")
    order = [f"{lv} {r} {t}" for lv, _, _ in LEVELS for t, r, _ in TAILS]
    print(f"\n[var] breach rates (%), seeds {args.seeds}")
    print(show.loc[[label[m] for m in methods], order].round(2).to_string())
    save_csv(T, args.out_dir, "var_backtest.csv")


if __name__ == "__main__":
    main()
