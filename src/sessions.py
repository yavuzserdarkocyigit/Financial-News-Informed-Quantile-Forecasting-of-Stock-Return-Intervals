"""Session-level metrics of a prediction run, shared by all result scripts.

`panel` returns one row per stock and test session with the news flags of the session and, for every requested
arm, metrics averaged over training seeds. Metric names are {level}_{stage}_{metric}, with level p90/p95/p98,
stage raw/cal and metric
    cov      1 if the return falls inside the interval
    width    interval width in log-return units
    nmw      price-scale width divided by the stock's test price range
    wink     Winkler score
    lo, hi   1 if the return breaches the lower / upper bound
    lo_score, hi_score   pinball loss of the bound as a quantile forecast
plus `pinball` (mean over the seven raw quantiles) and `pinball_{quantile}` (one raw quantile).
Event sessions have at least one pre-open article in the event groups.
"""
import glob
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
from calibration import calibrate, pinball, winkler

MIN_REGIME = 10                                      # sessions a stock needs to enter a regime breach rate


def tickers_with(preds_dir, run):
    """Stocks with a prediction file of this run."""
    return sorted(os.path.basename(p)[:-len(f"_{run}.parquet")].upper()
                  for p in glob.glob(os.path.join(preds_dir, f"*_{run}.parquet")))


def load_preds(path):
    """(validation, test) frames of one prediction file, sorted by date; crossed quantiles are sorted."""
    p = pd.read_parquet(path)
    p["Date"] = pd.to_datetime(p["Date"])
    p[C.QCOLS] = np.sort(p[C.QCOLS].to_numpy(float), axis=1)
    p = p.sort_values("Date")
    return p[p["split"] == "val"].reset_index(drop=True), p[p["split"] == "test"].reset_index(drop=True)


def bounds(v, t, level, stage):
    """Lower and upper bounds of the test sessions at one level, raw or calibrated."""
    _, lc, hc, cov = next(x for x in C.LEVELS if x[0] == level)
    return calibrate(v, t, lc, hc, cov) if stage == "cal" else (t[lc].to_numpy(float), t[hc].to_numpy(float))


def bound_metrics(y, lo, hi, cov):
    a = 1 - cov
    return {"cov": ((y >= lo) & (y <= hi)).astype(float), "width": hi - lo, "wink": winkler(y, lo, hi, a),
            "lo": (y < lo).astype(float), "hi": (y > hi).astype(float),
            "lo_score": pinball(y, lo, a / 2), "hi_score": pinball(y, hi, 1 - a / 2)}


def run_metrics(v, t, metrics):
    """The requested metrics of every test session of one run."""
    y, price = t["y"].to_numpy(float), t["price"].to_numpy(float)
    q = {c: pinball(y, t[c].to_numpy(float), tau) for c, tau in zip(C.QCOLS, C.QUANTILES)}
    out = {"pinball": np.mean(list(q.values()), axis=0), **{f"pinball_{c}": x for c, x in q.items()}}
    for level, _, _, cov in C.LEVELS:
        for stage in ("raw", "cal"):
            key = f"{level}_{stage}_"
            if any(m.startswith(key) for m in metrics):
                lo, hi = bounds(v, t, level, stage)
                out.update({key + k: x for k, x in bound_metrics(y, lo, hi, cov).items()})
                out[key + "nmw"] = price * (np.exp(hi) - np.exp(lo)) / max(price.max() - price.min(), 1e-9)
    return pd.DataFrame({m: out[m] for m in metrics}, index=pd.DatetimeIndex(t["Date"]))


def seed_mean(tk, arm, seeds, metrics, preds_dir):
    return sum(run_metrics(*load_preds(C.pred_file(preds_dir, tk, C.run_name(arm, s))), metrics)
               for s in seeds) / len(seeds)


def news_flags(tk, dates, news_dir):
    """has_news, event and signed sentiment of the given sessions."""
    nw = pd.read_parquet(C.news_file(news_dir, tk), columns=["Date", "has_news", "ev_hi", "sent_signed"])
    nw = nw.set_index(pd.to_datetime(nw["Date"])).reindex(dates).fillna(0.0)
    return pd.DataFrame({"news": nw["has_news"] > 0, "event": nw["ev_hi"] > 0, "sent": nw["sent_signed"]}, index=dates)


def stock_panel(args):
    tk, arms, seeds, metrics, preds_dir, news_dir = args
    parts = {arm: seed_mean(tk, arm, seeds, metrics, preds_dir) for arm in arms}
    d = pd.concat({f"{arm}|": f for arm, f in parts.items()}, axis=1).dropna()
    d.columns = [a + m for a, m in d.columns]
    d = d.join(news_flags(tk, d.index, news_dir))
    return d.rename_axis("Date").reset_index().assign(ticker=tk)


def panel(arms, seeds, metrics, preds_dir, news_dir, workers=C.WORKERS):
    """Stock-session table with columns '{arm}|{metric}', news, event and sent, for stocks with every arm."""
    tks = sorted(set.intersection(*(set(tickers_with(preds_dir, C.run_name(a, s))) for a in arms for s in seeds)))
    if not tks:
        raise SystemExit(f"no stock has predictions for all of {', '.join(arms)} with seeds {seeds} in {preds_dir}")
    with Pool(workers) as pool:
        parts = pool.map(stock_panel, [(tk, arms, seeds, metrics, preds_dir, news_dir) for tk in tks])
    return pd.concat(parts, ignore_index=True)


def available(arms, seeds, preds_dir):
    """Arms with prediction files for every seed."""
    return [a for a in arms if all(tickers_with(preds_dir, C.run_name(a, s)) for s in seeds)]


def daily(d, cols):
    """Mean over the stocks of each date."""
    return d.groupby("Date")[cols].mean()


def breach_rate(d, col, regime):
    """Breach rate (%) on directional-news sessions: mean over stocks with at least ten such sessions."""
    g = d[d["sent"] < -C.SENT_THR if regime == "NEG" else d["sent"] > C.SENT_THR].groupby("ticker")[col]
    return 100 * g.mean()[g.size() >= MIN_REGIME].mean()


def add_common_args(ap):
    ap.add_argument("--seeds", default=C.SEEDS, type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--preds-dir", default=C.PREDS_DIR)
    ap.add_argument("--news-dir", default=C.NEWS_DIR)
    ap.add_argument("--out-dir", default=C.RESULTS_DIR)
    ap.add_argument("--workers", type=int, default=C.WORKERS)


def save_csv(df, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    df.to_csv(path, index=False)
    print(f"\n-> {path}")
