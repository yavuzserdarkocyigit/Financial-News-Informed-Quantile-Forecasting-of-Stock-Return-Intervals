"""Econometric benchmarks: GJR-GARCH(1,1) with Student-t errors, without and with news.

    r_t = mu + e_t,   e_t = s_t z_t,   z_t ~ standardized Student-t(nu)
    s_t^2 = omega + (alpha + gamma 1[e_{t-1} < 0]) e_{t-1}^2 + beta s_{t-1}^2 + sum_k d_k x_{k,t},   d_k >= 0

One model per stock, estimated once by maximum likelihood on the training period (returns x100). GJR-GARCH-X
receives all 24 pre-open news features; a signed feature enters as its positive and negative parts, so the
variance stays positive. It starts from the nested model and is never worse than it in likelihood.

Two safeguards: a GJR-GARCH estimate at the stationarity bound is replaced by a constrained estimate, and
stocks with mostly stale training prices (more than half zero returns) receive the panel-median parameters
with variance targeting. The forecasts are deterministic; they are written under every seed name so that
they pair with the seeded models.

Runs: garch, garchx

Usage:
    python src/benchmarks/garch.py
"""
import argparse
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import optimize, signal, special, stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from news_features import FEATURES

#                mu    omega  alpha gamma beta   nu
LOW = np.array([-1.0, 1e-6, 0.0, 0.0, 0.0, 2.1])
HIGH = np.array([1.0, 10.0, 0.5, 0.5, 0.999, 60.0])
NEWS_HIGH, MAX_PERSISTENCE = 20.0, 0.9999
OUT_COLS = ["Date", "split", "y", "price", "sent"]


# --------------------------------------------------------------------------- model
def variance(p, e, X, s0):
    """One-step-ahead variance: row t uses residuals up to t-1 and the pre-open news of t."""
    c = p[1] + (p[2] + p[3] * (e[:-1] < 0)) * e[:-1] ** 2 + X[1:] @ p[6:]
    s2 = np.empty(len(e)); s2[0] = s0
    s2[1:] = signal.lfilter([1.0], [1.0, -p[4]], c, zi=[p[4] * s0])[0]
    return s2


def neg_loglik(p, r, X, s0):
    nu = p[5]
    if p[2] + p[3] / 2 + p[4] >= MAX_PERSISTENCE:
        return 1e10
    e = r - p[0]
    s2 = variance(p, e, X, s0)
    if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
        return 1e10
    ll = (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
          - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(e ** 2 / (s2 * (nu - 2))))
    return -np.sum(ll[1:])


def fit(r, X, s0, start, n_free):
    """Maximum likelihood over the first n_free parameters, from two starting points."""
    k = X.shape[1]
    low, high = np.r_[LOW, np.zeros(k)][:n_free], np.r_[HIGH, np.full(k, NEWS_HIGH)][:n_free]
    alt = start.copy(); alt[[2, 3, 4]] = [0.03, 0.08, 0.88]

    def f(z):
        return neg_loglik(np.r_[z, start[n_free:]], r, X, s0)
    best = None
    for z0 in (start[:n_free], alt[:n_free]):
        res = None
        for method, opt in (("L-BFGS-B", {"maxiter": 2000}), ("TNC", {"maxfun": 20000})):
            try:                                              # L-BFGS-B can step a hair outside the bounds
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = optimize.minimize(f, np.clip(z0, low, high), method=method, bounds=list(zip(low, high)),
                                            options=opt)
                break
            except ValueError:
                continue
        if res is not None and np.isfinite(res.fun) and res.fun < 1e9 and (best is None or res.fun < best.fun):
            best = res
    return (None, np.inf) if best is None else (np.r_[best.x, start[n_free:]], best.fun)


def fit_arch(r):
    """GJR-GARCH(1,1)-t of the arch package, or None if the estimate is degenerate or not stationary."""
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            q = arch_model(r, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off").params
        except Exception:
            return None
    p = np.array([q["mu"], q["omega"], q["alpha[1]"], q["gamma[1]"], q["beta[1]"], q["nu"]])
    ok = np.all(np.isfinite(p)) and p[5] > 2.05 and p[2] + p[3] / 2 + p[4] < MAX_PERSISTENCE
    return p if ok else None


def quantiles(p, r, X, s0):
    """Seven conditional quantiles of every session, in log-return units."""
    z = stats.t.ppf(C.QUANTILES, p[5]) * np.sqrt((p[5] - 2) / p[5])
    return (p[0] + np.sqrt(variance(p, r - p[0], X, s0))[:, None] * z[None, :]) / 100.0


# --------------------------------------------------------------------------- data
def news_terms(d, train):
    """Non-negative news regressors: signed features are split into positive and negative parts."""
    cols, names = [], []
    for f in FEATURES:
        x = d[f].to_numpy(float)
        if x[train].min() < 0:
            cols += [np.clip(x, 0, None), np.clip(-x, 0, None)]; names += [f + "+", f + "-"]
        else:
            cols.append(x); names.append(f)
    return np.column_stack(cols), names


def load_stock(tk, base_run, preds_dir, news_dir):
    """Returns, dates and splits come from the prediction file of the reference model."""
    d = pd.read_parquet(C.pred_file(preds_dir, tk, base_run), columns=OUT_COLS)
    d["Date"] = pd.to_datetime(d["Date"]).dt.normalize()
    nw = pd.read_parquet(C.news_file(news_dir, tk), columns=["Date"] + FEATURES)
    nw["Date"] = pd.to_datetime(nw["Date"]).dt.normalize()
    d = d.sort_values("Date").merge(nw, on="Date", how="left").reset_index(drop=True)
    d[FEATURES] = d[FEATURES].fillna(0.0)
    train = (d["split"] == "train").to_numpy()
    X, names = news_terms(d, train)
    return d, 100 * d["y"].to_numpy(float), train, X, names


def estimate(args):
    """Parameters of one stock: nested GJR-GARCH (own likelihood), GJR-GARCH and GJR-GARCH-X."""
    d, r, tr, X, names = load_stock(*args)
    s0, k = float(np.var(r[tr])), X.shape[1]
    start = np.r_[np.mean(r[tr]), 0.05 * s0, 0.05, 0.05, 0.85, 6.0, np.zeros(k)]
    nested, l0 = fit(r[tr], X[tr], s0, start, 6)
    x0 = nested.copy(); x0[6:] = 0.01 * s0 / max(k / 2, 1)
    full, l1 = fit(r[tr], X[tr], s0, x0, 6 + k)
    if full is None or l1 > l0:
        full = nested
    plain = fit_arch(r[tr])
    return {"ticker": args[0], "names": names, "stale": np.mean(r[tr] == 0) > 0.5, "nested": nested[:6],
            "garch": nested[:6] if plain is None else plain, "garchx": full,
            "mean_s2": float(np.mean(variance(full, r[tr] - full[0], X[tr], s0)))}


def median_parameters(fits, arm, r, X, names):
    """Panel-median dynamics and news loadings with variance targeting, for stocks with stale prices."""
    ok = [f for f in fits if not f["stale"]]
    s0 = float(np.var(r))
    dyn = np.median([f["nested" if arm == "garch" else "garchx"][2:6] for f in ok], axis=0)
    news = np.zeros(len(names))
    if arm == "garchx":
        for j, n in enumerate(names):
            v = [f["garchx"][6 + f["names"].index(n)] / f["mean_s2"] for f in ok if n in f["names"]]
            news[j] = np.median(v) * s0 if v else 0.0
    floor = 1e-6 if arm == "garch" else 1e-3 * s0
    omega = max(s0 * (1 - dyn[0] - dyn[1] / 2 - dyn[2]) - float(np.mean(X @ news)), floor)
    return np.r_[np.mean(r), omega, dyn, news]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tickers-file", default=C.TICKERS_FILE)
    ap.add_argument("--base-run", default=C.run_name("news", C.SEEDS[0]), help="run that supplies returns and splits")
    ap.add_argument("--seeds", default=",".join(map(str, C.SEEDS)), help="seed names the forecasts are written under")
    ap.add_argument("--news-dir", default=C.NEWS_DIR)
    ap.add_argument("--preds-dir", default=C.PREDS_DIR)
    ap.add_argument("--out-dir", default="", help="default: --preds-dir")
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    args = ap.parse_args()
    out_dir = args.out_dir or args.preds_dir
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(tk, args.base_run, args.preds_dir, args.news_dir) for tk in C.read_tickers(args.tickers_file)
            if os.path.exists(C.pred_file(args.preds_dir, tk, args.base_run))]
    with Pool(args.workers) as pool:
        fits = pool.map(estimate, jobs, chunksize=1)
    for job, f in zip(jobs, fits):
        d, r, tr, X, names = load_stock(*job)
        for arm in ("garch", "garchx"):
            p = median_parameters(fits, arm, r[tr], X[tr], names) if f["stale"] else f[arm]
            Xa = X if arm == "garchx" else np.zeros((len(r), 0))
            q = quantiles(p[:6 + Xa.shape[1]], r, Xa, float(np.var(r[tr])))
            out = pd.concat([d[OUT_COLS], pd.DataFrame(q, columns=C.QCOLS)], axis=1)
            for s in args.seeds.split(","):
                out[~tr].to_parquet(C.pred_file(out_dir, job[0], C.run_name(arm, s)), index=False)
    print(f"[garch] {len(jobs)} stocks, panel-median parameters: {[f['ticker'] for f in fits if f['stale']]} "
          f"-> {out_dir}")


if __name__ == "__main__":
    main()
