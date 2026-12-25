"""Model comparisons on the 95% Winkler score.

    benchmarks   every forecaster without news, with news, and with news and calibration
    ladder       information ladder: no news, two placebos, event indicators, full representation
    selection    validation pinball loss of the benchmark versions
    versions     published and adapted neural benchmarks on the test period
    quantiles    reduction in the pinball loss from news at every quantile level

Event values are averages of the daily event-session means. Models without predictions are left out.

Usage:
    python src/compare.py --tables benchmarks,ladder,selection,versions,quantiles
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
from paired_stats import SCOPES, compare
from sessions import (add_common_args, available, breach_rate, daily, load_preds, news_flags, panel, save_csv,
                      tickers_with)

# label, arm without news, arm with news
FORECASTERS = [("GJR-GARCH(-X)", "garch", "garchx"), ("QRLSTM-SA", "qrlstm-adapted-nonews", "qrlstm-adapted-news"),
               ("QNN", "qnn-nonews", "qnn-news"), ("LightGBM", "lgbm-nonews", "lgbm-news"),
               ("Linear QR", "lqr-nonews", "lqr-news"), ("Reference model", "nonews", "news"),
               ("Ensemble", "ensemble-nonews", "ensemble-news")]
ENSEMBLE_MEMBERS = ["news", "lqr-news", "lgbm-news", "qnn-news"]
LADDER = [("No news", "nonews"), ("Date-shuffled placebo", "shuffled"), ("Event indicators only", "indicators"),
          ("Content placebo", "placebo"), ("Full representation", "news")]
VERSIONS = [("QNN, published", "qnn"), ("QNN, adapted", "qnn-adapted"), ("QRLSTM-SA, published", "qrlstm"),
            ("QRLSTM-SA, adapted", "qrlstm-adapted")]
SELECTION = [("Linear QR, winsorized inputs only", "lqr-plain-{}"), ("Linear QR", "lqr-{}"), ("QNN, published", "qnn-{}"),
             ("QNN, authors' code details", "qnn-authors-{}"), ("QNN, adapted", "qnn-adapted-{}"),
             ("QRLSTM-SA, published", "qrlstm-{}"), ("QRLSTM-SA, adapted", "qrlstm-adapted-{}"),
             ("LightGBM", "lgbm-{}"), ("Reference model", "{}")]
CAL, RAW, COV = "p95_cal_wink", "p95_raw_wink", "p95_cal_cov"


def show(T, title, digits=4):
    print(f"\n[compare] {title}")
    print(T.to_string(index=False, float_format=lambda v: f"{v:.{digits}f}"))


def pairs(d, comparisons, metric):
    """Paired statistics of several arms in the all, event and non-event scopes."""
    return pd.DataFrame([{"model": a, "reference": b, "metric": metric, "scope": scope,
                          **compare(d[sel(d)], f"{a}|{metric}", f"{b}|{metric}")}
                         for a, b in comparisons for scope, sel in SCOPES])


def levels(d):
    """Mean of the daily series over all and over event sessions, for every numeric column."""
    cols = [c for c in d.columns if "|" in c]
    return daily(d, cols).mean(), daily(d[d["event"]], cols).mean()


def get(args, arms, metrics):
    return panel(arms, args.seeds, metrics, args.preds_dir, args.news_dir, args.workers)


def benchmarks(args):
    rows = [r for r in FORECASTERS if len(available(r[1:], args.seeds, args.preds_dir)) == 2]
    d = get(args, [a for r in rows for a in r[1:]], [RAW, CAL, COV])
    al, ev = levels(d)
    T = pd.DataFrame([{"forecaster": name, **{f"{sc} {k}": m[c] for sc, m in (("all", al), ("event", ev))
                                              for k, c in (("no news", f"{no}|{RAW}"), ("+ news", f"{nw}|{RAW}"),
                                                           ("+ calib.", f"{nw}|{CAL}"))},
                       "event PICP%": 100 * ev[f"{nw}|{COV}"]} for name, no, nw in rows])
    show(T, "95% Winkler score")
    arms = {nw for _, _, nw in rows}
    comp = [("news", nw) for _, _, nw in rows if nw != "news"]
    comp += [("ensemble-news", m) for m in ENSEMBLE_MEMBERS if {"ensemble-news", m} <= arms and m != "news"]
    P = pd.concat([pairs(d, comp, CAL)] + [pairs(d, [(nw, no) for _, no, nw in rows], m) for m in (RAW, CAL)])
    show(P, "paired differences (negative = model better than reference)", 3)
    save_csv(T, args.out_dir, "benchmarks.csv"); save_csv(P, args.out_dir, "benchmarks_paired.csv")


def ladder(args):
    arms = available([a for _, a in LADDER], args.seeds, args.preds_dir)
    d = get(args, arms, [CAL, COV, "p95_cal_lo", "p95_cal_hi"])
    al, ev = levels(d)
    T = pd.DataFrame([{"information set": n, "Winkler all": al[f"{a}|{CAL}"], "Winkler event": ev[f"{a}|{CAL}"],
                       "event PICP%": 100 * ev[f"{a}|{COV}"], "NEG lower%": breach_rate(d, f"{a}|p95_cal_lo", "NEG"),
                       "POS upper%": breach_rate(d, f"{a}|p95_cal_hi", "POS")} for n, a in LADDER if a in arms])
    P = pairs(d, [(a, "nonews") for a in arms if a != "nonews"]
              + [("news", a) for a in arms if a not in ("news", "nonews")], CAL)
    show(T, "information ladder"); show(P, "paired differences", 3)
    save_csv(T, args.out_dir, "ladder.csv"); save_csv(P, args.out_dir, "ladder_paired.csv")


def versions(args):
    d = get(args, available([f"{a}-{n}" for _, a in VERSIONS for n in ("nonews", "news")], args.seeds, args.preds_dir),
            [RAW, CAL, COV])
    al, ev = levels(d)
    T = pd.DataFrame([{"version": name, "inputs": lab, "all RAW": al[f"{a}-{n}|{RAW}"], "all CAL": al[f"{a}-{n}|{CAL}"],
                       "event RAW": ev[f"{a}-{n}|{RAW}"], "event CAL": ev[f"{a}-{n}|{CAL}"],
                       "event PICP%": 100 * ev[f"{a}-{n}|{COV}"]}
                      for name, a in VERSIONS for n, lab in (("nonews", "no news"), ("news", "news"))
                      if f"{a}-{n}|{RAW}" in al])
    show(T, "published and adapted versions")
    save_csv(T, args.out_dir, "versions.csv")


def validation_job(args):
    """Validation pinball loss (x100) of every session of one stock, averaged over seeds, per arm."""
    tk, arms, seeds, preds_dir, news_dir = args
    q, loss = np.array(C.QUANTILES), {}
    for a in arms:
        parts = []
        for s in seeds:
            v, _ = load_preds(C.pred_file(preds_dir, tk, C.run_name(a, s)))
            e = v["y"].to_numpy(float)[:, None] - v[C.QCOLS].to_numpy(float)
            parts.append(pd.Series(100 * np.maximum(q * e, (q - 1) * e).mean(1), index=pd.DatetimeIndex(v["Date"])))
        loss[a] = sum(parts) / len(parts)
    d = pd.DataFrame(loss)
    return d.assign(event=news_flags(tk, d.index, news_dir)["event"]).rename_axis("Date").reset_index()


def selection(args):
    arms = available([a.format(n) for _, a in SELECTION for n in ("news", "nonews")], args.seeds, args.preds_dir)
    jobs = [(tk, arms, args.seeds, args.preds_dir, args.news_dir)
            for tk in tickers_with(args.preds_dir, C.run_name(arms[0], args.seeds[0]))]
    with Pool(args.workers) as pool:
        d = pd.concat(pool.map(validation_job, jobs), ignore_index=True)
    al, ev = daily(d, arms).mean(), daily(d[d["event"]], arms).mean()
    T = pd.DataFrame([{"version": name, "news, all": al[a.format("news")], "news, event": ev[a.format("news")],
                       "no news, all": al.get(a.format("nonews"), np.nan)}
                      for name, a in SELECTION if a.format("news") in arms])
    show(T, "validation pinball loss (x100)")
    save_csv(T, args.out_dir, "selection.csv")


def quantiles(args):
    d = get(args, ["news", "nonews"], [f"pinball_{c}" for c in C.QCOLS])
    T = pd.concat([pairs(d, [("news", "nonews")], f"pinball_{c}").assign(quantile=q)
                   for c, q in zip(C.QCOLS, C.QUANTILES)])
    T["reduction%"] = -T["change%"]
    show(T[["quantile", "scope", "loss_ref", "loss", "reduction%", "p"]], "pinball loss by quantile")
    save_csv(T, args.out_dir, "quantile_gain.csv")


def main():
    tables = {f.__name__: f for f in (benchmarks, ladder, selection, versions, quantiles)}
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", default=",".join(tables))
    add_common_args(ap)
    args = ap.parse_args()
    for t in args.tables.split(","):
        tables[t](args)


if __name__ == "__main__":
    main()
