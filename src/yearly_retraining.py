"""Yearly retraining of the reference model.

The model for test year Y is trained until Y-3 and validated on Y-2 and Y-1, with the recipe and seeds of the
fixed model. Each yearly model is calibrated on its own errors, starting with its validation years. Reported per
year: the news effect of the retrained models, and the retrained relative to the fixed models.

Workflow:
    python src/yearly_retraining.py --commands          # prints the training commands
    ... run them ...
    python src/yearly_retraining.py
"""
import argparse

import pandas as pd

from paired_stats import SCOPES, compare
from sessions import add_common_args, panel, save_csv

YEARS = range(2020, 2026)
LOSS = "p95_cal_wink"
COMPARISONS = [("news effect, retrained", "retrained news", "retrained nonews"),
               ("retrained vs fixed, news", "retrained news", "fixed news"),
               ("retrained vs fixed, no news", "retrained nonews", "fixed nonews")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--commands", action="store_true", help="print the training commands")
    add_common_args(ap)
    args = ap.parse_args()
    if args.commands:
        for y in YEARS:
            for s in args.seeds:
                for flag in ("", " --no-news"):
                    print(f"python src/train.py --test-year {y} --seed {s}{flag}")
        return

    def load(prefix, name):
        d = panel([f"{prefix}news", f"{prefix}nonews"], args.seeds, [LOSS], args.preds_dir, args.news_dir, args.workers)
        return d.rename(columns={f"{prefix}{a}|{LOSS}": f"{name} {a}" for a in ("news", "nonews")})
    retrained = pd.concat([load(f"y{y}-", "retrained") for y in YEARS], ignore_index=True)
    fixed = load("", "fixed")[["ticker", "Date", "fixed news", "fixed nonews"]]
    d = retrained.merge(fixed, on=["ticker", "Date"])
    rows = []
    for name, a, b in COMPARISONS:
        for scope, sel in SCOPES[:2]:
            x = d[sel(d)]
            for yr, g in [*x.groupby(x["Date"].dt.year), ("all", x)]:
                rows.append({"comparison": name, "scope": scope, "year": yr, **compare(g, a, b)})
    T = pd.DataFrame(rows)
    T["cell"] = [f"{c:+.2f}{'*' if lo > 0 or hi < 0 else ' '}" for c, lo, hi in zip(T["change%"], T["ci_lo%"], T["ci_hi%"])]
    wide = T.pivot(index="year", columns=["comparison", "scope"], values="cell")
    print(f"\n[retraining] change in the calibrated 95% Winkler score (%), seeds {args.seeds}")
    print(wide[[(n, s) for n, _, _ in COMPARISONS for s in ("All", "Event")]].to_string())
    print("* 95% bootstrap CI excludes zero")
    save_csv(T.drop(columns="cell"), args.out_dir, "yearly_retraining.csv")


if __name__ == "__main__":
    main()
