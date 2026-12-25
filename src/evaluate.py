"""Raw and calibrated interval performance of the reference model, with and without news.

Coverage, width, price-normalized width (NMW) and Winkler score at the 90, 95 and 98% levels, averaged over
all stock-sessions and then over seeds.

Usage:
    python src/evaluate.py
"""
import argparse

import pandas as pd

import config as C
from sessions import add_common_args, panel, save_csv

METRICS = [f"{lv[0]}_{st}_{m}" for lv in C.LEVELS for st in ("raw", "cal") for m in ("cov", "width", "nmw", "wink")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="news,nonews")
    add_common_args(ap)
    args = ap.parse_args()
    arms, rows = args.arms.split(","), []
    for s in args.seeds:
        m = panel(arms, [s], METRICS, args.preds_dir, args.news_dir, args.workers).mean(numeric_only=True)
        rows += [{"arm": a, "seed": s, "level": k[:3], "stage": k[4:7].upper(), "metric": k[8:], "value": m[f"{a}|{k}"]}
                 for a in arms for k in METRICS]
    T = pd.DataFrame(rows)
    mean = T.pivot_table(index=["level", "metric"], columns=["arm", "stage"], values="value")
    mean = mean.reindex(columns=pd.MultiIndex.from_product([arms, ["RAW", "CAL"]]))
    print(f"\n[evaluate] means over stock-sessions and seeds {args.seeds}")
    print(mean.to_string(float_format=lambda x: f"{x:.4f}"))
    w = T[(T["level"] == "p95") & (T["stage"] == "CAL") & (T["metric"] == "wink")].groupby("arm")["value"]
    print("\ncalibrated 95% Winkler score, standard deviation across seeds: "
          + ", ".join(f"{a} {x:.4f}" for a, x in w.std(ddof=0).items()))
    save_csv(T, args.out_dir, "intervals.csv")


if __name__ == "__main__":
    main()
