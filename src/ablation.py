"""Feature-group ablations.

Each news feature group is removed from the dataset and the model is retrained with the same seeds (arm
no-<group>). Reported: the increase in the calibrated 95% Winkler score relative to the full model, with
Newey-West p-values and a Bonferroni correction over all group and scope combinations.

Workflow:
    python src/ablation.py --commands          # prints the dataset and training commands of every group
    ... run them ...
    python src/ablation.py
"""
import argparse
import os

import pandas as pd

from paired_stats import SCOPES, compare
from sessions import add_common_args, panel, save_csv

LABELS = {"META": "Availability and attribution", "FLOW": "News flow", "EMBED": "Title-embedding pipeline",
          "NOVELTY": "Semantic change", "EVENT": "Event content", "SENT": "Sentiment"}
LOSS = "p95_cal_wink"


def arm_of(group):
    return f"no-{group.lower()}"


def print_commands(seeds):
    for g in LABELS:
        ds = os.path.join("artifacts", f"dataset_{arm_of(g)}.pt").replace("\\", "/")
        print(f"python src/dataset.py --drop-group {g} --out {ds}")
        for s in seeds:
            print(f"python src/train.py --data {ds} --arm {arm_of(g)} --seed {s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--commands", action="store_true", help="print the dataset and training commands")
    add_common_args(ap)
    args = ap.parse_args()
    if args.commands:
        return print_commands(args.seeds)
    d = panel([arm_of(g) for g in LABELS] + ["news"], args.seeds, [LOSS], args.preds_dir, args.news_dir, args.workers)
    T = pd.DataFrame([{"removed": label, "scope": scope, **compare(d[sel(d)], f"{arm_of(g)}|{LOSS}", f"news|{LOSS}")}
                      for g, label in LABELS.items() for scope, sel in SCOPES])
    T["p_bonferroni"] = (T["p"] * len(T)).clip(upper=1.0)
    T["cell"] = [f"{c:+.2f}{'*' if p < 0.05 else ' '}" for c, p in zip(T["change%"], T["p_bonferroni"])]
    wide = T.pivot(index="removed", columns="scope", values="cell").loc[list(LABELS.values()), [s for s, _ in SCOPES]]
    print(f"\n[ablation] increase in the calibrated 95% Winkler score (%), seeds {args.seeds}")
    print(wide.to_string())
    print(f"* significant after Bonferroni correction over {len(T)} comparisons")
    save_csv(T.drop(columns="cell"), args.out_dir, "ablation.csv")


if __name__ == "__main__":
    main()
