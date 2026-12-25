"""Language models against the reference model under matched calibration.

Every raw interval, of the language models and of each seed of the reference model, gets a stock-specific
symmetric split-conformal correction estimated from the stock's validation sessions; raw bounds are kept with
fewer than 30 valid validation answers. A model is scored on the test sessions where all compared arms gave a
valid interval, and the reference model on the same sessions. Crossed bounds count as invalid unless
--accept-crossed swaps them. Confidence intervals resample the test dates.

Usage:
    python src/llm/score.py
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from calibration import winkler
from llm.generate import answer_file, load_answers, prompt_key
from llm.prompts import ARMS
from sessions import save_csv

COV = 0.95
KEY_PAIRS = [("low", "high"), ("lo", "hi"), ("lower", "upper"), ("lower_bound", "upper_bound"),
             ("lower bound", "upper bound"), ("2.5th percentile", "97.5th percentile"), ("2.5%", "97.5%"),
             ("p2.5", "p97.5"), ("q025", "q975")]


def json_pair(obj):
    """The two bounds of a JSON answer, whatever its keys are called."""
    flat = {str(k).strip().lower(): v for k, v in obj.items()}
    pair = next(((flat[a], flat[b]) for a, b in KEY_PAIRS if a in flat and b in flat), None)
    if pair is None:
        nums = [v for v in obj.values() if isinstance(v, (int, float))]
        pair = nums if len(nums) == 2 else None
    try:
        return None if pair is None else (float(pair[0]), float(pair[1]))
    except (TypeError, ValueError):
        return None


def parse_interval(text, accept_crossed=False):
    """((low %, high %), status) of an answer; the interval is None unless the status is 'valid'."""
    text = re.sub(r"^.*?</think>", " ", re.sub(r"<think>.*?</think>", " ", text, flags=re.S), flags=re.S)
    status = None
    for m in re.finditer(r"\{[^{}]*\}", text, re.S):
        try:
            pair = json_pair(json.loads(m.group(0)))
        except ValueError:
            continue
        if pair is None:
            continue
        lo, hi = pair
        if abs(lo) >= 90 or abs(hi) >= 90:
            status = status or "out of range"
        elif lo == hi:
            status = status or "zero width"
        elif lo > hi and not accept_crossed:
            status = status or "crossed"
        else:
            return (min(lo, hi), max(lo, hi)), "valid"
    if status is None:                                         # bare numbers, only without any JSON interval
        nums = [x for x in map(float, re.findall(r"-?\d+\.?\d*", text)) if abs(x) < 90]
        if len(nums) >= 2 and nums[0] < nums[1]:
            return (nums[0], nums[1]), "valid"
    return None, status or "no interval"


def split_conformal(val, y, test):
    """Symmetric, width-normalized correction of (n, 2) bounds."""
    ok = np.isfinite(val).all(1)
    if ok.sum() < 30:
        return test
    lo, hi = val[ok].T
    s = np.maximum(lo - y[ok], y[ok] - hi) / np.maximum(hi - lo, 1e-6)
    q = np.quantile(s, min(1.0, np.ceil((ok.sum() + 1) * COV) / ok.sum()), method="higher")
    w = q * np.maximum(test[:, 1] - test[:, 0], 1e-6)
    return np.stack([test[:, 0] - w, test[:, 1] + w], 1)


def calibrated(B, S):
    """Calibrated test bounds from the raw bounds of all sample rows; the sample index selects the rows."""
    out = np.full((len(S), 2), np.nan)
    for _, g in S.groupby("ticker"):
        v, t = g.index[g["split"] == "val"], g.index[g["split"] == "test"]
        out[t] = split_conformal(B[v], g.loc[v, "y"].to_numpy(), B[t])
    return out


def llm_bounds(model, arm, S, P, answers, accept_crossed):
    """Raw log-return bounds of one arm and the count of answers by status."""
    B, status = np.full((len(S), 2), np.nan), collections.Counter()
    for i, prompt in enumerate(P[arm]):
        text = answers.get(prompt_key(model, prompt))
        pair, why = (None, "missing") if text is None else parse_interval(text, accept_crossed)
        status[why] += 1
        if pair:
            B[i] = np.log1p(np.maximum(pair, -95.0) / 100)
    return B, status


def reference_losses(S, seeds, preds_dir):
    """Seed-averaged Winkler score and coverage of both reference models on all sample rows."""
    y, out = S["y"].to_numpy(), {}
    for arm in ("nonews", "news"):
        loss, cov = [], []
        for s in seeds:
            B = np.full((len(S), 2), np.nan)
            for tk, g in S.groupby("ticker"):
                p = pd.read_parquet(C.pred_file(preds_dir, tk, C.run_name(arm, s)), columns=["Date", "q025", "q975"])
                B[g.index] = p.set_index(pd.to_datetime(p["Date"])).loc[g["Date"], ["q025", "q975"]].to_numpy()
            lo, hi = calibrated(B, S).T
            loss.append(winkler(y, lo, hi, 1 - COV)); cov.append((y >= lo) & (y <= hi))
        out[arm] = np.mean(loss, 0), np.mean(cov, 0)
    return out


def change(dates, new, old, reps=2000, seed=0):
    """'change % [95% CI]' of the total loss, resampling dates."""
    g = pd.DataFrame({"date": dates, "new": new, "old": old}).groupby("date").sum().to_numpy()
    b = g[np.random.default_rng(seed).integers(0, len(g), (reps, len(g)))].sum(1)
    lo, hi = np.percentile(100 * (b[:, 0] / b[:, 1] - 1), [2.5, 97.5])
    return f"{100 * (new.mean() / old.mean() - 1):+.1f} [{lo:+.1f}, {hi:+.1f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default="", help="comma-separated model ids (default: every model with answers)")
    ap.add_argument("--accept-crossed", action="store_true", help="swap crossed bounds instead of rejecting them")
    ap.add_argument("--seeds", default=C.SEEDS, type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--preds-dir", default=C.PREDS_DIR)
    ap.add_argument("--llm-dir", default=C.LLM_DIR)
    ap.add_argument("--out-dir", default=C.RESULTS_DIR)
    args = ap.parse_args()
    S = pd.read_parquet(os.path.join(args.llm_dir, "sample.parquet")).reset_index(drop=True)
    P = pd.read_parquet(os.path.join(args.llm_dir, "prompts.parquet"))
    P = P.set_index(["ticker", "Date", "split", "arm"])["prompt"].unstack("arm").loc[pd.MultiIndex.from_frame(S[["ticker", "Date", "split"]])].reset_index(drop=True)
    models = [m for m in args.models.split(",") if m] or sorted(
        os.path.basename(f)[len("answers_"):-len(".jsonl")].replace("__", "/")
        for f in glob.glob(answer_file(args.llm_dir, "*")))
    y, event, test = S["y"].to_numpy(), S["event"].to_numpy(), (S["split"] == "test").to_numpy()
    ref = reference_losses(S, args.seeds, args.preds_dir)

    levels, steps, invalid = [], [], []
    for model in models:
        answers, loss, cov = load_answers(args.llm_dir, model), {}, {}
        for arm in ARMS:
            B, status = llm_bounds(model, arm, S, P, answers, args.accept_crossed)
            if status["missing"]:                              # arm not generated, or only in part
                print(f"[llm] {model}: {status['missing']:,} answers missing for arm '{arm}', arm left out")
                continue
            lo, hi = calibrated(B, S).T
            loss[arm], cov[arm] = winkler(y, lo, hi, 1 - COV), ((y >= lo) & (y <= hi)).astype(float)
            invalid.append({"model": model, "arm": arm, **status})
        ok = test & np.isfinite(np.stack(list(loss.values()))).all(0)
        for scope, m in (("all", ok), ("event", ok & event)):
            rows = {**{a: (loss[a], cov[a]) for a in loss},
                    "reference, no news": ref["nonews"], "reference, news": ref["news"]}
            levels += [{"model": model, "scope": scope, "arm": a, "sessions": int(m.sum()), "winkler": l[m].mean(),
                        "PICP%": 100 * c[m].mean()} for a, (l, c) in rows.items()]
            for a, b in zip(list(loss)[1:], list(loss)):
                steps.append({"model": model, "scope": scope, "comparison": f"{a} vs {b}",
                              "change% [95% CI]": change(S["Date"][m], loss[a][m], loss[b][m])})
            best = min(loss, key=lambda a: loss[a][m].mean())
            steps.append({"model": model, "scope": scope, "comparison": f"best arm ({best}) vs reference, news",
                          "change% [95% CI]": change(S["Date"][m], loss[best][m], ref["news"][0][m])})
    L, D, V = pd.DataFrame(levels), pd.DataFrame(steps), pd.DataFrame(invalid).fillna(0)
    order = [a for a in ARMS + ["reference, no news", "reference, news"] if a in set(L["arm"])]
    for scope in ("all", "event"):
        x = L[L["scope"] == scope]
        w = x.pivot(index="model", columns="arm", values="winkler")[order]
        w.insert(0, "sessions", x.groupby("model")["sessions"].first())
        c = x.pivot(index="model", columns="arm", values="PICP%")
        print(f"\n[llm] calibrated 95% Winkler score, {scope} sessions (PICP: coverage with headlines)")
        print(w.assign(**{"PICP%": c["titles"], "reference PICP%": c["reference, news"]}).round(4).to_string())
    print("\n[llm] paired changes in the Winkler score (%)\n" + D.to_string(index=False))
    print("\n[llm] answers by status\n" + V.to_string(index=False))
    for df, name in ((L, "llm_levels.csv"), (D, "llm_changes.csv"), (V, "llm_answers.csv")):
        save_csv(df, args.out_dir, name)


if __name__ == "__main__":
    main()
