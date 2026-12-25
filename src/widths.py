"""Width reallocation across session types.

Test sessions are split into sessions without news, with news but no event, and with an event. Widths and
coverage of the 95% interval are averaged over seeds and sessions within each stock, then over stocks. The
ratio is the mean over stocks of each stock's news / no-news width ratio.

Usage:
    python src/widths.py
"""
import argparse

import pandas as pd

from sessions import C, add_common_args, load_preds, panel, save_csv

TYPES = [("No news", lambda d: ~d["news"]), ("News, no event", lambda d: d["news"] & ~d["event"]),
         ("Event", lambda d: d["event"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_args(ap)
    args = ap.parse_args()
    metrics = [f"p95_{s}_{m}" for s in ("cal", "raw") for m in ("width", "cov")]
    d = panel(["news", "nonews"], args.seeds, metrics, args.preds_dir, args.news_dir, args.workers)
    y = pd.concat([load_preds(C.pred_file(args.preds_dir, tk, C.run_name("news", args.seeds[0])))[1][["Date", "y"]]
                   .assign(ticker=tk) for tk in d["ticker"].unique()])
    d = d.merge(y, on=["ticker", "Date"]).assign(abs_return=lambda x: x["y"].abs())
    rows = []
    for name, sel in TYPES:
        x = d[sel(d)]
        s = x.groupby("ticker")[["abs_return"] + [f"{a}|{m}" for a in ("news", "nonews") for m in metrics]].mean()
        for stage in ("cal", "raw"):
            wn, wb = s[f"news|p95_{stage}_width"], s[f"nonews|p95_{stage}_width"]
            rows.append({"stage": stage.upper(), "sessions": name, "share%": 100 * len(x) / len(d),
                         "abs_return": s["abs_return"].mean(), "width_nonews": wb.mean(), "width_news": wn.mean(),
                         "ratio": (wn / wb).mean(), "cov_nonews%": 100 * s[f"nonews|p95_{stage}_cov"].mean(),
                         "cov_news%": 100 * s[f"news|p95_{stage}_cov"].mean(), "stocks": len(s),
                         "narrower": int((wn < wb).sum()), "wider": int((wn > wb).sum())})
    T = pd.DataFrame(rows).sort_values("stage", kind="stable")
    print(f"\n[widths] 95% intervals, seeds {args.seeds}")
    print(T.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    save_csv(T, args.out_dir, "widths.csv")


if __name__ == "__main__":
    main()
