"""Prompts of the language-model comparison, in four arms that share the market summary and the instruction.

    none      market summary only
    titles    + the session's pre-open headlines, newest first, at most 40
    bodies    + the first 512 FinBERT tokens of every article body
    density   + the average number of pre-open articles over the previous 60 sessions

The market summary uses data through the previous close: the last ten returns, realized volatility, the
average intraday range, relative volume and the VIX. Without news all arms are identical.

Output: prompts.parquet, one row per stock-session and arm.

Usage:
    python src/llm/prompts.py
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from news_features import assign_sessions, read_articles

SYSTEM = ("You are a quantitative analyst. You output ONLY a JSON object giving a 95% prediction "
          "interval for a stock's next-session return, as a percentage change from the last close. "
          "Calibration matters: over many such forecasts the realised return must fall INSIDE the "
          "interval about 95 times out of 100, below it about 2.5 times, and above it about 2.5 "
          "times. An interval that is too narrow is as wrong as one that is too wide.")
INSTRUCTION = ('\nGive the 2.5th and 97.5th percentiles of the return of the UPCOMING session '
               '(percent change from the last close).\n'
               'The interval need not straddle zero: if you expect a directional move, an interval '
               'entirely below or entirely above zero is a valid answer.\n'
               'Respond ONLY as JSON, with no other text: '
               '{"low": <number>, "high": <number>}, where low < high and both are percentages.')
ARMS = ["none", "titles", "bodies", "density"]
MAX_ARTICLES, BODY_TOKENS, DENSITY_SESSIONS = 40, 512, 60


def market_summary(tk, history, dates, prices_dir, vix):
    """date -> summary block; history holds the stock's returns by session."""
    px = pd.read_csv(os.path.join(prices_dir, f"{tk.lower()}.csv"), usecols=["Date", "Close", "High", "Low", "Volume"])
    px = px.set_index(pd.to_datetime(px["Date"]).dt.normalize()).sort_index()
    out = {}
    for d in dates:
        r = history[history.index < d].to_numpy()[-60:] * 100
        b = f"Stock: {tk}\nLast {len(r[-10:])} daily returns % (oldest to newest): "
        b += ", ".join(f"{x:+.2f}" for x in np.round(r[-10:], 2)) + "\n"
        b += "Realized daily volatility: " + ", ".join(f"{k}d {np.std(r[-k:]):.2f}%" for k in (5, 20, 60)) + "\n"
        h, v = px[px.index < d].tail(20), vix[vix.index < d].tail(20)
        b += (f"Average intraday high-low range (20 sessions): "
              f"{((h['High'] - h['Low']) / h['Close']).mean() * 100:.2f}% of close\n"
              f"Last session volume vs its 20-session average: {h['Volume'].iloc[-1] / h['Volume'].mean():.2f}x\n"
              f"VIX: {v.iloc[-1]:.1f} (20-session mean {v.mean():.1f})\n")
        out[d] = b
    return out


def session_articles(benzinga_dir, tk, days):
    """date -> [(title, body)] of the session's pre-open articles, newest first."""
    recs = [{"published": a.get("published"), "title": (a.get("title") or "").strip(),
             "body": " ".join(re.sub(r"<[^>]+>", " ", a.get("body") or "").split())}
            for a in read_articles(benzinga_dir, tk)]
    recs = [r for r in recs if r["title"]]
    if not recs:
        return {}
    df = assign_sessions(pd.DataFrame(recs), days).sort_values("et")
    return {pd.Timestamp(s): list(zip(g["title"], g["body"]))[::-1] for s, g in df.groupby("sess")}


def cut_body(text, tokenizer):
    """The text up to its 512th FinBERT token."""
    off = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)["offset_mapping"]
    return text if len(off) <= BODY_TOKENS else text[:off[BODY_TOKENS - 1][1]]


def build_prompt(summary, articles, density=None):
    if articles:
        n = str(len(articles))
        if len(articles) > MAX_ARTICLES:
            n += f" articles, {MAX_ARTICLES} most recent shown"
        if density is not None:
            n += f"; average over the previous {DENSITY_SESSIONS} sessions: {density:.2f} per session"
        summary += f"\nPre-open news for the upcoming session ({n}):\n"
        for k, (title, body) in enumerate(articles[:MAX_ARTICLES], 1):
            summary += f"[{k}] {title}\n" + (f"    {body}\n" if body else "")
    return summary + INSTRUCTION


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preds-dir", default=C.PREDS_DIR)
    ap.add_argument("--prices-dir", default=C.PRICES_DIR)
    ap.add_argument("--vix-file", default=C.VIX_FILE)
    ap.add_argument("--benzinga-dir", default=C.BENZINGA_DIR)
    ap.add_argument("--llm-dir", default=C.LLM_DIR)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    S = pd.read_parquet(os.path.join(args.llm_dir, "sample.parquet"))
    v = pd.read_parquet(args.vix_file)
    vix = v.set_index(pd.to_datetime(v["Date"]).dt.normalize())["VIX_Close"].astype(float).dropna().sort_index()
    rows = []
    for tk, g in S.groupby("ticker", sort=False):
        p = pd.read_parquet(C.pred_file(args.preds_dir, tk, C.run_name("news", C.SEEDS[0])), columns=["Date", "y"])
        history = p.set_index(pd.to_datetime(p["Date"]))["y"].astype(float).sort_index()
        days = history.index
        summary = market_summary(tk, history, g["Date"], args.prices_dir, vix)
        news = session_articles(args.benzinga_dir, tk, days.to_numpy("datetime64[ns]"))
        for d, split in zip(g["Date"], g["split"]):
            art = news.get(d, [])
            full = [(t, cut_body(b, tokenizer) if b else "") for t, b in art]
            density = float(np.mean([len(news.get(x, [])) for x in days[days < d][-DENSITY_SESSIONS:]]))
            titles = [(t, "") for t, _ in art]
            for arm, a in zip(ARMS, ([], titles, full, full)):
                rows.append({"ticker": tk, "Date": d, "split": split, "arm": arm, "articles": len(a),
                             "prompt": build_prompt(summary[d], a, density if arm == "density" else None)})
    P = pd.DataFrame(rows)
    P.to_parquet(os.path.join(args.llm_dir, "prompts.parquet"), index=False)
    print(f"[prompts] {len(P):,} prompts, {P['prompt'].nunique():,} unique -> {args.llm_dir}")


if __name__ == "__main__":
    main()
