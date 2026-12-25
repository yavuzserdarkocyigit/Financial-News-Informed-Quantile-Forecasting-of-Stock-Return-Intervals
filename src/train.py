"""Train the quantile Transformer from scratch and write per-stock quantile predictions.

Optimization: AdamW, 5% linear warmup, cosine decay, gradient clipping at 1.0. Checkpoint selection uses
the validation pinball loss, penalized when validation 95% coverage drifts more than 1.5 points from
0.95, so a narrow but under-covering epoch is not selected. Early stopping on the same criterion. The same
recipe (`fit`) trains the linear and the adapted neural benchmarks in src/benchmarks/.

News inputs:
    default              all 24 news features                                           -> run news_s7
    --no-news            the news block is zero everywhere                              -> run nonews_s7
    --event-indicators   only the event intensities and news presence, the rest zero    -> run indicators_s7
    --shuffle-news       each stock's news windows randomly permuted across its dates   -> run shuffled_s7

With --test-year Y the model is refitted for one test year: training until Y-3, validation Y-2 and Y-1
(run y<Y>-news_s7; see yearly_retraining.py).

Usage:
    python src/train.py --seed 7
    python src/train.py --seed 7 --no-news
    python src/train.py --data artifacts/dataset_no-sent.pt --arm no-sent --seed 7     # ablation
    python src/train.py --data artifacts/dataset_oc.pt --arm oc-news --seed 7          # open-to-close
    python src/train.py --test-year 2023 --seed 7                                      # yearly retraining
"""
import argparse
import math
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import config as C
from model import QuantileTransformer, pinball_loss

EVENT_INDICATORS = ["ev_earn", "ev_analyst", "ev_corp", "ev_macro", "ev_hi", "has_news"]


# --------------------------------------------------------------------------- data
def load_dataset(path, stocks=0):
    """Pooled dataset of dataset.py; optionally only the first `stocks` stocks (quick runs and tests)."""
    blob = torch.load(path, weights_only=False)
    if stocks:
        keep = blob["stock_id"].numpy() < stocks
        for k in ["Xp", "Xn", "y", "price", "stock_id", "sent_signed"]:
            blob[k] = blob[k][torch.from_numpy(keep)]
        for k in ["dates", "split"]:
            blob[k] = blob[k][keep]
        blob["tickers"] = blob["tickers"][:stocks]
    return blob


def shuffle_news(blob, seed):
    """Permute the news windows of each stock across all of its dates (date-shuffled placebo)."""
    rng = np.random.default_rng(seed)
    sid, Xn = blob["stock_id"].numpy(), blob["Xn"].clone()
    for s in np.unique(sid):
        m = np.where(sid == s)[0]
        Xn[m] = Xn[m[rng.permutation(len(m))]]
    blob["Xn"] = Xn


def yearly_split(dates, year):
    """Splits of the model that forecasts `year`: train until year-3, validation year-2 and year-1."""
    yr = pd.DatetimeIndex(dates).year.to_numpy()
    return np.select([yr <= year - 3, yr <= year - 1, yr == year], ["train", "val", "test"], "drop")


class Windows(Dataset):
    def __init__(self, blob, rows):
        self.b, self.rows = blob, torch.as_tensor(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        j = self.rows[i]
        d = {"Xp": self.b["Xp"][j].float(), "Xn": self.b["Xn"][j].float(), "y": self.b["y"][j],
             "sid": self.b["stock_id"][j]}
        if "aux" in self.b:                                # volatility inputs of the quantile neural network
            d["aux"] = self.b["aux"][j]
        return d


# --------------------------------------------------------------------------- training
def add_recipe_args(ap, wd=1e-4):
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--wd", type=float, default=wd)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--cov-band", type=float, default=0.015, help="tolerated |coverage95 - 0.95|")


def forward(model, b, device):
    return model(*(b[k].to(device) for k in ("Xp", "Xn", "sid", "aux") if k in b))


def cov95(pred, y):
    return float(((y >= pred[:, 1]) & (y <= pred[:, 5])).float().mean())     # q025 .. q975


def fit(model, blob, args, device):
    """Train `model` in place on blob['split'] == 'train', select the checkpoint on 'val' and load it.
    A model may define its own training loss as model.loss(pred, y)."""
    tr, va = np.where(blob["split"] == "train")[0], np.where(blob["split"] == "val")[0]
    dl_tr = DataLoader(Windows(blob, tr), batch_size=args.batch, shuffle=True, drop_last=True)
    dl_va = DataLoader(Windows(blob, va), batch_size=1024)
    loss_fn = getattr(model, "loss", pinball_loss)
    print(f"[train] stocks={len(blob['tickers'])} train={len(tr):,} val={len(va):,} "
          f"params={sum(p.numel() for p in model.parameters()):,} device={device}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_total = args.epochs * max(len(dl_tr), 1)
    warm = max(int(0.05 * steps_total), 100)

    def lr_at(step):
        if step < warm:
            return args.lr * step / warm
        p = (step - warm) / max(steps_total - warm, 1)
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    best, best_state, wait, step = float("inf"), None, 0, 0
    for ep in range(1, args.epochs + 1):
        model.train(); run_loss = n = 0
        for b in dl_tr:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            loss = loss_fn(forward(model, b, device), b["y"].to(device))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); step += 1
            run_loss += loss.item() * len(b["y"]); n += len(b["y"])
        model.eval(); vp, vy = [], []
        with torch.no_grad():
            for b in dl_va:
                vp.append(forward(model, b, device).cpu()); vy.append(b["y"])
        vp, vy = torch.cat(vp), torch.cat(vy)
        vl, cv = float(pinball_loss(vp, vy)), cov95(vp, vy)
        sel = vl * (1.0 + 10.0 * max(0.0, abs(cv - 0.95) - args.cov_band))   # soft coverage penalty
        mark = ""
        if sel < best - 1e-7:
            best, best_state, wait = sel, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
            mark = "  <- best"
        else:
            wait += 1
        print(f"  ep {ep:>3}  train={run_loss / max(n, 1):.5f}  val={vl:.5f}  cov95={cv:.4f}  sel={sel:.5f}{mark}",
              flush=True)
        if wait >= args.patience:
            print(f"[train] early stop at epoch {ep}", flush=True)
            break
    model.load_state_dict(best_state); model.eval()


@torch.no_grad()
def predict(model, blob, device, batch=4096):
    """Seven quantiles for every row of the dataset."""
    model.eval()
    keys = {"Xp": "Xp", "Xn": "Xn", "sid": "stock_id", "aux": "aux"}
    out = []
    for i in range(0, len(blob["y"]), batch):
        b = {k: blob[c][i:i + batch] for k, c in keys.items() if c in blob}
        b["Xp"], b["Xn"] = b["Xp"].float(), b["Xn"].float()
        out.append(forward(model, b, device).cpu().numpy())
    return np.concatenate(out)


def save_predictions(blob, P, preds_dir, runs):
    """One parquet per stock and run name: date, split, target, price base, sentiment, seven quantiles."""
    os.makedirs(preds_dir, exist_ok=True)
    sid = blob["stock_id"].numpy()
    for si, tk in enumerate(blob["tickers"]):
        m = np.where((sid == si) & (blob["split"] != "drop"))[0]
        df = pd.DataFrame({"Date": blob["dates"][m], "split": blob["split"][m], "y": blob["y"][m].numpy(),
                           "price": blob["price"][m].numpy(), "sent": blob["sent_signed"][m].numpy()})
        for j, c in enumerate(C.QCOLS):
            df[c] = P[m, j]
        for run in runs:
            df.to_parquet(C.pred_file(preds_dir, tk, run), index=False)
    print(f"[train] predictions of {len(blob['tickers'])} stocks -> {preds_dir} ({', '.join(runs)})", flush=True)


def save_model(model, args, blob, run):
    os.makedirs(args.models_dir, exist_ok=True)
    path = os.path.join(args.models_dir, f"{run}.pt")
    torch.save({"state": model.state_dict(), "args": vars(args), "tickers": blob["tickers"],
                "quants": C.QUANTILES}, path)
    print(f"[train] model -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=C.DATASET)
    ap.add_argument("--arm", default="", help="run name prefix (default: set by the news input)")
    news = ap.add_mutually_exclusive_group()
    news.add_argument("--no-news", action="store_true", help="zero the news block")
    news.add_argument("--event-indicators", action="store_true", help="keep only event intensities and news presence")
    news.add_argument("--shuffle-news", action="store_true", help="permute the news windows across dates")
    ap.add_argument("--test-year", type=int, default=0, help="yearly retraining: the test year of this model")
    ap.add_argument("--seed", type=int, default=7)
    add_recipe_args(ap)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--stock-dim", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--stocks", type=int, default=0, help="use only the first N stocks (quick run)")
    ap.add_argument("--models-dir", default=C.MODELS_DIR)
    ap.add_argument("--preds-dir", default=C.PREDS_DIR)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    arm = args.arm or ("nonews" if args.no_news else "indicators" if args.event_indicators else
                       "shuffled" if args.shuffle_news else "news")
    if args.test_year:
        arm = f"y{args.test_year}-{arm}"
    run = C.run_name(arm, args.seed)

    blob = load_dataset(args.data, args.stocks)
    if args.no_news:
        blob["Xn"] = torch.zeros_like(blob["Xn"])
    elif args.event_indicators:
        blob["Xn"][:, :, [j for j, c in enumerate(blob["news_features"]) if c not in EVENT_INDICATORS]] = 0
    elif args.shuffle_news:
        shuffle_news(blob, args.seed)
    if args.test_year:
        blob["split"] = yearly_split(blob["dates"], args.test_year)

    model = QuantileTransformer(blob["Xp"].shape[-1], blob["Xn"].shape[-1], len(blob["tickers"]),
                                d_model=args.d_model, n_layers=args.layers, stock_dim=args.stock_dim,
                                dropout=args.dropout, window=blob["window"]).to(device)
    print(f"[train] run {run}", flush=True)
    fit(model, blob, args, device)
    save_model(model, args, blob, run)
    save_predictions(blob, predict(model, blob, device), args.preds_dir, [run])


if __name__ == "__main__":
    main()
