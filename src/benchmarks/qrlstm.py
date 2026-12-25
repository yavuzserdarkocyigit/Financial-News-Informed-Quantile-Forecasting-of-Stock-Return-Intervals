"""QRLSTM-SelfAttention benchmark.

Published version: two LSTM layers, single-head self-attention over the LSTM states and seven independent
quantile outputs, trained with Adam and a cosine schedule on the authors' settings (window, width and dropout
selected on validation). The target is standardized during training and crossed quantiles are sorted.

Adapted version (--adapted): the same network with a 20-session window, a stock embedding, the ordered head
and the training recipe of the reference model. Validation selects this version.

Runs: qrlstm-news, qrlstm-nonews, qrlstm-adapted-news, qrlstm-adapted-nonews

Usage:
    python src/benchmarks/qrlstm.py --seed 7
    python src/benchmarks/qrlstm.py --seed 7 --adapted --no-news
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from model import ordered_quantiles, pinball_loss
from train import add_recipe_args, fit, load_dataset, predict, save_model, save_predictions

PUBLISHED = dict(hidden=128, seq=5, dropout=0.10, epochs=50, batch=128, lr=0.01, wd=0.001, patience=20)
ADAPTED = dict(hidden=32, seq=20, dropout=0.10)


class QRLSTM(nn.Module):
    """Input (batch, sessions, features) -> seven outputs from the last session's attention context."""
    def __init__(self, n_in, hidden, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.q, self.k, self.v = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, len(C.QUANTILES)))

    def forward(self, x):
        h, _ = self.lstm(x)
        a = torch.softmax(self.q(h) @ self.k(h).transpose(1, 2) * h.shape[-1] ** -0.5, dim=-1)
        return self.out((a @ self.v(h))[:, -1])


class AdaptedQRLSTM(nn.Module):
    def __init__(self, n_in, n_stocks, hidden, seq, dropout, stock_dim=16):
        super().__init__()
        self.seq = seq
        self.stock_emb = nn.Embedding(n_stocks, stock_dim)
        self.stock_proj = nn.Linear(stock_dim, n_in)
        self.trunk = QRLSTM(n_in, hidden, dropout)

    def forward(self, Xp, Xn, sid):
        x = torch.cat([Xp[:, -self.seq:], Xn[:, -self.seq:]], dim=-1)
        return ordered_quantiles(self.trunk(x + self.stock_proj(self.stock_emb(sid)).unsqueeze(1)))


def fit_published(model, blob, seed, device):
    """Train the published network; returns its (unsorted) quantiles for every row, in return units."""
    P = PUBLISHED
    tr, va = np.flatnonzero(blob["split"] == "train"), np.flatnonzero(blob["split"] == "val")
    mean, sd = float(blob["y"][tr].double().mean()), float(blob["y"][tr].double().std())
    y = ((blob["y"].double() - mean) / sd).float()

    def forward(idx):
        return model(torch.cat([blob["Xp"][idx, -P["seq"]:], blob["Xn"][idx, -P["seq"]:]], dim=-1).float().to(device))

    @torch.no_grad()
    def quantiles(rows):
        model.eval()
        return torch.cat([forward(rows[i:i + 8192]).cpu() for i in range(0, len(rows), 8192)])

    opt = torch.optim.Adam(model.parameters(), lr=P["lr"], weight_decay=P["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=P["epochs"])
    best, best_state, wait = float("inf"), None, 0
    rng = np.random.default_rng(seed)
    for ep in range(1, P["epochs"] + 1):
        model.train(); perm = rng.permutation(tr)
        for i in range(0, len(perm) - P["batch"] + 1, P["batch"]):
            b = perm[i:i + P["batch"]]
            loss = pinball_loss(forward(b), y[b].to(device)) / len(C.QUANTILES)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        val = float(pinball_loss(torch.sort(quantiles(va), dim=-1)[0], y[va])) / len(C.QUANTILES)
        print(f"  ep {ep:>3}  val={val:.5f}", flush=True)
        if val < best - 1e-7:
            best, wait = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if not np.isfinite(val) or wait >= P["patience"]:
            break
    model.load_state_dict(best_state)
    return quantiles(np.arange(len(y))).numpy() * sd + mean


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=C.DATASET)
    ap.add_argument("--no-news", action="store_true")
    ap.add_argument("--adapted", action="store_true", help="network components and training of the reference model")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--stocks", type=int, default=0, help="use only the first N stocks (quick run)")
    ap.add_argument("--models-dir", default=C.MODELS_DIR)
    ap.add_argument("--preds-dir", default=C.PREDS_DIR)
    add_recipe_args(ap)                                          # used by the adapted version
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    blob = load_dataset(args.data, args.stocks)
    if args.no_news:
        blob["Xn"] = torch.zeros_like(blob["Xn"])
    n_in = blob["Xp"].shape[-1] + blob["Xn"].shape[-1]
    if args.adapted:
        model = AdaptedQRLSTM(n_in, len(blob["tickers"]), **ADAPTED).to(device)
        fit(model, blob, args, device)
        P = predict(model, blob, device)
    else:
        model = QRLSTM(n_in, PUBLISHED["hidden"], PUBLISHED["dropout"]).to(device)
        P = np.sort(fit_published(model, blob, args.seed, device), axis=1)
    run = C.run_name(f"qrlstm{'-adapted' * args.adapted}-{'nonews' if args.no_news else 'news'}", args.seed)
    save_model(model, args, blob, run)
    save_predictions(blob, P, args.preds_dir, [run])


if __name__ == "__main__":
    main()
