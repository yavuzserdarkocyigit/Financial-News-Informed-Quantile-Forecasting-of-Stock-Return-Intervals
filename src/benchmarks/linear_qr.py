"""Linear quantile regression on the last session's features.

Features are winsorized at their 1st and 99th training percentiles. The seven quantiles are linear in the
features with a per-stock intercept, use the ordered head of the reference model and are trained with the same
recipe. An L2 penalty on the linear weights replaces weight decay; validation selects 1e-4 with news and no
penalty without news.

--plain keeps only the winsorized inputs: seven independent linear quantiles without stock intercepts.

Runs: lqr-news, lqr-nonews (lqr-plain-news, lqr-plain-nonews)

Usage:
    python src/benchmarks/linear_qr.py --seed 7
    python src/benchmarks/linear_qr.py --seed 7 --no-news
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from model import N_SIDE, ordered_quantiles, pinball_loss
from train import add_recipe_args, fit, load_dataset, predict, save_model, save_predictions


class LinearQR(nn.Module):
    def __init__(self, n_in, n_stocks, ridge, plain=False):
        super().__init__()
        self.lin = nn.Linear(n_in, 1 + 2 * N_SIDE)
        self.stock = None if plain else nn.Embedding(n_stocks, 1 + 2 * N_SIDE)
        if not plain:
            nn.init.zeros_(self.stock.weight)
        self.ridge = ridge

    def forward(self, Xp, Xn, sid):
        out = self.lin(torch.cat([Xp[:, -1], Xn[:, -1]], dim=-1))
        return out if self.stock is None else ordered_quantiles(out + self.stock(sid))

    def loss(self, pred, y):
        return pinball_loss(pred, y) + self.ridge * self.lin.weight.pow(2).sum()


def winsorize(X, train, n_sample=200_000):
    """Clip every feature to its [1%, 99%] range, estimated on (a sample of) the training rows."""
    idx = np.flatnonzero(train)
    if len(idx) > n_sample:
        idx = np.random.default_rng(0).choice(idx, n_sample, replace=False)
    lo, hi = np.nanpercentile(X[torch.from_numpy(idx)].reshape(-1, X.shape[-1]).float().numpy(), [1, 99], axis=0)
    return torch.maximum(torch.minimum(X, torch.as_tensor(hi, dtype=X.dtype)), torch.as_tensor(lo, dtype=X.dtype))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=C.DATASET)
    ap.add_argument("--no-news", action="store_true")
    ap.add_argument("--plain", action="store_true", help="winsorized inputs only: no intercepts, no ordered head")
    ap.add_argument("--ridge", type=float, default=None, help="default: 1e-4 with news, 0 without")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--stocks", type=int, default=0, help="use only the first N stocks (quick run)")
    ap.add_argument("--models-dir", default=C.MODELS_DIR)
    ap.add_argument("--preds-dir", default=C.PREDS_DIR)
    add_recipe_args(ap, wd=0.0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ridge = args.ridge if args.ridge is not None else (0.0 if args.no_news else 1e-4)

    blob = load_dataset(args.data, args.stocks)
    for k in ("Xp", "Xn"):
        blob[k] = winsorize(blob[k][:, -1:].clone(), blob["split"] == "train")
    if args.no_news:
        blob["Xn"] = torch.zeros_like(blob["Xn"])
    model = LinearQR(blob["Xp"].shape[-1] + blob["Xn"].shape[-1], len(blob["tickers"]), ridge, args.plain).to(device)
    fit(model, blob, args, device)
    run = C.run_name(f"lqr{'-plain' * args.plain}-{'nonews' if args.no_news else 'news'}", args.seed)
    save_model(model, args, blob, run)
    save_predictions(blob, predict(model, blob, device), args.preds_dir, [run])


if __name__ == "__main__":
    main()
