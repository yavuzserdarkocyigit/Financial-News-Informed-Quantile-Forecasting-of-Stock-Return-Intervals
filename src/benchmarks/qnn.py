"""Two-stage quantile neural network benchmark.

Stage 1 maps the last session's features to quantiles of the volatility-standardized return through a
[128, 128, 4, 128, 128] network; stage 2 maps market-wide volatility to a multiplier that rescales them.
The loss adds the pinball losses before and after stage 2. The forecast averages ten networks trained with
different 20% hold-outs of the training rows. As in the published setting, returns are on a monthly scale
during training, for which the penalties and the clipping at -100% were chosen.

Versions:
    default            published architecture and settings, simplified training (main benchmark)
    --author-details   also follows the authors' code in the loss scale of stage 1, the hold-out check every
                       300 batches and a second fit from the selected weights (run qnn-authors-...)
    --adapted          same network with the stock embedding, ordered head and training recipe of the
                       reference model (run qnn-adapted-...)

Runs: qnn-news, qnn-nonews and the variants above

Usage:
    python src/benchmarks/qnn.py --seed 7
    python src/benchmarks/qnn.py --seed 7 --adapted --no-news
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from model import ordered_quantiles, pinball_loss
from train import add_recipe_args, fit, load_dataset, predict, save_model, save_predictions

VOL_FEATURES = ["rv5", "rv20", "bb_width", "range"]
HIDDEN1, HIDDEN2, DROPOUT = (128, 128, 4, 128, 128), (8,), 0.2
MEMBERS, BATCH, LR, EPOCHS, PATIENCE, HOLDOUT = 10, 10000, 3e-4, 100, 2, 0.2
MONTHLY = math.sqrt(21.0)
N_Q = len(C.QUANTILES)


# --------------------------------------------------------------------------- inputs
def volatility_inputs(blob):
    """Market-only inputs per row: average volatility of the panel, the stock's log relative volatility and
    the cross-sectional means of four volatility features. Uses returns up to the previous session."""
    d = pd.DataFrame({"sid": blob["stock_id"].numpy(), "date": pd.to_datetime(blob["dates"]),
                      "y2": blob["y"].numpy().astype(np.float64) ** 2}).sort_values(["sid", "date"])
    var = d.groupby("sid")["y2"].transform(lambda s: s.shift(1).ewm(alpha=0.06, adjust=False).mean())
    d["vol"] = np.sqrt(var).clip(lower=1e-4)
    d["market"] = d.groupby("date")["vol"].transform("mean")
    d["market"] = d["market"].fillna(d["vol"].median())
    d["vol"] = d["vol"].fillna(d["market"])                      # first session of a stock
    d = d.sort_index()
    names = list(blob["price_features"])
    last = blob["Xp"][:, -1, [names.index(f) for f in VOL_FEATURES]].float().numpy()
    means = pd.DataFrame(last).groupby(d["date"].to_numpy()).transform("mean").to_numpy()
    rel = np.log(d["vol"] / d["market"]).clip(-3, 3)
    return torch.from_numpy(np.column_stack([d["market"], rel, means]).astype(np.float32))


# --------------------------------------------------------------------------- networks
def block(sizes, dropout, drop_narrow):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.LeakyReLU()]
        if drop_narrow or b > 8:
            layers.append(nn.Dropout(dropout))
    return layers


class QNN(nn.Module):
    def __init__(self, n_in, n_market, dropout=DROPOUT):
        super().__init__()
        self.net1 = nn.Sequential(*block([n_in, *HIDDEN1], dropout, False), nn.Linear(HIDDEN1[-1], N_Q))
        self.net2 = nn.Sequential(*block([n_market, *HIDDEN2], dropout, True), nn.Linear(HIDDEN2[-1], 1))
        nn.init.zeros_(self.net2[-1].weight); nn.init.ones_(self.net2[-1].bias)

    def forward(self, x, market, scale, author_details=False):
        """(stage-1 quantiles, final quantiles); stage 1 is on the return scale unless author_details."""
        z = self.net1(x)
        q1 = z * scale.unsqueeze(-1)
        if author_details:
            stage1 = torch.where(q1 < -1.0, -1.0 / scale.unsqueeze(-1).expand_as(z), z)
            return stage1, torch.clamp(q1 * self.net2(market), min=-1.0)
        floor = torch.full_like(q1, -1.0)
        q1 = torch.maximum(q1, floor)
        return q1, torch.maximum(q1 * self.net2(market), floor)


class AdaptedQNN(nn.Module):
    def __init__(self, n_in, n_stocks, n_market=len(VOL_FEATURES), stock_dim=16):
        super().__init__()
        self.stock_emb = nn.Embedding(n_stocks, stock_dim)
        self.trunk = QNN(n_in + 1 + n_market + stock_dim, n_market)
        self._stage1 = None

    def forward(self, Xp, Xn, sid, aux):
        x = torch.cat([Xp[:, -1], Xn[:, -1], aux[:, 1:], self.stock_emb(sid)], dim=-1)
        self._stage1 = ordered_quantiles(self.trunk.net1(x)) * aux[:, :1]
        return self._stage1 * torch.clamp(self.trunk.net2(aux[:, 2:]), min=1e-3)

    def loss(self, pred, y):
        return pinball_loss(self._stage1, y) + pinball_loss(pred, y)


# --------------------------------------------------------------------------- published training
def fit_member(model, x, market, scale, y, tr, ho, rng, device, author_details):
    """One fit with early stopping on the hold-out rows; loads the selected weights."""
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    w1, w2 = model.net1[0].weight, model.net2[0].weight
    target1 = y / scale if author_details else y

    def loss_of(rows):
        ix = torch.from_numpy(rows).to(device)
        s1, q = model(x[ix], market[ix], scale[ix], author_details)
        return (pinball_loss(s1, target1[ix]) + pinball_loss(q, y[ix])) / N_Q

    def holdout_loss():
        model.eval()
        with torch.no_grad():
            tot = sum(float(loss_of(ho[i:i + 20000])) * len(ho[i:i + 20000]) for i in range(0, len(ho), 20000))
        model.train()
        return tot / len(ho)

    best, best_state, wait, checks, step = float("inf"), None, 0, 0, 0
    model.train()
    while wait < PATIENCE and checks < EPOCHS:
        perm = rng.permutation(tr)
        starts = range(0, len(perm), BATCH)
        for i in starts:
            rows = perm[i:i + BATCH]
            if len(rows) > 1:
                l2 = torch.norm(w2) if author_details else (w2 ** 2).sum()
                loss = loss_of(rows) + 1e-4 * w1.abs().sum() + 1e-5 * w2.abs().sum() + 1e-5 * l2
                opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if (len(rows) > 1 and step % 300 == 0) if author_details else (i == starts[-1]):
                checks += 1
                val = holdout_loss()
                if val < best - 1e-5:
                    best, wait = val, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    wait += 1
                if wait >= PATIENCE or checks >= EPOCHS:
                    break
    model.load_state_dict(best_state)
    return best


def fit_published(blob, seed, members, device, author_details):
    """Mean quantiles of the ensemble for every row, and the members' weights."""
    aux = volatility_inputs(blob).to(device)
    x = torch.cat([blob["Xp"][:, -1].float().to(device), blob["Xn"][:, -1].float().to(device), aux[:, 1:]], dim=-1)
    market, scale, y = aux[:, 2:], aux[:, 0] * MONTHLY, blob["y"].float().to(device) * MONTHLY
    train = np.flatnonzero(blob["split"] == "train")
    preds, states = [], []
    for m in range(members):
        rng = np.random.default_rng(seed * 100 + m)
        torch.manual_seed(seed * 100 + m)
        perm = rng.permutation(train); n_ho = int(HOLDOUT * len(perm))
        ho, tr = np.sort(perm[:n_ho]), perm[n_ho:]
        model = QNN(x.shape[1], market.shape[1]).to(device)
        for _ in range(2 if author_details else 1):
            best = fit_member(model, x, market, scale, y, tr, ho, rng, device, author_details)
        print(f"  member {m + 1:>2}/{members}: hold-out loss {best:.5f}", flush=True)
        model.eval()
        with torch.no_grad():
            preds.append(torch.cat([model(x[i:i + 50000], market[i:i + 50000], scale[i:i + 50000])[1].cpu()
                                    for i in range(0, len(y), 50000)]) / MONTHLY)
        states.append({k: v.cpu() for k, v in model.state_dict().items()})
    return torch.stack(preds).mean(0).numpy(), states


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=C.DATASET)
    ap.add_argument("--no-news", action="store_true")
    version = ap.add_mutually_exclusive_group()
    version.add_argument("--adapted", action="store_true")
    version.add_argument("--author-details", action="store_true")
    ap.add_argument("--members", type=int, default=MEMBERS, help="networks in the published ensemble")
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
    version = "-adapted" if args.adapted else "-authors" if args.author_details else ""
    run = C.run_name(f"qnn{version}-{'nonews' if args.no_news else 'news'}", args.seed)
    if args.adapted:
        blob["aux"] = volatility_inputs(blob)
        model = AdaptedQNN(blob["Xp"].shape[-1] + blob["Xn"].shape[-1], len(blob["tickers"])).to(device)
        fit(model, blob, args, device)
        save_model(model, args, blob, run)
        P = predict(model, blob, device)
    else:
        P, states = fit_published(blob, args.seed, args.members, device, args.author_details)
        os.makedirs(args.models_dir, exist_ok=True)
        torch.save({"states": states, "args": vars(args), "tickers": blob["tickers"]},
                   os.path.join(args.models_dir, f"{run}.pt"))
        P = np.sort(P, axis=1)
    save_predictions(blob, P, args.preds_dir, [run])


if __name__ == "__main__":
    main()
