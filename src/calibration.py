"""Past-only, stock-specific conformal calibration and interval scores.

For one stock and one nominal level, the lower and upper errors of past forecasts are normalized by the raw
interval width: (L - y) / w below and (y - U) / w above (positive = outside the bound). Their empirical
(1 - alpha/2) quantiles give the correction factors, and the calibrated interval is
[L - q_lo * w, U + q_hi * w]. The history starts with the validation period and grows with every test
session, after that session's forecast has been made.
"""
import math
from bisect import insort

import numpy as np


def past_quantiles(history, new, level):
    """Finite-sample conformal quantile available before each element of `new`: the quantile over the
    history and all earlier elements (np.quantile, method 'higher', at ceil((n + 1) * level) / n)."""
    s = sorted(history[np.isfinite(history)].tolist())
    out = np.zeros(len(new))
    for i, e in enumerate(new.tolist()):
        n = len(s)
        if n:
            out[i] = s[math.ceil((n - 1) * min(1.0, math.ceil((n + 1) * level) / n))]
        if math.isfinite(e):
            insort(s, e)
    return out


def calibrate(val, test, lo_col, hi_col, cov):
    """Calibrated (lower, upper) bounds for every test row. `val` and `test` are date-sorted
    prediction frames of one stock with columns lo_col, hi_col and y."""
    level = 1 - (1 - cov) / 2.0
    vl, vh, vy = (val[c].to_numpy(float) for c in (lo_col, hi_col, "y"))
    tl, th, ty = (test[c].to_numpy(float) for c in (lo_col, hi_col, "y"))
    wv, wt = np.maximum(vh - vl, 1e-9), np.maximum(th - tl, 1e-9)
    q_lo = past_quantiles((vl - vy) / wv, (tl - ty) / wt, level)
    q_hi = past_quantiles((vy - vh) / wv, (ty - th) / wt, level)
    return tl - q_lo * wt, th + q_hi * wt


def winkler(y, lo, hi, alpha):
    """Winkler interval score of every observation (log-return units)."""
    return (hi - lo) + np.where(y < lo, (2 / alpha) * (lo - y), 0.0) + np.where(y > hi, (2 / alpha) * (y - hi), 0.0)


def pinball(y, q, tau):
    """Pinball (quantile) loss of every observation."""
    return np.maximum(tau * (y - q), (tau - 1) * (y - q))
