"""Comparison forecasts. Each returns [S, N, H], aligned with the GNN's windows, and sees
only the information available at the forecast origin."""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .features import Windows


def historical_mean(w: Windows, H: int) -> np.ndarray:
    return np.repeat(w.level[..., None], H, -1)


def last_value(y: np.ndarray, w: Windows, H: int) -> np.ndarray:
    return np.repeat(y[w.origin][..., None], H, -1)


def _winters(y: np.ndarray, season: int, H: int, a: float, b: float, c: float) -> np.ndarray:
    """Additive Holt-Winters, run forward once. out[t] holds forecasts made after seeing t."""
    T, N = y.shape
    out = np.full((T, N, H), np.nan)
    seasonal = T >= 2 * season
    s = np.zeros((T + H + season, N))
    n0 = season if seasonal else min(T, 8)
    lv, tr = y[:n0].mean(0), np.zeros(N)
    if seasonal:
        s[season:2 * season] = y[:season] - lv
    # s[t + season] is the seasonal term for period t, last updated one season earlier.
    for t in range(n0, T):
        st = s[t] if seasonal else 0.0
        prev = lv
        lv = a * (y[t] - st) + (1 - a) * (lv + tr)
        tr = b * (lv - prev) + (1 - b) * tr
        if seasonal:
            s[t + season] = c * (y[t] - lv) + (1 - c) * st
        for h in range(1, H + 1):
            # The term for t+h lives at s[t+h], written when period t+h-season was seen.
            out[t, :, h - 1] = lv + h * tr + (s[t + h] if seasonal and h <= season else 0.0)
    return np.clip(out, 0, None)


def winters(y: np.ndarray, w: Windows, season: int, H: int, val: np.ndarray) -> np.ndarray:
    best, best_err = None, np.inf
    for a, b, c in itertools.product((0.05, 0.1, 0.2, 0.4), (0.0, 0.02), (0.02, 0.1, 0.3)):
        p = _winters(y, season, H, a, b, c)[w.origin]
        e = _masked_mse(p, w.target, val)
        if e < best_err:
            best, best_err = p, e
    if best is None:
        raise ValueError("not enough history for Holt-Winters")
    return np.where(np.isnan(best), historical_mean(w, H), best)


def _masked_mse(p, y, mask) -> float:
    m = np.broadcast_to(mask[:, None, :], y.shape) & ~np.isnan(p)
    return float(np.mean((p[m] - y[m]) ** 2)) if m.any() else np.inf


def _pooled(make, grid, w: Windows, train: np.ndarray, val: np.ndarray, seed: int) -> np.ndarray:
    """One model shared by all areas, on the GNN's own inputs minus the graph.

    The target is the scaled departure from the area's level, so large and small areas
    carry similar weight, as they do under the GNN's Poisson loss.
    """
    S, N, H = w.target.shape
    X = np.concatenate([w.lags, w.static], -1).reshape(S * N, -1)
    scale = np.sqrt(w.level + 0.5)[..., None]
    z = ((w.target - w.level[..., None]) / scale)
    rows = np.flatnonzero(train.all(1))
    pick = np.zeros((S, N), bool)
    pick[rows] = True
    sc = StandardScaler().fit(X[pick.ravel()])
    Xs, zt = sc.transform(X), z[rows].reshape(-1, H)
    best, best_err = None, np.inf
    for params in grid:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = make(params, seed).fit(Xs[pick.ravel()], zt if H > 1 else zt.ravel())
        p = np.clip(m.predict(Xs).reshape(S, N, H) * scale + w.level[..., None], 0, None)
        e = _masked_mse(p, w.target, val)
        if e < best_err:
            best, best_err = p, e
    return best


def random_forest(w, train, val, seed):
    return _pooled(lambda leaf, s: RandomForestRegressor(
        150, min_samples_leaf=leaf, max_features=0.4, max_samples=0.5, n_jobs=torch.get_num_threads(), random_state=s),
        (10, 40), w, train, val, seed)


def mlp(w, train, val, seed):
    return _pooled(lambda p, s: MLPRegressor(
        hidden_layer_sizes=(32, 32), alpha=p[0], max_iter=p[1], batch_size=512, learning_rate_init=2e-3,
        random_state=s), ((1e-2, 8), (1e-2, 25), (1.0, 25)), w, train, val, seed)
