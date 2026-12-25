"""Error and hotspot measures, with one hotspot rule applied to every model."""
from __future__ import annotations

import math

import numpy as np

HOTSPOT_SHARE = 0.10


def n_flagged(N: int, share: float = HOTSPOT_SHARE) -> int:
    return max(1, math.ceil(share * N))


def flag(forecast: np.ndarray, level: np.ndarray, share: float = HOTSPOT_SHARE) -> np.ndarray:
    """The hotspot rule: the top 10% of areas by forecast count, in each period.

    Equal forecasts are ordered by the area's trailing mean, for every model alike.
    """
    k = n_flagged(forecast.shape[1], share)
    out = np.zeros(forecast.shape, bool)
    for t in range(len(forecast)):
        out[t, np.lexsort((-level[t], -forecast[t]))[:k]] = True
    return out


def observed_hotspots(y: np.ndarray, share: float = HOTSPOT_SHARE) -> np.ndarray:
    """Same rule on what happened. Areas tied at the cut-off all count; zeros never do."""
    k = n_flagged(y.shape[1], share)
    cut = np.sort(y, 1)[:, -k][:, None]
    return (y >= cut) & (y > 0)


def per_period(y: np.ndarray, p: np.ndarray, level: np.ndarray, km2: np.ndarray) -> dict:
    """Each measure by held-out period [T], so models can be compared period by period."""
    f, o = flag(p, level), observed_hotspots(y)
    total, hit = y.sum(1), (y * f).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(total > 0, hit / total, np.nan)
        tp = (f & o).sum(1)
        return {
            "mae": np.abs(y - p).mean(1), "mse": ((y - p) ** 2).mean(1),
            "hit_rate": rate, "pai": rate / ((f * km2).sum(1) / km2.sum()),
            "f1": np.where(o.any(1), 2 * tp / (f.sum(1) + o.sum(1)), np.nan),
        }


def summarise(pp: dict) -> dict:
    s = {k: float(np.nanmean(v)) for k, v in pp.items() if k != "mse"}
    s["rmse"] = float(np.sqrt(np.mean(pp["mse"])))
    return s


def paired_interval(a: np.ndarray, b: np.ndarray, block: int = 4, n: int = 5000,
                    seed: int = 0) -> dict:
    """Mean of a - b with a 95% moving-block bootstrap interval over periods.

    Blocks keep neighbouring periods together, because their errors are correlated.
    """
    d = np.asarray(a) - np.asarray(b)
    d = d[~np.isnan(d)]
    T = len(d)
    block = max(1, min(block, T // 2))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, T - block + 1, (n, math.ceil(T / block)))
    idx = (starts[..., None] + np.arange(block)).reshape(n, -1)[:, :T]
    lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
    return {"diff": float(d.mean()), "low": float(lo), "high": float(hi)}
