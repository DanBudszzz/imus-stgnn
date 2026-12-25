"""Synthetic counts with a known answer. Used for the Imus demo and for control tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .graph import Graph


def simulate_counts(g: Graph, n: int, T: int, *, mean: float, spill: float, memory: float,
                    noise: float = 0.35, seed: int = 0) -> np.ndarray:
    """Poisson counts whose hidden log-activity remembers itself (`memory`) and, when
    `spill` > 0, spreads to neighbouring areas one period later."""
    rng = np.random.default_rng(seed)
    W = np.zeros((n, n))
    W[g.edge_index[1], g.edge_index[0]] = 1
    W /= W.sum(1, keepdims=True).clip(1)
    base = rng.normal(0, 0.6, n)
    base = 0.6 * base + 0.8 * W @ base
    x, out = np.zeros(n), np.zeros((T, n))
    for t in range(-30, T):
        x = memory * x + spill * W @ x + rng.normal(0, noise, n)
        if t >= 0:
            season = 0.15 * np.sin(2 * np.pi * t / 52)
            out[t] = rng.poisson(mean * np.exp(base - base.var() / 2 + season + x - x.var() / 2))
    return out


def to_incidents(y: np.ndarray, names: list[str], start: str, seed: int = 0) -> pd.DataFrame:
    """Expand weekly counts into one row per incident, on a random day of its week."""
    rng = np.random.default_rng(seed)
    t, a = np.nonzero(y)
    reps = y[t, a].astype(int)
    t, a = np.repeat(t, reps), np.repeat(a, reps)
    day = pd.Timestamp(start) + pd.to_timedelta(t * 7 + rng.integers(0, 7, len(t)), unit="D")
    df = pd.DataFrame({"date_reported": day.strftime("%Y-%m-%d"),
                       "barangay": np.array(names)[a]})
    return df.sort_values(["date_reported", "barangay"], ignore_index=True)
