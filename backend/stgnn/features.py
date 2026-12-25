"""Time-indexed node features. Everything at origin t uses counts up to and including t."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .ingest import SEASON

EPS = 0.5


@dataclass
class Windows:
    lags: np.ndarray     # [S, N, L] log-ratio of each recent count to the area's own level
    static: np.ndarray   # [S, N, F]
    level: np.ndarray    # [S, N] trailing mean, the starting point of every forecast
    target: np.ndarray   # [S, N, H] (NaN where the future is not observed yet)
    origin: np.ndarray   # [S] index of the last observed period


def trailing_mean(y: np.ndarray, window: int) -> np.ndarray:
    return pd.DataFrame(y).rolling(window, min_periods=1).mean().to_numpy()


def make_windows(y: np.ndarray, periods: list[str], period: str, lags: int = 12,
                 horizon: int = 4) -> Windows:
    T, N = y.shape
    season = SEASON[period]
    level_all = trailing_mean(y, max(season, lags))
    recent_all = trailing_mean(y, 4)
    # One full season first, so the level and last-season features exist when possible.
    start = min(max(season, lags), max(lags, T // 3)) - 1
    origins = np.arange(start, T)
    if len(origins) < 1:
        raise ValueError("not enough periods")
    m = level_all[origins]
    lag = np.stack([y[origins - k] for k in range(lags - 1, -1, -1)], -1)
    lag = np.log((lag + EPS) / (m[..., None] + EPS))
    # Same season last cycle, for each step ahead, averaged with its neighbours in time.
    last = np.zeros((len(origins), N, horizon))
    for h in range(1, horizon + 1):
        c = origins + h - season
        ok = c >= 1
        if ok.any():
            nearby = (y[c[ok] - 1] + y[c[ok]] + y[np.minimum(c[ok] + 1, origins[ok])]) / 3
            last[ok, :, h - 1] = np.log((nearby + EPS) / (level_all[c[ok]] + EPS))
    doy = pd.to_datetime(periods).dayofyear.to_numpy()[origins] / 365.25 * 2 * np.pi
    clock = np.broadcast_to(np.stack([np.sin(doy), np.cos(doy)], -1)[:, None], (len(origins), N, 2))
    static = np.concatenate([
        np.log(m + EPS)[..., None],
        np.log((recent_all[origins] + EPS) / (m + EPS))[..., None], last, clock], -1)
    target = np.full((len(origins), N, horizon), np.nan)
    for h in range(1, horizon + 1):
        ok = origins + h < T
        target[ok, :, h - 1] = y[origins[ok] + h]
    return Windows(lag.astype(np.float32), static.astype(np.float32), m.astype(np.float32),
                   target.astype(np.float32), origins)


@dataclass
class Split:
    """Period indices. Train targets < val_start <= val targets < test_start <= test targets."""
    val_start: int
    test_start: int

    @classmethod
    def by_fraction(cls, T: int, val: float = 0.15, test: float = 0.2) -> "Split":
        return cls(int(T * (1 - val - test)), int(T * (1 - test)))

    def masks(self, w: Windows):
        """Which (origin, step) targets belong to each part, by the date being forecast."""
        H = w.target.shape[-1]
        when = w.origin[:, None] + np.arange(1, H + 1)[None]
        seen = ~np.isnan(w.target[:, 0, :])
        return (seen & (when < self.val_start),
                seen & (when >= self.val_start) & (when < self.test_start),
                seen & (when >= self.test_start))
