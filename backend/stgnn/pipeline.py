"""Panel in, forecasts and an honest comparison out."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import baselines, metrics, model
from .features import Split, make_windows
from .graph import contiguity_graph, empty_graph, shuffled_graph
from .ingest import FREQ, SEASON, DataError, Panel

LABELS = {
    "gnn": "GNN", "gnn_no_edges": "GNN, edges removed", "gnn_shuffled": "GNN, edges shuffled",
    "historical": "Trailing mean", "last": "Last period", "winters": "Holt-Winters",
    "forest": "Random forest", "mlp": "MLP",
}
MIN_PERIODS = 60


def area_km2(panel: Panel) -> np.ndarray:
    # Relative size is all PAI needs, so a local flat projection is enough.
    g = panel.areas.geoms
    k = np.cos(np.radians(np.mean([x.centroid.y for x in g])))
    return np.array([x.area for x in g]) * k * 111.32 ** 2


def run(panel: Panel, *, seeds: int = 3, horizon: int = 4, lags: int = 12, epochs: int = 80,
        split: Split | None = None, progress=lambda share, what: None) -> dict:
    y, (T, N) = panel.counts, panel.counts.shape
    if T < MIN_PERIODS:
        raise DataError(f"{T} {panel.period}s of records is too short to train and test on. "
                        f"At least {MIN_PERIODS} are needed; a shorter period may help.")
    g = contiguity_graph(panel.areas)
    w = make_windows(y, panel.periods, panel.period, lags, horizon)
    split = split or Split.by_fraction(T)
    tr, va, te = split.masks(w)
    if min(tr.any(1).sum(), va.any(1).sum(), te.all(1).sum()) < 4:
        raise DataError("Too few periods to hold out for testing.")

    # name -> list of forecasts, one per random seed
    preds: dict[str, list[np.ndarray]] = {
        "historical": [baselines.historical_mean(w, horizon)],
        "last": [baselines.last_value(y, w, horizon)],
        "winters": [baselines.winters(y, w, SEASON[panel.period], horizon, va)],
    }
    for k in ("forest", "mlp", "gnn", "gnn_no_edges", "gnn_shuffled"):
        preds[k] = []
    stop, attn, done, total = [], [], 0, seeds * 5 + 1
    test_rows = np.flatnonzero(te.any(1))
    for s in range(seeds):
        for k in ("forest", "mlp", "gnn", "gnn_no_edges", "gnn_shuffled"):
            progress(done / total, f"{LABELS[k]}, run {s + 1} of {seeds}")
            if k in ("forest", "mlp"):
                fn = baselines.random_forest if k == "forest" else baselines.mlp
                preds[k].append(fn(w, tr, va, s))
            else:
                gg = {"gnn": g, "gnn_no_edges": empty_graph(),
                      "gnn_shuffled": shuffled_graph(g, N, s)}[k]
                m, best = model.fit(w, gg, tr, va, seed=s, epochs=epochs)
                preds[k].append(model.predict(m, w, gg))
                if k == "gnn":
                    stop.append(best), attn.append(model.attention(m, w, g, test_rows))
            done += 1

    km2 = area_km2(panel)
    evaluation = _evaluate(preds, w, te, km2)
    gnn = np.mean(preds["gnn"], 0)

    progress(done / total, "Final model on all periods")
    # The live forecast may use every observed period: its future is genuinely unseen.
    m, _ = model.fit(w, g, tr | va | te, None, seed=0, epochs=int(np.median(stop)))
    live = model.predict(m, w, g)[-1]
    progress(1.0, "Done")

    rows = np.flatnonzero(te[:, 0])
    back = {"periods": [panel.periods[w.origin[r] + 1] for r in rows],
            "forecast": gnn[rows, :, 0], "observed": w.target[rows, :, 0],
            "baseline": preds["historical"][0][rows, :, 0],
            "flagged": metrics.flag(gnn[rows, :, 0], w.level[rows])}
    err = np.abs(back["forecast"] - back["observed"])
    last = pd.Period(panel.periods[-1], FREQ[panel.period])
    return {
        "evaluation": evaluation,
        "split": {"train": [panel.periods[0], panel.periods[split.val_start - 1]],
                  "validation": [panel.periods[split.val_start], panel.periods[split.test_start - 1]],
                  "test": [panel.periods[split.test_start], panel.periods[-1]],
                  "test_periods": int(T - split.test_start)},
        "settings": {"seeds": seeds, "horizon": horizon, "lags": lags, "period": panel.period,
                     "areas": N, "edges": int(g.edge_index.shape[1] // 2),
                     "flagged_per_period": metrics.n_flagged(N)},
        "backtest": back,
        "area_error": {"mae": err.mean(0), "baseline_mae":
                       np.abs(back["baseline"] - back["observed"]).mean(0),
                       "bias": (back["forecast"] - back["observed"]).mean(0)},
        "future": {"periods": [str((last + h).start_time.date()) for h in range(1, horizon + 1)],
                   "forecast": live.T, "flagged": metrics.flag(live.T, np.tile(w.level[-1], (horizon, 1)))},
        "graph": {"source": g.edge_index[0], "target": g.edge_index[1],
                  "weight": np.mean(attn, 0)},
        "_model": m,
    }


def _evaluate(preds: dict, w, te: np.ndarray, km2: np.ndarray) -> dict:
    H = w.target.shape[-1]
    out = {"by_horizon": [], "versus": {}}
    for h in range(H):
        r = np.flatnonzero(te[:, h])
        yy, table, series = w.target[r, :, h], {}, {}
        for k, runs in preds.items():
            pp = [metrics.per_period(yy, p[r, :, h], w.level[r], km2) for p in runs]
            each = [metrics.summarise(x) for x in pp]
            table[k] = {m: float(np.mean([e[m] for e in each])) for m in each[0]}
            table[k]["mae_seed_sd"] = float(np.std([e["mae"] for e in each]))
            # Averaging errors, not forecasts: this is the error of one run, not of an ensemble.
            series[k] = {m: np.mean([x[m] for x in pp], 0) for m in pp[0]}
        out["by_horizon"].append(table)
        if h == 0:
            for k in preds:
                if k != "gnn":
                    out["versus"][k] = {m: metrics.paired_interval(series["gnn"][m], series[k][m])
                                        for m in ("mae", "hit_rate")}
    return out
