"""Run the full comparison and write one file per run to results/.

    python -m stgnn.benchmark            # everything (5 seeds)
    python -m stgnn.benchmark --seeds 1 --only chicago
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import pipeline
from .features import Split
from .graph import contiguity_graph
from .ingest import Panel, build_panel, load_areas
from .simulate import simulate_counts
from .store import Encoder

ROOT = Path(__file__).resolve().parents[2]


def chicago_panel(period: str = "week") -> Panel:
    d = ROOT / "data" / "chicago"
    areas = load_areas(json.loads((d / "areas.geojson").read_text()), "code", "name")
    df = pd.read_csv(d / "daily_counts.csv.gz", dtype={"community_area": "string"})
    return build_panel(df, areas, date="day", area="community_area", count="n", period=period)


def chicago_split(panel: Panel) -> Split:
    """Fixed in advance: train to the end of 2023, validate on 2024, test on 2025."""
    p = np.array(panel.periods)
    return Split(int(np.searchsorted(p, "2024-01-01")), int(np.searchsorted(p, "2025-01-01")))


def control_panel(spill: float, memory: float, mean: float = 6, seed: int = 7) -> Panel:
    """Imus geometry, simulated counts whose true spatial behaviour is known."""
    gj = json.loads((ROOT / "data" / "imus" / "barangays.geojson").read_text())
    areas = load_areas(gj, "psgc", "name")
    y = simulate_counts(contiguity_graph(areas), len(areas.ids), 260, mean=mean, spill=spill,
                        memory=memory, seed=seed)
    weeks = pd.period_range("2021-01-04", periods=260, freq="W-SUN")
    return Panel(y, [str(p.start_time.date()) for p in weeks], areas)


def imus_demo_panel() -> Panel:
    d = ROOT / "data" / "imus"
    areas = load_areas(json.loads((d / "barangays.geojson").read_text()), "psgc", "name")
    return build_panel(pd.read_csv(d / "SYNTHETIC_incidents.csv"), areas,
                       date="date_reported", area="barangay")


# Runs shown in the dashboard keep their full forecasts, so the examples open already trained.
SHOWN = {"chicago": "chicago", "imus_demo_synthetic": "imus"}
RUNS = {
    "chicago": lambda: (p := chicago_panel(), chicago_split(p)),
    "imus_demo_synthetic": lambda: (imus_demo_panel(), None),
    "control_spillover": lambda: (control_panel(spill=0.55, memory=0.3), None),
    "control_strong_spillover": lambda: (control_panel(spill=0.9, memory=0.05, mean=20), None),
    "control_no_spillover": lambda: (control_panel(spill=0.0, memory=0.85), None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--only", choices=RUNS, nargs="*")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.only or RUNS:
        t0 = time.time()
        panel, split = RUNS[name]()
        r = pipeline.run(panel, seeds=a.seeds, split=split)
        result = {k: r[k] for k in ("evaluation", "split", "settings")} | {"ingestion": panel.report}
        (a.out / f"{name}.json").write_text(json.dumps(result, indent=1))
        if name in SHOWN:
            full = {k: v for k, v in r.items() if not k.startswith("_")}
            (ROOT / "data" / SHOWN[name] / "result.json").write_text(json.dumps(full, cls=Encoder))
        print(f"\n{name}  ({time.time() - t0:.0f}s, {r['settings']['edges']} edges, "
              f"{r['split']['test_periods']} test periods)")
        for k, m in sorted(r["evaluation"]["by_horizon"][0].items(), key=lambda x: x[1]["mae"]):
            v = r["evaluation"]["versus"].get(k, {}).get("mae")
            ci = f"  GNN minus this: {v['diff']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]" if v else ""
            print(f"  {pipeline.LABELS[k]:22s} MAE {m['mae']:.4f}  RMSE {m['rmse']:.4f}  "
                  f"hit {m['hit_rate']:.3f}  PAI {m['pai']:.2f}  F1 {m['f1']:.3f}{ci}")


if __name__ == "__main__":
    main()
