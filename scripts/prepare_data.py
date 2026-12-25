"""Rebuild the bundled datasets from their public sources.

    python scripts/prepare_data.py            # download and rebuild everything
    python scripts/prepare_data.py --raw DIR  # reuse files already downloaded to DIR
"""
import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import mapping, shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from stgnn.graph import contiguity_graph  # noqa: E402
from stgnn.ingest import load_areas  # noqa: E402
from stgnn.simulate import simulate_counts, to_incidents  # noqa: E402

CHICAGO = "https://data.cityofchicago.org/resource/"
OFFENCES = ("THEFT", "BURGLARY", "ROBBERY", "MOTOR VEHICLE THEFT")
SOURCES = {
    "chicago_daily.csv": CHICAGO + "ijzp-q8t2.csv?" + urllib.parse.urlencode({
        "$select": "community_area,date_trunc_ymd(date) as day,count(*) as n",
        "$where": "date >= '2018-01-01' AND date < '2026-01-01' AND primary_type in("
                  + ",".join(f"'{o}'" for o in OFFENCES) + ")",
        "$group": "community_area,day", "$order": "day,community_area", "$limit": "400000"}),
    "chicago_areas.geojson": CHICAGO + "igwz-8jzy.geojson?$limit=100",
    "imus.geojson": "https://raw.githubusercontent.com/faeldon/philippines-json-maps/master/"
                    "latest/geojson/municities/medres/bgysubmuns-municity-402109000.0.01.json",
}


def simplify(path: Path, tolerance: float, props) -> dict:
    """Simplify all areas together, so shared borders stay shared."""
    feats = json.loads(path.read_text())["features"]
    geoms = [shape(f["geometry"]).buffer(0) for f in feats]
    if tolerance:
        geoms = shapely.coverage_simplify(geoms, tolerance)
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": props(f["properties"]),
         "geometry": mapping(shapely.set_precision(g, 1e-5))} for f, g in zip(feats, geoms)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    raw = ap.parse_args().raw
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if not (raw / name).exists():
            print("downloading", name)
            urllib.request.urlretrieve(url, raw / name)

    out = ROOT / "data" / "chicago"
    df = pd.read_csv(raw / "chicago_daily.csv", dtype={"community_area": "string"})
    df["day"] = df["day"].str[:10]
    df.to_csv(out / "daily_counts.csv.gz", index=False,
              compression={"method": "gzip", "mtime": 0})
    gj = simplify(raw / "chicago_areas.geojson", 0.0006,
                  lambda p: {"code": p["area_numbe"], "name": p["community"].title()})
    (out / "areas.geojson").write_text(json.dumps(gj, separators=(",", ":")))

    out = ROOT / "data" / "imus"
    gj = simplify(raw / "imus.geojson", 0,
                  lambda p: {"psgc": str(p["adm4_psgc"]), "name": p["adm4_en"]})
    (out / "barangays.geojson").write_text(json.dumps(gj, separators=(",", ":")))
    areas = load_areas(gj, "psgc", "name")
    g = contiguity_graph(areas)
    y = simulate_counts(g, len(areas.ids), 208, mean=1.5, spill=0.45, memory=0.4, seed=2026)
    to_incidents(y, areas.names, "2022-01-03", seed=2026).to_csv(
        out / "SYNTHETIC_incidents.csv", index=False)
    print("chicago rows", len(df), "| imus synthetic incidents", int(np.sum(y)))


if __name__ == "__main__":
    main()
