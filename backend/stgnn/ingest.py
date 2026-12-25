"""Turn incident records plus a map into a (period x area) count panel.

Only the mapped date, area and count columns are ever read into the panel. Every other
column in an uploaded file is dropped here, before anything is stored.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from shapely import STRtree
from shapely.geometry import Point, shape

FREQ = {"day": "D", "week": "W-SUN", "month": "M"}
SEASON = {"day": 7, "week": 52, "month": 12}


class DataError(ValueError):
    """A problem with the supplied data that the person supplying it can fix."""


@dataclass
class Areas:
    ids: list[str]
    names: list[str]
    geoms: list
    geojson: dict


@dataclass
class Panel:
    counts: np.ndarray  # [T, N]
    periods: list[str]  # ISO start date of each period
    areas: Areas
    period: str = "week"
    report: dict = field(default_factory=dict)


def load_areas(geojson: dict, id_field: str, name_field: str | None = None) -> Areas:
    feats = [f for f in geojson.get("features", []) if f.get("geometry")]
    if len(feats) < 2:
        raise DataError("The map file needs at least two areas with shapes.")
    name_field = name_field or id_field
    ids, names, geoms, out = [], [], [], []
    for f in feats:
        props = f.get("properties") or {}
        if id_field not in props or name_field not in props:
            raise DataError(f"The map has an area without a '{id_field}' or '{name_field}' field.")
        g = shape(f["geometry"])
        if not g.is_valid:
            g = g.buffer(0)
        i, n = str(props[id_field]).strip(), str(props[name_field]).strip()
        ids.append(i), names.append(n), geoms.append(g)
        out.append({"type": "Feature", "id": i, "properties": {"id": i, "name": n},
                    "geometry": f["geometry"]})
    if len(set(ids)) != len(ids):
        raise DataError(f"'{id_field}' is not unique across the areas in the map file.")
    return Areas(ids, names, geoms, {"type": "FeatureCollection", "features": out})


def _norm(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    return s.str.replace(r"\.0$", "", regex=True)


def _match_areas(df: pd.DataFrame, areas: Areas, area: str | None, lat: str | None,
                 lon: str | None) -> np.ndarray:
    if area:
        by_id = {k: i for i, k in enumerate(_norm(pd.Series(areas.ids)))}
        norm_names = list(_norm(pd.Series(areas.names)))
        # A name shared by two areas cannot identify either of them.
        by_name = {k: i for i, k in enumerate(norm_names) if norm_names.count(k) == 1}
        key = _norm(df[area])
        return key.map(by_id).fillna(key.map(by_name)).fillna(-1).astype(int).to_numpy()
    if not (lat and lon):
        raise DataError("Choose an area column, or both a latitude and a longitude column.")
    la, lo = pd.to_numeric(df[lat], errors="coerce"), pd.to_numeric(df[lon], errors="coerce")
    ok = (la.notna() & lo.notna()).to_numpy()
    idx = np.full(len(df), -1)
    pts = [Point(x, y) for x, y in zip(lo[ok], la[ok])]
    if pts:
        p, a = STRtree(areas.geoms).query(pts, predicate="intersects")
        hit = np.full(len(pts), -1)
        hit[p[::-1]] = a[::-1]  # a point on a shared border goes to one area, once
        idx[np.flatnonzero(ok)] = hit
    return idx


def build_panel(df: pd.DataFrame, areas: Areas, *, date: str, area: str | None = None,
                lat: str | None = None, lon: str | None = None, count: str | None = None,
                period: str = "week") -> Panel:
    if period not in FREQ:
        raise DataError(f"Period must be one of {', '.join(FREQ)}.")
    used = [c for c in (date, area, lat, lon, count) if c]
    if missing := [c for c in used if c not in df.columns]:
        raise DataError(f"Column not found in the records file: {', '.join(missing)}.")
    dropped = [c for c in df.columns if c not in used]
    df = df[used]
    when = pd.to_datetime(df[date], errors="coerce", format="mixed")
    if getattr(when.dt, "tz", None) is not None:
        when = when.dt.tz_localize(None)
    n = (pd.to_numeric(df[count], errors="coerce") if count
         else pd.Series(1.0, index=df.index))
    where = _match_areas(df, areas, area, lat, lon)
    bad_date, bad_area = when.isna().to_numpy(), where < 0
    bad_n = (n.isna() | (n < 0)).to_numpy()
    keep = ~(bad_date | bad_area | bad_n)
    if not keep.any():
        raise DataError("No record matched both a valid date and an area on the map. "
                        "Check the column choices.")
    when, n, where = when[keep], n[keep].to_numpy(float), where[keep]
    first, last = when.min().normalize(), when.max().normalize()

    def tabulate(p: str):
        idx = pd.period_range(first, last, freq=FREQ[p])
        # Partial first and last periods would look like a drop in incidents.
        if len(idx) > 1 and idx[0].start_time < first:
            idx = idx[1:]
        if len(idx) > 1 and idx[-1].end_time.normalize() > last:
            idx = idx[:-1]
        t = idx.get_indexer(when.dt.to_period(FREQ[p]))
        y = np.zeros((len(idx), len(areas.ids)))
        ok = t >= 0
        np.add.at(y, (t[ok], where[ok]), n[ok])
        return idx, y

    coverage = {}
    for p in FREQ:
        idx, y = tabulate(p)
        coverage[p] = {"periods": len(idx), "mean_count": round(float(y.mean()), 3),
                       "zero_share": round(float((y == 0).mean()), 3)}
    idx, y = tabulate(period)
    report = {
        "rows": int(len(df)), "rows_used": int(keep.sum()),
        "rows_bad_date": int(bad_date.sum()),
        "rows_unmatched_area": int((bad_area & ~bad_date).sum()),
        "rows_bad_count": int((bad_n & ~bad_date & ~bad_area).sum()),
        "columns_dropped": dropped, "first_date": str(first.date()),
        "last_date": str(last.date()), "coverage": coverage,
        "areas_without_records": int((y.sum(0) == 0).sum()),
    }
    return Panel(y, [str(p.start_time.date()) for p in idx], areas, period, report)
