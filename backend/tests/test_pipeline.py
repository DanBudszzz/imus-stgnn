import json

import numpy as np
import pandas as pd
import pytest
import torch

from stgnn import baselines, metrics, model
from stgnn.benchmark import ROOT, chicago_panel, chicago_split
from stgnn.features import Split, make_windows
from stgnn.graph import contiguity_graph, empty_graph
from stgnn.ingest import DataError, build_panel, load_areas


def grid(n=4, gap=0.0):
    feats = []
    for r in range(n):
        for c in range(n):
            x0, y0, x1, y1 = c + gap, r + gap, c + 1 - gap, r + 1 - gap
            feats.append({"type": "Feature", "properties": {"id": f"{r}{c}", "name": f"Area {r}{c}"},
                          "geometry": {"type": "Polygon", "coordinates": [
                              [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}})
    return load_areas({"type": "FeatureCollection", "features": feats}, "id", "name")


def weeks(T):
    return [str(p.start_time.date()) for p in pd.period_range("2020-01-06", periods=T, freq="W-SUN")]


@pytest.fixture(scope="module")
def world():
    areas = grid()
    y = np.random.default_rng(0).poisson(4, (120, 16)).astype(float)
    return areas, y, contiguity_graph(areas)


# --- no peeking at the future -------------------------------------------------------------

def test_inputs_never_contain_the_future(world):
    _, y, _ = world
    cut = 90
    changed = y.copy()
    changed[cut + 1:] = 999
    a, b = make_windows(y, weeks(120), "week"), make_windows(changed, weeks(120), "week")
    past = a.origin <= cut
    for f in ("lags", "static", "level"):
        np.testing.assert_array_equal(getattr(a, f)[past], getattr(b, f)[past])


@pytest.mark.parametrize("name", ["winters", "forest", "mlp", "gnn"])
def test_test_period_counts_cannot_change_earlier_forecasts(world, name):
    """Scramble the test period; forecasts issued before it must be bit-for-bit the same."""
    _, y, g = world
    split, out = Split(80, 100), []
    for scramble in (False, True):
        yy = y.copy()
        if scramble:
            yy[split.test_start:] = np.random.default_rng(1).poisson(50, yy[split.test_start:].shape)
        w = make_windows(yy, weeks(120), "week")
        tr, va, _ = split.masks(w)
        if name == "winters":
            p = baselines.winters(yy, w, 52, 4, va)
        elif name == "gnn":
            m, _ = model.fit(w, g, tr, va, epochs=3)
            p = model.predict(m, w, g)
        else:
            p = {"forest": baselines.random_forest, "mlp": baselines.mlp}[name](w, tr, va, 0)
        out.append(p[w.origin < split.test_start])
    np.testing.assert_allclose(out[0], out[1], rtol=1e-6)


def test_split_is_by_forecast_date_and_disjoint(world):
    _, y, _ = world
    w, s = make_windows(y, weeks(120), "week"), Split(80, 100)
    tr, va, te = s.masks(w)
    when = w.origin[:, None] + np.arange(1, 5)
    assert when[tr].max() < 80 <= when[va].min() and when[va].max() < 100 <= when[te].min()
    assert not (tr & va).any() and not (va & te).any()


# --- graph --------------------------------------------------------------------------------

@pytest.mark.parametrize("gap", [0.0, 0.003])
def test_grid_neighbours_share_an_edge_not_a_corner(gap):
    g = contiguity_graph(grid(4, gap))
    assert g.edge_index.shape[1] == 2 * 24  # a 4x4 grid has 24 shared sides
    assert g.edge_attr[:, 0].max() <= 0.3


def test_disconnected_areas_are_joined():
    import networkx as nx
    a = grid(2)
    from shapely.affinity import translate
    a.geoms[3] = translate(a.geoms[3], 10, 10)
    assert nx.is_connected(contiguity_graph(a).to_networkx(4))


def test_model_runs_on_a_different_city_and_ignores_node_order(world):
    """Context independence as a property of the code: one set of weights, any graph."""
    _, y, g = world
    w = make_windows(y, weeks(120), "week")
    m = model.STGNN(w.static.shape[-1], 4).eval()
    torch.nn.init.normal_(m.out[-1].weight, std=0.3)
    base = model.predict(m, w, g)
    perm = np.random.default_rng(0).permutation(16)
    from stgnn.graph import Graph
    where = np.argsort(perm)
    moved = model.predict(m, make_windows(y[:, perm], weeks(120), "week"),
                          Graph(where[g.edge_index], g.edge_attr))
    np.testing.assert_allclose(moved, base[:, perm], rtol=1e-4)
    small = grid(3)
    y9 = y[:, :9]
    assert model.predict(m, make_windows(y9, weeks(120), "week"), contiguity_graph(small)).shape[1] == 9


def test_neighbours_matter_only_through_edges(world):
    _, y, g = world
    m = model.STGNN(make_windows(y, weeks(120), "week").static.shape[-1], 4).eval()
    torch.nn.init.normal_(m.out[-1].weight, std=0.3)
    bumped = y.copy()
    bumped[-1, 0] += 40
    w0, w1 = (make_windows(v, weeks(120), "week") for v in (y, bumped))
    delta = lambda gr: np.abs(model.predict(m, w1, gr)[-1] - model.predict(m, w0, gr)[-1]).max(1)
    assert (delta(empty_graph())[1:] == 0).all()
    assert delta(g)[1] > 0 and delta(g)[15] == 0  # neighbour moves; far corner is out of reach


# --- hotspot rule and measures ------------------------------------------------------------

def test_hotspot_rule_and_measures_by_hand():
    y = np.array([[10., 0, 5, 5] + [0] * 6])
    p = np.array([[1., 9, 2, 3] + [0] * 6])
    level = np.zeros_like(y)
    r = metrics.per_period(y, y, level, np.ones(10))
    assert r["hit_rate"][0] == 0.5 and r["pai"][0] == 5 and r["f1"][0] == 1
    assert metrics.per_period(y, p, level, np.ones(10))["hit_rate"][0] == 0
    assert metrics.flag(p, level).sum() == 1


def test_no_observed_hotspots_when_nothing_happened():
    assert not metrics.observed_hotspots(np.zeros((1, 20))).any()


def test_paired_interval_covers_a_known_shift():
    rng = np.random.default_rng(0)
    b = rng.normal(5, 1, 100)
    r = metrics.paired_interval(b - 0.5 + rng.normal(0, 0.1, 100), b)
    assert r["low"] < -0.5 < r["high"] < 0


# --- ingestion ----------------------------------------------------------------------------

def test_ingestion_accounts_for_every_row_and_drops_other_columns():
    df = pd.DataFrame({
        "when": ["2024-01-01", "2024-01-09", "not a date", "2024-01-20", "2024-01-28"],
        "place": ["Area 00", "area  01", "Area 00", "Nowhere", "11"],
        "victim_name": ["x"] * 5})
    p = build_panel(df, grid(2), date="when", area="place")
    r = p.report
    assert (r["rows"], r["rows_used"], r["rows_bad_date"], r["rows_unmatched_area"]) == (5, 3, 1, 1)
    assert r["columns_dropped"] == ["victim_name"]
    assert p.periods[0] == "2024-01-01" and p.counts.sum() == 3


def test_points_are_placed_in_polygons():
    df = pd.DataFrame({"d": ["2024-01-01", "2024-01-14", "2024-01-07"],
                       "y": [0.5, 1.5, 50], "x": [0.5, 0.5, 50]})
    p = build_panel(df, grid(2), date="d", lat="y", lon="x")
    assert p.counts.sum(0).tolist() == [1, 0, 1, 0] and p.report["rows_unmatched_area"] == 1


def test_partial_last_period_is_dropped():
    df = pd.DataFrame({"d": pd.date_range("2024-01-01", "2024-01-17").astype(str), "a": "Area 00"})
    assert build_panel(df, grid(2), date="d", area="a").counts[:, 0].tolist() == [7, 7]


def test_bad_columns_give_a_clear_error():
    with pytest.raises(DataError, match="nope"):
        build_panel(pd.DataFrame({"d": ["2024-01-01"]}), grid(2), date="d", area="nope")


# --- bundled data -------------------------------------------------------------------------

def test_imus_map_has_every_barangay():
    gj = json.loads((ROOT / "data/imus/barangays.geojson").read_text())
    a = load_areas(gj, "psgc", "name")
    assert len(a.ids) == 97 and len(set(a.names)) == 97


def test_chicago_split_is_the_registered_one():
    p = chicago_panel()
    s = chicago_split(p)
    assert p.counts.shape[1] == 77
    assert p.periods[s.val_start][:4] == "2024" and p.periods[s.test_start][:4] == "2025"
    assert p.periods[-1] < "2026"
