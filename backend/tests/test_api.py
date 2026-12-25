import json
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from stgnn import store
    store.HOME = tmp_path_factory.mktemp("storage")
    import app
    with TestClient(app.app) as c:
        yield c


def files(n=3, T=70, extra=True):
    feats = [{"type": "Feature", "properties": {"code": f"A{r}{c}", "name": f"Area {r}{c}"},
              "geometry": {"type": "Polygon", "coordinates": [
                  [[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1], [c, r]]]}}
             for r in range(n) for c in range(n)]
    y = np.random.default_rng(0).poisson(3, (T, n * n))
    t, a = np.nonzero(y)
    df = pd.DataFrame({"when": (pd.Timestamp("2023-01-02") + pd.to_timedelta(7 * t, "D")).astype(str),
                       "where": [f"A{i // n}{i % n}" for i in a], "n": y[t, a]})
    # Close the last week, so it counts as complete.
    df.loc[len(df)] = [str((pd.Timestamp("2023-01-02") + pd.Timedelta(days=7 * T - 1)).date()), "A00", 1]
    if extra:
        df["victim"] = "SECRET-NAME"
    return {"records": ("r.csv", df.to_csv(index=False)),
            "areas": ("a.geojson", json.dumps({"type": "FeatureCollection", "features": feats}))}


MAP = {"name": "Test town", "date": "when", "area": "where", "count": "n",
       "area_id": "code", "area_name": "name", "period": "week"}


def test_examples_are_installed_and_imus_is_marked_synthetic(client):
    d = {x["id"]: x for x in client.get("/api/datasets").json()}
    assert d["imus-demo"]["synthetic"] and d["imus-demo"]["areas"] == 97
    assert not d["chicago"]["synthetic"] and d["chicago"]["areas"] == 77


def test_upload_train_review_delete(client):
    from stgnn import store
    r = client.post("/api/datasets", files=files(), data={"mapping": json.dumps(MAP)})
    assert r.status_code == 201, r.text
    m = r.json()
    assert m["report"]["columns_dropped"] == ["victim"] and len(m["periods"]) == 70
    saved = b"".join(p.read_bytes() for p in (store.HOME / m["id"]).iterdir())
    assert b"SECRET-NAME" not in saved

    j = client.post(f"/api/datasets/{m['id']}/train?seeds=1").json()
    for _ in range(600):
        j = client.get(f"/api/jobs/{j['id']}").json()
        if j["state"] != "running":
            break
        time.sleep(0.2)
    assert j["state"] == "done", j
    res = client.get(f"/api/datasets/{m['id']}").json()["result"]
    assert np.shape(res["future"]["forecast"]) == (4, 9)
    assert np.sum(res["future"]["flagged"][0]) == 1
    assert res["backtest"]["periods"][0] >= res["split"]["test"][0]
    assert set(res["evaluation"]["by_horizon"][0]) >= {"gnn", "gnn_no_edges", "winters", "forest"}
    assert client.delete(f"/api/datasets/{m['id']}").status_code == 204
    assert client.get(f"/api/datasets/{m['id']}").status_code == 404


@pytest.mark.parametrize("change, text", [
    ({"date": "nope"}, "Column not found"), ({"area_id": "zzz"}, "zzz"),
    ({"area": "victim"}, "No record matched")])
def test_mistakes_get_a_readable_message(client, change, text):
    r = client.post("/api/datasets", files=files(), data={"mapping": json.dumps(MAP | change)})
    assert r.status_code == 422 and text in r.json()["detail"]


def test_not_geojson_and_too_short(client):
    f = files() | {"areas": ("a.geojson", "hello")}
    assert "GeoJSON" in client.post("/api/datasets", files=f, data={"mapping": json.dumps(MAP)}).json()["detail"]
    m = client.post("/api/datasets", files=files(T=20), data={"mapping": json.dumps(MAP)}).json()
    j = client.post(f"/api/datasets/{m['id']}/train").json()
    for _ in range(50):
        j = client.get(f"/api/jobs/{j['id']}").json()
        if j["state"] != "running":
            break
        time.sleep(0.1)
    assert j["state"] == "failed" and "too short" in j["error"]


def test_bundled_examples_cannot_be_deleted_and_bad_ids_are_404(client):
    assert client.delete("/api/datasets/chicago").status_code == 400
    assert client.get("/api/datasets/..%2F..").status_code == 404
