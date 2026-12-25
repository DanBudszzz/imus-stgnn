"""HTTP API. Start with: uvicorn app:app --app-dir backend"""
from __future__ import annotations

import io
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from stgnn import pipeline, store
from stgnn.benchmark import chicago_panel, chicago_split, imus_demo_panel
from stgnn.graph import contiguity_graph
from stgnn.ingest import DataError, build_panel, load_areas

MAX_BYTES = 60 * 1024 * 1024
EXAMPLES = {
    "imus-demo": ("Imus, Cavite (synthetic demo)", True,
                  "Real barangay boundaries. Incident records are computer-generated."),
    "chicago": ("Chicago, property crime", False,
                "Chicago Police Department records, City of Chicago Data Portal."),
}
# One training run at a time: each already uses every core.
worker = ThreadPoolExecutor(max_workers=1)
jobs: dict[str, dict] = {}
lock = threading.Lock()


def install_examples() -> None:
    have = {m["id"] for m in store.listing()}
    for id, (name, synthetic, source) in EXAMPLES.items():
        if id in have:
            continue
        panel = chicago_panel() if id == "chicago" else imus_demo_panel()
        store.save_panel(name, panel, source, synthetic, id=id)
        trained = store.ROOT / "data" / id.removesuffix("-demo") / "result.json"
        if trained.exists():
            store.save_result(id, json.loads(trained.read_text()))


@asynccontextmanager
async def lifespan(_: FastAPI):
    install_examples()
    yield


app = FastAPI(title="Area forecast API", lifespan=lifespan)


@app.exception_handler(DataError)
async def data_error(_, e: DataError):
    return JSONResponse({"detail": str(e)}, 422)


@app.exception_handler(KeyError)
async def missing(_, e: KeyError):
    return JSONResponse({"detail": "That dataset does not exist."}, 404)


@app.get("/api/datasets")
def datasets():
    return store.listing()


@app.get("/api/datasets/{id}")
def dataset(id: str):
    panel = store.load_panel(id)
    g = contiguity_graph(panel.areas)
    return JSONResponse(json.loads(json.dumps(
        {"meta": store.meta(id), "geojson": panel.areas.geojson, "counts": panel.counts,
         "edges": g.edge_index, "result": store.result(id) if store.meta(id)["trained"] else None,
         "labels": pipeline.LABELS, "job": running(id)}, cls=store.Encoder)))


async def _read(f: UploadFile, what: str) -> bytes:
    data = await f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise DataError(f"The {what} file is larger than 60 MB.")
    return data


@app.post("/api/datasets", status_code=201)
async def create(records: UploadFile, areas: UploadFile, mapping: str = Form(...)):
    m = json.loads(mapping)
    raw_records, raw_areas = await _read(records, "records"), await _read(areas, "map")
    try:
        gj = json.loads(raw_areas)
        assert isinstance(gj, dict)
    except (ValueError, AssertionError):
        raise DataError("The map file is not valid GeoJSON.") from None
    cols = [m.get(k) for k in ("date", "area", "lat", "lon", "count") if m.get(k)]
    try:
        # Only the mapped columns are parsed; names, addresses and narratives never load.
        head = pd.read_csv(io.BytesIO(raw_records), nrows=0).columns
        df = pd.read_csv(io.BytesIO(raw_records), usecols=[c for c in head if c in cols],
                         dtype={m["area"]: "string"} if m.get("area") else None)
    except (ValueError, UnicodeDecodeError):
        raise DataError("The records file could not be read as a CSV in UTF-8.") from None
    panel = build_panel(df, load_areas(gj, m["area_id"], m.get("area_name")), date=m["date"],
                        area=m.get("area"), lat=m.get("lat"), lon=m.get("lon"),
                        count=m.get("count"), period=m.get("period", "week"))
    panel.report["columns_dropped"] = [c for c in head if c not in cols]
    id = store.save_panel(m.get("name") or "Untitled", panel, m.get("source", ""),
                          bool(m.get("synthetic")))
    return store.meta(id)


@app.delete("/api/datasets/{id}", status_code=204)
def remove(id: str):
    if id in EXAMPLES:
        raise HTTPException(400, "The bundled examples cannot be deleted.")
    if running(id):
        raise HTTPException(409, "This dataset is training. Try again when it finishes.")
    store.delete(id)


def running(id: str) -> dict | None:
    return next((j for j in jobs.values() if j["dataset"] == id and j["state"] == "running"), None)


def _train(job: dict) -> None:
    def progress(share, what):
        job.update(progress=round(share, 3), step=what)
    try:
        panel = store.load_panel(job["dataset"])
        split = chicago_split(panel) if job["dataset"] == "chicago" else None
        store.save_result(job["dataset"], pipeline.run(panel, seeds=job["seeds"], split=split,
                                                       progress=progress))
        job["state"] = "done"
    except DataError as e:
        job.update(state="failed", error=str(e))
    except Exception as e:  # reported to the interface, and logged by the raise
        job.update(state="failed", error=f"Training stopped unexpectedly: {type(e).__name__}.")
        raise


@app.post("/api/datasets/{id}/train", status_code=202)
def train(id: str, seeds: int = 3):
    store.folder(id)
    if not 1 <= seeds <= 10:
        raise DataError("Runs must be between 1 and 10.")
    with lock:
        if j := running(id):
            return j
        job = {"id": uuid.uuid4().hex, "dataset": id, "state": "running", "progress": 0.0,
               "step": "Waiting to start", "seeds": seeds}
        jobs[job["id"]] = job
    worker.submit(_train, job)
    return job


@app.get("/api/jobs/{id}")
def job(id: str):
    if id not in jobs:
        raise HTTPException(404, "That training run is not known. The server may have restarted.")
    return jobs[id]


DIST = store.ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"))

    @app.get("/{path:path}", include_in_schema=False)
    def page(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "Not found.")
        return FileResponse(DIST / "index.html")
