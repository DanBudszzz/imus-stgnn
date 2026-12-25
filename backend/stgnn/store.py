"""Datasets on local disk, one folder each. Only aggregated counts are ever written."""
from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from pathlib import Path

import numpy as np
import torch

from .ingest import Panel, load_areas

ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("STGNN_STORAGE", ROOT / "storage"))
BUNDLED = ("imus-demo", "chicago")
ID = re.compile(r"[a-z0-9-]{1,60}")


class Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.ndarray):
            return (np.round(o, 4) if o.dtype.kind == "f" else o).tolist()
        return o.item() if isinstance(o, np.generic) else super().default(o)


def folder(id: str) -> Path:
    if not ID.fullmatch(id) or not (HOME / id / "meta.json").exists():
        raise KeyError(id)
    return HOME / id


def _write(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, cls=Encoder, allow_nan=False))
    tmp.replace(path)


def save_panel(name: str, panel: Panel, source: str, synthetic: bool, id: str | None = None) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "dataset"
    id = id or f"{slug}-{uuid.uuid4().hex[:6]}"
    d = HOME / id
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "counts.npz", counts=panel.counts)
    _write(d / "areas.json", panel.areas.geojson)
    _write(d / "meta.json", {"id": id, "name": name, "source": source, "synthetic": synthetic,
                             "period": panel.period, "periods": panel.periods,
                             "areas": len(panel.areas.ids), "report": panel.report})
    (d / "result.json").unlink(missing_ok=True)
    return id


def meta(id: str) -> dict:
    d = folder(id)
    return json.loads((d / "meta.json").read_text()) | {"trained": (d / "result.json").exists(), "bundled": id in BUNDLED}


def listing() -> list[dict]:
    if not HOME.exists():
        return []
    out = [meta(p.parent.name) for p in sorted(HOME.glob("*/meta.json"))]
    return [{k: m[k] for k in ("id", "name", "synthetic", "period", "areas", "trained")} for m in out]


def load_panel(id: str) -> Panel:
    d, m = folder(id), meta(id)
    areas = load_areas(json.loads((d / "areas.json").read_text()), "id", "name")
    return Panel(np.load(d / "counts.npz")["counts"], m["periods"], areas, m["period"], m["report"])


def save_result(id: str, result: dict) -> None:
    if "_model" in result:
        torch.save(result["_model"].state_dict(), folder(id) / "model.pt")
    _write(folder(id) / "result.json", {k: v for k, v in result.items() if not k.startswith("_")})


def result(id: str) -> dict:
    return json.loads((folder(id) / "result.json").read_text())


def delete(id: str) -> None:
    shutil.rmtree(folder(id))
