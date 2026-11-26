"""Flask server and REST API for the interactive Decision Tree explorer."""

from __future__ import annotations

import copy
import re
import threading
import uuid
from pathlib import Path

import plotly
from flask import Flask, Response, jsonify, render_template, request, send_file

from engine import (
    DATA_DIR,
    build_comparison,
    default_config,
    export_summary_csv,
    inspect_dataframe,
    parse_csv_bytes,
    prepare_target_info,
    train_dataset,
)

app = Flask(__name__, template_folder="templates", static_folder="static")
STORE: dict[str, dict] = {}
_STORE_LOCK = threading.Lock()


def _serialize(ds: dict) -> dict:
    """Return JSON-safe representation of a dataset without its DataFrame."""
    return {k: ds.get(k) for k in ("id", "name", "schema", "config", "target_info", "status", "error", "result")}


def _state_payload() -> dict:
    """Build datasets + comparison payload (caller holds _STORE_LOCK)."""
    items = list(STORE.values())
    return {"datasets": [_serialize(d) for d in items], "comparison": build_comparison(items)}


def _build_record(filename: str, raw_bytes: bytes) -> dict:
    """Parse CSV bytes and build an initial ready dataset entry."""
    df, delimiter = parse_csv_bytes(raw_bytes, filename)
    config = default_config(df)
    _, target_info = prepare_target_info(df, config)
    return {"id": uuid.uuid4().hex[:8], "name": filename, "df": df, "schema": inspect_dataframe(df, delimiter), "config": config, "target_info": target_info, "status": "ready", "error": None, "result": None}


def _sanitize_tree_config(tc: dict, incoming: dict) -> dict:
    """Merge and coerce incoming hyperparameter values into tree_config."""
    m = {**tc, **incoming}
    d = m.get("max_depth")
    m["max_depth"] = None if d in (None, "", 0, "none", "None") else int(d)
    m["min_samples_leaf"] = max(1, int(m.get("min_samples_leaf", 1)))
    m["ccp_alpha"] = max(0.0, float(m.get("ccp_alpha", 0.0)))
    m["criterion"] = m.get("criterion") if m.get("criterion") in ("gini", "entropy", "log_loss") else "gini"
    m["class_weight"] = "balanced" if m.get("class_weight") == "balanced" else "none"
    m["test_size"] = min(0.5, max(0.05, float(m.get("test_size", 0.2))))
    m["folds"] = max(2, int(m.get("folds", 5)))
    m["repeats"] = max(1, int(m.get("repeats", 1)))
    return m


@app.get("/")
def index():
    """Serve the single-page studio interface."""
    return render_template("index.html")


@app.get("/static/plotly.min.js")
def plotly_bundle():
    """Serve the local Plotly JS bundle from the installed plotly package."""
    return send_file(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", mimetype="application/javascript", max_age=86400)


@app.get("/api/state")
def get_state():
    """Return all datasets and cross-dataset comparison."""
    with _STORE_LOCK:
        return jsonify(_state_payload())


@app.post("/api/upload")
def upload_csv():
    """Parse uploaded CSV files and append them without altering existing datasets."""
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files provided."}), 400
    added, errors = [], []
    for f in files:
        fname = Path(f.filename or "dataset.csv").name
        try:
            rec = _build_record(fname, f.read())
            with _STORE_LOCK:
                STORE[rec["id"]] = rec
            added.append(_serialize(rec))
        except Exception as exc:
            errors.append(f"{fname}: {exc}")
    with _STORE_LOCK:
        return jsonify({"added": added, "errors": errors, **_state_payload()}), 201


@app.post("/api/load-samples")
def load_samples():
    """Load built-in student-mat.csv and student-por.csv if not already loaded."""
    with _STORE_LOCK:
        existing = {d["name"] for d in STORE.values()}
    added, skipped = [], []
    for fname in ("student-mat.csv", "student-por.csv"):
        if fname in existing:
            skipped.append(fname)
            continue
        path = DATA_DIR / fname
        if path.exists():
            rec = _build_record(fname, path.read_bytes())
            with _STORE_LOCK:
                STORE[rec["id"]] = rec
            added.append(_serialize(rec))
    with _STORE_LOCK:
        return jsonify({"added": added, "skipped": skipped, **_state_payload()}), 201


@app.patch("/api/datasets/<dataset_id>/config")
def update_config(dataset_id: str):
    """Update target/feature/tree config for a dataset and optionally sync tree_config."""
    body = request.get_json(silent=True) or {}
    with _STORE_LOCK:
        ds = STORE.get(dataset_id)
        if ds is None:
            return jsonify({"error": "Dataset not found."}), 404
        cfg = ds["config"]
        for k in ("target_column", "drop_columns", "binarize", "threshold", "low_label", "high_label", "focus_class"):
            if k in body:
                cfg[k] = body[k]
        if isinstance(body.get("tree_config"), dict):
            cfg["tree_config"] = _sanitize_tree_config(cfg["tree_config"], body["tree_config"])
        _, tinfo = prepare_target_info(ds["df"], cfg)
        ds["target_info"] = tinfo
        if tinfo["classes"] and cfg.get("focus_class") not in tinfo["classes"]:
            cfg["focus_class"] = tinfo["classes"][0]
        if ds["status"] == "trained":
            ds["status"] = "modified"
        ds["error"] = None
        if body.get("apply_tree_to_all"):
            shared = copy.deepcopy(cfg["tree_config"])
            for oid, other in STORE.items():
                if oid != dataset_id:
                    other["config"]["tree_config"] = copy.deepcopy(shared)
                    if other["status"] == "trained":
                        other["status"] = "modified"
        return jsonify({"dataset": _serialize(ds), **_state_payload()})


@app.post("/api/train")
def train_models():
    """Train selected, un-trained, or all datasets while preserving other results."""
    body = request.get_json(silent=True) or {}
    req_ids = body.get("dataset_ids")
    with _STORE_LOCK:
        if body.get("all"):
            targets = list(STORE.values())
        elif isinstance(req_ids, list):
            targets = [STORE[i] for i in req_ids if i in STORE]
        else:
            targets = [d for d in STORE.values() if d["status"] != "trained"]
        jobs = [(d["id"], d["df"], d["name"], copy.deepcopy(d["config"])) for d in targets]

    trained_ids, errors = [], {}
    for ds_id, df, name, cfg in jobs:
        try:
            res = train_dataset(df, name, cfg)
            with _STORE_LOCK:
                if ds_id in STORE:
                    STORE[ds_id].update({"result": res, "status": "trained", "error": None})
            trained_ids.append(ds_id)
        except Exception as exc:
            with _STORE_LOCK:
                if ds_id in STORE:
                    STORE[ds_id].update({"status": "error", "error": str(exc)})
            errors[ds_id] = str(exc)
    with _STORE_LOCK:
        return jsonify({"trained_ids": trained_ids, "errors": errors, **_state_payload()})


@app.delete("/api/datasets/<dataset_id>")
def delete_dataset(dataset_id: str):
    """Remove a dataset from the store."""
    with _STORE_LOCK:
        if dataset_id not in STORE:
            return jsonify({"error": "Dataset not found."}), 404
        del STORE[dataset_id]
        return jsonify({"deleted_id": dataset_id, **_state_payload()})


@app.get("/api/datasets/<dataset_id>/summary.csv")
def download_summary(dataset_id: str):
    """Download trained dataset metrics as a CSV file."""
    with _STORE_LOCK:
        ds = STORE.get(dataset_id)
        if ds is None:
            return jsonify({"error": "Dataset not found."}), 404
        if ds.get("result") is None:
            return jsonify({"error": "Dataset has not been trained yet."}), 400
        snap = {"name": ds["name"], "result": ds["result"]}
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(snap["name"]).stem).strip("_") or "dataset"
    return Response(export_summary_csv(snap), mimetype="text/csv", headers={"Content-Disposition": f'attachment; filename="{stem}_summary.csv"'})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
