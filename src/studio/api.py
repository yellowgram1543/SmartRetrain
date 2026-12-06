"""Studio REST API, mounted at /api/v2 by src/api/main.py."""

from __future__ import annotations

import io
import os
import re
import shutil
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.studio import samples as sample_data
from src.studio.endpoints import DEFAULT_MONITORING, EndpointError, Runtime
from src.studio.schema import (
    SchemaError, apply_target_rule, describe_rule, infer_schema, preview_target_rule, read_csv_bytes,
    resolve_config, validate_target_rule,
)
from src.studio.store import NotFound, StudioStore, new_id, utc_now
from src.studio.training import ALGORITHMS, DEFAULT_INSTANCE, INSTANCE_TYPES, estimate_training

router = APIRouter(prefix="/api/v2", tags=["studio"])

_STATE: dict[str, Any] = {}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-_ ]{0,62}$")


def studio_root() -> Path:
    return Path(os.environ.get("SMARTRETRAIN_STUDIO_DIR", "studio_store"))


def get_runtime() -> Runtime:
    root = studio_root().resolve()
    rt = _STATE.get("runtime")
    if rt is None or rt.store.root != root:
        if rt is not None:
            rt.shutdown()
        store = StudioStore(root)
        sample_data.ensure_samples(root / "samples")
        rt = Runtime(store)
        _recover_interrupted(store)
        _STATE["runtime"] = rt
    return rt


def shutdown_runtime() -> None:
    rt = _STATE.pop("runtime", None)
    if rt is not None:
        rt.shutdown()


def _recover_interrupted(store: StudioStore) -> None:
    """Jobs that were running when the server stopped cannot resume: mark them failed."""
    for j in store.list("jobs", lambda r: r["status"] in ("Pending", "InProgress")):
        store.update("jobs", j["id"], lambda r: r.update(status="Failed", secondary_status="Failed",
                                                         failure_reason="Interrupted by a server restart.",
                                                         ended_at=utc_now()))
    for e in store.list("endpoints", lambda r: r.get("retraining_job_id") or r["status"] in ("Creating",)):
        store.update("endpoints", e["id"], lambda r: r.update(
            retraining_job_id=None, status="InService" if r["status"] == "Creating" else r["status"]))


def _err(exc: Exception) -> HTTPException:
    if isinstance(exc, NotFound):
        return HTTPException(404, str(exc).strip("'\""))
    return HTTPException(400, str(exc))


def _check_name(name: str, what: str) -> str:
    name = (name or "").strip()
    if not NAME_RE.match(name):
        raise HTTPException(400, f"{what} must be 1-63 characters: letters, numbers, spaces, '-' or '_'.")
    return name


# ----------------------------------------------------------------------- meta
@router.get("/summary")
def summary():
    st = get_runtime().store
    jobs = st.list("jobs")
    return {
        "datasets": len(st.list("datasets")),
        "training_jobs": len(jobs),
        "jobs_running": sum(j["status"] in ("Pending", "InProgress") for j in jobs),
        "model_packages": len(st.list("packages")),
        "pending_approval": sum(p["approval_status"] == "PendingManualApproval" for p in st.list("packages")),
        "endpoints": len(st.list("endpoints")),
        "endpoints_in_service": sum(e["status"] == "InService" for e in st.list("endpoints")),
        "monitoring_runs": len(st.list("monitoring")),
        "total_training_cost_usd": round(sum((j.get("cost") or {}).get("estimated_cost_usd") or 0 for j in jobs), 6),
        "recent_jobs": [_job_summary(j) for j in jobs[:5]],
        "recent_monitoring": [_mon_summary(m) for m in st.list("monitoring")[:6]],
    }


@router.get("/options")
def options():
    return {"instance_types": INSTANCE_TYPES, "default_instance_type": DEFAULT_INSTANCE,
            "algorithms": ALGORITHMS, "monitoring_defaults": DEFAULT_MONITORING}


# -------------------------------------------------------------------- samples
@router.get("/samples")
def list_samples():
    return sample_data.catalog(get_runtime().store.path("samples"))


@router.get("/samples/{key}/{filename}")
def download_sample(key: str, filename: str):
    rt = get_runtime()
    if key not in sample_data.SAMPLES or not re.fullmatch(r"[a-z0-9_\-]+\.csv", filename):
        raise HTTPException(404, "Sample file not found.")
    path = rt.store.path("samples", key, filename)
    if not path.exists():
        raise HTTPException(404, "Sample file not found.")
    return FileResponse(path, media_type="text/csv", filename=f"{key}_{filename}")


@router.post("/samples/{key}/import")
def import_sample(key: str):
    rt = get_runtime()
    spec = sample_data.SAMPLES.get(key)
    if spec is None:
        raise HTTPException(404, "Unknown sample.")
    payload = rt.store.path("samples", key, "training.csv").read_bytes()
    staged = _stage(rt, payload, "training.csv")
    return create_dataset(DatasetCreate(
        upload_id=staged["upload_id"], name=f"{key}-{new_id('x')[-4:]}", description=spec["description"],
        target=spec["target"], positive_class=spec["positive_class"], timestamp=spec["timestamp"],
        features=spec["features"], target_rule=spec.get("target_rule"),
    ))


# ------------------------------------------------------------------- datasets
def _stage(rt: Runtime, payload: bytes, filename: str) -> dict[str, Any]:
    try:
        df = read_csv_bytes(payload)
    except SchemaError as exc:
        raise HTTPException(400, str(exc)) from exc
    upload_id = new_id("up")
    staging = rt.store.path("datasets", "_staging")
    staging.mkdir(parents=True, exist_ok=True)
    (staging / f"{upload_id}.csv").write_bytes(payload)
    schema = infer_schema(df)
    return {"upload_id": upload_id, "filename": filename, "size_bytes": len(payload), "schema": schema,
            "preview": _preview(df, 8)}


def _preview(df: pd.DataFrame, n: int) -> dict[str, Any]:
    head = df.head(n)
    return {"columns": list(head.columns),
            "rows": head.astype(object).where(head.notna(), None).values.tolist()}


@router.post("/datasets/inspect")
async def inspect_dataset(file: UploadFile = File(...)):
    payload = await file.read()
    return _stage(get_runtime(), payload, file.filename or "upload.csv")


class DatasetCreate(BaseModel):
    upload_id: str
    name: str
    description: str = ""
    target: str
    positive_class: Optional[str] = None
    timestamp: Optional[str] = None
    features: list[str]
    target_rule: Optional[dict[str, Any]] = None


def _staged_frame(rt: Runtime, upload_id: str):
    if not re.fullmatch(r"up-[0-9a-f]{10}", upload_id or ""):
        raise HTTPException(400, "Invalid upload id.")
    staged = rt.store.path("datasets", "_staging", f"{upload_id}.csv")
    if not staged.exists():
        raise HTTPException(404, "Upload expired or not found; upload the file again.")
    return staged


class TargetPreview(BaseModel):
    upload_id: str
    rule: dict[str, Any]


@router.post("/datasets/target-preview")
def target_preview(body: TargetPreview):
    """Live preview for 'create a yes/no target from a number column'."""
    rt = get_runtime()
    df = read_csv_bytes(_staged_frame(rt, body.upload_id).read_bytes())
    try:
        return preview_target_rule(df, body.rule)
    except SchemaError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/datasets", status_code=201)
def create_dataset(body: DatasetCreate):
    rt = get_runtime()
    name = _check_name(body.name, "Dataset name")
    staged = _staged_frame(rt, body.upload_id)
    if any(d["name"] == name for d in rt.store.list("datasets")):
        raise HTTPException(400, f"A dataset named '{name}' already exists.")
    payload = staged.read_bytes()
    df = read_csv_bytes(payload)
    rule = None
    try:
        if body.target_rule:
            rule = validate_target_rule(df, body.target_rule)
            if rule["source"] in body.features:
                raise SchemaError(f"'{rule['source']}' defines the target, so it cannot also be a feature "
                                  "(the model would simply copy the answer).")
            df = apply_target_rule(df, rule)
            body.target, body.positive_class = rule["name"], "Yes"
        cfg = resolve_config(df, body.target, body.features, body.timestamp or None, body.positive_class)
    except SchemaError as exc:
        raise HTTPException(400, str(exc)) from exc
    did = new_id("ds")
    if rule:
        cfg["target_rule"] = rule
        cfg["target_rule_text"] = describe_rule(rule)
        df.to_csv(rt.store.path("datasets", f"{did}.csv"), index=False)
        payload = rt.store.path("datasets", f"{did}.csv").read_bytes()
        staged.unlink(missing_ok=True)
    else:
        shutil.move(str(staged), rt.store.path("datasets", f"{did}.csv"))
    schema = infer_schema(df)
    rec = {
        "id": did, "name": name, "description": body.description.strip()[:500], "created_at": utc_now(),
        "file": f"{did}.csv", "rows": int(len(df)), "columns": int(df.shape[1]), "size_bytes": len(payload),
        "config": cfg, "schema": schema["columns"], "preview": _preview(df, 20),
    }
    if cfg["timestamp"]:
        ts = pd.to_datetime(df[cfg["timestamp"]], errors="coerce", format="mixed")
        rec["time_range"] = [str(ts.min().date()), str(ts.max().date())]
    return rt.store.put("datasets", rec)


@router.get("/datasets")
def list_datasets():
    return [{k: d[k] for k in ("id", "name", "description", "created_at", "rows", "columns", "size_bytes", "config")}
            | {"time_range": d.get("time_range")} for d in get_runtime().store.list("datasets")]


@router.get("/datasets/{did}")
def get_dataset(did: str):
    rt = get_runtime()
    try:
        d = rt.store.get("datasets", did)
    except NotFound as exc:
        raise _err(exc)
    d["training_jobs"] = [_job_summary(j) for j in rt.store.list("jobs", lambda j: j["dataset_id"] == did)]
    return d


@router.delete("/datasets/{did}", status_code=204)
def delete_dataset(did: str):
    rt = get_runtime()
    try:
        d = rt.store.get("datasets", did)
    except NotFound as exc:
        raise _err(exc)
    if rt.store.list("jobs", lambda j: j["dataset_id"] == did):
        raise HTTPException(400, "This dataset has training jobs (lineage); it cannot be deleted.")
    rt.store.delete("datasets", did)
    rt.store.path("datasets", d["file"]).unlink(missing_ok=True)


# -------------------------------------------------------------- training jobs
class JobCreate(BaseModel):
    name: Optional[str] = None
    dataset_id: str
    algorithm: str = "random_forest"
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    instance_type: str = DEFAULT_INSTANCE
    model_group: Optional[str] = None
    threshold_strategy: str = "max_f1_recall_floor"
    recall_floor: float = 0.75
    auto_approve: bool = False


def _job_summary(j: dict[str, Any]) -> dict[str, Any]:
    return {k: j.get(k) for k in ("id", "name", "status", "secondary_status", "created_at", "started_at",
                                  "ended_at", "algorithm", "instance_type", "dataset_id", "model_group",
                                  "duration_seconds", "model_package_id", "trigger", "failure_reason")} | {
        "f1": ((j.get("metrics") or {}).get("test") or {}).get("f1"),
        "cost_usd": (j.get("cost") or {}).get("estimated_cost_usd"),
    }


@router.post("/training-jobs", status_code=201)
def create_job(body: JobCreate):
    rt = get_runtime()
    try:
        ds = rt.store.get("datasets", body.dataset_id)
    except NotFound as exc:
        raise _err(exc)
    if body.algorithm not in ALGORITHMS:
        raise HTTPException(400, f"Algorithm must be one of {list(ALGORITHMS)}.")
    if body.instance_type not in INSTANCE_TYPES:
        raise HTTPException(400, f"Instance type must be one of {list(INSTANCE_TYPES)}.")
    if body.threshold_strategy not in ("max_f1_recall_floor", "max_f1", "default"):
        raise HTTPException(400, "threshold_strategy must be 'max_f1_recall_floor', 'max_f1' or 'default'.")
    if not 0.0 <= body.recall_floor <= 1.0:
        raise HTTPException(400, "recall_floor must be between 0 and 1.")
    allowed = set(ALGORITHMS[body.algorithm]["defaults"])
    unknown = set(body.hyperparameters) - allowed
    if unknown:
        raise HTTPException(400, f"Unknown hyperparameters for {body.algorithm}: {sorted(unknown)}")
    group = _check_name(body.model_group or ds["name"], "Model group")
    n = len(rt.store.list("jobs")) + 1
    name = _check_name(body.name or f"{group}-{body.algorithm.replace('_', '-')}-{n}", "Job name")
    job = {
        "id": new_id("train"), "name": name, "created_at": utc_now(), "status": "Pending",
        "secondary_status": "Starting", "logs": [], "dataset_id": ds["id"], "algorithm": body.algorithm,
        "hyperparameters": body.hyperparameters, "instance_type": body.instance_type, "model_group": group,
        "threshold_strategy": body.threshold_strategy, "recall_floor": body.recall_floor, "auto_approve": body.auto_approve, "trigger": "manual",
    }
    rt.store.put("jobs", job)
    rt.submit_job(job["id"])
    return job


@router.get("/training-jobs")
def list_jobs():
    return [_job_summary(j) for j in get_runtime().store.list("jobs")]


@router.get("/training-jobs/{jid}")
def get_job(jid: str):
    try:
        return get_runtime().store.get("jobs", jid)
    except NotFound as exc:
        raise _err(exc)


# --------------------------------------------------------- algorithm comparison
@router.get("/datasets/{did}/estimate")
def estimate(did: str, instance_type: str = DEFAULT_INSTANCE, algorithms: str = ",".join(ALGORITHMS)):
    """Estimated runtime and proxy cost of training each algorithm on this dataset, before running."""
    rt = get_runtime()
    try:
        ds = rt.store.get("datasets", did)
    except NotFound as exc:
        raise _err(exc)
    if instance_type not in INSTANCE_TYPES:
        raise HTTPException(400, "Unknown instance type.")
    algos = [a for a in algorithms.split(",") if a]
    if not algos or any(a not in ALGORITHMS for a in algos):
        raise HTTPException(400, f"algorithms must be a comma-separated subset of {list(ALGORITHMS)}.")
    rows = int(ds["config"]["labeled_rows"])
    items = [estimate_training(rt.store, a, rows, instance_type) for a in algos]
    total = sum(i["estimated_cost_usd"] for i in items)
    return {"dataset_id": did, "labelled_rows": rows, "instance_type": instance_type, "items": items,
            "total_estimated_cost_usd": round(total, 8),
            "total_estimated_seconds": round(sum(i["estimated_seconds"] for i in items), 3),
            "note": "One-time cost. After you choose, every retrain uses only the chosen algorithm."}


class CompareCreate(BaseModel):
    dataset_id: str
    algorithms: list[str] = Field(default_factory=lambda: list(ALGORITHMS))
    instance_type: str = DEFAULT_INSTANCE
    model_group: Optional[str] = None
    recall_floor: float = 0.75


@router.post("/comparisons", status_code=201)
def create_comparison(body: CompareCreate):
    rt = get_runtime()
    try:
        ds = rt.store.get("datasets", body.dataset_id)
    except NotFound as exc:
        raise _err(exc)
    algos = list(dict.fromkeys(body.algorithms))
    if len(algos) < 2 or any(a not in ALGORITHMS for a in algos):
        raise HTTPException(400, f"Choose at least two of {list(ALGORITHMS)}.")
    if body.instance_type not in INSTANCE_TYPES:
        raise HTTPException(400, "Unknown instance type.")
    group = _check_name(body.model_group or ds["name"], "Model group")
    est = estimate(ds["id"], body.instance_type, ",".join(algos))
    cid = new_id("cmp")
    job_ids = []
    for a in algos:
        job = {
            "id": new_id("train"), "name": f"{group}-compare-{a.replace('_', '-')}"[:63], "created_at": utc_now(),
            "status": "Pending", "secondary_status": "Starting", "logs": [], "dataset_id": ds["id"],
            "algorithm": a, "hyperparameters": {}, "instance_type": body.instance_type, "model_group": group,
            "threshold_strategy": "max_f1_recall_floor", "recall_floor": body.recall_floor,
            "auto_approve": False, "trigger": f"comparison {cid}", "comparison_id": cid,
        }
        rt.store.put("jobs", job)
        job_ids.append(job["id"])
    rec = {"id": cid, "created_at": utc_now(), "dataset_id": ds["id"], "dataset_name": ds["name"],
           "model_group": group, "algorithms": algos, "instance_type": body.instance_type,
           "recall_floor": body.recall_floor, "job_ids": job_ids, "estimate": est, "chosen_package_id": None}
    rt.store.put("comparisons", rec)
    for jid in job_ids:
        rt.submit_job(jid)
    return rec


def _comparison_view(rt: Runtime, c: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for jid in c["job_ids"]:
        j = rt.store.find("jobs", jid) or {"id": jid, "status": "Failed"}
        t = ((j.get("metrics") or {}).get("test") or {})
        pkg = rt.store.find("packages", j.get("model_package_id") or "")
        rows.append({
            "job_id": jid, "algorithm": j.get("algorithm"), "status": j["status"],
            "failure_reason": j.get("failure_reason"),
            "f1": t.get("f1"), "precision": t.get("precision"), "recall": t.get("recall"),
            "roc_auc": t.get("roc_auc"), "duration_seconds": j.get("duration_seconds"),
            "cost_usd": (j.get("cost") or {}).get("estimated_cost_usd"),
            "model_package_id": j.get("model_package_id"),
            "version": pkg["version"] if pkg else None,
            "approval_status": pkg["approval_status"] if pkg else None,
        })
    done = [r for r in rows if r["status"] == "Completed"]
    eligible = [r for r in done if (r["recall"] or 0) >= c["recall_floor"]] or done
    best = max(eligible, key=lambda r: (r["f1"] or 0, r["roc_auc"] or 0), default=None)
    return {**c, "results": rows,
            "finished": all(r["status"] in ("Completed", "Failed") for r in rows),
            "recommended_job_id": best["job_id"] if best and len(done) == len(rows) else None,
            "actual_cost_usd": round(sum(r["cost_usd"] or 0 for r in rows), 8),
            "actual_seconds": round(sum(r["duration_seconds"] or 0 for r in rows), 3)}


@router.get("/comparisons")
def list_comparisons():
    rt = get_runtime()
    return [_comparison_view(rt, c) for c in rt.store.list("comparisons")]


@router.get("/comparisons/{cid}")
def get_comparison(cid: str):
    rt = get_runtime()
    try:
        return _comparison_view(rt, rt.store.get("comparisons", cid))
    except NotFound as exc:
        raise _err(exc)


class Choose(BaseModel):
    model_package_id: str
    reject_others: bool = True


@router.post("/comparisons/{cid}/choose")
def choose(cid: str, body: Choose):
    """Approve the chosen algorithm's model version (and reject the others)."""
    rt = get_runtime()
    try:
        c = _comparison_view(rt, rt.store.get("comparisons", cid))
    except NotFound as exc:
        raise _err(exc)
    ids = [r["model_package_id"] for r in c["results"] if r["model_package_id"]]
    if body.model_package_id not in ids:
        raise HTTPException(400, "That model version is not part of this comparison.")
    chosen = next(r for r in c["results"] if r["model_package_id"] == body.model_package_id)
    try:
        rt.set_approval(body.model_package_id, "Approved",
                        f"Chosen in comparison {cid} ({chosen['algorithm']})")
        if body.reject_others:
            for pid in ids:
                if pid != body.model_package_id and rt.store.get("packages", pid)["approval_status"] != "Rejected":
                    try:
                        rt.set_approval(pid, "Rejected", f"Not chosen in comparison {cid}")
                    except EndpointError:
                        pass  # serving somewhere: leave it as is
    except EndpointError as exc:
        raise _err(exc)
    rt.store.update("comparisons", cid, lambda r: r.update(chosen_package_id=body.model_package_id))
    return get_comparison(cid)


# ------------------------------------------------------------- model registry
def _pkg_summary(p: dict[str, Any]) -> dict[str, Any]:
    t = p["metrics"]["test"]
    return {k: p[k] for k in ("id", "group", "version", "created_at", "approval_status", "algorithm",
                              "artifact_sha256", "lineage")} | {
        "f1": t["f1"], "recall": t["recall"], "roc_auc": t.get("roc_auc")}


@router.get("/model-groups")
def list_groups():
    st = get_runtime().store
    groups: dict[str, dict[str, Any]] = {}
    for p in st.list("packages"):
        g = groups.setdefault(p["group"], {"group": p["group"], "versions": 0, "latest_version": 0,
                                            "approved": 0, "pending": 0, "updated_at": p["created_at"]})
        g["versions"] += 1
        g["latest_version"] = max(g["latest_version"], p["version"])
        g["approved"] += p["approval_status"] == "Approved"
        g["pending"] += p["approval_status"] == "PendingManualApproval"
        g["updated_at"] = max(g["updated_at"], p["created_at"])
    for g in groups.values():
        g["serving_endpoints"] = [e["name"] for e in st.list("endpoints") if e["group"] == g["group"]]
    return sorted(groups.values(), key=lambda g: g["updated_at"], reverse=True)


@router.get("/model-packages")
def list_packages(group: Optional[str] = None):
    st = get_runtime().store
    pk = st.list("packages", (lambda p: p["group"] == group) if group else None)
    return sorted((_pkg_summary(p) for p in pk), key=lambda p: (p["group"], -p["version"]))


@router.get("/model-packages/{pid}")
def get_package(pid: str):
    st = get_runtime().store
    try:
        p = st.get("packages", pid)
    except NotFound as exc:
        raise _err(exc)
    p["serving_endpoints"] = [{"id": e["id"], "name": e["name"]} for e in st.list("endpoints")
                              if e["current_package_id"] == pid]
    job = st.find("jobs", p["lineage"]["training_job_id"]) or {}
    p["training_job"] = _job_summary(job) if job else None
    p["quality_gate"] = job.get("quality_gate")
    return p


class Approval(BaseModel):
    status: str
    note: str = ""


@router.post("/model-packages/{pid}/approval")
def set_approval(pid: str, body: Approval):
    try:
        return get_runtime().set_approval(pid, body.status, body.note[:300])
    except (NotFound, EndpointError) as exc:
        raise _err(exc)


# ------------------------------------------------------------------ endpoints
class EndpointCreate(BaseModel):
    name: str
    model_package_id: str
    instance_type: str = "ml.m5.large"
    monitoring: dict[str, Any] = Field(default_factory=dict)


def _clean_monitoring(cfg: dict[str, Any]) -> dict[str, Any]:
    unknown = set(cfg) - set(DEFAULT_MONITORING)
    if unknown:
        raise HTTPException(400, f"Unknown monitoring settings: {sorted(unknown)}")
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        if k == "auto_retrain":
            out[k] = bool(v)
        elif k == "max_retrain_cost_usd":
            out[k] = None if v in (None, "") else float(v)
        elif k in ("min_consecutive_degraded", "cooldown_batches", "min_labeled_samples"):
            out[k] = max(0, int(v))
        else:
            out[k] = float(v)
    return out


def _ep_view(e: dict[str, Any]) -> dict[str, Any]:
    e = dict(e)
    req = e.get("realtime_requests", 0)
    e["avg_latency_ms"] = round(e["latency_ms_total"] / req, 2) if req else None
    return e


@router.post("/endpoints", status_code=201)
def create_endpoint(body: EndpointCreate):
    rt = get_runtime()
    name = _check_name(body.name, "Endpoint name")
    try:
        return _ep_view(rt.create_endpoint(name, body.model_package_id, body.instance_type,
                                           _clean_monitoring(body.monitoring)))
    except (NotFound, EndpointError) as exc:
        raise _err(exc)


@router.get("/endpoints")
def list_endpoints():
    rt = get_runtime()
    out = []
    for e in rt.store.list("endpoints"):
        last = max(rt.store.list("monitoring", lambda m: m["endpoint_id"] == e["id"]),
                   key=lambda m: m["batch_id"], default=None)
        v = _ep_view(e)
        v.pop("deployments", None)
        v["last_batch"] = _mon_summary(last) if last else None
        out.append(v)
    return out


@router.get("/endpoints/{eid}")
def get_endpoint(eid: str):
    rt = get_runtime()
    try:
        e = _ep_view(rt.store.get("endpoints", eid))
    except NotFound as exc:
        raise _err(exc)
    pkg = rt.store.get("packages", e["current_package_id"])
    e["current_package"] = _pkg_summary(pkg) | {"feature_types": pkg["feature_types"], "target": pkg["target"],
                                                "positive_class": pkg["positive_class"],
                                                "threshold": pkg["threshold"]}
    e["example_instance"] = _example_instance(rt, pkg)
    e["retraining_job"] = _job_summary(rt.store.get("jobs", e["retraining_job_id"])) if e.get("retraining_job_id") else None
    return e


def _example_instance(rt: Runtime, pkg: dict[str, Any]) -> dict[str, Any]:
    ds = rt.store.find("datasets", pkg["lineage"]["dataset_id"])
    if not ds:
        return {f: None for f in pkg["feature_types"]}
    cols, rows = ds["preview"]["columns"], ds["preview"]["rows"]
    row = dict(zip(cols, rows[0])) if rows else {}
    return {f: row.get(f) for f in pkg["feature_types"]}


class EndpointConfig(BaseModel):
    monitoring: dict[str, Any]


@router.patch("/endpoints/{eid}/monitoring")
def update_monitoring(eid: str, body: EndpointConfig):
    rt = get_runtime()
    clean = _clean_monitoring(body.monitoring)
    try:
        return _ep_view(rt.store.update("endpoints", eid, lambda r: r["monitoring"].update(clean)))
    except NotFound as exc:
        raise _err(exc)


class Deploy(BaseModel):
    model_package_id: str


@router.post("/endpoints/{eid}/deploy")
def deploy(eid: str, body: Deploy):
    rt = get_runtime()
    try:
        ep = rt.store.get("endpoints", eid)
        pkg = rt.store.get("packages", body.model_package_id)
        if pkg["group"] != ep["group"]:
            raise EndpointError("The package belongs to a different model group (different schema).")
        return _ep_view(rt.deploy_package(eid, pkg["id"], f"Manual deployment of v{pkg['version']}", "user"))
    except (NotFound, EndpointError) as exc:
        raise _err(exc)


@router.post("/endpoints/{eid}/rollback")
def rollback(eid: str):
    try:
        return _ep_view(get_runtime().rollback(eid))
    except (NotFound, EndpointError) as exc:
        raise _err(exc)


@router.delete("/endpoints/{eid}", status_code=204)
def delete_endpoint(eid: str):
    rt = get_runtime()
    try:
        ep = rt.store.get("endpoints", eid)
    except NotFound as exc:
        raise _err(exc)
    if ep.get("retraining_job_id"):
        raise HTTPException(400, "Wait for the running retraining job to finish first.")
    rt.store.delete("endpoints", eid)


class Invocation(BaseModel):
    instances: list[dict[str, Any]]


@router.post("/endpoints/{eid}/invocations")
def invoke(eid: str, body: Invocation):
    try:
        return get_runtime().invoke(eid, body.instances)
    except (NotFound, EndpointError) as exc:
        raise _err(exc)


@router.post("/endpoints/{eid}/batches", status_code=201)
async def upload_batch(eid: str, file: UploadFile = File(...)):
    rt = get_runtime()
    payload = await file.read()
    try:
        df = read_csv_bytes(payload)
        return rt.process_batch(eid, df, file.filename or "batch.csv")
    except (NotFound, EndpointError, SchemaError) as exc:
        raise _err(exc)


def _mon_summary(m: dict[str, Any]) -> dict[str, Any]:
    return {k: m.get(k) for k in ("id", "endpoint_id", "batch_id", "created_at", "filename", "rows",
                                  "labeled_rows", "model_version", "predicted_positive_rate")} | {
        "max_psi": m["drift"]["max_psi"], "drift_status": m["drift"]["status"],
        "f1": m["performance"]["f1"], "delta_f1": m["performance"]["delta_f1"],
        "performance_status": m["performance"]["performance_status"],
        "action": m["decision"]["action"], "rule": m["decision"]["rule_key"],
        "action_taken": m["action"]["type"], "action_summary": m["action"]["summary"],
        "gate": (m["action"].get("quality_gate") or {}).get("decision"),
    }


@router.get("/endpoints/{eid}/monitoring")
def monitoring(eid: str):
    rt = get_runtime()
    try:
        rt.store.get("endpoints", eid)
    except NotFound as exc:
        raise _err(exc)
    return sorted(rt.store.list("monitoring", lambda m: m["endpoint_id"] == eid), key=lambda m: m["batch_id"])


@router.get("/endpoints/{eid}/batches/{batch_id}/predictions")
def batch_predictions(eid: str, batch_id: int):
    rt = get_runtime()
    if not re.fullmatch(r"ep-[0-9a-f]{10}", eid):
        raise HTTPException(404, "Not found.")
    path = rt.store.path("batches", eid, f"batch_{batch_id:03d}.predictions.csv")
    if not path.exists():
        raise HTTPException(404, "Predictions not found.")
    return FileResponse(path, media_type="text/csv", filename=f"predictions_batch_{batch_id:03d}.csv")


@router.get("/endpoints/{eid}/retrain-preview")
def retrain_preview(eid: str, algorithm: Optional[str] = None):
    try:
        return get_runtime().retrain_plan(eid, algorithm)
    except (NotFound, EndpointError) as exc:
        raise _err(exc)


class Retrain(BaseModel):
    algorithm: Optional[str] = None


@router.post("/endpoints/{eid}/retrain", status_code=201)
def retrain(eid: str, body: Optional[Retrain] = None):
    algo = body.algorithm if body else None
    try:
        job_id = get_runtime().start_retraining(eid, trigger="manual: started from endpoint", algorithm=algo)
        return {"job_id": job_id}
    except (NotFound, EndpointError) as exc:
        raise _err(exc)
