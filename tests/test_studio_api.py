"""End-to-end tests for SmartRetrain Studio (/api/v2): bring-your-own-data platform."""

import io
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.studio import api as studio_api
from src.studio.schema import SchemaError, infer_schema, resolve_config


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SMARTRETRAIN_STUDIO_DIR", str(tmp_path / "studio"))
    studio_api.shutdown_runtime()
    from src.api.main import app
    with TestClient(app) as c:
        yield c
    studio_api.shutdown_runtime()


def _wait_job(client, job_id, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/v2/training-jobs/{job_id}").json()
        if job["status"] in ("Completed", "Failed"):
            return job
        time.sleep(0.1)
    raise AssertionError("training job did not finish")


def _wait_endpoint(client, eid, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        ep = client.get(f"/api/v2/endpoints/{eid}").json()
        if ep["status"] == "InService":
            return ep
        time.sleep(0.1)
    raise AssertionError("endpoint not InService")


def _csv(df):
    return io.BytesIO(df.to_csv(index=False).encode())


def _toy_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    plan = rng.choice(["basic", "pro", "max"], n)
    y = np.where(x + (plan == "max") * 1.0 + rng.normal(scale=0.5, size=n) > 0.5, "fraud", "ok")
    return pd.DataFrame({"txn_id": np.arange(n), "amount_z": x, "plan": plan, "label": y})


# --------------------------------------------------------------------- schema
def test_schema_inference_suggests_roles():
    df = _toy_frame()
    df["created_at"] = pd.date_range("2025-01-01", periods=len(df), freq="h").strftime("%Y-%m-%d %H:%M")
    s = infer_schema(df)
    roles = {c["name"]: c["suggested_role"] for c in s["columns"]}
    assert roles["txn_id"] == "id"
    assert s["suggested_timestamp"] == "created_at"
    assert "amount_z" in s["suggested_features"] and "plan" in s["suggested_features"]


def test_resolve_config_rejects_multiclass_target_and_picks_minority_positive():
    df = _toy_frame()
    cfg = resolve_config(df, "label", ["amount_z", "plan"], None, None)
    assert cfg["positive_class"] == df["label"].value_counts().idxmin()
    assert cfg["feature_types"] == {"amount_z": "numeric", "plan": "categorical"}
    df["three"] = np.tile(["a", "b", "c"], len(df) // 3 + 1)[: len(df)]
    with pytest.raises(SchemaError):
        resolve_config(df, "three", ["amount_z"], None, None)


# ----------------------------------------------------------------- datasets
def test_upload_inspect_and_create_custom_dataset(client):
    r = client.post("/api/v2/datasets/inspect", files={"file": ("tx.csv", _csv(_toy_frame()), "text/csv")})
    assert r.status_code == 200, r.text
    staged = r.json()
    assert staged["schema"]["rows"] == 400
    body = {"upload_id": staged["upload_id"], "name": "transactions", "target": "label",
            "positive_class": "fraud", "features": ["amount_z", "plan"]}
    r = client.post("/api/v2/datasets", json=body)
    assert r.status_code == 201, r.text
    ds = r.json()
    assert ds["config"]["positive_class"] == "fraud"
    assert client.get("/api/v2/datasets").json()[0]["id"] == ds["id"]


def test_upload_rejects_tiny_file(client):
    r = client.post("/api/v2/datasets/inspect",
                    files={"file": ("t.csv", _csv(_toy_frame().head(10)), "text/csv")})
    assert r.status_code == 400


def test_train_custom_dataset_each_algorithm(client):
    staged = client.post("/api/v2/datasets/inspect",
                         files={"file": ("tx.csv", _csv(_toy_frame(600)), "text/csv")}).json()
    ds = client.post("/api/v2/datasets", json={
        "upload_id": staged["upload_id"], "name": "tx", "target": "label", "positive_class": "fraud",
        "features": ["amount_z", "plan"]}).json()
    for algo in ("random_forest", "gradient_boosting", "logistic_regression"):
        job = client.post("/api/v2/training-jobs", json={"dataset_id": ds["id"], "algorithm": algo}).json()
        done = _wait_job(client, job["id"])
        assert done["status"] == "Completed", done.get("failure_reason")
        assert done["metrics"]["test"]["roc_auc"] > 0.75
        assert done["cost"]["estimated_cost_usd"] is not None
        assert any("Training job completed" in line for line in done["logs"])
    groups = client.get("/api/v2/model-groups").json()
    assert groups[0]["versions"] == 3 and groups[0]["pending"] == 3


def test_training_job_rejects_unknown_hyperparameter(client):
    ds = client.post("/api/v2/samples/telecom-churn/import").json()
    r = client.post("/api/v2/training-jobs", json={"dataset_id": ds["id"], "hyperparameters": {"bogus": 1}})
    assert r.status_code == 400


# ------------------------------------------------------- full closed loop
def test_closed_loop_drift_retrain_promote_and_rollback(client):
    ds = client.post("/api/v2/samples/telecom-churn/import").json()
    assert ds["config"]["timestamp"] == "snapshot_date"
    job = _wait_job(client, client.post("/api/v2/training-jobs",
                                        json={"dataset_id": ds["id"]}).json()["id"])
    assert job["status"] == "Completed", job.get("failure_reason")
    pkg_id = job["model_package_id"]

    # Unapproved packages cannot be deployed
    r = client.post("/api/v2/endpoints", json={"name": "churn", "model_package_id": pkg_id})
    assert r.status_code == 400
    assert client.post(f"/api/v2/model-packages/{pkg_id}/approval",
                       json={"status": "Approved", "note": "ok"}).status_code == 200

    ep = client.post("/api/v2/endpoints", json={"name": "churn", "model_package_id": pkg_id}).json()
    ep = _wait_endpoint(client, ep["id"])
    eid = ep["id"]

    # Real-time invocation with the example record, and a bad record
    r = client.post(f"/api/v2/endpoints/{eid}/invocations", json={"instances": [ep["example_instance"]]})
    assert r.status_code == 200, r.text
    assert r.json()["predictions"][0]["predicted_label"] in ("Yes", "No")
    assert client.post(f"/api/v2/endpoints/{eid}/invocations",
                       json={"instances": [{"tenure_months": 3}]}).status_code == 400

    store_dir = studio_api.get_runtime().store.path("samples", "telecom-churn")
    actions, rules = [], []
    for name in ("batch_01_sep.csv", "batch_02_oct.csv", "batch_03_nov.csv",
                 "batch_04_dec.csv", "batch_05_jan.csv", "batch_06_feb_unlabeled.csv"):
        r = client.post(f"/api/v2/endpoints/{eid}/batches",
                        files={"file": (name, open(store_dir / name, "rb"), "text/csv")})
        assert r.status_code == 201, r.text
        m = r.json()
        actions.append(m["decision"]["action"])
        rules.append(m["decision"]["rule_key"])
        if m["action"]["type"] == "retraining_started":
            retrain = _wait_job(client, m["action"]["job_id"])
            assert retrain["status"] == "Completed", retrain.get("failure_reason")
            for _ in range(100):
                ep_now = client.get(f"/api/v2/endpoints/{eid}").json()
                if ep_now["retraining_job_id"] is None:
                    break
                time.sleep(0.1)

    assert actions[:2] == ["SKIP", "SKIP"]           # healthy months
    assert rules[2] == "VIRTUAL_DRIFT"               # drift without accuracy loss: no spend
    assert "APPROVE_RETRAINING" in actions           # sustained decay triggers retraining
    assert actions[-1] == "WAIT"                     # unlabelled batch: wait for outcomes

    ep = client.get(f"/api/v2/endpoints/{eid}").json()
    assert ep["current_version"] == 2, ep["deployments"]
    assert "quality gate" in ep["deployments"][-1]["reason"]
    history = client.get(f"/api/v2/endpoints/{eid}/monitoring").json()
    gate = next(h for h in history if h["action"]["type"] == "retraining_started")["action"]["quality_gate"]
    assert gate["is_promoted"] is True

    # Batch predictions are downloadable
    r = client.get(f"/api/v2/endpoints/{eid}/batches/1/predictions")
    assert r.status_code == 200 and b"prediction" in r.content.splitlines()[0]

    # Rollback to v1, and the served package cannot be rejected
    ep = client.post(f"/api/v2/endpoints/{eid}/rollback").json()
    assert ep["current_version"] == 1
    assert client.post(f"/api/v2/model-packages/{pkg_id}/approval",
                       json={"status": "Rejected"}).status_code == 400
    summary = client.get("/api/v2/summary").json()
    assert summary["endpoints_in_service"] == 1 and summary["monitoring_runs"] == 6


# ------------------------------------------- number -> yes/no target, compare, retrain preview
def test_number_target_rule_preview_and_dataset(client):
    rng = np.random.default_rng(1)
    n = 500
    df = pd.DataFrame({"distance_km": rng.uniform(1, 10, n), "items": rng.integers(1, 6, n)})
    df["delivery_minutes"] = 10 + 4 * df["distance_km"] + 2 * df["items"] + rng.normal(0, 3, n)
    staged = client.post("/api/v2/datasets/inspect", files={"file": ("d.csv", _csv(df), "text/csv")}).json()
    rule = {"source": "delivery_minutes", "op": ">", "value": 40, "name": "late"}
    p = client.post("/api/v2/datasets/target-preview", json={"upload_id": staged["upload_id"], "rule": rule}).json()
    assert 0 < p["positive_rate"] < 1 and p["warning"] is None
    bad = client.post("/api/v2/datasets/target-preview",
                      json={"upload_id": staged["upload_id"], "rule": {**rule, "value": 10_000}}).json()
    assert bad["warning"]
    # The number column cannot also be a feature (leakage)
    r = client.post("/api/v2/datasets", json={"upload_id": staged["upload_id"], "name": "d", "target": "",
                                              "features": ["distance_km", "delivery_minutes"], "target_rule": rule})
    assert r.status_code == 400 and "copy the answer" in r.json()["detail"]
    r = client.post("/api/v2/datasets", json={"upload_id": staged["upload_id"], "name": "d", "target": "",
                                              "features": ["distance_km", "items"], "target_rule": rule})
    assert r.status_code == 201, r.text
    cfg = r.json()["config"]
    assert cfg["target"] == "late" and cfg["positive_class"] == "Yes"
    assert cfg["target_rule_text"] == "late = Yes when delivery_minutes > 40"


def test_compare_algorithms_choose_and_retrain_preview(client):
    ds = client.post("/api/v2/samples/food-delivery-time/import").json()
    est = client.get(f"/api/v2/datasets/{ds['id']}/estimate").json()
    assert len(est["items"]) == 3 and est["total_estimated_cost_usd"] > 0
    cmp_ = client.post("/api/v2/comparisons", json={"dataset_id": ds["id"]}).json()
    for _ in range(600):
        v = client.get(f"/api/v2/comparisons/{cmp_['id']}").json()
        if v["finished"]:
            break
        time.sleep(0.1)
    assert all(r["status"] == "Completed" for r in v["results"])
    assert v["recommended_job_id"] in cmp_["job_ids"]
    best = next(r for r in v["results"] if r["job_id"] == v["recommended_job_id"])
    v = client.post(f"/api/v2/comparisons/{cmp_['id']}/choose",
                    json={"model_package_id": best["model_package_id"]}).json()
    statuses = {r["algorithm"]: r["approval_status"] for r in v["results"]}
    assert statuses[best["algorithm"]] == "Approved" and list(statuses.values()).count("Rejected") == 2

    ep = client.post("/api/v2/endpoints", json={"name": "late", "model_package_id": best["model_package_id"],
                                                "monitoring": {"auto_retrain": False}}).json()
    _wait_endpoint(client, ep["id"])
    plan = client.get(f"/api/v2/endpoints/{ep['id']}/retrain-preview").json()
    assert plan["blockers"] and plan["algorithm"] == best["algorithm"]
    root = studio_api.get_runtime().store.path("samples", "food-delivery-time")
    m = client.post(f"/api/v2/endpoints/{ep['id']}/batches",
                    files={"file": ("b.csv", open(root / "batch_04_jul_w2.csv", "rb"), "text/csv")}).json()
    assert m["labeled_rows"] == 1500  # labels derived from delivery_minutes by the dataset's rule
    plan = client.get(f"/api/v2/endpoints/{ep['id']}/retrain-preview").json()
    assert not plan["blockers"] and plan["new_labelled_rows"] == 1500 and plan["estimate"]["estimated_cost_usd"] > 0
    other = next(a for a in ("random_forest", "logistic_regression") if a != best["algorithm"])
    assert client.get(f"/api/v2/endpoints/{ep['id']}/retrain-preview?algorithm={other}").json()["algorithm_changed"]
    job = client.post(f"/api/v2/endpoints/{ep['id']}/retrain", json={}).json()
    done = _wait_job(client, job["job_id"])
    assert done["status"] == "Completed" and done["algorithm"] == best["algorithm"]
