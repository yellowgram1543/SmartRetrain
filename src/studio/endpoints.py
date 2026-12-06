"""Endpoints: deployment, real-time invocation, batch monitoring and closed-loop retraining.

The monitoring loop for one uploaded production batch is the SmartRetrain pipeline,
now applied to whatever model and schema the endpoint serves:

    score batch -> PSI/KS drift per feature -> F1 decay vs. the package baseline
      -> cost-aware policy gate (persistence, cooldown, label budget, cost cap)
      -> [APPROVE_RETRAINING and auto-retrain on] retraining job on base + labelled batches
      -> quality gate (dF1 >= +0.03, recall >= 0.75) on the newest batch's held-out tail
      -> promote candidate to the endpoint, or keep the champion
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.cost_engine.policy_gate import (
    CostAwarePolicyConfig, PolicyConfig, PolicyState, advance_policy_state, evaluate_retraining_policy,
)
from src.cost_engine.pricing_proxy import estimate_proxy_cost
from src.model_engine.quality_gate import QualityGateConfig, evaluate_candidate_quality_gate
from src.monitoring.performance import evaluate_batch_performance
from src.studio import reference as ref
from src.studio.schema import SchemaError, apply_target_rule, coerce_features, encode_target
from src.studio.store import StudioStore, new_id, utc_now
from src.studio.training import (
    ALGORITHMS, INSTANCE_TYPES, estimate_training, load_package_model, on_job_finished, run_training_job,
)

DEFAULT_MONITORING = {
    "auto_retrain": True,
    "decay_threshold": 0.15,
    "stable_psi_threshold": 0.10,
    "drift_psi_threshold": 0.25,
    "min_consecutive_degraded": 2,
    "cooldown_batches": 3,
    "min_labeled_samples": 500,
    "max_retrain_cost_usd": None,
    "min_f1_improvement": 0.03,
    "min_recall_floor": 0.75,
}


class EndpointError(ValueError):
    pass


class Runtime:
    """Executor + in-memory model cache shared by the API routes."""

    def __init__(self, store: StudioStore, workers: int = 2):
        self.store = store
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="studio")
        self._models: dict[str, Any] = {}
        self._mlock = threading.Lock()
        self._ep_locks: dict[str, threading.Lock] = {}

    # --------------------------------------------------------------- helpers
    def model_for_package(self, pkg: dict[str, Any]):
        with self._mlock:
            m = self._models.get(pkg["artifact_sha256"])
        if m is None:
            m = load_package_model(self.store, pkg)
            with self._mlock:
                self._models[pkg["artifact_sha256"]] = m
        return m

    def ep_lock(self, eid: str) -> threading.Lock:
        with self._mlock:
            return self._ep_locks.setdefault(eid, threading.Lock())

    def submit_job(self, job_id: str) -> None:
        self.pool.submit(run_training_job, self.store, job_id)

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------ deployment
    def create_endpoint(self, name: str, package_id: str, instance_type: str,
                        monitoring: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        pkg = self.store.get("packages", package_id)
        if pkg["approval_status"] != "Approved":
            raise EndpointError("Only Approved model packages can be deployed. Approve it in the Model registry first.")
        if instance_type not in INSTANCE_TYPES:
            raise EndpointError(f"Unknown instance type '{instance_type}'.")
        if any(e["name"] == name for e in self.store.list("endpoints")):
            raise EndpointError(f"An endpoint named '{name}' already exists.")
        cfg = {**DEFAULT_MONITORING, **(monitoring or {})}
        rec = {
            "id": new_id("ep"), "name": name, "status": "Creating", "created_at": utc_now(),
            "instance_type": instance_type, "group": pkg["group"],
            "current_package_id": package_id, "current_version": pkg["version"],
            "deployments": [{"at": utc_now(), "package_id": package_id, "version": pkg["version"],
                             "reason": "Initial deployment", "by": "user"}],
            "invocations": 0, "realtime_requests": 0, "invocation_errors": 0, "latency_ms_total": 0.0,
            "last_invoked_at": None,
            "monitoring": cfg, "policy_state": asdict(PolicyState()), "batch_count": 0,
            "retraining_job_id": None,
        }
        self.store.put("endpoints", rec)
        self.pool.submit(self._bring_in_service, rec["id"], package_id)
        return rec

    def _bring_in_service(self, eid: str, package_id: str) -> None:
        try:
            self.model_for_package(self.store.get("packages", package_id))
            time.sleep(1.0)  # container start-up, so the console shows the lifecycle
            self.store.update("endpoints", eid, lambda r: r.update(status="InService", failure_reason=None))
        except Exception as exc:
            self.store.update("endpoints", eid, lambda r: r.update(status="Failed", failure_reason=str(exc)))

    def deploy_package(self, eid: str, package_id: str, reason: str, by: str) -> dict[str, Any]:
        pkg = self.store.get("packages", package_id)
        if pkg["approval_status"] != "Approved":
            raise EndpointError("Only Approved model packages can be deployed.")
        self.model_for_package(pkg)  # fail before switching traffic
        def apply(r):
            r.update(current_package_id=package_id, current_version=pkg["version"], status="InService")
            r["deployments"].append({"at": utc_now(), "package_id": package_id, "version": pkg["version"],
                                     "reason": reason, "by": by})
        return self.store.update("endpoints", eid, apply)

    def rollback(self, eid: str) -> dict[str, Any]:
        ep = self.store.get("endpoints", eid)
        current = ep["current_package_id"]
        for d in reversed(ep["deployments"]):
            if d["package_id"] != current:
                pkg = self.store.find("packages", d["package_id"])
                if pkg and pkg["approval_status"] == "Approved":
                    return self.deploy_package(eid, d["package_id"],
                                               f"Rollback from v{ep['current_version']} to v{pkg['version']}", "user")
        raise EndpointError("No earlier approved deployment to roll back to.")

    # ------------------------------------------------------------ invocation
    def invoke(self, eid: str, instances: list[dict[str, Any]]) -> dict[str, Any]:
        ep = self.store.get("endpoints", eid)
        if ep["status"] != "InService":
            raise EndpointError(f"Endpoint is {ep['status']}, not InService.")
        if not instances:
            raise EndpointError("Send at least one instance.")
        if len(instances) > 1000:
            raise EndpointError("At most 1000 instances per request; use a batch upload for more.")
        pkg = self.store.get("packages", ep["current_package_id"])
        t0 = time.perf_counter()
        try:
            X = coerce_features(pd.DataFrame(instances), pkg["feature_types"])
            model = self.model_for_package(pkg)
            proba = model.predict_proba(X)[:, 1]
        except (SchemaError, ValueError, KeyError) as exc:
            self.store.update("endpoints", eid, lambda r: r.update(invocation_errors=r["invocation_errors"] + 1))
            raise EndpointError(f"Invalid input: {exc}") from exc
        ms = (time.perf_counter() - t0) * 1000
        self.store.update("endpoints", eid, lambda r: r.update(
            invocations=r["invocations"] + len(instances), latency_ms_total=r["latency_ms_total"] + ms,
            realtime_requests=r.get("realtime_requests", 0) + 1,
            last_invoked_at=utc_now()))
        preds = []
        for p in proba:
            yes = bool(p >= model.threshold)
            preds.append({"predicted_label": pkg["positive_class"] if yes else model.negative_class,
                          "score": round(float(p), 5), "is_positive": yes})
        return {"endpoint": ep["name"], "model_version": pkg["version"], "model_package_id": pkg["id"],
                "threshold": round(model.threshold, 4), "latency_ms": round(ms, 2), "predictions": preds}

    # ------------------------------------------------------------ monitoring
    def process_batch(self, eid: str, df: pd.DataFrame, filename: str) -> dict[str, Any]:
        with self.ep_lock(eid):
            return self._process_batch(eid, df, filename)

    def _process_batch(self, eid: str, df: pd.DataFrame, filename: str) -> dict[str, Any]:
        ep = self.store.get("endpoints", eid)
        if ep["status"] != "InService":
            raise EndpointError(f"Endpoint is {ep['status']}, not InService.")
        pkg = self.store.get("packages", ep["current_package_id"])
        missing = [f for f in pkg["feature_types"] if f not in df.columns]
        if missing:
            raise EndpointError(f"Batch is missing feature columns: {missing}")
        cfg = ep["monitoring"]
        rule = pkg.get("target_rule")
        if rule and pkg["target"] not in df.columns:
            df = apply_target_rule(df, rule)  # label the batch with the dataset's own rule
        batch_id = ep["batch_count"] + 1
        batch_file = f"batches/{eid}/batch_{batch_id:03d}.csv"
        self.store.path("batches", eid).mkdir(parents=True, exist_ok=True)
        df.to_csv(self.store.path(batch_file), index=False)

        model = self.model_for_package(pkg)
        X = coerce_features(df, pkg["feature_types"])
        t0 = time.perf_counter()
        proba = model.predict_proba(X)[:, 1]
        pred = (proba >= model.threshold).astype(int)
        infer_ms = (time.perf_counter() - t0) * 1000
        out = df.copy()
        out["prediction"] = np.where(pred == 1, pkg["positive_class"], model.negative_class)
        out["score"] = proba.round(5)
        out.to_csv(self.store.path(f"batches/{eid}/batch_{batch_id:03d}.predictions.csv"), index=False)

        # Labels (ground truth) are optional: businesses often learn outcomes later.
        y = encode_target(df[pkg["target"]], pkg["positive_class"]) if pkg["target"] in df.columns else None
        labeled_mask = y.notna().to_numpy() if y is not None else np.zeros(len(df), bool)
        labeled = int(labeled_mask.sum())

        reference = ref.load_reference(self.store.path(pkg["reference_path"]))
        drift = ref.drift_report(reference, X, batch_id, cfg["stable_psi_threshold"], cfg["drift_psi_threshold"])
        baseline_f1 = pkg["metrics"]["test"]["f1"]
        if labeled:
            perf = evaluate_batch_performance(y[labeled_mask].astype(int).to_numpy(), pred[labeled_mask],
                                              baseline_f1=baseline_f1, decay_threshold=cfg["decay_threshold"])
        else:
            perf = evaluate_batch_performance(None, pred, baseline_f1=baseline_f1,
                                              decay_threshold=cfg["decay_threshold"])

        # Proxy cost of a retrain: champion's training time scaled by the data that would be used.
        job = self.store.find("jobs", pkg["lineage"]["training_job_id"]) or {}
        base_rows = max(1, sum((job.get("split_sizes") or {"train": 1}).values()))
        extra_rows = sum(m["labeled_rows"] for m in self.store.list("monitoring", lambda m: m["endpoint_id"] == eid))
        est_seconds = float(job.get("duration_seconds") or 1.0) * (base_rows + extra_rows + labeled) / base_rows
        inst = INSTANCE_TYPES.get(job.get("instance_type"), INSTANCE_TYPES["ml.c5.xlarge"])
        cost_est = estimate_proxy_cost(est_seconds, hourly_rate_usd=inst["hourly_usd"],
                                       instance_type=job.get("instance_type", "ml.c5.xlarge"),
                                       source="studio_retrain_estimate")

        state = PolicyState(**ep["policy_state"])
        decision = evaluate_retraining_policy(
            drift_report=drift, performance_result=perf, batch_id=batch_id,
            config=PolicyConfig(cfg["decay_threshold"], cfg["stable_psi_threshold"], cfg["drift_psi_threshold"]),
            policy_state=state,
            cost_config=CostAwarePolicyConfig(
                min_consecutive_degraded=int(cfg["min_consecutive_degraded"]),
                cooldown_batches=int(cfg["cooldown_batches"]),
                min_labeled_samples=int(cfg["min_labeled_samples"]),
                max_retrain_cost_usd=cfg.get("max_retrain_cost_usd"),
            ),
            batch_labeled_samples=labeled, cost_estimate=cost_est,
        )

        rec_id = new_id("mon")
        action: dict[str, Any] = {"type": "none", "summary": "No action: model kept in service."}
        retrain_executed = False
        if decision.is_retraining_approved:
            if not cfg["auto_retrain"]:
                action = {"type": "approved_manual", "summary": "Retraining approved by the policy gate; "
                          "auto-retrain is off, so start it from the endpoint when ready."}
            elif ep.get("retraining_job_id"):
                action = {"type": "busy", "summary": "Retraining approved, but a retraining job is already running."}
            else:
                job_id = self.start_retraining(eid, trigger=f"auto: policy gate on batch {batch_id}",
                                               batch_files_upto=batch_file, monitoring_record_id=rec_id)
                retrain_executed = True
                action = {"type": "retraining_started", "job_id": job_id,
                          "summary": "Retraining job started automatically; the quality gate will decide promotion."}

        new_state = advance_policy_state(state, decision, batch_labeled_samples=labeled,
                                         retrain_executed=retrain_executed)
        self.store.update("endpoints", eid, lambda r: r.update(
            batch_count=batch_id, policy_state=asdict(new_state),
            invocations=r["invocations"] + len(df), last_invoked_at=utc_now()))

        perf_d = perf.to_dict()
        rec = {
            "id": rec_id, "endpoint_id": eid, "batch_id": batch_id, "created_at": utc_now(),
            "filename": filename, "file": batch_file, "rows": int(len(df)), "labeled_rows": labeled,
            "model_package_id": pkg["id"], "model_version": pkg["version"],
            "inference_ms": round(infer_ms, 1),
            "predicted_positive_rate": round(float(pred.mean()), 4),
            "mean_score": round(float(proba.mean()), 4),
            "drift": {
                "max_psi": None if drift.max_monitored_feature_psi is None else round(drift.max_monitored_feature_psi, 4),
                "status": drift.overall_status.value,
                "monitored_features": drift.monitored_feature_count,
                "features": ref.feature_rows(drift, reference),
            },
            "performance": {k: perf_d.get(k) for k in (
                "f1", "precision", "recall", "baseline_f1", "delta_f1", "performance_status",
                "labels_available", "labeled_count", "label_coverage", "message")},
            "decision": decision.to_dict(),
            "retrain_cost_estimate": cost_est.to_dict(),
            "policy_state_after": asdict(new_state),
            "action": action,
        }
        self.store.put("monitoring", rec)
        return rec

    # ------------------------------------------------------------ retraining
    def retrain_plan(self, eid: str, algorithm: Optional[str] = None) -> dict[str, Any]:
        """What a retrain would do and cost, shown to the user before they confirm."""
        ep = self.store.get("endpoints", eid)
        pkg = self.store.get("packages", ep["current_package_id"])
        champion_job = self.store.get("jobs", pkg["lineage"]["training_job_id"])
        ds = self.store.get("datasets", champion_job["dataset_id"])
        batches = [m for m in sorted(self.store.list("monitoring", lambda m: m["endpoint_id"] == eid),
                                     key=lambda m: m["batch_id"]) if m["labeled_rows"] > 0]
        algo = algorithm or champion_job["algorithm"]
        if algo not in ALGORITHMS:
            raise EndpointError(f"Unknown algorithm '{algo}'.")
        new_rows = sum(m["labeled_rows"] for m in batches)
        holdout = int(batches[-1]["labeled_rows"] * 0.3) if batches else 0
        base_rows = int(ds["config"]["labeled_rows"])
        total = base_rows + new_rows
        est = estimate_training(self.store, algo, total - holdout, champion_job["instance_type"], train_fraction=1.0)
        blockers = []
        if ep.get("retraining_job_id"):
            blockers.append("A retraining job is already running.")
        if not batches:
            blockers.append("No labelled production batch yet: upload a batch that includes the target column.")
        if ep["status"] != "InService":
            blockers.append(f"Endpoint is {ep['status']}.")
        last = batches[-1] if batches else None
        return {
            "champion_version": pkg["version"], "champion_algorithm": champion_job["algorithm"],
            "algorithm": algo, "algorithm_changed": algo != champion_job["algorithm"],
            "hyperparameters": champion_job.get("hyperparameters", {}) if algo == champion_job["algorithm"] else {},
            "instance_type": champion_job["instance_type"],
            "dataset_name": ds["name"], "base_rows": base_rows,
            "labelled_batches": len(batches), "new_labelled_rows": new_rows,
            "holdout_rows": holdout, "holdout_batch": last["batch_id"] if last else None,
            "train_rows": total - holdout, "estimate": est,
            "quality_gate": {"min_f1_improvement": ep["monitoring"]["min_f1_improvement"],
                             "min_recall_floor": ep["monitoring"]["min_recall_floor"]},
            "policy_recommends": bool(last and last["decision"]["action"] == "APPROVE_RETRAINING"),
            "last_decision": last["decision"]["action"] if last else None,
            "blockers": blockers,
        }

    def start_retraining(self, eid: str, trigger: str, batch_files_upto: Optional[str] = None,
                         monitoring_record_id: Optional[str] = None, algorithm: Optional[str] = None) -> str:
        ep = self.store.get("endpoints", eid)
        if ep.get("retraining_job_id"):
            raise EndpointError("A retraining job is already running for this endpoint.")
        pkg = self.store.get("packages", ep["current_package_id"])
        champion_job = self.store.get("jobs", pkg["lineage"]["training_job_id"])
        if algorithm and algorithm not in ALGORITHMS:
            raise EndpointError(f"Unknown algorithm '{algorithm}'.")
        algo = algorithm or champion_job["algorithm"]
        files = [m["file"] for m in sorted(self.store.list("monitoring", lambda m: m["endpoint_id"] == eid),
                                           key=lambda m: m["batch_id"]) if m["labeled_rows"] > 0]
        if batch_files_upto and batch_files_upto not in files:
            files.append(batch_files_upto)
        if not files:
            raise EndpointError("Retraining needs at least one labelled production batch.")
        job_id = new_id("train")
        self.store.put("jobs", {
            "id": job_id, "name": f"{ep['name']}-retrain-{len(ep['deployments'])}", "created_at": utc_now(),
            "status": "Pending", "secondary_status": "Starting", "logs": [],
            "dataset_id": champion_job["dataset_id"], "algorithm": algo,
            "hyperparameters": champion_job.get("hyperparameters", {}) if algo == champion_job["algorithm"] else {},
            "instance_type": champion_job["instance_type"], "model_group": pkg["group"],
            "threshold_strategy": champion_job.get("threshold_strategy", "max_f1_recall_floor"),
            "recall_floor": float(ep["monitoring"]["min_recall_floor"]),
            "auto_approve": False, "trigger": trigger, "parent_package_id": pkg["id"],
            "extra_batch_files": files, "holdout_file": files[-1], "endpoint_id": eid,
            "monitoring_record_id": monitoring_record_id,
        })
        self.store.update("endpoints", eid, lambda r: r.update(retraining_job_id=job_id))
        on_job_finished(job_id, lambda job: self._after_retrain(eid, job))
        self.submit_job(job_id)
        return job_id

    def _after_retrain(self, eid: str, job: dict[str, Any]) -> None:
        gate: dict[str, Any] = {}
        try:
            if job["status"] != "Completed":
                gate = {"decision": "FAILED", "reason": job.get("failure_reason", "Retraining job failed.")}
                return
            ep = self.store.get("endpoints", eid)
            champion_pkg = self.store.get("packages", ep["current_package_id"])
            candidate_pkg = self.store.get("packages", job["model_package_id"])
            val = pd.read_csv(self.store.path(job["gate_validation_file"]), low_memory=False)
            y = encode_target(val[candidate_pkg["target"]], candidate_pkg["positive_class"]).astype(int)
            X = coerce_features(val, candidate_pkg["feature_types"])
            cfg = ep["monitoring"]
            res = evaluate_candidate_quality_gate(
                self.model_for_package(champion_pkg), self.model_for_package(candidate_pkg), X, y,
                config=QualityGateConfig(min_f1_improvement=float(cfg["min_f1_improvement"]),
                                         min_recall_floor=float(cfg["min_recall_floor"])),
            )
            gate = res.to_dict()
            gate["champion_version"] = champion_pkg["version"]
            gate["candidate_version"] = candidate_pkg["version"]
            gate["validation_rows"] = int(len(val))
            if res.is_promoted:
                self._set_approval(candidate_pkg["id"], "Approved", "quality-gate", res.reason)
                self.deploy_package(eid, candidate_pkg["id"],
                                    f"Promoted by quality gate after retraining (dF1 {res.f1_delta:+.4f})", "quality-gate")
            else:
                self._set_approval(candidate_pkg["id"], "Rejected", "quality-gate", res.reason)
        except Exception as exc:
            gate = {"decision": "ERROR", "reason": str(exc)}
        finally:
            self.store.update("endpoints", eid, lambda r: r.update(retraining_job_id=None))
            self.store.update("jobs", job["id"], lambda r: r.update(quality_gate=gate))
            mid = self.store.get("jobs", job["id"]).get("monitoring_record_id")
            for _ in range(100):  # the batch record is written just after the job is queued
                if mid is None or self.store.find("monitoring", mid) is not None:
                    break
                time.sleep(0.1)
            if mid and self.store.find("monitoring", mid) is not None:
                promoted = gate.get("is_promoted")
                self.store.update("monitoring", mid, lambda r: r["action"].update(
                    quality_gate=gate,
                    summary=("Candidate promoted: endpoint now serves the retrained model." if promoted else
                             "Candidate rejected by the quality gate: champion preserved."
                             if gate.get("decision") not in ("FAILED", "ERROR") else
                             f"Retraining did not complete: {gate.get('reason')}")))

    def _set_approval(self, pid: str, status: str, by: str, note: str = "") -> dict[str, Any]:
        def apply(r):
            r["approval_status"] = status
            r.setdefault("approval_history", []).append({"at": utc_now(), "status": status, "by": by, "note": note})
        return self.store.update("packages", pid, apply)

    def set_approval(self, pid: str, status: str, note: str = "") -> dict[str, Any]:
        if status not in ("Approved", "Rejected", "PendingManualApproval"):
            raise EndpointError("Status must be Approved, Rejected or PendingManualApproval.")
        if status != "Approved":
            serving = [e["name"] for e in self.store.list("endpoints") if e["current_package_id"] == pid]
            if serving:
                raise EndpointError(f"Package is serving traffic on {serving}; deploy another version first.")
        return self._set_approval(pid, status, "user", note)
