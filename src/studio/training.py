"""Model building, training-job execution and model-package registration for Studio."""

from __future__ import annotations

import io
import os
import time
import traceback
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.cost_engine.pricing_proxy import estimate_proxy_cost
from src.cost_engine.profiler import profile_execution
from src.model_engine.artifacts import persist_snapshot, read_model_artifact
from src.studio.schema import coerce_features, encode_target
from src.studio.store import StudioStore, new_id, utc_now
from src.studio import reference as ref

# On-demand Linux rates (USD/hour) used as a transparent *proxy* for compute cost,
# matching the original project's c5.xlarge assumption.
INSTANCE_TYPES: dict[str, dict[str, Any]] = {
    "ml.m5.large": {"vcpu": 2, "memory_gib": 8, "hourly_usd": 0.096},
    "ml.c5.xlarge": {"vcpu": 4, "memory_gib": 8, "hourly_usd": 0.170},
    "ml.m5.xlarge": {"vcpu": 4, "memory_gib": 16, "hourly_usd": 0.192},
    "ml.c5.2xlarge": {"vcpu": 8, "memory_gib": 16, "hourly_usd": 0.340},
}
DEFAULT_INSTANCE = "ml.c5.xlarge"

ALGORITHMS: dict[str, dict[str, Any]] = {
    "random_forest": {
        "label": "Random Forest",
        "defaults": {"n_estimators": 120, "max_depth": 10, "min_samples_leaf": 5, "class_weight": "balanced"},
    },
    "gradient_boosting": {
        "label": "Gradient Boosting (histogram)",
        "defaults": {"max_iter": 200, "learning_rate": 0.08, "max_depth": 6, "class_weight": "balanced"},
    },
    "logistic_regression": {
        "label": "Logistic Regression",
        "defaults": {"C": 1.0, "class_weight": "balanced"},
    },
}
MAX_TRAINING_ROWS = 500_000

# Fallback training speed (fit seconds per 1,000 training rows) used until this
# installation has completed jobs of its own to learn from.
DEFAULT_SECONDS_PER_KROW = {"random_forest": 0.10, "gradient_boosting": 0.22, "logistic_regression": 0.015}


def estimate_training(store: "StudioStore", algorithm: str, labelled_rows: int, instance_type: str,
                      train_fraction: float = 0.70) -> dict[str, Any]:
    """Estimate fit time and proxy cost *before* a job runs.

    Uses the median seconds-per-row of this installation's completed jobs for the
    same algorithm when available (they are real measurements); otherwise a
    conservative default. Billing follows the jobs themselves: fit time x rate.
    """
    done = [j for j in store.list("jobs", lambda j: j.get("status") == "Completed"
                                  and j.get("algorithm") == algorithm and j.get("split_sizes"))]
    rates = [j["duration_seconds"] / max(1, j["split_sizes"]["train"]) for j in done[:20]]
    if rates:
        per_row, basis = float(np.median(rates)), f"median of {len(rates)} completed {algorithm} job(s) here"
    else:
        per_row, basis = DEFAULT_SECONDS_PER_KROW[algorithm] / 1000, "default speed (no completed jobs yet)"
    train_rows = max(1, int(labelled_rows * train_fraction))
    seconds = max(0.05, per_row * train_rows)
    inst = INSTANCE_TYPES[instance_type]
    return {"algorithm": algorithm, "train_rows": train_rows, "estimated_seconds": round(seconds, 3),
            "estimated_cost_usd": round(seconds / 3600 * inst["hourly_usd"], 8),
            "hourly_usd": inst["hourly_usd"], "basis": basis}


class TrainingError(ValueError):
    pass


class StudioModel:
    """A deployable binary classifier: preprocessing + estimator + decision threshold.

    ``predict`` takes raw feature columns (a DataFrame) and returns 0/1, so the
    wrapper plugs directly into the existing quality gate and performance engines.
    """

    def __init__(self, pipeline: Pipeline, feature_types: dict[str, str], threshold: float,
                 positive_class: str, negative_class: str):
        self.pipeline = pipeline
        self.feature_types = dict(feature_types)
        self.threshold = float(threshold)
        self.positive_class = positive_class
        self.negative_class = negative_class

    def _frame(self, X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=list(self.feature_types))
        return coerce_features(X, self.feature_types)

    def predict_proba(self, X) -> np.ndarray:
        return self.pipeline.predict_proba(self._frame(X))

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def build_pipeline(algorithm: str, params: dict[str, Any], feature_types: dict[str, str], n_jobs: int) -> Pipeline:
    num = [f for f, k in feature_types.items() if k == "numeric"]
    cat = [f for f, k in feature_types.items() if k == "categorical"]
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if algorithm == "logistic_regression":
        num_steps.append(("scale", StandardScaler()))
    transformers = []
    if num:
        transformers.append(("num", Pipeline(num_steps), num))
    if cat:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=30, sparse_output=False)),
            ]),
            cat,
        ))
    pre = ColumnTransformer(transformers, remainder="drop")

    p = {**ALGORITHMS[algorithm]["defaults"], **(params or {})}
    cw = p.get("class_weight")
    cw = None if cw in (None, "none", "None", "") else cw
    if algorithm == "random_forest":
        md = p.get("max_depth")
        est = RandomForestClassifier(
            n_estimators=int(p["n_estimators"]), max_depth=None if md in (None, 0, "") else int(md),
            min_samples_leaf=int(p["min_samples_leaf"]), class_weight=cw, n_jobs=n_jobs, random_state=42,
        )
    elif algorithm == "gradient_boosting":
        est = HistGradientBoostingClassifier(
            max_iter=int(p["max_iter"]), learning_rate=float(p["learning_rate"]),
            max_depth=None if p.get("max_depth") in (None, 0, "") else int(p["max_depth"]),
            class_weight=cw, random_state=42,
        )
    elif algorithm == "logistic_regression":
        est = LogisticRegression(C=float(p["C"]), class_weight=cw, max_iter=2000)
    else:
        raise TrainingError(f"Unknown algorithm '{algorithm}'.")
    return Pipeline([("preprocess", pre), ("model", est)])


def split_frame(df: pd.DataFrame, y: pd.Series, timestamp: Optional[str]):
    """70/15/15 train/validation/test. Chronological when a timestamp is configured."""
    idx = np.arange(len(df))
    if timestamp:
        order = pd.to_datetime(df[timestamp], errors="coerce", format="mixed").argsort(kind="stable").to_numpy()
        n = len(order)
        a, b = int(n * 0.70), int(n * 0.85)
        return order[:a], order[a:b], order[b:], "chronological"
    strat = y.to_numpy() if y.value_counts().min() >= 3 else None
    tr, rest = train_test_split(idx, test_size=0.30, random_state=42, stratify=strat)
    strat_rest = y.iloc[rest].to_numpy() if strat is not None else None
    va, te = train_test_split(rest, test_size=0.50, random_state=42, stratify=strat_rest)
    return tr, va, te, "stratified random"


def classification_metrics(y_true, proba, threshold: float) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    pred = (proba >= threshold).astype(int)
    out = {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "positive_rate": round(float(y_true.mean()), 4),
        "rows": int(len(y_true)),
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = round(float(roc_auc_score(y_true, proba)), 4)
        out["pr_auc"] = round(float(average_precision_score(y_true, proba)), 4)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return out


def tune_threshold(y_true, proba, recall_floor: Optional[float] = None) -> float:
    """Threshold with the best validation F1, optionally among those meeting a recall floor."""
    prec, rec, thr = precision_recall_curve(np.asarray(y_true).astype(int), proba)
    if len(thr) == 0:
        return 0.5
    p, r = prec[:-1], rec[:-1]
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    if recall_floor is not None and (r >= recall_floor).any():
        f1 = np.where(r >= recall_floor, f1, -1.0)
    return float(np.clip(thr[int(np.nanargmax(f1))], 0.02, 0.95))


def permutation_f1_importance(model: "StudioModel", X: pd.DataFrame, y: pd.Series, repeats: int = 3):
    """Mean drop in F1 when one feature's values are shuffled (model-agnostic)."""
    rng = np.random.default_rng(0)
    y = np.asarray(y).astype(int)
    base = f1_score(y, model.predict(X), zero_division=0)
    out = []
    for f in X.columns:
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[f] = rng.permutation(Xp[f].to_numpy())
            drops.append(base - f1_score(y, model.predict(Xp), zero_division=0))
        out.append({"feature": f, "importance": round(float(np.mean(drops)), 5)})
    return sorted(out, key=lambda d: -d["importance"])


# --------------------------------------------------------------------------- jobs
class JobLogger:
    def __init__(self, store: StudioStore, job_id: str):
        self.store, self.job_id, self.t0 = store, job_id, time.monotonic()

    def __call__(self, msg: str) -> None:
        line = f"[{utc_now()}] {msg}"
        self.store.update("jobs", self.job_id, lambda r: r.setdefault("logs", []).append(line))

    def stage(self, stage: str) -> None:
        self.store.update("jobs", self.job_id, lambda r: r.update(secondary_status=stage))


def load_training_frame(store: StudioStore, job: dict[str, Any]) -> pd.DataFrame:
    """The base dataset, plus labelled production batches for retraining jobs."""
    ds = store.get("datasets", job["dataset_id"])
    base = pd.read_csv(store.path("datasets", ds["file"]), low_memory=False)
    base["__source__"] = "dataset"
    frames = [base]
    for b in job.get("extra_batch_files", []):
        extra = pd.read_csv(store.path(b), low_memory=False)
        extra["__source__"] = b
        frames.append(extra)
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


def run_training_job(store: StudioStore, job_id: str) -> None:
    """Executed on a worker thread. Never raises: failures are recorded on the job."""
    log = JobLogger(store, job_id)
    try:
        store.update("jobs", job_id, lambda r: r.update(status="InProgress", started_at=utc_now()))
        job = store.get("jobs", job_id)
        ds = store.get("datasets", job["dataset_id"])
        cfg = ds["config"]
        inst = INSTANCE_TYPES[job["instance_type"]]
        n_jobs = max(1, min(inst["vcpu"], os.cpu_count() or 1))

        log.stage("Downloading")
        log(f"Provisioning 1 x {job['instance_type']} ({inst['vcpu']} vCPU, {inst['memory_gib']} GiB) - "
            f"proxy rate ${inst['hourly_usd']:.3f}/hr")
        df = load_training_frame(store, job)
        log(f"Loaded dataset '{ds['name']}' ({len(df):,} rows)"
            + (f" + {len(job.get('extra_batch_files', []))} production batch file(s)" if job.get("extra_batch_files") else ""))

        y_all = encode_target(df[cfg["target"]], cfg["positive_class"])
        keep = y_all.notna().to_numpy()
        df, y = df.loc[keep].reset_index(drop=True), y_all[keep].astype(int).reset_index(drop=True)
        if len(df) > MAX_TRAINING_ROWS:
            raise TrainingError(f"{len(df):,} labelled rows exceeds the {MAX_TRAINING_ROWS:,}-row limit.")
        if y.nunique() < 2:
            raise TrainingError("Training data contains only one class after dropping unlabelled rows.")
        X = coerce_features(df, cfg["feature_types"])
        log(f"Validated schema: {len(cfg['features'])} features "
            f"({sum(v == 'numeric' for v in cfg['feature_types'].values())} numeric, "
            f"{sum(v == 'categorical' for v in cfg['feature_types'].values())} categorical); "
            f"target '{cfg['target']}' positive='{cfg['positive_class']}' rate={y.mean():.3f}")

        if job.get("holdout_file"):
            # Retraining: the newest labelled batch's last 30% is held out so the
            # champion and the candidate are judged on the most recent reality.
            src = df["__source__"].to_numpy()
            latest = np.flatnonzero(src == job["holdout_file"])
            if cfg.get("timestamp"):
                ts = pd.to_datetime(df[cfg["timestamp"]].iloc[latest], errors="coerce", format="mixed")
                latest = latest[ts.argsort(kind="stable").to_numpy()]
            cut = int(len(latest) * 0.7)
            va = latest[cut:]
            tr = np.setdiff1d(np.arange(len(df)), va)
            te = va
            split_kind = "retraining: latest batch tail held out for the quality gate"
            gate_file = f"batches/gate_{job['id']}.csv"
            df.iloc[va].drop(columns="__source__").to_csv(store.path(gate_file), index=False)
            store.update("jobs", job_id, lambda r: r.update(gate_validation_file=gate_file))
        else:
            tr, va, te, split_kind = split_frame(df, y, cfg.get("timestamp"))
        log(f"Split ({split_kind}): train={len(tr):,} validation={len(va):,} test={len(te):,}")

        log.stage("Training")
        algo = job["algorithm"]
        pipe = build_pipeline(algo, job.get("hyperparameters", {}), cfg["feature_types"], n_jobs)
        log(f"Training {ALGORITHMS[algo]['label']} with {job.get('hyperparameters') or 'default hyperparameters'}")
        with profile_execution() as prof:
            pipe.fit(X.iloc[tr], y.iloc[tr])
        prof_res = prof.result.to_dict() if hasattr(prof, "result") else {}
        duration = float(prof.duration_seconds)
        log(f"Training finished in {duration:.2f}s (peak RSS {prof_res.get('peak_ram_mb', 0):.0f} MB)")

        log.stage("Evaluating")
        p_va = pipe.predict_proba(X.iloc[va])[:, 1]
        threshold = 0.5
        strategy = job.get("threshold_strategy", "max_f1_recall_floor")
        if strategy == "max_f1":
            threshold = tune_threshold(y.iloc[va], p_va)
            log(f"Decision threshold tuned on validation for max F1: {threshold:.3f}")
        elif strategy == "max_f1_recall_floor":
            floor = float(job.get("recall_floor", 0.75))
            threshold = tune_threshold(y.iloc[va], p_va, recall_floor=floor)
            if (p_va >= threshold).mean() > 0.95:
                # Meeting the floor would mean flagging almost every row: not a useful model.
                threshold = tune_threshold(y.iloc[va], p_va)
                log(f"Recall >= {floor:.2f} is only reachable by flagging ~all rows; "
                    f"using the plain max-F1 threshold instead: {threshold:.3f}")
            else:
                log(f"Decision threshold tuned on validation for max F1 with recall >= {floor:.2f}: {threshold:.3f}")
        model = StudioModel(pipe, cfg["feature_types"], threshold, cfg["positive_class"], cfg["negative_class"])
        val_m = classification_metrics(y.iloc[va], p_va, threshold)
        p_te = pipe.predict_proba(X.iloc[te])[:, 1]
        test_m = classification_metrics(y.iloc[te], p_te, threshold)
        log(f"validation: F1={val_m['f1']:.4f} recall={val_m['recall']:.4f} AUC={val_m.get('roc_auc', 'n/a')}")
        log(f"test:       F1={test_m['f1']:.4f} recall={test_m['recall']:.4f} AUC={test_m.get('roc_auc', 'n/a')}")

        sample = np.asarray(va)[:3000]
        importance = permutation_f1_importance(model, X.iloc[sample], y.iloc[sample])

        cost = estimate_proxy_cost(duration, hourly_rate_usd=inst["hourly_usd"],
                                   instance_type=job["instance_type"], source="studio_training_job").to_dict()

        log.stage("Uploading")
        buf = io.BytesIO()
        joblib.dump(model, buf)
        art_path, sha = persist_snapshot(buf.getvalue(), store.path("artifacts"))
        reference = ref.build_reference(X.iloc[tr], cfg["feature_types"])
        log(f"Model artifact stored: sha256={sha[:16]}... ({len(buf.getvalue()) / 1024:.0f} KiB)")

        pkg = register_package(
            store, job=job, dataset=ds, artifact_path=str(art_path.relative_to(store.root)), sha=sha,
            metrics={"validation": val_m, "test": test_m}, threshold=threshold,
            importance=importance, reference=reference,
        )
        log(f"Registered model package {pkg['group']} v{pkg['version']} "
            f"(status: {pkg['approval_status']})")

        def done(r):
            r.update(status="Completed", secondary_status="Completed", ended_at=utc_now(),
                     duration_seconds=round(duration, 3), billable_seconds=max(1, int(np.ceil(duration))),
                     metrics={"validation": val_m, "test": test_m}, threshold=threshold,
                     feature_importance=importance, cost=cost, profile=prof_res,
                     model_package_id=pkg["id"], artifact_sha256=sha, split=split_kind,
                     split_sizes={"train": int(len(tr)), "validation": int(len(va)), "test": int(len(te))})
        store.update("jobs", job_id, done)
        log("Training job completed")
    except Exception as exc:  # recorded, surfaced in the console
        msg = str(exc) or exc.__class__.__name__
        try:
            log(f"ERROR: {msg}")
            log(traceback.format_exc().splitlines()[-1])
            store.update("jobs", job_id, lambda r: r.update(status="Failed", secondary_status="Failed",
                                                             failure_reason=msg, ended_at=utc_now()))
        except Exception:
            pass
    finally:
        hook = _POST_JOB_HOOKS.pop(job_id, None)
        if hook is not None:
            try:
                hook(store.get("jobs", job_id))
            except Exception:
                pass


_POST_JOB_HOOKS: dict[str, Any] = {}


def on_job_finished(job_id: str, fn) -> None:
    _POST_JOB_HOOKS[job_id] = fn


def register_package(store: StudioStore, job, dataset, artifact_path, sha, metrics, threshold,
                     importance, reference) -> dict[str, Any]:
    group = job["model_group"]
    with store.lock:
        versions = [p["version"] for p in store.list("packages", lambda p: p["group"] == group)]
        pkg_id = new_id("mp")
        ref_file = f"artifacts/{pkg_id}.reference.json"
        ref.save_reference(store.path(ref_file), reference)
        rec = {
            "id": pkg_id,
            "group": group,
            "version": (max(versions) + 1) if versions else 1,
            "created_at": utc_now(),
            "approval_status": "Approved" if job.get("auto_approve") else "PendingManualApproval",
            "approval_history": [{"at": utc_now(), "status": "Approved" if job.get("auto_approve") else "PendingManualApproval",
                                   "by": "auto-approve" if job.get("auto_approve") else "training-job",
                                   "note": ""}],
            "algorithm": job["algorithm"],
            "hyperparameters": job.get("hyperparameters", {}),
            "threshold": threshold,
            "metrics": metrics,
            "feature_importance": importance,
            "artifact_path": artifact_path,
            "artifact_sha256": sha,
            "reference_path": ref_file,
            "feature_types": dataset["config"]["feature_types"],
            "target": dataset["config"]["target"],
            "positive_class": dataset["config"]["positive_class"],
            "target_rule": dataset["config"].get("target_rule"),
            "lineage": {
                "dataset_id": dataset["id"], "dataset_name": dataset["name"],
                "training_job_id": job["id"], "trigger": job.get("trigger", "manual"),
                "parent_package_id": job.get("parent_package_id"),
                "extra_batches": len(job.get("extra_batch_files", [])),
                "comparison_id": job.get("comparison_id"),
            },
        }
        return store.put("packages", rec)


def load_package_model(store: StudioStore, pkg: dict[str, Any]) -> StudioModel:
    model, _, _ = read_model_artifact(store.path(pkg["artifact_path"]), expected_sha256=pkg["artifact_sha256"])
    return model
