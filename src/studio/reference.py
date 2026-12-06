"""Reference profiles and schema-agnostic drift reports.

At training time Studio freezes a *reference profile* of every feature from the
training partition: quantile bin edges and proportions for numeric features, and
category frequencies for categorical features, plus a numeric sample for the
Kolmogorov-Smirnov test. Production batches are later binned against these locked
edges, so PSI always compares like with like.

Reports are emitted as the original ``BatchDriftReport`` / ``FeatureDriftResult``
contracts, so they feed the existing cost-aware policy gate unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.monitoring.drift_detector import (
    BatchDriftReport, DriftStatus, FeatureDriftResult, FeatureType,
    calculate_ks, calculate_psi,
)

NUM_BINS = 10
KS_SAMPLE = 5000
TOP_CATEGORIES = 20
OTHER = "__other__"


def build_reference(X: pd.DataFrame, feature_types: dict[str, str]) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    out: dict[str, Any] = {"rows": int(len(X)), "features": {}}
    for f, kind in feature_types.items():
        s = X[f]
        entry: dict[str, Any] = {"kind": kind, "missing_rate": round(float(s.isna().mean()), 5)}
        if kind == "numeric":
            v = s.dropna().to_numpy(dtype=float)
            if v.size == 0 or np.unique(v).size < 2:
                entry["uninformative"] = True
            else:
                qs = np.unique(np.quantile(v, np.linspace(0, 1, NUM_BINS + 1)[1:-1]))
                edges = [-np.inf, *qs.tolist(), np.inf]
                counts = np.histogram(v, bins=edges)[0]
                entry.update(
                    edges=[float(e) if np.isfinite(e) else ("-inf" if e < 0 else "inf") for e in edges],
                    expected=(counts / counts.sum()).round(6).tolist(),
                    sample=rng.choice(v, size=min(KS_SAMPLE, v.size), replace=False).round(6).tolist(),
                    mean=float(v.mean()), std=float(v.std()),
                )
        else:
            vc = s.dropna().astype(str).value_counts(normalize=True)
            if vc.size < 2:
                entry["uninformative"] = True
            else:
                top = vc.head(TOP_CATEGORIES)
                cats = top.index.tolist()
                probs = top.to_numpy().tolist()
                if vc.size > TOP_CATEGORIES:
                    cats.append(OTHER)
                    probs.append(float(vc.iloc[TOP_CATEGORIES:].sum()))
                entry.update(categories=cats, expected=[round(p, 6) for p in probs])
        out["features"][f] = entry
    return out


def save_reference(path: Path, reference: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reference), encoding="utf-8")


def load_reference(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _edges(entry) -> np.ndarray:
    return np.array([-np.inf if e == "-inf" else np.inf if e == "inf" else float(e) for e in entry["edges"]])


def _status(psi: float, stable: float, drift: float) -> DriftStatus:
    if psi >= drift:
        return DriftStatus.DRIFT_DETECTED
    if psi >= stable:
        return DriftStatus.MODERATE
    return DriftStatus.STABLE


def drift_report(reference: dict[str, Any], X: pd.DataFrame, batch_id: int,
                 stable: float = 0.10, drift: float = 0.25) -> BatchDriftReport:
    results: dict[str, FeatureDriftResult] = {}
    for f, entry in reference["features"].items():
        kind = entry["kind"]
        ftype = FeatureType.CONTINUOUS if kind == "numeric" else FeatureType.EXCLUDED_CATEGORICAL_ID
        if f not in X.columns:
            results[f] = FeatureDriftResult(f, ftype, None, DriftStatus.ERROR, "Column missing from batch.", False)
            continue
        if entry.get("uninformative"):
            results[f] = FeatureDriftResult(f, ftype, None, DriftStatus.UNINFORMATIVE,
                                            "Constant in the reference data; not monitored.", False)
            continue
        s = X[f]
        try:
            if kind == "numeric":
                v = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
                if v.size == 0:
                    raise ValueError("no non-null values in batch")
                actual = np.histogram(v, bins=_edges(entry))[0].astype(float)
                expected = np.asarray(entry["expected"], dtype=float)
                psi = calculate_psi(expected, actual)
                ks_stat, ks_p = calculate_ks(np.asarray(entry["sample"]), v)
                msg = f"PSI {psi:.4f} over {len(expected)} reference-locked quantile bins; KS D={ks_stat:.3f}"
                results[f] = FeatureDriftResult(
                    f, ftype, psi, _status(psi, stable, drift), msg, True,
                    bin_edges=[float(e) for e in _edges(entry)[1:-1]],
                    expected_distribution=[round(x, 5) for x in expected.tolist()],
                    actual_distribution=[round(x, 5) for x in (actual / actual.sum()).tolist()],
                    sample_size_ref=reference["rows"], sample_size_actual=int(v.size),
                    ks_statistic=float(ks_stat), ks_p_value=float(ks_p),
                )
            else:
                vals = s.dropna().astype(str)
                if vals.empty:
                    raise ValueError("no non-null values in batch")
                cats = entry["categories"]
                known = set(c for c in cats if c != OTHER)
                mapped = vals.where(vals.isin(known), OTHER)
                vc = mapped.value_counts()
                actual = np.array([float(vc.get(c, 0)) for c in cats])
                unseen = int((~vals.isin(known)).sum()) if OTHER not in cats else 0
                if unseen:
                    cats = [*cats, OTHER]
                    expected = np.array([*entry["expected"], 0.0])
                    actual = np.append(actual, unseen)
                else:
                    expected = np.asarray(entry["expected"], dtype=float)
                psi = calculate_psi(expected, actual)
                msg = f"PSI {psi:.4f} over {len(cats)} category frequencies" + (
                    f"; {unseen} unseen-category rows" if unseen else "")
                results[f] = FeatureDriftResult(
                    f, FeatureType.CONTINUOUS, psi, _status(psi, stable, drift), msg, True,
                    expected_distribution=[round(x, 5) for x in (expected / expected.sum()).tolist()],
                    actual_distribution=[round(x, 5) for x in (actual / actual.sum()).tolist()],
                    sample_size_ref=reference["rows"], sample_size_actual=int(vals.size),
                )
                results[f] = _with_categories(results[f], cats)
        except Exception as exc:
            results[f] = FeatureDriftResult(f, ftype, None, DriftStatus.ERROR, f"Drift evaluation failed: {exc}", False)

    monitored = [r for r in results.values() if r.is_monitored and r.psi is not None]
    max_psi = max((r.psi for r in monitored), default=None)
    overall = _status(max_psi, stable, drift) if max_psi is not None else DriftStatus.UNINFORMATIVE
    return BatchDriftReport(
        batch_id=batch_id,
        max_monitored_feature_psi=max_psi,
        overall_status=overall,
        monitored_feature_count=len(monitored),
        excluded_feature_count=0,
        uninformative_feature_count=sum(r.status == DriftStatus.UNINFORMATIVE for r in results.values()),
        feature_results=results,
        stable_threshold=stable,
        drift_threshold=drift,
        is_drift_detected=bool(max_psi is not None and max_psi >= drift),
        evaluation_notes="Studio reference-locked PSI on all configured features (numeric bins, categorical frequencies); KS on numeric features.",
        error_feature_count=sum(r.status == DriftStatus.ERROR for r in results.values()),
    )


def _with_categories(result: FeatureDriftResult, cats: list[str]) -> FeatureDriftResult:
    # FeatureDriftResult is frozen; we carry category labels alongside via a side table.
    _CATEGORY_LABELS[id(result)] = cats
    return result


_CATEGORY_LABELS: dict[int, list[str]] = {}


def feature_rows(report: BatchDriftReport, reference: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for f, r in report.feature_results.items():
        rows.append({
            "feature": f,
            "kind": reference["features"][f]["kind"],
            "psi": None if r.psi is None else round(float(r.psi), 4),
            "ks_statistic": None if r.ks_statistic is None else round(r.ks_statistic, 4),
            "ks_p_value": None if r.ks_p_value is None else float(f"{r.ks_p_value:.3g}"),
            "status": r.status.value,
            "message": r.message,
            "expected": r.expected_distribution,
            "actual": r.actual_distribution,
            "bins": _CATEGORY_LABELS.pop(id(r), None) or (
                None if r.bin_edges is None else _bin_labels(r.bin_edges)),
        })
    rows.sort(key=lambda d: -(d["psi"] or 0))
    return rows


def _bin_labels(inner_edges: list[float]) -> list[str]:
    e = ["-inf", *[f"{x:.3g}" for x in inner_edges], "inf"]
    return [f"{e[i]}..{e[i + 1]}" for i in range(len(e) - 1)]
