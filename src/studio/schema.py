"""Schema inference and dataset configuration for arbitrary tabular CSV files."""

from __future__ import annotations

import io
import re
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data_engine.contracts import MAX_CSV_BYTES

TARGET_HINTS = re.compile(
    r"^(target|label|y|class|outcome|churn(ed)?|default(ed)?|fraud|is_fraud|is_stockout|stockout|"
    r"converted|purchased|survived|attrition|exited|response|approved|readmitted)$",
    re.I,
)
TIME_HINTS = re.compile(r"(date|time|timestamp|_dt$|_at$|^dt$|month|day)", re.I)
ID_HINTS = re.compile(r"(^id$|_id$|^id_|uuid|guid|^index$|customer_?no|account_?no)", re.I)

MAX_CATEGORIES = 50  # beyond this a text column is treated as an identifier / free text


class SchemaError(ValueError):
    pass


def read_csv_bytes(payload: bytes) -> pd.DataFrame:
    if not payload:
        raise SchemaError("The uploaded file is empty.")
    if len(payload) > MAX_CSV_BYTES:
        raise SchemaError(f"File exceeds the {MAX_CSV_BYTES // (1024 * 1024)} MB upload limit.")
    try:
        df = pd.read_csv(io.BytesIO(payload), low_memory=False)
    except Exception as exc:  # pandas raises many parser error types
        raise SchemaError(f"Could not parse CSV: {exc}") from exc
    if df.shape[1] < 2:
        raise SchemaError("The CSV needs at least two columns (features and a target).")
    if len(df) < 50:
        raise SchemaError("The CSV needs at least 50 rows to train and validate a model.")
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise SchemaError("Column names must be unique.")
    return df


def _looks_datetime(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
        return False
    sample = s.dropna().astype(str).head(200)
    if sample.empty or not sample.str.contains(r"\d{2,4}[-/]\d{1,2}", regex=True).mean() > 0.9:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() > 0.9


def infer_column(name: str, s: pd.Series) -> dict[str, Any]:
    n = len(s)
    non_null = s.dropna()
    nunique = int(non_null.nunique())
    info: dict[str, Any] = {
        "name": name,
        "pandas_dtype": str(s.dtype),
        "missing": int(s.isna().sum()),
        "missing_pct": round(float(s.isna().mean()) * 100, 2),
        "unique": nunique,
    }
    if _looks_datetime(s):
        kind = "datetime"
    elif pd.api.types.is_bool_dtype(s) or (nunique <= 2 and nunique > 0):
        kind = "binary"
    elif pd.api.types.is_numeric_dtype(s):
        kind = "numeric"
    elif nunique <= MAX_CATEGORIES:
        kind = "categorical"
    else:
        kind = "text"
    info["kind"] = kind

    if kind == "numeric" or (kind == "binary" and pd.api.types.is_numeric_dtype(s)):
        vals = pd.to_numeric(non_null, errors="coerce").dropna()
        if not vals.empty:
            info.update(
                min=float(vals.min()), max=float(vals.max()),
                mean=round(float(vals.mean()), 4), std=round(float(vals.std(ddof=0)), 4),
            )
    if kind in ("binary", "categorical"):
        top = non_null.astype(str).value_counts().head(8)
        info["top_values"] = [{"value": k, "count": int(v)} for k, v in top.items()]

    # Suggested role
    role = "feature"
    unique_ratio = nunique / max(n, 1)
    if kind == "datetime":
        role = "timestamp"
    elif ID_HINTS.search(name) or (
        kind in ("text", "numeric") and unique_ratio > 0.98
        and (pd.api.types.is_integer_dtype(s) or not pd.api.types.is_numeric_dtype(s))
    ):
        role = "id"
    elif kind == "text":
        role = "ignore"
    info["suggested_role"] = role
    return info


def infer_schema(df: pd.DataFrame) -> dict[str, Any]:
    columns = [infer_column(c, df[c]) for c in df.columns]
    target = None
    for c in columns:
        if c["kind"] == "binary" and TARGET_HINTS.match(c["name"]):
            target = c["name"]
            break
    if target is None:
        binaries = [c["name"] for c in columns if c["kind"] == "binary" and c["suggested_role"] == "feature"]
        if binaries and columns[-1]["name"] in binaries:
            target = columns[-1]["name"]
    timestamp = None
    dt_cols = [c["name"] for c in columns if c["kind"] == "datetime"]
    if dt_cols:
        named = [n for n in dt_cols if TIME_HINTS.search(n)]
        timestamp = (named or dt_cols)[0]
    for c in columns:
        if c["name"] == target:
            c["suggested_role"] = "target"
    return {
        "rows": int(len(df)),
        "columns": columns,
        "suggested_target": target,
        "suggested_timestamp": timestamp,
        "suggested_features": [
            c["name"] for c in columns
            if c["suggested_role"] == "feature" and c["name"] != target
        ],
    }


def resolve_config(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    timestamp: Optional[str],
    positive_class: Optional[str],
) -> dict[str, Any]:
    """Validate a user's column choices and return a frozen dataset configuration."""
    cols = set(df.columns)
    if target not in cols:
        raise SchemaError(f"Target column '{target}' is not in the file.")
    if not features:
        raise SchemaError("Select at least one feature column.")
    missing = [f for f in features if f not in cols]
    if missing:
        raise SchemaError(f"Feature columns not in file: {missing}")
    if target in features:
        raise SchemaError("The target column cannot also be a feature.")
    if timestamp:
        if timestamp not in cols:
            raise SchemaError(f"Timestamp column '{timestamp}' is not in the file.")
        if timestamp in features:
            raise SchemaError("The timestamp column cannot also be a feature.")
        parsed = pd.to_datetime(df[timestamp], errors="coerce", format="mixed")
        if parsed.notna().mean() < 0.95:
            raise SchemaError(f"Column '{timestamp}' could not be parsed as dates.")

    labels = df[target].dropna().astype(str)
    classes = sorted(labels.unique().tolist())
    if len(classes) != 2:
        raise SchemaError(
            f"Studio trains binary classifiers: target '{target}' must have exactly 2 classes, "
            f"found {len(classes)}."
        )
    if positive_class is None:
        # Prefer the conventional positive labels, else the minority class.
        for cand in ("1", "1.0", "True", "true", "yes", "Yes", "Y"):
            if cand in classes:
                positive_class = cand
                break
        else:
            positive_class = labels.value_counts().idxmin()
    positive_class = str(positive_class)
    if positive_class not in classes:
        raise SchemaError(f"Positive class '{positive_class}' is not a value of '{target}'.")

    feature_types: dict[str, str] = {}
    for f in features:
        s = df[f]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            feature_types[f] = "numeric"
        else:
            if s.dropna().astype(str).nunique() > MAX_CATEGORIES:
                raise SchemaError(
                    f"Column '{f}' has more than {MAX_CATEGORIES} distinct text values; "
                    "mark it as an ID / ignore it, or bucket it before upload."
                )
            feature_types[f] = "categorical"
    pos_rate = float((labels == positive_class).mean())
    return {
        "target": target,
        "positive_class": positive_class,
        "negative_class": next(c for c in classes if c != positive_class),
        "features": list(features),
        "feature_types": feature_types,
        "timestamp": timestamp or None,
        "positive_rate": round(pos_rate, 4),
        "labeled_rows": int(labels.shape[0]),
    }


def encode_target(series: pd.Series, positive_class: str) -> pd.Series:
    """Map the target to 0/1; missing labels stay NaN."""
    out = pd.Series(np.nan, index=series.index, dtype=float)
    mask = series.notna()
    out[mask] = (series[mask].astype(str) == str(positive_class)).astype(float)
    return out


def coerce_features(df: pd.DataFrame, feature_types: dict[str, str]) -> pd.DataFrame:
    """Return only the configured feature columns with stable dtypes for the pipeline."""
    missing = [f for f in feature_types if f not in df.columns]
    if missing:
        raise SchemaError(f"Missing feature columns: {missing}")
    out = pd.DataFrame(index=df.index)
    for f, kind in feature_types.items():
        if kind == "numeric":
            out[f] = pd.to_numeric(df[f], errors="coerce").astype(float)
        else:
            out[f] = df[f].astype("object").where(df[f].notna(), None)
            out[f] = out[f].map(lambda v: None if v is None else str(v))
    return out


# --------------------------------------------------------------------------
# Derived targets: turn a number into a yes/no question
# --------------------------------------------------------------------------
RULE_OPS = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal}
RULE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


def validate_target_rule(df: pd.DataFrame, rule: dict[str, Any]) -> dict[str, Any]:
    """Check a rule such as {source: 'units_sold', op: '<', value: 20, name: 'low_sales'}."""
    src = rule.get("source")
    if src not in df.columns:
        raise SchemaError(f"Number column '{src}' is not in the file.")
    if not pd.api.types.is_numeric_dtype(df[src]):
        raise SchemaError(f"Column '{src}' is not numeric.")
    op = rule.get("op")
    if op not in RULE_OPS:
        raise SchemaError("Condition must be one of >, >=, <, <=.")
    cmp_col = rule.get("compare_column") or None
    value = rule.get("value")
    if cmp_col:
        if cmp_col not in df.columns or not pd.api.types.is_numeric_dtype(df[cmp_col]):
            raise SchemaError(f"Comparison column '{cmp_col}' must be a numeric column in the file.")
        if cmp_col == src:
            raise SchemaError("Compare the number column with a different column.")
        value = None
    else:
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise SchemaError("Enter a numeric cut-off value.") from exc
        if not np.isfinite(value):
            raise SchemaError("Enter a finite cut-off value.")
    name = (rule.get("name") or "").strip()
    if not RULE_NAME_RE.match(name):
        raise SchemaError("New target name: letters, numbers and _, starting with a letter.")
    if name in df.columns:
        raise SchemaError(f"A column named '{name}' already exists; choose another name.")
    return {"source": src, "op": op, "value": value, "compare_column": cmp_col, "name": name,
            "positive": "Yes", "negative": "No"}


def apply_target_rule(df: pd.DataFrame, rule: dict[str, Any]) -> pd.DataFrame:
    """Add the derived Yes/No column. Rows with a missing number stay unlabelled."""
    out = df.copy()
    if rule["source"] not in df.columns or (rule.get("compare_column") and rule["compare_column"] not in df.columns):
        return out  # outcomes not known in this file
    src = pd.to_numeric(df[rule["source"]], errors="coerce")
    if rule.get("compare_column"):
        other = pd.to_numeric(df[rule["compare_column"]], errors="coerce")
        valid = src.notna() & other.notna()
    else:
        other = float(rule["value"])
        valid = src.notna()
    hit = RULE_OPS[rule["op"]](src.to_numpy(dtype=float), np.asarray(other, dtype=float))
    col = pd.Series(np.where(hit, "Yes", "No"), index=df.index, dtype=object)
    col[~valid.to_numpy()] = None
    out[rule["name"]] = col
    return out


def describe_rule(rule: dict[str, Any]) -> str:
    rhs = rule["compare_column"] if rule.get("compare_column") else f"{rule['value']:g}"
    return f"{rule['name']} = Yes when {rule['source']} {rule['op']} {rhs}"


def preview_target_rule(df: pd.DataFrame, rule: dict[str, Any]) -> dict[str, Any]:
    r = validate_target_rule(df, rule)
    col = apply_target_rule(df, r)[r["name"]]
    labelled = int(col.notna().sum())
    pos = int((col == "Yes").sum())
    rate = pos / labelled if labelled else 0.0
    src = pd.to_numeric(df[r["source"]], errors="coerce")
    warning = None
    if labelled == 0 or pos == 0 or pos == labelled:
        warning = "Every row falls on one side of this cut-off, so there is nothing to learn. Change the cut-off."
    elif min(rate, 1 - rate) < 0.05:
        warning = "Fewer than 5% of rows are on one side. The model will have very few examples to learn from."
    return {
        "rule": r, "description": describe_rule(r), "rows": int(len(df)), "labelled": labelled,
        "positive": pos, "negative": labelled - pos, "positive_rate": round(rate, 4),
        "source_stats": {"min": float(src.min()), "median": float(src.median()), "max": float(src.max()),
                         "p25": float(src.quantile(0.25)), "p75": float(src.quantile(0.75))},
        "warning": warning,
    }
