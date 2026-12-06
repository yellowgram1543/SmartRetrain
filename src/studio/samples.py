"""Downloadable sample data so a new team can try the whole workflow in minutes.

Each sample has a *training* CSV (what a company would upload as historical data)
and a series of *production batch* CSVs (what arrives after deployment). They are
ordinary CSV files: download them, inspect them, and upload them through the
console exactly as you would your own data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FRESHRETAIL_SOURCE = Path("data/raw/sample_freshretail_50k.csv")

SAMPLES: dict[str, dict[str, Any]] = {
    "telecom-churn": {
        "title": "Telecom customer churn",
        "description": "Monthly customer snapshots; predict who will cancel. Production batches drift: "
                       "a price rise (Nov) and a competitor offer that changes who churns (Dec onward).",
        "target": "churned", "positive_class": "Yes", "timestamp": "snapshot_date",
        "features": ["tenure_months", "monthly_charges", "contract", "payment_method", "support_calls",
                     "data_usage_gb", "has_streaming", "region"],
        "batches": [
            ("batch_01_sep.csv", "September - business as usual"),
            ("batch_02_oct.csv", "October - business as usual"),
            ("batch_03_nov.csv", "November - price rise, competitor launches"),
            ("batch_04_dec.csv", "December - competitor offer keeps pulling customers"),
            ("batch_05_jan.csv", "January - new normal"),
            ("batch_06_feb_unlabeled.csv", "February - no outcomes known yet (no target column)"),
        ],
    },
    "food-delivery-time": {
        "title": "Food delivery times (number target)",
        "description": "Each row is a delivered order with its delivery time in minutes - a number, not yes/no. "
                       "Create the target 'late = delivery_minutes > 45'. Batches: normal weeks, then monsoon "
                       "and a new suburb where the old model under-estimates delays.",
        "target": "late", "positive_class": "Yes", "timestamp": "order_date",
        "target_rule": {"source": "delivery_minutes", "op": ">", "value": 45, "name": "late"},
        "features": ["distance_km", "items", "order_hour", "weather", "traffic_level", "courier_experience_months",
                     "zone"],
        "batches": [
            ("batch_01_jun_w1.csv", "June week 1 - normal"),
            ("batch_02_jun_w2.csv", "June week 2 - normal"),
            ("batch_03_jul_w1.csv", "July week 1 - monsoon begins"),
            ("batch_04_jul_w2.csv", "July week 2 - monsoon + new suburb launch"),
            ("batch_05_jul_w3.csv", "July week 3 - same"),
        ],
    },
    "freshretail-stockout": {
        "title": "FreshRetail stock-outs (project sample)",
        "description": "The original SmartRetrain sample: daily store-product rows; predict stock-outs. "
                       "First 54 days for training, then four 9-day production batches.",
        "target": "is_stockout", "positive_class": "1", "timestamp": "dt",
        "features": ["store_id", "product_id", "city_id", "management_group_id", "first_category_id", "second_category_id",
                     "third_category_id", "discount", "holiday_flag", "activity_flag"],
        "batches": [
            ("batch_01.csv", "Days 55-63"), ("batch_02.csv", "Days 64-72"),
            ("batch_03.csv", "Days 73-81"), ("batch_04.csv", "Days 82-90"),
        ],
    },
}


def _churn_frame(rng: np.random.Generator, n: int, start: str, end: str, regime: int) -> pd.DataFrame:
    """regime 0: baseline. 1: price rise + competitor. 2: competitor effect persists."""
    dates = pd.to_datetime(rng.integers(pd.Timestamp(start).value // 10**9, pd.Timestamp(end).value // 10**9, n),
                           unit="s").normalize()
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n,
                          p=[0.55, 0.25, 0.20] if regime == 0 else [0.62, 0.22, 0.16])
    tenure = np.clip(rng.gamma(2.0, 14.0, n), 1, 72).round().astype(int)
    charges = np.clip(rng.normal(68, 22, n) * (1.0 if regime == 0 else 1.18), 18, 160).round(2)
    payment = rng.choice(["Electronic check", "Credit card", "Bank transfer", "Mailed check"], n,
                         p=[0.34, 0.24, 0.24, 0.18])
    support = rng.poisson(1.4 if regime == 0 else 1.9, n)
    usage = np.clip(rng.gamma(2.2, 7.0 if regime == 0 else 8.5, n), 0.2, 120).round(1)
    streaming = (rng.random(n) < 0.45).astype(int)
    region = rng.choice(["North", "South", "East", "West"], n, p=[0.3, 0.25, 0.25, 0.2])

    seg = np.isin(region, ["East", "South"]).astype(float)
    if regime == 0:
        logit = (-1.25 + 1.5 * (contract == "Month-to-month") - 0.9 * (contract == "Two year")
                 - 0.04 * tenure + 0.022 * (charges - 68) + 0.38 * support
                 + 0.45 * (payment == "Electronic check") - 0.25 * streaming)
    else:
        # Concept drift. A loyalty discount keeps month-to-month customers, while a
        # competitor's data plan poaches long-tenure, heavy-data customers in the
        # East and South: the people who churn are no longer the ones the old model flags.
        k = 0.6 if regime == 1 else 1.0
        old = (-1.25 + 1.5 * (contract == "Month-to-month") - 0.9 * (contract == "Two year")
               - 0.04 * tenure + 0.022 * (charges - 68) + 0.38 * support
               + 0.45 * (payment == "Electronic check") - 0.25 * streaming)
        new = (-2.3 - 0.8 * (contract == "Month-to-month") + 0.25 * support + 0.012 * (charges - 68)
               + seg * (1.9 + 0.12 * (usage - 15) + 0.04 * tenure))
        logit = (1 - k) * old + k * new
    p = 1 / (1 + np.exp(-logit))
    churned = np.where(rng.random(n) < p, "Yes", "No")
    df = pd.DataFrame({
        "customer_id": [f"C{rng.integers(10**6, 10**7)}" for _ in range(n)],
        "snapshot_date": dates.strftime("%Y-%m-%d"),
        "tenure_months": tenure, "monthly_charges": charges, "contract": contract,
        "payment_method": payment, "support_calls": support, "data_usage_gb": usage,
        "has_streaming": streaming, "region": region, "churned": churned,
    })
    # Realistic messiness: a few missing values.
    for col, rate in (("data_usage_gb", 0.02), ("payment_method", 0.01)):
        df.loc[rng.random(n) < rate, col] = np.nan
    return df.sort_values("snapshot_date").reset_index(drop=True)


def _delivery_frame(rng: np.random.Generator, n: int, start: str, end: str, regime: int) -> pd.DataFrame:
    """regime 0 normal; 1 monsoon (rain shifts inputs); 2 monsoon + new suburb where delays behave differently."""
    dates = pd.to_datetime(rng.integers(pd.Timestamp(start).value // 10**9, pd.Timestamp(end).value // 10**9, n),
                           unit="s").normalize()
    zones = ["Central", "North", "South", "East"] + (["New Suburb"] if regime == 2 else [])
    zp = [0.3, 0.25, 0.25, 0.2] if regime < 2 else [0.24, 0.2, 0.2, 0.16, 0.2]
    zone = rng.choice(zones, n, p=zp)
    weather = rng.choice(["Clear", "Cloudy", "Rain", "Storm"], n,
                         p=[0.6, 0.3, 0.08, 0.02] if regime == 0 else [0.2, 0.3, 0.38, 0.12])
    dist = np.clip(rng.gamma(2.5, 1.6, n) + (zone == "New Suburb") * 3.0, 0.3, 20).round(1)
    items = rng.integers(1, 9, n)
    hour = rng.choice(np.arange(10, 24), n)
    traffic = rng.choice(["Low", "Medium", "High", "Jam"], n, p=[0.3, 0.4, 0.22, 0.08])
    exp = np.clip(rng.gamma(2.0, 9.0, n), 0, 84).round().astype(int)
    peak = np.isin(hour, [13, 14, 20, 21]).astype(float)
    tr = pd.Series(traffic).map({"Low": 0, "Medium": 4, "High": 9, "Jam": 16}).to_numpy()
    wx = pd.Series(weather).map({"Clear": 0, "Cloudy": 1, "Rain": 6, "Storm": 12}).to_numpy()
    minutes = 14 + 3.1 * dist + 0.9 * items + 5 * peak + tr + wx - 0.08 * exp + rng.normal(0, 5.5, n)
    if regime == 2:
        # New suburb: gated communities and no landmarks - long last-mile waits the old model never saw,
        # and inexperienced couriers are hit far harder in the rain.
        minutes += (zone == "New Suburb") * 14 + (weather != "Clear") * np.clip(24 - exp, 0, None) * 0.6
    df = pd.DataFrame({
        "order_id": [f"O{rng.integers(10**7, 10**8)}" for _ in range(n)],
        "order_date": dates.strftime("%Y-%m-%d"), "zone": zone, "distance_km": dist, "items": items,
        "order_hour": hour, "weather": weather, "traffic_level": traffic,
        "courier_experience_months": exp, "delivery_minutes": np.clip(minutes, 8, 140).round(1),
    })
    df.loc[rng.random(n) < 0.015, "traffic_level"] = np.nan
    return df.sort_values("order_date").reset_index(drop=True)


def ensure_samples(root: Path) -> None:
    root = Path(root)
    churn = root / "telecom-churn"
    if not (churn / "training.csv").exists():
        churn.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(2026)
        _churn_frame(rng, 9000, "2025-01-01", "2025-09-01", 0).to_csv(churn / "training.csv", index=False)
        spec = [("batch_01_sep.csv", "2025-09-01", "2025-10-01", 0),
                ("batch_02_oct.csv", "2025-10-01", "2025-11-01", 0),
                ("batch_03_nov.csv", "2025-11-01", "2025-12-01", 1),
                ("batch_04_dec.csv", "2025-12-01", "2026-01-01", 2),
                ("batch_05_jan.csv", "2026-01-01", "2026-02-01", 2),
                ("batch_06_feb_unlabeled.csv", "2026-02-01", "2026-03-01", 2)]
        for name, a, b, regime in spec:
            df = _churn_frame(rng, 2000, a, b, regime)
            if "unlabeled" in name:
                df = df.drop(columns="churned")
            df.to_csv(churn / name, index=False)

    fd = root / "food-delivery-time"
    if not (fd / "training.csv").exists():
        fd.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(45)
        _delivery_frame(rng, 8000, "2026-01-01", "2026-06-01", 0).to_csv(fd / "training.csv", index=False)
        for name, a, b, regime in [("batch_01_jun_w1.csv", "2026-06-01", "2026-06-08", 0),
                                   ("batch_02_jun_w2.csv", "2026-06-08", "2026-06-15", 0),
                                   ("batch_03_jul_w1.csv", "2026-07-01", "2026-07-08", 1),
                                   ("batch_04_jul_w2.csv", "2026-07-08", "2026-07-15", 2),
                                   ("batch_05_jul_w3.csv", "2026-07-15", "2026-07-22", 2)]:
            _delivery_frame(rng, 1500, a, b, regime).to_csv(fd / name, index=False)

    fr = root / "freshretail-stockout"
    if not (fr / "training.csv").exists() and FRESHRETAIL_SOURCE.exists():
        fr.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(FRESHRETAIL_SOURCE)
        days = sorted(df["dt"].unique())
        df[df["dt"].isin(days[:54])].to_csv(fr / "training.csv", index=False)
        for i in range(4):
            chunk = days[54 + 9 * i: 54 + 9 * (i + 1)]
            df[df["dt"].isin(chunk)].to_csv(fr / f"batch_{i + 1:02d}.csv", index=False)


def catalog(root: Path) -> list[dict[str, Any]]:
    out = []
    for key, s in SAMPLES.items():
        folder = Path(root) / key
        if not (folder / "training.csv").exists():
            continue
        files = [{"file": "training.csv", "label": "Historical training data", "rows": _rows(folder / "training.csv")}]
        files += [{"file": f, "label": lbl, "rows": _rows(folder / f)} for f, lbl in s["batches"] if (folder / f).exists()]
        out.append({"key": key, **{k: s[k] for k in ("title", "description", "target", "positive_class",
                                                       "timestamp", "features")},
                    "target_rule": s.get("target_rule"), "files": files})
    return out


def _rows(path: Path) -> int:
    with open(path, "rb") as fh:
        return max(0, sum(1 for _ in fh) - 1)
