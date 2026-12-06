"""Feature building and the scikit-learn preprocessing pipeline.

Leakage rules implemented here:
* `Customers` is never a feature (only known after the day ends).
* `logMonthSales` is computed from the TRAINING period only and reused unchanged at inference.
* Closed days are removed before training / evaluation (`open_days_only`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["Promo", "SchoolHoliday", "logMonthSales", "CompetitionDistance"]
CATEGORICAL_FEATURES = ["Store", "StateHoliday", "StoreType", "Assortment", "weekday", "monthday", "month"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "logSales"
FORBIDDEN_FEATURES = {"Customers", "Sales", "logSales"}  # target / leakage


def validate_features(features: list[str] | None) -> list[str]:
    """Return a clean, ordered feature list (default: all). Raises ValueError for bad input."""
    if not features:
        return list(ALL_FEATURES)
    unknown = [f for f in features if f not in ALL_FEATURES]
    if unknown:
        raise ValueError(f"Unknown features {unknown}. Allowed: {ALL_FEATURES}")
    return [f for f in ALL_FEATURES if f in set(features)]  # canonical order, no duplicates


# --------------------------------------------------------------------------- store statistics
@dataclass
class StoreStats:
    """Per-store `logMonthSales`: log(1 + mean monthly total sales), from the training period only."""

    log_month_sales: pd.Series  # index = Store

    @classmethod
    def fit(cls, train_df: pd.DataFrame) -> "StoreStats":
        month = train_df["Date"].dt.to_period("M")
        monthly_total = train_df.groupby(["Store", month])["Sales"].sum()
        mean_monthly = monthly_total.groupby(level="Store").mean()
        return cls(np.log1p(mean_monthly).rename("logMonthSales"))

    def to_dict(self) -> dict[str, float]:
        return {str(k): float(v) for k, v in self.log_month_sales.items()}

    @classmethod
    def from_dict(cls, d: dict[str, float]) -> "StoreStats":
        return cls(pd.Series({int(k): v for k, v in d.items()}, name="logMonthSales"))


# --------------------------------------------------------------------------- feature frame
def build_features(df: pd.DataFrame, stats: StoreStats) -> pd.DataFrame:
    """Add calendar features and `logMonthSales`. Needs Store, Date, Promo, SchoolHoliday, StateHoliday,
    StoreType, Assortment, CompetitionDistance. Returns a new frame with ALL_FEATURES columns
    (plus Store/Date/Open/Sales columns that were already present)."""
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out["weekday"] = out["Date"].dt.dayofweek          # 0 = Monday
    out["monthday"] = out["Date"].dt.day
    out["month"] = out["Date"].dt.month
    out["StateHoliday"] = out["StateHoliday"].astype(str)
    out["logMonthSales"] = out["Store"].map(stats.log_month_sales)
    missing = out.loc[out["logMonthSales"].isna(), "Store"].unique()
    if len(missing):
        raise ValueError(f"Unknown store(s) {sorted(int(s) for s in missing)}: not in the training data.")
    return out


def open_days_only(df: pd.DataFrame) -> pd.DataFrame:
    """Closed days are a trivial rule (Sales == 0): they are not used for training or metrics."""
    return df[df["Open"] == 1].reset_index(drop=True)


def select_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Raw (not yet encoded) feature columns. Categorical columns become strings so that the
    one-hot encoder sees consistent types in training and at inference."""
    X = df[features].copy()
    for c in features:
        if c in CATEGORICAL_FEATURES:
            X[c] = X[c].astype(str)
    return X


# --------------------------------------------------------------------------- preprocessing
def build_preprocessor(features: list[str], standardize: bool = False) -> Pipeline:
    """ColumnTransformer (imputers + OneHotEncoder(handle_unknown='ignore')), optionally followed by a
    StandardScaler (used for the MLP). Output is always a dense matrix."""
    num = [f for f in NUMERIC_FEATURES if f in features]
    cat = [f for f in CATEGORICAL_FEATURES if f in features]
    parts = []
    if num:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), num))
    if cat:
        parts.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat))
    ct = ColumnTransformer(parts, sparse_threshold=0.0)
    steps = [("columns", ct)]
    if standardize:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def aggregate_importance(names: list[str], values: np.ndarray, features: list[str]) -> dict[str, float]:
    """Sum importances of one-hot columns back to the original feature (names look like `cat__Store_12`)."""
    agg = {f: 0.0 for f in features}
    for name, val in zip(names, values):
        for f in features:
            if name == f"num__{f}" or name.startswith(f"cat__{f}_"):
                agg[f] += float(val)
                break
    total = sum(agg.values()) or 1.0
    return {k: v / total for k, v in sorted(agg.items(), key=lambda kv: -kv[1])}
