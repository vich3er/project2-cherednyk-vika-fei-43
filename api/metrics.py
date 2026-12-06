"""Metrics and the naive baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def compute_metrics(actual_sales: np.ndarray, pred_sales: np.ndarray) -> dict[str, float]:
    """Metrics on open days. RMSE on logSales (the notebook's metric) + MAE, RMSE, WAPE, R2 on the Sales scale."""
    a = np.asarray(actual_sales, dtype=float)
    p = np.asarray(pred_sales, dtype=float)
    if len(a) == 0:
        return {"n_rows": 0, "rmse_log": None, "mae": None, "rmse": None, "wape": None, "r2": None}
    denom = np.abs(a).sum()
    return {
        "n_rows": int(len(a)),
        "rmse_log": float(root_mean_squared_error(np.log1p(a), np.log1p(np.clip(p, 0, None)))),
        "mae": float(mean_absolute_error(a, p)),
        "rmse": float(root_mean_squared_error(a, p)),
        "wape": float(np.abs(a - p).sum() / denom) if denom > 0 else None,
        "r2": float(r2_score(a, p)) if len(a) > 1 else None,
    }


class WeekdayBaseline:
    """Naive reference: mean training-period sales of the store on that weekday (open days only)."""

    def __init__(self, train_df: pd.DataFrame):
        d = train_df[train_df["Open"] == 1]
        wd = d["Date"].dt.dayofweek
        self.by_store_weekday = d.groupby(["Store", wd])["Sales"].mean()
        self.by_store = d.groupby("Store")["Sales"].mean()
        self.overall = float(d["Sales"].mean())

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        wd = df["Date"].dt.dayofweek
        idx = pd.MultiIndex.from_arrays([df["Store"], wd])
        pred = pd.Series(self.by_store_weekday.reindex(idx).to_numpy(), index=df.index)
        pred = pred.fillna(df["Store"].map(self.by_store)).fillna(self.overall)  # store-weekday not seen -> store mean
        return pred.to_numpy()
