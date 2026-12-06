"""Small Streamlit helpers shared by all pages."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from streamlit_app import api_client
from streamlit_app.api_client import ApiError, ServiceUnavailable

METRIC_LABELS = {"rmse_log": "RMSE (logSales)", "mae": "MAE", "rmse": "RMSE", "wape": "WAPE", "r2": "R²"}
SPLITS = ["train", "validation", "test"]


def connect() -> dict:
    """Check the service; show a readable error and stop the page when it is unreachable."""
    try:
        h = api_client.health()
    except ServiceUnavailable as e:
        st.error(str(e))
        st.stop()
    st.sidebar.success(f"ML service OK · {len(h['models'])} trained model(s)")
    st.sidebar.caption(f"API: {api_client.API_URL}")
    return h


@st.cache_data(ttl=300, show_spinner=False)
def data_info() -> dict:
    return api_client.data_info()


def show_api_error(e: ApiError) -> None:
    st.error(f"The service rejected the request (HTTP {e.status}): {e.message}" if e.status else str(e))


def metrics_frame(meta: dict) -> pd.DataFrame:
    """Rows: (source, split); columns: metrics. Baseline is the store x weekday mean."""
    rows = []
    for source, key in ((meta["label"], "model"), ("Baseline (store × weekday mean)", "baseline")):
        for split in SPLITS:
            m = meta["metrics"][key][split]
            rows.append({"Source": source, "Split": split, "Open-day rows": m["n_rows"],
                         **{label: m[k] for k, label in METRIC_LABELS.items()}})
    return pd.DataFrame(rows)


def format_metrics(df: pd.DataFrame):
    fmt = {"RMSE (logSales)": "{:.4f}", "MAE": "{:,.0f}", "RMSE": "{:,.0f}", "WAPE": "{:.1%}", "R²": "{:.3f}"}
    return df.style.format({k: v for k, v in fmt.items() if k in df.columns})
