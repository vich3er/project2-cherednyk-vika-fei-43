"""CSV loading for the EDA charts (the only data access the frontend has; it needs no ML code)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from streamlit_app.settings import DATA_DIR


@st.cache_data(show_spinner="Loading data…")
def load_all() -> pd.DataFrame:
    """Train + 2015 file in one frame (full period). StateHoliday is read as string."""
    frames = []
    for fname in ("rossm_train_df.csv", "rossm_test_df.csv"):
        path = DATA_DIR / fname
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python scripts/prepare_data.py --raw-dir <folder>` "
                                    "or set DATA_DIR.")
        frames.append(pd.read_csv(path, dtype={"StateHoliday": str}, parse_dates=["Date"]))
    df = pd.concat(frames, ignore_index=True)
    df["StateHoliday"] = df["StateHoliday"].astype(str)
    if "logSales" not in df:
        df["logSales"] = np.log1p(df["Sales"])
    df["weekday"] = df["Date"].dt.day_name()
    df["month"] = df["Date"].dt.month
    return df
