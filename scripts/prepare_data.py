"""Build the two prepared CSV files used by the whole pipeline from the raw Kaggle files.

Usage (from the project root):
    python scripts/prepare_data.py --raw-dir /path/to/folder/with/train.csv_and_store.csv

Output (in DATA_DIR, default ./data):
    rossm_train_df.csv  - 100 stores, 2013-01-01 .. 2014-12-31
    rossm_test_df.csv   - same stores, 2015-01-01 .. 2015-07-31

Why this script exists: the course notebooks' prepared files were not available, so we rebuild
files with the same structure (100 stores, one row per store per day, no gaps) from the raw
Rossmann `train.csv` + `store.csv`. Kaggle's own `test.csv` has no `Sales` column
(it covers Aug-Sep 2015), so it cannot be used to evaluate a model and is not needed here.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

N_STORES = 100
SEED = 42
TRAIN_END = "2014-12-31"


def prepare(raw_dir: Path, out_dir: Path) -> None:
    train = pd.read_csv(raw_dir / "train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
    store = pd.read_csv(raw_dir / "store.csv")

    # keep only stores that have a row for every single day (no gaps)
    n_days = train["Date"].nunique()
    days_per_store = train.groupby("Store")["Date"].nunique()
    complete = days_per_store[days_per_store == n_days].index
    # ... and a known competition distance, so the demo data has no missing values
    complete = store[store["Store"].isin(complete) & store["CompetitionDistance"].notna()]["Store"].to_numpy()
    rng = np.random.default_rng(SEED)
    chosen = np.sort(rng.choice(complete, size=N_STORES, replace=False))

    df = train[train["Store"].isin(chosen)].merge(
        store[["Store", "StoreType", "Assortment", "CompetitionDistance"]], on="Store", how="left"
    )
    df["Year"] = df["Date"].dt.year
    df["logSales"] = np.log1p(df["Sales"])
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)
    cols = ["Store", "Date", "DayOfWeek", "Sales", "Customers", "Open", "Promo", "StateHoliday",
            "SchoolHoliday", "StoreType", "Assortment", "CompetitionDistance", "Year", "logSales"]
    df = df[cols]

    out_dir.mkdir(parents=True, exist_ok=True)
    tr = df[df["Date"] <= TRAIN_END]
    te = df[df["Date"] > TRAIN_END]
    tr.to_csv(out_dir / "rossm_train_df.csv", index=False)
    te.to_csv(out_dir / "rossm_test_df.csv", index=False)
    print(f"stores={len(chosen)}  train={tr.shape} ({tr.Date.min().date()}..{tr.Date.max().date()})  "
          f"test={te.shape} ({te.Date.min().date()}..{te.Date.max().date()})")


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", required=True, type=Path, help="folder containing train.csv and store.csv")
    ap.add_argument("--out-dir", type=Path, default=Path(os.getenv("DATA_DIR", here / "data")))
    a = ap.parse_args()
    prepare(a.raw_dir, a.out_dir)
