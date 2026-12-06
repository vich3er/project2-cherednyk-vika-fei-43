"""Loading the prepared CSV files and splitting them by time."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from api import config

log = logging.getLogger(__name__)

STORE_ATTRS = ["StoreType", "Assortment", "CompetitionDistance"]


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}. Run `python scripts/prepare_data.py --raw-dir <folder with train.csv>` "
            f"or set DATA_DIR to a folder containing {config.TRAIN_FILE} and {config.TEST_FILE}."
        )
    # StateHoliday mixes '0' with letters -> always read as string
    df = pd.read_csv(path, dtype={"StateHoliday": str}, parse_dates=["Date"])
    df["StateHoliday"] = df["StateHoliday"].astype(str)
    # make sure derived columns exist even if the file does not contain them
    if "logSales" not in df:
        df["logSales"] = np.log1p(df["Sales"])
    if "Year" not in df:
        df["Year"] = df["Date"].dt.year
    return df


@dataclass
class DataBundle:
    """All data the service needs. Frames contain closed days too; filtering happens later."""

    train: pd.DataFrame        # 2013-01-01 .. 2014-12-31
    validation: pd.DataFrame   # 2015-01-01 .. 2015-03-31
    test: pd.DataFrame         # 2015-04-01 .. 2015-07-31
    all_days: pd.DataFrame     # concatenation, used for calendar look-ups
    store_attrs: pd.DataFrame  # one row per store: StoreType, Assortment, CompetitionDistance

    @property
    def stores(self) -> list[int]:
        return sorted(int(s) for s in self.store_attrs.index)


def load_data(data_dir: Path | None = None) -> DataBundle:
    data_dir = Path(data_dir) if data_dir else config.DATA_DIR
    train = _read(data_dir / config.TRAIN_FILE).sort_values(["Store", "Date"]).reset_index(drop=True)
    test_file = _read(data_dir / config.TEST_FILE).sort_values(["Store", "Date"]).reset_index(drop=True)

    cut = pd.Timestamp(config.VALIDATION_END)
    validation = test_file[test_file["Date"] < cut].reset_index(drop=True)
    test = test_file[test_file["Date"] >= cut].reset_index(drop=True)
    if train["Date"].max() >= test_file["Date"].min():
        raise ValueError("Train and test files overlap in time; the split must be by date.")

    all_days = pd.concat([train, test_file], ignore_index=True)
    store_attrs = all_days.groupby("Store")[STORE_ATTRS].first()
    log.info("Loaded data: train=%s validation=%s test=%s stores=%d",
             train.shape, validation.shape, test.shape, len(store_attrs))
    return DataBundle(train, validation, test, all_days, store_attrs)
