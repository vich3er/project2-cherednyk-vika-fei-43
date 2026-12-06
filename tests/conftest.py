"""Fast fixtures: a small synthetic dataset with the same schema as the real prepared files."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.data import load_data  # noqa: E402
from api.main import app  # noqa: E402
from api.service import ModelService  # noqa: E402

TINY = {
    "random_forest": {"n_estimators": 5, "max_depth": 6, "min_samples_leaf": 5},
    "lightgbm": {"n_estimators": 30, "learning_rate": 0.2, "num_leaves": 8, "max_depth": 4},
    "mlp": {"hidden_layers": [8], "epochs": 2, "batch_size": 256},
}


def make_frame(stores=(1, 2, 3, 4, 5)) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for s in stores:
        dates = pd.date_range("2013-01-01", "2015-07-31")
        d = pd.DataFrame({"Store": s, "Date": dates})
        d["DayOfWeek"] = d["Date"].dt.dayofweek + 1
        d["Open"] = (d["Date"].dt.dayofweek != 6).astype(int)
        d["Promo"] = ((d["Date"].dt.dayofweek < 5) & (d["Date"].dt.isocalendar().week % 2 == 0)).astype(int)
        d["StateHoliday"] = np.where(d["Date"].dt.strftime("%m-%d") == "12-25", "a", "0")
        d.loc[d["StateHoliday"] == "a", "Open"] = 0
        d["SchoolHoliday"] = (d["Date"].dt.month.isin([7, 8])).astype(int)
        base = 3000 + 700 * s
        sales = base * (1 + 0.3 * d["Promo"]) * (1 + 0.05 * d["Date"].dt.dayofweek) * rng.normal(1, 0.05, len(d))
        d["Sales"] = np.where(d["Open"] == 1, sales.round(), 0)
        d["Customers"] = (d["Sales"] / 9).round()
        d["StoreType"] = "a" if s % 2 else "b"
        d["Assortment"] = "a" if s < 3 else "c"
        d["CompetitionDistance"] = 500.0 * s
        d["Year"] = d["Date"].dt.year
        d["logSales"] = np.log1p(d["Sales"])
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("data")
    df = make_frame()
    df[df["Date"] <= "2014-12-31"].to_csv(p / "rossm_train_df.csv", index=False)
    df[df["Date"] > "2014-12-31"].to_csv(p / "rossm_test_df.csv", index=False)
    return p


@pytest.fixture(scope="session")
def bundle(data_dir):
    return load_data(data_dir)


@pytest.fixture()
def service(bundle, tmp_path) -> ModelService:
    return ModelService(bundle, tmp_path / "models")


@pytest.fixture()
def client(service):
    app.state.service = service
    with TestClient(app) as c:
        yield c
    app.state.service = None
