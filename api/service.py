"""Service layer: training, persistence and inference. No FastAPI code in here."""
from __future__ import annotations

import datetime as dt
import itertools
import json
import logging
import multiprocessing
import os
import re
import shutil
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from api import config
from api.data import DataBundle
from api.features import (ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, StoreStats, build_features,
                          open_days_only, validate_features)
from api.metrics import WeekdayBaseline, compute_metrics
from api.models import FORECASTERS, MODEL_LABELS, PARAM_SPECS, Forecaster, validate_params

log = logging.getLogger(__name__)
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


class ModelNotFoundError(Exception):
    """-> HTTP 404"""


class NoTrainedModelError(Exception):
    """-> HTTP 409"""


class TrainingBusyError(Exception):
    """-> HTTP 409"""


class InvalidInputError(ValueError):
    """-> HTTP 422"""


@dataclass
class LoadedModel:
    forecaster: Forecaster
    stats: StoreStats
    meta: dict
    evaluation: pd.DataFrame  # split, Store, Date, actual, predicted (open days of validation + test)


def _period(df: pd.DataFrame) -> list[str]:
    return [str(df["Date"].min().date()), str(df["Date"].max().date())]


class ModelService:
    def __init__(self, data: DataBundle, models_dir: Path | None = None, data_dir: Path | None = None,
                 subprocess_training: bool = False):
        """subprocess_training=True runs every training in a short-lived child process, so the web server stays
        responsive (/health) and TensorFlow's memory is released afterwards. Tests use the in-process path."""
        self.data = data
        self.data_dir = Path(data_dir) if data_dir else config.DATA_DIR
        self.subprocess_training = subprocess_training
        self.models_dir = Path(models_dir) if models_dir else config.MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.models: dict[str, LoadedModel] = {}
        self._lock = threading.Lock()          # protects self.models
        self._train_lock = threading.Lock()    # one training at a time
        self.training: dict[str, Any] | None = None
        self.baseline = WeekdayBaseline(data.train)

    # ------------------------------------------------------------------ persistence
    def load_saved_models(self) -> None:
        for d in sorted(p for p in self.models_dir.iterdir() if p.is_dir()):
            try:
                self.models[d.name] = self._load_dir(d)
                log.info("Loaded model '%s'", d.name)
            except Exception:  # a broken folder must not stop the service
                log.exception("Could not load model folder %s - skipping", d)

    def _load_dir(self, d: Path) -> LoadedModel:
        meta = json.loads((d / "meta.json").read_text())
        forecaster = FORECASTERS[meta["model_type"]].load(d)
        stats = StoreStats.from_dict(json.loads((d / "store_stats.json").read_text()))
        evaluation = pd.read_csv(d / "evaluation.csv.gz", parse_dates=["Date"])
        return LoadedModel(forecaster, stats, meta, evaluation)

    def _save_dir(self, name: str, lm: LoadedModel) -> None:
        d = self.models_dir / name
        tmp = self.models_dir / f".{name}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        lm.forecaster.save(tmp)
        (tmp / "store_stats.json").write_text(json.dumps(lm.stats.to_dict()))
        (tmp / "meta.json").write_text(json.dumps(lm.meta))
        lm.evaluation.to_csv(tmp / "evaluation.csv.gz", index=False)
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)  # directory swap, so a crash never leaves a half-written model

    # ------------------------------------------------------------------ registry
    def info(self) -> dict:
        d = self.data
        return {
            "stores": d.stores,
            "n_rows": {"train": len(d.train), "validation": len(d.validation), "test": len(d.test)},
            "periods": {"train": _period(d.train), "validation": _period(d.validation), "test": _period(d.test)},
            "features": {"numerical": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
            "default_features": ALL_FEATURES,
            "state_holiday_values": ["0", "a", "b", "c"],
            "model_types": MODEL_LABELS,
            "tunable_parameters": PARAM_SPECS,
            "notes": ["Target is logSales; forecasts are reported on the Sales scale (expm1).",
                      "Models train on open days only; closed days are forecast as 0.",
                      "Customers is never used as a feature (leakage).",
                      "logMonthSales is computed from the training period only."],
        }

    def health(self) -> dict:
        return {"status": "ok", "models": sorted(self.models), "training": self.training}

    def list_models(self) -> list[dict]:
        return [m.meta for m in sorted(self.models.values(), key=lambda m: m.meta["created_at"])]

    def get(self, name: str) -> LoadedModel:
        if not self.models:
            raise NoTrainedModelError("No trained model yet. Train one first (POST /train).")
        if name not in self.models:
            raise ModelNotFoundError(f"Unknown model '{name}'. Available: {sorted(self.models)}")
        return self.models[name]

    def delete(self, name: str) -> None:
        with self._lock:
            if name not in self.models:
                raise ModelNotFoundError(f"Unknown model '{name}'. Available: {sorted(self.models)}")
            del self.models[name]
        shutil.rmtree(self.models_dir / name, ignore_errors=True)

    def evaluation(self, name: str) -> dict:
        ev = self.get(name).evaluation
        out: dict[str, Any] = {"name": name}
        for split in ("validation", "test"):
            s = ev[ev["split"] == split]
            out[split] = {"store": s["Store"].astype(int).tolist(), "date": s["Date"].dt.strftime("%Y-%m-%d").tolist(),
                          "actual": s["actual"].round(2).tolist(), "predicted": s["predicted"].round(2).tolist()}
        return out

    # ------------------------------------------------------------------ training
    def train(self, model_type: str, features: list[str] | None, params: dict | None, name: str | None) -> dict:
        try:
            features = validate_features(features)
            params = validate_params(model_type, params)
        except ValueError as e:
            raise InvalidInputError(str(e)) from e
        name = name or model_type
        if not NAME_RE.match(name):
            raise InvalidInputError("Model name may only contain letters, digits, '_' and '-' (max 40 characters).")
        if not self._train_lock.acquire(blocking=False):
            raise TrainingBusyError("Another training run is in progress. Try again when it has finished.")
        try:
            self.training = {"name": name, "model_type": model_type, "started_at": dt.datetime.now().isoformat(timespec="seconds")}
            if not self.subprocess_training:
                return self._train(model_type, features, params, name, register=True)
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
                meta = pool.submit(_train_worker, str(self.data_dir), str(self.models_dir),
                                   model_type, features, params, name).result()
            lm = self._load_dir(self.models_dir / name)  # the child saved everything to disk
            with self._lock:
                self.models[name] = lm
            return meta
        finally:
            self.training = None
            self._train_lock.release()

    def _train(self, model_type: str, features: list[str], params: dict, name: str, register: bool) -> dict:
        t0 = time.perf_counter()
        d = self.data
        log.info("Training %s as '%s' with %d features", model_type, name, len(features))
        stats = StoreStats.fit(d.train)  # training period only -> no leakage of 2015 sales

        frames = {"train": d.train, "validation": d.validation, "test": d.test}
        opened = {k: build_features(open_days_only(v), stats) for k, v in frames.items()}
        y = {k: v["logSales"].to_numpy() for k, v in opened.items()}

        forecaster = FORECASTERS[model_type](features, params, config.SEED)
        forecaster.fit(opened["train"], y["train"], opened["validation"], y["validation"])
        train_seconds = time.perf_counter() - t0

        metrics: dict[str, dict] = {"model": {}, "baseline": {}}
        eval_parts = []
        for split, df in opened.items():
            pred = np.clip(np.expm1(forecaster.predict(df)), 0, None)
            actual = df["Sales"].to_numpy()
            metrics["model"][split] = compute_metrics(actual, pred)
            metrics["baseline"][split] = compute_metrics(actual, self.baseline.predict(df))
            if split != "train":
                eval_parts.append(pd.DataFrame({"split": split, "Store": df["Store"], "Date": df["Date"],
                                                "actual": actual, "predicted": pred}))
        meta = {
            "name": name, "model_type": model_type, "label": MODEL_LABELS[model_type], "features": features,
            "params": params, "seed": config.SEED, "created_at": dt.datetime.now().isoformat(timespec="seconds"),
            "train_seconds": round(train_seconds, 2),
            "n_rows": {k: int(len(v)) for k, v in opened.items()},
            "periods": {"train": _period(d.train), "validation": _period(d.validation), "test": _period(d.test)},
            "metrics": metrics, "learning_curve": forecaster.learning_curve,
            "feature_importance": forecaster.feature_importance(), "best_iteration": forecaster.best_iteration,
        }
        lm = LoadedModel(forecaster, stats, meta, pd.concat(eval_parts, ignore_index=True))
        self._save_dir(name, lm)
        if register:
            with self._lock:
                self.models[name] = lm
        log.info("Trained '%s' in %.1fs, test WAPE=%.3f", name, train_seconds, metrics["model"]["test"]["wape"])
        return meta

    # ------------------------------------------------------------------ inference
    def _predict_frame(self, lm: LoadedModel, rows: pd.DataFrame) -> np.ndarray:
        """rows needs Store, Date, Open, Promo, SchoolHoliday, StateHoliday. Closed days -> 0."""
        unknown = sorted(set(rows["Store"]) - set(self.data.store_attrs.index))
        if unknown:
            raise InvalidInputError(f"Unknown store(s) {unknown}. Valid stores: see GET /data/info.")
        df = rows.merge(self.data.store_attrs.reset_index(), on="Store", how="left")
        try:
            df = build_features(df, lm.stats)
        except ValueError as e:
            raise InvalidInputError(str(e)) from e
        out = np.zeros(len(df))
        is_open = (df["Open"] == 1).to_numpy()
        if is_open.any():
            out[is_open] = np.clip(np.expm1(lm.forecaster.predict(df[is_open])), 0, None)
        return out

    def predict(self, name: str, items: list[dict]) -> list[dict]:
        lm = self.get(name)
        if len(items) > config.MAX_BATCH_ROWS:
            raise InvalidInputError(f"Too many rows ({len(items)}); the limit is {config.MAX_BATCH_ROWS}.")
        rows = pd.DataFrame([{"Store": i["store"], "Date": pd.Timestamp(i["date"]), "Open": i["open"],
                              "Promo": i["promo"], "SchoolHoliday": i["school_holiday"],
                              "StateHoliday": i["state_holiday"]} for i in items])
        pred = self._predict_frame(lm, rows)
        return [{"store": int(s), "date": d.date(), "open": int(o), "predicted_sales": round(float(p), 2)}
                for s, d, o, p in zip(rows["Store"], rows["Date"], rows["Open"], pred)]

    def forecast(self, name: str, stores: list[int], start: dt.date, end: dt.date, scenario: dict | None) -> dict:
        lm = self.get(name)
        if end < start:
            raise InvalidInputError("end_date must not be before start_date.")
        n_days = (end - start).days + 1
        if n_days > config.MAX_FORECAST_DAYS:
            raise InvalidInputError(f"Date range too long ({n_days} days); the limit is {config.MAX_FORECAST_DAYS}.")
        stores = sorted(set(stores))
        unknown = sorted(set(stores) - set(self.data.stores))
        if unknown:
            raise InvalidInputError(f"Unknown store(s) {unknown}. Valid stores: see GET /data/info.")

        dates = pd.date_range(start, end, freq="D")
        grid = pd.DataFrame(list(itertools.product(stores, dates)), columns=["Store", "Date"])
        cal = self.data.all_days[["Store", "Date", "Open", "Promo", "SchoolHoliday", "StateHoliday", "Sales"]]
        grid = grid.merge(cal.rename(columns={"Sales": "actual"}), on=["Store", "Date"], how="left")
        has_data = grid["Open"].notna()

        if scenario is None:  # ---- holdout: real calendar of the data
            if not has_data.all():
                last = self.data.all_days["Date"].max().date()
                raise InvalidInputError(
                    f"No calendar data for some requested dates (data ends {last}). For future dates "
                    "send a `scenario` with Promo / SchoolHoliday / StateHoliday / Open values.")
            mode = "holdout"
        else:               # ---- scenario: user supplied calendar values
            mode = "scenario"
            grid = self._apply_scenario(grid, has_data, scenario)
        for c in ("Open", "Promo", "SchoolHoliday"):
            grid[c] = grid[c].astype(int)

        grid["predicted"] = self._predict_frame(lm, grid)
        forecasts = [{
            "store": int(r.Store), "date": r.Date.date(), "open": int(r.Open), "promo": int(r.Promo),
            "school_holiday": int(r.SchoolHoliday), "state_holiday": str(r.StateHoliday),
            "predicted_sales": round(float(r.predicted), 2),
            "actual_sales": None if pd.isna(r.actual) else float(r.actual)} for r in grid.itertuples()]

        result: dict[str, Any] = {"model": name, "mode": mode, "forecasts": forecasts,
                                  "metrics_by_store": None, "metrics_total": None, "note": None}
        if mode == "holdout":
            ev = grid[(grid["Open"] == 1) & grid["actual"].notna()]
            if len(ev):
                result["metrics_by_store"] = {str(s): compute_metrics(g["actual"], g["predicted"])
                                              for s, g in ev.groupby("Store")}
                daily = ev.groupby("Date")[["actual", "predicted"]].sum()
                result["metrics_total"] = compute_metrics(daily["actual"], daily["predicted"])
                result["note"] = "Metrics use open days only; `metrics_total` compares daily totals over the selected stores."
        else:
            result["note"] = "Scenario forecast: metrics are not computed because the calendar values were changed."
        return result

    @staticmethod
    def _apply_scenario(grid: pd.DataFrame, has_data: pd.Series, sc: dict) -> pd.DataFrame:
        g = grid.copy()
        defaults = {"Promo": 0, "SchoolHoliday": 0, "StateHoliday": "0"}
        g["Open"] = g["Open"].where(has_data, (g["Date"].dt.dayofweek != 6).astype(int))  # Sundays closed by default
        for col, val in defaults.items():
            g[col] = g[col].where(has_data, val)
        range_values = {"Promo": sc.get("promo"), "SchoolHoliday": sc.get("school_holiday"),
                        "StateHoliday": sc.get("state_holiday"), "Open": sc.get("open")}
        for col, val in range_values.items():
            if val is not None:
                g[col] = val
        for ov in sc.get("overrides", []):
            mask = g["Date"] == pd.Timestamp(ov["date"])
            for col, key in (("Promo", "promo"), ("SchoolHoliday", "school_holiday"),
                             ("StateHoliday", "state_holiday"), ("Open", "open")):
                if ov.get(key) is not None:
                    g.loc[mask, col] = ov[key]
        g["StateHoliday"] = g["StateHoliday"].astype(str)
        return g


def _train_worker(data_dir: str, models_dir: str, model_type: str, features: list[str], params: dict, name: str) -> dict:
    """Runs in the child process: load data, train, save to disk, return the metadata dict."""
    try:
        os.nice(10)  # lower priority than the web server
    except (AttributeError, OSError):
        pass
    from api.data import load_data
    svc = ModelService(load_data(Path(data_dir)), Path(models_dir), data_dir=Path(data_dir))
    return svc._train(model_type, features, params, name, register=False)
