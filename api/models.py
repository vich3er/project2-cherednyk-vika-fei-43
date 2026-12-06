"""The three forecasters behind one interface: fit / predict / save / load.

Every forecaster
* owns its preprocessing pipeline (fitted on training data only, saved with the model),
* predicts `logSales` (callers apply expm1),
* can optionally report feature importance and a learning curve.
"""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from api import config
from api.features import aggregate_importance, build_preprocessor, select_matrix

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- parameter specs
def _p(name: str, kind: str, default: Any, label: str, lo: Any = None, hi: Any = None, help: str = "") -> dict:
    return {"name": name, "type": kind, "default": default, "label": label, "min": lo, "max": hi, "help": help}


PARAM_SPECS: dict[str, list[dict]] = {
    "random_forest": [
        _p("n_estimators", "int", 100, "Number of trees", 5, 500),
        _p("max_depth", "int", 20, "Max depth", 2, 60, "Limits tree depth (also keeps training fast)."),
        _p("min_samples_leaf", "int", 3, "Min samples per leaf", 1, 100),
    ],
    "lightgbm": [
        _p("n_estimators", "int", 1000, "Max boosting rounds", 10, 5000, "Early stopping on the validation set."),
        _p("learning_rate", "float", 0.1, "Learning rate", 0.005, 1.0),
        _p("num_leaves", "int", 100, "Num leaves", 4, 512),
        _p("max_depth", "int", 5, "Max depth", 1, 30),
        _p("colsample_bytree", "float", 0.7, "Column sample per tree", 0.1, 1.0),
    ],
    "mlp": [
        _p("hidden_layers", "int_list", [512, 256], "Hidden layer sizes", 1, 4096, "Comma-separated, e.g. 512,256"),
        _p("dropout", "float", 0.1, "Dropout", 0.0, 0.9),
        _p("learning_rate", "float", 1e-4, "Learning rate", 1e-6, 0.1),
        _p("epochs", "int", 20, "Epochs", 1, 300),
        _p("batch_size", "int", 512, "Batch size", 16, 8192),
    ],
}
MODEL_LABELS = {"random_forest": "Random Forest", "lightgbm": "LightGBM", "mlp": "Keras MLP"}


def validate_params(model_type: str, params: dict | None) -> dict:
    """Fill defaults, coerce types, check ranges. Raises ValueError with a readable message."""
    if model_type not in PARAM_SPECS:
        raise ValueError(f"Unknown model_type '{model_type}'. Choose one of {list(PARAM_SPECS)}.")
    params = dict(params or {})
    specs = {s["name"]: s for s in PARAM_SPECS[model_type]}
    unknown = set(params) - set(specs)
    if unknown:
        raise ValueError(f"Unknown parameter(s) for {model_type}: {sorted(unknown)}. Allowed: {sorted(specs)}")
    clean: dict[str, Any] = {}
    for name, spec in specs.items():
        value = params.get(name, spec["default"])
        try:
            if spec["type"] == "int":
                value = int(value)
            elif spec["type"] == "float":
                value = float(value)
            else:  # int_list
                if isinstance(value, str):
                    value = [v for v in value.replace(" ", "").split(",") if v]
                value = [int(v) for v in value]
                if not value:
                    raise ValueError("needs at least one layer")
        except (TypeError, ValueError) as e:
            raise ValueError(f"Parameter '{name}' has an invalid value {params.get(name)!r}: {e}") from e
        values = value if isinstance(value, list) else [value]
        for v in values:
            if (spec["min"] is not None and v < spec["min"]) or (spec["max"] is not None and v > spec["max"]):
                raise ValueError(f"Parameter '{name}' must be between {spec['min']} and {spec['max']} (got {v}).")
        clean[name] = value
    return clean


# --------------------------------------------------------------------------- base class
class Forecaster(ABC):
    model_type: str = ""
    standardize_inputs = False

    def __init__(self, features: list[str], params: dict, seed: int = config.SEED):
        self.features = features
        self.params = params
        self.seed = seed
        self.preprocessor = build_preprocessor(features, standardize=self.standardize_inputs)
        self.learning_curve: dict | None = None
        self.best_iteration: int | None = None

    # -- helpers
    def _transform(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        X = select_matrix(X, self.features)
        Z = self.preprocessor.fit_transform(X) if fit else self.preprocessor.transform(X)
        return np.asarray(Z, dtype=np.float32)

    @property
    def encoded_names(self) -> list[str]:
        return list(self.preprocessor.get_feature_names_out())

    # -- interface
    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray) -> "Forecaster": ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted logSales."""

    @abstractmethod
    def save(self, directory: Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> "Forecaster": ...

    def feature_importance(self) -> dict[str, float] | None:
        return None

    # -- shared saving of the small stuff
    def _save_common(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.preprocessor, directory / "preprocessor.joblib")
        (directory / "forecaster.json").write_text(json.dumps({
            "model_type": self.model_type, "features": self.features, "params": self.params, "seed": self.seed,
            "learning_curve": self.learning_curve, "best_iteration": self.best_iteration,
        }))

    @staticmethod
    def _load_common(directory: Path) -> dict:
        info = json.loads((directory / "forecaster.json").read_text())
        info["preprocessor"] = joblib.load(directory / "preprocessor.joblib")
        return info

    def _restore(self, info: dict) -> None:
        self.preprocessor = info["preprocessor"]
        self.learning_curve = info["learning_curve"]
        self.best_iteration = info["best_iteration"]


# --------------------------------------------------------------------------- Random Forest
class RandomForestForecaster(Forecaster):
    model_type = "random_forest"

    def fit(self, X_train, y_train, X_val, y_val):
        from sklearn.ensemble import RandomForestRegressor
        Z = self._transform(X_train, fit=True)
        self.model = RandomForestRegressor(
            n_estimators=self.params["n_estimators"], max_depth=self.params["max_depth"],
            min_samples_leaf=self.params["min_samples_leaf"], max_features=0.5,  # fixed: keeps training fast
            n_jobs=-1, random_state=self.seed)
        self.model.fit(Z, y_train)
        return self

    def predict(self, X):
        return self.model.predict(self._transform(X))

    def feature_importance(self):
        return aggregate_importance(self.encoded_names, self.model.feature_importances_, self.features)

    def save(self, directory):
        self._save_common(directory)
        joblib.dump(self.model, directory / "model.joblib", compress=3)

    @classmethod
    def load(cls, directory):
        info = cls._load_common(directory)
        obj = cls(info["features"], info["params"], info["seed"])
        obj._restore(info)
        obj.model = joblib.load(directory / "model.joblib")
        return obj


# --------------------------------------------------------------------------- LightGBM
class LightGBMForecaster(Forecaster):
    model_type = "lightgbm"

    def fit(self, X_train, y_train, X_val, y_val):
        import lightgbm as lgb
        Z, Zv = self._transform(X_train, fit=True), self._transform(X_val)
        p = self.params
        self.model = lgb.LGBMRegressor(
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
            max_depth=p["max_depth"], colsample_bytree=p["colsample_bytree"],
            random_state=self.seed, deterministic=True, force_row_wise=True, verbose=-1)
        history: dict = {}
        self.model.fit(
            Z, y_train, eval_X=(Z, Zv), eval_y=(y_train, y_val), eval_names=["train", "validation"], eval_metric="rmse",
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.record_evaluation(history)])
        self.best_iteration = int(self.model.best_iteration_ or len(history["train"]["rmse"]))
        self.learning_curve = {"metric": "RMSE on logSales", "train": [float(v) for v in history["train"]["rmse"]],
                               "validation": [float(v) for v in history["validation"]["rmse"]],
                               "best_iteration": self.best_iteration}
        return self

    def predict(self, X):
        return self.model.predict(self._transform(X), num_iteration=self.best_iteration)

    def feature_importance(self):
        gain = self.model.booster_.feature_importance(importance_type="gain")
        return aggregate_importance(self.encoded_names, gain, self.features)

    def save(self, directory):
        self._save_common(directory)
        joblib.dump(self.model, directory / "model.joblib", compress=3)

    @classmethod
    def load(cls, directory):
        info = cls._load_common(directory)
        obj = cls(info["features"], info["params"], info["seed"])
        obj._restore(info)
        obj.model = joblib.load(directory / "model.joblib")
        return obj


# --------------------------------------------------------------------------- Keras MLP
class MLPForecaster(Forecaster):
    model_type = "mlp"
    standardize_inputs = True  # inputs are standardized inside the preprocessing pipeline

    def fit(self, X_train, y_train, X_val, y_val):
        import keras  # imported lazily: TensorFlow is slow to import and not needed by the other models
        from sklearn.preprocessing import StandardScaler
        p = self.params
        keras.utils.set_random_seed(self.seed)
        Z, Zv = self._transform(X_train, fit=True), self._transform(X_val)
        self.target_scaler = StandardScaler()
        y = self.target_scaler.fit_transform(np.asarray(y_train).reshape(-1, 1)).ravel()
        yv = self.target_scaler.transform(np.asarray(y_val).reshape(-1, 1)).ravel()

        layers = [keras.Input(shape=(Z.shape[1],))]
        for units in p["hidden_layers"]:
            layers += [keras.layers.Dense(units, activation="relu"), keras.layers.Dropout(p["dropout"])]
        layers.append(keras.layers.Dense(1))  # linear output
        self.model = keras.Sequential(layers)
        self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=p["learning_rate"]), loss="mae")
        hist = self.model.fit(Z, y, validation_data=(Zv, yv), epochs=p["epochs"], batch_size=p["batch_size"],
                              shuffle=True, verbose=0)
        self.learning_curve = {"metric": "MAE (standardized logSales)",
                               "train": [float(v) for v in hist.history["loss"]],
                               "validation": [float(v) for v in hist.history["val_loss"]], "best_iteration": None}
        return self

    def predict(self, X):
        Z = self._transform(X)
        scaled = self.model.predict(Z, batch_size=4096, verbose=0).ravel()
        return self.target_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()

    def save(self, directory):
        self._save_common(directory)
        self.model.save(directory / "model.keras")
        joblib.dump(self.target_scaler, directory / "target_scaler.joblib")

    @classmethod
    def load(cls, directory):
        import keras
        info = cls._load_common(directory)
        obj = cls(info["features"], info["params"], info["seed"])
        obj._restore(info)
        obj.model = keras.saving.load_model(directory / "model.keras", compile=False)
        obj.target_scaler = joblib.load(directory / "target_scaler.joblib")
        return obj


FORECASTERS: dict[str, type[Forecaster]] = {
    "random_forest": RandomForestForecaster, "lightgbm": LightGBMForecaster, "mlp": MLPForecaster}
