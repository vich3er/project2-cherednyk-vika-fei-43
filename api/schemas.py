"""Pydantic request / response schemas (these also generate the OpenAPI docs at /docs)."""
from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ModelType = Literal["random_forest", "lightgbm", "mlp"]
StateHolidayValue = Literal["0", "a", "b", "c"]


def _coerce_state_holiday(v: Any) -> Any:
    return str(v) if isinstance(v, int) else v


# ------------------------------------------------------------------ training
class TrainRequest(BaseModel):
    model_type: ModelType
    name: str | None = Field(None, description="Name to save the model under (default: the model type).",
                             pattern=r"^[A-Za-z0-9_-]{1,40}$")
    features: list[str] | None = Field(None, description="Subset of candidate features (default: all).")
    params: dict[str, Any] = Field(default_factory=dict, description="Hyperparameters (defaults from /data/info).")


class MetricSet(BaseModel):
    n_rows: int
    rmse_log: float | None = None
    mae: float | None = None
    rmse: float | None = None
    wape: float | None = None
    r2: float | None = None


class SplitMetrics(BaseModel):
    train: MetricSet
    validation: MetricSet
    test: MetricSet


class AllMetrics(BaseModel):
    model: SplitMetrics
    baseline: SplitMetrics


class LearningCurve(BaseModel):
    metric: str
    train: list[float]
    validation: list[float]
    best_iteration: int | None = None


class ModelMeta(BaseModel):
    name: str
    model_type: ModelType
    label: str
    features: list[str]
    params: dict[str, Any]
    seed: int
    created_at: str
    train_seconds: float
    n_rows: dict[str, int]
    periods: dict[str, list[str]]
    metrics: AllMetrics
    learning_curve: LearningCurve | None = None
    feature_importance: dict[str, float] | None = None
    best_iteration: int | None = None


class ModelList(BaseModel):
    models: list[ModelMeta]


class DeleteResponse(BaseModel):
    deleted: str


class EvaluationResponse(BaseModel):
    """Open-day predictions on the validation and test periods (Sales scale)."""
    name: str
    validation: dict[str, list]
    test: dict[str, list]


# ------------------------------------------------------------------ prediction
class StoreDay(BaseModel):
    store: int = Field(..., ge=1)
    date: dt.date
    promo: int = Field(0, ge=0, le=1)
    school_holiday: int = Field(0, ge=0, le=1)
    state_holiday: StateHolidayValue = "0"
    open: int = Field(1, ge=0, le=1)

    _coerce = field_validator("state_holiday", mode="before")(_coerce_state_holiday)


class PredictRequest(StoreDay):
    model: str


class BatchPredictRequest(BaseModel):
    model: str
    items: list[StoreDay] = Field(..., min_length=1)


class Prediction(BaseModel):
    store: int
    date: dt.date
    open: int
    predicted_sales: float


class PredictResponse(BaseModel):
    model: str
    prediction: Prediction


class BatchPredictResponse(BaseModel):
    model: str
    predictions: list[Prediction]


# ------------------------------------------------------------------ forecast
class DayOverride(BaseModel):
    date: dt.date
    promo: int | None = Field(None, ge=0, le=1)
    school_holiday: int | None = Field(None, ge=0, le=1)
    state_holiday: StateHolidayValue | None = None
    open: int | None = Field(None, ge=0, le=1)

    _coerce = field_validator("state_holiday", mode="before")(_coerce_state_holiday)


class Scenario(BaseModel):
    """Values for the whole range (None = take the actual value if the date is in the data, else a default:
    promo 0, school holiday 0, state holiday '0', open Mon-Sat / closed Sunday). `overrides` win per day."""
    promo: int | None = Field(None, ge=0, le=1)
    school_holiday: int | None = Field(None, ge=0, le=1)
    state_holiday: StateHolidayValue | None = None
    open: int | None = Field(None, ge=0, le=1)
    overrides: list[DayOverride] = Field(default_factory=list)

    _coerce = field_validator("state_holiday", mode="before")(_coerce_state_holiday)


class ForecastRequest(BaseModel):
    model: str
    stores: list[int] = Field(..., min_length=1)
    start_date: dt.date
    end_date: dt.date
    scenario: Scenario | None = Field(None, description="Omit for a holdout forecast that uses the real calendar.")


class ForecastRow(BaseModel):
    store: int
    date: dt.date
    open: int
    promo: int
    school_holiday: int
    state_holiday: str
    predicted_sales: float
    actual_sales: float | None = None


class ForecastResponse(BaseModel):
    model: str
    mode: Literal["holdout", "scenario"]
    forecasts: list[ForecastRow]
    metrics_by_store: dict[str, MetricSet] | None = None
    metrics_total: MetricSet | None = None
    note: str | None = None


# ------------------------------------------------------------------ info / health
class HealthResponse(BaseModel):
    status: str
    models: list[str]
    training: dict[str, Any] | None = None


class DataInfo(BaseModel):
    stores: list[int]
    n_rows: dict[str, int]
    periods: dict[str, list[str]]
    features: dict[str, list[str]]
    default_features: list[str]
    state_holiday_values: list[str]
    model_types: dict[str, str]
    tunable_parameters: dict[str, list[dict[str, Any]]]
    notes: list[str]
