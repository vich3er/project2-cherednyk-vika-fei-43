"""Thin REST client. This is the ONLY way the Streamlit app talks to the ML service."""
from __future__ import annotations

import logging
from typing import Any

import requests

from streamlit_app.settings import API_URL

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 30        # seconds, for normal requests
TRAIN_TIMEOUT = 1800        # training is a long synchronous request


class ApiError(Exception):
    """The service answered with an error status; `message` is the readable `detail` from the service."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class ServiceUnavailable(ApiError):
    """The service could not be reached (not started, wrong API_URL, timeout)."""

    def __init__(self, message: str):
        super().__init__(0, message)


def _detail(resp: requests.Response) -> str:
    try:
        d = resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text or resp.reason
    if isinstance(d, list):  # FastAPI validation errors
        return "; ".join(f"{'.'.join(str(x) for x in e.get('loc', [])[1:])}: {e.get('msg')}" for e in d)
    return str(d)


def _request(method: str, path: str, timeout: float = DEFAULT_TIMEOUT, **kwargs: Any) -> Any:
    url = f"{API_URL}{path}"
    try:
        resp = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.ConnectionError as e:
        raise ServiceUnavailable(f"Cannot reach the ML service at {API_URL}. Is it running? "
                                 "Start it with `uvicorn api.main:app --port 8000`.") from e
    except requests.Timeout as e:
        raise ServiceUnavailable(f"The ML service at {API_URL} did not answer within {timeout:.0f} s.") from e
    if resp.status_code >= 400:
        log.warning("%s %s -> %s", method, path, resp.status_code)
        raise ApiError(resp.status_code, _detail(resp))
    return resp.json()


def health() -> dict:
    return _request("GET", "/health", timeout=5)


def data_info() -> dict:
    return _request("GET", "/data/info")


def train(model_type: str, name: str | None, features: list[str], params: dict) -> dict:
    return _request("POST", "/train", timeout=TRAIN_TIMEOUT,
                    json={"model_type": model_type, "name": name, "features": features, "params": params})


def list_models() -> list[dict]:
    return _request("GET", "/models")["models"]


def get_model(name: str) -> dict:
    return _request("GET", f"/models/{name}")


def get_evaluation(name: str) -> dict:
    return _request("GET", f"/models/{name}/evaluation")


def delete_model(name: str) -> dict:
    return _request("DELETE", f"/models/{name}")


def predict(model: str, **row: Any) -> dict:
    return _request("POST", "/predict", json={"model": model, **row})


def predict_batch(model: str, items: list[dict]) -> dict:
    return _request("POST", "/predict/batch", json={"model": model, "items": items})


def forecast(model: str, stores: list[int], start_date: str, end_date: str, scenario: dict | None = None) -> dict:
    return _request("POST", "/forecast", json={"model": model, "stores": stores, "start_date": start_date,
                                               "end_date": end_date, "scenario": scenario})
