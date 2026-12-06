import pytest

from api.main import app
from api.service import ModelService
from tests.conftest import TINY


def train(client, mt="lightgbm", name=None, **kw):
    return client.post("/train", json={"model_type": mt, "name": name, "params": TINY[mt], **kw})


def test_health_and_info(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["models"] == []
    info = client.get("/data/info").json()
    assert info["stores"] == [1, 2, 3, 4, 5] and "lightgbm" in info["tunable_parameters"]
    assert "Customers" not in info["default_features"]


def test_no_model_yet_is_409(client):
    assert client.get("/models").json() == {"models": []}
    r = client.post("/predict", json={"model": "x", "store": 1, "date": "2015-05-04"})
    assert r.status_code == 409 and "Train" in r.json()["detail"]
    assert client.post("/forecast", json={"model": "x", "stores": [1], "start_date": "2015-05-01",
                                          "end_date": "2015-05-02"}).status_code == 409


def test_train_errors_are_422(client):
    assert client.post("/train", json={"model_type": "xgboost"}).status_code == 422
    r = client.post("/train", json={"model_type": "lightgbm", "params": {"num_leaves": 1}})
    assert r.status_code == 422 and "num_leaves" in str(r.json())
    r = client.post("/train", json={"model_type": "lightgbm", "features": ["Customers"]})
    assert r.status_code == 422 and "Unknown features" in str(r.json())
    assert client.post("/train", json={"model_type": "lightgbm", "name": "bad name!"}).status_code == 422


def test_train_list_get_delete(client):
    r = train(client, name="lgb_a", features=["Promo", "weekday", "Store"])
    assert r.status_code == 200, r.text
    meta = r.json()
    assert meta["metrics"]["model"]["test"]["wape"] is not None and meta["metrics"]["baseline"]["test"]["n_rows"] > 0
    assert meta["learning_curve"]["train"] and set(meta["feature_importance"]) == {"Promo", "weekday", "Store"}
    assert [m["name"] for m in client.get("/models").json()["models"]] == ["lgb_a"]
    assert client.get("/models/lgb_a").json()["features"] == ["Promo", "Store", "weekday"]
    ev = client.get("/models/lgb_a/evaluation").json()
    assert len(ev["test"]["actual"]) == meta["n_rows"]["test"]
    assert client.get("/models/nope").status_code == 404
    assert client.delete("/models/nope").status_code == 404
    assert client.delete("/models/lgb_a").json() == {"deleted": "lgb_a"}
    assert client.get("/models").json() == {"models": []}


def test_predict_and_closed_days(client):
    train(client, name="m")
    body = {"model": "m", "store": 2, "date": "2015-05-05", "promo": 1}
    p = client.post("/predict", json=body).json()["prediction"]
    assert p["open"] == 1 and p["predicted_sales"] > 0
    closed = client.post("/predict", json={**body, "open": 0}).json()["prediction"]
    assert closed["predicted_sales"] == 0
    items = [{"store": s, "date": "2015-05-05", "promo": 0} for s in (1, 2)] + [{"store": 3, "date": "2015-05-10", "open": 0}]
    batch = client.post("/predict/batch", json={"model": "m", "items": items}).json()["predictions"]
    assert len(batch) == 3 and batch[2]["predicted_sales"] == 0 and batch[0]["predicted_sales"] > 0
    assert client.post("/predict", json={**body, "model": "ghost"}).status_code == 404
    assert client.post("/predict", json={**body, "store": 999}).status_code == 422
    assert client.post("/predict", json={**body, "state_holiday": "x"}).status_code == 422
    assert client.post("/predict", json={**body, "promo": 5}).status_code == 422
    assert client.post("/predict/batch", json={"model": "m", "items": []}).status_code == 422


def test_holdout_forecast(client):
    train(client, name="m")
    r = client.post("/forecast", json={"model": "m", "stores": [1, 2], "start_date": "2015-05-01", "end_date": "2015-05-31"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["mode"] == "holdout" and len(j["forecasts"]) == 2 * 31
    assert set(j["metrics_by_store"]) == {"1", "2"} and j["metrics_total"]["n_rows"] > 0
    for row in j["forecasts"]:
        if row["open"] == 0:
            assert row["predicted_sales"] == 0
        assert row["actual_sales"] is not None
    # future dates without scenario -> readable 422; reversed range -> 422
    bad = client.post("/forecast", json={"model": "m", "stores": [1], "start_date": "2015-09-01", "end_date": "2015-09-05"})
    assert bad.status_code == 422 and "scenario" in bad.json()["detail"]
    rev = client.post("/forecast", json={"model": "m", "stores": [1], "start_date": "2015-05-05", "end_date": "2015-05-01"})
    assert rev.status_code == 422
    assert client.post("/forecast", json={"model": "m", "stores": [77], "start_date": "2015-05-01",
                                          "end_date": "2015-05-02"}).status_code == 422


def test_scenario_forecast_and_promo_effect(client):
    train(client, name="m")
    def run(promo, **extra):
        body = {"model": "m", "stores": [1], "start_date": "2015-09-07", "end_date": "2015-09-13",
                "scenario": {"promo": promo, "school_holiday": 0, "state_holiday": "0", **extra}}
        r = client.post("/forecast", json=body); assert r.status_code == 200, r.text
        return r.json()
    on, off = run(1), run(0)
    assert on["mode"] == "scenario" and on["metrics_total"] is None
    assert sum(r["predicted_sales"] for r in on["forecasts"]) > sum(r["predicted_sales"] for r in off["forecasts"])
    sunday = [r for r in on["forecasts"] if r["date"] == "2015-09-13"][0]
    assert sunday["open"] == 0 and sunday["predicted_sales"] == 0       # default: Sundays closed
    ov = run(1, overrides=[{"date": "2015-09-08", "open": 0}, {"date": "2015-09-09", "promo": 0}])
    day = {r["date"]: r for r in ov["forecasts"]}
    assert day["2015-09-08"]["predicted_sales"] == 0 and day["2015-09-09"]["promo"] == 0
    assert all(r["actual_sales"] is None for r in ov["forecasts"])


def test_models_survive_restart(client, service, bundle):
    train(client, name="persist")
    before = client.post("/predict", json={"model": "persist", "store": 3, "date": "2015-06-02", "promo": 1}).json()
    fresh = ModelService(bundle, service.models_dir)
    fresh.load_saved_models()
    assert list(fresh.models) == ["persist"]
    app.state.service = fresh
    after = client.post("/predict", json={"model": "persist", "store": 3, "date": "2015-06-02", "promo": 1}).json()
    assert before == after


def test_all_model_types_via_api(client):
    pytest.importorskip("keras")
    for mt in ("random_forest", "lightgbm", "mlp"):
        assert train(client, mt, name=mt).status_code == 200
    assert sorted(client.get("/health").json()["models"]) == ["lightgbm", "mlp", "random_forest"]


def test_training_in_child_process(bundle, data_dir, tmp_path):
    """The production path: training runs in a child process and the parent loads the saved artifacts."""
    svc = ModelService(bundle, tmp_path / "models", data_dir=data_dir, subprocess_training=True)
    meta = svc.train("lightgbm", ["Promo", "weekday"], TINY["lightgbm"], "child")
    assert "child" in svc.models and meta["metrics"]["model"]["test"]["n_rows"] > 0
    row = [{"store": 1, "date": __import__("datetime").date(2015, 5, 5), "promo": 1, "school_holiday": 0, "state_holiday": "0", "open": 1}]
    assert svc.predict("child", row)[0]["predicted_sales"] > 0
