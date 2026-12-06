import numpy as np
import pytest

from api.features import ALL_FEATURES, StoreStats, build_features, open_days_only
from api.models import FORECASTERS, validate_params
from tests.conftest import TINY


@pytest.fixture(scope="module")
def frames(bundle):
    stats = StoreStats.fit(bundle.train)
    tr = build_features(open_days_only(bundle.train), stats)
    va = build_features(open_days_only(bundle.validation), stats)
    return tr, va


@pytest.mark.parametrize("model_type", ["random_forest", "lightgbm", "mlp"])
def test_round_trip(model_type, frames, tmp_path):
    if model_type == "mlp":
        pytest.importorskip("keras")
    tr, va = frames
    params = validate_params(model_type, TINY[model_type])
    f = FORECASTERS[model_type](ALL_FEATURES, params, seed=1).fit(tr, tr["logSales"].to_numpy(), va, va["logSales"].to_numpy())
    p1 = f.predict(va)
    assert p1.shape == (len(va),) and np.isfinite(p1).all()
    f.save(tmp_path)
    g = FORECASTERS[model_type].load(tmp_path)
    np.testing.assert_allclose(g.predict(va), p1, rtol=1e-4, atol=1e-4)
    if model_type != "random_forest":
        assert len(g.learning_curve["train"]) > 0 and len(g.learning_curve["validation"]) == len(g.learning_curve["train"])
    if model_type != "mlp":
        assert abs(sum(g.feature_importance().values()) - 1) < 1e-6
    # a small error on a tiny model is fine, but predictions must be on a sensible log scale
    assert abs(p1.mean() - va["logSales"].mean()) < 1.5


def test_feature_subset_trains(frames):
    tr, va = frames
    f = FORECASTERS["lightgbm"](["Promo", "weekday"], validate_params("lightgbm", TINY["lightgbm"])).fit(
        tr, tr["logSales"].to_numpy(), va, va["logSales"].to_numpy())
    assert set(f.feature_importance()) == {"Promo", "weekday"}


def test_param_validation():
    assert validate_params("mlp", {"hidden_layers": "64, 32"})["hidden_layers"] == [64, 32]
    with pytest.raises(ValueError, match="between"):
        validate_params("random_forest", {"n_estimators": 0})
    with pytest.raises(ValueError, match="Unknown parameter"):
        validate_params("lightgbm", {"depth": 3})
    with pytest.raises(ValueError, match="Unknown model_type"):
        validate_params("xgboost", {})
