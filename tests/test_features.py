import numpy as np
import pandas as pd
import pytest

from api.data import load_data
from api.features import (ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, StoreStats, aggregate_importance,
                          build_features, build_preprocessor, open_days_only, select_matrix, validate_features)
from api.metrics import WeekdayBaseline, compute_metrics


def test_split_is_by_time_and_stateholiday_is_string(bundle):
    assert bundle.train["Date"].max() < bundle.validation["Date"].min()
    assert bundle.validation["Date"].max() < pd.Timestamp("2015-04-01") <= bundle.test["Date"].min()
    assert bundle.train["StateHoliday"].map(type).eq(str).all()
    assert {"0", "a"} <= set(bundle.train["StateHoliday"])


def test_customers_is_not_a_feature(bundle):
    assert "Customers" not in ALL_FEATURES
    with pytest.raises(ValueError):
        validate_features(["Promo", "Customers"])
    stats = StoreStats.fit(bundle.train)
    X = select_matrix(build_features(open_days_only(bundle.train), stats), ALL_FEATURES)
    assert "Customers" not in X.columns and "Sales" not in X.columns


def test_log_month_sales_uses_training_period_only(bundle, service):
    stats = StoreStats.fit(bundle.train)
    # recompute by hand: mean of monthly totals over the 24 training months
    s1 = bundle.train[bundle.train.Store == 1]
    monthly = s1.groupby(s1.Date.dt.to_period("M")).Sales.sum()
    assert len(monthly) == 24
    assert stats.log_month_sales[1] == pytest.approx(np.log1p(monthly.mean()))
    # a version that (wrongly) saw 2015 would differ -> proves the 2015 data really is excluded
    leaky = StoreStats.fit(pd.concat([bundle.train, bundle.validation, bundle.test]))
    assert not np.allclose(leaky.log_month_sales, stats.log_month_sales)
    # the value is constant per store and is reused unchanged for 2015 rows
    feats = build_features(bundle.test, stats)
    assert feats.groupby("Store")["logMonthSales"].nunique().eq(1).all()
    assert feats.groupby("Store")["logMonthSales"].first().equals(stats.log_month_sales.rename("logMonthSales"))


def test_trained_model_stores_training_only_stats(service, bundle):
    service.train("lightgbm", ["Promo", "logMonthSales"], {"n_estimators": 10, "num_leaves": 4}, "m")
    saved = service.models["m"].stats.log_month_sales
    assert saved.equals(StoreStats.fit(bundle.train).log_month_sales)


def test_closed_days_are_removed(bundle):
    assert (bundle.train["Open"] == 0).any()
    o = open_days_only(bundle.train)
    assert (o["Open"] == 1).all() and (o["Sales"] > 0).all()


def test_unknown_store_raises(bundle):
    stats = StoreStats.fit(bundle.train)
    df = bundle.test.head(2).copy(); df["Store"] = 999
    with pytest.raises(ValueError, match="Unknown store"):
        build_features(df, stats)


def test_calendar_features(bundle):
    stats = StoreStats.fit(bundle.train)
    f = build_features(bundle.test.head(3), stats)
    assert set(ALL_FEATURES) <= set(f.columns)
    assert (f["weekday"] == f["Date"].dt.dayofweek).all()


def test_preprocessor_handles_unseen_category_and_aggregates(bundle):
    stats = StoreStats.fit(bundle.train)
    tr = select_matrix(build_features(open_days_only(bundle.train), stats), ALL_FEATURES)
    pre = build_preprocessor(ALL_FEATURES).fit(tr)
    new = tr.head(3).copy(); new["StateHoliday"] = "zzz"
    assert pre.transform(new).shape[1] == pre.transform(tr.head(3)).shape[1]
    names = list(pre.get_feature_names_out())
    agg = aggregate_importance(names, np.ones(len(names)), ALL_FEATURES)
    assert set(agg) == set(ALL_FEATURES) and sum(agg.values()) == pytest.approx(1)
    assert agg["Store"] > agg["Promo"]  # Store has 5 one-hot columns


def test_feature_subset(bundle):
    assert validate_features(["month", "Promo"]) == ["Promo", "month"]
    assert validate_features(None) == ALL_FEATURES


def test_metrics_and_baseline(bundle):
    m = compute_metrics(np.array([100.0, 200.0]), np.array([100.0, 200.0]))
    assert m["mae"] == 0 and m["wape"] == 0 and m["r2"] == 1
    b = WeekdayBaseline(bundle.train)
    pred = b.predict(open_days_only(bundle.test))
    assert np.isfinite(pred).all() and (pred > 0).all()
