"""Unified early-stopped LightGBM search & final ruler tests."""

import numpy as np
import pandas as pd
import pytest

from tabular_agent.search.ruler import (
    FINAL_FIT_MAX_ROUNDS,
    RULER_MODEL_TYPE,
    RULER_SEED,
    SEARCH_RULER_MAX_ROUNDS,
    fit_final_ruler,
    fit_search_ruler,
    ruler_predict,
    summarize_new_column_gains,
)
from tabular_agent.target import default_target_transform


def _regression_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = np.abs(2.0 * x[:, 0] - x[:, 1]) + 1.0
    return pd.DataFrame(x, columns=["a", "b", "c"]), pd.Series(y)


def _binary_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = pd.Series((x[:, 0] + 0.4 * rng.normal(size=n) > 0).astype(int))
    return pd.DataFrame(x, columns=["a", "b", "c"]), y


@pytest.mark.parametrize(
    "metric,expected",
    [("rmsle", "log1p"), ("rmspe", "log1p"), ("rmse", "none"), ("mae", "none")],
)
def test_regression_target_scale_follows_metric(metric, expected):
    assert default_target_transform(metric, "regression") == expected


@pytest.mark.parametrize("task_type", ["binary", "multiclass"])
@pytest.mark.parametrize("metric", ["auc", "logloss", "accuracy", "rmsle"])
def test_classification_is_never_transformed(metric, task_type):
    assert default_target_transform(metric, task_type) == "none"


def test_unknown_metric_is_refused():
    with pytest.raises(ValueError, match="unknown metric"):
        default_target_transform("f1", "regression")


def test_search_ruler_is_deterministic_and_stops_early():
    X, y = _regression_data(600)
    fit_a = fit_search_ruler(X, y, "regression", "rmse")
    fit_b = fit_search_ruler(X, y, "regression", "rmse")
    assert fit_a.spec["model_type"] == RULER_MODEL_TYPE
    assert fit_a.spec["seed"] == RULER_SEED
    assert 1 <= fit_a.rounds < SEARCH_RULER_MAX_ROUNDS
    assert fit_a.rounds == fit_b.rounds
    np.testing.assert_allclose(
        ruler_predict(fit_a, X, "regression"),
        ruler_predict(fit_b, X, "regression"),
    )


def test_search_ruler_extracts_free_feature_gains():
    X, y = _regression_data(500)
    fit = fit_search_ruler(X, y, "regression", "rmse")
    assert set(fit.feature_gains) == {"a", "b", "c"}
    assert fit.feature_gains["a"] > fit.feature_gains["c"]
    summary = summarize_new_column_gains(fit.feature_gains, ["a", "c"])
    assert summary["total_gain_share"] > 0.5
    assert "a" in summary["top_new_columns"]


def test_predictions_come_back_on_original_scale():
    X, y = _regression_data(400)
    fit = fit_search_ruler(X, y, "regression", "rmsle")
    assert fit.target_transform == "log1p"
    preds = ruler_predict(fit, X, "regression")
    assert preds.min() > 0.5
    assert abs(np.median(preds) - np.median(y)) < 1.0


def test_binary_and_string_multiclass_search_and_final_rulers():
    Xb, yb = _binary_data(300)
    fit_b = fit_search_ruler(Xb, yb, "binary", "auc")
    pb = ruler_predict(fit_b, Xb, "binary")
    assert pb.shape == (300,) and pb.min() >= 0.0 and pb.max() <= 1.0

    rng = np.random.default_rng(1)
    Xm = pd.DataFrame({"x0": rng.normal(size=300), "x1": rng.normal(size=300)})
    noisy = Xm["x0"] + 0.4 * rng.normal(size=300)
    ym = pd.Series(np.where(noisy < -0.5, "cat_a", np.where(noisy > 0.5, "cat_c", "cat_b")))
    fit_ms = fit_search_ruler(Xm, ym, "multiclass", "logloss")
    pm = ruler_predict(fit_ms, Xm, "multiclass")
    assert pm.shape == (300, 3)
    np.testing.assert_allclose(pm.sum(axis=1), 1.0, atol=1e-6)

    fit_mf = fit_final_ruler(Xm, ym, "multiclass", "logloss")
    assert 1 <= fit_mf.rounds < FINAL_FIT_MAX_ROUNDS
    pmf = ruler_predict(fit_mf, Xm, "multiclass")
    assert pmf.shape == (300, 3)


def test_target_outside_transform_domain_is_refused():
    X, y = _regression_data(200)
    y = y - y.max() - 2.0
    with pytest.raises(ValueError):
        fit_search_ruler(X, y, "regression", "rmsle")
