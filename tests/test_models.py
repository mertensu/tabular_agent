import numpy as np
import pandas as pd
import pytest

from tabular_agent.cv import make_folds
from tabular_agent.features import Pipeline, load_bundle, predict_bundle, save_bundle
from tabular_agent.models import (
    TrainingTooSlow,
    TrainResult,
    _make_model,
    fit_final_model,
    predict_model,
    train_cv,
)
from tabular_agent.runctx import RunContext


def _regression_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = 2.0 * x[:, 0] - x[:, 1] + 0.1 * rng.normal(size=n)
    return pd.DataFrame(x, columns=["a", "b", "c"]), pd.Series(y)


def test_baseline_regression_oof_is_constant_mean():
    X, y = _regression_data()
    folds = make_folds(y, "regression", seed=42)
    res = train_cv(X, y, folds, "regression", "rmse", model_type="baseline")
    assert isinstance(res, TrainResult)
    assert res.oof.shape == (len(y),)
    assert res.oof.std() < 0.2


def test_lgbm_regression_beats_baseline():
    X, y = _regression_data()
    folds = make_folds(y, "regression", seed=42)
    base = train_cv(X, y, folds, "regression", "rmse", model_type="baseline")
    lgbm = train_cv(X, y, folds, "regression", "rmse", model_type="lgbm")
    assert np.mean(lgbm.fold_metrics) < np.mean(base.fold_metrics)
    assert lgbm.feature_names == ["a", "b", "c"]
    assert len(lgbm.models) == 5
    assert lgbm.final_model is not None


def test_binary_oof_is_probability_vector():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"])
    y = pd.Series((X["a"] + rng.normal(scale=0.3, size=200) > 0).astype(int))
    folds = make_folds(y, "binary", seed=42)
    res = train_cv(X, y, folds, "binary", "auc", model_type="lgbm")
    assert res.oof.shape == (200,)
    assert res.oof.min() >= 0.0 and res.oof.max() <= 1.0
    assert np.mean(res.fold_metrics) > 0.8


def test_multiclass_cv_survives_rare_class():
    rng = np.random.default_rng(7)
    y = np.array([0] * 60 + [1] * 40 + [2] * 1)
    X = pd.DataFrame({
        "f0": rng.normal(size=len(y)) + y * 1.5,
        "f1": rng.normal(size=len(y)) - y * 0.8,
    })
    folds = make_folds(pd.Series(y), "multiclass", n_splits=5, seed=42)
    res = train_cv(X, pd.Series(y), folds, "multiclass", "logloss", model_type="lgbm")
    assert res.oof.shape == (len(y), 3)
    assert all(np.isfinite(m) for m in res.fold_metrics)


def test_unknown_model_type_raises():
    with pytest.raises(ValueError, match="unknown model_type"):
        _make_model("xgb", "regression", None, 0)
    with pytest.raises(ValueError, match="unknown model_type"):
        _make_model("catboost", "regression", None, 0)
    with pytest.raises(ValueError, match="unknown model_type"):
        _make_model("elasticnet", "regression", None, 0)


def test_special_json_characters_in_column_names_work(tmp_path):
    X, y = _regression_data(120)
    X.columns = ['a,b', 'c[0]', 'd:"e"']
    model = fit_final_model(X, y, "regression", "rmse", model_type="lgbm", params={"n_estimators": 20})
    preds = predict_model(model, X, "regression")
    assert preds.shape == (120,)

    ctx = RunContext(str(tmp_path / "run"))
    bundle_dir = save_bundle(ctx, Pipeline("regression"), model, list(X.columns), "regression")
    reloaded = load_bundle(bundle_dir)
    np.testing.assert_allclose(predict_bundle(reloaded, X), preds)


def test_poisson_objective_skips_negative_rows_and_predicts_non_negative():
    rng = np.random.default_rng(4)
    X = pd.DataFrame({"x": rng.normal(size=200)})
    y = pd.Series(rng.poisson(np.exp(0.5 + 0.5 * X["x"])).astype(float))
    y.iloc[0] = -3.0
    folds = make_folds(y, "regression", n_splits=3, seed=0)
    res = train_cv(
        X, y, folds, "regression", "poisson_deviance", model_type="lgbm", objective="poisson"
    )
    assert res.unfitted_rows == 1
    preds = predict_model(res.final_model, X, "regression")
    assert np.all(preds >= 0.0)


def test_target_transform_log1p_inverts_predictions():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=150)})
    y = pd.Series(np.exp(2.0 + 0.5 * X["a"]))
    folds = make_folds(y, "regression", n_splits=3, seed=0)
    res = train_cv(X, y, folds, "regression", "rmsle", model_type="lgbm", target_transform="log1p")
    assert np.median(res.oof) > 3.0


def test_time_budget_aborts_slow_cv():
    X, y = _regression_data(200)
    folds = make_folds(y, "regression", n_splits=5, seed=0)
    with pytest.raises(TrainingTooSlow):
        train_cv(X, y, folds, "regression", "rmse", model_type="lgbm", time_budget_s=0.0)
