"""Model wrappers: LightGBM and a trivial baseline, plus cross-validated fitting."""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import compute_metric
from .target import apply_target, check_target_domain, invert_target


class _Baseline:
    """Predicts the training mean (regression) or class priors (classification)."""

    def __init__(self, task_type: str):
        self.task_type = task_type

    def fit(self, X, y):
        y = np.asarray(y)
        if self.task_type == "regression":
            self.value_ = float(np.mean(y))
        else:
            self.classes_ = np.unique(y)
            self.proba_ = np.array([float((y == c).mean()) for c in self.classes_])
        return self

    def predict(self, X):
        return np.full(len(X), self.value_)

    def predict_proba(self, X):
        return np.tile(self.proba_, (len(X), 1))


def _resolve_params(defaults: dict, params: dict | None) -> dict:
    """Merge caller params on top of defaults without duplicate-kwarg errors."""
    out = dict(defaults)
    out.update(dict(params or {}))
    return out


def _with_objective(kw: dict, objective: str | None) -> dict:
    if objective != "poisson":
        return kw
    kw["objective"] = "poisson"
    return kw


def check_objective(objective: str | None, y, target_transform: str = "none") -> None:
    """Refuse a fit the Poisson loss cannot make, with an actionable message."""
    if objective != "poisson":
        return
    if target_transform != "none":
        raise ValueError(
            f"target_transform={target_transform!r} cannot be used under this run's "
            "Poisson objective: the loss already fits the log of the expected count. "
            "Use target_transform='none'."
        )
    if not np.any(poisson_fit_rows(objective, y)):
        raise ValueError(
            "this run fits a Poisson objective, which trains only on non-negative "
            "counts, and every target value on this table is negative"
        )


def poisson_fit_rows(objective: str | None, y) -> np.ndarray:
    """Rows eligible for fitting: all rows except negative counts under Poisson."""
    if objective != "poisson":
        return np.ones(len(y), dtype=bool)
    return ~(np.asarray(y, dtype=float) < 0)


def _make_model(
    model_type: str,
    task_type: str,
    params: dict | None,
    seed: int,
    metric: str | None = None,
    objective: str | None = None,
):
    """Build an unfitted model (``'lgbm'`` or ``'baseline'``)."""
    if model_type == "baseline":
        return _Baseline(task_type)
    if model_type == "lgbm":
        from . import _safe_names as safe

        kw = _resolve_params({"random_state": seed, "n_estimators": 200, "verbose": -1}, params)
        cls = safe.LGBMRegressor if task_type == "regression" else safe.LGBMClassifier
        return cls(**_with_objective(kw, objective))
    raise ValueError(f"unknown model_type: {model_type!r} (use 'lgbm' or 'baseline')")


def predict_model(model, X: pd.DataFrame, task_type: str, classes=None) -> np.ndarray:
    if task_type == "regression":
        return np.asarray(model.predict(X), dtype=float)
    proba = np.asarray(model.predict_proba(X), dtype=float)
    if classes is None:
        return proba[:, 1] if task_type == "binary" else proba
    classes = np.asarray(classes)
    model_classes = np.asarray(model.classes_)
    col_idx = np.searchsorted(classes, model_classes)
    full = np.zeros((len(X), len(classes)))
    full[:, col_idx] = proba
    return full[:, 1] if task_type == "binary" else full


class TrainingTooSlow(ValueError):
    """A cross-validated fit exceeded its wall-clock budget."""


@dataclass
class TrainResult:
    oof: np.ndarray
    fold_metrics: list[float]
    models: list
    final_model: object
    feature_names: list[str]
    model_type: str
    target_transform: str = "none"
    fit_seconds: float = 0.0
    unfitted_rows: int = 0


def _fit_frame(X, y, task_type, target_transform, objective):
    """Prepare ``(X, y, y_fit, fittable)`` for fitting."""
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    check_target_domain(target_transform, y, task_type)
    y_fit = (
        pd.Series(apply_target(target_transform, y))
        if target_transform != "none"
        else y
    )
    check_objective(objective, y_fit, target_transform)
    return X, y, y_fit, poisson_fit_rows(objective, y_fit)


def fit_final_model(
    X,
    y,
    task_type,
    metric,
    model_type="lgbm",
    params=None,
    seed=42,
    target_transform="none",
    objective=None,
):
    """Fit one model on all eligible rows."""
    X, _, y_fit, fittable = _fit_frame(X, y, task_type, target_transform, objective)
    model = _make_model(model_type, task_type, params, seed, metric, objective)
    model.fit(X[fittable], y_fit[fittable])
    return model


def train_cv(
    X,
    y,
    folds,
    task_type,
    metric,
    model_type="lgbm",
    params=None,
    seed=42,
    target_transform="none",
    time_budget_s=None,
    objective=None,
) -> TrainResult:
    """Cross-validated fit emitting out-of-fold predictions on the original target scale."""
    X, y, y_fit, fittable = _fit_frame(X, y, task_type, target_transform, objective)
    n = len(X)
    classes = np.unique(y.to_numpy()) if task_type in ("binary", "multiclass") else None
    oof = np.full((n, len(classes)), np.nan) if task_type == "multiclass" else np.full(n, np.nan)

    models = []
    fold_metrics = []
    started = time.monotonic()
    for i, (tr, va) in enumerate(folds):
        model = _make_model(model_type, task_type, params, seed, metric, objective)
        tr = np.asarray(tr)[fittable[tr]]
        model.fit(X.iloc[tr], y_fit.iloc[tr])
        preds = predict_model(model, X.iloc[va], task_type, classes=classes)
        if target_transform != "none":
            preds = invert_target(target_transform, preds)
        oof[va] = preds
        metric_kwargs = {"labels": list(classes)} if classes is not None else {}
        fold_metrics.append(compute_metric(metric, y.iloc[va].to_numpy(), preds, **metric_kwargs))
        models.append(model)

        elapsed = time.monotonic() - started
        if time_budget_s is not None and elapsed > time_budget_s:
            raise TrainingTooSlow(
                f"abandoned this fit after {elapsed / 60:.1f} min: {i + 1} of "
                f"{len(folds)} folds done against a budget of {time_budget_s / 60:.1f} min."
            )

    final = _make_model(model_type, task_type, params, seed, metric, objective)
    final.fit(X[fittable], y_fit[fittable])
    return TrainResult(
        oof,
        fold_metrics,
        models,
        final,
        list(X.columns),
        model_type,
        target_transform,
        round(time.monotonic() - started, 1),
        unfitted_rows=int((~fittable).sum()),
    )
