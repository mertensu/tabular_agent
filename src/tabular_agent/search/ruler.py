"""Unified early-stopped LightGBM ruler for feature search and finalization.

Search ruler: ONE fast early-stopped LightGBM fit (lr=0.08, patience=50, up to
1500 rounds on an 85/15 inner training split). Every derived table is scored
once as it is created, steering the agent by the same capacity-aware signal that
ships—eliminating the old 200-round probe vs all-tables finalize refit split.

Final fit: ONE higher-capacity early-stopped LightGBM fit (lr=0.03, patience=200,
up to 5000 rounds) run once at finalize on the chosen winning table only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import shutil
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from ..compare import compare_predictions
from ..features import Pipeline, to_periods
from ..io import load_table
from ..metrics import compute_metric, greater_is_better
from ..models import _make_model, check_objective, poisson_fit_rows, predict_model
from ..target import apply_target, check_target_domain, default_target_transform, invert_target
from . import journal, stop
from .session import RunSession

RULER_MODEL_TYPE = "lgbm"
RULER_SEED = 0

#: Fast capacity-aware search ruler (one early-stopped fit per table, no refit).
SEARCH_RULER_PARAMS: dict = {"learning_rate": 0.08}
SEARCH_RULER_MAX_ROUNDS = 1500
SEARCH_RULER_PATIENCE = 50
SEARCH_RULER_STOP_FRACTION = 0.15

#: Higher-capacity fit used once at finalize on the winning table only.
FINAL_FIT_PARAMS: dict = {"learning_rate": 0.03}
FINAL_FIT_MAX_ROUNDS = 5000
FINAL_FIT_PATIENCE = 200
FINAL_FIT_STOP_FRACTION = 0.15

#: Minimum training rows required to carve an inner early-stopping slice.
MIN_EARLY_STOP_ROWS = 12
FALLBACK_ROUNDS = 100

SERVING_PROBE_ROWS = 20
N_BOOTSTRAP = 200


@dataclass
class RulerFit:
    """A fitted LightGBM ruler plus metadata for scoring, replay, and gain feedback."""

    model: object
    feature_names: list[str]
    target_transform: str
    classes: np.ndarray | None = None
    coded_classes: bool = False
    rounds: int = 0
    fit_seconds: float = 0.0
    spec: dict = field(default_factory=dict)
    unfitted_rows: int = 0
    feature_gains: dict[str, float] = field(default_factory=dict)


def _prepare_fit_frame(X, y, task_type, target_transform, objective):
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    check_target_domain(target_transform, y, task_type)
    y_fit = pd.Series(apply_target(target_transform, y)) if target_transform != "none" else y
    check_objective(objective, y_fit, target_transform)
    fittable = poisson_fit_rows(objective, y_fit)
    classes = np.unique(y.to_numpy()) if task_type in ("binary", "multiclass") else None
    return (
        X[fittable].reset_index(drop=True),
        y_fit[fittable].reset_index(drop=True),
        fittable,
        classes,
    )


def _inner_stop_split(
    n: int,
    y_codes: pd.Series,
    task_type: str,
    stop_fraction: float,
    order=None,
    fittable=None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(inner_idx, stop_idx)`` or ``None`` if early stopping is degenerate."""
    if n < MIN_EARLY_STOP_ROWS:
        return None
    n_stop = max(2, int(round(n * stop_fraction)))
    if n - n_stop < 4:
        return None

    if order is not None:
        arr = np.asarray(order)
        if fittable is not None:
            arr = arr[np.asarray(fittable)]
        ranked = np.argsort(arr, kind="stable")
        inner, stop_rows = ranked[:-n_stop], ranked[-n_stop:]
    elif task_type in ("binary", "multiclass"):
        try:
            inner, stop_rows = next(
                StratifiedShuffleSplit(
                    n_splits=1, test_size=n_stop, random_state=RULER_SEED
                ).split(np.zeros(n), y_codes.to_numpy())
            )
        except ValueError:
            ranked = np.random.default_rng(RULER_SEED).permutation(n)
            inner, stop_rows = ranked[:-n_stop], ranked[-n_stop:]
    else:
        ranked = np.random.default_rng(RULER_SEED).permutation(n)
        inner, stop_rows = ranked[:-n_stop], ranked[-n_stop:]

    if task_type in ("binary", "multiclass"):
        if len(np.unique(y_codes.iloc[inner])) < 2 or len(np.unique(y_codes.iloc[stop_rows])) < 2:
            return None
        # For multiclass, ensure every class in the stopping slice was seen in inner training.
        if task_type == "multiclass":
            in_cls = set(np.unique(y_codes.iloc[inner]))
            out_cls = set(np.unique(y_codes.iloc[stop_rows]))
            if not out_cls.issubset(in_cls):
                return None
    return inner, stop_rows


def extract_feature_gains(model, feature_names: list[str]) -> dict[str, float]:
    """Normalized split-gain importance per feature from an already-fitted LightGBM."""
    try:
        raw = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=float)
    except Exception:  # noqa: BLE001
        return {}
    if len(raw) != len(feature_names):
        return {}
    total = float(raw.sum())
    if total <= 0.0:
        return {name: 0.0 for name in feature_names}
    return {name: round(float(val / total), 5) for name, val in zip(feature_names, raw)}


def summarize_new_column_gains(
    feature_gains: dict[str, float],
    new_columns: list[str] | None,
    *,
    top_k: int = 8,
) -> dict | None:
    """Compact gain breakdown for columns introduced by one feature step."""
    if not feature_gains or not new_columns:
        return None
    present = [c for c in new_columns if c in feature_gains]
    if not present:
        return None
    ranked = sorted(((c, feature_gains[c]) for c in present), key=lambda kv: -kv[1])
    nonzero = {c: round(g, 4) for c, g in ranked if g > 0.0}
    zero = [c for c, g in ranked if g == 0.0]
    out: dict = {
        "total_gain_share": round(sum(feature_gains[c] for c in present), 4),
        "top_new_columns": dict(list(nonzero.items())[:top_k]),
    }
    if zero:
        out["zero_gain_new_columns"] = zero[:12]
    return out


def fit_search_ruler(
    X: pd.DataFrame,
    y,
    task_type: str,
    metric: str,
    target_transform: str | None = None,
    objective: str | None = None,
    order=None,
) -> RulerFit:
    """Fast early-stopped LightGBM ruler (single fit, no second full refit)."""
    if target_transform is None:
        target_transform = default_target_transform(metric, task_type)

    started = time.monotonic()
    X_fit, y_fit, fittable, classes = _prepare_fit_frame(
        X, y, task_type, target_transform, objective
    )
    y_codes = (
        pd.Series(np.searchsorted(classes, y_fit.to_numpy()))
        if classes is not None
        else y_fit
    )
    split = _inner_stop_split(
        len(X_fit),
        y_codes,
        task_type,
        SEARCH_RULER_STOP_FRACTION,
        order=order,
        fittable=fittable,
    )
    if split is None:
        model = _make_model(
            RULER_MODEL_TYPE,
            task_type,
            {**SEARCH_RULER_PARAMS, "n_estimators": FALLBACK_ROUNDS},
            RULER_SEED,
            metric,
            objective,
        )
        model.fit(X_fit, y_codes)
        rounds = FALLBACK_ROUNDS
    else:
        inner, stop_rows = split
        model = _make_model(
            RULER_MODEL_TYPE,
            task_type,
            {**SEARCH_RULER_PARAMS, "n_estimators": SEARCH_RULER_MAX_ROUNDS},
            RULER_SEED,
            metric,
            objective,
        )
        model.fit(
            X_fit.iloc[inner],
            y_codes.iloc[inner],
            eval_X=(X_fit.iloc[stop_rows],),
            eval_y=(y_codes.iloc[stop_rows],),
            callbacks=[lgb.early_stopping(SEARCH_RULER_PATIENCE, verbose=False)],
        )
        rounds = max(1, int(model.best_iteration_ or SEARCH_RULER_MAX_ROUNDS))
        if order is not None:
            # Ordered splits hold out the most recent 15% of time for early stopping.
            # Refitting on 100% of work rows at the stopped tree count removes that
            # 15% recency gap right before validation (measured -0.20 deviance on
            # demand_forecasting_simulation t1 for ~6.5s).
            model = _make_model(
                RULER_MODEL_TYPE,
                task_type,
                {**SEARCH_RULER_PARAMS, "n_estimators": rounds},
                RULER_SEED,
                metric,
                objective,
            )
            model.fit(X_fit, y_codes)

    elapsed = round(time.monotonic() - started, 2)
    feature_names = list(X_fit.columns)
    return RulerFit(
        model=model,
        feature_names=feature_names,
        target_transform=target_transform,
        classes=classes,
        coded_classes=classes is not None,
        rounds=rounds,
        fit_seconds=elapsed,
        spec={
            "model_type": RULER_MODEL_TYPE,
            "params": dict(SEARCH_RULER_PARAMS),
            "seed": RULER_SEED,
            "rounds": rounds,
        },
        unfitted_rows=int((~fittable).sum()),
        feature_gains=extract_feature_gains(model, feature_names),
    )


def fit_final_ruler(
    X: pd.DataFrame,
    y,
    task_type: str,
    metric: str,
    target_transform: str | None = None,
    objective: str | None = None,
    order=None,
) -> RulerFit:
    """High-capacity early-stopped LightGBM fit (lr=0.03) refitted on 100% of ``X``."""
    if target_transform is None:
        target_transform = default_target_transform(metric, task_type)

    started = time.monotonic()
    X_fit, y_fit, fittable, classes = _prepare_fit_frame(
        X, y, task_type, target_transform, objective
    )
    y_codes = (
        pd.Series(np.searchsorted(classes, y_fit.to_numpy()))
        if classes is not None
        else y_fit
    )
    split = _inner_stop_split(
        len(X_fit),
        y_codes,
        task_type,
        FINAL_FIT_STOP_FRACTION,
        order=order,
        fittable=fittable,
    )
    if split is None:
        rounds = FALLBACK_ROUNDS
    else:
        inner, stop_rows = split
        stopper = _make_model(
            RULER_MODEL_TYPE,
            task_type,
            {**FINAL_FIT_PARAMS, "n_estimators": FINAL_FIT_MAX_ROUNDS},
            RULER_SEED,
            metric,
            objective,
        )
        stopper.fit(
            X_fit.iloc[inner],
            y_codes.iloc[inner],
            eval_X=(X_fit.iloc[stop_rows],),
            eval_y=(y_codes.iloc[stop_rows],),
            callbacks=[lgb.early_stopping(FINAL_FIT_PATIENCE, verbose=False)],
        )
        rounds = max(1, int(stopper.best_iteration_ or FINAL_FIT_MAX_ROUNDS))

    model = _make_model(
        RULER_MODEL_TYPE,
        task_type,
        {**FINAL_FIT_PARAMS, "n_estimators": rounds},
        RULER_SEED,
        metric,
        objective,
    )
    model.fit(X_fit, y_fit)
    elapsed = round(time.monotonic() - started, 2)
    feature_names = list(X_fit.columns)
    return RulerFit(
        model=model,
        feature_names=feature_names,
        target_transform=target_transform,
        classes=classes,
        coded_classes=False,
        rounds=rounds,
        fit_seconds=elapsed,
        spec={
            "model_type": RULER_MODEL_TYPE,
            "params": dict(FINAL_FIT_PARAMS),
            "seed": RULER_SEED,
            "rounds": rounds,
        },
        unfitted_rows=int((~fittable).sum()),
        feature_gains=extract_feature_gains(model, feature_names),
    )


def ruler_predict(
    fit: RulerFit,
    X: pd.DataFrame,
    task_type: str,
    classes=None,
) -> np.ndarray:
    """Predict on the original target scale for either search or final ruler fits."""
    if task_type == "regression":
        preds = np.asarray(fit.model.predict(X), dtype=float)
    elif fit.coded_classes and fit.classes is not None:
        proba = np.asarray(fit.model.predict_proba(X), dtype=float)
        model_labels = fit.classes[np.asarray(fit.model.classes_, dtype=int)]
        target_classes = np.asarray(fit.classes if classes is None else classes)
        col_idx = np.searchsorted(target_classes, model_labels)
        full = np.zeros((len(X), len(target_classes)))
        full[:, col_idx] = proba
        preds = full[:, 1] if task_type == "binary" else full
    else:
        preds = predict_model(
            fit.model, X, task_type, classes=classes if task_type == "multiclass" else None
        )
    if fit.target_transform != "none":
        preds = invert_target(fit.target_transform, preds)
    return preds


# ------------------------------------------------------------------ shared helpers


def lineage_path(table_path: str) -> str:
    return os.path.splitext(table_path)[0] + ".pipeline.json"


def load_lineage(table_path: str, task_type: str) -> Pipeline:
    path = lineage_path(table_path)
    if not os.path.exists(path):
        return Pipeline(task_type)
    with open(path) as f:
        return Pipeline.from_dict(json.load(f))


def fold_order(session: RunSession, df: pd.DataFrame):
    if session.split_on is None:
        return None
    if session.split_on not in df.columns:
        raise ValueError(
            f"this run is split on {session.split_on!r}, so every table must keep "
            f"that column; columns are {list(df.columns)}."
        )
    return df[session.split_on].to_numpy()


def unavailable_at_predict_time(session: RunSession, df: pd.DataFrame) -> list[str]:
    if session.serving_columns is None:
        return []
    target = session.resolved().target
    return [c for c in df.columns if c != target and c not in session.serving_columns]


def not_producible_at_predict_time(
    session: RunSession, path: str, columns: list[str]
) -> list[str]:
    if session.serving_columns is None or not columns:
        return []
    spec = session.resolved()
    raw = load_table(session.data_path).head(SERVING_PROBE_ROWS)
    absent = unavailable_at_predict_time(session, raw)
    probe = raw.drop(columns=absent + [spec.target], errors="ignore")
    try:
        produced = load_lineage(path, spec.task_type).transform(
            probe, streams=run_streams(session)
        )
    except Exception:  # noqa: BLE001
        return list(columns)
    return [c for c in columns if c not in produced.columns]


def run_streams(session: RunSession) -> dict:
    return {name: load_table(session.stream_path(name)) for name in session.stream_names()}


def streams_as_issued(session: RunSession, rows: pd.DataFrame) -> dict:
    """Streams cut at issue time (earliest scored row minus forecast horizon, 0096)."""
    streams = run_streams(session)
    horizon = session.resolved().forecast_horizon
    if not streams or session.split_on is None or horizon is None:
        return streams
    issued_at = float(np.nanmin(to_periods(rows[session.split_on]))) - float(horizon)
    return {
        name: frame[to_periods(frame[session.stream_spec(name)["observed_at"]]) <= issued_at]
        for name, frame in streams.items()
    }


def refuse_if_unservable(
    session: RunSession, path: str, df: pd.DataFrame, feature_names: list[str]
) -> dict | None:
    """Replay lineage over serving-shaped rows; refuse if any model feature cannot be rebuilt."""
    if session.serving_columns is None:
        return None
    spec = session.resolved()
    raw = load_table(session.data_path).head(SERVING_PROBE_ROWS)
    absent = unavailable_at_predict_time(session, raw)
    probe = raw.drop(columns=absent + [spec.target], errors="ignore")
    try:
        produced = load_lineage(path, spec.task_type).transform(
            probe, streams=run_streams(session)
        )
    except Exception as e:
        return {
            "trained": False,
            "table": session.rel(path),
            "unservable": True,
            "reason": (
                f"this table cannot be rebuilt at prediction time: replaying its "
                f"steps over rows without {absent} raised {type(e).__name__}: {e}"
            ),
            "columns_not_available_at_predict_time": absent,
            "next": (
                "guard references to non-serving columns — e.g. "
                "`df.drop(columns=[...], errors='ignore')` — and rebuild."
            ),
        }

    missing = [c for c in feature_names if c not in produced.columns]
    if not missing:
        return None
    return {
        "trained": False,
        "table": session.rel(path),
        "unservable": True,
        "reason": (
            f"{len(missing)} feature column(s) cannot exist at prediction time: "
            f"{missing[:8]}."
        ),
        "columns_not_available_at_predict_time": absent,
        "next": (
            "drop non-serving columns with `transform_features` using "
            "`df.drop(columns=[...], errors='ignore')`."
        ),
    }


def feature_frame(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, list[str]]:
    """Numeric + categorical feature matrix and list of dropped non-numeric columns."""
    features = df.drop(columns=[target])
    usable = features.select_dtypes(include=["number", "category"])
    dropped = [c for c in features.columns if c not in usable.columns]
    return usable, dropped


def gain(score: float, reference: float, metric: str) -> float:
    """Positive-is-better gain of ``score`` over ``reference``."""
    delta = score - reference
    return round(delta if greater_is_better(metric) else -delta, 6) + 0.0


def _bootstrap_se(metric: str, y, preds, labels, seed: int) -> float | None:
    y = np.asarray(y)
    preds = np.asarray(preds)
    n = len(y)
    if n < 10:
        return None
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        try:
            scores.append(compute_metric(metric, y[idx], preds[idx], labels=labels))
        except Exception:
            continue
    if len(scores) < N_BOOTSTRAP // 2:
        return None
    return float(np.std(scores))


def score_on_held_out(
    session: RunSession,
    rows_path: str,
    source_path: str,
    fit_or_model,
    feature_names: list[str],
    spec,
    y_work: pd.Series,
    target_transform: str = "none",
) -> tuple[float | None, float | None, str | None, np.ndarray | None]:
    """Replay ``source_path``'s lineage on ``rows_path`` and score ``fit_or_model``."""
    val = load_table(rows_path)
    y_val = val[spec.target]
    pipeline = load_lineage(source_path, spec.task_type)
    known_past = None
    if os.path.abspath(rows_path) != os.path.abspath(session.val_path):
        known_past = load_table(session.val_path).drop(columns=[spec.target])
    features = pipeline.transform(
        val.drop(columns=[spec.target]),
        streams=streams_as_issued(session, val),
        known_past=known_past,
    )
    missing = [c for c in feature_names if c not in features.columns]
    if missing:
        return None, None, f"replaying the table's lineage did not produce {missing[:5]}", None

    classes = None
    if spec.task_type in ("binary", "multiclass"):
        classes = sorted(set(pd.unique(y_work)) | set(pd.unique(y_val)))
    X = features[list(feature_names)]
    if isinstance(fit_or_model, RulerFit):
        preds = ruler_predict(fit_or_model, X, spec.task_type, classes=classes)
    else:
        preds = predict_model(
            fit_or_model,
            X,
            spec.task_type,
            classes=classes if spec.task_type == "multiclass" else None,
        )
        if target_transform != "none":
            preds = invert_target(target_transform, preds)

    score = float(compute_metric(spec.metric, y_val, preds, labels=classes))
    se = None if session.split_on else _bootstrap_se(spec.metric, y_val, preds, classes, spec.seed)
    return score, se, None, np.asarray(preds)


def score_on_val(
    session: RunSession,
    source_path: str,
    fit_or_model,
    feature_names: list[str],
    spec,
    y_work: pd.Series,
    target_transform: str = "none",
) -> tuple[float | None, float | None, str | None, np.ndarray | None]:
    return score_on_held_out(
        session,
        session.val_path,
        source_path,
        fit_or_model,
        feature_names,
        spec,
        y_work,
        target_transform=target_transform,
    )


def _preds_path(session: RunSession, table_path: str) -> str:
    stem = os.path.splitext(os.path.basename(table_path))[0]
    return session.ctx.path("probe_preds", f"{stem}.npy")


def _load_preds(session: RunSession, table_path: str) -> np.ndarray | None:
    path = _preds_path(session, table_path)
    if not os.path.exists(path):
        return None
    try:
        return np.load(path)
    except Exception:  # noqa: BLE001
        return None


def _val_order_values(session: RunSession) -> np.ndarray | None:
    if not session.split_on:
        return None
    try:
        val = load_table(session.val_path)
    except Exception:  # noqa: BLE001
        return None
    return val[session.split_on].to_numpy() if session.split_on in val.columns else None


def _difference_interval(session: RunSession, table_path: str, source_rel: str) -> dict:
    parent_path = (
        session.resolve_table(None)
        if source_rel is None
        else os.path.join(session.run_dir, source_rel)
    )
    mine = _load_preds(session, table_path)
    theirs = _load_preds(session, parent_path)
    if mine is None or theirs is None:
        return {}
    try:
        val = load_table(session.val_path)
        spec = session.resolved()
        y_val = val[spec.target]
        labels = sorted(pd.unique(y_val)) if spec.task_type in ("binary", "multiclass") else None
        result = compare_predictions(
            spec.metric,
            y_val,
            mine,
            theirs,
            order_values=_val_order_values(session),
            labels=labels,
            seed=spec.seed,
        )
    except Exception:  # noqa: BLE001
        return {}
    return {"probe_vs_source_interval": result} if result is not None else {}


def _vs_eligible_ancestor(
    session: RunSession, table_path: str, source_rel: str, scored: dict
) -> dict:
    tables = journal.load(session.run_dir).get("tables") or []
    anchor = stop.eligible_ancestor(tables, source_rel)
    if anchor == source_rel:
        interval = scored.get("probe_vs_source_interval")
    else:
        interval = _difference_interval(session, table_path, anchor).get(
            "probe_vs_source_interval"
        )
    if interval is None:
        return {}
    return {"eligible_ancestor": anchor, "probe_vs_eligible_ancestor_interval": interval}


def _source_row(session: RunSession, source_rel: str) -> dict | None:
    j = journal.load(session.run_dir)
    if source_rel != session.rel(session.data_path):
        return next((t for t in (j.get("tables") or []) if t.get("path") == source_rel), None)
    cached = j.get("work_probe")
    if cached and cached.get("probe_score") is not None:
        return cached
    scored = score_table(session, session.data_path)
    journal.set_work_probe(session.run_dir, scored)
    return scored


def _same_feature_matrix(X_new: pd.DataFrame, X_parent: pd.DataFrame) -> bool:
    if X_new.shape != X_parent.shape or list(X_new.columns) != list(X_parent.columns):
        return False
    return bool(X_new.equals(X_parent))


def score_table(
    session: RunSession,
    table_path: str,
    *,
    new_columns: list[str] | None = None,
) -> dict:
    """Score one table with the unified fast early-stopped search ruler. Never raises."""
    spec = session.resolved()
    try:
        df = load_table(table_path)
        X, _ = feature_frame(df, spec.target)
        if X.empty or not len(X.columns):
            return {"probe_score": None, "probe_unavailable": "no numeric feature columns"}
        refusal = refuse_if_unservable(session, table_path, df, list(X.columns))
        if refusal is not None:
            return {
                "probe_score": None,
                "probe_unavailable": refusal["reason"],
                "unservable": True,
                "columns_not_available_at_predict_time": refusal.get(
                    "columns_not_available_at_predict_time"
                ),
                "next": refusal.get("next"),
            }
        y = df[spec.target]
        order = (
            df[session.split_on].to_numpy()
            if session.split_on and session.split_on in df.columns
            else None
        )
        fit = fit_search_ruler(
            X, y, spec.task_type, spec.metric, spec.target_transform, spec.objective, order=order
        )
        score, se, why_not, preds = score_on_val(
            session,
            table_path,
            fit,
            fit.feature_names,
            spec,
            y,
            target_transform=fit.target_transform,
        )
    except Exception as e:  # noqa: BLE001
        return {"probe_score": None, "probe_unavailable": f"{type(e).__name__}: {e}"}

    if score is None:
        return {"probe_score": None, "probe_unavailable": why_not}
    if preds is not None:
        try:
            np.save(_preds_path(session, table_path), np.asarray(preds, dtype=float))
        except Exception:  # noqa: BLE001
            pass

    out: dict = {
        "probe_score": round(score, 6),
        "probe_se": None if se is None else round(se, 6),
        "probe_fit_seconds": fit.fit_seconds,
        "probe_target_transform": fit.target_transform,
        "ruler_rounds": fit.rounds,
    }
    if fit.unfitted_rows:
        out["rows_not_fitted"] = (
            f"{fit.unfitted_rows} rows with a negative target were left out of the "
            "Poisson fit and are not scored"
        )
    gain_summary = summarize_new_column_gains(fit.feature_gains, new_columns)
    if gain_summary is not None:
        out["new_column_gains"] = gain_summary
    if fit.feature_gains:
        ordered_gains = sorted(fit.feature_gains.items(), key=lambda kv: (-kv[1], kv[0]))
        out["top_features"] = {k: round(float(v), 4) for k, v in ordered_gains[:5] if v > 0.0}
        zeros = [k for k, v in ordered_gains if v == 0.0]
        if zeros:
            out["zero_gain_columns"] = zeros[:15]
    return out


def score_and_compare(
    session: RunSession,
    table_path: str,
    source_rel: str,
    *,
    new_columns: list[str] | None = None,
) -> dict:
    """Score a derived table and compare it against its source and nearest eligible ancestor.

    If the model-visible feature matrix ``X`` is identical to ``source_rel`` (for
    example a helper transform that only added string composite keys), inherit the
    parent's ruler score and predictions without spending a fit.
    """
    spec = session.resolved()
    parent_row = _source_row(session, source_rel)

    if parent_row and parent_row.get("probe_score") is not None:
        parent_path = (
            session.data_path
            if source_rel == session.rel(session.data_path)
            else os.path.join(session.run_dir, source_rel)
        )
        try:
            df_new = load_table(table_path)
            df_parent = load_table(parent_path)
            X_new, _ = feature_frame(df_new, spec.target)
            X_parent, _ = feature_frame(df_parent, spec.target)
            if (
                not X_new.empty
                and _same_feature_matrix(X_new, X_parent)
                and refuse_if_unservable(session, table_path, df_new, list(X_new.columns)) is None
            ):
                parent_preds = _preds_path(session, parent_path)
                if os.path.exists(parent_preds):
                    shutil.copy2(parent_preds, _preds_path(session, table_path))
                out = {
                    "probe_score": parent_row["probe_score"],
                    "probe_se": parent_row.get("probe_se"),
                    "probe_fit_seconds": 0.0,
                    "probe_target_transform": parent_row.get(
                        "probe_target_transform", spec.target_transform
                    ),
                    "ruler_rounds": parent_row.get("ruler_rounds"),
                    "probe_vs_source_table": 0.0,
                    "unchanged_features": True,
                }
                out.update(_difference_interval(session, table_path, source_rel))
                out.update(_vs_eligible_ancestor(session, table_path, source_rel, out))
                return out
        except Exception:  # noqa: BLE001 - fall through to normal scoring
            pass

    out = score_table(session, table_path, new_columns=new_columns)
    if out.get("probe_score") is None:
        return out
    before = (parent_row or {}).get("probe_score")
    if before is not None:
        out["probe_vs_source_table"] = gain(out["probe_score"], before, spec.metric)
        out.update(_difference_interval(session, table_path, source_rel))
        out.update(_vs_eligible_ancestor(session, table_path, source_rel, out))
    return out


def progress(session: RunSession) -> dict:
    j = journal.load(session.run_dir)
    metric = (j.get("task") or {}).get("metric") or session.resolved().metric
    return stop.evaluate(
        j.get("tables") or [],
        metric,
        session.stop_policy,
        elapsed_minutes=journal.elapsed_minutes(session.run_dir),
    )


def _global_incumbent(session: RunSession, metric: str) -> tuple[str, float] | None:
    """Best scored table so far (including the raw work table), by search ruler score."""
    j = journal.load(session.run_dir)
    best = stop.best_probe_table(j.get("tables") or [], metric)
    work = j.get("work_probe") or {}
    work_score = work.get("probe_score")
    work_rel = session.rel(session.data_path)
    if best is None:
        return (work_rel, float(work_score)) if work_score is not None else None
    best_path, best_score = best["path"], float(best["probe_score"])
    if work_score is not None and gain(float(work_score), best_score, metric) > 0:
        return (work_rel, float(work_score))
    return (best_path, best_score)


def agent_score_fields(session: RunSession, scored: dict) -> dict:
    """Public ruler fields returned to the agent on every table-creation call."""
    out = {
        k: v
        for k, v in scored.items()
        if k not in ("eligible_ancestor", "probe_vs_eligible_ancestor_interval")
    }
    if scored.get("probe_score") is not None:
        metric = (journal.load(session.run_dir).get("task") or {}).get(
            "metric"
        ) or session.resolved().metric
        incumbent = _global_incumbent(session, metric)
        if incumbent is not None:
            best_path, best_score = incumbent
            out["best_table"] = {"table": best_path, "score": best_score}
            out["vs_best_table"] = gain(float(scored["probe_score"]), best_score, metric)
    out["budget"] = stop.budget_line(progress(session))
    return out
