"""Read-only diagnostics: fast CV-free data exploration, cached OOF residuals, and journal queries."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from ..cv import make_folds
from ..io import load_table, save_parquet
from ..metrics import greater_is_better
from ..models import train_cv
from ..sandbox import run_readonly
from . import journal
from .ruler import (
    RULER_MODEL_TYPE,
    RULER_SEED,
    SEARCH_RULER_PARAMS,
    feature_frame,
    fold_order,
)
from .session import RunSession


def explore_data(
    session: RunSession,
    code: str,
    table: str | None = None,
    timeout: float | None = None,
) -> dict:
    """Fast, CV-free read-only code over a training table's rows (including target).

    Nothing computed here is persisted or can become a model feature; the summary
    is returned to guide feature hypotheses (distributions, missingness, group
    cardinalities, target relationships). Never touches validation or holdout rows.
    """
    path = session.resolve_table(table)
    df = load_table(path)
    out = run_readonly({"df": df}, code, func_name="explore", timeout=timeout)
    res = {"table": session.rel(path), "result": out["result"]}
    if out["stdout"]:
        res["stdout"] = out["stdout"]
    return res


def _residual_frame(
    df: pd.DataFrame,
    oof: pd.DataFrame,
    y: pd.Series,
    task_type: str,
    n_splits: int,
    seed: int,
    order=None,
    embargo: float | None = None,
) -> pd.DataFrame:
    out = df.copy()
    values = oof.to_numpy()
    if task_type == "regression":
        out["oof_pred"] = values[:, 0]
        out["residual"] = y.to_numpy() - out["oof_pred"]
    elif task_type == "binary":
        classes = sorted(pd.unique(y))
        out["oof_pred"] = values[:, 0]
        out["residual"] = (y.to_numpy() == classes[-1]).astype(float) - out["oof_pred"]
    else:
        classes = sorted(pd.unique(y))
        for i, cls in enumerate(classes):
            out[f"oof_pred_{cls}"] = values[:, i]
        out["oof_pred_label"] = [classes[i] for i in values.argmax(axis=1)]
        out["p_true"] = [values[r, classes.index(c)] for r, c in enumerate(y)]
        out["correct"] = out["oof_pred_label"].to_numpy() == y.to_numpy()

    fold = np.full(len(out), -1, dtype=int)
    for i, (_, va) in enumerate(
        make_folds(
            y, task_type, n_splits=n_splits, seed=seed, order=order, embargo=embargo
        )
    ):
        fold[va] = i
    out["fold"] = fold
    return out


def _oof_cache_path(session: RunSession, table_path: str) -> str:
    stem = os.path.splitext(os.path.basename(table_path))[0]
    return session.ctx.path("oof_cache", f"{stem}.parquet")


def explore_residuals(
    session: RunSession,
    code: str,
    table: str | None = None,
    timeout: float | None = None,
) -> dict:
    """Read-only code over a table's rows plus cached out-of-fold ruler residuals."""
    spec = session.resolved()
    path = session.resolve_table(table)
    df = load_table(path)
    X, _ = feature_frame(df, spec.target)
    if X.shape[1] == 0:
        raise ValueError(
            "no numeric feature columns on this table, so there is no model to "
            "take residuals from; build features first"
        )
    y = df[spec.target]
    order = fold_order(session, df)
    cache = _oof_cache_path(session, path)
    if os.path.exists(cache):
        oof = load_table(cache)
    else:
        folds = make_folds(
            y,
            spec.task_type,
            n_splits=spec.n_splits,
            seed=spec.seed,
            order=order,
            embargo=spec.embargo,
        )
        # Use the search ruler's stopped rounds on this table if available, else 200.
        j = journal.load(session.run_dir)
        rel = session.rel(path)
        t_row = next((t for t in (j.get("tables") or []) if t.get("path") == rel), None)
        rounds = (t_row or {}).get("ruler_rounds") or 200
        params = {**SEARCH_RULER_PARAMS, "n_estimators": int(rounds)}
        result = train_cv(
            X,
            y,
            folds,
            spec.task_type,
            spec.metric,
            model_type=RULER_MODEL_TYPE,
            params=params,
            seed=RULER_SEED,
            target_transform=spec.target_transform,
            objective=spec.objective,
            time_budget_s=session.fit_time_budget_s,
        )
        oof = (
            pd.DataFrame({"oof_pred": result.oof})
            if result.oof.ndim == 1
            else pd.DataFrame(
                result.oof, columns=[f"oof_pred_{c}" for c in range(result.oof.shape[1])]
            )
        )
        save_parquet(oof, cache)

    frame = _residual_frame(
        df,
        oof,
        y,
        spec.task_type,
        spec.n_splits,
        spec.seed,
        order=order,
        embargo=spec.embargo,
    )
    out = run_readonly({"df": frame}, code, func_name="explore", timeout=timeout)
    res = {"table": session.rel(path), "result": out["result"]}
    if out["stdout"]:
        res["stdout"] = out["stdout"]
    return res


_TABLE_COLUMNS = [
    "id",
    "path",
    "method",
    "source_table",
    "n_columns",
    "columns",
    "code",
    "n_dropped",
    "probe_score",
    "probe_se",
    "ruler_rounds",
    "probe_vs_source_table",
    "probe_vs_source_se",
    "probe_vs_source_mode",
    "probe_vs_source_sign_stable",
    "unchanged_features",
    "top_features",
    "zero_gain_columns",
]


def _interval_columns(t: dict) -> dict:
    rec = t.get("probe_vs_source_interval") or {}
    se = rec.get("paired_se") if rec.get("mode") == "paired_bootstrap" else rec.get("block_sd")
    return {
        "probe_vs_source_se": se,
        "probe_vs_source_mode": rec.get("mode"),
        "probe_vs_source_sign_stable": rec.get("sign_stable"),
    }


def _journal_frames(session: RunSession) -> dict:
    j = journal.load(session.run_dir)
    tables = pd.DataFrame(
        [
            {
                "id": t.get("id"),
                "path": t.get("path"),
                "method": t.get("method"),
                "source_table": t.get("source_table"),
                "n_columns": len(t.get("new_columns") or []),
                "columns": t.get("new_columns") or [],
                "code": t.get("code"),
                "n_dropped": t.get("n_dropped"),
                "probe_score": t.get("probe_score"),
                "probe_se": t.get("probe_se"),
                "ruler_rounds": t.get("ruler_rounds"),
                "probe_vs_source_table": t.get("probe_vs_source_table"),
                "unchanged_features": bool(t.get("unchanged_features", False)),
                "top_features": t.get("top_features") or {},
                "zero_gain_columns": t.get("zero_gain_columns") or [],
                **_interval_columns(t),
            }
            for t in j.get("tables") or []
        ],
        columns=_TABLE_COLUMNS,
    )
    notes = pd.DataFrame(j.get("log") or [])
    run = {
        "task": j.get("task"),
        "split": j.get("split"),
        "stop": j.get("stop"),
        "work_probe": j.get("work_probe"),
        "best": j.get("best"),
        "baseline": j.get("baseline"),
        "higher_is_better": (
            greater_is_better(j["task"]["metric"]) if j.get("task") else None
        ),
    }
    return {"tables": tables, "notes": notes, "run": run}


def explore_journal(session: RunSession, code: str, timeout: float | None = None) -> dict:
    """Read-only code over this run's table history (``tables``, ``notes``, ``run``)."""
    frames = _journal_frames(session)
    out = run_readonly(frames, code, func_name="explore", timeout=timeout)
    result = {"result": out["result"]}
    if out["stdout"]:
        result["stdout"] = out["stdout"]
    return result
