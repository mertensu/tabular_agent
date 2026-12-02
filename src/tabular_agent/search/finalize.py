"""Single unified finalizer: select winner -> fit high-capacity LightGBM -> 0092 refit -> bundle + report."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil

import joblib
import numpy as np
import pandas as pd

from ..features import input_dtypes, refit_lineage, save_bundle
from ..io import load_table, save_parquet
from ..metrics import greater_is_better
from ..models import _make_model, fit_final_model
from ..reporting import (
    build_report,
    build_report_data,
    describe_feature_rows,
    shipped_holdout,
    work_fit_holdout,
    write_reports,
)
from . import journal, stop
from .ruler import (
    FINAL_FIT_PARAMS,
    RULER_MODEL_TYPE,
    RULER_SEED,
    feature_frame,
    fit_final_ruler,
    gain,
    lineage_path,
    load_lineage,
    progress,
    refuse_if_unservable,
    run_streams,
    score_on_held_out,
    score_on_val,
    score_table,
)
from .session import RunSession

REFIT_DIR = "refit"
REFIT_ID = "shipped_refit"

_TOOL_OF_METHOD = {
    "group_stats": "fit_group_stats",
    "history": "fit_history",
    "stream_aggregate": "fit_stream_aggregate",
    "future_window": "fit_future_covariate_window",
    "filter": "filter_rows",
    "transform": "transform_features",
    "compose": "compose_tables",
    "prune": "prune_steps",
}


def _table_kind(t: dict) -> str | None:
    return "encoding" if t.get("encoded_columns") is not None else t.get("method")


def _table_steps(tables: list[dict], table: dict | None) -> list[str]:
    by_path = {t.get("path"): t for t in tables}
    steps, node = [], table
    while node is not None:
        steps.append(f"{node['id']}: {_table_kind(node)}")
        node = by_path.get(node.get("source_table"))
    return list(reversed(steps))


def _shipped_table(j: dict, table_rel: str) -> dict:
    tables = j.get("tables") or []
    node = next((t for t in tables if t.get("path") == table_rel), None)
    return {"table": node["id"] if node else "work", "steps": _table_steps(tables, node)}


def _best_table_path(session: RunSession, run_journal: dict) -> str:
    """Choose the winning table directly from search-ruler scores using 0094's rule."""
    metric = (run_journal.get("task") or {}).get("metric") or session.resolved().metric
    work_rel = session.rel(session.data_path)
    tables = list(run_journal.get("tables") or [])
    winner = stop.best_table(tables, metric)
    if winner is None:
        return work_rel
    work_score = (run_journal.get("work_probe") or {}).get("probe_score")
    if work_score is not None and gain(winner["probe_score"], work_score, metric) <= 0:
        return work_rel
    return winner["path"]


def _input_dtypes(session: RunSession) -> dict[str, str]:
    return input_dtypes(load_table(session.data_path), exclude=[session.resolved().target])


def _refit_for_shipping(
    session: RunSession,
    table_rel: str,
    feature_names: list[str],
    params: dict,
    target_transform: str,
) -> dict:
    """Refit the winning table's lineage and single LightGBM model on train + val (0092)."""
    spec = session.resolved()
    path = session.resolve_table(table_rel)
    rows = pd.concat(
        [load_table(session.data_path), load_table(session.val_path)],
        ignore_index=True,
    )
    table, pipeline = refit_lineage(
        load_lineage(path, spec.task_type),
        rows,
        spec,
        order=session.split_on,
        streams=run_streams(session),
    )
    missing = [c for c in feature_names if c not in table.columns]
    if missing:
        raise ValueError(f"the refitted lineage did not produce {missing[:5]}")
    model = fit_final_model(
        table[list(feature_names)],
        table[spec.target],
        spec.task_type,
        spec.metric,
        model_type=RULER_MODEL_TYPE,
        params=params,
        seed=RULER_SEED,
        target_transform=target_transform,
        objective=spec.objective,
    )
    out_path = session.ctx.path(REFIT_DIR, os.path.basename(path))
    save_parquet(table, out_path)
    with open(lineage_path(out_path), "w") as f:
        json.dump(pipeline.to_dict(), f, indent=2)
    return {
        "table": session.rel(out_path),
        "path": out_path,
        "pipeline": pipeline,
        "model": model,
        "n_rows": int(len(table)),
    }


def _score_holdout(
    session: RunSession,
    path: str,
    fit,
    baseline_model,
    spec,
    y_work: pd.Series,
    exp_id: str,
    val_score: float,
) -> dict | None:
    """Score the train-only final fit and baseline once on the sealed holdout slice."""
    holdout_path = session.holdout_path
    if holdout_path is None:
        return None
    entry: dict = {
        "experiment_id": exp_id,
        "model_type": RULER_MODEL_TYPE,
        "val_score": val_score,
        "selected": True,
        "shipped": True,
    }
    try:
        score, se, why_not, _ = score_on_held_out(
            session,
            holdout_path,
            path,
            fit,
            fit.feature_names,
            spec,
            y_work,
            target_transform=fit.target_transform,
        )
        baseline, _, _, _ = score_on_held_out(
            session,
            holdout_path,
            path,
            baseline_model,
            fit.feature_names,
            spec,
            y_work,
            target_transform="none",
        )
    except Exception as e:  # noqa: BLE001
        score, se, baseline, why_not = None, None, None, f"{type(e).__name__}: {e}"
    if score is None:
        entry["holdout_unavailable"] = why_not
    else:
        entry["holdout_score"] = round(score, 6)
        entry["holdout_se"] = None if se is None else round(se, 6)
        entry["optimism"] = gain(val_score, score, spec.metric)
    return {
        "n_rows": len(load_table(holdout_path)),
        "scores": [entry],
        "baseline_holdout_score": None if baseline is None else round(baseline, 6),
    }


def _score_refit_on_holdout(
    session: RunSession,
    refit: dict,
    feature_names: list[str],
    work_entry: dict | None,
    target_transform: str,
) -> dict | None:
    holdout_path = session.holdout_path
    if holdout_path is None:
        return None
    spec = session.resolved()
    entry: dict = {
        "experiment_id": REFIT_ID,
        "model_type": RULER_MODEL_TYPE,
        "fitted_on": "work+validation",
        "n_rows_fitted": refit["n_rows"],
        "training_table": refit["table"],
    }
    try:
        score, se, why_not, _ = score_on_held_out(
            session,
            holdout_path,
            refit["path"],
            refit["model"],
            feature_names,
            spec,
            load_table(refit["path"])[spec.target],
            target_transform=target_transform,
        )
    except Exception as e:  # noqa: BLE001
        score, se, why_not = None, None, f"{type(e).__name__}: {e}"
    if score is None:
        entry["holdout_unavailable"] = why_not
        return entry
    entry["holdout_score"] = round(score, 6)
    entry["holdout_se"] = None if se is None else round(se, 6)
    if work_entry is not None and work_entry.get("holdout_score") is not None:
        entry["vs_work_fit"] = gain(score, work_entry["holdout_score"], spec.metric)
    return entry


def run_inventory(session: RunSession) -> dict | None:
    """Overview of what the run built, returned once on the agent's first finalize call."""
    state = journal.stop_state(session.run_dir)
    if state.get("finalized") or state.get("inventory_shown") or progress(session)["should_stop"]:
        return None
    j = journal.load(session.run_dir)
    tables = j.get("tables") or []
    metric = (j.get("task") or {}).get("metric") or session.resolved().metric

    def _row_gain(t):
        interval = (
            t.get("probe_vs_eligible_ancestor_interval")
            or t.get("probe_vs_source_interval")
            or {}
        )
        return interval.get("gain")

    winner = stop.best_table(tables, metric)
    steps = _table_steps(tables, winner)

    kinds: dict[str, dict] = {}
    for t in tables:
        k = _table_kind(t)
        slot = kinds.setdefault(k, {"built": 0, "passed": 0})
        slot["built"] += 1
        slot["passed"] += int(stop._has_demonstrated_gain(t))

    sources = {t.get("source_table") for t in tables}
    loose_ends = [
        {
            "table": t["id"],
            "kind": _table_kind(t),
            "built_on": os.path.splitext(os.path.basename(t.get("source_table") or ""))[0],
            "gain": _row_gain(t),
        }
        for t in tables
        if stop._has_demonstrated_gain(t)
        and t.get("path") not in sources
        and (winner is None or t["id"] != winner["id"])
    ]

    used = {_table_kind(t) for t in tables}
    available = {"fit_encoding", "fit_group_stats", "filter_rows", "transform_features"}
    if session.split_on is not None:
        available.add("fit_history")
        if session.streams:
            available.add("fit_stream_aggregate")
        if session.future_known:
            available.add("fit_future_covariate_window")
    called = {_TOOL_OF_METHOD.get(k, "fit_encoding") for k in used if k}
    journal.mark_inventory_shown(session.run_dir)
    return {
        "finalized": False,
        "would_ship": {"table": winner["id"] if winner else "work", "steps": steps},
        "tables_by_kind": kinds,
        "passed_but_not_built_on": loose_ends,
        "tools_never_called": sorted(available - called),
        "note": (
            "Nothing was finalized yet. If any passed loose-end branches are worth "
            "combining with `compose_tables`, do so now; otherwise call `finalize_run` "
            "again to package the winning table."
        ),
    }


@contextlib.contextmanager
def _finalize_lock(session: RunSession):
    path = os.path.join(session.run_dir, ".finalize.lock")
    os.makedirs(session.run_dir, exist_ok=True)
    with open(path, "w") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("this run is already finalizing") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def finalize_run(session: RunSession) -> dict:
    """Package the winning feature pipeline + high-capacity LightGBM bundle and reports."""
    roots = [
        os.path.join(session.run_dir, "experiments"),
        os.path.join(session.run_dir, "bundle"),
    ]
    before = {
        root: set(os.listdir(root)) if os.path.isdir(root) else set()
        for root in roots
    }
    reports = [
        os.path.join(session.run_dir, "run_report.md"),
        os.path.join(session.run_dir, "run_report.json"),
    ]
    existed = {p: os.path.exists(p) for p in reports}
    with _finalize_lock(session):
        try:
            return _finalize_unlocked(session)
        except Exception:
            for root in roots:
                if not os.path.isdir(root):
                    continue
                for name in set(os.listdir(root)) - before[root]:
                    p = os.path.join(root, name)
                    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
            for p, had in existed.items():
                if not had and os.path.exists(p):
                    os.remove(p)
            raise


def _finalize_unlocked(session: RunSession) -> dict:
    if journal.stop_state(session.run_dir).get("finalized"):
        raise ValueError("this run has already been finalized")

    j = journal.load(session.run_dir)
    if not j.get("task"):
        from .tools import inspect_data

        inspect_data(session)
        j = journal.load(session.run_dir)
    if not (j.get("work_probe") or {}).get("probe_score"):
        journal.set_work_probe(session.run_dir, score_table(session, session.data_path))
        j = journal.load(session.run_dir)

    spec = session.resolved()
    table_rel = _best_table_path(session, j)
    path = session.resolve_table(table_rel)
    df = load_table(path)
    X, _ = feature_frame(df, spec.target)
    if X.empty or not len(X.columns):
        raise ValueError("nothing to finalize: no numeric feature columns")
    refusal = refuse_if_unservable(session, path, df, list(X.columns))
    if refusal is not None:
        raise ValueError(refusal["reason"])
    y = df[spec.target]

    order = (
        df[session.split_on].to_numpy()
        if session.split_on and session.split_on in df.columns
        else None
    )
    fit = fit_final_ruler(
        X, y, spec.task_type, spec.metric, spec.target_transform, spec.objective, order=order
    )
    ship_params = {**FINAL_FIT_PARAMS, "n_estimators": fit.rounds}

    val_score, val_se, unavailable, _ = score_on_val(
        session, path, fit, fit.feature_names, spec, y, target_transform=fit.target_transform
    )
    if val_score is None:
        raise ValueError(f"nothing to finalize: {unavailable}")
    val_score = round(float(val_score), 6)
    val_se = None if val_se is None else round(float(val_se), 6)

    baseline_model = _make_model("baseline", spec.task_type, {}, spec.seed, spec.metric)
    baseline_model.fit(X, y)
    baseline_score, _, baseline_unavailable, _ = score_on_val(
        session, path, baseline_model, list(X.columns), spec, y, target_transform="none"
    )
    if baseline_score is None:
        raise ValueError(f"baseline could not be evaluated: {baseline_unavailable}")
    baseline_score = round(float(baseline_score), 6)

    baseline_row = {
        "id": "baseline",
        "model_type": "baseline",
        "metric": spec.metric,
        "source_table": table_rel,
        "val_score": baseline_score,
        "artifact_path": "",
    }

    exp_id = journal.next_experiment_id(session.run_dir)
    exp_dir = os.path.dirname(session.ctx.path("experiments", exp_id, "_"))
    joblib.dump(fit.model, os.path.join(exp_dir, "final_model.joblib"))
    meta = {
        "id": exp_id,
        "model_type": RULER_MODEL_TYPE,
        "params": dict(ship_params),
        "seed": RULER_SEED,
        "target_transform": fit.target_transform,
        "task_type": spec.task_type,
        "metric": spec.metric,
        "val_score": val_score,
        "val_se": val_se,
        "fit_seconds": fit.fit_seconds,
        "feature_names": list(fit.feature_names),
        "target": spec.target,
        "source_table": table_rel,
    }
    with open(os.path.join(exp_dir, "meta.json"), "w") as handle:
        json.dump(meta, handle, indent=2)
    model_row = {
        "id": exp_id,
        "model_type": RULER_MODEL_TYPE,
        "params": dict(ship_params),
        "target_transform": fit.target_transform,
        "features": list(fit.feature_names),
        "source_table": table_rel,
        "metric": spec.metric,
        "val_score": val_score,
        "val_se": val_se,
        "fit_seconds": fit.fit_seconds,
        "artifact_path": session.rel(exp_dir),
    }

    holdout = _score_holdout(
        session, path, fit, baseline_model, spec, y, exp_id, val_score
    )

    pipeline = load_lineage(path, spec.task_type)
    ship_model, ship_pipeline, ship_table = fit.model, pipeline, table_rel
    try:
        refit = _refit_for_shipping(
            session, table_rel, fit.feature_names, ship_params, fit.target_transform
        )
        ship_model, ship_pipeline, ship_table = (
            refit["model"],
            refit["pipeline"],
            refit["table"],
        )
        refit_record = {
            "fitted_on": "work+validation",
            "n_rows": refit["n_rows"],
            "training_table": refit["table"],
            "refit_of": [exp_id],
        }
    except Exception as e:  # noqa: BLE001
        refit = None
        refit_record = {"fitted_on": "work", "refit_unavailable": f"{type(e).__name__}: {e}"}

    if holdout is not None:
        holdout[REFIT_ID] = (
            _score_refit_on_holdout(
                session, refit, fit.feature_names, holdout["scores"][0], fit.target_transform
            )
            if refit is not None
            else {"experiment_id": REFIT_ID, **refit_record}
        )
        journal.set_holdout(session.run_dir, holdout)

    bundle_dir = save_bundle(
        session.ctx,
        ship_pipeline,
        ship_model,
        fit.feature_names,
        spec.task_type,
        fit.target_transform,
        training_table=ship_table,
        objective=spec.objective,
        fitted_on=refit_record,
        input_dtypes=_input_dtypes(session),
    )

    j = journal.load(session.run_dir)
    credit = journal.attribution(j, table_rel)
    split = j.get("split") or {}
    text = build_report(
        task_type=spec.task_type,
        metric=spec.metric,
        selection_score=val_score,
        baseline_score=baseline_score,
        feature_names=fit.feature_names,
        model_type=RULER_MODEL_TYPE,
        model_rounds=fit.rounds,
        selected_table=table_rel,
        split=split,
        attribution=credit,
        val_se=val_se,
        holdout=holdout,
        fitted_on=refit_record,
    )
    report_data = build_report_data(
        task_type=spec.task_type,
        metric=spec.metric,
        selection_score=val_score,
        baseline_score=baseline_score,
        feature_names=fit.feature_names,
        model_type=RULER_MODEL_TYPE,
        model_rounds=fit.rounds,
        selected_table=table_rel,
        split=split,
        holdout=holdout,
        val_se=val_se,
        attribution=credit,
        feature_catalog=describe_feature_rows(
            ship_pipeline, fit.feature_names, input_columns=session.serving_columns
        ),
        serving_contract={
            "target": spec.target,
            "serving_columns": session.serving_columns or [],
            "required_streams": list(ship_pipeline.required_streams()),
        },
        fitted_on=refit_record,
    )
    report_paths = write_reports(session.ctx, text, report_data)
    journal.append_experiments(session.run_dir, [baseline_row, model_row])
    journal.record_terminal_selection(
        session.run_dir,
        {
            "ruler": {"model_type": RULER_MODEL_TYPE, "early_stopped": True},
            "table": table_rel,
            "chosen": _shipped_table(j, table_rel)["table"],
            "final_rounds": fit.rounds,
            "val_score": val_score,
            "feature_gains": fit.feature_gains,
        },
    )
    journal.mark_finalized(session.run_dir)

    shipped = shipped_holdout(holdout)
    work_fit = work_fit_holdout(holdout)
    return {
        "shipped_table": _shipped_table(j, table_rel),
        "best_experiment_id": exp_id,
        "model_type": RULER_MODEL_TYPE,
        "rounds": fit.rounds,
        "metric": spec.metric,
        "val_score": val_score,
        "baseline_score": baseline_score,
        **(
            {}
            if shipped is None
            else {
                "holdout_score": shipped["holdout_score"],
                "work_fit_holdout_score": (work_fit or {}).get("holdout_score"),
                "optimism": (work_fit or {}).get("optimism"),
            }
        ),
        "fitted_on": refit_record,
        "bundle_dir": session.rel(bundle_dir),
        "report_path": session.rel(report_paths["markdown"]),
        "report_json_path": session.rel(report_paths["json"]),
        **(
            {"required_streams": ship_pipeline.required_streams()}
            if ship_pipeline.required_streams()
            else {}
        ),
        "unmeasured_tables": [item["table"] for item in credit if not item["measured"]],
    }
