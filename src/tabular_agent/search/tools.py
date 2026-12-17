"""Feature-building tools for the search agent.

Every tool writes a new immutable table under ``tables/`` plus its replayable
``.pipeline.json`` lineage, scores it with the unified fast early-stopped ruler,
and returns a compact JSON-able summary with free split-gain feedback.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from ..cv import make_folds
from ..features import (
    STREAM_STATS,
    TARGET_STATS,
    Pipeline,
    StreamAggregateEncoder,
    _clean_windows,
    conform_input_dtypes,
    fit_encoding as _fit_encoding,
    fit_future_covariate_window as _fit_future_covariate_window,
    fit_group_stats as _fit_group_stats,
    fit_history as _fit_history,
    fit_stream_aggregate as _fit_stream_aggregate,
    input_dtypes,
    refit_lineage,
    select_rows,
    to_periods,
    transform_features as _transform_features,
)
from ..inspect import profile_dataframe, profile_stream
from ..io import load_table, save_parquet
from ..metrics import describe_metric, greater_is_better
from ..sandbox import SandboxError, run_transform
from . import journal, stop
from .finalize import finalize_run
from .ruler import (
    agent_score_fields,
    feature_frame,
    fold_order,
    lineage_path,
    load_lineage,
    not_producible_at_predict_time,
    progress,
    run_streams,
    score_and_compare,
    streams_as_issued,
    unavailable_at_predict_time,
)
from .session import RunSession

MAX_REPORTED_COLUMNS = 100
MIN_FILTERED_ROWS = 10
SERVING_MISSING_JUMP = 0.1


def _refuse_if_finished(session: RunSession, force: bool = False) -> dict | None:
    status = progress(session)
    if journal.stop_state(session.run_dir).get("finalized"):
        raise RuntimeError(
            "this run is finished: the harness has already packaged it and will not "
            "build on it again"
        )
    if not status["should_stop"] and not force:
        return None

    refusals = journal.record_refusal(session.run_dir)
    policy = session.stop_policy
    finalized = journal.stop_state(session.run_dir).get("finalized")

    if refusals >= policy.max_refusals and not finalized:
        final = finalize_run(session)
        return {
            "refused": True,
            "reason": status["reason"],
            "harness_finalized": True,
            "note": (
                "Asked to keep building after the budget ended, so the harness "
                "finalized the run. Report what you found and stop."
            ),
            **final,
        }
    if finalized:
        raise RuntimeError(f"this run is finished ({status['reason']})")

    return {
        "refused": True,
        "reason": status["reason"],
        "n_tables": status["n_tables"],
        "since_improvement": status["since_improvement"],
        "next": "finalize_run",
        "note": stop.advisory(status),
    }


def _join_new_columns(df: pd.DataFrame, features: pd.DataFrame, source_rel: str) -> pd.DataFrame:
    """Join derived columns onto ``df`` with a clear error instead of pandas' overlap crash."""
    overlap = [c for c in features.columns if c in df.columns]
    if overlap:
        raise ValueError(
            f"column(s) {overlap} already exist on {source_rel}; pass only new "
            "columns/stats/windows or branch from an earlier table."
        )
    return df.join(features)


def _temporal_bounds(session: RunSession, df: pd.DataFrame, spec) -> dict | None:
    """Compute fold reach and prefix lengths once upfront for ordered/forecast runs."""
    order = session.split_on
    if not order or order not in df.columns:
        return None
    try:
        folds = make_folds(
            df[spec.target],
            spec.task_type,
            n_splits=spec.n_splits,
            seed=spec.seed,
            order=df[order].to_numpy(),
            embargo=spec.embargo,
        )
        periods = to_periods(df[order])
    except Exception:  # noqa: BLE001
        return None
    reaches = [
        float(np.nanmax(periods[va]) - np.nanmax(periods[tr]))
        for tr, va in folds
        if len(tr) and len(va)
    ]
    prefixes = [
        float(np.nanmax(periods[tr]) - np.nanmin(periods[tr]))
        for tr, _ in folds
        if len(tr)
    ]
    if not reaches or not prefixes:
        return None
    fold_reach = round(max(reaches), 3)
    shortest_prefix = round(min(prefixes), 3)
    longest_prefix = round(max(prefixes), 3)
    bounds: dict = {
        "order_column": order,
        "fold_reach": fold_reach,
        "shortest_training_prefix": shortest_prefix,
        "longest_training_prefix": longest_prefix,
    }
    if spec.forecast_horizon is not None:
        bounds["forecast_horizon"] = spec.forecast_horizon
    if spec.embargo is not None:
        bounds["embargo"] = spec.embargo
    eff_horizon = spec.effective_history_horizon
    if eff_horizon is not None:
        bounds["min_history_window"] = round(max(float(eff_horizon), fold_reach), 3)
    if spec.forecast_length is not None:
        bounds["forecast_length"] = spec.forecast_length
    return bounds


def _profile_streams(session: RunSession, df: pd.DataFrame) -> dict:
    out = {}
    for name in session.stream_names():
        spec = session.stream_spec(name)
        out[name] = profile_stream(
            load_table(session.stream_path(name)),
            event_time=spec["event_time"],
            observed_at=spec["observed_at"],
            table_columns=list(df.columns),
            notes=spec.get("notes"),
        )
    return out


def inspect_data(session: RunSession, table: str | None = None) -> dict:
    """Profile a table and pin down task type, metric, serving contract, and notes."""
    path = session.resolve_table(table)
    df = load_table(path)
    spec = session.resolved()
    prof = profile_dataframe(df, target=spec.target, column_notes=spec.column_notes)

    _, dropped = feature_frame(df, spec.target)
    journal.set_task(
        session.run_dir,
        target=spec.target,
        task_type=spec.task_type,
        metric=spec.metric,
        objective=spec.objective,
    )
    journal.set_split(session.run_dir, session.split_record())
    journal.set_streams(session.run_dir, session.stream_record())

    unavailable = unavailable_at_predict_time(session, df)
    streams = _profile_streams(session, df)
    temporal = _temporal_bounds(session, df, spec)
    columns = prof["columns"]
    truncated = len(columns) > MAX_REPORTED_COLUMNS
    shown = dict(list(columns.items())[:MAX_REPORTED_COLUMNS])

    return {
        "table": session.rel(path),
        "n_rows": prof["n_rows"],
        "n_cols": prof["n_cols"],
        "task_type": spec.task_type,
        "metric": spec.metric,
        "higher_is_better": greater_is_better(spec.metric),
        "metric_measures": describe_metric(spec.metric),
        **(
            {
                "objective": (
                    "poisson: every model fits the expected count with a Poisson loss; "
                    "target_transform is fixed at 'none', and negative-target rows are skipped"
                )
            }
            if spec.objective == "poisson"
            else {}
        ),
        "n_splits": spec.n_splits,
        "target": prof.get("target"),
        "columns": shown,
        "columns_truncated": truncated,
        "non_numeric_columns": dropped,
        **({"columns_not_available_at_predict_time": unavailable} if unavailable else {}),
        **({"temporal_bounds": temporal} if temporal else {}),
        **(
            {
                "future_known_columns": list(session.future_known),
                "future_known_note": (
                    "These serving columns are declared known across the forecast horizon; "
                    "use fit_future_covariate_window before any filter_rows step."
                ),
            }
            if session.future_known
            else {}
        ),
        **(
            {
                "streams": streams,
                "streams_note": (
                    "Second inputs at a finer grain; aggregate them with fit_stream_aggregate "
                    "at leads >= forecast_horizon."
                ),
            }
            if streams
            else {}
        ),
        **({"about_this_data": spec.notes} if spec.notes else {}),
        "note": (
            "Non-numeric columns are ignored by models until encoded with fit_encoding "
            "(method='categorical', 'frequency', 'ordinal', or 'target')."
            if dropped
            else "All feature columns are numeric or categorical and usable as-is."
        ),
    }


def _flatten_column_specs(columns: list) -> list[str]:
    flat: list[str] = []
    for item in columns:
        if isinstance(item, str):
            flat.append(item)
        elif isinstance(item, (list, tuple)):
            flat.extend(str(c) for c in item)
        else:
            flat.append(str(item))
    return flat


def fit_encoding(
    session: RunSession,
    columns: list,
    method: str = "frequency",
    table: str | None = None,
    categories: dict[str, list] | None = None,
    smoothing: float = 10.0,
    stats: list[str] | None = None,
) -> dict:
    """Encode single or composite categorical columns into a new feature table."""
    refusal = _refuse_if_finished(session)
    if refusal is not None:
        return refusal

    path = session.resolve_table(table)
    spec = session.resolved()
    df = load_table(path)

    has_composite = any(isinstance(c, (list, tuple)) for c in columns)
    if has_composite and method not in ("target", "frequency"):
        raise ValueError(
            f"composite keys in columns are supported for method='target' and "
            f"method='frequency' only (got method={method!r})"
        )

    referenced = _flatten_column_specs(columns)
    missing = [c for c in referenced if c not in df.columns]
    if missing:
        raise ValueError(f"columns not in {session.rel(path)}: {missing}")
    if spec.target in referenced:
        raise ValueError(f"refusing to encode the target column {spec.target!r} as a feature")

    if stats and method != "target":
        raise ValueError(
            f"stats={list(stats)} applies to method='target' only; use fit_group_stats "
            "for per-group statistics of another column."
        )

    kwargs: dict = {"smoothing": smoothing, "categories": categories}
    if method == "target":
        if stats is not None:
            unknown = [s for s in stats if s not in TARGET_STATS]
            if unknown:
                raise ValueError(
                    f"unknown target statistic(s) {unknown}; use one or more of {list(TARGET_STATS)}"
                )
            kwargs["stats"] = list(stats) or ["mean"]
        y = df[spec.target]
        kwargs["y"] = y
        kwargs["folds"] = make_folds(
            y,
            spec.task_type,
            n_splits=spec.n_splits,
            seed=spec.seed,
            order=fold_order(session, df),
            embargo=spec.embargo,
        )
    train_features, encoder = _fit_encoding(df, columns, method, **kwargs)

    out = _join_new_columns(df, train_features, session.rel(path))
    table_id = journal.next_table_id(session.run_dir)
    out_path = session.ctx.path("tables", f"{table_id}.parquet")
    save_parquet(out, out_path)

    lineage = load_lineage(path, spec.task_type)
    lineage.add_encoder(encoder)
    with open(lineage_path(out_path), "w") as f:
        json.dump(lineage.to_dict(), f, indent=2)

    new_columns = list(train_features.columns)
    scored = score_and_compare(session, out_path, session.rel(path), new_columns=new_columns)
    row = {
        "id": table_id,
        "path": session.rel(out_path),
        "source_table": session.rel(path),
        "method": method,
        "encoded_columns": list(columns),
        "new_columns": new_columns,
        "n_steps": len(lineage.steps),
        **scored,
    }
    if method == "target":
        row["target_stats"] = list(encoder.stats)
    journal.append_table(session.run_dir, row)

    _, still_dropped = feature_frame(out, spec.target)
    return {
        "table": row["path"],
        "method": method,
        "new_columns": new_columns,
        "n_rows": int(len(out)),
        "source_table": row["source_table"],
        "non_numeric_columns": still_dropped,
        **agent_score_fields(session, scored),
    }


def fit_group_stats(
    session: RunSession,
    by: list[str],
    value: str,
    stat: str = "mean",
    table: str | None = None,
    stats: list[str] | None = None,
    relative: list[str] | None = None,
) -> dict:
    """Out-of-fold per-group summary statistic(s) (and optional diff/ratio/zscore) of a non-target column."""
    refusal = _refuse_if_finished(session)
    if refusal is not None:
        return refusal

    path = session.resolve_table(table)
    spec = session.resolved()
    df = load_table(path)

    by = list(by)
    missing = [c for c in [*by, value] if c not in df.columns]
    if missing:
        raise ValueError(f"columns not in {session.rel(path)}: {missing}")
    if value == spec.target:
        raise ValueError(
            f"{value!r} is the target column. Use fit_encoding(columns=[{by!r}], "
            "method='target', stats=...) for per-group target statistics."
        )
    if spec.target in by:
        raise ValueError(f"refusing to group by the target column {spec.target!r}")
    unavailable_keys = not_producible_at_predict_time(session, path, by)
    if unavailable_keys:
        raise ValueError(
            f"cannot group by {unavailable_keys}: these columns will not exist at predict time."
        )
    value_unavailable = bool(not_producible_at_predict_time(session, path, [value]))
    if relative and value_unavailable:
        raise ValueError(
            f"cannot compute relative group features {list(relative)} of {value!r} because "
            f"{value!r} will not exist at predict time. Omit relative to emit stored group "
            "statistics only."
        )

    folds = make_folds(
        df[spec.target],
        spec.task_type,
        n_splits=spec.n_splits,
        seed=spec.seed,
        order=fold_order(session, df),
        embargo=spec.embargo,
    )
    train_features, encoder = _fit_group_stats(
        df, by, value, stat, folds=folds, stats=stats, relative=relative
    )

    out = _join_new_columns(df, train_features, session.rel(path))
    table_id = journal.next_table_id(session.run_dir)
    out_path = session.ctx.path("tables", f"{table_id}.parquet")
    save_parquet(out, out_path)

    lineage = load_lineage(path, spec.task_type)
    lineage.add_encoder(encoder)
    with open(lineage_path(out_path), "w") as f:
        json.dump(lineage.to_dict(), f, indent=2)

    new_columns = list(train_features.columns)
    scored = score_and_compare(session, out_path, session.rel(path), new_columns=new_columns)
    journal.append_table(
        session.run_dir,
        {
            "id": table_id,
            "path": session.rel(out_path),
            "source_table": session.rel(path),
            "method": "group_stats",
            "group_by": by,
            "value_column": value,
            "stat": encoder.stat,
            "stats": list(encoder.stats),
            **({"relative": list(encoder.relative)} if encoder.relative else {}),
            "new_columns": new_columns,
            "n_steps": len(lineage.steps),
            **scored,
        },
    )

    n_missing = int(out[new_columns[0]].isna().sum())
    res = {
        "table": session.rel(out_path),
        "new_columns": new_columns,
        "n_groups": len(encoder.mapping_),
        "n_rows": int(len(out)),
        "source_table": session.rel(path),
        "n_rows_without_value": n_missing,
        **agent_score_fields(session, scored),
    }
    if value_unavailable:
        res["note"] = (
            f"{value!r} will not exist at predict time; drop it with transform_features "
            f"(`df.drop(columns=['{value}'], errors='ignore')`) so the table is servable."
        )
    return res


def _refuse_windows_shorter_than_a_block(
    order_values, folds, windows, horizon: float | None
) -> None:
    periods = to_periods(order_values)
    reach = max(
        (
            float(np.nanmax(periods[va]) - np.nanmax(periods[tr]))
            for tr, va in folds
            if len(tr) and len(va)
        ),
        default=None,
    )
    if reach is None or horizon is None:
        return
    short = sorted({w for w, _ in _clean_windows(windows) if horizon <= w < reach})
    if short:
        raise ValueError(
            f"window lengths {[f'{w:g}' for w in short]} are shorter than the "
            f"{reach:g} periods a training row can lie past its fold's history freeze. "
            f"Use lengths of at least {reach:g}."
        )


def fit_history(
    session: RunSession,
    by: list[str],
    value: str,
    keep: int | None = None,
    table: str | None = None,
    windows: list | None = None,
) -> dict:
    """Past-only trailing window summaries per group (ordered/forecast runs)."""
    refusal = _refuse_if_finished(session)
    if refusal is not None:
        return refusal

    path = session.resolve_table(table)
    spec = session.resolved()
    df = load_table(path)

    by = list(by)
    if session.split_on is None:
        raise ValueError(
            "this run is not split on an ordering column, so there is no past to store."
        )
    order = session.split_on
    missing = [c for c in [*by, value, order] if c not in df.columns]
    if missing:
        raise ValueError(f"columns not in {session.rel(path)}: {missing}")
    if spec.target in by:
        raise ValueError(f"refusing to group by the target column {spec.target!r}")
    unavailable_keys = not_producible_at_predict_time(session, path, [*by, order])
    if unavailable_keys:
        raise ValueError(
            f"cannot key history on {unavailable_keys}: these columns will not exist at predict time."
        )

    folds = make_folds(
        df[spec.target],
        spec.task_type,
        n_splits=spec.n_splits,
        seed=spec.seed,
        order=fold_order(session, df),
        embargo=spec.embargo,
    )
    eff_horizon = spec.effective_history_horizon
    _refuse_windows_shorter_than_a_block(df[order], folds, windows or (), eff_horizon)
    train_features, encoder = _fit_history(
        df,
        by,
        value,
        order,
        folds=folds,
        keep=keep,
        forecast_horizon=eff_horizon,
        windows=windows or (),
    )

    out = _join_new_columns(df, train_features, session.rel(path))
    table_id = journal.next_table_id(session.run_dir)
    out_path = session.ctx.path("tables", f"{table_id}.parquet")
    save_parquet(out, out_path)

    lineage = load_lineage(path, spec.task_type)
    lineage.add_encoder(encoder)
    with open(lineage_path(out_path), "w") as f:
        json.dump(lineage.to_dict(), f, indent=2)

    new_columns = list(train_features.columns)
    scored = score_and_compare(session, out_path, session.rel(path), new_columns=new_columns)
    journal.append_table(
        session.run_dir,
        {
            "id": table_id,
            "path": session.rel(out_path),
            "source_table": session.rel(path),
            "method": "history",
            "group_by": by,
            "value_column": value,
            "order_column": order,
            "windows": [[w, s] for w, s in encoder.windows],
            "new_columns": new_columns,
            "n_steps": len(lineage.steps),
            **scored,
        },
    )

    n_missing = int(out[new_columns[0]].isna().sum())
    periods = to_periods(df[order])
    spans = [
        float(np.nanmax(periods[va]) - np.nanmin(periods[va])) for _, va in folds if len(va)
    ]
    block_span = round(float(np.median(spans)), 3) if spans else None
    window_counts = {}
    for w in encoder.window_lengths:
        seen = train_features[f"{encoder.base_name}_{w:g}_count"].dropna()
        if len(seen):
            window_counts[f"{w:g}"] = round(float(np.median(seen)), 3)
    prefixes = [
        float(np.nanmax(periods[tr]) - np.nanmin(periods[tr])) for tr, _ in folds if len(tr)
    ]
    shortest_prefix = round(float(min(prefixes)), 3) if prefixes else None
    longest_prefix = round(float(max(prefixes)), 3) if prefixes else None

    notes: list[str] = []
    if n_missing > 0:
        notes.append(
            f"{n_missing} row(s) have no history (typically the first period before any prior fold)."
        )
    if longest_prefix is not None:
        too_long_all = [w for w in encoder.window_lengths if w > longest_prefix]
        too_long_early = [
            w
            for w in encoder.window_lengths
            if shortest_prefix is not None and shortest_prefix < w <= longest_prefix
        ]
        if too_long_all:
            notes.append(
                f"Window(s) {[f'{w:g}' for w in too_long_all]} exceed the longest training prefix "
                f"({longest_prefix:g}): every fold sees a partially filled window that is not settled "
                "relative to serving."
            )
        elif too_long_early:
            notes.append(
                f"Window(s) {[f'{w:g}' for w in too_long_early]} exceed the shortest training prefix "
                f"({shortest_prefix:g}); earliest folds are partially filled while later folds settle."
            )

    res = {
        "table": session.rel(out_path),
        "new_columns": new_columns,
        "n_groups": len(encoder.history_),
        "n_rows": int(len(out)),
        "source_table": session.rel(path),
        "n_rows_without_value": n_missing,
        "window_observations": window_counts,
        "shortest_training_prefix": shortest_prefix,
        "longest_training_prefix": longest_prefix,
        "block_span": block_span,
        **agent_score_fields(session, scored),
    }
    if notes:
        res["note"] = " ".join(notes)
    return res


def fit_stream_aggregate(
    session: RunSession,
    stream: str,
    by: list[str],
    value: str,
    leads: list[float],
    stats: list[str] | None = None,
    table: str | None = None,
) -> dict:
    """Aggregate a declared stream per row, counting only records observed in time (0096)."""
    refusal = _refuse_if_finished(session)
    if refusal is not None:
        return refusal

    path = session.resolve_table(table)
    spec = session.resolved()
    df = load_table(path)
    declared = session.stream_spec(stream)
    stream_df = load_table(session.stream_path(stream))

    by = list(by)
    leads = [float(x) for x in leads]
    stats = list(stats) if stats else ["sum"]

    if session.split_on is None:
        raise ValueError(
            "this run is not split on an ordering column, so a stream aggregate has no before/after."
        )
    order = session.split_on
    if not leads:
        raise ValueError("leads must name at least one lead time.")
    if spec.forecast_horizon is None:
        raise ValueError(
            "stream aggregates require the task to declare how far ahead it forecasts (forecast_horizon)."
        )
    too_short = [x for x in leads if x < spec.forecast_horizon]
    if too_short:
        raise ValueError(
            f"leads {too_short} are shorter than the declared forecast horizon ({spec.forecast_horizon:g})."
        )
    bad_stats = [s for s in stats if s not in STREAM_STATS]
    if bad_stats:
        raise ValueError(f"unknown statistic(s) {bad_stats}; pick from {list(STREAM_STATS)}")

    missing_table = [c for c in [*by, order] if c not in df.columns]
    if missing_table:
        raise ValueError(f"columns not in {session.rel(path)}: {missing_table}")
    missing_stream = [c for c in [*by, value] if c not in stream_df.columns]
    if missing_stream:
        raise ValueError(f"columns not in stream {stream!r}: {missing_stream}")
    if spec.target in by:
        raise ValueError(f"refusing to group by the target column {spec.target!r}")
    unavailable_keys = not_producible_at_predict_time(session, path, [*by, order])
    if unavailable_keys:
        raise ValueError(
            f"cannot key a stream aggregate on {unavailable_keys}: absent at predict time."
        )

    encoder = StreamAggregateEncoder(
        stream,
        by,
        value,
        declared["event_time"],
        declared["observed_at"],
        order,
        leads=leads,
        stats=stats,
    )
    folds = make_folds(
        df[spec.target],
        spec.task_type,
        n_splits=spec.n_splits,
        seed=spec.seed,
        order=fold_order(session, df),
        embargo=spec.embargo,
    )
    train_features, encoder = _fit_stream_aggregate(
        df, stream_df, encoder, folds=folds, forecast_horizon=spec.forecast_horizon
    )
    out = _join_new_columns(df, train_features, session.rel(path))
    new_columns = encoder.output_columns

    table_id = journal.next_table_id(session.run_dir)
    out_path = session.ctx.path("tables", f"{table_id}.parquet")
    save_parquet(out, out_path)

    lineage = load_lineage(path, spec.task_type)
    lineage.add_encoder(encoder)
    with open(lineage_path(out_path), "w") as f:
        json.dump(lineage.to_dict(), f, indent=2)

    scored = score_and_compare(session, out_path, session.rel(path), new_columns=new_columns)
    journal.append_table(
        session.run_dir,
        {
            "id": table_id,
            "path": session.rel(out_path),
            "source_table": session.rel(path),
            "method": "stream_aggregate",
            "stream": stream,
            "group_by": by,
            "value_column": value,
            "order_column": order,
            "leads": leads,
            "stats": stats,
            "new_columns": new_columns,
            "n_steps": len(lineage.steps),
            **scored,
        },
    )

    records_per_row = {}
    answered_share = {}
    for lead in leads:
        counts = out[encoder.count_column(lead)]
        answered = counts >= 1
        answered_share[f"{lead:g}"] = round(float(answered.mean()), 4)
        if answered.any():
            records_per_row[f"{lead:g}"] = round(float(counts[answered].median()), 3)
    periods = to_periods(df[order])
    spans = [
        float(np.nanmax(periods[va]) - np.nanmin(periods[va])) for _, va in folds if len(va)
    ]
    block_span = round(float(np.median(spans)), 3) if spans else None

    stream_notes: list[str] = []
    if block_span is not None:
        stream_notes.append(f"Each validation block spans about {block_span:g} periods.")
    stream_notes.append(
        f"Compare rows_answered against matched_rows ({encoder.matched_rows_:.2f}) to judge coverage."
    )
    weak = [
        f"{lead:g}"
        for lead in leads
        if answered_share[f"{lead:g}"] == 0.0
        or (encoder.matched_rows_ > 0 and answered_share[f"{lead:g}"] < 0.1 * encoder.matched_rows_)
    ]
    if weak:
        stream_notes.append(
            f"WARNING: lead(s) {weak} answered very few rows relative to matched_rows; "
            "most stream records arrived with less notice than requested."
        )

    return {
        "table": session.rel(out_path),
        "new_columns": new_columns,
        "stream": stream,
        "n_records": encoder.n_records_,
        "n_buckets": encoder.n_buckets_,
        "matched_rows": encoder.matched_rows_,
        "event_grain": encoder.grain_,
        "n_rows": int(len(out)),
        "source_table": session.rel(path),
        "rows_answered": answered_share,
        "records_per_row": records_per_row,
        "block_span": block_span,
        "note": " ".join(stream_notes),
        **agent_score_fields(session, scored),
    }


def fit_future_covariate_window(
    session: RunSession,
    value: str,
    aggregates: list,
    by: list[str] | None = None,
    table: str | None = None,
) -> dict:
    """Serving-legal window aggregates over a declared ``future_known`` covariate."""
    refusal = _refuse_if_finished(session)
    if refusal is not None:
        return refusal

    path = session.resolve_table(table)
    spec = session.resolved()
    df = load_table(path)
    by = list(by or [])

    if session.split_on is None:
        raise ValueError("future-covariate windows require an ordered forecast split.")
    order = session.split_on
    if value not in session.future_known:
        if value == spec.target:
            raise ValueError(
                f"refusing to build a forward window of target {value!r}; use fit_history."
            )
        raise ValueError(
            f"{value!r} is not declared future_known (declared: {session.future_known or 'none'})."
        )

    missing = [c for c in [*by, value, order] if c not in df.columns]
    if missing:
        raise ValueError(f"columns not in {session.rel(path)}: {missing}")
    unavailable = not_producible_at_predict_time(session, path, [*by, value, order])
    if unavailable:
        raise ValueError(
            f"cannot build future-covariate windows on {unavailable}: absent at predict time."
        )
    if any(step.get("train_only") for step in load_lineage(path, spec.task_type).steps):
        raise ValueError(
            f"{session.rel(path)} already contains a training-only row filter (filter_rows). "
            "Build future-covariate windows before filter_rows so windows see the same "
            "neighbouring rows in training and serving."
        )

    train_features, encoder = _fit_future_covariate_window(
        df, by, value, order, spec.forecast_length, aggregates
    )
    out = _join_new_columns(df, train_features, session.rel(path))
    table_id = journal.next_table_id(session.run_dir)
    out_path = session.ctx.path("tables", f"{table_id}.parquet")
    save_parquet(out, out_path)

    lineage = load_lineage(path, spec.task_type)
    lineage.add_encoder(encoder)
    with open(lineage_path(out_path), "w") as f:
        json.dump(lineage.to_dict(), f, indent=2)

    new_columns = list(train_features.columns)
    scored = score_and_compare(session, out_path, session.rel(path), new_columns=new_columns)
    journal.append_table(
        session.run_dir,
        {
            "id": table_id,
            "path": session.rel(out_path),
            "source_table": session.rel(path),
            "method": "future_window",
            "group_by": by,
            "value_column": value,
            "order_column": order,
            "block_length": spec.forecast_length,
            "aggregates": [dict(s) for s in encoder.aggregates],
            "new_columns": new_columns,
            "n_steps": len(lineage.steps),
            **scored,
        },
    )

    filled = {c: int(out[c].notna().sum()) for c in new_columns}
    n_series = int(pd.unique(encoder._keys(df)).size)
    return {
        "table": session.rel(out_path),
        "new_columns": new_columns,
        "n_series": n_series,
        "n_rows": int(len(out)),
        "source_table": session.rel(path),
        "rows_filled": filled,
        "block_length": spec.forecast_length,
        **agent_score_fields(session, scored),
    }


def filter_rows(
    session: RunSession,
    code: str,
    table: str | None = None,
    timeout: float | None = None,
) -> dict:
    """Train-only row filter: drops rows from training only, never replayed at serve."""
    refusal = _refuse_if_finished(session)
    if refusal is not None:
        return refusal

    path = session.resolve_table(table)
    spec = session.resolved()
    df = load_table(path)

    kept, summary = select_rows(df, code, timeout=timeout)
    if summary["n_dropped"] == 0:
        raise ValueError(
            f"this predicate kept all {summary['n_rows']} rows; nothing was filtered."
        )
    floor = max(spec.n_splits + 1, MIN_FILTERED_ROWS)
    if summary["n_kept"] < floor:
        raise ValueError(
            f"this predicate kept {summary['n_kept']} of {summary['n_rows']} rows, "
            f"below the minimum of {floor} rows."
        )

    table_id = journal.next_table_id(session.run_dir)
    out_path = session.ctx.path("tables", f"{table_id}.parquet")
    save_parquet(kept.reset_index(drop=True), out_path)

    lineage = load_lineage(path, spec.task_type)
    lineage.add_filter(code)
    with open(lineage_path(out_path), "w") as f:
        json.dump(lineage.to_dict(), f, indent=2)

    scored = score_and_compare(session, out_path, session.rel(path))
    journal.append_table(
        session.run_dir,
        {
            "id": table_id,
            "path": session.rel(out_path),
            "source_table": session.rel(path),
            "method": "filter",
            "code": code,
            "new_columns": [],
            "n_rows": int(summary["n_kept"]),
            "n_dropped": int(summary["n_dropped"]),
            "n_steps": len(lineage.steps),
            **scored,
        },
    )

    return {
        "table": session.rel(out_path),
        "n_rows": int(summary["n_kept"]),
        "n_rows_before": int(summary["n_rows"]),
        "n_dropped": int(summary["n_dropped"]),
        "fraction_dropped": round(summary["n_dropped"] / summary["n_rows"], 4),
        "source_table": session.rel(path),
        "new_columns": [],
        **agent_score_fields(session, scored),
    }


def _serving_rows_at(session: RunSession, source_path: str) -> pd.DataFrame | None:
    if not session.serving_path:
        return None
    spec = session.resolved()
    rows = load_table(session.serving_path).drop(columns=[spec.target], errors="ignore")
    train_dtypes = input_dtypes(load_table(session.data_path), exclude=[spec.target])
    rows, _ = conform_input_dtypes(rows, train_dtypes)
    known_past = None
    if session.split_on is not None:
        known_past = load_table(session.val_path).drop(columns=[spec.target])
    try:
        return load_lineage(source_path, spec.task_type).transform(
            rows, streams=streams_as_issued(session, rows), known_past=known_past
        )
    except Exception:  # noqa: BLE001
        return None


def _describe_serving_rows(session: RunSession, rows: pd.DataFrame) -> str:
    text = f"{len(rows)} rows"
    order = session.split_on
    if order and order in rows.columns and len(rows):
        values = rows[order]
        low, high = values.min(), values.max()
        if pd.api.types.is_datetime64_any_dtype(values) and (values.dt.normalize() == values).all():
            low, high = low.date(), high.date()
        text += f", {order} {low} to {high}"
    return text


def _check_code_on_serving_rows(
    session: RunSession,
    source_path: str,
    code: str,
    out_features: pd.DataFrame,
    new_columns: list[str],
    timeout: float | None,
) -> dict | None:
    rows = _serving_rows_at(session, source_path)
    if rows is None:
        return None
    where = _describe_serving_rows(session, rows)
    try:
        served, _ = run_transform(rows, code, timeout=timeout)
    except SandboxError as e:
        message = str(e)
        if len(message) > 800:
            message = message[:800] + " ..."
        raise ValueError(
            "the code ran on the training rows but raised on the serving rows "
            f"({where}). Nothing was written.\n\n{message}"
        ) from e
    absent = [c for c in new_columns if c not in served.columns]
    if absent:
        raise ValueError(
            "the code produced columns on training rows that were absent on serving "
            f"rows ({where}): {absent[:10]}. Nothing was written."
        )
    shares = {}
    for col in new_columns:
        on_training = float(out_features[col].isna().mean())
        on_serving = float(served[col].isna().mean())
        if on_serving - on_training >= SERVING_MISSING_JUMP:
            shares[col] = {
                "missing_on_training_rows": round(on_training, 3),
                "missing_on_serving_rows": round(on_serving, 3),
            }
    return {"rows": where, "columns_missing_more_often": shares} if shares else None


def transform_features(
    session: RunSession,
    code: str,
    table: str | None = None,
    timeout: float | None = None,
) -> dict:
    """Run target-hidden, stateless row-local pandas/numpy code into a new table."""
    refusal = _refuse_if_finished(session)
    if refusal is not None:
        return refusal

    path = session.resolve_table(table)
    spec = session.resolved()
    df = load_table(path)

    features = df.drop(columns=[spec.target])
    try:
        out_features, summary = _transform_features(features, code, timeout=timeout)
    except SandboxError as e:
        if spec.target in str(e):
            raise SandboxError(
                f"{e}\n\nNote: the target column {spec.target!r} is deliberately hidden "
                "from transform_features. Use fit_encoding(method='target') for target statistics."
            ) from e
        raise
    if spec.target in out_features.columns:
        raise ValueError(
            f"the transform produced a column named {spec.target!r}, which is the target."
        )

    serving = _check_code_on_serving_rows(
        session, path, code, out_features, list(summary["new_columns"]), timeout=timeout
    )

    out = out_features.join(df[spec.target])
    table_id = journal.next_table_id(session.run_dir)
    out_path = session.ctx.path("tables", f"{table_id}.parquet")
    save_parquet(out, out_path)

    lineage = load_lineage(path, spec.task_type)
    lineage.add_transform(code, new_columns=list(summary["new_columns"]))
    with open(lineage_path(out_path), "w") as f:
        json.dump(lineage.to_dict(), f, indent=2)

    new_columns = list(summary["new_columns"])
    scored = score_and_compare(session, out_path, session.rel(path), new_columns=new_columns)
    row = {
        "id": table_id,
        "path": session.rel(out_path),
        "source_table": session.rel(path),
        "method": "transform",
        "code": code,
        "new_columns": new_columns,
        "n_steps": len(lineage.steps),
        **scored,
    }
    journal.append_table(session.run_dir, row)

    _, still_dropped = feature_frame(out, spec.target)
    return {
        "table": row["path"],
        "new_columns": new_columns,
        "n_rows": int(summary["n_rows"]),
        "n_cols": len(out.columns),
        "source_table": row["source_table"],
        "non_numeric_columns": still_dropped,
        **({"serving_rows": serving} if serving else {}),
        **agent_score_fields(session, scored),
    }


def _step_recipe_key(step: dict) -> str:
    """Canonical recipe fingerprint ignoring fitted encoder mappings."""
    t = step["type"]
    if t in ("transform", "filter"):
        return json.dumps({"type": t, "code": step["code"], "func_name": step.get("func_name")}, sort_keys=True)
    if t == "encode":
        e = step["encoder"]
        keep = {
            k: v
            for k, v in e.items()
            if k not in ("mapping", "mappings", "default", "defaults", "global_mean", "history", "tail", "categories_seen")
        }
        return json.dumps({"type": "encode", "encoder": keep}, sort_keys=True)
    return json.dumps(step, sort_keys=True)


def compose_tables(
    session: RunSession,
    base_table: str,
    add_from: str,
) -> dict:
    """Merge winning feature steps from ``add_from`` onto ``base_table`` via lineage replay.

    Finds the common prefix of both lineages, appends the extra steps from ``add_from``
    onto ``base_table``, and cleanly refits the composed pipeline out-of-fold on the
    training rows. Leakage-safe by construction.
    """
    refusal = _refuse_if_finished(session)
    if refusal is not None:
        return refusal

    base_path = session.resolve_table(base_table)
    add_path = session.resolve_table(add_from)
    spec = session.resolved()

    base_pipe = load_lineage(base_path, spec.task_type)
    add_pipe = load_lineage(add_path, spec.task_type)

    base_keys = [_step_recipe_key(s) for s in base_pipe.steps]
    add_keys = [_step_recipe_key(s) for s in add_pipe.steps]
    common = 0
    while common < len(base_keys) and common < len(add_keys) and base_keys[common] == add_keys[common]:
        common += 1

    seen = set(base_keys)
    extra_steps = [
        dict(step)
        for step, key in zip(add_pipe.steps[common:], add_keys[common:])
        if key not in seen
    ]
    if not extra_steps:
        raise ValueError(
            f"{session.rel(add_path)} has no lineage steps beyond {session.rel(base_path)} to compose."
        )

    has_filter_in_base = any(s.get("train_only") for s in base_pipe.steps)
    has_future_in_extra = any(
        s["type"] == "encode" and s["encoder"].get("kind") == "future_window"
        for s in extra_steps
    )
    if has_filter_in_base and has_future_in_extra:
        raise ValueError(
            "cannot compose future_window steps onto a base_table that already contains "
            "filter_rows; pass the unfiltered branch as base_table and add_from the filtered one."
        )

    composed = Pipeline(spec.task_type)
    composed.steps = [dict(s) for s in base_pipe.steps] + extra_steps

    base_cols = set(load_table(base_path).columns)
    work_df = load_table(session.data_path)
    try:
        out, refit_pipe = refit_lineage(
            composed, work_df, spec, order=session.split_on, streams=run_streams(session)
        )
    except KeyError as exc:
        raise ValueError(
            f"cannot compose {session.rel(add_path)} onto {session.rel(base_path)}: "
            f"a step requires missing column {exc} (it may have been dropped on "
            f"{session.rel(base_path)} or created by an uncopied ancestor step)."
        ) from exc
    new_columns = [c for c in out.columns if c not in base_cols and c != spec.target]

    table_id = journal.next_table_id(session.run_dir)
    out_path = session.ctx.path("tables", f"{table_id}.parquet")
    save_parquet(out, out_path)
    with open(lineage_path(out_path), "w") as f:
        json.dump(refit_pipe.to_dict(), f, indent=2)

    base_rel = session.rel(base_path)
    add_rel = session.rel(add_path)
    scored = score_and_compare(session, out_path, base_rel, new_columns=new_columns)
    journal.append_table(
        session.run_dir,
        {
            "id": table_id,
            "path": session.rel(out_path),
            "source_table": base_rel,
            "composed_from": add_rel,
            "method": "compose",
            "n_steps_added": len(extra_steps),
            "new_columns": new_columns,
            "n_steps": len(refit_pipe.steps),
            **scored,
        },
    )

    _, still_dropped = feature_frame(out, spec.target)
    return {
        "table": session.rel(out_path),
        "source_table": base_rel,
        "composed_from": add_rel,
        "n_steps_added": len(extra_steps),
        "new_columns": new_columns,
        "n_rows": int(len(out)),
        "non_numeric_columns": still_dropped,
        **agent_score_fields(session, scored),
    }


def prune_steps(
    session: RunSession,
    table: str,
    drop_steps: list[int],
) -> dict:
    """Drop 1-based step index/indices from ``table``'s lineage and refit cleanly."""
    refusal = _refuse_if_finished(session)
    if refusal is not None:
        return refusal

    path = session.resolve_table(table)
    spec = session.resolved()
    pipe = load_lineage(path, spec.task_type)
    n_steps = len(pipe.steps)
    if n_steps == 0:
        raise ValueError(f"{session.rel(path)} has no lineage steps to prune.")

    to_drop = sorted(set(int(i) for i in drop_steps))
    invalid = [i for i in to_drop if i < 1 or i > n_steps]
    if invalid:
        raise ValueError(
            f"invalid 1-based step index/indices {invalid}; {session.rel(path)} has {n_steps} step(s)."
        )
    kept_steps = [dict(s) for idx, s in enumerate(pipe.steps, start=1) if idx not in to_drop]
    if not kept_steps:
        raise ValueError(
            "dropping every step leaves the raw work table; build directly on table=None instead."
        )

    pruned = Pipeline(spec.task_type)
    pruned.steps = kept_steps

    before_cols = set(load_table(path).columns)
    work_df = load_table(session.data_path)
    try:
        out, refit_pipe = refit_lineage(
            pruned, work_df, spec, order=session.split_on, streams=run_streams(session)
        )
    except KeyError as exc:
        raise ValueError(
            f"cannot prune step(s) {to_drop} from {session.rel(path)}: "
            f"a later step still requires missing column {exc}."
        ) from exc
    dropped_columns = sorted(c for c in before_cols if c not in out.columns and c != spec.target)

    table_id = journal.next_table_id(session.run_dir)
    out_path = session.ctx.path("tables", f"{table_id}.parquet")
    save_parquet(out, out_path)
    with open(lineage_path(out_path), "w") as f:
        json.dump(refit_pipe.to_dict(), f, indent=2)

    source_rel = session.rel(path)
    scored = score_and_compare(session, out_path, source_rel)
    journal.append_table(
        session.run_dir,
        {
            "id": table_id,
            "path": session.rel(out_path),
            "source_table": source_rel,
            "method": "prune",
            "dropped_steps": to_drop,
            "dropped_columns": dropped_columns,
            "new_columns": [],
            "n_steps": len(refit_pipe.steps),
            **scored,
        },
    )

    return {
        "table": session.rel(out_path),
        "source_table": source_rel,
        "dropped_steps": to_drop,
        "dropped_columns": dropped_columns,
        "n_rows": int(len(out)),
        "n_steps": len(refit_pipe.steps),
        **agent_score_fields(session, scored),
    }
