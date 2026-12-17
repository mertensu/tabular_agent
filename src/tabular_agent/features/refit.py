"""Refit a table's lineage on a new set of rows (e.g. work + validation or branch composition)."""

import pandas as pd

from ..cv import make_folds
from ..sandbox import run_transform
from ..taskspec import ResolvedSpec
from .encodings import fit_encoding
from .future_window import fit_future_covariate_window
from .group_stats import fit_group_stats
from .history import fit_history
from .pipeline import Pipeline
from .rows import select_rows
from .streams import StreamAggregateEncoder, fit_stream_aggregate


class RefitError(ValueError):
    """A lineage step whose recipe cannot be fitted again from what it stored."""


def refit_lineage(
    pipeline: Pipeline,
    rows: pd.DataFrame,
    spec: ResolvedSpec,
    *,
    order: str | None = None,
    streams: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, Pipeline]:
    """Fit every step of ``pipeline`` again on ``rows``; return ``(table, pipeline)``."""
    streams = streams or {}
    table = rows.reset_index(drop=True)
    refit = Pipeline(pipeline.task_type)
    for step in pipeline.steps:
        if step["type"] == "transform":
            features = table.drop(columns=[spec.target])
            out, _ = run_transform(features, step["code"], func_name=step["func_name"])
            table = out.join(table[spec.target])
            refit.steps.append(dict(step))
        elif step["type"] == "filter":
            kept, _ = select_rows(table, step["code"])
            if not len(kept):
                raise RefitError("a train-only filter kept none of the refit rows")
            table = kept.reset_index(drop=True)
            refit.steps.append(dict(step))
        elif step["type"] == "encode":
            features, encoder = _refit_encoder(step["encoder"], table, spec, order, streams)
            table = table.join(features)
            refit.add_encoder(encoder)
        else:
            raise RefitError(f"unknown lineage step type {step['type']!r}")
    return table, refit


def _refit_encoder(
    e: dict,
    df: pd.DataFrame,
    spec: ResolvedSpec,
    order: str | None,
    streams: dict,
) -> tuple[pd.DataFrame, object]:
    """``(training columns, encoder)`` for one stored encoder, fitted on ``df``."""
    kind = e["kind"]

    def folds():
        return make_folds(
            df[spec.target],
            spec.task_type,
            n_splits=spec.n_splits,
            seed=spec.seed,
            order=None if order is None else df[order].to_numpy(),
            embargo=spec.embargo,
        )

    if kind == "target":
        return fit_encoding(
            df,
            e["columns"],
            "target",
            y=df[spec.target],
            folds=folds(),
            smoothing=e["smoothing"],
            stats=e.get("stats", ["mean"]),
        )
    if kind == "frequency":
        return fit_encoding(df, e["columns"], "frequency", normalize=e["normalize"])
    if kind == "ordinal":
        return fit_encoding(
            df,
            e["columns"],
            "ordinal",
            categories=e["categories"],
            unknown=e["unknown"],
        )
    if kind == "categorical":
        return fit_encoding(df, e["columns"], "categorical")
    if kind == "group_stats":
        return fit_group_stats(
            df,
            e["by"],
            e["value"],
            e["stat"],
            folds=folds(),
            stats=e.get("stats"),
            relative=e.get("relative"),
        )
    if kind == "history":
        if order is None:
            raise RefitError("a history step needs the run's ordering column")
        if e.get("offsets") or e.get("latest", True) or not e.get("windows"):
            raise RefitError(
                "this history step stores lags or a last-known value, which the "
                "history tool no longer fits (0072); it cannot be refitted"
            )
        return fit_history(
            df,
            e["by"],
            e["value"],
            e["order"],
            folds=folds(),
            keep=e["keep"],
            forecast_horizon=spec.effective_history_horizon,
            windows=e["windows"],
        )
    if kind == "stream_aggregate":
        if e["stream"] not in streams:
            raise RefitError(f"stream {e['stream']!r} was not supplied")
        if order is None:
            raise RefitError("a stream aggregate step needs the run's ordering column")
        encoder = StreamAggregateEncoder(
            e["stream"],
            e["by"],
            e["value"],
            e["event_time"],
            e["observed_at"],
            e["order"],
            leads=e["leads"],
            stats=e["stats"],
            event_grain=e.get("event_grain"),
        )
        return fit_stream_aggregate(
            df,
            streams[e["stream"]],
            encoder,
            folds=folds(),
            forecast_horizon=spec.forecast_horizon,
        )
    if kind == "future_window":
        return fit_future_covariate_window(
            df,
            e["by"],
            e["value"],
            e["order"],
            e["block_length"],
            e.get("aggregates", ()),
        )
    raise RefitError(f"unknown encoder kind {kind!r}")
