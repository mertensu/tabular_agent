"""Leakage-safe feature engineering primitives, replayable pipelines, and refitting."""

from ..sandbox import SandboxError
from ._common import to_periods
from .encodings import (
    TARGET_STATS,
    CategoricalEncoder,
    FrequencyEncoder,
    OrdinalEncoder,
    TargetEncoder,
    fit_encoding,
    oof_target_encode,
)
from .future_window import (
    FUTURE_FAMILIES,
    FUTURE_STATS,
    FUTURE_UNITS,
    FutureWindowEncoder,
    fit_future_covariate_window,
)
from .group_stats import GROUP_RELATIVE, GROUP_STATS, GroupStatsEncoder, fit_group_stats
from .history import MAX_KEEP, WINDOW_STATS, HistoryEncoder, _clean_windows, fit_history
from .pipeline import (
    Pipeline,
    conform_input_dtypes,
    feature_table_bundle,
    input_dtypes,
    load_bundle,
    predict_bundle,
    save_bundle,
)
from .refit import RefitError, refit_lineage
from .rows import select_rows
from .streams import STREAM_STATS, StreamAggregateEncoder, fit_stream_aggregate
from .transform import transform_features, unstable_columns

ENCODER_CLASSES: dict[str, type] = {
    "target": TargetEncoder,
    "frequency": FrequencyEncoder,
    "ordinal": OrdinalEncoder,
    "categorical": CategoricalEncoder,
    "group_stats": GroupStatsEncoder,
    "history": HistoryEncoder,
    "stream_aggregate": StreamAggregateEncoder,
    "future_window": FutureWindowEncoder,
}

__all__ = [
    "ENCODER_CLASSES",
    "FUTURE_FAMILIES",
    "FUTURE_STATS",
    "FUTURE_UNITS",
    "GROUP_STATS",
    "MAX_KEEP",
    "STREAM_STATS",
    "TARGET_STATS",
    "WINDOW_STATS",
    "CategoricalEncoder",
    "FrequencyEncoder",
    "FutureWindowEncoder",
    "GroupStatsEncoder",
    "HistoryEncoder",
    "OrdinalEncoder",
    "Pipeline",
    "RefitError",
    "StreamAggregateEncoder",
    "TargetEncoder",
    "_clean_windows",
    "conform_input_dtypes",
    "feature_table_bundle",
    "fit_encoding",
    "fit_future_covariate_window",
    "fit_group_stats",
    "fit_history",
    "fit_stream_aggregate",
    "input_dtypes",
    "load_bundle",
    "oof_target_encode",
    "predict_bundle",
    "refit_lineage",
    "save_bundle",
    "select_rows",
    "to_periods",
    "transform_features",
    "unstable_columns",
]
