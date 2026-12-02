"""Out-of-fold per-group summary statistics of non-target columns."""

import numpy as np
import pandas as pd

from ._common import _KEY_SEP

GROUP_STATS = ("mean", "median", "std", "min", "max", "sum", "count", "nunique")
GROUP_RELATIVE = ("diff", "ratio", "zscore")
_EXTENSIVE_STATS = frozenset({"sum", "count", "nunique"})


class GroupStatsEncoder:
    """Per-group summary statistic(s) of a non-target column, fitted once and looked up later.

    Supports both a single ``stat`` and batched ``stats`` (e.g. ``["mean", "std", "count"]``)
    plus optional row-relative deviations ``relative`` (``"diff"``, ``"ratio"``, ``"zscore"``)
    in one pass and one pipeline step.
    """

    kind = "group_stats"

    def __init__(
        self,
        by: list[str],
        value: str,
        stat: str = "mean",
        stats: list[str] | tuple[str, ...] | None = None,
        relative: list[str] | tuple[str, ...] | None = None,
    ):
        self.by = [str(c) for c in by]
        self.value = str(value)
        requested = [stat] if stats is None else list(stats)
        self.stats = tuple(dict.fromkeys(str(s) for s in requested))
        self.relative = tuple(dict.fromkeys(str(r) for r in (relative or ())))
        if not self.by:
            raise ValueError("by must name at least one column to group on")
        if self.value in self.by:
            raise ValueError(
                f"value column {self.value!r} is also in by={self.by}: grouping a "
                "column by itself gives one distinct value per group and no signal"
            )
        if not self.stats:
            raise ValueError("stats must name at least one statistic")
        unknown = [s for s in self.stats if s not in GROUP_STATS]
        if unknown:
            raise ValueError(
                f"unknown stat(s) {unknown}; use one or more of {', '.join(GROUP_STATS)}"
            )
        unknown_rel = [r for r in self.relative if r not in GROUP_RELATIVE]
        if unknown_rel:
            raise ValueError(
                f"unknown relative transform(s) {unknown_rel}; use one or more of "
                f"{', '.join(GROUP_RELATIVE)}"
            )
        self.stat = self.stats[0]
        self.mappings_: dict[str, dict[str, float]] = {}
        self.defaults_: dict[str, float | None] = {}
        # Single-stat compatibility views populated on fit/from_dict.
        self.mapping_: dict[str, float] = {}
        self.default_: float | None = None

    def column_name(self, suffix: str) -> str:
        return "_".join([*self.by, self.value, suffix])

    @property
    def output_columns(self) -> list[str]:
        return [
            *(self.column_name(s) for s in self.stats),
            *(self.column_name(r) for r in self.relative),
        ]

    @property
    def output_column(self) -> str:
        return self.output_columns[0]

    def _fit_stats(self) -> tuple[str, ...]:
        """All stats whose lookup tables must be fitted (requested + relative helpers)."""
        needed = list(self.stats)
        if self.relative and "mean" not in needed:
            needed.append("mean")
        if "zscore" in self.relative and "std" not in needed:
            needed.append("std")
        return tuple(needed)

    def _keys(self, df: pd.DataFrame) -> pd.Series:
        missing = [c for c in self.by if c not in df.columns]
        if missing:
            raise ValueError(
                f"cannot look up group statistics: the grouping columns {missing} "
                "are not in this frame and are needed at predict time."
            )
        keys = df[self.by[0]].astype(str)
        for col in self.by[1:]:
            keys = keys + _KEY_SEP + df[col].astype(str)
        return keys

    def fit(self, df: pd.DataFrame, y=None) -> "GroupStatsEncoder":
        if self.value not in df.columns:
            raise ValueError(
                f"value column {self.value!r} is not in this frame; columns are {list(df.columns)}"
            )
        column = df[self.value]
        fit_stats = self._fit_stats()
        numeric_needed = [s for s in fit_stats if s not in ("count", "nunique")]
        if numeric_needed and not (
            pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column)
        ):
            raise ValueError(
                f"value column {self.value!r} has dtype {column.dtype}, and "
                f"stat(s) {numeric_needed} needs numbers. Use 'count' or 'nunique', "
                "or derive a numeric column first with transform_features."
            )
        grouped = df.groupby(self._keys(df).to_numpy(), sort=False)[self.value]
        self.mappings_ = {}
        self.defaults_ = {}
        for stat in fit_stats:
            agg = grouped.agg(stat)
            self.mappings_[stat] = {str(k): float(v) for k, v in agg.items() if pd.notna(v)}
            if stat in _EXTENSIVE_STATS:
                self.defaults_[stat] = 0.0
            else:
                population = column.agg(stat)
                self.defaults_[stat] = None if pd.isna(population) else float(population)
        self.mapping_ = self.mappings_[self.stat]
        self.default_ = self.defaults_[self.stat]
        return self

    def _lookup_stat(self, keys: pd.Series, stat: str) -> pd.Series:
        mapped = keys.map(self.mappings_[stat])
        series = pd.to_numeric(mapped, errors="coerce").astype(float)
        default = self.defaults_[stat]
        return series.fillna(default) if default is not None else series

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        keys = self._keys(df)
        looked_up: dict[str, pd.Series] = {}
        for stat in self.stats:
            s = self._lookup_stat(keys, stat)
            looked_up[stat] = s
            out[self.column_name(stat)] = s
        if self.relative:
            if self.value not in df.columns:
                raise ValueError(
                    f"cannot compute relative group features {list(self.relative)}: "
                    f"value column {self.value!r} is not in this frame at predict time."
                )
            vals = pd.to_numeric(df[self.value], errors="coerce").to_numpy(dtype=float)
            mean_s = looked_up.get("mean")
            if mean_s is None:
                mean_s = self._lookup_stat(keys, "mean")
            mean_arr = mean_s.to_numpy(dtype=float)
            if "diff" in self.relative:
                out[self.column_name("diff")] = vals - mean_arr
            if "ratio" in self.relative:
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[self.column_name("ratio")] = np.where(
                        np.abs(mean_arr) > 1e-12, vals / mean_arr, np.nan
                    )
            if "zscore" in self.relative:
                std_s = looked_up.get("std")
                if std_s is None:
                    std_s = self._lookup_stat(keys, "std")
                std_arr = std_s.to_numpy(dtype=float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[self.column_name("zscore")] = np.where(
                        std_arr > 1e-12, (vals - mean_arr) / std_arr, np.nan
                    )
        return out

    def to_dict(self) -> dict:
        if len(self.stats) == 1 and not self.relative:
            return {
                "kind": self.kind,
                "by": self.by,
                "value": self.value,
                "stat": self.stat,
                "mapping": self.mappings_[self.stat],
                "default": self.defaults_[self.stat],
            }
        payload = {
            "kind": self.kind,
            "by": self.by,
            "value": self.value,
            "stat": self.stat,
            "stats": list(self.stats),
            "mappings": self.mappings_,
            "defaults": self.defaults_,
        }
        if self.relative:
            payload["relative"] = list(self.relative)
        return payload

    @classmethod
    def from_dict(cls, d: dict) -> "GroupStatsEncoder":
        if "mappings" in d:
            enc = cls(d["by"], d["value"], stats=d["stats"], relative=d.get("relative"))
            enc.mappings_ = {s: dict(m) for s, m in d["mappings"].items()}
            enc.defaults_ = dict(d["defaults"])
        else:
            enc = cls(d["by"], d["value"], d["stat"])
            enc.mappings_ = {d["stat"]: dict(d["mapping"])}
            enc.defaults_ = {d["stat"]: d["default"]}
        enc.mapping_ = enc.mappings_[enc.stat]
        enc.default_ = enc.defaults_[enc.stat]
        return enc


def fit_group_stats(df, by, value, stat="mean", *, folds, stats=None, relative=None):
    """Per-group statistic(s) of a non-target column, fitted out-of-fold."""
    enc = GroupStatsEncoder(by, value, stat, stats=stats, relative=relative)
    names = enc.output_columns
    oof = pd.DataFrame(index=df.index)
    for name in names:
        oof[name] = np.nan
    positions = {name: oof.columns.get_loc(name) for name in names}
    for tr, va in folds:
        fold_enc = GroupStatsEncoder(
            by, value, stat, stats=stats, relative=relative
        ).fit(df.iloc[tr])
        transformed = fold_enc.transform(df.iloc[va])
        for name in names:
            oof.iloc[va, positions[name]] = transformed[name].to_numpy()
    return oof, enc.fit(df)
