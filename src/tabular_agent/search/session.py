"""RunSession: durable handle on one feature-search run.

The input table is split once before any tool runs into ``data/work.parquet``
(train), ``data/val.parquet`` (validation), and optionally ``data/holdout.parquet``
(sealed holdout scored once at finalization). Tools can only access ``work`` and
derived ``tables/*.parquet``.
"""

import json
import os
import re

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from ..cv import boundary_cut
from ..features import to_periods
from ..io import load_table, save_parquet
from ..runctx import RunContext
from ..taskspec import ResolvedSpec, TaskSpec, resolve_taskspec
from .stop import StopPolicy

_STREAM_NAME = re.compile(r"[A-Za-z0-9_]+")
STREAM_REQUIRED = ("path", "event_time", "observed_at")
STREAM_OPTIONAL = ("notes",)
MIN_SPLIT_ROWS = 5
SMALL_VAL_ROWS = 30


class RunSession:
    """One run: a raw table, a task spec, and a run directory to write into."""

    def __init__(
        self,
        run_dir: str,
        data_path: str,
        spec: TaskSpec,
        stop_policy: StopPolicy | None = None,
        val_fraction: float = 0.2,
        holdout_fraction: float | None = None,
        split_on: str | None = None,
        serving_columns: list[str] | None = None,
        serving_path: str | None = None,
        future_known: list[str] | None = None,
        fit_time_budget_s: float | None = None,
        streams: dict[str, dict] | None = None,
        workflow: str = "general",
    ):
        if workflow not in {"general", "iid", "forecast"}:
            raise ValueError(
                f"unknown run workflow {workflow!r}; use 'general', 'iid', or 'forecast'"
            )
        if workflow == "iid" and split_on is not None:
            raise ValueError("the iid workflow requires a random split (split_on=None)")
        if workflow == "forecast":
            if split_on is None:
                raise ValueError("the forecast workflow requires an ordering column")
            if spec.forecast_horizon is None or spec.forecast_horizon <= 0:
                raise ValueError("the forecast workflow requires a positive forecast_horizon")
        if spec.embargo is not None:
            if spec.embargo <= 0:
                raise ValueError(f"embargo must be positive, got {spec.embargo}")
            if split_on is None:
                raise ValueError("embargo requires an ordered split (split_on must be set)")

        self.ctx = RunContext(run_dir)
        journal_path = os.path.join(self.ctx.run_dir, "run_journal.json")
        if os.path.exists(journal_path):
            with open(journal_path) as handle:
                existing = json.load(handle)
            recorded_workflow = (existing.get("split") or {}).get("workflow") or "general"
            if recorded_workflow != workflow:
                raise ValueError(
                    f"this run was created with workflow {recorded_workflow!r}; refusing "
                    f"to resume it as {workflow!r} because the temporal contract would change"
                )

        self.source_path = os.path.abspath(data_path)
        self.spec = spec
        self.workflow = workflow
        self.stop_policy = stop_policy or StopPolicy()
        self.val_fraction = val_fraction
        self.holdout_fraction = holdout_fraction
        self.split_on = split_on
        self.serving_columns = None if serving_columns is None else list(serving_columns)
        self.serving_path = serving_path
        self.future_known = [] if future_known is None else list(future_known)
        self.fit_time_budget_s = fit_time_budget_s
        self.streams = self._validate_streams(streams)
        self._resolved: ResolvedSpec | None = None
        self._split: tuple[str, str, str | None] | None = None

    @property
    def run_dir(self) -> str:
        return self.ctx.run_dir

    # ----------------------------------------------------------------- streams

    @staticmethod
    def _validate_streams(streams: dict[str, dict] | None) -> dict[str, dict]:
        if not streams:
            return {}
        checked: dict[str, dict] = {}
        for name, spec in streams.items():
            if not isinstance(name, str) or not _STREAM_NAME.fullmatch(name):
                raise ValueError(
                    f"stream name {name!r} must be letters, digits and underscores."
                )
            if not isinstance(spec, dict):
                raise ValueError(
                    f"stream {name!r} must be declared as a dict with "
                    f"{list(STREAM_REQUIRED)}, got {type(spec).__name__}"
                )
            missing = [k for k in STREAM_REQUIRED if not spec.get(k)]
            if missing:
                raise ValueError(
                    f"stream {name!r} is missing {missing}. 'event_time' is when a "
                    "record is about and 'observed_at' is when it became knowable."
                )
            unknown = sorted(set(spec) - set(STREAM_REQUIRED) - set(STREAM_OPTIONAL))
            if unknown:
                raise ValueError(
                    f"stream {name!r} declares {unknown}, which this harness does not read. "
                    f"Allowed: {list(STREAM_REQUIRED + STREAM_OPTIONAL)}."
                )
            if spec["event_time"] == spec["observed_at"]:
                raise ValueError(
                    f"stream {name!r} names {spec['event_time']!r} as both its event "
                    "time and its observation time."
                )
            checked[name] = {
                "path": os.path.abspath(str(spec["path"])),
                "event_time": str(spec["event_time"]),
                "observed_at": str(spec["observed_at"]),
                **({"notes": str(spec["notes"])} if spec.get("notes") else {}),
            }
        return checked

    def stream_names(self) -> list[str]:
        return sorted(self.streams)

    def stream_spec(self, name: str) -> dict:
        if name not in self.streams:
            raise ValueError(
                f"no such stream: {name!r}. Declared: "
                + (", ".join(repr(n) for n in self.stream_names()) or "none")
            )
        return self.streams[name]

    def stream_path(self, name: str) -> str:
        spec = self.stream_spec(name)
        dest = os.path.join(self.run_dir, "data", "streams", f"{name}.parquet")
        if os.path.exists(dest):
            return dest
        df = load_table(spec["path"])
        missing = [
            spec[k] for k in ("event_time", "observed_at") if spec[k] not in df.columns
        ]
        if missing:
            raise ValueError(
                f"stream {name!r} declares {missing} as time columns, but "
                f"{spec['path']} has {list(df.columns)}"
            )
        save_parquet(df, dest)
        return dest

    def stream_record(self) -> dict:
        return {
            name: {
                "path": spec["path"],
                "event_time": spec["event_time"],
                "observed_at": spec["observed_at"],
                **({"notes": spec["notes"]} if spec.get("notes") else {}),
            }
            for name, spec in sorted(self.streams.items())
        }

    # ------------------------------------------------------------------ split

    def _require_target(self, df) -> None:
        if self.spec.target not in df.columns:
            raise ValueError(
                f"target column {self.spec.target!r} is not in {self.source_path}; "
                f"columns are {list(df.columns)}"
            )

    def _ensure_split(self) -> tuple[str, str, str | None]:
        if self._split is not None:
            return self._split

        work_path = os.path.join(self.run_dir, "data", "work.parquet")
        val_path = os.path.join(self.run_dir, "data", "val.parquet")
        holdout_path = os.path.join(self.run_dir, "data", "holdout.parquet")
        if os.path.exists(work_path) and os.path.exists(val_path):
            on_disk = holdout_path if os.path.exists(holdout_path) else None
            self._split = (work_path, val_path, on_disk)
            return self._split

        df = load_table(self.source_path)
        self._require_target(df)
        n = len(df)
        n_val = int(round(n * self.val_fraction))
        n_holdout = int(round(n * (self.holdout_fraction or 0.0)))
        n_work = n - n_val - n_holdout
        parts = {"work": n_work, "val": n_val}
        if self.holdout_fraction:
            parts["holdout"] = n_holdout
        if min(parts.values()) < MIN_SPLIT_ROWS:
            fractions = f"val_fraction={self.val_fraction}"
            if self.holdout_fraction:
                fractions += f", holdout_fraction={self.holdout_fraction}"
            raise ValueError(
                f"cannot split {n} rows at {fractions}: every part must have at least "
                f"{MIN_SPLIT_ROWS} rows (got "
                + ", ".join(f"{k}={v}" for k, v in parts.items())
                + ")"
            )

        if self.split_on is not None:
            if self.split_on not in df.columns:
                raise ValueError(
                    f"split_on column {self.split_on!r} is not in {self.source_path}; "
                    f"columns are {list(df.columns)}"
                )
            values = df[self.split_on].to_numpy()
            order = np.argsort(values, kind="stable")
            cut_work = boundary_cut(values[order], n_work)
            if self.holdout_fraction:
                cut_val = boundary_cut(values[order], n_work + n_val, exclude=(cut_work,))
                if cut_val <= cut_work:
                    raise ValueError(
                        f"cannot cut {n} rows ordered by {self.split_on!r} into "
                        f"work/val/holdout ({cut_val} <= {cut_work}). "
                        "Order on a finer column, or drop holdout_fraction."
                    )
            else:
                cut_val = n
            if self.workflow == "forecast" and self.spec.forecast_length:
                cut_work = self._whole_forecasts(values[order], cut_work, cut_val)

            embargo = self.spec.embargo
            if embargo is not None and embargo > 0:
                periods = to_periods(values[order])
                gap = float(embargo)
                val_t0 = float(periods[cut_work])
                work_end = int(np.searchsorted(periods[:cut_work], val_t0 - gap, side="left"))
                if self.holdout_fraction:
                    holdout_t0 = float(periods[cut_val])
                    val_end = cut_work + int(
                        np.searchsorted(
                            periods[cut_work:cut_val], holdout_t0 - gap, side="left"
                        )
                    )
                else:
                    val_end = cut_val
                if work_end < MIN_SPLIT_ROWS:
                    raise ValueError(
                        f"embargo={gap:g} before validation leaves only {work_end} training "
                        f"rows (minimum {MIN_SPLIT_ROWS}); reduce embargo or val_fraction."
                    )
                if val_end - cut_work < MIN_SPLIT_ROWS:
                    raise ValueError(
                        f"embargo={gap:g} before holdout leaves only {val_end - cut_work} "
                        f"validation rows (minimum {MIN_SPLIT_ROWS}); reduce embargo or "
                        "increase val_fraction."
                    )
                work_pos = order[:work_end]
                val_pos = order[cut_work:val_end]
                holdout_pos = order[cut_val:]
            else:
                work_pos = order[:cut_work]
                val_pos = order[cut_work:cut_val]
                holdout_pos = order[cut_val:]
        else:
            resolved = self.resolved()
            if resolved.task_type in {"binary", "multiclass"}:
                y = df[resolved.target].to_numpy()
                try:
                    rest_pos, val_pos = next(
                        StratifiedShuffleSplit(
                            n_splits=1,
                            test_size=n_val,
                            random_state=self.spec.seed,
                        ).split(np.zeros(n), y)
                    )
                    if self.holdout_fraction:
                        _, inner_holdout = next(
                            StratifiedShuffleSplit(
                                n_splits=1,
                                test_size=n_holdout,
                                random_state=self.spec.seed + 1,
                            ).split(np.zeros(len(rest_pos)), y[rest_pos])
                        )
                        holdout_pos = rest_pos[inner_holdout]
                    else:
                        holdout_pos = np.array([], dtype=int)
                except ValueError as exc:
                    labels, class_counts = np.unique(y, return_counts=True)
                    counts = {
                        str(label): int(count)
                        for label, count in zip(labels, class_counts)
                    }
                    raise ValueError(
                        "cannot make a stratified random classification split at "
                        f"these sizes; class counts are {counts} and parts are {parts}."
                    ) from exc
            else:
                perm = np.random.default_rng(self.spec.seed).permutation(n)
                val_pos = perm[:n_val]
                holdout_pos = perm[n_val : n_val + n_holdout]

            held = np.zeros(n, dtype=bool)
            held[val_pos] = True
            held[holdout_pos] = True
            work_pos = np.flatnonzero(~held)

        save_parquet(df.iloc[np.sort(work_pos)].reset_index(drop=True), work_path)
        save_parquet(df.iloc[np.sort(val_pos)].reset_index(drop=True), val_path)
        if self.holdout_fraction:
            save_parquet(df.iloc[np.sort(holdout_pos)].reset_index(drop=True), holdout_path)
        self._split = (work_path, val_path, holdout_path if self.holdout_fraction else None)
        return self._split

    def _whole_forecasts(self, ordered, cut_work: int, val_end: int) -> int:
        periods = to_periods(ordered)
        length = float(self.spec.forecast_length)
        end = periods[val_end - 1]
        k = max(2, int(round((end - periods[cut_work]) / length)))
        for k in range(k, 0, -1):
            cut = int(np.searchsorted(periods, end - k * length, side="right"))
            if cut >= MIN_SPLIT_ROWS:
                return cut
        raise ValueError(
            f"cannot cut a validation period of one forecast "
            f"({length:g} in {self.split_on!r}) and keep {MIN_SPLIT_ROWS} work rows."
        )

    @property
    def data_path(self) -> str:
        return self._ensure_split()[0]

    @property
    def val_path(self) -> str:
        return self._ensure_split()[1]

    @property
    def holdout_path(self) -> str | None:
        return self._ensure_split()[2]

    def split_record(self) -> dict:
        work, val, holdout = self._ensure_split()
        n_work = len(load_table(work))
        n_val = len(load_table(val))
        n_holdout = len(load_table(holdout)) if holdout else 0
        n_purged = (
            max(0, len(load_table(self.source_path)) - n_work - n_val - n_holdout)
            if self.spec.embargo
            else 0
        )
        record = {
            "source_path": self.source_path,
            "workflow": self.workflow,
            "mode": "ordered" if self.split_on else "random",
            "stratified": bool(
                self.split_on is None
                and self.resolved().task_type in {"binary", "multiclass"}
            ),
            "split_on": self.split_on,
            "forecast_horizon": self.spec.forecast_horizon,
            "forecast_length": self.spec.forecast_length,
            "embargo": self.spec.embargo,
            "future_known": list(self.future_known),
            "seed": self.spec.seed,
            "val_fraction": self.val_fraction,
            "holdout_fraction": self.holdout_fraction,
            "n_work": n_work,
            "n_val": n_val,
            "n_holdout": n_holdout,
            "n_purged": n_purged,
            "val_is_thin": n_val < SMALL_VAL_ROWS,
            "holdout_is_thin": bool(holdout) and n_holdout < SMALL_VAL_ROWS,
        }
        if self.resolved().task_type in {"binary", "multiclass"}:
            target = self.resolved().target

            def composition(path: str) -> list[dict]:
                counts = load_table(path)[target].value_counts(dropna=False, sort=False)
                total = int(counts.sum())
                return [
                    {"label": str(label), "count": int(count), "share": float(count / total)}
                    for label, count in counts.items()
                ]

            record["target_composition"] = {
                "work": composition(work),
                "validation": composition(val),
                **({"holdout": composition(holdout)} if holdout else {}),
            }
        return record

    # ------------------------------------------------------------------ specs

    def resolved(self) -> ResolvedSpec:
        if self._resolved is None:
            df = load_table(self.source_path)
            self._require_target(df)
            self._resolved = resolve_taskspec(self.spec, df[self.spec.target])
        return self._resolved

    def resolve_table(self, table: str | None) -> str:
        """Allowlist resolver: ``None`` -> work table, or ``tables/*.parquet``."""
        if table is None:
            return self.data_path

        candidate = os.path.normpath(os.path.join(self.run_dir, table))
        tables_dir = os.path.abspath(os.path.join(self.run_dir, "tables"))
        allowed = (
            not os.path.isabs(table)
            and os.path.exists(candidate)
            and (
                os.path.abspath(candidate).startswith(tables_dir + os.sep)
                or os.path.abspath(candidate) == os.path.abspath(self.data_path)
            )
        )
        if not allowed:
            raise ValueError(
                f"no such table: {table!r}. Available: None (the work table)"
                + "".join(f", {t!r}" for t in self.available_tables())
            )
        return candidate

    def available_tables(self) -> list[str]:
        tables_dir = os.path.join(self.run_dir, "tables")
        if not os.path.isdir(tables_dir):
            return []
        return sorted(
            f"tables/{name}" for name in os.listdir(tables_dir) if name.endswith(".parquet")
        )

    def rel(self, path: str) -> str:
        abspath = os.path.abspath(path)
        run_dir = os.path.abspath(self.run_dir)
        if abspath.startswith(run_dir + os.sep):
            return os.path.relpath(abspath, run_dir).replace("\\", "/")
        return abspath
