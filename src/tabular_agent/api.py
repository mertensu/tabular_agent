"""Public, safety-first API for leakage-safe feature discovery and replayable bundles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any
from uuid import uuid4
import warnings

import pandas as pd

from .features import Pipeline, feature_table_bundle, load_bundle, predict_bundle
from .inspect import (
    profile_collection,
    profile_dataframe,
    propose_identifier_columns,
    table_paths,
)
from .io import load_table, save_parquet
from .metrics import greater_is_better
from .reporting import (
    FeatureExplanation,
    FeatureGuide,
    FeatureGuideResult,
    add_report_warning,
    describe_features_frame,
    explain_run_features,
    update_report_contract,
)
from .search import (
    RunSession,
    finalize_run,
    resolve_model,
    run as run_agent,
)
from .taskspec import TaskSpec


@dataclass
class JoinProposal:
    """A static many-to-one join which remains inert until explicitly accepted."""

    right_table: str
    left_on: str
    right_on: str
    columns: list[str]
    decision: str = "proposed"

    def accept(self) -> JoinProposal:
        self.decision = "accepted"
        return self

    def reject(self) -> JoinProposal:
        self.decision = "rejected"
        return self


def _warn_if_serving_rows_fail(run: Run, plan: DataPlan) -> None:
    """Predict the plan's serving table once with the finished bundle; warn on failure."""
    name = plan.serving_table
    if not name or name == plan.training_table or name not in plan.tables:
        return
    try:
        run.bundle.predict(plan.tables[name]["path"])
    except Exception as error:  # noqa: BLE001 - reported, not raised
        message = f"{type(error).__name__}: {error}"
        if len(message) > 800:
            message = message[:800] + " ..."
        text = f"The bundle could not predict the serving table {name!r} as given. {message}"
        add_report_warning(str(run.run_dir), "danger", "Serving table cannot be predicted", text)
        warnings.warn(text, stacklevel=3)


def _existing(path: Path) -> str | None:
    return str(path) if path.exists() else None


def _typed_split_column(values: pd.Series) -> pd.Series:
    """Parse date strings to datetimes while leaving numeric ordering columns untouched."""
    if pd.api.types.is_numeric_dtype(values):
        return values
    parsed = pd.to_datetime(values, errors="coerce")
    return parsed if parsed.notna().all() else values


@dataclass
class DataPlan:
    """Editable inspection result. Proposed facts are not modeling decisions."""

    source: str | None
    tables: dict[str, dict]
    training_table: str
    serving_table: str | None
    target_candidates: list[str]
    ordering_candidates: list[str]
    training_only_columns: list[str]
    proposed_serving_columns: list[str] | None
    proposed_identifier_columns: list[str] = field(default_factory=list)
    joins: list[JoinProposal] = field(default_factory=list)
    target: str | None = None
    serving_columns: list[str] | None = None
    identifier_columns: list[str] | None = field(default_factory=list)
    split_on: str | bool | None = None
    task_type: str | None = None
    metric: str | None = None
    notes: str | None = None
    column_notes: dict[str, str] | None = None
    notes_source: str | None = None
    description_candidates: list[str] = field(default_factory=list)
    n_splits: int = 5
    seed: int = 42
    target_transform: str | None = None
    objective: str | None = None
    forecast_horizon: float | None = None
    forecast_length: float | None = None
    embargo: float | None = None
    future_known: list[str] = field(default_factory=list)
    streams: dict[str, dict] = field(default_factory=dict)
    _frame: pd.DataFrame | None = field(default=None, repr=False)

    @classmethod
    def from_profile(cls, profile: dict) -> DataPlan:
        return cls(
            source=profile["source"],
            tables=profile["tables"],
            training_table=profile["training_table"],
            serving_table=profile["serving_table"],
            target_candidates=profile["target_candidates"],
            ordering_candidates=profile["ordering_candidates"],
            training_only_columns=profile["training_only_columns"],
            proposed_serving_columns=profile["serving_columns"],
            proposed_identifier_columns=list(profile.get("identifier_columns") or []),
            identifier_columns=([] if not profile.get("identifier_columns") else None),
            joins=[JoinProposal(**join) for join in profile["joins"]],
            notes=profile.get("description_text"),
            notes_source=profile.get("description_source"),
            description_candidates=list(profile.get("description_candidates") or []),
        )

    def accept_identifier_proposals(self) -> DataPlan:
        self.identifier_columns = list(self.proposed_identifier_columns)
        return self

    def reject_identifier_proposals(self) -> DataPlan:
        self.identifier_columns = []
        return self

    def accept_joins(self) -> DataPlan:
        for join in self.joins:
            join.accept()
        return self

    def reject_joins(self) -> DataPlan:
        for join in self.joins:
            join.reject()
        return self

    _CONTRACT_KEYS = frozenset(
        {
            "schema_version",
            "source",
            "training_table",
            "serving_table",
            "target",
            "serving_columns",
            "identifier_columns",
            "split_on",
            "task_type",
            "metric",
            "objective",
            "target_transform",
            "forecast_horizon",
            "forecast_length",
            "embargo",
            "future_known",
            "streams",
            "joins",
            "n_splits",
            "seed",
            "notes",
            "column_notes",
        }
    )

    def to_contract(self) -> dict[str, Any]:
        """Minimal, auditable declarative contract (no raw data or profile dumps)."""
        if self._frame is not None or not self.source:
            raise ValueError(
                "DataPlan created from an in-memory DataFrame cannot be saved to JSON; "
                "write the table to disk and inspect that path instead."
            )
        return {
            "schema_version": 1,
            "source": self.source,
            "training_table": self.training_table,
            "serving_table": self.serving_table,
            "target": self.target,
            "serving_columns": (
                None if self.serving_columns is None else list(self.serving_columns)
            ),
            "identifier_columns": (
                None if self.identifier_columns is None else list(self.identifier_columns)
            ),
            "split_on": self.split_on,
            "task_type": self.task_type,
            "metric": self.metric,
            "objective": self.objective,
            "target_transform": self.target_transform,
            "forecast_horizon": self.forecast_horizon,
            "forecast_length": self.forecast_length,
            "embargo": self.embargo,
            "future_known": list(self.future_known),
            "streams": {name: dict(spec) for name, spec in self.streams.items()},
            "joins": [asdict(join) for join in self.joins],
            "n_splits": self.n_splits,
            "seed": self.seed,
            "notes": self.notes,
            "column_notes": None if self.column_notes is None else dict(self.column_notes),
        }

    def save(self, path: str | os.PathLike) -> str:
        """Write the declarative modeling contract to a JSON file."""
        dest = Path(path).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8") as handle:
            json.dump(self.to_contract(), handle, indent=2)
            handle.write("\n")
        return str(dest)

    @classmethod
    def load(cls, path: str | os.PathLike) -> DataPlan:
        """Load a saved DataPlan contract JSON and re-profile its source files."""
        src_path = Path(path).expanduser().resolve()
        with open(src_path, encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"plan file {src_path} must contain a JSON object")
        unknown = sorted(set(data) - cls._CONTRACT_KEYS)
        if unknown:
            raise ValueError(
                f"plan file {src_path} contains unknown field(s) {unknown}; "
                "refusing to ignore unread keys"
            )
        source = data.get("source")
        if not source or not Path(source).exists():
            raise ValueError(f"plan source path does not exist: {source!r}")

        plan = cls.from_profile(profile_collection(source))
        if "training_table" in data and data["training_table"] is not None:
            if data["training_table"] not in plan.tables:
                raise ValueError(
                    f"training_table {data['training_table']!r} not found in {source!r}; "
                    f"available: {sorted(plan.tables)}"
                )
            plan.training_table = data["training_table"]
        if "serving_table" in data:
            plan.serving_table = data["serving_table"]
        for attr in (
            "target",
            "serving_columns",
            "identifier_columns",
            "split_on",
            "task_type",
            "metric",
            "objective",
            "target_transform",
            "forecast_horizon",
            "forecast_length",
            "embargo",
            "notes",
            "column_notes",
        ):
            if attr in data:
                setattr(plan, attr, data[attr])
        if "future_known" in data and data["future_known"] is not None:
            plan.future_known = list(data["future_known"])
        if "streams" in data and data["streams"] is not None:
            plan.streams = {name: dict(spec) for name, spec in data["streams"].items()}
        if "n_splits" in data and data["n_splits"] is not None:
            plan.n_splits = int(data["n_splits"])
        if "seed" in data and data["seed"] is not None:
            plan.seed = int(data["seed"])
        if "joins" in data and data["joins"] is not None:
            joins = []
            for raw in data["joins"]:
                join = JoinProposal(**raw)
                if join.decision not in {"proposed", "accepted", "rejected"}:
                    raise ValueError(
                        f"invalid join decision {join.decision!r} for {join.right_table!r}"
                    )
                joins.append(join)
            plan.joins = joins
        return plan

    def summary(self) -> str:
        """Readable checklist of owner decisions and what is still unconfirmed."""

        def _preview(items: list, limit: int = 8) -> str:
            items = [str(item) for item in items]
            if not items:
                return "(none)"
            shown = ", ".join(items[:limit])
            return shown if len(items) <= limit else f"{shown}, … (+{len(items) - limit} more)"

        lines: list[str] = []
        open_count = 0

        def _row(confirmed: bool, name: str, value: str, *hints: str) -> None:
            nonlocal open_count
            if not confirmed:
                open_count += 1
            mark = "[x]" if confirmed else "[ ]"
            lines.append(f"  {mark} {name:<18} {value}")
            for hint in hints:
                lines.append(f"                         {hint}")

        _row(
            bool(self.target),
            "target",
            str(self.target) if self.target else "not set",
            *(
                ()
                if self.target
                else (
                    f"candidates: {_preview(self.target_candidates)}",
                    "set: plan.target = '<column>'",
                )
            ),
        )
        _row(
            self.serving_columns is not None,
            "serving_columns",
            _preview(self.serving_columns) if self.serving_columns is not None else "not set",
            *(
                ()
                if self.serving_columns is not None
                else (
                    f"present at predict time: {_preview(self.proposed_serving_columns or [])}",
                    "set: plan.serving_columns = [...]",
                )
            ),
        )
        _row(
            self.split_on is not None,
            "split_on",
            ("random split (False)" if self.split_on is False else str(self.split_on))
            if self.split_on is not None
            else "not set",
            *(
                ()
                if self.split_on is not None
                else (
                    f"date/time candidates: {_preview(self.ordering_candidates)}",
                    "set: plan.split_on = '<column>' (ordered) or False (random)",
                )
            ),
        )
        if isinstance(self.split_on, str):
            _row(
                self.forecast_horizon is not None and self.forecast_horizon > 0,
                "forecast_horizon",
                str(self.forecast_horizon) if self.forecast_horizon else "not set",
                *(
                    ()
                    if self.forecast_horizon
                    else ("set: plan.forecast_horizon = <positive lead>",)
                ),
            )
            lines.append(
                f"  (i) forecast_length    {self.forecast_length:g}"
                if self.forecast_length
                else "  (i) forecast_length    (none) — set: plan.forecast_length = <periods>"
            )
            if self.embargo is not None:
                lines.append(f"  (i) embargo            {self.embargo:g}")
            else:
                lines.append(
                    "  (i) embargo            (none) — set: plan.embargo = <periods> "
                    "for delayed/forward-window labels"
                )
            if self.future_known:
                lines.append(f"  (i) future_known       {_preview(self.future_known)}")
            else:
                lines.append(
                    "  (i) future_known       (none) — set: plan.future_known = [...] to enable "
                    "fit_future_covariate_window"
                )
        if self.streams:
            lines.append(f"  (i) streams            {_preview(sorted(self.streams))}")
        if self.objective is not None:
            lines.append(f"  (i) objective          {self.objective}")
        _row(
            self.identifier_columns is not None,
            "identifier_columns",
            _preview(self.identifier_columns)
            if self.identifier_columns is not None
            else "not set",
            *(
                ()
                if self.identifier_columns is not None
                else (
                    f"proposed: {_preview(self.proposed_identifier_columns)}",
                    "set: plan.accept_identifier_proposals() or .reject_identifier_proposals()",
                )
            ),
        )
        pending = [join.right_table for join in self.joins if join.decision == "proposed"]
        joins_value = (
            "(none proposed)"
            if not self.joins
            else _preview([f"{join.right_table}:{join.decision}" for join in self.joins])
        )
        _row(
            not pending,
            "joins",
            joins_value,
            *(
                ()
                if not pending
                else (
                    f"undecided: {_preview(pending)}",
                    "set: plan.accept_joins() or .reject_joins()",
                )
            ),
        )
        if self.notes_source:
            lines.append(f"  (i) data description   loaded from {self.notes_source}")
            others = [c for c in self.description_candidates if c != self.notes_source]
            if others:
                lines.append(f"                         other files found: {_preview(others)}")
                lines.append(
                    "                         override: plan.notes = Path('<file>').read_text()"
                )
        elif self.notes:
            lines.append("  (i) data description   set manually in plan.notes")

        header = (
            "DataPlan — all decisions confirmed."
            if open_count == 0
            else f"DataPlan — {open_count} decision(s) still to confirm."
        )
        footer = (
            "Pass it to agent.run(plan)."
            if open_count == 0
            else "Confirm the [ ] items, then agent.run(plan) (it refuses on anything left)."
        )
        return "\n".join([header, "", *lines, "", footer])

    def validate(self) -> None:
        train_columns = set(self.tables[self.training_table]["columns"])
        accepted_columns = {
            column
            for join in self.joins
            if join.decision == "accepted"
            for column in join.columns
        }
        available = train_columns | accepted_columns
        if not self.target:
            raise ValueError(
                "target is unconfirmed; choose one of target_candidates or set it explicitly"
            )
        if self.target not in available:
            raise ValueError(f"target {self.target!r} is not in the prepared training table")
        if self.serving_columns is None:
            raise ValueError(
                "serving_columns are unconfirmed; state exactly what exists at prediction time"
            )
        if self.identifier_columns is None:
            raise ValueError(
                "identifier_columns are unconfirmed; accept or reject the proposed "
                f"row identifiers {self.proposed_identifier_columns}"
            )
        unknown_identifiers = [c for c in self.identifier_columns if c not in available]
        if unknown_identifiers:
            raise ValueError(f"identifier_columns are not available: {unknown_identifiers}")
        if self.target in self.identifier_columns:
            raise ValueError("the target cannot also be an identifier")
        if isinstance(self.split_on, str) and self.split_on in self.identifier_columns:
            raise ValueError("split_on cannot also be an identifier; it is removed before modeling")
        if self.target in self.serving_columns:
            raise ValueError("serving_columns must not contain the target")
        if self.future_known:
            not_serving = [c for c in self.future_known if c not in self.serving_columns]
            if not_serving:
                raise ValueError(
                    f"future_known must be a subset of serving_columns; absent: {not_serving}"
                )
            if self.target in self.future_known:
                raise ValueError("the target cannot be future_known")
        if self.streams and not isinstance(self.split_on, str):
            raise ValueError("streams need an ordered split")
        if self.embargo is not None:
            if not isinstance(self.split_on, str):
                raise ValueError("embargo needs an ordered split (plan.split_on = '<time_col>')")
            if self.embargo <= 0:
                raise ValueError(f"embargo must be positive, got {self.embargo}")
        if self.split_on is None:
            raise ValueError(
                "split_on is unconfirmed; set a column for ordered splitting or False for random"
            )
        if isinstance(self.split_on, str) and self.split_on not in available:
            raise ValueError(f"split_on column {self.split_on!r} is not available")
        undecided = [join.right_table for join in self.joins if join.decision == "proposed"]
        if undecided:
            raise ValueError(
                f"join proposals are unconfirmed for {undecided}; accept or reject them"
            )
        missing = [column for column in self.serving_columns if column not in available]
        missing_join_keys = [
            join.left_on
            for join in self.joins
            if join.decision == "accepted" and join.left_on not in self.serving_columns
        ]
        if missing_join_keys:
            raise ValueError(f"accepted join keys are absent at serving: {missing_join_keys}")
        if missing:
            raise ValueError(f"serving_columns are not available after accepted joins: {missing}")

    def _training_frame(self) -> pd.DataFrame:
        if self._frame is not None:
            return self._frame.copy()
        return load_table(self.tables[self.training_table]["path"])

    def _apply_joins(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame
        for join in self.joins:
            if join.decision != "accepted":
                continue
            right = load_table(self.tables[join.right_table]["path"])
            keep = [join.right_on, *join.columns]
            before = len(result)
            result = result.merge(
                right[keep],
                how="left",
                left_on=join.left_on,
                right_on=join.right_on,
                validate="many_to_one",
            )
            if len(result) != before:
                raise ValueError(f"join with {join.right_table!r} changed row count")
            if join.right_on != join.left_on:
                result = result.drop(columns=[join.right_on])
        return result

    def materialize(self, run_dir: str | os.PathLike) -> tuple[str, dict]:
        self.validate()
        run_path = Path(run_dir)
        prepared = run_path / "prepared"
        prepared.mkdir(parents=True, exist_ok=True)
        frame = self._apply_joins(self._training_frame())
        frame = frame.drop(columns=list(self.identifier_columns or []), errors="raise")
        if isinstance(self.split_on, str):
            frame[self.split_on] = _typed_split_column(frame[self.split_on])
        path = save_parquet(frame, str(prepared / "train.parquet"))
        self._materialize_serving(prepared)
        manifest = {
            "training_table": self.training_table,
            "serving_table": self.serving_table,
            "target": self.target,
            "serving_columns": list(self.serving_columns or []),
            "future_known": list(self.future_known),
            "streams": {
                name: {k: v for k, v in spec.items() if k != "path"}
                for name, spec in self.streams.items()
            },
            "identifier_columns": list(self.identifier_columns or []),
            "split_on": self.split_on,
            "joins": [asdict(join) for join in self.joins if join.decision == "accepted"],
            **({"notes": self.notes} if self.notes else {}),
            **({"column_notes": dict(self.column_notes)} if self.column_notes else {}),
        }
        with open(prepared / "api_plan.json", "w") as handle:
            json.dump(manifest, handle, indent=2)
        return path, manifest

    def _materialize_serving(self, prepared: Path) -> str | None:
        name = self.serving_table
        if not name or name == self.training_table or name not in self.tables:
            return None
        rows = self._apply_joins(load_table(self.tables[name]["path"]))
        keep = [
            c
            for c in rows.columns
            if c != self.target
            and c not in set(self.identifier_columns or [])
            and (self.serving_columns is None or c in self.serving_columns)
        ]
        rows = rows[keep]
        if isinstance(self.split_on, str) and self.split_on in rows.columns:
            rows[self.split_on] = _typed_split_column(rows[self.split_on])
        return save_parquet(rows, str(prepared / "serving.parquet"))


def _load_pipeline_manifest(path: Path) -> dict:
    with open(path / "pipeline.json") as handle:
        manifest = json.load(handle)
    return {
        "pipeline": Pipeline.from_dict(manifest["pipeline"]),
        "feature_names": manifest["feature_names"],
        "task_type": manifest["task_type"],
        "target_transform": manifest.get("target_transform", "none"),
        "objective": manifest.get("objective"),
        "streams": manifest.get("streams", {}),
        "training_table": manifest.get("training_table"),
        "fitted_on": manifest.get("fitted_on"),
        "input_dtypes": manifest.get("input_dtypes") or {},
    }


class FeaturePipeline:
    """Model-agnostic, replayable feature pipeline produced by a run.

    Plug into any downstream model (LightGBM, XGBoost, CatBoost, TabPFN/TabICL,
    Kumo, linear/GLM):
    - ``run.features.training_table()`` returns the leakage-safe OOF training matrix.
    - ``run.features.transform(new_rows)`` replays the fitted recipe on new rows.
    - ``run.features.describe()`` documents every feature's lineage and recipe.
    - ``run.features.save("my_features")`` exports a standalone model-free artifact.
    """

    def __init__(
        self,
        path: str | os.PathLike,
        *,
        run_dir: str | os.PathLike | None = None,
        _manifest: dict | None = None,
    ):
        self.path = str(Path(path).resolve())
        self._run_dir = None if run_dir is None else str(Path(run_dir).resolve())
        self._manifest = (
            _manifest if _manifest is not None else _load_pipeline_manifest(Path(self.path))
        )
        plan_path = Path(self.path) / "api_plan.json"
        if plan_path.exists():
            with open(plan_path) as handle:
                self._plan = json.load(handle)
        else:
            self._plan = {}

    @classmethod
    def load(cls, path: str | os.PathLike) -> FeaturePipeline:
        return cls(path)

    @property
    def feature_names(self) -> list[str]:
        """Exact ordered columns emitted by the learned feature pipeline."""
        return list(self._manifest["feature_names"])

    @property
    def required_streams(self) -> list[str]:
        return self._manifest["pipeline"].required_streams()

    def _raw_frame(self, rows: pd.DataFrame | str | os.PathLike) -> pd.DataFrame:
        if isinstance(rows, pd.DataFrame):
            return rows.copy()
        path = Path(rows).expanduser().resolve()
        if path.is_dir():
            serving = self._plan.get("serving_table")
            if not serving:
                paths = table_paths(path)
                if len(paths) != 1:
                    raise ValueError(
                        "pipeline has no serving-table name; pass a dataframe or file"
                    )
                path = paths[0]
            else:
                path = path / serving
        return load_table(str(path))

    def _prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame
        for join in self._plan.get("joins", []):
            missing = [col for col in join["columns"] if col not in result.columns]
            if not missing:
                continue
            right = load_table(str(Path(self.path) / "static" / join["right_table"]))
            keep = [join["right_on"], *missing]
            before = len(result)
            result = result.merge(
                right[keep],
                how="left",
                left_on=join["left_on"],
                right_on=join["right_on"],
                validate="many_to_one",
            )
            if len(result) != before:
                raise ValueError(f"join with {join['right_table']!r} changed row count")
            if join["right_on"] != join["left_on"]:
                result = result.drop(columns=[join["right_on"]])
        split_on = self._plan.get("split_on")
        if isinstance(split_on, str) and split_on in result:
            result[split_on] = _typed_split_column(result[split_on])
        hidden = [
            *list(self._plan.get("identifier_columns") or []),
            *([self._plan["target"]] if self._plan.get("target") else []),
        ]
        return result.drop(columns=hidden, errors="ignore")

    def _known_past(self, known_past) -> pd.DataFrame | None:
        if known_past is None:
            return None
        return self._prepare(self._raw_frame(known_past))

    def transform(
        self,
        rows: pd.DataFrame | str | os.PathLike,
        streams: dict | None = None,
        *,
        include_input: bool = False,
        known_past: pd.DataFrame | str | os.PathLike | None = None,
    ) -> pd.DataFrame:
        """Apply the learned feature pipeline to new raw rows."""
        raw = self._raw_frame(rows)
        matrix = feature_table_bundle(
            self._manifest,
            self._prepare(raw.copy()),
            streams=streams,
            known_past=self._known_past(known_past),
        )
        if len(matrix) != len(raw):
            raise ValueError(
                "the learned feature pipeline changed the number of rows; "
                "features cannot be aligned to the input table"
            )
        matrix.index = raw.index
        if not include_input:
            return matrix
        enriched = raw.copy()
        for name in matrix.columns:
            enriched[name] = matrix[name].to_numpy()
        return enriched

    def describe(self) -> pd.DataFrame:
        """One readable lineage row per learned feature (no fitted lookups dumped)."""
        input_columns = list(self._plan.get("serving_columns") or [])
        for join in self._plan.get("joins", []):
            input_columns.extend(join.get("columns") or [])
        return describe_features_frame(
            self._manifest["pipeline"], self.feature_names, input_columns=input_columns
        )

    def training_table(self, *, include_target: bool = True) -> pd.DataFrame:
        """Return the leakage-safe OOF training matrix from the run directory."""
        if self._run_dir is None:
            raise ValueError(
                "training_table() requires a FeaturePipeline attached to a Run; "
                "standalone exported pipelines only transform new rows."
            )
        source = self._manifest.get("training_table")
        if not source:
            raise ValueError("this run did not record a reusable training table")
        root = Path(self._run_dir).resolve()
        path = (root / source).resolve()
        if root not in path.parents:
            raise ValueError("training-table reference leaves the run directory")
        table = load_table(str(path))
        columns = self.feature_names
        missing = [c for c in columns if c not in table]
        if missing:
            raise ValueError(f"recorded training table is missing features {missing}")
        if include_target:
            target = self._plan.get("target")
            if not target:
                j_path = root / "run_journal.json"
                if j_path.exists():
                    with open(j_path) as handle:
                        target = (json.load(handle).get("task") or {}).get("target")
            if not target or target not in table:
                raise ValueError("recorded training table does not contain the run target")
            columns = [*columns, target]
        return table.loc[:, columns].copy()

    def save(self, destination: str | os.PathLike) -> str:
        """Save a standalone, model-free feature pipeline artifact."""
        dest = Path(destination).expanduser().resolve()
        if dest.exists():
            raise ValueError(f"destination already exists: {dest}")
        dest.mkdir(parents=True)
        with open(Path(self.path) / "pipeline.json") as handle:
            manifest = json.load(handle)
        manifest.pop("model_paths", None)
        with open(dest / "pipeline.json", "w") as handle:
            json.dump(manifest, handle, indent=2)
        plan_path = Path(self.path) / "api_plan.json"
        if plan_path.exists():
            shutil.copy2(plan_path, dest / "api_plan.json")
        static_dir = Path(self.path) / "static"
        if static_dir.exists():
            shutil.copytree(static_dir, dest / "static")
        return str(dest)


class Bundle:
    """Deployable predictor: the learned FeaturePipeline plus the refitted LightGBM model."""

    def __init__(self, path: str | os.PathLike):
        self.path = str(Path(path).resolve())
        self._bundle = load_bundle(self.path)
        self.features = FeaturePipeline(self.path, _manifest=self._bundle)
        self._plan = self.features._plan

    @classmethod
    def load(cls, path: str | os.PathLike) -> Bundle:
        return cls(path)

    def save(self, destination: str | os.PathLike) -> str:
        destination = str(Path(destination).resolve())
        if os.path.exists(destination):
            raise ValueError(f"destination already exists: {destination}")
        shutil.copytree(self.path, destination)
        return destination

    @property
    def feature_names(self) -> list[str]:
        return self.features.feature_names

    def feature_table(
        self,
        rows: pd.DataFrame | str | os.PathLike,
        streams: dict | None = None,
        *,
        include_input: bool = False,
        known_past: pd.DataFrame | str | os.PathLike | None = None,
    ) -> pd.DataFrame:
        return self.features.transform(
            rows, streams=streams, include_input=include_input, known_past=known_past
        )

    def describe_features(self) -> pd.DataFrame:
        return self.features.describe()

    def predict(
        self,
        rows: pd.DataFrame | str | os.PathLike,
        streams: dict | None = None,
        known_past: pd.DataFrame | str | os.PathLike | None = None,
    ):
        return predict_bundle(
            self._bundle,
            self.features._prepare(self.features._raw_frame(rows)),
            streams=streams,
            known_past=self.features._known_past(known_past),
        )


class Run:
    """A finalized run: its learned FeaturePipeline, ready-to-serve Bundle, journal, and reports."""

    def __init__(self, run_dir: str | os.PathLike):
        self.run_dir = str(Path(run_dir).resolve())
        bundle_dir = Path(self.run_dir) / "bundle"
        self.bundle = Bundle(bundle_dir)
        self.features = FeaturePipeline(
            bundle_dir, run_dir=self.run_dir, _manifest=self.bundle._bundle
        )

    @property
    def journal(self) -> dict:
        with open(Path(self.run_dir) / "run_journal.json") as handle:
            return json.load(handle)

    def report_path(self, format: str = "markdown") -> Path:
        """Path to the Markdown or sanitized JSON report."""
        suffixes = {"markdown": "md", "json": "json"}
        if format not in suffixes:
            raise ValueError("report format must be 'markdown' or 'json'")
        path = Path(self.run_dir) / f"run_report.{suffixes[format]}"
        if not path.exists():
            raise ValueError(f"this run does not contain a {format} report")
        return path

    def report(self, format: str = "markdown") -> str:
        path = self.report_path(format)
        with open(path, encoding="utf-8") as handle:
            return handle.read()

    def training_features(self, *, include_target: bool = True) -> pd.DataFrame:
        """Leakage-safe OOF training matrix for bringing your own model."""
        return self.features.training_table(include_target=include_target)

    def explain_features(
        self,
        model: Any = None,
        *,
        language: str = "en",
        max_features: int = 15,
        force: bool = False,
    ) -> FeatureGuideResult:
        """Generate (or return cached) plain-language Feature Breakdown for the run."""
        return explain_run_features(
            self.run_dir,
            model=model,
            language=language,
            max_features=max_features,
            force=force,
        )

    def feature_guide(self) -> str:
        """Read the saved Markdown feature guide if ``explain_features()`` has been run."""
        path = Path(self.run_dir) / "feature_guide.md"
        if not path.exists():
            raise ValueError(
                "this run has no feature guide yet; call run.explain_features() or "
                "agent.explain_features(run) first"
            )
        return path.read_text(encoding="utf-8")


class Agent:
    """Feature-discovery agent for row-wise (i.i.d.) tabular datasets."""

    workflow = "iid"

    def __init__(
        self,
        model: Any = None,
        *,
        run_root: str | os.PathLike = "runs",
        val_fraction: float = 0.2,
        holdout_fraction: float | None = 0.2,
        fit_time_budget_s: float | None = None,
        verbose: bool = True,
    ):
        self.model = model
        self.run_root = Path(run_root).expanduser().resolve()
        self.val_fraction = val_fraction
        self.holdout_fraction = holdout_fraction
        self.fit_time_budget_s = fit_time_budget_s
        self.verbose = verbose

    def inspect(self, source: pd.DataFrame | str | os.PathLike) -> DataPlan:
        if isinstance(source, pd.DataFrame):
            profile = {
                "source": None,
                "tables": {"dataframe": profile_dataframe(source)},
                "training_table": "dataframe",
                "serving_table": None,
                "target_candidates": sorted(
                    list(source.columns),
                    key=lambda column: (
                        str(column).lower()
                        not in {"target", "label", "response", "outcome", "y"},
                        str(column).lower(),
                    ),
                ),
                "ordering_candidates": [
                    column
                    for column in source.columns
                    if pd.api.types.is_datetime64_any_dtype(source[column])
                    or any(
                        token in str(column).lower() for token in ("date", "time", "timestamp")
                    )
                ],
                "serving_columns": None,
                "identifier_columns": propose_identifier_columns(source),
                "joins": [],
                "training_only_columns": list(source.columns),
            }
            plan = DataPlan.from_profile(profile)
            plan._frame = source.copy()
            return plan
        return DataPlan.from_profile(profile_collection(source))

    def _resolved_model(self):
        return resolve_model(self.model)

    def _validate_workflow(self, plan: DataPlan) -> None:
        if (
            plan.split_on is not False
            or plan.forecast_horizon is not None
            or plan.forecast_length is not None
            or plan.embargo is not None
        ):
            raise ValueError(
                "Agent is for independent rows and requires plan.split_on = False; "
                "use ForecastingAgent for predictions into the future"
            )

    def run(
        self,
        plan: DataPlan,
        prompt: str | None = None,
        *,
        verbose: bool | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> Run:
        plan.validate()
        self._validate_workflow(plan)
        resolved_model = self._resolved_model()
        show_progress = self.verbose if verbose is None else verbose
        started = time.monotonic()

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = self.run_root / f"{stamp}-{uuid4().hex[:8]}"
        data_path, manifest = plan.materialize(run_dir)
        manifest["workflow"] = self.workflow
        manifest["forecast_horizon"] = plan.forecast_horizon
        manifest["forecast_length"] = plan.forecast_length
        manifest["embargo"] = plan.embargo
        spec = TaskSpec(
            target=str(plan.target),
            task_type=plan.task_type,
            metric=plan.metric,
            notes=plan.notes,
            column_notes=plan.column_notes,
            n_splits=plan.n_splits,
            seed=plan.seed,
            target_transform=plan.target_transform,
            objective=plan.objective,
            forecast_horizon=plan.forecast_horizon,
            forecast_length=plan.forecast_length,
            embargo=plan.embargo,
        )
        session = RunSession(
            str(run_dir),
            data_path,
            spec,
            val_fraction=self.val_fraction,
            holdout_fraction=self.holdout_fraction,
            split_on=plan.split_on if isinstance(plan.split_on, str) else None,
            serving_columns=plan.serving_columns,
            serving_path=_existing(run_dir / "prepared" / "serving.parquet"),
            future_known=plan.future_known,
            fit_time_budget_s=self.fit_time_budget_s,
            streams=plan.streams or None,
            workflow=self.workflow,
        )
        if show_progress:
            resolved_spec = session.resolved()
            direction = (
                "higher is better" if greater_is_better(resolved_spec.metric) else "lower is better"
            )
            model_label = (
                resolved_model
                if isinstance(resolved_model, str)
                else (self.model if isinstance(self.model, str) else type(resolved_model).__name__)
            )
            print(
                f"[tabular-agent] starting {self.workflow} run — "
                f"target: {resolved_spec.target} | metric: {resolved_spec.metric} ({direction}) | "
                f"model: {model_label}",
                flush=True,
            )
        try:
            run_agent(
                session,
                prompt
                or "Inspect the data, discover honest leakage-safe features, and finalize the run.",
                model=resolved_model,
                verbose=show_progress,
                on_event=on_event,
            )
        except Exception as error:
            try:
                self._package(session, plan, manifest, run_dir)
            except Exception as finalize_error:  # noqa: BLE001
                error.add_note(
                    f"Finalizing what the run built also failed: {finalize_error!r}"
                )
                raise
            error.add_note(
                "The agent run failed, but what it built was finalized: "
                f"ta.Run({str(run_dir)!r})"
            )
            raise
        run = self._package(session, plan, manifest, run_dir)
        if show_progress:
            elapsed = time.monotonic() - started
            target_loc = run.report_path() if hasattr(run, "report_path") else run.run_dir
            print(
                f"[tabular-agent] done in {elapsed:.1f}s -> {target_loc}",
                flush=True,
            )
        return run

    def _package(self, session, plan: DataPlan, manifest: dict, run_dir: Path) -> Run:
        bundle_path = run_dir / "bundle"
        if not (bundle_path / "pipeline.json").exists():
            finalize_run(session)
        static_dir = bundle_path / "static"
        for join in plan.joins:
            if join.decision != "accepted":
                continue
            static_dir.mkdir(exist_ok=True)
            shutil.copy2(plan.tables[join.right_table]["path"], static_dir / join.right_table)
        with open(bundle_path / "api_plan.json", "w") as handle:
            json.dump(manifest, handle, indent=2)
        update_report_contract(str(run_dir), manifest)
        run = Run(run_dir)
        _warn_if_serving_rows_fail(run, plan)
        return run

    def explain_features(
        self,
        run: Run | str | os.PathLike,
        *,
        language: str = "en",
        max_features: int = 15,
        force: bool = False,
    ) -> FeatureGuideResult:
        """Explain what this run's key features compute and why they help predict the target."""
        target_run = run if isinstance(run, Run) else Run(run)
        return explain_run_features(
            target_run.run_dir,
            model=self.model,
            language=language,
            max_features=max_features,
            force=force,
        )


class ForecastingAgent(Agent):
    """Feature-discovery agent for time-ordered forecasting under an explicit horizon contract."""

    workflow = "forecast"

    def __init__(
        self,
        model: Any = None,
        *,
        run_root: str | os.PathLike = "runs",
        val_fraction: float = 0.2,
        holdout_fraction: float | None = None,
        fit_time_budget_s: float | None = None,
        verbose: bool = True,
    ):
        super().__init__(
            model,
            run_root=run_root,
            val_fraction=val_fraction,
            holdout_fraction=holdout_fraction,
            fit_time_budget_s=fit_time_budget_s,
            verbose=verbose,
        )

    def _validate_workflow(self, plan: DataPlan) -> None:
        if not isinstance(plan.split_on, str):
            raise ValueError(
                "ForecastingAgent requires plan.split_on to name the confirmed time column"
            )
        if plan.forecast_horizon is None or plan.forecast_horizon <= 0:
            raise ValueError("ForecastingAgent requires a positive plan.forecast_horizon")
