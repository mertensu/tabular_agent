"""Serializable feature pipeline + predictor bundle.

``Pipeline.transform`` replays stored encoder parameters and stateless code steps
on new rows without ever needing the target column.
"""

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd

from ..models import predict_model
from ..target import invert_target


def _encoder_classes() -> dict[str, type]:
    from .encodings import CategoricalEncoder, FrequencyEncoder, OrdinalEncoder, TargetEncoder
    from .future_window import FutureWindowEncoder
    from .group_stats import GroupStatsEncoder
    from .history import HistoryEncoder
    from .streams import StreamAggregateEncoder

    return {
        "target": TargetEncoder,
        "frequency": FrequencyEncoder,
        "ordinal": OrdinalEncoder,
        "categorical": CategoricalEncoder,
        "group_stats": GroupStatsEncoder,
        "history": HistoryEncoder,
        "stream_aggregate": StreamAggregateEncoder,
        "future_window": FutureWindowEncoder,
    }


class Pipeline:
    def __init__(self, task_type: str):
        self.task_type = task_type
        self.steps: list[dict] = []

    def add_encoder(self, encoder) -> None:
        self.steps.append({"type": "encode", "encoder": encoder.to_dict()})

    def add_transform(
        self,
        code: str,
        func_name: str = "transform_features",
        new_columns: list[str] | None = None,
    ) -> None:
        """Persist a stateless df->df sandbox transform as an ordered step."""
        step = {"type": "transform", "code": code, "func_name": func_name}
        if new_columns is not None:
            step["new_columns"] = list(new_columns)
        self.steps.append(step)

    def add_filter(self, code: str, func_name: str = "keep_rows") -> None:
        """Record a train-only row filter (skipped during replay)."""
        self.steps.append(
            {"type": "filter", "code": code, "func_name": func_name, "train_only": True}
        )

    def stream_requirements(self) -> dict[str, dict]:
        """``{stream name: required columns and timestamps}`` derived from steps."""
        needed: dict[str, dict] = {}
        for step in self.steps:
            if step["type"] != "encode":
                continue
            enc = step["encoder"]
            if enc["kind"] != "stream_aggregate":
                continue
            needed.setdefault(enc["stream"], {
                "event_time": enc["event_time"],
                "observed_at": enc["observed_at"],
                "columns": [],
            })
            for col in [*enc["by"], enc["value"]]:
                if col not in needed[enc["stream"]]["columns"]:
                    needed[enc["stream"]]["columns"].append(col)
        return needed

    def required_streams(self) -> list[str]:
        """Named second inputs this pipeline cannot be replayed without."""
        return sorted(self.stream_requirements())

    def transform(
        self,
        df: pd.DataFrame,
        streams: dict | None = None,
        known_past: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Replay every non-train-only step on ``df``."""
        streams = streams or {}
        classes = _encoder_classes()
        out = df
        for step in self.steps:
            if step.get("train_only"):
                continue
            if step["type"] == "encode":
                kind = step["encoder"]["kind"]
                enc = classes[kind].from_dict(step["encoder"])
                if kind == "stream_aggregate":
                    out = enc.transform(out, streams.get(step["encoder"]["stream"]))
                elif kind == "future_window":
                    out = enc.transform(out, known_past=known_past)
                else:
                    out = enc.transform(out)
            elif step["type"] == "transform":
                from ..sandbox import run_transform

                out, _ = run_transform(out, step["code"], func_name=step["func_name"])
            else:
                raise ValueError(f"unknown step type: {step['type']}")
        return out

    def to_dict(self) -> dict:
        return {"task_type": self.task_type, "steps": self.steps}

    @classmethod
    def from_dict(cls, d: dict) -> "Pipeline":
        p = cls(d["task_type"])
        p.steps = d["steps"]
        return p


def input_dtypes(df: pd.DataFrame, exclude=()) -> dict[str, str]:
    """``{column: dtype name}`` of the rows a lineage was built from."""
    return {c: str(t) for c, t in df.dtypes.items() if c not in set(exclude)}


def conform_input_dtypes(df: pd.DataFrame, dtypes: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    """Restore lossless numeric training dtypes on serving columns before replay."""
    out, notes = df, []
    for col, want in dtypes.items():
        if col not in df.columns or str(df[col].dtype) == want:
            continue
        have = df[col]
        try:
            target = np.dtype(want)
        except TypeError:
            continue
        if not pd.api.types.is_numeric_dtype(have) and not pd.api.types.is_bool_dtype(have):
            continue
        values = have.dropna()
        if target.kind in "iu":
            if not np.all(np.mod(values.astype(float), 1) == 0):
                continue
            new = have.astype(
                want if len(values) == len(have) else ("Int64" if target.kind == "i" else "UInt64")
            )
        elif target.kind == "f":
            new = have.astype(want)
        elif target.kind == "b":
            if len(values) != len(have) or not values.isin([0, 1]).all():
                continue
            new = have.astype(bool)
        else:
            continue
        if out is df:
            out = df.copy()
        out[col] = new
        notes.append(f"{col}: {have.dtype} -> {new.dtype}")
    return out, notes


def save_bundle(
    run_ctx,
    pipeline: Pipeline,
    model,
    feature_names,
    task_type: str,
    target_transform: str = "none",
    training_table: str | None = None,
    objective: str | None = None,
    fitted_on: dict | None = None,
    input_dtypes: dict[str, str] | None = None,
) -> str:
    """Save the replayable feature pipeline and single fitted LightGBM model."""
    bundle_dir = os.path.dirname(run_ctx.path("bundle", "_"))
    model_path = os.path.join(bundle_dir, "model_0.joblib")
    joblib.dump(model, model_path)
    manifest = {
        "pipeline": pipeline.to_dict(),
        "model_paths": ["model_0.joblib"],
        "feature_names": list(feature_names),
        "task_type": task_type,
        "target_transform": target_transform,
        "objective": objective,
    }
    if training_table is not None:
        manifest["training_table"] = training_table
    if fitted_on is not None:
        manifest["fitted_on"] = dict(fitted_on)
    if input_dtypes is not None:
        manifest["input_dtypes"] = dict(input_dtypes)
    requirements = pipeline.stream_requirements()
    if requirements:
        manifest["streams"] = requirements
    with open(os.path.join(bundle_dir, "pipeline.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return bundle_dir


def load_bundle(bundle_dir: str) -> dict:
    with open(os.path.join(bundle_dir, "pipeline.json")) as f:
        manifest = json.load(f)
    models = [joblib.load(os.path.join(bundle_dir, mp)) for mp in manifest["model_paths"]]
    return {
        "pipeline": Pipeline.from_dict(manifest["pipeline"]),
        "model": models[0],
        "models": models,
        "feature_names": manifest["feature_names"],
        "task_type": manifest["task_type"],
        "target_transform": manifest.get("target_transform", "none"),
        "objective": manifest.get("objective"),
        "streams": manifest.get("streams", {}),
        "training_table": manifest.get("training_table"),
        "fitted_on": manifest.get("fitted_on"),
        "input_dtypes": manifest.get("input_dtypes") or {},
    }


def feature_table_bundle(
    bundle: dict,
    raw_df: pd.DataFrame,
    streams: dict | None = None,
    known_past: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Replay lineage and return the exact ordered feature matrix for new rows."""
    streams = streams or {}
    requirements = bundle["pipeline"].stream_requirements()
    absent = [name for name in sorted(requirements) if name not in streams]
    if absent:
        needs = "; ".join(
            f"{name}: event time {requirements[name]['event_time']!r}, observation "
            f"time {requirements[name]['observed_at']!r}, plus "
            f"{requirements[name]['columns']}"
            for name in absent
        )
        raise ValueError(
            f"this bundle was built on stream(s) {absent} and cannot predict without "
            f"them or build features: pass streams={{name: frame}}. Each needs — {needs}."
        )
    raw_df, converted = conform_input_dtypes(raw_df, bundle.get("input_dtypes") or {})
    if converted:
        warnings.warn(
            "serving columns converted to their training type before replay: "
            + "; ".join(converted),
            stacklevel=2,
        )
    if known_past is not None:
        known_past, _ = conform_input_dtypes(known_past, bundle.get("input_dtypes") or {})
    features = bundle["pipeline"].transform(raw_df, streams=streams, known_past=known_past)
    missing = [name for name in bundle["feature_names"] if name not in features]
    if missing:
        raise ValueError(
            "the learned feature pipeline did not produce the model columns "
            f"{missing}; the bundle cannot be replayed"
        )
    X = features.loc[:, bundle["feature_names"]].copy()
    for col in X.columns:
        if isinstance(X[col].dtype, pd.api.extensions.ExtensionDtype) and (
            pd.api.types.is_numeric_dtype(X[col].dtype)
        ):
            X[col] = X[col].astype("float64")
    return X


def predict_bundle(
    bundle: dict,
    raw_df: pd.DataFrame,
    streams: dict | None = None,
    known_past: pd.DataFrame | None = None,
) -> np.ndarray:
    """Replay the feature pipeline and predict with the shipped model."""
    X = feature_table_bundle(bundle, raw_df, streams=streams, known_past=known_past)
    task_type = bundle["task_type"]
    transform = bundle.get("target_transform", "none")
    preds = predict_model(bundle["model"], X, task_type)
    if transform != "none":
        preds = invert_target(transform, preds)
    return preds
