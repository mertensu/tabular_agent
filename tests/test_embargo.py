"""Tests for plan.embargo / TaskSpec.embargo (delayed & forward-window label purging)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic_ai.models.test import TestModel
import pytest

import tabular_agent as ta
from tabular_agent.cv import make_folds
from tabular_agent.search import RunSession
from tabular_agent.search.tools import fit_history, inspect_data
from tabular_agent.taskspec import TaskSpec


def _weekly_survival_panel(n_weeks: int = 80, n_entities: int = 10, seed: int = 0) -> pd.DataFrame:
    """Weekly landmarking panel (like event_next_12w) spanning ``n_weeks`` Mondays."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2023-01-02", periods=n_weeks, freq="7D")
    rows = []
    for w_idx, dt in enumerate(weeks):
        for ent in range(n_entities):
            x = float(rng.normal(0.0, 1.0))
            prob = 1.0 / (1.0 + np.exp(-(0.8 * x - 0.5 + 0.01 * w_idx)))
            y = int(rng.random() < prob)
            rows.append(
                {
                    "week_start": dt,
                    "entity_group": f"G{ent}",
                    "signal_x": x,
                    "age_weeks": w_idx + ent,
                    "event_next_12w": y,
                }
            )
    return pd.DataFrame(rows)


def test_make_folds_purges_embargo_on_datetime_and_numeric_order():
    df = _weekly_survival_panel(n_weeks=60, n_entities=4)
    y = df["event_next_12w"].to_numpy()
    order = df["week_start"].to_numpy()

    folds = make_folds(y, "binary", n_splits=4, seed=42, order=order, embargo=84)
    assert len(folds) >= 1
    for tr, va in folds:
        max_tr = pd.Timestamp(order[tr].max())
        min_va = pd.Timestamp(order[va].min())
        # Strict < : 84-day (12-week) label window cannot overlap min_va.
        assert max_tr < min_va - pd.Timedelta(days=84)

    # Numeric ordering works identically in numeric units.
    num_order = np.repeat(np.arange(100, dtype=float), 2)
    y_num = np.arange(len(num_order), dtype=float)
    num_folds = make_folds(y_num, "regression", n_splits=4, seed=42, order=num_order, embargo=10)
    assert len(num_folds) >= 1
    for tr, va in num_folds:
        assert num_order[tr].max() < num_order[va].min() - 10.0

    # Excessive embargo that empties every fold raises a clear error.
    with pytest.raises(ValueError, match="embargo="):
        make_folds(y_num, "regression", n_splits=4, seed=42, order=num_order, embargo=500)


def test_session_ordered_split_purges_before_val_and_holdout(tmp_path):
    df = _weekly_survival_panel(n_weeks=100, n_entities=6)
    src = tmp_path / "panel.parquet"
    df.to_parquet(src, index=False)

    spec = TaskSpec(
        target="event_next_12w",
        task_type="binary",
        metric="logloss",
        forecast_horizon=7.0,
        embargo=84.0,
    )
    session = RunSession(
        str(tmp_path / "run"),
        str(src),
        spec,
        val_fraction=0.30,
        holdout_fraction=0.20,
        split_on="week_start",
        serving_columns=["week_start", "entity_group", "signal_x", "age_weeks"],
        workflow="forecast",
    )

    work = pd.read_parquet(session.data_path)
    val = pd.read_parquet(session.val_path)
    holdout = pd.read_parquet(session.holdout_path)
    rec = session.split_record()

    assert work["week_start"].max() < val["week_start"].min() - pd.Timedelta(days=84)
    assert val["week_start"].max() < holdout["week_start"].min() - pd.Timedelta(days=84)
    assert rec["embargo"] == 84.0
    assert rec["n_purged"] > 0
    assert rec["n_work"] + rec["n_val"] + rec["n_holdout"] + rec["n_purged"] == len(df)


def test_session_rejects_embargo_on_random_split_or_too_small_remainder(tmp_path):
    df = _weekly_survival_panel(n_weeks=20, n_entities=3)
    src = tmp_path / "small.parquet"
    df.to_parquet(src, index=False)

    with pytest.raises(ValueError, match="embargo requires an ordered split"):
        RunSession(
            str(tmp_path / "bad_random"),
            str(src),
            TaskSpec(target="event_next_12w", embargo=14.0),
            split_on=None,
            workflow="iid",
        )

    session = RunSession(
        str(tmp_path / "too_large"),
        str(src),
        TaskSpec(target="event_next_12w", forecast_horizon=7.0, embargo=140.0),
        val_fraction=0.25,
        holdout_fraction=None,
        split_on="week_start",
        workflow="forecast",
    )
    with pytest.raises(ValueError, match="embargo="):
        _ = session.data_path


def test_fit_history_and_inspect_data_enforce_embargo_as_minimum_lag(tmp_path):
    df = _weekly_survival_panel(n_weeks=100, n_entities=5)
    src = tmp_path / "panel.parquet"
    df.to_parquet(src, index=False)

    spec = TaskSpec(
        target="event_next_12w",
        task_type="binary",
        metric="logloss",
        forecast_horizon=7.0,  # 1 week forecast lead, but 12-week delayed label!
        embargo=84.0,
        n_splits=3,
    )
    session = RunSession(
        str(tmp_path / "run"),
        str(src),
        spec,
        val_fraction=0.20,
        holdout_fraction=None,
        split_on="week_start",
        serving_columns=["week_start", "entity_group", "signal_x", "age_weeks"],
        workflow="forecast",
    )

    info = inspect_data(session)
    bounds = info["temporal_bounds"]
    assert bounds["embargo"] == 84.0
    assert bounds["min_history_window"] >= 84.0

    # A 28-day window is >= forecast_horizon (7), but shorter than embargo (84) -> refused!
    with pytest.raises(ValueError, match="shorter than"):
        fit_history(
            session,
            by=["entity_group"],
            value="event_next_12w",
            windows=[(28, "mean")],
        )


def test_dataplan_embargo_validation_save_load_and_end_to_end_run(tmp_path):
    df = _weekly_survival_panel(n_weeks=100, n_entities=5)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    df.to_parquet(data_dir / "train.parquet", index=False)

    agent = ta.ForecastingAgent(
        model=TestModel(call_tools=[]),
        run_root=tmp_path / "runs",
        val_fraction=0.25,
        holdout_fraction=0.20,
        verbose=False,
    )
    plan = agent.inspect(data_dir)
    plan.target = "event_next_12w"
    plan.metric = "logloss"
    plan.serving_columns = ["week_start", "entity_group", "signal_x", "age_weeks"]
    plan.split_on = "week_start"
    plan.forecast_horizon = 7.0
    plan.embargo = 84.0
    plan.reject_identifier_proposals()
    plan.reject_joins()
    plan.validate()

    assert "embargo            84" in plan.summary()

    # Save / reload roundtrip preserves embargo cleanly.
    plan_file = tmp_path / "plan.json"
    plan.save(plan_file)
    reloaded = ta.DataPlan.load(plan_file)
    assert reloaded.embargo == 84.0

    # Validation rejects non-positive embargo and embargo on random splits.
    bad_plan = ta.DataPlan.load(plan_file)
    bad_plan.embargo = 0.0
    with pytest.raises(ValueError, match="embargo must be positive"):
        bad_plan.validate()

    bad_random = ta.DataPlan.load(plan_file)
    bad_random.split_on = False
    with pytest.raises(ValueError, match="embargo needs an ordered split"):
        bad_random.validate()

    # Full end-to-end run: splits purged, refit on train+val still respects holdout embargo,
    # and report explicitly records embargo + purged rows.
    run = agent.run(reloaded)
    split = run.journal["split"]
    assert split["embargo"] == 84.0
    assert split["n_purged"] > 0
    report = run.report()
    assert "embargo 84" in report
    assert "purged" in report
