"""Tests for Phase 3 feature discovery tools and first-class FeaturePipeline."""

import json
import os

import numpy as np
import pandas as pd
import pytest

import tabular_agent as ta
from tabular_agent.features import (
    ENCODER_CLASSES,
    FrequencyEncoder,
    GroupStatsEncoder,
    SandboxError,
    TargetEncoder,
    load_bundle,
    predict_bundle,
    refit_lineage,
)
from tabular_agent.io import load_table
from tabular_agent.reporting import describe_features_frame
from tabular_agent.search import diagnostics, journal
from tabular_agent.search.finalize import finalize_run
from tabular_agent.search.ruler import load_lineage
from tabular_agent.search.session import RunSession
from tabular_agent.search.tools import (
    compose_tables,
    filter_rows,
    fit_encoding,
    fit_future_covariate_window,
    fit_group_stats,
    inspect_data,
    prune_steps,
    transform_features,
)
from tabular_agent.taskspec import TaskSpec


@pytest.fixture
def reg_session(tmp_path):
    rng = np.random.default_rng(7)
    n = 300
    a = rng.choice(["a1", "a2", "a3"], size=n)
    b = rng.choice(["b1", "b2", "b3"], size=n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    pair_effect = np.where((a == "a1") & (b == "b1"), 5.0, 0.0) + np.where(
        (a == "a2") & (b == "b2"), -4.0, 0.0
    )
    y = 2.0 * x1 - 1.5 * x2 + pair_effect + rng.normal(scale=0.5, size=n) + 20.0
    df = pd.DataFrame({"a": a, "b": b, "x1": x1, "x2": x2, "y": y})
    path = str(tmp_path / "reg.csv")
    df.to_csv(path, index=False)
    s = RunSession(
        str(tmp_path / "run"),
        path,
        TaskSpec(target="y", task_type="regression", metric="rmse", n_splits=3),
        holdout_fraction=0.15,
    )
    inspect_data(s)
    return s


# ------------------------------------------------ composite keys in fit_encoding


def test_composite_key_target_and_frequency_encoding_roundtrip(reg_session):
    freq = fit_encoding(reg_session, [["a", "b"]], "frequency")
    assert freq["new_columns"] == ["a__x__b_freq"]
    assert freq["probe_score"] is not None

    te = fit_encoding(
        reg_session, [["a", "b"]], "target", stats=["mean", "std"], table=freq["table"]
    )
    assert te["new_columns"] == ["a__x__b_te", "a__x__b_te_std"]
    assert te["probe_score"] is not None

    lineage = load_lineage(reg_session.resolve_table(te["table"]), "regression")
    # JSON roundtrip + unseen composite pair fallback
    revived_freq = ENCODER_CLASSES["frequency"].from_dict(
        json.loads(json.dumps(lineage.steps[0]["encoder"]))
    )
    revived_te = ENCODER_CLASSES["target"].from_dict(
        json.loads(json.dumps(lineage.steps[1]["encoder"]))
    )
    assert isinstance(revived_freq, FrequencyEncoder)
    assert isinstance(revived_te, TargetEncoder)

    unseen = pd.DataFrame({"a": ["a1", "brand_new"], "b": ["b1", "nope"], "x1": [0.0, 1.0], "x2": [0.0, 1.0]})
    out_freq = revived_freq.transform(unseen)
    assert out_freq["a__x__b_freq"].iloc[1] == 0.0
    out_te = revived_te.transform(unseen)
    assert np.isfinite(out_te["a__x__b_te"]).all()

    # refit_lineage reproduces cleanly
    rows = load_table(reg_session.data_path)
    refit_df, refit_pipe = refit_lineage(lineage, rows, reg_session.resolved())
    assert "a__x__b_freq" in refit_df.columns
    assert "a__x__b_te" in refit_df.columns

    # Feature catalog flattens composite source columns cleanly
    catalog = describe_features_frame(
        refit_pipe, ["x1", "x2", "a__x__b_freq", "a__x__b_te", "a__x__b_te_std"], input_columns=["a", "b", "x1", "x2"]
    ).set_index("feature")
    assert catalog.loc["a__x__b_freq", "source_columns"] == ["a", "b"]
    assert catalog.loc["a__x__b_te", "source_columns"] == ["a", "b"]


# ---------------------------------------------- batched stats in fit_group_stats


def test_batched_group_stats_end_to_end(reg_session):
    out = fit_group_stats(
        reg_session, by=["a"], value="x1", stats=["mean", "std", "count"]
    )
    assert out["new_columns"] == ["a_x1_mean", "a_x1_std", "a_x1_count"]
    assert out["probe_score"] is not None

    lineage = load_lineage(reg_session.resolve_table(out["table"]), "regression")
    revived = ENCODER_CLASSES["group_stats"].from_dict(
        json.loads(json.dumps(lineage.steps[0]["encoder"]))
    )
    assert isinstance(revived, GroupStatsEncoder)
    assert revived.output_columns == ["a_x1_mean", "a_x1_std", "a_x1_count"]

    raw = load_table(reg_session.source_path).drop(columns=["y"])
    transformed = revived.transform(raw)
    for col in out["new_columns"]:
        assert col in transformed.columns
        assert np.isfinite(transformed[col]).all()

    # refit_lineage preserves all batched columns
    work = load_table(reg_session.data_path)
    refit_df, refit_pipe = refit_lineage(lineage, work, reg_session.resolved())
    for col in out["new_columns"]:
        assert col in refit_df.columns

    catalog = describe_features_frame(
        refit_pipe, ["x1", *out["new_columns"]], input_columns=["a", "b", "x1", "x2"]
    ).set_index("feature")
    assert catalog.loc["a_x1_std", "kind"] == "group_stats"
    assert "std" in catalog.loc["a_x1_std", "definition"]


# ------------------------------------------------ compose_tables and prune_steps


def test_compose_tables_merges_sibling_branches_and_skips_duplicates(reg_session):
    branch_a = transform_features(
        reg_session,
        "def transform_features(df):\n"
        "    df = df.copy()\n"
        "    df['x_sum'] = df['x1'] + df['x2']\n"
        "    return df\n",
    )
    branch_b = fit_encoding(reg_session, [["a", "b"]], "target", stats=["mean"])
    # Also test shared prefix deduplication: extend branch_a and merge with branch_a
    branch_c = fit_group_stats(
        reg_session, by=["a"], value="x1", stats=["mean", "std"], table=branch_a["table"]
    )

    merged = compose_tables(reg_session, branch_c["table"], branch_b["table"])
    assert merged["n_steps_added"] == 1
    assert merged["new_columns"] == ["a__x__b_te"]
    assert merged["probe_score"] is not None

    # Merging branch_a into merged detects no extra steps and raises cleanly
    with pytest.raises(ValueError, match="no lineage steps beyond"):
        compose_tables(reg_session, merged["table"], branch_a["table"])

    # Finalize and replay on raw rows
    state = journal.load(reg_session.run_dir)
    for t in state["tables"]:
        if t["path"] == merged["table"]:
            t["probe_score"] = 0.01
            demo = {"gain": 5.0, "paired_se": 0.01, "mode": "paired_bootstrap"}
            t["probe_vs_source_interval"] = demo
            t["probe_vs_eligible_ancestor_interval"] = demo
    journal.save(reg_session.run_dir, state)
    fin = finalize_run(reg_session)

    bundle = load_bundle(os.path.join(reg_session.run_dir, fin["bundle_dir"]))
    assert "x_sum" in bundle["feature_names"]
    assert "a__x__b_te" in bundle["feature_names"]
    raw = load_table(reg_session.source_path).drop(columns=["y"])
    preds = predict_bundle(bundle, raw)
    assert len(preds) == len(raw) and np.isfinite(preds).all()


def test_compose_tables_refuses_future_window_after_filter_rows(tmp_path):
    days = pd.date_range("2020-01-01", periods=160)
    df = pd.DataFrame({"shop": np.repeat(["a", "b"], len(days)), "date": np.tile(days, 2)})
    df["open"] = (df["date"].dt.dayofweek != 6).astype(int)
    df["y"] = df["open"] * 50.0 + 1.0
    path = tmp_path / "shops.csv"
    df.to_csv(path, index=False)
    s = RunSession(
        str(tmp_path / "run"),
        str(path),
        TaskSpec(target="y", n_splits=3, forecast_horizon=1.0, forecast_length=14.0),
        split_on="date",
        future_known=["open"],
        workflow="forecast",
    )
    inspect_data(s)
    filt = filter_rows(s, "def keep_rows(df):\n    return df['open'] == 1\n")
    win = fit_future_covariate_window(
        s, "open", [{"family": "trailing", "window": 7, "stat": "sum"}], by=["shop"]
    )
    with pytest.raises(ValueError, match="filter_rows"):
        compose_tables(s, filt["table"], win["table"])


def test_prune_steps_drops_step_and_checks_downstream_dependencies(reg_session):
    t1 = transform_features(
        reg_session,
        "def transform_features(df):\n"
        "    df = df.copy()\n"
        "    df['junk'] = df['x1'] * 0.0\n"
        "    return df\n",
    )
    t2 = transform_features(
        reg_session,
        "def transform_features(df):\n"
        "    df = df.copy()\n"
        "    df['good'] = df['x1'] * df['x2']\n"
        "    return df\n",
        table=t1["table"],
    )
    t3 = transform_features(
        reg_session,
        "def transform_features(df):\n"
        "    df = df.copy()\n"
        "    df['depends_on_good'] = df['good'] + 1.0\n"
        "    return df\n",
        table=t2["table"],
    )

    # Dropping step 1 ('junk') succeeds cleanly and keeps step 2 + 3
    pruned = prune_steps(reg_session, t3["table"], drop_steps=[1])
    assert pruned["n_steps"] == 2
    assert pruned["dropped_steps"] == [1]
    df_pruned = load_table(reg_session.resolve_table(pruned["table"]))
    assert "junk" not in df_pruned.columns
    assert "good" in df_pruned.columns
    assert "depends_on_good" in df_pruned.columns

    # Dropping step 2 ('good') when step 3 depends on it raises cleanly
    with pytest.raises(SandboxError, match="good"):
        prune_steps(reg_session, t3["table"], drop_steps=[2])


# ----------------------------------------- explore_data & cached explore_residuals


def test_explore_data_is_fast_readonly_and_sees_target(reg_session):
    before = journal.load(reg_session.run_dir)
    out = diagnostics.explore_data(
        reg_session,
        "def explore(df):\n"
        "    return {'n': len(df), 'has_y': 'y' in df.columns, 'mean_y': round(float(df['y'].mean()), 3)}\n",
    )
    assert out["result"]["has_y"] is True
    assert out["result"]["n"] == len(load_table(reg_session.data_path))
    assert journal.load(reg_session.run_dir) == before


def test_explore_residuals_caches_oof_predictions_on_disk(reg_session, monkeypatch):
    from tabular_agent import models as models_mod

    calls = {"n": 0}
    orig = models_mod.train_cv

    def counting_train_cv(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(diagnostics, "train_cv", counting_train_cv)

    code = (
        "def explore(df):\n"
        "    return {'n': len(df), 'mae': round(float(df['residual'].abs().mean()), 4)}\n"
    )
    first = diagnostics.explore_residuals(reg_session, code)
    second = diagnostics.explore_residuals(reg_session, code)

    assert calls["n"] == 1
    assert first["result"]["mae"] == second["result"]["mae"]
    assert os.path.exists(os.path.join(reg_session.run_dir, "oof_cache", "work.parquet"))


# --------------------------- standalone model-free FeaturePipeline & string multiclass


def test_feature_pipeline_exports_and_loads_without_model_file(tmp_path):
    from pydantic_ai.models.test import TestModel

    rng = np.random.default_rng(11)
    n = 150
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    noisy = x1 + 0.4 * rng.normal(size=n)
    label = np.where(noisy < -0.5, "alpha", np.where(noisy > 0.5, "gamma", "beta"))
    frame = pd.DataFrame({"x1": x1, "x2": x2, "grp": rng.choice(["g1", "g2"], size=n), "label": label})

    agent = ta.Agent(model=TestModel(call_tools=[]), run_root=tmp_path)
    plan = agent.inspect(frame)
    plan.target = "label"
    plan.serving_columns = ["x1", "x2", "grp"]
    plan.split_on = False

    run = agent.run(plan)

    # String-label multiclass end-to-end prediction works
    preds = run.bundle.predict(frame[["x1", "x2", "grp"]].iloc[:10])
    assert preds.shape == (10, 3)
    np.testing.assert_allclose(preds.sum(axis=1), 1.0, atol=1e-6)

    # First-class run.features API
    train_mat = run.features.training_table()
    assert "label" in train_mat.columns
    desc = run.features.describe()
    assert not desc.empty

    # Save standalone model-free feature pipeline and load it cleanly
    export_dir = tmp_path / "exported_features"
    run.features.save(export_dir)
    assert (export_dir / "pipeline.json").exists()
    assert not list(export_dir.glob("*.joblib"))

    loaded = ta.FeaturePipeline.load(export_dir)
    X_new = loaded.transform(frame[["x1", "x2", "grp"]].iloc[:5])
    assert list(X_new.columns) == loaded.feature_names
    assert len(X_new) == 5
    with pytest.raises(ValueError, match="attached to a Run"):
        loaded.training_table()


# ----------------------------------------- core harness & search-loop upgrades


def test_inspect_data_reports_temporal_bounds_for_ordered_runs(tmp_path, reg_session):
    assert "temporal_bounds" not in inspect_data(reg_session)

    days = pd.date_range("2020-01-01", periods=150)
    df = pd.DataFrame({"store": np.repeat(["s1", "s2"], len(days)), "date": np.tile(days, 2)})
    df["y"] = 10.0 + np.arange(len(df)) * 0.01
    path = tmp_path / "panel.csv"
    df.to_csv(path, index=False)
    s = RunSession(
        str(tmp_path / "ordered"),
        str(path),
        TaskSpec(target="y", n_splits=3, forecast_horizon=7.0, forecast_length=14.0),
        split_on="date",
        workflow="forecast",
    )
    info = inspect_data(s)
    tb = info["temporal_bounds"]
    assert tb["order_column"] == "date"
    assert tb["forecast_horizon"] == 7.0
    assert tb["forecast_length"] == 14.0
    assert tb["min_history_window"] >= tb["fold_reach"] >= 7.0
    assert tb["shortest_training_prefix"] < tb["longest_training_prefix"]


def test_global_incumbent_and_feature_gains_surface_on_tables(reg_session):
    out = transform_features(
        reg_session,
        "def transform_features(df):\n"
        "    df = df.copy()\n"
        "    df['const_zero'] = 0.0\n"
        "    df['strong'] = df['x1'] * 3.0\n"
        "    return df\n",
    )
    assert "best_table" in out and "vs_best_table" in out
    assert isinstance(out["top_features"], dict) and len(out["top_features"]) >= 1
    assert "const_zero" in out.get("zero_gain_columns", [])

    j_out = diagnostics.explore_journal(
        reg_session,
        "def explore(tables):\n"
        "    r = tables.iloc[0]\n"
        "    return {'top': r['top_features'], 'zeros': r['zero_gain_columns']}\n",
    )
    assert "const_zero" in j_out["result"]["zeros"]


def test_relative_group_stats_roundtrip_and_refuses_unservable_value(tmp_path, reg_session):
    out = fit_group_stats(
        reg_session,
        by=["a"],
        value="x1",
        stats=["mean", "std"],
        relative=["diff", "ratio", "zscore"],
    )
    assert out["new_columns"] == [
        "a_x1_mean",
        "a_x1_std",
        "a_x1_diff",
        "a_x1_ratio",
        "a_x1_zscore",
    ]
    assert out["probe_score"] is not None

    # JSON roundtrip + refit_lineage
    lineage = load_lineage(reg_session.resolve_table(out["table"]), "regression")
    revived = ENCODER_CLASSES["group_stats"].from_dict(
        json.loads(json.dumps(lineage.steps[0]["encoder"]))
    )
    raw = load_table(reg_session.source_path).drop(columns=["y"])
    tx = revived.transform(raw)
    np.testing.assert_allclose(tx["a_x1_diff"], raw["x1"] - tx["a_x1_mean"])
    refit_df, _ = refit_lineage(lineage, load_table(reg_session.data_path), reg_session.resolved())
    assert "a_x1_zscore" in refit_df.columns

    # Refused when `value` will not exist at predict time
    srv = RunSession(
        str(tmp_path / "srv_rel"),
        reg_session.source_path,
        TaskSpec(target="y", task_type="regression", metric="rmse", n_splits=3),
        serving_columns=["a", "b", "x2"],  # x1 absent at serving
    )
    inspect_data(srv)
    with pytest.raises(ValueError, match="will not exist at predict time"):
        fit_group_stats(srv, by=["a"], value="x1", stats=["mean"], relative=["diff"])


def test_sandbox_prebinds_np_and_pd_and_overlap_guard_gives_clear_error(reg_session):
    # No explicit `import numpy as np` or `import pandas as pd` needed
    exp = diagnostics.explore_data(
        reg_session,
        "def explore(df):\n"
        "    return {'n_na': int(pd.isna(df['x1']).sum()), 'mean': round(float(np.mean(df['x1'])), 3)}\n",
    )
    assert exp["result"]["n_na"] == 0

    t1 = transform_features(
        reg_session,
        "def transform_features(df):\n"
        "    df = df.copy()\n"
        "    df['abs_x1'] = np.abs(df['x1'])\n"
        "    return df\n",
    )
    assert "abs_x1" in t1["new_columns"]

    # Column overlap produces a clear actionable error instead of pandas' join crash
    enc = fit_encoding(reg_session, ["a"], "frequency")
    with pytest.raises(ValueError, match="already exist on"):
        fit_encoding(reg_session, ["a"], "frequency", table=enc["table"])


def test_history_compaction_keeps_recent_turns_and_shrinks_old_outputs():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ToolReturnPart

    from tabular_agent.search.agent import KEEP_RECENT_MESSAGES, _compact_history

    msgs = [ModelRequest(parts=[ToolReturnPart(tool_name="inspect_data", content={"big": "x" * 2000}, tool_call_id="c0")])]
    # Old explore_data and old large table return (outside KEEP_RECENT_MESSAGES)
    msgs.append(ModelRequest(parts=[ToolReturnPart(tool_name="explore_data", content={"rows": list(range(200))}, tool_call_id="c1")]))
    msgs.append(ModelRequest(parts=[ToolReturnPart(tool_name="transform_features", content={"table": "tables/t1.parquet", "probe_score": 0.42, "extra": "z" * 1000}, tool_call_id="c2")]))
    # Fill with KEEP_RECENT_MESSAGES recent messages
    for i in range(KEEP_RECENT_MESSAGES):
        msgs.append(ModelResponse(parts=[TextPart(f"turn {i}")]))

    compacted = _compact_history(msgs)
    assert len(compacted) == len(msgs)
    # Message 0 (opening) stays untouched
    assert compacted[0].parts[0].content["big"] == "x" * 2000
    # Old explore_data compacted
    assert compacted[1].parts[0].content["compacted"] is True
    assert compacted[1].parts[0].tool_call_id == "c1"
    # Old large transform_features preserves table & score
    assert compacted[2].parts[0].content["compacted"] is True
    assert compacted[2].parts[0].content["table"] == "tables/t1.parquet"
    assert compacted[2].parts[0].content["probe_score"] == 0.42
    # Recent turns verbatim
    assert compacted[-1].parts[0].content == f"turn {KEEP_RECENT_MESSAGES - 1}"


def test_compose_and_prune_missing_column_raise_retryable_value_error(reg_session):
    # Branch 1 drops column 'a'; Branch 2 encodes 'a' as categorical.
    dropped = transform_features(
        reg_session,
        "def transform_features(df):\n    return df.drop(columns=['a'])\n",
    )
    encoded = fit_encoding(reg_session, ["a"], "categorical")

    # Composing Branch 2 onto Branch 1 must raise ValueError (retryable), not KeyError.
    with pytest.raises(ValueError, match="missing column"):
        compose_tables(reg_session, base_table=dropped["table"], add_from=encoded["table"])

    # Pruning the step that created a derived column used by a later encoder also raises ValueError.
    derived = transform_features(
        reg_session,
        "def transform_features(df):\n    out = df.copy()\n    out['ab'] = out['a'].astype(str) + '_' + out['b'].astype(str)\n    return out\n",
    )
    encoded_derived = fit_encoding(reg_session, ["ab"], "categorical", table=derived["table"])
    with pytest.raises(ValueError, match="missing column"):
        prune_steps(reg_session, table=encoded_derived["table"], drop_steps=[1])
