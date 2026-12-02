"""The tool layer must work standalone — no LLM, no pydantic-ai."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from tabular_agent.features import SandboxError, load_bundle, predict_bundle
from tabular_agent.io import load_table
from tabular_agent.search import diagnostics, journal
from tabular_agent.search.brief import render_brief
from tabular_agent.search.finalize import finalize_run
from tabular_agent.search.session import RunSession
from tabular_agent.search.stop import StopPolicy, advisory, evaluate
from tabular_agent.search.tools import (
    fit_encoding,
    inspect_data,
    transform_features,
)
from tabular_agent.taskspec import TaskSpec

RAW = "the work table"

RATIO_CODE = """
import numpy as np
def transform_features(df):
    df = df.copy()
    df["ratio"] = df["x1"] / (np.abs(df["x2"]) + 1.0)
    return df
"""

SQUARE_CODE = """
def transform_features(df):
    df = df.copy()
    df["x1_sq"] = df["x1"] ** 2
    return df
"""

CUBE_CODE = """
def transform_features(df):
    df = df.copy()
    df["x2_cube"] = df["x2"] ** 3
    return df
"""


def mark_demonstrated(state: dict, index: int) -> None:
    """Make a fixture's synthetic score eligible for 0090/0094 terminal selection."""
    demonstrated = {"gain": 0.2, "block_sd": 0.01, "mode": "ordered_blocks"}
    state["tables"][index]["probe_vs_source_interval"] = demonstrated
    state["tables"][index]["probe_vs_eligible_ancestor_interval"] = demonstrated


@pytest.fixture
def session(tmp_path):
    rng = np.random.default_rng(0)
    n = 200
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "city": rng.choice(["berlin", "hamburg", "koeln"], size=n),
            "y": (x1 + 0.5 * x2 + rng.normal(scale=0.3, size=n) > 0).astype(int),
        }
    )
    data_path = str(tmp_path / "data.csv")
    df.to_csv(data_path, index=False)
    return RunSession(str(tmp_path / "run"), data_path, TaskSpec(target="y", n_splits=3))


def test_inspect_data_resolves_task_and_records_it(session):
    out = inspect_data(session)

    assert out["n_rows"] == 160
    assert out["task_type"] == "binary"
    assert out["target"]["name"] == "y"
    assert out["non_numeric_columns"] == ["city"]

    assert journal.load(session.run_dir)["task"] == {
        "target": "y",
        "task_type": "binary",
        "metric": out["metric"],
    }


def test_inspect_data_rejects_a_missing_target(tmp_path):
    path = str(tmp_path / "d.csv")
    pd.DataFrame({"a": [1, 2, 3]}).to_csv(path, index=False)
    s = RunSession(str(tmp_path / "run"), path, TaskSpec(target="nope"))
    with pytest.raises(ValueError, match="not in"):
        inspect_data(s)


def test_fit_encoding_makes_a_dropped_column_usable(session):
    inspect_data(session)
    out = fit_encoding(session, ["city"], "frequency")

    assert out["new_columns"] == ["city_freq"]
    assert out["non_numeric_columns"] == ["city"]
    assert out["probe_score"] is not None
    json.dumps(out)
    assert "city_freq" in load_table(os.path.join(session.run_dir, out["table"])).columns


def test_fit_encoding_records_the_table_in_the_journal(session):
    inspect_data(session)
    out = fit_encoding(session, ["city"], "frequency")

    tables = journal.load(session.run_dir)["tables"]
    assert [t["id"] for t in tables] == ["t1"]
    assert tables[0]["path"] == out["table"]
    assert tables[0]["method"] == "frequency"


def test_target_encoding_stores_oof_values_but_a_full_fit_encoder(session):
    """Honest out-of-fold values to train on, the all-rows encoder to serve."""
    inspect_data(session)
    out = fit_encoding(session, ["city"], "target")

    table = load_table(os.path.join(session.run_dir, out["table"]))
    lineage_path = os.path.join(session.run_dir, "tables", "t1.pipeline.json")
    with open(lineage_path) as f:
        lineage = json.load(f)
    encoder = lineage["steps"][0]["encoder"]
    assert encoder["kind"] == "target"
    assert encoder["stats"] == ["mean"]
    full_fit = pd.Series(table["city"].map(encoder["mapping"]["city"]["mean"]))
    assert not np.allclose(table["city_te"], full_fit)


def test_ordinal_encoding_needs_the_order_and_keeps_it(tmp_path):
    path = str(tmp_path / "d.csv")
    rng = np.random.default_rng(0)
    sizes = rng.choice(["small", "medium", "large"], size=60)
    rank = pd.Series(sizes).map({"small": 0, "medium": 1, "large": 2})
    pd.DataFrame({"size": sizes, "y": rank * 2.0 + rng.normal(size=60)}).to_csv(path, index=False)
    s = RunSession(str(tmp_path / "run"), path, TaskSpec(target="y", n_splits=3))
    inspect_data(s)

    with pytest.raises(ValueError, match="requires categories"):
        fit_encoding(s, ["size"], "ordinal")

    out = fit_encoding(
        s, ["size"], "ordinal", categories={"size": ["small", "medium", "large"]}
    )
    table = load_table(os.path.join(s.run_dir, out["table"]))
    assert list(table.loc[table["size"] == "large", "size_ord"].unique()) == [2.0]


def test_encoder_reaches_the_bundle_and_predicts_from_raw_rows(session):
    inspect_data(session)
    fit_encoding(session, ["city"], "frequency")
    state = journal.load(session.run_dir)
    state["work_probe"]["probe_score"] = 1.0
    state["tables"][0]["probe_score"] = 0.1
    mark_demonstrated(state, 0)
    journal.save(session.run_dir, state)
    out = finalize_run(session)

    bundle = load_bundle(os.path.join(session.run_dir, out["bundle_dir"]))
    assert [s["type"] for s in bundle["pipeline"].to_dict()["steps"]] == ["encode"]
    assert "city_freq" in bundle["feature_names"]

    raw = load_table(session.source_path).drop(columns=["y"])
    assert len(predict_bundle(bundle, raw)) == 200


def test_fit_encoding_refuses_to_encode_the_target(session):
    inspect_data(session)
    with pytest.raises(ValueError, match="refusing to encode the target"):
        fit_encoding(session, ["y"], "frequency")


def test_transform_features_derives_a_column_and_scores_it(session):
    inspect_data(session)
    out = transform_features(session, RATIO_CODE)

    assert out["new_columns"] == ["ratio"]
    assert out["probe_score"] is not None
    assert "new_column_gains" in out
    json.dumps(out)

    table = load_table(os.path.join(session.run_dir, out["table"]))
    assert "ratio" in table.columns
    assert list(table["y"]) == list(load_table(session.data_path)["y"])


def test_transform_code_cannot_see_the_target(session):
    inspect_data(session)
    code = "def transform_features(df):\n    df = df.copy()\n    df['leak'] = df['y']\n    return df\n"

    with pytest.raises(SandboxError, match="deliberately hidden"):
        transform_features(session, code)


def test_a_transform_may_not_name_a_column_after_the_target(session):
    inspect_data(session)
    code = "def transform_features(df):\n    df = df.copy()\n    df['y'] = df['x1']\n    return df\n"

    with pytest.raises(ValueError, match="which is the target"):
        transform_features(session, code)


def test_transform_records_the_code_not_the_columns(session):
    inspect_data(session)
    transform_features(session, RATIO_CODE)

    with open(os.path.join(session.run_dir, "tables", "t1.pipeline.json")) as f:
        lineage = json.load(f)
    assert [s["type"] for s in lineage["steps"]] == ["transform"]
    assert lineage["steps"][0]["code"] == RATIO_CODE

    row = journal.load(session.run_dir)["tables"][0]
    assert row["method"] == "transform"
    assert row["code"] == RATIO_CODE


def test_transform_stacks_on_an_encoded_table(session):
    inspect_data(session)
    enc = fit_encoding(session, ["city"], "frequency")
    code = (
        "def transform_features(df):\n"
        "    df = df.copy()\n"
        "    df['x1_per_city'] = df['x1'] / df['city_freq']\n"
        "    return df\n"
    )
    out = transform_features(session, code, table=enc["table"])

    assert out["source_table"] == enc["table"]
    with open(os.path.join(session.run_dir, "tables", "t2.pipeline.json")) as f:
        lineage = json.load(f)
    assert [s["type"] for s in lineage["steps"]] == ["encode", "transform"]


def test_transformed_features_reach_the_bundle_and_predict_from_raw_rows(session):
    inspect_data(session)
    transform_features(session, RATIO_CODE)
    state = journal.load(session.run_dir)
    state["work_probe"]["probe_score"] = 1.0
    state["tables"][0]["probe_score"] = 0.0
    mark_demonstrated(state, 0)
    journal.save(session.run_dir, state)
    final = finalize_run(session)

    bundle = load_bundle(os.path.join(session.run_dir, final["bundle_dir"]))
    assert "ratio" in bundle["feature_names"]

    raw = load_table(session.source_path).drop(columns=["y"])
    assert len(predict_bundle(bundle, raw)) == 200


def test_transform_must_preserve_the_rows(session):
    inspect_data(session)
    code = "def transform_features(df):\n    return df.head(10)\n"

    with pytest.raises(SandboxError, match="preserve the row index"):
        transform_features(session, code)


def _stalled_session(tmp_path, patience=1, max_refusals=3):
    rng = np.random.default_rng(0)
    n = 120
    x1 = rng.normal(size=n)
    df = pd.DataFrame({"x1": x1, "y": (x1 + rng.normal(scale=0.3, size=n) > 0).astype(int)})
    path = str(tmp_path / "d.csv")
    df.to_csv(path, index=False)
    s = RunSession(
        str(tmp_path / "run"),
        path,
        TaskSpec(target="y", n_splits=3),
        stop_policy=StopPolicy(patience=patience, max_refusals=max_refusals),
    )
    inspect_data(s)
    for i in range(patience + 1):
        transform_features(
            s,
            f"def transform_features(df):\n    df = df.copy()\n    df['c{i}'] = {i}\n    return df",
        )
    return s


def test_a_stalled_run_stops_being_allowed_to_build(tmp_path):
    s = _stalled_session(tmp_path)
    before = len(journal.load(s.run_dir)["tables"])

    out = transform_features(
        s, "def transform_features(df):\n    df = df.copy()\n    df['z'] = 1\n    return df"
    )

    assert out["refused"] is True
    assert out["next"] == "finalize_run"
    assert "no real improvement" in out["reason"]
    assert len(journal.load(s.run_dir)["tables"]) == before


def test_a_refusal_is_a_return_value_not_an_exception(tmp_path):
    pytest.importorskip("pydantic_ai")
    from tabular_agent.search.agent import _retryable

    s = _stalled_session(tmp_path)
    out = _retryable(
        lambda: transform_features(
            s, "def transform_features(df):\n    df = df.copy()\n    df['z'] = 1\n    return df"
        )
    )
    assert out["refused"] is True


def test_every_result_says_where_the_run_stands(session):
    inspect_data(session)
    transform_features(
        session,
        "def transform_features(df):\n    df = df.copy()\n    df['z'] = df['x1'] * 2\n    return df",
    )
    j = journal.load(session.run_dir)
    status = evaluate(j["tables"], session.resolved().metric, session.stop_policy)
    assert "best table so far" in advisory(status)

    transform_features(
        session,
        "def transform_features(df):\n    df = df.copy()\n    df['c'] = 1\n    return df",
    )
    j = journal.load(session.run_dir)
    status = evaluate(j["tables"], session.resolved().metric, session.stop_policy)
    note = advisory(status)
    assert "since the last real improvement" in note
    assert "2 tables built" in note


def test_an_agent_that_will_not_stop_gets_the_run_packaged_for_it(tmp_path):
    s = _stalled_session(tmp_path, max_refusals=2)
    code = "def transform_features(df):\n    df = df.copy()\n    df['z'] = 1\n    return df"

    first = transform_features(s, code)
    assert first["refused"] is True and "bundle_dir" not in first

    second = transform_features(s, code)
    assert second["harness_finalized"] is True
    assert os.path.exists(os.path.join(s.run_dir, second["bundle_dir"], "pipeline.json"))

    with pytest.raises(RuntimeError, match="this run is finished"):
        transform_features(s, code)


def test_finalize_fits_lightgbm_and_baseline_and_packages_the_bundle(session):
    inspect_data(session)
    transform_features(session, RATIO_CODE)

    out = finalize_run(session)

    lb = journal.load(session.run_dir)["leaderboard"]
    fitted = {r["model_type"] for r in lb}
    assert {"lgbm", "baseline"} <= fitted
    assert out["baseline_score"] is not None
    assert journal.load(session.run_dir)["baseline"] is not None
    assert os.path.exists(os.path.join(session.run_dir, out["report_path"]))
    assert os.path.exists(os.path.join(session.run_dir, out["bundle_dir"], "pipeline.json"))


def test_the_attribution_gap_closes_when_every_table_is_scored(session):
    inspect_data(session)
    t1 = transform_features(session, RATIO_CODE)
    t2 = fit_encoding(session, ["city"], "frequency", table=t1["table"])

    out = finalize_run(session)
    assert out["unmeasured_tables"] == []

    credit = journal.attribution(journal.load(session.run_dir), t2["table"])
    assert [c["measured"] for c in credit if c["table"] != RAW] == [True, True]


def test_a_table_the_ruler_could_not_score_still_leaves_a_gap(session):
    inspect_data(session)
    t1 = transform_features(session, RATIO_CODE)
    fit_encoding(session, ["city"], "frequency", table=t1["table"])
    j = journal.load(session.run_dir)
    j["work_probe"]["probe_score"] = 1.0
    j["tables"][0]["probe_score"] = None
    j["tables"][1]["probe_score"] = 0.0
    mark_demonstrated(j, 1)
    journal.save(session.run_dir, j)

    out = finalize_run(session)
    assert out["unmeasured_tables"] == [t1["table"]]

    report = open(os.path.join(session.run_dir, out["report_path"])).read()
    assert "Attribution gap" in report


def test_a_fully_measured_chain_has_no_gap(session):
    inspect_data(session)
    t1 = transform_features(session, RATIO_CODE)
    fit_encoding(session, ["city"], "frequency", table=t1["table"])
    state = journal.load(session.run_dir)
    state["work_probe"]["probe_score"] = 1.0
    state["tables"][0]["probe_score"] = 0.5
    state["tables"][1]["probe_score"] = 0.0
    mark_demonstrated(state, 1)
    journal.save(session.run_dir, state)

    out = finalize_run(session)
    assert out["unmeasured_tables"] == []
    report = open(os.path.join(session.run_dir, out["report_path"])).read()
    assert "Attribution gap" not in report
    assert "How the winning feature set was built" in report


def test_attribution_walks_the_whole_chain(session):
    inspect_data(session)
    t1 = transform_features(session, RATIO_CODE)
    t2 = fit_encoding(session, ["city"], "frequency", table=t1["table"])

    j = journal.load(session.run_dir)
    chain = journal.attribution(j, t2["table"])
    assert [s["table"] for s in chain] == [t2["table"], t1["table"]]
    assert chain[0]["measured"] and chain[1]["measured"]
    assert journal.ancestry(j, session.rel(session.data_path)) == []


def test_finalize_on_a_run_that_built_nothing_ships_the_work_table(session):
    inspect_data(session)
    out = finalize_run(session)
    assert out["val_score"] is not None
    assert os.path.exists(os.path.join(session.run_dir, out["bundle_dir"], "pipeline.json"))


def test_finalize_ships_the_work_table_when_every_derived_table_is_worse(session):
    inspect_data(session)
    transform_features(session, RATIO_CODE)

    j = journal.load(session.run_dir)
    raw_score = j["work_probe"]["probe_score"]
    j["tables"][0]["probe_score"] = raw_score + 1.0
    journal.save(session.run_dir, j)

    finalize_run(session)

    terminal = [
        row for row in journal.load(session.run_dir)["leaderboard"] if row["model_type"] == "lgbm"
    ]
    assert terminal
    assert {row["source_table"] for row in terminal} == {session.rel(session.data_path)}


def test_bundle_predicts_on_raw_rows(session):
    inspect_data(session)
    out = finalize_run(session)

    bundle = load_bundle(os.path.join(session.run_dir, out["bundle_dir"]))
    raw = load_table(session.source_path).drop(columns=["y"])
    preds = predict_bundle(bundle, raw)
    assert len(preds) == 200


def test_an_invented_table_path_lists_the_real_ones(session):
    inspect_data(session)
    fit_encoding(session, ["city"], "frequency")

    with pytest.raises(ValueError, match=r"no such table: 'tables/t9.parquet'.*tables/t1.parquet"):
        transform_features(session, RATIO_CODE, table="tables/t9.parquet")

    assert session.available_tables() == ["tables/t1.parquet"]


def test_the_validation_half_is_not_reachable_through_any_tool(session):
    inspect_data(session)
    assert os.path.exists(session.val_path)

    for attempt in ("data/val.parquet", session.val_path, "../run/data/val.parquet"):
        with pytest.raises(ValueError, match="no such table"):
            session.resolve_table(attempt)

    assert "data/val.parquet" not in session.available_tables()


def test_the_work_table_resolves_under_the_name_results_give_it(session):
    inspect_data(session)
    t1 = transform_features(session, RATIO_CODE)
    assert session.resolve_table(t1["source_table"]) == session.data_path


def test_the_split_is_stable_when_a_run_is_resumed(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200), "y": rng.integers(0, 2, size=200)})
    path = str(tmp_path / "d.csv")
    df.to_csv(path, index=False)

    first = RunSession(str(tmp_path / "run"), path, TaskSpec(target="y"))
    original = load_table(first.val_path)

    resumed = RunSession(str(tmp_path / "run"), path, TaskSpec(target="y"))
    pd.testing.assert_frame_equal(original, load_table(resumed.val_path))


def test_an_ordered_split_holds_back_the_latest_rows(tmp_path):
    df = pd.DataFrame(
        {
            "day": list(range(200)),
            "x": np.random.default_rng(0).normal(size=200),
            "y": np.random.default_rng(1).integers(0, 2, size=200),
        }
    ).sample(frac=1, random_state=7)
    path = str(tmp_path / "d.csv")
    df.to_csv(path, index=False)

    s = RunSession(str(tmp_path / "run"), path, TaskSpec(target="y"), split_on="day")

    assert load_table(s.val_path)["day"].min() > load_table(s.data_path)["day"].max()
    assert s.split_record()["mode"] == "ordered"


def test_the_split_is_recorded_in_the_journal(session):
    inspect_data(session)

    split = journal.load(session.run_dir)["split"]
    assert (split["n_work"], split["n_val"]) == (160, 40)
    assert split["mode"] == "random"
    assert split["val_fraction"] == 0.2


def test_the_leaderboard_ranks_by_validation_not_by_cv(tmp_path):
    run_dir = str(tmp_path / "run")
    os.makedirs(run_dir)
    journal.set_task(run_dir, target="y", task_type="binary", metric="logloss")

    journal.append_experiment(
        run_dir,
        {
            "id": "e1",
            "model_type": "lgbm",
            "metric": "logloss",
            "cv_score": 0.30,
            "val_score": 0.55,
            "artifact_path": "experiments/e1",
        },
    )
    journal.append_experiment(
        run_dir,
        {
            "id": "e2",
            "model_type": "lgbm",
            "metric": "logloss",
            "cv_score": 0.45,
            "val_score": 0.40,
            "artifact_path": "experiments/e2",
        },
    )

    assert journal.load(run_dir)["best"]["experiment_id"] == "e2"


def test_a_row_without_a_validation_score_cannot_win(tmp_path):
    run_dir = str(tmp_path / "run")
    os.makedirs(run_dir)
    journal.set_task(run_dir, target="y", task_type="binary", metric="logloss")

    journal.append_experiment(
        run_dir,
        {
            "id": "e1",
            "model_type": "lgbm",
            "metric": "logloss",
            "cv_score": 0.50,
            "val_score": 0.50,
            "artifact_path": "experiments/e1",
        },
    )
    journal.append_experiment(
        run_dir,
        {
            "id": "e2",
            "model_type": "lgbm",
            "metric": "logloss",
            "cv_score": 0.01,
            "val_score": None,
            "val_unavailable": "lineage replay failed",
            "artifact_path": "experiments/e2",
        },
    )

    j = journal.load(run_dir)
    assert [r["id"] for r in j["leaderboard"]] == ["e1", "e2"]
    assert j["best"]["experiment_id"] == "e1"


def test_finalize_run_happens_once(session):
    inspect_data(session)
    finalize_run(session)

    with pytest.raises(ValueError, match="already been finalized"):
        finalize_run(session)


def test_building_after_finalize_is_refused_even_with_budget_left(session):
    inspect_data(session)
    finalize_run(session)

    with pytest.raises(RuntimeError, match="this run is finished"):
        transform_features(session, RATIO_CODE)


def test_the_bundle_predicts_in_the_original_units(tmp_path):
    rng = np.random.default_rng(5)
    n = 300
    area = rng.uniform(30, 160, n)
    grade = rng.choice(["low", "mid", "high"], n)
    level = {"low": 700, "mid": 1400, "high": 2400}
    price = area * np.array([level[g] for g in grade]) * rng.lognormal(0, 0.25, n)
    df = pd.DataFrame({"area": area, "grade": grade, "y": price})
    path = str(tmp_path / "priced.csv")
    df.to_csv(path, index=False)
    priced = RunSession(str(tmp_path / "run"), path, TaskSpec(target="y", n_splits=3))

    inspect_data(priced)
    out = finalize_run(priced)

    raw_rows = load_table(priced.source_path).drop(columns=["y"])
    preds = predict_bundle(load_bundle(os.path.join(priced.run_dir, out["bundle_dir"])), raw_rows)
    truth = load_table(priced.source_path)["y"]
    assert preds.mean() > 0.3 * truth.mean()
    assert np.corrcoef(preds, truth)[0, 1] > 0.5


def test_explore_journal_sees_tables_notes_and_run_only(session):
    inspect_data(session)
    enc = fit_encoding(session, ["city"], "frequency")

    out = diagnostics.explore_journal(
        session,
        "def explore(tables, run):\n"
        "    r = tables.iloc[0]\n"
        "    return {'n': int(r['n_columns']), 'cols': list(r['columns']), 'metric': run['task']['metric']}\n",
    )
    assert out["result"]["n"] == 1
    assert out["result"]["cols"] == ["city_freq"]
    assert out["result"]["metric"] == "logloss"
    assert enc["table"] == journal.load(session.run_dir)["tables"][0]["path"]

    with pytest.raises(SandboxError) as exc:
        diagnostics.explore_journal(session, "def explore(df):\n    return len(df)")
    msg = str(exc.value)
    assert "'df'" in msg and "tables" in msg


def test_explore_journal_works_on_empty_run_and_after_finalize(session):
    inspect_data(session)
    empty = diagnostics.explore_journal(
        session,
        "def explore(tables):\n    return {'rows': len(tables), 'has_col': 'probe_score' in tables.columns}\n",
    )
    assert empty["result"] == {"rows": 0, "has_col": True}

    transform_features(session, RATIO_CODE)
    finalize_run(session)
    before = journal.load(session.run_dir)

    after = diagnostics.explore_journal(
        session,
        "def explore(tables, run):\n    print('best is', run['best']['experiment_id'])\n    return len(tables)\n",
    )
    assert after["result"] == 1
    assert "best is" in after["stdout"]
    assert journal.load(session.run_dir) == before


def _leaky(tmp_path):
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame(
        {
            "size": rng.uniform(20, 200, n),
            "region": rng.integers(0, 5, n),
            "footfall": rng.integers(10, 400, n),
        }
    )
    df["revenue"] = df["footfall"] * 9 + df["size"] * 3
    path = tmp_path / "shop.csv"
    df.to_csv(path, index=False)
    return str(path), ["size", "region"]


def test_serving_schema_flags_unservable_tables_and_recovers_with_guarded_drop(tmp_path):
    path, serving = _leaky(tmp_path)
    session = RunSession(
        str(tmp_path / "run"), path, TaskSpec(target="revenue"), serving_columns=serving
    )

    assert inspect_data(session)["columns_not_available_at_predict_time"] == ["footfall"]

    unguarded = transform_features(
        session, "def transform_features(df):\n    return df.drop(columns=['footfall'])"
    )
    assert unguarded["probe_score"] is None
    assert unguarded["unservable"] is True

    guarded = transform_features(
        session,
        "def transform_features(df):\n    return df.drop(columns=['footfall'], errors='ignore')",
    )
    assert guarded["probe_score"] is not None
    assert not guarded.get("unservable")

    chained = transform_features(
        session,
        "def transform_features(df):\n"
        "    df = df.copy()\n"
        "    df['per_region'] = df['size'] / (df['region'] + 1)\n"
        "    return df",
        table=guarded["table"],
    )
    assert chained["probe_score"] is not None
    assert not chained.get("unservable")


def test_no_serving_schema_means_no_check(tmp_path):
    path, _ = _leaky(tmp_path)
    session = RunSession(str(tmp_path / "run"), path, TaskSpec(target="revenue"))

    assert "columns_not_available_at_predict_time" not in inspect_data(session)
    out = transform_features(
        session,
        "def transform_features(df):\n    df = df.copy()\n    df['z'] = df['size'] * 2\n    return df",
    )
    assert out["probe_score"] is not None


def test_the_data_dictionary_reaches_the_agent_and_resumed_brief(tmp_path):
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "store": rng.integers(1, 20, n),
            "customers": rng.integers(50, 500, n),
            "promo": rng.integers(0, 2, n),
        }
    )
    df["sales"] = df["customers"] * 8 + df["promo"] * 300
    path = tmp_path / "rossmann_like.csv"
    df.to_csv(path, index=False)

    spec = TaskSpec(
        target="sales",
        notes="One row per store per day. Rows where the store was closed score 0.",
        column_notes={
            "customers": "Number of customers that day. NOT available at predict time.",
            "store": "Store identifier, 1115 of them. A real categorical, not a row number.",
        },
    )
    plain = RunSession(str(tmp_path / "plain"), str(path), TaskSpec(target="sales"))
    documented = RunSession(str(tmp_path / "doc"), str(path), spec)

    plain_out = inspect_data(plain)
    assert "about_this_data" not in plain_out
    assert all("description" not in c for c in plain_out["columns"].values())

    doc_out = inspect_data(documented)
    assert "NOT available at predict time" in doc_out["columns"]["customers"]["description"]
    assert "not a row number" in doc_out["columns"]["store"]["description"]
    assert "description" not in doc_out["columns"]["promo"]
    assert "closed score 0" in doc_out["about_this_data"]

    for s in (plain, documented):
        fit_encoding(s, ["store"], "frequency")
    assert "documentation" not in render_brief(plain)
    assert "documentation" in render_brief(documented)


def test_the_split_never_puts_one_date_on_both_sides(tmp_path):
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-01-01", periods=40, freq="D")
    df = pd.DataFrame(
        [
            {"date": d, "store": s, "promo": int(rng.integers(0, 2))}
            for d in days
            for s in range(6)
        ]
    )
    df["y"] = 100 + df["store"] * 10 + df["promo"] * 5 + np.arange(len(df)) * 0.01
    path = str(tmp_path / "panel.csv")
    df.to_csv(path, index=False)

    session = RunSession(
        str(tmp_path / "run"), path, TaskSpec(target="y"), split_on="date", val_fraction=0.2
    )
    work = load_table(session.data_path)
    val = load_table(session.val_path)
    assert not set(work["date"]) & set(val["date"])
    assert work["date"].max() < val["date"].min()


def test_a_table_records_its_comparison_with_the_nearest_eligible_ancestor(session):
    """0094: t3 is compared with t1 when t2 could not ship; the agent is not shown it."""
    first = transform_features(session, RATIO_CODE)
    second = transform_features(session, SQUARE_CODE, table=first["table"])
    state = journal.load(session.run_dir)
    mark_demonstrated(state, 0)
    noise = {"gain": 0.0, "paired_se": 0.01, "mode": "paired_bootstrap"}
    state["tables"][1]["probe_vs_source_interval"] = noise
    state["tables"][1]["probe_vs_eligible_ancestor_interval"] = noise
    journal.save(session.run_dir, state)

    third = transform_features(session, CUBE_CODE, table=second["table"])
    row = journal.load(session.run_dir)["tables"][2]
    assert row["eligible_ancestor"] == first["table"]
    assert row["probe_vs_eligible_ancestor_interval"] != row["probe_vs_source_interval"]
    assert "eligible_ancestor" not in third
    assert "probe_vs_eligible_ancestor_interval" not in third
