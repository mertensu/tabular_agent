import json
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tabular_agent as ta
import tabular_agent.api as public_api
from tabular_agent.features import FrequencyEncoder
from tabular_agent.features import Pipeline
from tabular_agent.inspect import profile_collection


def _tables(tmp_path):
    train = pd.DataFrame(
        {
            "Store": [1, 2, 1, 2],
            "Date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "Customers": [10, 20, 11, 21],
            "Sales": [100.0, 200.0, 110.0, 210.0],
        }
    )
    test = train.drop(columns=["Customers", "Sales"]).copy()
    stores = pd.DataFrame({"Store": [1, 2], "Region": ["N", "S"]})
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    stores.to_csv(tmp_path / "store.csv", index=False)
    return train, test, stores


def test_inspect_profiles_all_tables_and_only_proposes(tmp_path):
    _tables(tmp_path)
    plan = ta.Agent(model=object()).inspect(tmp_path)

    assert set(plan.tables) == {"store.csv", "test.csv", "train.csv"}
    assert plan.training_table == "train.csv"
    assert plan.serving_table == "test.csv"
    assert plan.target_candidates[0] == "Sales"
    assert plan.ordering_candidates == ["Date"]
    assert plan.proposed_serving_columns == ["Store", "Date"]
    assert plan.serving_columns is None
    assert plan.training_only_columns == ["Customers", "Sales"]
    assert len(plan.joins) == 1
    assert plan.joins[0].right_table == "store.csv"
    assert plan.joins[0].decision == "proposed"


def test_identifier_role_is_proposed_confirmed_and_removed_before_modeling(tmp_path):
    train = pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4],
            "valid": [0.1, 0.2, 0.3, 0.4],
            "store_id": [10, 10, 11, 11],
            "target": [0, 1, 0, 1],
        }
    )
    train.to_csv(tmp_path / "train.csv", index=False)
    train.drop(columns="target").to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame(
        {"PassengerId": [1, 2, 3, 4], "Tier": ["A", "B", "A", "B"]}
    ).to_csv(tmp_path / "passengers.csv", index=False)

    plan = ta.Agent(model=object()).inspect(tmp_path)

    assert plan.proposed_identifier_columns == ["PassengerId"]
    assert plan.identifier_columns is None
    plan.target = "target"
    plan.serving_columns = list(plan.proposed_serving_columns)
    plan.split_on = False
    plan.accept_joins()
    plan.serving_columns.append("Tier")
    with pytest.raises(ValueError, match="identifier_columns are unconfirmed"):
        plan.validate()

    plan.accept_identifier_proposals()
    plan.validate()
    prepared_path, manifest = plan.materialize(tmp_path / "run")
    prepared = pd.read_parquet(prepared_path)

    assert "PassengerId" not in prepared
    assert "valid" in prepared and "store_id" in prepared
    assert prepared["Tier"].tolist() == ["A", "B", "A", "B"]
    assert manifest["identifier_columns"] == ["PassengerId"]


def test_a_leading_id_is_an_id_shaped_name_but_a_word_starting_with_id_is_not():
    from tabular_agent.inspect import propose_identifier_columns

    unique = [1.0, 2.0, 3.0, 4.0]
    frame = pd.DataFrame({
        "IDpol": unique, "IdCustomer": unique, "Idle": unique, "Identity": unique,
        "IDENTITY": unique, "IDrepeat": [1, 1, 2, 2],
    })

    assert propose_identifier_columns(frame) == ["IDpol", "IdCustomer"]


def test_inspect_picks_up_a_data_description_into_notes(tmp_path):
    _tables(tmp_path)
    (tmp_path / "data_description.txt").write_text(
        "Store: the store id\nSales: daily revenue (target)\n"
    )
    # A generic README is a weaker candidate than a named dictionary.
    (tmp_path / "README.md").write_text("repo readme, not the data dictionary")

    plan = ta.Agent(model=object()).inspect(tmp_path)

    assert plan.notes_source == "data_description.txt"
    assert plan.notes.startswith("Store: the store id")
    assert plan.description_candidates == ["data_description.txt", "README.md"]
    # It is surfaced, with the losing candidate and how to override.
    text = plan.summary()
    assert "loaded from data_description.txt" in text
    assert "README.md" in text


def test_inspect_without_a_description_leaves_notes_empty(tmp_path):
    _tables(tmp_path)
    plan = ta.Agent(model=object()).inspect(tmp_path)
    assert plan.notes is None
    assert plan.notes_source is None
    assert plan.description_candidates == []


def test_plan_summary_tracks_open_decisions(tmp_path):
    _tables(tmp_path)
    plan = ta.Agent(model=object()).inspect(tmp_path)

    fresh = plan.summary()
    # Unconfirmed decisions are shown as open, with their proposals to guide the owner.
    assert "still to confirm" in fresh
    assert "[ ] target" in fresh
    assert "[ ] serving_columns" in fresh
    assert "[ ] split_on" in fresh
    assert "[ ] joins" in fresh
    assert "Sales" in fresh  # a target candidate is surfaced

    plan.target = "Sales"
    plan.serving_columns = list(plan.proposed_serving_columns)
    plan.split_on = "Date"
    assert "[ ] forecast_horizon" in plan.summary()
    plan.forecast_horizon = 42
    plan.accept_joins()

    done = plan.summary()
    assert "all decisions confirmed" in done
    assert "[ ]" not in done  # nothing left open
    assert "agent.run(plan)" in done


def test_plan_refuses_every_unconfirmed_owner_decision(tmp_path):
    _tables(tmp_path)
    plan = ta.Agent(model=object()).inspect(tmp_path)

    with pytest.raises(ValueError, match="target is unconfirmed"):
        plan.validate()
    plan.target = "Sales"
    with pytest.raises(ValueError, match="serving_columns are unconfirmed"):
        plan.validate()
    plan.serving_columns = list(plan.proposed_serving_columns)
    with pytest.raises(ValueError, match="split_on is unconfirmed"):
        plan.validate()

    plan.split_on = "Date"
    with pytest.raises(ValueError, match="join proposals are unconfirmed"):
        plan.validate()
    plan.reject_joins()
    plan.validate()

    plan.serving_columns.append("Sales")
    with pytest.raises(ValueError, match="must not contain the target"):
        plan.validate()


def test_accepted_static_join_materializes_without_changing_rows(tmp_path):
    train, _, _ = _tables(tmp_path)
    plan = ta.Agent(model=object()).inspect(tmp_path)
    plan.target = "Sales"
    plan.split_on = "Date"
    plan.serving_columns = list(plan.proposed_serving_columns)
    plan.accept_joins()
    plan.serving_columns.extend(["Region"])

    path, manifest = plan.materialize(tmp_path / "run")
    prepared = pd.read_parquet(path)

    assert len(prepared) == len(train)
    assert prepared["Region"].tolist() == ["N", "S", "N", "S"]
    assert pd.api.types.is_datetime64_any_dtype(prepared["Date"])
    assert manifest["joins"][0]["decision"] == "accepted"


def test_a_numeric_ordering_column_keeps_its_own_units(tmp_path):
    seconds = [86_400, 172_800, 259_200, 345_600]
    pd.DataFrame({"t": seconds, "x": [1.0, 2.0, 3.0, 4.0], "y": [0, 1, 0, 1]}).to_csv(
        tmp_path / "train.csv", index=False)
    plan = ta.Agent(model=object()).inspect(tmp_path)
    plan.target = "y"
    plan.split_on = "t"
    plan.serving_columns = ["t", "x"]
    plan.identifier_columns = []

    path, _ = plan.materialize(tmp_path / "run")
    prepared = pd.read_parquet(path)

    assert prepared["t"].tolist() == seconds


def test_bundle_predict_replays_static_join(monkeypatch, tmp_path):
    bundle_dir = tmp_path / "bundle"
    static = bundle_dir / "static"
    static.mkdir(parents=True)
    pd.DataFrame({"Store": [1, 2], "Region": [3.0, 4.0]}).to_csv(
        static / "store.csv", index=False
    )
    (bundle_dir / "api_plan.json").write_text(
        json.dumps(
            {
                "target": "target",
                "serving_table": "test.csv",
                "split_on": False,
                "identifier_columns": ["RowId"],
                "joins": [
                    {
                        "right_table": "store.csv",
                        "left_on": "Store",
                        "right_on": "Store",
                        "columns": ["Region"],
                        "decision": "accepted",
                    }
                ],
            }
        )
    )
    monkeypatch.setattr(public_api, "load_bundle", lambda _: {"sentinel": True})
    seen = {}

    def fake_predict(bundle, frame, streams=None, known_past=None):
        seen["frame"] = frame
        return frame["Region"].to_numpy()

    monkeypatch.setattr(public_api, "predict_bundle", fake_predict)
    bundle = ta.Bundle(bundle_dir)
    predictions = bundle.predict(
        pd.DataFrame({"RowId": [20, 10], "Store": [2, 1], "target": [9, 8]})
    )

    assert predictions.tolist() == [4.0, 3.0]
    assert seen["frame"]["Store"].tolist() == [2, 1]
    assert "RowId" not in seen["frame"]
    assert "target" not in seen["frame"]


def test_agent_run_delegates_to_session_and_finalizer(monkeypatch, tmp_path):
    frame = pd.DataFrame({"x": range(20), "target": np.arange(20, dtype=float)})
    agent = ta.Agent(model=object(), run_root=tmp_path)
    plan = agent.inspect(frame)
    plan.target = "target"
    plan.serving_columns = ["x"]
    plan.split_on = False
    called = {}

    def fake_run(session, prompt, model, **_):
        called["session"] = session
        called["prompt"] = prompt
        called["model"] = model

    def fake_finalize(session):
        bundle = Path(session.run_dir) / "bundle"
        bundle.mkdir()
        (bundle / "pipeline.json").write_text("{}")
        return {"bundle_dir": "bundle"}

    class FakeRun:
        def __init__(self, run_dir):
            self.run_dir = str(run_dir)

    monkeypatch.setattr(public_api, "run_agent", fake_run)
    monkeypatch.setattr(public_api, "finalize_run", fake_finalize)
    monkeypatch.setattr(public_api, "Run", FakeRun)

    result = agent.run(plan)

    assert Path(result.run_dir).parent == tmp_path
    assert called["session"].workflow == "iid"
    assert called["session"].serving_columns == ["x"]
    assert called["session"].split_on is None
    assert called["model"] is agent.model


def test_a_crashed_agent_run_is_still_finalized_and_the_error_raised(monkeypatch, tmp_path):
    frame = pd.DataFrame({"x": np.linspace(0.0, 1.0, 50), "target": np.linspace(10.0, 20.0, 50)})
    agent = ta.Agent(model=object(), run_root=tmp_path)
    plan = agent.inspect(frame)
    plan.target = "target"
    plan.serving_columns = ["x"]
    plan.split_on = False

    def crashing_run(session, prompt, model, **_):
        raise TypeError("a tool bug the agent could not be told about")

    monkeypatch.setattr(public_api, "run_agent", crashing_run)
    with pytest.raises(TypeError) as excinfo:
        agent.run(plan)

    [run_dir] = list(tmp_path.iterdir())
    assert f"ta.Run({str(run_dir)!r})" in "\n".join(excinfo.value.__notes__)
    run = ta.Run(run_dir)
    assert np.isfinite(run.bundle.predict(frame[["x"]].iloc[:3])).all()
    assert (run_dir / "bundle" / "api_plan.json").exists()


def test_public_exports():
    assert ta.Agent is public_api.Agent
    assert ta.ForecastingAgent is public_api.ForecastingAgent
    assert ta.DataPlan is public_api.DataPlan
    assert ta.FeaturePipeline is public_api.FeaturePipeline
    assert ta.Bundle is public_api.Bundle
    assert ta.Run is public_api.Run


def test_facade_run_finalizes_and_predicts_end_to_end(tmp_path):
    from pydantic_ai.models.test import TestModel

    frame = pd.DataFrame(
        {
            "x": np.linspace(0.0, 1.0, 50),
            "target": np.linspace(10.0, 20.0, 50),
        }
    )
    agent = ta.Agent(
        model=TestModel(call_tools=[]),
        run_root=tmp_path,
    )
    plan = agent.inspect(frame)
    plan.target = "target"
    plan.serving_columns = ["x"]
    plan.split_on = False

    run = agent.run(plan)
    predictions = run.bundle.predict(frame[["x"]].iloc[:3])

    training = run.training_features()
    assert training.columns.tolist() == ["x", "target"]
    # What shipped was refitted on work + evaluation rows: 50 less the 10 sealed.
    assert len(training) == 40
    assert run.journal["holdout"]["n_rows"] == 10

    assert len(predictions) == 3
    assert np.isfinite(predictions).all()
    assert "#" in run.report()
    assert run.report_path().name == "run_report.md"
    assert run.report_path("json").name == "run_report.json"
    with pytest.raises(ValueError, match="markdown"):
        run.report("html")
    report_data = json.loads(run.report("json"))
    assert report_data["summary"]["validation_score"] is not None
    assert report_data["serving_contract"]["target"] == "target"
    assert report_data["serving_contract"]["serving_columns"] == ["x"]
    assert report_data["features"]["catalog"][0]["feature"] == "x"


def test_bundle_describes_and_replays_learned_features(monkeypatch, tmp_path):
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "api_plan.json").write_text(
        json.dumps({
            "target": "target",
            "serving_columns": ["x", "category"],
            "identifier_columns": ["RowId"],
            "joins": [],
            "split_on": False,
        })
    )
    raw = pd.DataFrame(
        {
            "RowId": [9, 8],
            "x": [2.0, 3.0],
            "category": ["a", "b"],
            "target": [10.0, 20.0],
        },
        index=[7, 3],
    )
    pipeline = Pipeline("regression")
    pipeline.add_transform(
        "def transform_features(df):\n"
        "    df = df.copy()\n"
        "    df['double_x'] = df['x'] * 2\n"
        "    return df\n",
        new_columns=["double_x"],
    )
    pipeline.add_encoder(FrequencyEncoder(["category"]).fit(raw))
    payload = {
        "pipeline": pipeline,
        "models": [],
        "weights": np.array([]),
        "feature_names": ["x", "double_x", "category_freq"],
        "task_type": "regression",
        "target_transform": "none",
        "streams": {},
        "training_table": None,
    }
    monkeypatch.setattr(public_api, "load_bundle", lambda _: payload)

    bundle = ta.Bundle(bundle_dir)
    matrix = bundle.feature_table(raw)
    enriched = bundle.feature_table(raw, include_input=True)
    descriptions = bundle.describe_features().set_index("feature")

    assert matrix.index.tolist() == [7, 3]
    assert matrix.columns.tolist() == bundle.feature_names
    assert matrix["double_x"].tolist() == [4.0, 6.0]
    assert matrix["category_freq"].tolist() == [0.5, 0.5]
    assert enriched[["RowId", "target"]].equals(raw[["RowId", "target"]])
    pd.testing.assert_frame_equal(enriched[bundle.feature_names], matrix)
    assert descriptions.loc["x", "kind"] == "input"
    assert descriptions.loc["double_x", "kind"] == "row_transform"
    assert descriptions.loc["category_freq", "kind"] == "frequency"
    assert descriptions.loc["category_freq", "source_columns"] == ["category"]
    assert "df['double_x']" in descriptions.loc["double_x", "definition"]


def test_run_training_features_reads_oof_table_instead_of_replaying(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    bundle_dir = run_dir / "bundle"
    table_dir = run_dir / "tables"
    bundle_dir.mkdir(parents=True)
    table_dir.mkdir()
    (bundle_dir / "api_plan.json").write_text(json.dumps({"target": "target"}))
    fitted = pd.DataFrame(
        {"x": [1.0, 2.0], "group_te": [0.25, 0.75], "target": [0, 1]}
    )
    fitted.to_parquet(table_dir / "winner.parquet", index=False)
    payload = {
        "pipeline": Pipeline("binary"),
        "models": [],
        "weights": np.array([]),
        "feature_names": ["x", "group_te"],
        "task_type": "binary",
        "target_transform": "none",
        "streams": {},
        "training_table": "tables/winner.parquet",
    }
    monkeypatch.setattr(public_api, "load_bundle", lambda _: payload)

    run = ta.Run(run_dir)
    exported = run.training_features()

    pd.testing.assert_frame_equal(exported, fitted)
    assert run.training_features(include_target=False).columns.tolist() == ["x", "group_te"]


def test_agent_and_forecasting_agent_enforce_distinct_public_contracts(tmp_path):
    frame = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=40),
        "Store": [1, 2] * 20,
        "target": np.arange(40, dtype=float),
    })

    iid = ta.Agent(model=object(), run_root=tmp_path / "iid")
    iid_plan = iid.inspect(frame)
    iid_plan.target = "target"
    iid_plan.serving_columns = ["Date", "Store"]
    iid_plan.split_on = "Date"
    iid_plan.forecast_horizon = 7
    with pytest.raises(ValueError, match="use ForecastingAgent"):
        iid.run(iid_plan)

    forecast = ta.ForecastingAgent(model=object(), run_root=tmp_path / "forecast")
    forecast_plan = forecast.inspect(frame)
    forecast_plan.target = "target"
    forecast_plan.serving_columns = ["Date", "Store"]
    forecast_plan.split_on = False
    with pytest.raises(ValueError, match="time column"):
        forecast.run(forecast_plan)

    forecast_plan.split_on = "Date"
    with pytest.raises(ValueError, match="positive plan.forecast_horizon"):
        forecast.run(forecast_plan)


def test_forecasting_agent_passes_explicit_workflow_to_shared_engine(monkeypatch, tmp_path):
    frame = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=40),
        "Store": [1, 2] * 20,
        "target": np.arange(40, dtype=float),
    })
    agent = ta.ForecastingAgent(model=object(), run_root=tmp_path, holdout_fraction=0.2)
    plan = agent.inspect(frame)
    plan.target = "target"
    plan.serving_columns = ["Date", "Store"]
    plan.split_on = "Date"
    plan.forecast_horizon = 7
    called = {}

    def fake_run(session, prompt, model, **_):
        called["session"] = session

    def fake_finalize(session):
        bundle = Path(session.run_dir) / "bundle"
        bundle.mkdir()
        (bundle / "pipeline.json").write_text("{}")
        return {"bundle_dir": "bundle"}

    class FakeRun:
        def __init__(self, run_dir):
            self.run_dir = str(run_dir)

    monkeypatch.setattr(public_api, "run_agent", fake_run)
    monkeypatch.setattr(public_api, "finalize_run", fake_finalize)
    monkeypatch.setattr(public_api, "Run", FakeRun)

    agent.run(plan)
    session = called["session"]
    assert session.workflow == "forecast"
    assert session.split_on == "Date"
    assert session.split_record()["forecast_horizon"] == 7
    assert session.split_record()["workflow"] == "forecast"


def test_a_declared_stream_reaches_a_forecast_run_and_nothing_else(monkeypatch, tmp_path):
    frame = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=40),
        "Store": [1, 2] * 20,
        "target": np.arange(40, dtype=float),
    })
    stream_path = tmp_path / "bookings.parquet"
    pd.DataFrame({
        "Store": [1, 2],
        "for_date": pd.to_datetime(["2024-01-05", "2024-01-06"]),
        "booked_at": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "party": [2.0, 4.0],
    }).to_parquet(stream_path, index=False)
    streams = {"bookings": {"path": str(stream_path), "event_time": "for_date",
                            "observed_at": "booked_at", "notes": "one row per booking"}}

    iid = ta.Agent(model=object(), run_root=tmp_path / "iid")
    iid_plan = iid.inspect(frame)
    iid_plan.target = "target"
    iid_plan.serving_columns = ["Date", "Store"]
    iid_plan.split_on = False
    iid_plan.streams = streams
    with pytest.raises(ValueError, match="ordered split"):
        iid.run(iid_plan)

    agent = ta.ForecastingAgent(model=object(), run_root=tmp_path / "forecast")
    plan = agent.inspect(frame)
    plan.target = "target"
    plan.serving_columns = ["Date", "Store"]
    plan.split_on = "Date"
    plan.forecast_horizon = 7
    plan.streams = streams
    assert "streams" in plan.summary()
    called = {}

    def fake_run(session, prompt, model, **_):
        called["session"] = session

    def fake_finalize(session):
        bundle = Path(session.run_dir) / "bundle"
        bundle.mkdir()
        (bundle / "pipeline.json").write_text("{}")
        return {"bundle_dir": "bundle"}

    class FakeRun:
        def __init__(self, run_dir):
            self.run_dir = str(run_dir)

    monkeypatch.setattr(public_api, "run_agent", fake_run)
    monkeypatch.setattr(public_api, "finalize_run", fake_finalize)
    monkeypatch.setattr(public_api, "Run", FakeRun)

    agent.run(plan)
    session = called["session"]
    assert session.stream_names() == ["bookings"]
    assert session.stream_spec("bookings")["observed_at"] == "booked_at"
    manifest = json.loads((Path(session.run_dir) / "prepared" / "api_plan.json").read_text())
    assert manifest["streams"] == {"bookings": {"event_time": "for_date",
                                                "observed_at": "booked_at",
                                                "notes": "one row per booking"}}


def test_forecasting_agent_is_public():
    assert ta.ForecastingAgent is public_api.ForecastingAgent


def test_a_poisson_plan_ships_a_poisson_bundle_end_to_end(tmp_path):
    """The owner's objective reaches every fit: the run ranks on Poisson deviance
    and the shipped LightGBM model fits a Poisson loss."""
    from pydantic_ai.models.test import TestModel

    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    frame = pd.DataFrame({"x": x, "count": rng.poisson(np.exp(0.5 + 0.8 * x)).astype(float)})
    # A few recording errors, spread over both halves of the split: the run must
    # train and score around them without the owner cleaning anything.
    frame.loc[::60, "count"] = -3.0
    agent = ta.Agent(model=TestModel(call_tools=[]), run_root=tmp_path)
    plan = agent.inspect(frame)
    plan.target = "count"
    plan.serving_columns = ["x"]
    plan.split_on = False
    plan.objective = "poisson"
    assert "objective          poisson" in plan.summary()

    run = agent.run(plan)

    assert json.loads(run.report("json"))["summary"]["metric"] == "poisson_deviance"
    model = run.bundle._bundle["model"]
    assert model.get_params().get("objective") == "poisson"
    predictions = run.bundle.predict(frame[["x"]])
    assert (predictions > 0).all()


def test_default_agent_seals_an_audit_slice():
    # The default run reports one score nothing in the search could read.
    assert ta.Agent(model=object()).holdout_fraction == 0.2
    assert ta.ForecastingAgent(model=object()).holdout_fraction is None


def test_data_plan_save_and_load_roundtrip(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _tables(data_dir)
    plan = ta.ForecastingAgent(model=object()).inspect(data_dir)
    plan.target = "Sales"
    plan.serving_columns = ["Store", "Date", "Region"]
    plan.split_on = "Date"
    plan.forecast_horizon = 7
    plan.forecast_length = 14
    plan.future_known = ["Region"]
    plan.notes = "One row per store per day."
    plan.column_notes = {"Customers": "Not available at serving."}
    plan.accept_joins()

    saved = plan.save(tmp_path / "plan.json")
    raw = json.loads(Path(saved).read_text())
    assert "tables" not in raw  # compact contract only, no column profile dump
    assert raw["joins"][0]["decision"] == "accepted"

    loaded = ta.DataPlan.load(saved)
    loaded.validate()
    assert loaded.target == "Sales"
    assert loaded.serving_columns == ["Store", "Date", "Region"]
    assert loaded.split_on == "Date"
    assert loaded.forecast_horizon == 7
    assert loaded.forecast_length == 14
    assert loaded.future_known == ["Region"]
    assert loaded.notes == "One row per store per day."
    assert loaded.column_notes == {"Customers": "Not available at serving."}
    assert loaded.joins[0].decision == "accepted"

    prepared_path, _ = loaded.materialize(tmp_path / "run")
    assert "Region" in pd.read_parquet(prepared_path).columns


def test_data_plan_load_refuses_unknown_keys(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _tables(data_dir)
    plan = ta.Agent(model=object()).inspect(data_dir)
    saved = Path(plan.save(tmp_path / "plan.json"))
    payload = json.loads(saved.read_text())
    payload["custom_feature_code"] = "df['x'] = 1"
    saved.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="unknown field"):
        ta.DataPlan.load(saved)


def test_data_plan_save_refuses_in_memory_dataframe(tmp_path):
    frame = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    plan = ta.Agent(model=object()).inspect(frame)
    with pytest.raises(ValueError, match="in-memory DataFrame"):
        plan.save(tmp_path / "plan.json")
