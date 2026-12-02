import json
import os

from tabular_agent.reporting import (
    add_report_warning,
    build_report,
    build_report_data,
    update_report_contract,
    write_report,
    write_reports,
)
from tabular_agent.runctx import RunContext


def test_build_report_contains_key_numbers():
    text = build_report(
        task_type="regression",
        metric="rmse",
        selection_score=0.123,
        baseline_score=0.500,
        model_type="lgbm",
        model_rounds=142,
        feature_names=["a", "b", "c_te"],
    )
    assert "regression" in text
    assert "rmse" in text
    assert "0.123" in text
    assert "0.500" in text
    assert "lgbm (142 rounds, early-stopped)" in text


def test_report_flags_when_baseline_not_beaten():
    text = build_report(
        task_type="regression",
        metric="rmse",
        selection_score=0.6,
        baseline_score=0.5,
        feature_names=["a"],
    )
    assert "WARNING" in text


def test_binary_report_describes_probability_output_and_validation_caveat():
    text = build_report(
        task_type="binary",
        metric="auc",
        selection_score=0.9,
        baseline_score=0.5,
        feature_names=["a"],
        split={"n_work": 160, "n_val": 40, "split_on": None},
    )
    assert "Prediction output" in text and "0.5 threshold" in text
    assert "Validation score" in text
    assert "160 train / 40 val" in text
    assert "Validation rows ranked the search" in text


def test_write_reports_writes_markdown_and_json_only(tmp_path):
    ctx = RunContext(str(tmp_path / "run"))
    md = build_report(
        task_type="regression",
        metric="rmse",
        selection_score=0.2,
        baseline_score=0.5,
        feature_names=["a"],
    )
    data = build_report_data(
        task_type="regression",
        metric="rmse",
        selection_score=0.2,
        baseline_score=0.5,
        feature_names=["a"],
    )
    paths = write_reports(ctx, md, data)
    assert os.path.exists(paths["markdown"])
    assert os.path.exists(paths["json"])
    assert not os.path.exists(os.path.join(ctx.run_dir, "run_report.html"))

    add_report_warning(ctx.run_dir, "warning", "Check", "Note here")
    update_report_contract(ctx.run_dir, {"target": "y", "serving_columns": ["a"]})
    saved = json.loads(open(paths["json"]).read())
    assert saved["warnings"][-1]["title"] == "Check"
    assert saved["serving_contract"]["target"] == "y"


def test_write_report_creates_markdown(tmp_path):
    ctx = RunContext(str(tmp_path / "run"))
    path = write_report(ctx, "# hello")
    assert os.path.exists(path)
    assert path.endswith("run_report.md")


def test_feature_story_reads_oldest_first():
    text = build_report(
        task_type="binary",
        metric="logloss",
        selection_score=0.27,
        baseline_score=0.69,
        feature_names=["a"],
        attribution=[
            {"table": "tables/t2.parquet", "added": ["city_freq"], "method": "frequency",
             "n_experiments": 1, "best_score": 0.27, "measured": True},
            {"table": "tables/t1.parquet", "added": ["ratio"], "method": "transform",
             "n_experiments": 1, "best_score": 0.31, "measured": True},
        ],
    )
    assert text.index("tables/t1.parquet") < text.index("tables/t2.parquet")


def test_classification_report_names_stratification_and_intervals():
    text = build_report(
        task_type="binary",
        metric="accuracy",
        selection_score=0.8,
        baseline_score=0.6,
        feature_names=["x"],
        split={
            "n_work": 60,
            "n_val": 20,
            "n_holdout": 20,
            "split_on": None,
            "stratified": True,
            "target_composition": {
                "work": [{"label": "0", "count": 42, "share": 0.7},
                         {"label": "1", "count": 18, "share": 0.3}],
                "validation": [{"label": "0", "count": 14, "share": 0.7},
                               {"label": "1", "count": 6, "share": 0.3}],
                "holdout": [{"label": "0", "count": 14, "share": 0.7},
                            {"label": "1", "count": 6, "share": 0.3}],
            },
        },
        holdout={
            "n_rows": 20,
            "scores": [{
                "experiment_id": "e1",
                "model_type": "lgbm",
                "selected": True,
                "shipped": True,
                "val_score": 0.8,
                "holdout_score": 0.85,
                "optimism": -0.05,
            }],
        },
    )
    assert "random, stratified" in text
    assert "Target composition" in text
    assert text.count("95% interval") == 2


def test_ordered_accuracy_report_omits_binomial_interval():
    text = build_report(
        task_type="binary",
        metric="accuracy",
        selection_score=0.8,
        baseline_score=0.6,
        feature_names=["x"],
        split={"n_work": 80, "n_val": 20, "n_holdout": 0, "split_on": "date"},
    )
    assert "95% interval" not in text


def test_forecast_report_names_horizon():
    text = build_report(
        task_type="regression",
        metric="rmse",
        selection_score=0.2,
        baseline_score=0.5,
        feature_names=["x"],
        split={
            "workflow": "forecast",
            "n_work": 80,
            "n_val": 20,
            "n_holdout": 0,
            "split_on": "date",
            "forecast_horizon": 14,
        },
    )
    assert "forecast ordered by `date`, horizon 14" in text
