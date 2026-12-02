"""Tests for the post-run evidence-bound feature explainer."""

import json

import numpy as np
import pandas as pd
import pytest

import tabular_agent as ta
from tabular_agent.reporting import (
    FeatureGuide,
    build_feature_evidence,
    explain_run_features,
)
from tabular_agent.search import journal
from tabular_agent.search.finalize import finalize_run
from tabular_agent.search.session import RunSession
from tabular_agent.search.tools import (
    fit_encoding,
    fit_group_stats,
    inspect_data,
    transform_features,
)
from tabular_agent.taskspec import TaskSpec


def _build_finalized_run(tmp_path):
    rng = np.random.default_rng(42)
    n = 240
    city = rng.choice(["berlin", "hamburg", "munich"], size=n)
    x1 = rng.normal(loc=10.0, scale=2.0, size=n)
    x2 = rng.normal(loc=5.0, scale=1.0, size=n)
    y = 3.0 * x1 - 1.5 * x2 + np.where(city == "munich", 8.0, 0.0) + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"city": city, "x1": x1, "x2": x2, "y": y})
    data_path = tmp_path / "data.csv"
    df.to_csv(data_path, index=False)

    s = RunSession(
        str(tmp_path / "run"),
        str(data_path),
        TaskSpec(
            target="y",
            task_type="regression",
            metric="rmse",
            n_splits=3,
            notes="Regional sales panel.",
            column_notes={"city": "Store region", "x1": "Floor area"},
        ),
        holdout_fraction=0.15,
    )
    inspect_data(s)
    t1 = transform_features(
        s,
        "def transform_features(df):\n"
        "    df = df.copy()\n"
        "    df['area_ratio'] = df['x1'] / (np.abs(df['x2']) + 1.0)\n"
        "    return df\n",
    )
    t2 = fit_encoding(s, ["city"], "target", stats=["mean"], table=t1["table"])
    t3 = fit_group_stats(
        s, by=["city"], value="x1", stats=["mean"], relative=["diff"], table=t2["table"]
    )
    # Mark t3 as demonstrated winner so finalize ships all 3 engineered steps
    state = journal.load(s.run_dir)
    demo = {"gain": 5.0, "paired_se": 0.01, "mode": "paired_bootstrap"}
    for row in state["tables"]:
        if row["path"] == t3["table"]:
            row["probe_score"] = 0.01
            row["probe_vs_source_interval"] = demo
            row["probe_vs_eligible_ancestor_interval"] = demo
    journal.save(s.run_dir, state)
    finalize_run(s)
    # Write api_plan.json with notes as Agent.run() does
    (tmp_path / "run" / "bundle" / "api_plan.json").write_text(
        json.dumps(
            {
                "target": "y",
                "serving_columns": ["city", "x1", "x2"],
                "notes": "Regional sales panel.",
                "column_notes": {"city": "Store region", "x1": "Floor area"},
                "joins": [],
            }
        )
    )
    return tmp_path / "run"


def test_evidence_packet_captures_code_recipes_and_gains_without_raw_data(tmp_path):
    run_dir = _build_finalized_run(tmp_path)
    evidence = build_feature_evidence(run_dir, min_gain_share=0.0)

    assert evidence["task"]["target"] == "y"
    assert evidence["domain_context"]["notes"] == "Regional sales panel."

    by_name = {r["feature"]: r for r in evidence["features_to_explain"]}
    assert "area_ratio" in by_name
    assert "df['area_ratio']" in by_name["area_ratio"]["definition"]
    assert by_name["area_ratio"]["gain_share"] is not None
    assert "city_te" in by_name
    assert "city_x1_diff" in by_name

    # Winning step attribution carries transform code and probe deltas
    assert len(evidence["winning_steps"]) == 3
    assert any("area_ratio" in (s.get("code") or "") for s in evidence["winning_steps"])

    # Strict privacy/leakage guarantee: no fitted lookup dicts or raw target values serialized
    serialized = json.dumps(evidence)
    assert "berlin" not in serialized
    assert "hamburg" not in serialized
    assert "munich" not in serialized


def test_explain_features_runs_caches_sorts_and_localizes(tmp_path, monkeypatch):
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.models.test import TestModel

    run_dir = _build_finalized_run(tmp_path)
    calls = {"n": 0}
    # Deliberately return out-of-order features so we verify deterministic sorting by gain_share.
    orig_test_model = TestModel(
        custom_output_args={
            "features": [
                {
                    "feature": "city_x1_diff",
                    "kind": "group_stats",
                    "step": None,
                    "gain_share": 0.01,
                    "what_it_computes": "Abweichung von x1 zum Regionsmittel.",
                    "why_it_helps": "Misst relative Fläche innerhalb der Region.",
                    "measured_evidence": "Geringer Split-Gain.",
                },
                {
                    "feature": "area_ratio",
                    "kind": "row_transform",
                    "step": None,
                    "gain_share": 0.50,
                    "what_it_computes": "Teilt x1 durch |x2| + 1.",
                    "why_it_helps": "Normiert die Fläche relativ zu x2.",
                    "measured_evidence": "Hoher Split-Gain.",
                },
            ],
        }
    )

    agent = ta.Agent(model=orig_test_model, run_root=tmp_path)
    run = ta.Run(run_dir)

    with pytest.raises(ValueError, match="no feature guide yet"):
        run.feature_guide()

    first = agent.explain_features(run, language="de")
    assert first.cached is False
    assert isinstance(first.guide, FeatureGuide)
    assert first.markdown_path.exists()
    assert first.json_path.exists()
    assert "# Feature-Erklärung" in first.markdown
    assert "**Was es berechnet:**" in first.markdown
    assert "**Warum es hilft:**" in first.markdown
    assert "**Gemessene Evidenz:**" in first.markdown

    # Sorted deterministically descending by measured gain_share
    gains = [f.gain_share for f in first.guide.features]
    assert gains == sorted(gains, reverse=True)
    # Missing step backfilled from winning_steps
    assert all(f.step is not None for f in first.guide.features)

    df = first.to_dataframe()
    assert set(df["feature"]) == {"area_ratio", "city_x1_diff"}
    assert run.feature_guide() == first.markdown

    # Second call uses cache without calling the model again
    def boom(*a, **k):
        calls["n"] += 1
        raise AssertionError("should not invoke model on cache hit")

    monkeypatch.setattr("pydantic_ai.Agent.run_sync", boom)
    second = run.explain_features(model=orig_test_model, language="de")
    assert second.cached is True
    assert calls["n"] == 0
    assert second.markdown == first.markdown

    # Different language bypasses cache
    with pytest.raises(AssertionError, match="should not invoke"):
        run.explain_features(model=orig_test_model, language="en")

    # force=True bypasses cache too
    with pytest.raises(AssertionError, match="should not invoke"):
        explain_run_features(run_dir, model=orig_test_model, language="de", force=True)
