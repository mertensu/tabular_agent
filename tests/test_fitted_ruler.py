"""Unified early-stopped ruler: search steers directly, finalize fits winner only (no all-tables refit)."""

import numpy as np
import pandas as pd
import pytest

from tabular_agent.search import finalize as finalize_mod
from tabular_agent.search import journal
from tabular_agent.search.finalize import finalize_run
from tabular_agent.search.ruler import (
    FINAL_FIT_MAX_ROUNDS,
    fit_final_ruler,
    ruler_predict,
)
from tabular_agent.search.session import RunSession
from tabular_agent.search.tools import inspect_data, transform_features
from tabular_agent.taskspec import TaskSpec

SIGNAL_CODE = """
def transform_features(df):
    df = df.copy()
    df["s_num"] = df["s"].str[1:].astype(float)
    return df
"""

NOISE_CODE = """
def transform_features(df):
    df = df.copy()
    df["junk"] = (df["x1"] * 1e6) % 1.0
    return df
"""

STRING_HELPER_CODE = """
def transform_features(df):
    df = df.copy()
    df["key_helper"] = df["s"].astype(str) + "_k"
    return df
"""


@pytest.fixture
def session(tmp_path):
    rng = np.random.default_rng(0)
    n = 1200
    x1, s = rng.normal(size=n), rng.normal(size=n)
    df = pd.DataFrame({
        "x1": x1,
        "s": "v" + pd.Series(s.round(4)).astype(str),
        "y": 0.3 * x1 + 2.0 * s + rng.normal(scale=0.5, size=n),
    })
    path = str(tmp_path / "data.csv")
    df.to_csv(path, index=False)
    return RunSession(str(tmp_path / "run"), path, TaskSpec(target="y", n_splits=3))


def test_final_ruler_stops_early():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=800), "b[1]": rng.normal(size=800)})
    y = X["a"] + rng.normal(scale=1.0, size=800)

    fit = fit_final_ruler(X, y, "regression", "rmse")
    assert 1 <= fit.rounds < FINAL_FIT_MAX_ROUNDS
    preds = ruler_predict(fit, X, "regression")
    assert np.corrcoef(preds, X["a"])[0, 1] > 0.9


def test_finalize_fits_only_winning_table_not_all_tables(session, monkeypatch):
    inspect_data(session)
    t1 = transform_features(session, SIGNAL_CODE)
    t2 = transform_features(session, NOISE_CODE, table=t1["table"])

    assert t1["new_column_gains"]["top_new_columns"]["s_num"] > 0.5
    assert t1["probe_vs_source_table"] > 0.0

    calls = []
    real_final = finalize_mod.fit_final_ruler

    def counting_final(*args, **kwargs):
        calls.append(1)
        return real_final(*args, **kwargs)

    monkeypatch.setattr(finalize_mod, "fit_final_ruler", counting_final)
    res = finalize_run(session)

    # Only ONE high-capacity fit at finalize — never N refits across all tables.
    assert len(calls) == 1
    chosen = journal.load(session.run_dir)["terminal_selection"]
    assert chosen["table"] == t1["table"]
    assert chosen["chosen"] == "t1"
    assert res["shipped_table"]["table"] == "t1"
    assert t2["table"] != chosen["table"]


def test_unchanged_numeric_features_skip_redundant_ruler_fit(session):
    inspect_data(session)
    t1 = transform_features(session, SIGNAL_CODE)
    t2 = transform_features(session, STRING_HELPER_CODE, table=t1["table"])

    assert t2["unchanged_features"] is True
    assert t2["probe_fit_seconds"] == 0.0
    assert t2["probe_score"] == t1["probe_score"]
    assert t2["probe_vs_source_table"] == 0.0
