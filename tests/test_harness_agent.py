"""The constrained-surface guarantee, asserted rather than assumed.

"Leakage-safe by construction" only holds if the agent's tool set is exactly the
leakage-safe tools. This file fails loudly if a tool is ever added without a
deliberate decision — a shell, a file reader, or a raw-data getter would each
quietly reopen the escape hatch the whole design exists to close.
"""

import pytest

pytest.importorskip("pydantic_ai")

from tabular_agent.search.agent import DEFAULT_MODEL, build_agent  # noqa: E402

EXPECTED_TOOLS = {
    "inspect_data",
    "explore_data",
    "explore_residuals",
    "explore_journal",
    "fit_encoding",
    "fit_group_stats",
    "fit_history",
    "fit_stream_aggregate",
    "transform_features",
    "filter_rows",
    "compose_tables",
    "prune_steps",
    "finalize_run",
}

FORECAST_ONLY_TOOLS = {
    "fit_future_covariate_window",
}

IID_TOOLS = EXPECTED_TOOLS - {"fit_history", "fit_stream_aggregate"}


def test_the_agent_has_exactly_the_leakage_safe_tools():
    agent = build_agent("openai:gpt-4o")
    assert set(agent._function_toolset.tools) == EXPECTED_TOOLS


def test_every_tool_returns_a_summary_not_a_table():
    """Slow context growth (§19.1) depends on this: dict out, never a DataFrame."""
    from typing import get_type_hints

    from tabular_agent.search import diagnostics, finalize, tools

    modules = (tools, diagnostics, finalize)
    for name in EXPECTED_TOOLS | FORECAST_ONLY_TOOLS:
        fn = next(getattr(m, name) for m in modules if hasattr(m, name))
        hints = get_type_hints(fn)
        assert hints.get("return") is dict, f"{name} must return a compact dict"


def test_the_prompt_does_not_describe_the_reader_to_itself():
    """Second person throughout: naming the reader in the third person is wasted words."""
    from tabular_agent.search.instructions import SYSTEM_PROMPT

    assert "agent" not in SYSTEM_PROMPT.lower()


def test_the_prompt_does_not_repeat_what_a_tool_docstring_already_says():
    """Per-tool facts ride along with the tool; the prompt is for what spans tools."""
    from tabular_agent.search.instructions import SYSTEM_PROMPT

    agent = build_agent("openai:gpt-4o")
    prompt = " ".join(SYSTEM_PROMPT.lower().split())
    for name, tool in agent._function_toolset.tools.items():
        for sentence in (tool.function_schema.description or "").split("."):
            words = " ".join(sentence.lower().split())
            if len(words.split()) < 8:
                continue
            assert words not in prompt, f"{name}'s docstring is repeated in the prompt"


def test_the_run_state_reaches_the_model_only_once_there_is_a_run(tmp_path):
    """The brief is wired as a *dynamic* system prompt, so it is rendered when the
    episode starts rather than baked in when the agent is built.

    Driven through `TestModel` because the wiring is the thing under test, not the
    model: what matters is that a fresh agent on an existing `run_dir` is handed
    the position, and that a run which has done nothing is handed nothing.
    """
    import numpy as np
    import pandas as pd
    from pydantic_ai.models.test import TestModel

    from tabular_agent.search.agent import Deps
    from tabular_agent.search.session import RunSession
    from tabular_agent.search.tools import fit_encoding, inspect_data
    from tabular_agent.taskspec import TaskSpec

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"area": rng.uniform(30, 160, 200), "rooms": rng.integers(1, 6, 200)})
    df["price"] = df["area"] * 1000 + rng.normal(0, 5000, 200)
    data = tmp_path / "d.csv"
    df.to_csv(data, index=False)
    session = RunSession(str(tmp_path / "run"), str(data), TaskSpec(target="price"))

    def system_text(sess):
        agent = build_agent(TestModel(call_tools=[]))
        result = agent.run_sync("go", deps=Deps(session=sess))
        return "\n".join(
            part.content
            for message in result.all_messages()
            for part in message.parts
            if part.__class__.__name__ == "SystemPromptPart"
        )

    assert "RUN STATE" not in system_text(session)

    inspect_data(session)
    fit_encoding(session, ["rooms"], "frequency")

    # A *fresh agent* on the same run dir: the episode boundary, in one call.
    resumed = RunSession(session.run_dir, session.source_path, TaskSpec(target="price"))
    text = system_text(resumed)
    assert "RUN STATE" in text and "rmsle" in text and "Best table so far" in text


def test_default_model_is_swappable(monkeypatch):
    # No hardcoded provider default; explicit model or TABULAR_AGENT_MODEL is required.
    from tabular_agent.search.agent import MODEL_ENV_VAR, resolve_model

    assert DEFAULT_MODEL is None
    monkeypatch.delenv(MODEL_ENV_VAR, raising=False)
    with pytest.raises(ValueError, match="No LLM model configured"):
        resolve_model(None)

    monkeypatch.setenv(MODEL_ENV_VAR, "anthropic:claude-sonnet-4-6")
    assert resolve_model(None) == "anthropic:claude-sonnet-4-6"
    assert resolve_model("openai:gpt-4.1") == "openai:gpt-4.1"

    agent = build_agent("openai:gpt-4o")
    assert set(agent._function_toolset.tools) == EXPECTED_TOOLS


def test_progress_event_formatting_and_callback(tmp_path, capsys):
    import pandas as pd
    from pydantic_ai.models.test import TestModel

    import tabular_agent as ta
    from tabular_agent.search.agent import format_progress_event

    # Verify crisp single-line formatting for key event types.
    table_line = format_progress_event(
        {
            "event": "tool",
            "tool": "fit_group_stats",
            "result": {
                "table": "tables/t1.parquet",
                "new_columns": ["a", "b"],
                "probe_score": 0.8421,
                "probe_vs_source_table": 0.0154,
                "vs_best_table": 0.0154,
                "budget": "1 tables built, 59 left, 30 minutes left.",
            },
        },
        elapsed_s=18.2,
        metric="auc",
    )
    assert "[00:18] t1 fit_group_stats (+2 features) -> val auc 0.8421 (better by 0.0154) ★ best" in table_line
    assert "[1 tables built, 59 left, 30 minutes left]" in table_line

    worse_line = format_progress_event(
        {
            "event": "tool",
            "tool": "transform_features",
            "result": {
                "table": "tables/t2.parquet",
                "new_columns": ["c"],
                "probe_score": 0.1450,
                "probe_vs_source_table": -0.0043,
                "vs_best_table": -0.0043,
            },
        },
        elapsed_s=21.0,
        metric="rmspe",
    )
    assert worse_line == "[00:21] t2 transform_features (+1 feature) -> val rmspe 0.1450 (worse by 0.0043)"

    skipped_line = format_progress_event(
        {
            "event": "tool",
            "tool": "transform_features",
            "result": {"table": "tables/t2.parquet", "unchanged_features": True},
        },
        elapsed_s=22.0,
    )
    assert skipped_line == "[00:22] t2 transform_features -> unchanged (skipped)"

    retry_line = format_progress_event(
        {"event": "retry", "tool": "fit_encoding", "error": "column 'x' not found\ndetails", "rejected": False},
        elapsed_s=5.0,
    )
    assert retry_line == "[00:05] fit_encoding retry: column 'x' not found"

    fin_line = format_progress_event(
        {
            "event": "tool",
            "tool": "finalize_run",
            "result": {
                "bundle_dir": "bundle",
                "metric": "auc",
                "shipped_table": {"table": "tables/t1.parquet"},
                "val_score": 0.8512,
                "holdout_score": 0.8479,
                "baseline_score": 0.5000,
            },
        },
        elapsed_s=62.0,
    )
    assert fin_line == "[01:02] finalize -> kept t1 | val auc 0.8512 | holdout 0.8479 | baseline 0.5000"

    # End-to-end: inspect() needs no model; verbose=True prints start/done; on_event fires.
    df = pd.DataFrame(
        {"x": [float(i % 10) for i in range(60)], "y": [float((i % 10) * 2 + 1) for i in range(60)]}
    )
    plan = ta.Agent().inspect(df)
    plan.target = "y"
    plan.serving_columns = ["x"]
    plan.split_on = False
    plan.accept_identifier_proposals()
    plan.reject_joins()

    events = []
    agent = ta.Agent(model=TestModel(call_tools=["inspect_data"]), run_root=tmp_path, verbose=True)
    agent.run(plan, on_event=events.append)
    out = capsys.readouterr().out
    assert "[tabular-agent] starting iid run" in out
    assert "[tabular-agent] done in" in out
    assert any(e.get("tool") == "inspect_data" for e in events)


def test_agent_run_without_model_fails_before_creating_run_dir(tmp_path, monkeypatch):
    import pandas as pd

    import tabular_agent as ta
    from tabular_agent.search.agent import MODEL_ENV_VAR

    monkeypatch.delenv(MODEL_ENV_VAR, raising=False)
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0] * 10, "y": [2.0, 4.0, 6.0] * 10})
    agent = ta.Agent(run_root=tmp_path)
    plan = agent.inspect(df)
    plan.target = "y"
    plan.serving_columns = ["x"]
    plan.split_on = False
    plan.accept_identifier_proposals()
    plan.reject_joins()

    with pytest.raises(ValueError, match="No LLM model configured"):
        agent.run(plan)
    assert list(tmp_path.iterdir()) == []


def test_key_file_is_found_from_a_subdirectory(tmp_path, monkeypatch):
    """Notebooks run with CWD set to their own folder, not the repo root."""
    from tabular_agent.search.agent import load_api_key

    (tmp_path / "config.env").write_text("# comment\nREQUESTY_API_KEY=abc123\n")
    sub = tmp_path / "notebooks"
    sub.mkdir()
    monkeypatch.chdir(sub)
    monkeypatch.delenv("REQUESTY_API_KEY", raising=False)

    assert load_api_key() == "abc123"


def test_env_var_wins_over_the_file(tmp_path, monkeypatch):
    from tabular_agent.search.agent import load_api_key

    (tmp_path / "config.env").write_text("REQUESTY_API_KEY=from_file\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REQUESTY_API_KEY", "from_env")

    assert load_api_key() == "from_env"


def test_missing_key_says_what_to_do(tmp_path, monkeypatch):
    from tabular_agent.search.agent import load_api_key

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REQUESTY_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="no API key"):
        load_api_key(key_path="definitely_absent.env")


def test_a_bad_argument_is_retryable_not_fatal(tmp_path):
    """One malformed argument must not throw away a run's completed experiments."""
    import pandas as pd
    from pydantic_ai import ModelRetry

    from tabular_agent.search.agent import _retryable
    from tabular_agent.search.session import RunSession
    from tabular_agent.search.tools import fit_encoding, inspect_data
    from tabular_agent.taskspec import TaskSpec

    path = str(tmp_path / "d.csv")
    pd.DataFrame({"size": ["small", "large"] * 20, "y": [0, 1] * 20}).to_csv(path, index=False)
    s = RunSession(str(tmp_path / "run"), path, TaskSpec(target="y", n_splits=2))
    inspect_data(s)

    with pytest.raises(ModelRetry, match="no level order given"):
        _retryable(lambda: fit_encoding(s, ["size"], "ordinal", categories={"size": []}))


def test_code_the_model_wrote_badly_is_retryable_too(tmp_path):
    """A sandbox rejection is an argument problem — the argument is a program."""
    import pandas as pd
    from pydantic_ai import ModelRetry

    from tabular_agent.search.agent import _retryable
    from tabular_agent.search.session import RunSession
    from tabular_agent.search.tools import inspect_data, transform_features
    from tabular_agent.taskspec import TaskSpec

    path = str(tmp_path / "d.csv")
    pd.DataFrame({"a": [1.0, 2.0] * 20, "y": [0, 1] * 20}).to_csv(path, index=False)
    s = RunSession(str(tmp_path / "run"), path, TaskSpec(target="y", n_splits=2))
    inspect_data(s)

    code = "import sklearn\ndef transform_features(df):\n    return df\n"
    with pytest.raises(ModelRetry, match="fit_encoding"):
        _retryable(lambda: transform_features(s, code))


def test_concurrent_id_claims_never_collide(tmp_path):
    """The invariant the old test *named* and did not check.

    It asserted `agent._concurrency_limiter.max_running == 1` — that a constructor
    argument had been passed. The argument limits concurrent agent *runs*, not
    concurrent tool calls, so the property in the test's name was false the whole
    time it was green. Rossmann v3 paid for it: four duplicate table ids, a
    parquet corrupted mid-write, and a dead run.

    So this exercises the claim directly, from threads, and asserts what actually
    has to hold — no two callers get the same id, whoever runs when.
    """
    import threading

    from tabular_agent.search import journal

    run_dir = str(tmp_path / "run")
    journal.load(run_dir)  # materialise an empty journal

    for claim, prefix in ((journal.next_table_id, "t"), (journal.next_experiment_id, "e")):
        got: list[str] = []
        lock = threading.Lock()

        def worker():
            claimed = claim(run_dir)
            with lock:
                got.append(claimed)

        threads = [threading.Thread(target=worker) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(set(got)) == len(got), f"{prefix} ids collided: {sorted(got)}"
        assert all(g.startswith(prefix) for g in got)


def test_concurrent_journal_mutations_are_one_transaction(tmp_path):
    """Concurrent writers preserve every fact and always leave valid JSON.

    Atomic replace alone only protects readers. Without a lock around load plus
    mutation plus replace, writers can share the temp path or overwrite facts
    another writer appended after their stale read.
    """
    from concurrent.futures import ThreadPoolExecutor
    import json

    from tabular_agent.search import journal

    run_dir = str(tmp_path / "run")
    notes = [{"worker": i, "fact": f"note-{i}"} for i in range(64)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(journal.append_note, run_dir, note) for note in notes]
        for future in futures:
            future.result()

    state = journal.load(run_dir)
    assert {row["worker"] for row in state["log"]} == set(range(64))
    with open(journal.journal_path(run_dir)) as handle:
        assert json.load(handle) == state
    assert not list((tmp_path / "run").glob(".run-journal.*.tmp"))


def test_a_table_write_is_all_or_nothing(tmp_path):
    """A reader must see the old file or the new one, never a half-written one.

    `journal.save` became atomic in August; the parquet files it *describes* did
    not, and that is what corrupted a run — `OSError: Corrupt snappy compressed
    data` on the next read.
    """
    import pandas as pd

    from tabular_agent.io import load_table, save_parquet

    path = str(tmp_path / "t1.parquet")
    save_parquet(pd.DataFrame({"a": range(50)}), path)
    save_parquet(pd.DataFrame({"a": range(50, 100)}), path)

    assert load_table(path)["a"].tolist() == list(range(50, 100))
    # No temporary files left behind to be mistaken for tables.
    assert [p.name for p in tmp_path.iterdir()] == ["t1.parquet"]


def test_a_real_bug_still_stops_the_run():
    from tabular_agent.search.agent import _retryable

    def boom():
        raise KeyError("this is a bug, not a bad argument")

    with pytest.raises(KeyError):
        _retryable(boom)


def test_run_returns_none_when_request_ceiling_hit(monkeypatch, tmp_path):
    """A long feature search that exhausts the request ceiling must not crash the
    run: run() catches UsageLimitExceeded and returns None so the caller finalizes
    whatever was built (Rossmann 2026-09-16). The transcript is still written."""
    from pydantic_ai.exceptions import UsageLimitExceeded

    from tabular_agent.search import agent as agent_mod

    class _Stub:
        def run_sync(self, *a, **k):
            raise UsageLimitExceeded("ceiling")

    class _Session:
        workflow = "iid"
        run_dir = str(tmp_path)

    monkeypatch.setattr(agent_mod, "build_agent", lambda *a, **k: _Stub())
    assert agent_mod.run(_Session(), "build the best table", model="openai:gpt-4o") is None
    assert (tmp_path / "messages.json").exists()


def test_gateway_model_sets_an_explicit_output_ceiling():
    """max_tokens must be set, never left to the provider default.

    On the OpenAI-compatible path PydanticAI leaves max_tokens unset, so the
    gateway's own small completion default applies and a reasoning model can burn
    it entirely on hidden reasoning before answering — the 0089 crash
    (UnexpectedModelBehavior "Model token limit (provider default) exceeded").
    """
    from tabular_agent.search.agent import GATEWAY_MAX_OUTPUT_TOKENS, gateway_model

    model = gateway_model("deepseek-v4.1-flash@eu", api_key="unit-test")
    assert model.settings["max_tokens"] == GATEWAY_MAX_OUTPUT_TOKENS
    assert model.settings["max_tokens"] > 0

    override = gateway_model("deepseek-v4.1-flash@eu", api_key="unit-test", max_tokens=1234)
    assert override.settings["max_tokens"] == 1234


def test_iid_and_forecast_workflows_expose_distinct_temporal_tools():
    iid_tools = set(build_agent("openai:gpt-4o", workflow="iid")._function_toolset.tools)
    forecast_tools = set(build_agent("openai:gpt-4o", workflow="forecast")._function_toolset.tools)

    assert iid_tools == EXPECTED_TOOLS - {"fit_history", "fit_stream_aggregate"}
    assert forecast_tools == EXPECTED_TOOLS | FORECAST_ONLY_TOOLS


def test_forecast_contract_reaches_only_forecast_runs(tmp_path):
    import pandas as pd
    from pydantic_ai.models.test import TestModel

    from tabular_agent.search.agent import Deps
    from tabular_agent.search.session import RunSession
    from tabular_agent.taskspec import TaskSpec

    path = tmp_path / "d.csv"
    pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=40),
        "Store": [1, 2] * 20,
        "y": range(40),
    }).to_csv(path, index=False)

    def system_text(session, workflow):
        agent = build_agent(TestModel(call_tools=[]), workflow=workflow)
        result = agent.run_sync("go", deps=Deps(session=session))
        return "\n".join(
            part.content
            for message in result.all_messages()
            for part in message.parts
            if part.__class__.__name__ == "SystemPromptPart"
        )

    iid = RunSession(
        str(tmp_path / "iid"), str(path), TaskSpec(target="y"),
        workflow="iid",
    )
    forecast = RunSession(
        str(tmp_path / "forecast"), str(path),
        TaskSpec(target="y", forecast_horizon=7),
        split_on="Date", workflow="forecast",
    )

    assert "This is a forecast" not in system_text(iid, "iid")
    text = system_text(forecast, "forecast")
    assert "This is a forecast" in text
    assert "fit_history" in text
    assert "fit_future_covariate_window" in text


def test_exclusive_file_lock_blocks_and_raises_nonblocking(tmp_path):
    from tabular_agent.search._lock import exclusive_file_lock

    lock_file = str(tmp_path / "nested" / ".test.lock")
    with exclusive_file_lock(lock_file, blocking=True):
        with pytest.raises(BlockingIOError):
            with exclusive_file_lock(lock_file, blocking=False):
                pass
    # Once released, non-blocking acquisition succeeds cleanly.
    with exclusive_file_lock(lock_file, blocking=False):
        pass
