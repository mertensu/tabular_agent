"""PydanticAI feature-discovery loop (single unified profile)."""

from collections.abc import Callable
from dataclasses import dataclass, replace
import json
import os
import time
from typing import Any

from . import diagnostics, finalize, journal, tools
from .brief import render_brief
from .instructions import FORECAST_SYSTEM_PROMPT, SYSTEM_PROMPT
from .session import RunSession

MODEL_ENV_VAR = "TABULAR_AGENT_MODEL"
DEFAULT_MODEL: str | None = None
REQUESTY_BASE_URL = "https://router.requesty.ai/v1"
DEFAULT_KEY_PATH = "config.env"
TOOL_RETRIES = 3
GATEWAY_MAX_OUTPUT_TOKENS = 32768
REQUEST_LIMIT = 300


def _find_key_file(key_path: str) -> str | None:
    if os.path.isabs(key_path):
        return key_path if os.path.exists(key_path) else None
    starts = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
    seen = set()
    for start in starts:
        d = start
        while d not in seen:
            seen.add(d)
            candidate = os.path.join(d, key_path)
            if os.path.exists(candidate):
                return candidate
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
    return None


def load_api_key(env_var: str = "REQUESTY_API_KEY", key_path: str = DEFAULT_KEY_PATH) -> str:
    key = os.environ.get(env_var)
    if key:
        return key.strip()
    found = _find_key_file(key_path)
    if found:
        with open(found) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, _, value = line.partition("=")
                if name.strip() == env_var:
                    return value.strip().strip("'\"")
    raise RuntimeError(
        f"no API key: set ${env_var} or put `{env_var}=...` in {key_path} (untracked)."
    )


def gateway_model(
    model_name: str,
    *,
    base_url: str = REQUESTY_BASE_URL,
    api_key: str | None = None,
    max_tokens: int = GATEWAY_MAX_OUTPUT_TOKENS,
):
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider

    return OpenAIChatModel(
        model_name,
        provider=OpenAIProvider(base_url=base_url, api_key=api_key or load_api_key()),
        settings=OpenAIChatModelSettings(max_tokens=max_tokens),
    )


def resolve_model(model: Any = None) -> Any:
    """Resolve an explicit model or the ``TABULAR_AGENT_MODEL`` environment variable.

    ``tabular-agent`` intentionally has no hardcoded default provider so users
    explicitly pick the LLM provider and API key they want to pay for.
    """
    chosen = model
    if chosen is None:
        chosen = os.environ.get(MODEL_ENV_VAR, "").strip() or None
    if chosen is None:
        raise ValueError(
            "No LLM model configured. Pass `model=...` (for example "
            "'anthropic:claude-sonnet-4-6', 'openai:gpt-4.1', or "
            "'google-gla:gemini-2.5-pro' with the matching provider API key "
            f"exported), or set {MODEL_ENV_VAR} in your environment."
        )
    if isinstance(chosen, str) and "/" in chosen and ":" not in chosen:
        return gateway_model(chosen)
    return chosen


def _short_table(path: str | None) -> str:
    if not path:
        return ""
    base = os.path.basename(str(path))
    stem, _ = os.path.splitext(base)
    return stem or base


def _fmt_elapsed(elapsed_s: float) -> str:
    total = max(0, int(elapsed_s))
    minutes, seconds = divmod(total, 60)
    return f"{minutes:02d}:{seconds:02d}"


def format_progress_event(
    event: dict[str, Any],
    elapsed_s: float,
    *,
    metric: str | None = None,
) -> str | None:
    """Format a live progress event into a single human-readable console line."""
    stamp = _fmt_elapsed(elapsed_s)
    kind = event.get("event")
    tool = event.get("tool") or ""
    metric_label = f"val {metric}" if metric else "val"

    if kind == "retry":
        first_line = str(event.get("error") or "").splitlines()[0].strip()
        if len(first_line) > 96:
            first_line = first_line[:93] + "..."
        status = "rejected" if event.get("rejected") else "retry"
        return f"[{stamp}] {tool} {status}: {first_line}"

    if kind != "tool":
        return None

    res = event.get("result")
    if not isinstance(res, dict):
        return f"[{stamp}] {tool}"

    if tool == "finalize_run":
        if "bundle_dir" not in res:
            return f"[{stamp}] finalize -> checking unmerged branches before packaging"
        winner = _short_table((res.get("shipped_table") or {}).get("table")) or "raw"
        fin_metric = res.get("metric") or metric
        fin_label = f"val {fin_metric}" if fin_metric else "val"
        parts = [f"kept {winner}"]
        if res.get("val_score") is not None:
            parts.append(f"{fin_label} {res['val_score']:.4f}")
        if res.get("holdout_score") is not None:
            parts.append(f"holdout {res['holdout_score']:.4f}")
        if res.get("baseline_score") is not None:
            parts.append(f"baseline {res['baseline_score']:.4f}")
        return f"[{stamp}] finalize -> " + " | ".join(parts)

    if tool == "inspect_data":
        tbl = _short_table(res.get("table")) or "raw"
        rows = res.get("n_rows")
        cols = res.get("n_columns")
        if rows is not None and cols is not None:
            return f"[{stamp}] inspect_data -> {tbl} ({rows:,} rows x {cols} cols)"
        return f"[{stamp}] inspect_data -> {tbl}"

    if tool in ("explore_data", "explore_residuals", "explore_journal"):
        tbl = _short_table(res.get("table"))
        suffix = f" ({tbl})" if tbl else ""
        return f"[{stamp}] {tool}{suffix}"

    if "table" in res:
        tbl = _short_table(res.get("table"))
        if res.get("unchanged_features"):
            return f"[{stamp}] {tbl} {tool} -> unchanged (skipped)"
        added = res.get("new_columns") or []
        unit = "feature" if len(added) == 1 else "features"
        cols_s = f" (+{len(added)} {unit})" if added else ""
        score = res.get("probe_score")
        delta = res.get("probe_vs_source_table")
        vs_best = res.get("vs_best_table")
        budget = res.get("budget")
        if score is None:
            reason = res.get("probe_unavailable") or "unscored"
            return f"[{stamp}] {tbl} {tool}{cols_s} -> {reason}"
        if delta is None:
            delta_s = ""
        elif delta > 1e-12:
            delta_s = f" (better by {delta:.4f})"
        elif delta < -1e-12:
            delta_s = f" (worse by {abs(delta):.4f})"
        else:
            delta_s = " (no change)"
        best_s = " ★ best" if (vs_best is not None and vs_best >= 0) else ""
        budget_s = f"  [{str(budget).rstrip('.')}]" if budget else ""
        return f"[{stamp}] {tbl} {tool}{cols_s} -> {metric_label} {score:.4f}{delta_s}{best_s}{budget_s}"

    return f"[{stamp}] {tool}"


@dataclass
class Deps:
    session: RunSession
    on_event: Callable[[dict[str, Any]], None] | None = None


def _record_rejection(ctx, error: Exception) -> None:
    if ctx is None:
        return
    try:
        journal.record_rejection(
            ctx.deps.session.run_dir,
            {
                "tool": ctx.tool_name,
                "attempt": (ctx.retry or 0) + 1,
                "error": type(error).__name__,
                "message": str(error),
            },
        )
    except Exception:  # noqa: BLE001
        pass


def _emit_event(ctx, event: dict[str, Any]) -> None:
    if ctx is None:
        return
    callback = getattr(getattr(ctx, "deps", None), "on_event", None)
    if callback is None:
        return
    try:
        callback(event)
    except Exception:  # noqa: BLE001 - progress logging must never break a run
        pass


def _retryable(call, ctx=None):
    from pydantic_ai import ModelRetry

    from ..sandbox import SandboxError

    try:
        result = call()
    except (ValueError, FileNotFoundError, SandboxError) as e:
        _record_rejection(ctx, e)
        final_reject = bool(ctx is not None and ctx.max_retries and ctx.retry >= ctx.max_retries)
        _emit_event(
            ctx,
            {
                "event": "retry",
                "tool": getattr(ctx, "tool_name", None),
                "error": str(e),
                "rejected": final_reject,
            },
        )
        if final_reject:
            return {
                "rejected": True,
                "attempts": ctx.retry + 1,
                "reason": str(e),
                "message": (
                    f"This call to {ctx.tool_name!r} was rejected {ctx.retry + 1} "
                    "times and produced no table. Try a different approach or call "
                    "finalize_run with the best table you already have."
                ),
            }
        raise ModelRetry(str(e)) from e
    _emit_event(
        ctx,
        {"event": "tool", "tool": getattr(ctx, "tool_name", None), "result": result},
    )
    return result


KEEP_RECENT_MESSAGES = 16
COMPACT_THRESHOLD_CHARS = 600
_ALWAYS_COMPACT_TOOLS = frozenset({"explore_data", "explore_residuals", "explore_journal"})


def _summarize_old_tool_return(tool_name: str, content) -> dict:
    """Shrink an old verbose tool return while keeping tool-call pairing and key facts."""
    if isinstance(content, dict):
        if content.get("rejected"):
            return {
                "compacted": True,
                "tool": tool_name,
                "rejected": True,
                "reason": str(content.get("reason", ""))[:120],
            }
        kept = {
            k: content[k]
            for k in ("table", "source_table", "new_columns", "probe_score", "probe_vs_source_table")
            if k in content
        }
        if kept:
            return {"compacted": True, **kept}
    return {
        "compacted": True,
        "tool": tool_name,
        "note": "Old diagnostic output compacted; query `explore_journal` if needed.",
    }


def _compact_history(messages: list) -> list:
    """Keep the opening message and the latest turns verbatim; compact older verbose tool returns."""
    if len(messages) <= KEEP_RECENT_MESSAGES + 1:
        return messages
    from pydantic_ai.messages import ModelRequest, ToolReturnPart

    cutoff = len(messages) - KEEP_RECENT_MESSAGES
    compacted: list = []
    for idx, msg in enumerate(messages):
        if idx == 0 or idx >= cutoff or not isinstance(msg, ModelRequest):
            compacted.append(msg)
            continue
        new_parts = []
        changed = False
        for part in msg.parts:
            if isinstance(part, ToolReturnPart):
                raw_size = len(json.dumps(part.content, default=str))
                if (
                    part.tool_name in _ALWAYS_COMPACT_TOOLS
                    or raw_size > COMPACT_THRESHOLD_CHARS
                ):
                    new_parts.append(
                        replace(
                            part,
                            content=_summarize_old_tool_return(part.tool_name, part.content),
                        )
                    )
                    changed = True
                    continue
            new_parts.append(part)
        compacted.append(replace(msg, parts=new_parts) if changed else msg)
    return compacted


def build_agent(model: Any = None, *, workflow: str = "general"):
    """Build the feature-discovery agent.

    ``workflow="iid"`` exposes the core feature & diagnostic tools.
    ``workflow="forecast"`` (and ``"general"``) also expose time-aware tools
    (``fit_history``, ``fit_stream_aggregate``, and for forecast
    ``fit_future_covariate_window``).
    """
    if workflow not in {"general", "iid", "forecast"}:
        raise ValueError(
            f"unknown agent workflow {workflow!r}; use 'general', 'iid', or 'forecast'"
        )
    resolved_model = resolve_model(model)

    from pydantic_ai import Agent, RunContext
    from pydantic_ai.capabilities import ProcessHistory

    agent = Agent(
        resolved_model,
        deps_type=Deps,
        system_prompt=SYSTEM_PROMPT,
        defer_model_check=True,
        retries=TOOL_RETRIES,
        capabilities=[ProcessHistory(_compact_history)],
    )

    @agent.system_prompt(dynamic=True)
    def workflow_contract(ctx: RunContext[Deps]) -> str:
        return FORECAST_SYSTEM_PROMPT if ctx.deps.session.workflow == "forecast" else ""

    @agent.system_prompt(dynamic=True)
    def run_state(ctx: RunContext[Deps]) -> str:
        return render_brief(ctx.deps.session) or ""

    @agent.tool
    def inspect_data(ctx: RunContext[Deps], table: str | None = None) -> dict:
        """Profile a table: schema, task type, metric, serving availability, and notes."""
        return _retryable(lambda: tools.inspect_data(ctx.deps.session, table), ctx)

    @agent.tool
    def explore_data(
        ctx: RunContext[Deps],
        code: str,
        table: str | None = None,
    ) -> dict:
        """Fast, CV-free read-only code (`explore(df)`) on a training table (includes target).

        Use to check distributions, cardinalities, missingness, and target patterns
        before building features. Nothing computed here persists.
        """
        return _retryable(
            lambda: diagnostics.explore_data(ctx.deps.session, code=code, table=table), ctx
        )

    @agent.tool
    def fit_encoding(
        ctx: RunContext[Deps],
        columns: list,
        method: str = "frequency",
        table: str | None = None,
        categories: dict[str, list] | None = None,
        smoothing: float = 10.0,
        stats: list[str] | None = None,
    ) -> dict:
        """Encode single or composite categorical columns into a new feature table.

        Args:
            columns: Column names (or `[col_a, col_b]` composite keys for
                `method='target'` or `'frequency'`).
            method: `'frequency'`, `'ordinal'` (needs `categories`), `'categorical'`
                (native category splits), or `'target'` (OOF target stats).
            stats: For `method='target'`: subset of `['mean', 'std', 'median', 'count']`.
        """
        return _retryable(
            lambda: tools.fit_encoding(
                ctx.deps.session,
                columns=columns,
                method=method,
                table=table,
                categories=categories,
                smoothing=smoothing,
                stats=stats,
            ),
            ctx,
        )

    @agent.tool
    def fit_group_stats(
        ctx: RunContext[Deps],
        by: list[str],
        value: str,
        stat: str = "mean",
        stats: list[str] | None = None,
        relative: list[str] | None = None,
        table: str | None = None,
    ) -> dict:
        """Out-of-fold per-group statistic(s) of a non-target column.

        Pass `stats=['mean', 'std', 'count']` for multiple stats in one step, and
        `relative=['diff', 'ratio', 'zscore']` for row-vs-group deviations when
        `value` is available at predict time (`by` columns must always exist at serve).
        """
        return _retryable(
            lambda: tools.fit_group_stats(
                ctx.deps.session,
                by=by,
                value=value,
                stat=stat,
                stats=stats,
                relative=relative,
                table=table,
            ),
            ctx,
        )

    @agent.tool
    def filter_rows(
        ctx: RunContext[Deps],
        code: str,
        table: str | None = None,
    ) -> dict:
        """Train-only row filter defining `keep_rows(df) -> bool Series` (never runs at serve)."""
        return _retryable(lambda: tools.filter_rows(ctx.deps.session, code, table=table), ctx)

    @agent.tool
    def transform_features(
        ctx: RunContext[Deps],
        code: str,
        table: str | None = None,
    ) -> dict:
        """Target-hidden, stateless row-local code defining `transform_features(df) -> df`."""
        return _retryable(
            lambda: tools.transform_features(ctx.deps.session, code, table=table), ctx
        )

    @agent.tool
    def compose_tables(
        ctx: RunContext[Deps],
        base_table: str,
        add_from: str,
    ) -> dict:
        """Merge winning feature steps from `add_from` onto `base_table` via clean OOF refit."""
        return _retryable(
            lambda: tools.compose_tables(ctx.deps.session, base_table=base_table, add_from=add_from),
            ctx,
        )

    @agent.tool
    def prune_steps(
        ctx: RunContext[Deps],
        table: str,
        drop_steps: list[int],
    ) -> dict:
        """Drop 1-based pipeline step index/indices from `table` and refit cleanly."""
        return _retryable(
            lambda: tools.prune_steps(ctx.deps.session, table=table, drop_steps=drop_steps),
            ctx,
        )

    @agent.tool
    def explore_residuals(
        ctx: RunContext[Deps],
        code: str,
        table: str | None = None,
    ) -> dict:
        """Read-only `explore(df)` over a table plus cached OOF ruler predictions and residuals."""
        return _retryable(
            lambda: diagnostics.explore_residuals(ctx.deps.session, code=code, table=table), ctx
        )

    @agent.tool
    def explore_journal(ctx: RunContext[Deps], code: str) -> dict:
        """Read-only `explore(tables, notes, run)` over this run's table history."""
        return _retryable(lambda: diagnostics.explore_journal(ctx.deps.session, code), ctx)

    def fit_history(
        ctx: RunContext[Deps],
        by: list[str],
        value: str,
        windows: list,
        keep: int | None = None,
        table: str | None = None,
    ) -> dict:
        """Past-only trailing window summaries (`[[length, stat], ...]`) per group."""
        return _retryable(
            lambda: tools.fit_history(
                ctx.deps.session, by=by, value=value, keep=keep, table=table, windows=windows
            ),
            ctx,
        )

    def fit_stream_aggregate(
        ctx: RunContext[Deps],
        stream: str,
        by: list[str],
        value: str,
        leads: list[float],
        stats: list[str] | None = None,
        table: str | None = None,
    ) -> dict:
        """Aggregate a declared event stream per row using records observed at least `leads` ahead."""
        return _retryable(
            lambda: tools.fit_stream_aggregate(
                ctx.deps.session,
                stream=stream,
                by=by,
                value=value,
                leads=leads,
                stats=stats,
                table=table,
            ),
            ctx,
        )

    def fit_future_covariate_window(
        ctx: RunContext[Deps],
        value: str,
        aggregates: list,
        by: list[str] | None = None,
        table: str | None = None,
    ) -> dict:
        """Serving-legal period/trailing/forward windows over a declared `future_known` covariate."""
        return _retryable(
            lambda: tools.fit_future_covariate_window(
                ctx.deps.session, value=value, aggregates=aggregates, by=by, table=table
            ),
            ctx,
        )

    if workflow != "iid":
        agent.tool(fit_history)
        agent.tool(fit_stream_aggregate)
    if workflow == "forecast":
        agent.tool(fit_future_covariate_window)

    @agent.tool
    def finalize_run(ctx: RunContext[Deps]) -> dict:
        """Package the winning feature pipeline + refitted early-stopped LightGBM and report.

        First call may return a run inventory (including unmerged winning branches);
        call again to finalize.
        """
        inventory = finalize.run_inventory(ctx.deps.session)
        if inventory is not None:
            _emit_event(
                ctx, {"event": "tool", "tool": "finalize_run", "result": inventory}
            )
            return inventory
        return _retryable(lambda: finalize.finalize_run(ctx.deps.session), ctx)

    return agent


def run(
    session: RunSession,
    prompt: str,
    model: Any = None,
    *,
    verbose: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
):
    """Drive one feature-discovery agent run and save ``messages.json``."""
    from pydantic_ai import capture_run_messages
    from pydantic_ai.exceptions import UsageLimitExceeded
    from pydantic_ai.messages import ModelMessagesTypeAdapter
    from pydantic_ai.usage import UsageLimits

    resolved_model = resolve_model(model)
    agent = build_agent(resolved_model, workflow=getattr(session, "workflow", "general"))
    journal.mark_started(session.run_dir)

    started = time.monotonic()
    callback = on_event
    if callback is None and verbose:
        resolved_metric = None
        if hasattr(session, "resolved"):
            try:
                resolved_metric = session.resolved().metric
            except Exception:  # noqa: BLE001
                resolved_metric = None

        def _print_event(event: dict[str, Any]) -> None:
            line = format_progress_event(
                event, time.monotonic() - started, metric=resolved_metric
            )
            if line:
                print(line, flush=True)

        callback = _print_event

    with capture_run_messages() as messages:
        try:
            return agent.run_sync(
                prompt,
                deps=Deps(session=session, on_event=callback),
                usage_limits=UsageLimits(request_limit=REQUEST_LIMIT),
            )
        except UsageLimitExceeded:
            return None
        finally:
            with open(os.path.join(session.run_dir, "messages.json"), "wb") as handle:
                handle.write(ModelMessagesTypeAdapter.dump_json(messages, indent=2))
