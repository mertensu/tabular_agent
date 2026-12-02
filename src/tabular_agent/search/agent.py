"""PydanticAI feature-discovery loop (single unified profile)."""

from dataclasses import dataclass
import os

from . import diagnostics, finalize, journal, tools
from .brief import render_brief
from .instructions import FORECAST_SYSTEM_PROMPT, SYSTEM_PROMPT
from .session import RunSession

DEFAULT_MODEL = "anthropic:claude-opus-5"
REQUESTY_BASE_URL = "https://router.requesty.ai/v1"
DEFAULT_KEY_PATH = "config.env"
DEFAULT_GATEWAY_MODEL = "tensorx/deepseek-v4-flash"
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


@dataclass
class Deps:
    session: RunSession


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


def _retryable(call, ctx=None):
    from pydantic_ai import ModelRetry

    from ..sandbox import SandboxError

    try:
        return call()
    except (ValueError, FileNotFoundError, SandboxError) as e:
        _record_rejection(ctx, e)
        if ctx is not None and ctx.max_retries and ctx.retry >= ctx.max_retries:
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


def build_agent(model=DEFAULT_MODEL, *, workflow: str = "general"):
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

    from pydantic_ai import Agent, RunContext

    agent = Agent(
        model,
        deps_type=Deps,
        system_prompt=SYSTEM_PROMPT,
        defer_model_check=True,
        retries=TOOL_RETRIES,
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
        table: str | None = None,
    ) -> dict:
        """Out-of-fold per-group statistic(s) of a non-target column.

        Pass `stats=['mean', 'std', 'count']` to compute several stats in one step.
        `value` need not exist at predict time; `by` columns must.
        """
        return _retryable(
            lambda: tools.fit_group_stats(
                ctx.deps.session, by=by, value=value, stat=stat, stats=stats, table=table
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
            return inventory
        return _retryable(lambda: finalize.finalize_run(ctx.deps.session), ctx)

    return agent


def run(session: RunSession, prompt: str, model=DEFAULT_MODEL):
    """Drive one feature-discovery agent run and save ``messages.json``."""
    from pydantic_ai import capture_run_messages
    from pydantic_ai.exceptions import UsageLimitExceeded
    from pydantic_ai.messages import ModelMessagesTypeAdapter
    from pydantic_ai.usage import UsageLimits

    agent = build_agent(model, workflow=getattr(session, "workflow", "general"))
    journal.mark_started(session.run_dir)
    with capture_run_messages() as messages:
        try:
            return agent.run_sync(
                prompt,
                deps=Deps(session=session),
                usage_limits=UsageLimits(request_limit=REQUEST_LIMIT),
            )
        except UsageLimitExceeded:
            return None
        finally:
            with open(os.path.join(session.run_dir, "messages.json"), "wb") as handle:
                handle.write(ModelMessagesTypeAdapter.dump_json(messages, indent=2))
