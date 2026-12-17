"""O(1) run-state brief rendered from run_journal.json for resumed runs."""

from ..metrics import greater_is_better
from . import journal, stop
from .session import RunSession

MAX_LISTED_TABLES = 3


def _fmt(x, places=4):
    return "unknown" if x is None else f"{x:.{places}f}"


def _never_scored(j: dict) -> list[str]:
    return [t["path"] for t in j.get("tables") or [] if t.get("probe_score") is None]


def render_brief(session: RunSession) -> str | None:
    """Current run position, or ``None`` on a fresh run."""
    j = journal.load(session.run_dir)
    task = j.get("task")
    lb = j.get("leaderboard") or []
    tables = j.get("tables") or []

    if not task or (not lb and not tables):
        return None

    metric = task.get("metric")
    direction = "higher is better" if greater_is_better(metric) else "lower is better"
    status = stop.evaluate(
        tables, metric, session.stop_policy, elapsed_minutes=journal.elapsed_minutes(session.run_dir)
    )

    lines = [
        "RUN STATE — rendered from the journal.",
        f"Task: {task.get('task_type')} on {task.get('target')!r}, metric {metric} ({direction}).",
    ]
    split = j.get("split") or {}
    if split:
        embargo_note = (
            f", embargo {split['embargo']:g} ({split.get('n_purged', 0)} rows purged)"
            if split.get("embargo")
            else ""
        )
        lines.append(
            f"Split: {split.get('n_work')} train rows, "
            f"{split.get('n_val')} held back for validation ({split.get('mode')}{embargo_note})."
        )
    lines.append(f"Done so far: {len(tables)} feature tables built.")

    winner = stop.best_probe_table(tables, metric)
    if winner:
        lines.append(
            f"Best table so far: {winner['path']} at score {_fmt(winner.get('probe_score'))}."
        )

    if status["should_stop"]:
        lines.append(f"The harness is stopping this run: {status['reason']}. Call finalize_run.")
    else:
        line = (
            f"Budget: {stop.budget_line(status)} "
            f"{status['since_improvement']} table(s) since the last real improvement"
        )
        if status["patience"] is not None:
            line += f" (ends at {status['patience']})"
        lines.append(line + ".")

    spec = session.spec
    if spec.notes or spec.column_notes:
        lines.append(
            "Dataset documentation (notes/column_notes) is available via `inspect_data`."
        )
    if session.streams:
        names = ", ".join(session.stream_names())
        lines.append(
            f"Streams declared: {names}. Aggregate them with `fit_stream_aggregate`."
        )
    if session.future_known:
        names = ", ".join(session.future_known)
        lines.append(
            f"Future-known covariates declared: {names}. Use `fit_future_covariate_window`."
        )

    idle = _never_scored(j)
    if idle:
        shown = ", ".join(idle[:MAX_LISTED_TABLES])
        more = len(idle) - MAX_LISTED_TABLES
        lines.append(
            f"Built but never scored: {shown}"
            + (f", and {more} more" if more > 0 else "")
            + "."
        )
    if j.get("stop", {}).get("finalized"):
        lines.append("This run is finalized.")
    lines.append("Query `explore_journal` to inspect tables built so far.")
    return "\n".join(lines)
