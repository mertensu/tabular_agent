"""Budget stopping policy and 0094 eligible-ancestor table selection."""

from dataclasses import dataclass

from ..metrics import greater_is_better


@dataclass(frozen=True)
class StopPolicy:
    """Knobs for bounding a search run."""

    patience: int | None = None
    min_gain_ratio: float = 0.25
    max_tables: int = 60
    max_minutes: float | None = 30.0
    max_refusals: int = 3


def _attempts(tables: list[dict]) -> list[dict]:
    """Tables the ruler scored."""
    return [t for t in tables if t.get("probe_score") is not None]


def _noise(row: dict) -> float:
    se = row.get("probe_se")
    return float(se) if se is not None else 0.0


def _since_improvement(rows: list[dict], higher_better: bool, min_gain_ratio: float) -> int:
    """How many scored tables have passed since one was a real improvement."""
    incumbent = None
    incumbent_noise = 0.0
    last_progress = -1
    for i, r in enumerate(rows):
        score = r["probe_score"]
        if incumbent is None:
            progress = True
        else:
            gain = (score - incumbent) if higher_better else (incumbent - score)
            progress = gain > min_gain_ratio * max(incumbent_noise, 1e-12)

        better = incumbent is None or (
            score > incumbent if higher_better else score < incumbent
        )
        if better:
            incumbent = score
            incumbent_noise = _noise(r)
        if progress:
            last_progress = i

    return len(rows) - 1 - last_progress if rows else 0


def _latest_gain_inside_one_se(rows: list[dict], higher_better: bool) -> dict | None:
    if len(rows) < 2:
        return None
    latest = rows[-1]
    se = latest.get("probe_se")
    if se is None or latest.get("probe_score") is None:
        return None
    earlier = [r["probe_score"] for r in rows[:-1] if r.get("probe_score") is not None]
    if not earlier:
        return None
    incumbent = max(earlier) if higher_better else min(earlier)
    score = latest["probe_score"]
    gain = (score - incumbent) if higher_better else (incumbent - score)
    if gain <= 0 or gain > se:
        return None
    return {"id": latest.get("id"), "gain": float(gain), "probe_se": float(se)}


def best_probe_table(tables: list[dict], metric: str) -> dict | None:
    """Ungated argmax by search ruler score (for search guidance)."""
    rows = _attempts(tables)
    if not rows:
        return None
    higher = greater_is_better(metric)
    return max(rows, key=lambda r: r["probe_score"] if higher else -r["probe_score"])


def _clears_bar(interval: dict | None) -> bool:
    """Whether a paired difference clears its noise bar (0090)."""
    interval = interval or {}
    gain = interval.get("gain")
    if interval.get("mode") == "paired_bootstrap":
        spread = interval.get("paired_se")
    else:
        spread = interval.get("block_sd")
    if gain is None or spread is None:
        return False
    return float(spread) > 0.0 and float(gain) > float(spread)


def _has_demonstrated_gain(row: dict) -> bool:
    """Whether ``row`` beat its nearest eligible ancestor beyond noise (0094)."""
    interval = row.get("probe_vs_eligible_ancestor_interval")
    if interval is None:
        interval = row.get("probe_vs_source_interval")
    return _clears_bar(interval)


def eligible_ancestor(tables: list[dict], source: str | None) -> str | None:
    """Nearest ancestor along ``source``'s lineage that is itself eligible to ship (0094)."""
    rows = {t.get("path"): t for t in tables}
    node, seen = source, set()
    while node in rows and node not in seen:
        seen.add(node)
        if _has_demonstrated_gain(rows[node]):
            return node
        node = rows[node].get("source_table")
    return source


def best_table(tables: list[dict], metric: str) -> dict | None:
    """Terminal table: best ruler score among eligible tables (0094)."""
    rows = [row for row in _attempts(tables) if _has_demonstrated_gain(row)]
    if not rows:
        return None
    higher = greater_is_better(metric)
    return max(rows, key=lambda r: r["probe_score"] if higher else -r["probe_score"])


def evaluate(
    tables: list[dict],
    metric: str,
    policy: StopPolicy,
    elapsed_minutes: float | None = None,
) -> dict:
    """Pure function evaluating budget and progress from the journal's table list."""
    rows = _attempts(tables)
    since_improvement = _since_improvement(
        rows, greater_is_better(metric), policy.min_gain_ratio
    )
    # Intermediate tables whose numeric model input did not change (e.g. string helper keys)
    # do not charge the search budget.
    n_tables = sum(1 for t in tables if not t.get("unchanged_features"))
    inside_noise = _latest_gain_inside_one_se(rows, greater_is_better(metric))

    stalled = (
        policy.patience is not None and bool(rows) and since_improvement >= policy.patience
    )
    exhausted = n_tables >= policy.max_tables
    minutes_remaining = None
    if policy.max_minutes is not None and elapsed_minutes is not None:
        minutes_remaining = max(policy.max_minutes - elapsed_minutes, 0.0)
    out_of_time = minutes_remaining == 0.0

    if exhausted:
        reason = f"this run has used its budget of {policy.max_tables} tables"
    elif out_of_time:
        reason = f"this run has used its budget of {policy.max_minutes:g} minutes"
    elif stalled:
        reason = (
            f"the last {since_improvement} tables produced no real improvement "
            f"(each gain was under {policy.min_gain_ratio:g}x the best table's "
            "standard error, i.e. inside the noise)"
        )
    else:
        reason = None

    return {
        "should_stop": stalled or exhausted or out_of_time,
        "reason": reason,
        "n_tables": n_tables,
        "since_improvement": since_improvement,
        "patience": policy.patience,
        "tables_remaining": max(policy.max_tables - n_tables, 0),
        "minutes_remaining": None if minutes_remaining is None else round(minutes_remaining, 1),
        "latest_gain_inside_one_se": inside_noise,
    }


def budget_line(status: dict) -> str:
    line = f"{status['n_tables']} tables built, {status['tables_remaining']} left"
    if status.get("minutes_remaining") is not None:
        line += f", {status['minutes_remaining']:.0f} minutes left"
    return line + "."


def advisory(status: dict) -> str:
    if status["should_stop"]:
        return f"The harness is stopping this run: {status['reason']}. Call finalize_run."

    if status["since_improvement"] == 0:
        note = "That is the best table so far."
    else:
        note = f"{status['since_improvement']} table(s) since the last real improvement."

    line = f"{note} {budget_line(status)}"
    if status["patience"] is not None:
        line += f" The run ends after {status['patience']} in a row without an improvement."

    noise = status.get("latest_gain_inside_one_se")
    if noise:
        line += (
            f" Note that this beat the previous best by {noise['gain']:.4f}, which is "
            f"inside one standard error of the score ({noise['probe_se']:.4f}) — a gain "
            "that size is as likely to be the split as the columns."
        )
    return line
