"""run_journal.json — durable, lock-serialized run state."""

import contextlib
import fcntl
import functools
import json
import os
import tempfile
import time

from ..metrics import greater_is_better

SCHEMA_VERSION = 2


def journal_path(run_dir: str) -> str:
    return os.path.join(run_dir, "run_journal.json")


@contextlib.contextmanager
def _write_lock(run_dir: str):
    """Serialize one journal read-modify-write across threads and processes."""
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, ".run-journal.lock")
    with open(path, "a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _serialized_mutation(func):
    @functools.wraps(func)
    def wrapped(run_dir: str, *args, **kwargs):
        with _write_lock(run_dir):
            return func(run_dir, *args, **kwargs)

    return wrapped


def load(run_dir: str) -> dict:
    path = journal_path(run_dir)
    if not os.path.exists(path):
        return {
            "schema_version": SCHEMA_VERSION,
            "task": None,
            "baseline": None,
            "best": None,
            "tables": [],
            "leaderboard": [],
            "log": [],
            "stop": {"refusals": 0, "finalized": False},
        }
    with open(path) as f:
        return json.load(f)


def _save_unlocked(run_dir: str, journal: dict) -> str:
    path = journal_path(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".run-journal.", suffix=".tmp", dir=run_dir, text=True)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(journal, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def save(run_dir: str, journal: dict) -> str:
    with _write_lock(run_dir):
        return _save_unlocked(run_dir, journal)


@_serialized_mutation
def set_task(
    run_dir: str,
    *,
    target: str,
    task_type: str,
    metric: str,
    objective: str | None = None,
) -> dict:
    journal = load(run_dir)
    journal["task"] = {"target": target, "task_type": task_type, "metric": metric}
    if objective is not None:
        journal["task"]["objective"] = objective
    _save_unlocked(run_dir, journal)
    return journal


@_serialized_mutation
def set_split(run_dir: str, record: dict) -> dict:
    journal = load(run_dir)
    if journal.get("split") is None:
        journal["split"] = record
        _save_unlocked(run_dir, journal)
    return journal


@_serialized_mutation
def set_streams(run_dir: str, record: dict) -> dict:
    journal = load(run_dir)
    if record and journal.get("streams") is None:
        journal["streams"] = record
        _save_unlocked(run_dir, journal)
    return journal


@_serialized_mutation
def set_work_probe(run_dir: str, scored: dict) -> dict:
    journal = load(run_dir)
    if journal.get("work_probe") is None:
        journal["work_probe"] = scored
        _save_unlocked(run_dir, journal)
    return journal


@_serialized_mutation
def set_holdout(run_dir: str, record: dict) -> dict:
    """Write-once sealed holdout verdict."""
    journal = load(run_dir)
    if journal.get("holdout") is None:
        journal["holdout"] = record
        _save_unlocked(run_dir, journal)
    return journal


def next_table_id(run_dir: str) -> str:
    """Atomically claim the next free table id via exclusive create."""
    tables_dir = os.path.join(run_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    n = len(load(run_dir).get("tables", [])) + 1
    while True:
        try:
            fd = os.open(
                os.path.join(tables_dir, f"t{n}.parquet"),
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            )
        except FileExistsError:
            n += 1
            continue
        os.close(fd)
        return f"t{n}"


@_serialized_mutation
def append_table(run_dir: str, row: dict) -> dict:
    journal = load(run_dir)
    journal.setdefault("tables", []).append(row)
    _save_unlocked(run_dir, journal)
    return journal


@_serialized_mutation
def update_table(run_dir: str, path: str, fields: dict) -> dict:
    journal = load(run_dir)
    for row in journal.get("tables") or []:
        if row.get("path") == path:
            row.update(fields)
            _save_unlocked(run_dir, journal)
            break
    return journal


def next_experiment_id(run_dir: str) -> str:
    experiments_dir = os.path.join(run_dir, "experiments")
    os.makedirs(experiments_dir, exist_ok=True)
    n = len(load(run_dir)["leaderboard"]) + 1
    while True:
        try:
            os.mkdir(os.path.join(experiments_dir, f"e{n}"))
        except FileExistsError:
            n += 1
            continue
        return f"e{n}"


def _derive_leaderboard_pointers(run_journal: dict) -> None:
    metric = (run_journal.get("task") or {}).get("metric") or next(
        (row.get("metric") for row in run_journal["leaderboard"] if row.get("metric")),
        None,
    )
    if metric is None:
        return
    scored = [r for r in run_journal["leaderboard"] if r.get("val_score") is not None]
    baselines = [r for r in scored if r.get("model_type") == "baseline"]
    candidates = [r for r in scored if r.get("model_type") != "baseline"]
    pick = max if greater_is_better(metric) else min
    if baselines:
        baseline = pick(baselines, key=lambda r: r["val_score"])
        run_journal["baseline"] = {
            "experiment_id": baseline["id"],
            "val_score": baseline["val_score"],
            "cv_score": baseline.get("cv_score"),
        }
    pool = candidates or baselines
    if pool:
        top = pick(pool, key=lambda r: r["val_score"])
        run_journal["best"] = {
            "experiment_id": top["id"],
            "val_score": top["val_score"],
            "cv_score": top.get("cv_score"),
            "artifact_path": top["artifact_path"],
        }


@_serialized_mutation
def append_experiments(run_dir: str, rows: list[dict]) -> dict:
    run_journal = load(run_dir)
    run_journal["leaderboard"].extend(rows)
    _derive_leaderboard_pointers(run_journal)
    _save_unlocked(run_dir, run_journal)
    return run_journal


def append_experiment(run_dir: str, row: dict) -> dict:
    return append_experiments(run_dir, [row])


def ancestry(journal: dict, table_path: str) -> list[str]:
    """``table_path`` and every derived table behind it, newest first."""
    sources = {t["path"]: t.get("source_table") for t in journal.get("tables") or []}
    chain = []
    seen = set()
    current = table_path
    while current in sources and current not in seen:
        seen.add(current)
        chain.append(current)
        current = sources[current]
    return chain


def attribution(journal: dict, table_path: str) -> list[dict]:
    """Which links in a table's history were measured by the ruler."""
    by_path = {t["path"]: t for t in journal.get("tables") or []}
    out = []
    for path in ancestry(journal, table_path):
        table = by_path.get(path, {})
        score = table.get("probe_score")
        out.append(
            {
                "table": path,
                "added": table.get("new_columns") or [],
                "method": table.get("method"),
                "n_experiments": 1 if score is not None else 0,
                "best_score": score,
                "measured": score is not None,
            }
        )
    return out


def columns_by_table(journal: dict, table_path: str) -> list[dict]:
    """Columns of ``table_path`` grouped by which table in its history added them (oldest first)."""
    by_path = {t["path"]: t for t in journal.get("tables") or []}
    out = []
    for path in reversed(ancestry(journal, table_path)):
        row = by_path.get(path, {})
        out.append(
            {
                "table": path,
                "method": row.get("method"),
                "columns": list(row.get("new_columns") or []),
            }
        )
    return out


def stop_state(run_dir: str) -> dict:
    return load(run_dir).get("stop") or {"refusals": 0, "finalized": False}


@_serialized_mutation
def record_refusal(run_dir: str) -> int:
    journal = load(run_dir)
    state = journal.get("stop") or {"refusals": 0, "finalized": False}
    state["refusals"] = state.get("refusals", 0) + 1
    journal["stop"] = state
    _save_unlocked(run_dir, journal)
    return state["refusals"]


@_serialized_mutation
def mark_inventory_shown(run_dir: str) -> None:
    journal = load(run_dir)
    state = journal.get("stop") or {"refusals": 0, "finalized": False}
    state["inventory_shown"] = {"tables": len(journal.get("tables") or [])}
    journal["stop"] = state
    _save_unlocked(run_dir, journal)


@_serialized_mutation
def mark_started(run_dir: str) -> None:
    journal = load(run_dir)
    if journal.get("started_at") is None:
        journal["started_at"] = time.time()
        _save_unlocked(run_dir, journal)


def elapsed_minutes(run_dir: str) -> float | None:
    started = load(run_dir).get("started_at")
    return None if started is None else (time.time() - started) / 60.0


@_serialized_mutation
def mark_finalized(run_dir: str) -> dict:
    journal = load(run_dir)
    state = journal.get("stop") or {"refusals": 0, "finalized": False}
    state["finalized"] = True
    state["tables_at_finalize"] = len(journal.get("tables") or [])
    journal["stop"] = state
    _save_unlocked(run_dir, journal)
    return journal


MAX_REJECTION_CHARS = 2000


@_serialized_mutation
def record_rejection(run_dir: str, entry: dict) -> dict:
    journal = load(run_dir)
    entry = dict(entry)
    entry["message"] = str(entry.get("message", ""))[:MAX_REJECTION_CHARS]
    journal.setdefault("rejections", []).append(entry)
    _save_unlocked(run_dir, journal)
    return journal


@_serialized_mutation
def record_terminal_selection(run_dir: str, entry: dict) -> dict:
    journal = load(run_dir)
    journal["terminal_selection"] = entry
    _save_unlocked(run_dir, journal)
    return journal


@_serialized_mutation
def append_note(run_dir: str, note: dict) -> dict:
    journal = load(run_dir)
    journal["log"].append(note)
    _save_unlocked(run_dir, journal)
    return journal
