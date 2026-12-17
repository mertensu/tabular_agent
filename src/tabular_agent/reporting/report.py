"""Human-readable Markdown and sanitized JSON run reports."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from ..metrics import greater_is_better

SCHEMA_VERSION = 2


def _beats_baseline(metric: str, selection_score: float, baseline_score: float) -> bool:
    if greater_is_better(metric):
        return selection_score >= baseline_score
    return selection_score <= baseline_score


def _gain(score: float, reference: float, metric: str) -> float:
    return score - reference if greater_is_better(metric) else reference - score


def accuracy_interval(score: float, n_rows: int) -> tuple[float, float]:
    """Wilson 95% interval for an accuracy, bounded to [0, 1]."""
    z = 1.96
    if n_rows <= 0:
        raise ValueError("accuracy interval requires at least one row")
    p = float(score)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"accuracy must lie in [0, 1], got {score}")
    denominator = 1 + z * z / n_rows
    center = (p + z * z / (2 * n_rows)) / denominator
    half = z * np.sqrt(p * (1 - p) / n_rows + z * z / (4 * n_rows**2)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def target_composition(split: dict) -> str | None:
    parts = split.get("target_composition") or {}
    if not parts:
        return None

    def one(rows: list[dict]) -> str:
        shown = rows[:8]
        text = ", ".join(f"{row['label']}: {row['share']:.1%}" for row in shown)
        return text + (f", +{len(rows) - len(shown)} more" if len(rows) > len(shown) else "")

    return "; ".join(f"{name} [{one(rows)}]" for name, rows in parts.items())


def selected_holdout(holdout: dict | None) -> dict | None:
    for entry in (holdout or {}).get("scores") or []:
        if entry.get("selected") and entry.get("holdout_score") is not None:
            return entry
    return None


def work_fit_holdout(holdout: dict | None) -> dict | None:
    for entry in (holdout or {}).get("scores") or []:
        if entry.get("shipped") and entry.get("holdout_score") is not None:
            return entry
    return selected_holdout(holdout)


def shipped_holdout(holdout: dict | None) -> dict | None:
    refit = (holdout or {}).get("shipped_refit") or {}
    if refit.get("holdout_score") is not None:
        return refit
    return work_fit_holdout(holdout)


def _holdout_section(holdout: dict, split: dict | None, metric: str) -> list[str]:
    scores = holdout.get("scores") or []
    selected = selected_holdout(holdout)
    shipped = work_fit_holdout(holdout)
    refit = holdout.get("shipped_refit") or {}
    lines = ["", "## Holdout check", ""]
    if selected is not None and selected.get("optimism") is not None:
        gap = selected["optimism"]
        reading = (
            "validation overstated this model by that much"
            if gap > 0
            else "holdout scored it *better* than validation did"
        )
        lines += [
            f"On validation the chosen table scored **{selected['val_score']:.4f}**, "
            f"and **{selected['holdout_score']:.4f}** on {holdout.get('n_rows')} sealed "
            f"holdout rows — a gap of **{gap:+.4f}** ({reading}).",
            "",
        ]
    if refit.get("holdout_score") is not None and shipped is not None:
        delta = refit.get("vs_work_fit")
        lines += [
            f"**Shipped refit (train + val, {refit.get('n_rows_fitted')} rows):** "
            f"**{refit['holdout_score']:.4f}** on holdout"
            + ("" if delta is None else f" (**{delta:+.4f}** vs train-only fit)")
            + ".",
            "",
        ]
    elif refit.get("refit_unavailable"):
        lines += [
            f"**Refit before shipping failed** ({refit['refit_unavailable']}); "
            "the train-only fit shipped instead.",
            "",
        ]
    lines += [
        "| model | fit | validation | holdout | optimism |",
        "|---|---|---|---|---|",
    ]
    refitted = refit.get("holdout_score") is not None
    for e in scores:
        mark = " (train only)" if refitted else " (shipped)"
        val = "n/a" if e.get("val_score") is None else f"{e['val_score']:.4f}"
        if e.get("holdout_score") is None:
            sealed, gap_s = f"not scored: {e.get('holdout_unavailable')}", ""
        else:
            sealed = f"{e['holdout_score']:.4f}"
            gap_s = "" if e.get("optimism") is None else f"{e['optimism']:+.4f}"
        lines.append(
            f"| `{e.get('model_type')}`{mark} | `{e['experiment_id']}` | {val} | {sealed} | {gap_s} |"
        )
    if refitted:
        lines.append(
            f"| `{refit.get('model_type')}` (shipped, refit) | `{refit['experiment_id']}` "
            f"| n/a | {refit['holdout_score']:.4f} | |"
        )
    lines += [
        "",
        "> **Holdout rows ranked nothing.** Every table and feature choice was fixed "
        "on validation before holdout was scored once.",
    ]
    if split and split.get("holdout_is_thin"):
        lines += [
            "",
            f"> **WARNING:** {split['n_holdout']} holdout rows is thin; treat the gap cautiously.",
        ]
    if split and split.get("split_on"):
        lines += [
            "",
            f"> **Ordered split (`{split['split_on']}`):** holdout is a later period than "
            "validation, so the gap mixes selection optimism with temporal drift.",
        ]
    return lines


def build_report(
    *,
    task_type: str,
    metric: str,
    selection_score: float,
    baseline_score: float,
    feature_names: list[str],
    model_type: str = "lgbm",
    model_rounds: int | None = None,
    selected_table: str | None = None,
    split: dict | None = None,
    attribution: list[dict] | None = None,
    val_se: float | None = None,
    holdout: dict | None = None,
    fitted_on: dict | None = None,
) -> str:
    """Build a concise, honest Markdown run report."""
    headline = f"{selection_score:.4f}"
    if val_se is not None:
        headline += f" (+/- {val_se:.4f})"
    if metric == "accuracy" and split and split.get("n_val") and not split.get("split_on"):
        low, high = accuracy_interval(selection_score, split["n_val"])
        headline += f"; 95% interval {low:.3f}-{high:.3f}"

    model_label = model_type if model_rounds is None else f"{model_type} ({model_rounds} rounds, early-stopped)"
    lines = [
        "# Run Report",
        "",
        f"- **Task type:** {task_type}",
        f"- **Selection metric:** {metric}",
        f"- **Validation score:** {headline}",
    ]
    if task_type == "binary":
        lines.insert(
            3, "- **Prediction output:** positive-class probability; accuracy uses a 0.5 threshold"
        )
    shipped = shipped_holdout(holdout)
    if shipped is not None:
        sealed = f"{shipped['holdout_score']:.4f}"
        if shipped.get("holdout_se") is not None:
            sealed += f" (+/- {shipped['holdout_se']:.4f})"
        if metric == "accuracy" and split and split.get("n_holdout") and not split.get("split_on"):
            low, high = accuracy_interval(shipped["holdout_score"], split["n_holdout"])
            sealed += f"; 95% interval {low:.3f}-{high:.3f}"
        lines.append(f"- **Holdout score (scored once):** {sealed}")
    lines += [
        f"- **Baseline score (trivial model):** {baseline_score:.4f}",
        f"- **Model:** {model_label}",
    ]
    if selected_table:
        lines.append(f"- **Selected table:** `{selected_table}`")
    if fitted_on:
        if fitted_on.get("fitted_on") == "work+validation":
            lines.append(
                f"- **Shipped pipeline & model fitted on:** train + val ({fitted_on.get('n_rows')} rows)"
            )
        else:
            reason = fitted_on.get("refit_unavailable")
            suffix = f" (refit failed: {reason})" if reason else ""
            lines.append(f"- **Shipped pipeline & model fitted on:** train only{suffix}")
    lines.append(f"- **Features ({len(feature_names)}):** {', '.join(feature_names)}")

    if split:
        if split.get("workflow") == "forecast":
            where = (
                f"forecast ordered by `{split['split_on']}`, "
                f"horizon {split.get('forecast_horizon')}"
            )
            if split.get("embargo"):
                where += f", embargo {split['embargo']:g}"
        else:
            where = (
                f"ordered by `{split['split_on']}`"
                if split.get("split_on")
                else "random, stratified" if split.get("stratified") else "random"
            )
            if split.get("embargo"):
                where += f", embargo {split['embargo']:g}"
        sealed_rows = f" / {split['n_holdout']} holdout" if split.get("n_holdout") else ""
        purged_rows = f" ({split['n_purged']} purged)" if split.get("n_purged") else ""
        lines.append(
            f"- **Split:** {split['n_work']} train / {split['n_val']} val{sealed_rows}{purged_rows} ({where})"
        )
        composition = target_composition(split)
        if composition:
            lines.append(f"- **Target composition:** {composition}")
        lines += [
            "",
            "> **Validation rows ranked the search.** Treat the validation score as a "
            f"search score over {split['n_val']} rows, not an independent generalization estimate.",
        ]
        if split.get("val_is_thin"):
            lines += [
                "",
                f"> **WARNING:** {split['n_val']} validation rows is thin; small differences "
                "between candidate tables are largely noise.",
            ]
    if not _beats_baseline(metric, selection_score, baseline_score):
        lines += [
            "",
            "> **WARNING:** the model does not beat the trivial baseline. "
            "Suspect a bug, leakage, or an unlearnable target.",
        ]
    if holdout:
        lines += _holdout_section(holdout, split, metric)
    if attribution:
        lines += ["", "## How the winning feature set was built", ""]
        unmeasured = [step["table"] for step in attribution if not step["measured"]]
        for step in reversed(attribution):
            added = ", ".join(step["added"]) or "(no new columns)"
            if step["measured"]:
                scored = f"ruler {step['best_score']:.4f}"
            else:
                scored = "**unmeasured**"
            lines.append(f"- `{step['table']}` — {step['method']}: {added} — {scored}")
        if unmeasured:
            lines += [
                "",
                f"> **Attribution gap:** {len(unmeasured)} step(s) in the winning chain "
                f"were not scored ({', '.join(unmeasured)}).",
            ]
    return "\n".join(lines)


def build_report_data(
    *,
    task_type: str,
    metric: str,
    selection_score: float,
    baseline_score: float,
    feature_names: list[str],
    model_type: str = "lgbm",
    model_rounds: int | None = None,
    selected_table: str | None = None,
    split: dict | None = None,
    holdout: dict | None = None,
    val_se: float | None = None,
    attribution: list[dict] | None = None,
    feature_catalog: list[dict] | None = None,
    serving_contract: dict | None = None,
    fitted_on: dict | None = None,
) -> dict[str, Any]:
    """Build sanitized machine-readable JSON report facts."""
    scores = []
    for row in (holdout or {}).get("scores") or []:
        scores.append({
            key: row.get(key)
            for key in (
                "experiment_id",
                "model_type",
                "selected",
                "shipped",
                "val_score",
                "holdout_score",
                "optimism",
            )
        })
    refit = (holdout or {}).get("shipped_refit") or {}
    if refit.get("holdout_score") is not None:
        for row in scores:
            if row.get("shipped"):
                row["shipped"], row["shipped_config"] = False, True
        scores.append({
            "experiment_id": refit.get("experiment_id"),
            "model_type": refit.get("model_type"),
            "selected": False,
            "shipped": True,
            "refit": True,
            "val_score": None,
            "holdout_score": refit["holdout_score"],
            "optimism": None,
        })
    shipped = shipped_holdout(holdout)
    test_score = None if shipped is None else shipped.get("holdout_score")
    gain = _gain(selection_score, baseline_score, metric)
    warnings = []
    if gain < 0:
        warnings.append({
            "level": "danger",
            "title": "Baseline not beaten",
            "message": "The shipped result did not beat the trivial baseline on validation.",
        })
    if split and split.get("val_is_thin"):
        warnings.append({
            "level": "warning",
            "title": "Thin validation set",
            "message": f"Only {split.get('n_val')} rows ranked the candidate tables.",
        })
    if split and split.get("holdout_is_thin"):
        warnings.append({
            "level": "warning",
            "title": "Thin holdout set",
            "message": f"Only {split.get('n_holdout')} rows form the independent check.",
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "summary": {
            "task_type": task_type,
            "metric": metric,
            "direction": "higher" if greater_is_better(metric) else "lower",
            "validation_score": selection_score,
            "validation_se": val_se,
            "holdout_score": test_score,
            "baseline_score": baseline_score,
            "gain_vs_baseline": gain,
            "beats_baseline": gain >= 0,
        },
        "split": split or {},
        "shipped": {
            "model_type": model_type,
            "rounds": model_rounds,
            "selected_table": selected_table,
            "fitted_on": fitted_on,
        },
        "models": scores,
        "features": {
            "names": list(feature_names),
            "catalog": list(feature_catalog or []),
            "steps": list(reversed(attribution or [])),
        },
        "serving_contract": serving_contract or {},
        "warnings": warnings,
    }


def _atomic_text(path: str, text: str) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_report(run_ctx, text: str) -> str:
    path = run_ctx.path("run_report.md")
    _atomic_text(path, text)
    return path


def write_reports(run_ctx, markdown: str, data: dict[str, Any]) -> dict[str, str]:
    """Atomically write ``run_report.md`` and ``run_report.json``."""
    paths = {
        "markdown": run_ctx.path("run_report.md"),
        "json": run_ctx.path("run_report.json"),
    }
    _atomic_text(paths["markdown"], markdown)
    _atomic_text(paths["json"], json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return paths


def add_report_warning(run_dir: str, level: str, title: str, message: str) -> None:
    """Append one warning to both ``run_report.json`` and ``run_report.md``."""
    json_path = os.path.join(run_dir, "run_report.json")
    if os.path.exists(json_path):
        with open(json_path, encoding="utf-8") as handle:
            data = json.load(handle)
        data.setdefault("warnings", []).append(
            {"level": level, "title": title, "message": message}
        )
        _atomic_text(json_path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    md_path = os.path.join(run_dir, "run_report.md")
    if os.path.exists(md_path):
        with open(md_path, encoding="utf-8") as handle:
            text = handle.read()
        _atomic_text(md_path, text.rstrip("\n") + f"\n\n> **{title}.** {message}\n")


def update_report_contract(run_dir: str, plan: dict) -> None:
    """Enrich ``run_report.json`` with the confirmed serving contract."""
    json_path = os.path.join(run_dir, "run_report.json")
    if not os.path.exists(json_path):
        return
    with open(json_path, encoding="utf-8") as handle:
        data = json.load(handle)
    existing = data.get("serving_contract") or {}
    data["serving_contract"] = {
        "target": plan.get("target") or existing.get("target"),
        "serving_columns": list(plan.get("serving_columns") or []),
        "identifier_columns": list(plan.get("identifier_columns") or []),
        "joins": [
            str(item.get("right_table"))
            for item in (plan.get("joins") or [])
            if item.get("right_table")
        ],
        "required_streams": list(existing.get("required_streams") or []),
    }
    _atomic_text(json_path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
