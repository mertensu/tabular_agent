"""Post-run feature explainer: translates learned feature code & recipes into a focused Feature Breakdown.

Strictly evidence-bound and leakage-safe:
- Reads only sanitized artifacts (``pipeline.json``, ``run_journal.json``, ``api_plan.json``).
- Never reads raw rows, target values, or fitted encoder lookup tables.
- Uses one tool-free LLM call with a strict Pydantic output schema for the meaningful
  features (default: up to 15 features with >= 0.5% split gain), renders low-gain tail
  features deterministically, and caches ``feature_guide.json`` + ``feature_guide.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from ..features import Pipeline, load_bundle
from .feature_catalog import describe_feature_rows

DEFAULT_MAX_DETAILED = 15
DEFAULT_MIN_GAIN_SHARE = 0.005

_SYSTEM_PROMPT = """\
You are explaining the most important features of a tabular model to a domain practitioner
who wants to understand *what* each feature computes and *why* it helps predict the target.

Rules (strict):
1. Explain every feature listed in `features_to_explain` (and only those).
2. Ground every statement strictly in the provided JSON evidence packet:
   - `what_it_computes`: accurately translate the exact Python transform code or encoder
     recipe into plain, concrete language.
   - `why_it_helps`: give concise domain intuition for why this signal helps predict the
     target, phrased honestly as a predictive relationship / hypothesis (never causal proof).
   - `measured_evidence`: cite the exact recorded LightGBM split-gain share and/or step
     validation delta (`probe_vs_source_table`).
3. Keep each field concise (1-2 sentences). Do not invent facts or speculate about columns
   listed under `columns_not_available_at_predict_time`.
"""

_LABELS = {
    "en": {
        "title": "Feature Breakdown",
        "col_feature": "Feature",
        "col_kind": "Kind",
        "col_step": "Step",
        "col_gain": "Importance",
        "computes": "What it computes",
        "helps": "Why it helps",
        "evidence": "Measured evidence",
        "split_gain": "importance",
        "low_gain_heading": "Low-importance features (<0.5%)",
        "legend": (
            "> *Importance = share of total training-loss reduction (split gain) across "
            "LightGBM trees. Correlated features split this credit; this measures model "
            "usage, not causal effect.*"
        ),
    },
    "de": {
        "title": "Feature-Erklärung",
        "col_feature": "Feature",
        "col_kind": "Typ",
        "col_step": "Schritt",
        "col_gain": "Wichtigkeit",
        "computes": "Was es berechnet",
        "helps": "Warum es hilft",
        "evidence": "Gemessene Evidenz",
        "split_gain": "Wichtigkeit",
        "low_gain_heading": "Features mit geringer Wichtigkeit (<0,5 %)",
        "legend": (
            "> *Wichtigkeit = Anteil an der gesamten Trainingsfehler-Reduktion (Split-Gain) "
            "über alle LightGBM-Bäume. Korrelierte Features teilen sich den Anteil; misst "
            "Modellnutzung, keinen kausalen Effekt.*"
        ),
    },
}


class FeatureExplanation(BaseModel):
    """Plain-language explanation of one learned or key raw feature."""

    feature: str = Field(description="Exact feature column name.")
    kind: str = Field(
        description="Feature kind (e.g. row_transform, target, group_stats, history, input)."
    )
    step: str | None = Field(
        default=None, description="Table id or step that created the feature, if any."
    )
    gain_share: float | None = Field(
        default=None, description="Normalized LightGBM split-gain share (0.0 to 1.0)."
    )
    what_it_computes: str = Field(
        description="Concise plain-language explanation of what the code or recipe computes."
    )
    why_it_helps: str = Field(
        description="Concise domain intuition for why this helps predict the target (non-causal)."
    )
    measured_evidence: str = Field(
        description="Concrete measured split-gain share and/or step validation delta."
    )


class FeatureGuide(BaseModel):
    """Focused per-feature breakdown for a finalized run."""

    features: list[FeatureExplanation] = Field(
        description="Per-feature explanations sorted highest split gain first."
    )


@dataclass
class FeatureGuideResult:
    """Loaded or freshly generated feature breakdown for a run."""

    guide: FeatureGuide
    markdown: str
    markdown_path: Path
    json_path: Path
    language: str = "en"
    cached: bool = False

    def to_dataframe(self) -> pd.DataFrame:
        rows = [item.model_dump() for item in self.guide.features]
        columns = [
            "feature",
            "kind",
            "step",
            "gain_share",
            "what_it_computes",
            "why_it_helps",
            "measured_evidence",
        ]
        return pd.DataFrame(rows, columns=columns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            **self.guide.model_dump(),
        }


def _load_feature_gains(run_path: Path, run_journal: dict) -> dict[str, float]:
    ts = run_journal.get("terminal_selection") or {}
    stored = ts.get("feature_gains")
    if isinstance(stored, dict) and stored:
        return {str(k): float(v) for k, v in stored.items()}
    bundle_dir = run_path / "bundle"
    if (bundle_dir / "pipeline.json").exists():
        try:
            from ..search.ruler import extract_feature_gains

            bundle = load_bundle(str(bundle_dir))
            model = bundle.get("model") or (bundle.get("models") or [None])[0]
            names = bundle.get("feature_names") or []
            if model is not None and names:
                return extract_feature_gains(model, list(names))
        except Exception:  # noqa: BLE001
            pass
    return {}


def _step_lookup(run_journal: dict, winner_rel: str | None) -> tuple[list[dict], dict[str, str]]:
    """Build step-by-step attribution list and feature -> table_id map."""
    from ..search import journal

    tables_by_path = {t.get("path"): t for t in (run_journal.get("tables") or [])}
    steps: list[dict[str, Any]] = []
    col_to_step: dict[str, str] = {}
    if not winner_rel:
        return steps, col_to_step
    for item in reversed(journal.attribution(run_journal, winner_rel)):
        row = tables_by_path.get(item["table"]) or {}
        tid = row.get("id") or item["table"]
        added = list(item.get("added") or [])
        for c in added:
            col_to_step[c] = str(tid)
        step_info: dict[str, Any] = {
            "id": tid,
            "method": item["method"],
            "added_columns": added,
            "measured": bool(item.get("measured")),
            "probe_score": row.get("probe_score"),
            "probe_vs_source_table": row.get("probe_vs_source_table"),
        }
        if row.get("code"):
            step_info["code"] = row["code"]
        steps.append(step_info)
    return steps, col_to_step


def build_feature_evidence(
    run_dir: str | Path,
    *,
    max_features: int = DEFAULT_MAX_DETAILED,
    min_gain_share: float = DEFAULT_MIN_GAIN_SHARE,
) -> dict[str, Any]:
    """Assemble a strictly sanitized evidence packet (no raw rows or fitted lookups)."""
    from ..search import journal

    run_path = Path(run_dir).expanduser().resolve()
    j = journal.load(str(run_path))
    bundle_dir = run_path / "bundle"
    with open(bundle_dir / "pipeline.json", encoding="utf-8") as handle:
        manifest = json.load(handle)

    plan_path = bundle_dir / "api_plan.json"
    plan_meta: dict[str, Any] = {}
    if plan_path.exists():
        with open(plan_path, encoding="utf-8") as handle:
            plan_meta = json.load(handle)

    pipeline = Pipeline.from_dict(manifest["pipeline"])
    feature_names: list[str] = list(manifest.get("feature_names") or [])
    input_columns = list(plan_meta.get("serving_columns") or [])
    for join in plan_meta.get("joins") or []:
        input_columns.extend(join.get("columns") or [])

    catalog = describe_feature_rows(pipeline, feature_names, input_columns=input_columns)
    gains = _load_feature_gains(run_path, j)
    ts = j.get("terminal_selection") or {}
    steps, col_to_step = _step_lookup(j, ts.get("table"))

    all_features: list[dict[str, Any]] = []
    for row in catalog:
        entry = dict(row)
        gain = gains.get(entry["feature"])
        entry["gain_share"] = None if gain is None else round(float(gain), 4)
        entry["step_id"] = col_to_step.get(entry["feature"])
        all_features.append(entry)

    all_features.sort(
        key=lambda r: (
            -(r["gain_share"] if r["gain_share"] is not None else -1.0),
            r["kind"] == "input",
            r["feature"],
        )
    )

    has_gains = any(r["gain_share"] is not None for r in all_features)
    if has_gains:
        detailed = [
            r for r in all_features if (r["gain_share"] or 0.0) >= min_gain_share
        ][:max_features]
        # Always explain at least up to max_features engineered features if none clear threshold.
        if not detailed:
            detailed = [r for r in all_features if r["kind"] != "input"][:max_features] or all_features[:max_features]
    else:
        detailed = [r for r in all_features if r["kind"] != "input"][:max_features] or all_features[:max_features]

    detailed_names = {r["feature"] for r in detailed}
    low_gain_tail = [
        {
            "feature": r["feature"],
            "kind": r["kind"],
            "step": r["step_id"],
            "gain_share": r["gain_share"],
        }
        for r in all_features
        if r["feature"] not in detailed_names
    ]

    # Collect columns explicitly excluded from serving so the explainer never calls their drop a flaw.
    serving_set = set(plan_meta.get("serving_columns") or [])
    excluded_cols = sorted(
        c
        for c in (manifest.get("input_dtypes") or {})
        if serving_set and c not in serving_set and c != (j.get("task") or {}).get("target")
    )

    return {
        "task": j.get("task") or {},
        "domain_context": {
            "notes": plan_meta.get("notes"),
            "column_notes": plan_meta.get("column_notes"),
            **({"columns_not_available_at_predict_time": excluded_cols} if excluded_cols else {}),
        },
        "winning_steps": steps,
        "features_to_explain": detailed,
        "low_gain_features": low_gain_tail,
    }


def render_feature_guide_markdown(
    guide: FeatureGuide,
    evidence: dict[str, Any],
    *,
    language: str = "en",
) -> str:
    """Render a focused, deterministically sorted Feature Breakdown in Markdown."""
    labels = _LABELS.get(language.lower()[:2], _LABELS["en"])
    task = evidence.get("task") or {}
    target = task.get("target") or "target"
    metric = task.get("metric") or ""

    lines = [
        f"# {labels['title']} — `{target}`" + (f" ({metric})" if metric else ""),
        "",
        f"| {labels['col_feature']} | {labels['col_kind']} | {labels['col_step']} | {labels['col_gain']} |",
        "|---|---|---|---:|",
    ]
    for feat in guide.features:
        gain_s = "n/a" if feat.gain_share is None else f"{feat.gain_share * 100:.1f}%"
        step_s = feat.step or "—"
        lines.append(f"| `{feat.feature}` | `{feat.kind}` | `{step_s}` | {gain_s} |")

    lines += ["", labels["legend"]]

    for feat in guide.features:
        gain_s = (
            ""
            if feat.gain_share is None
            else f" — **{feat.gain_share * 100:.1f}% {labels['split_gain']}**"
        )
        lines += [
            "",
            f"### `{feat.feature}` (`{feat.kind}`{gain_s})",
            f"- **{labels['computes']}:** {feat.what_it_computes}",
            f"- **{labels['helps']}:** {feat.why_it_helps}",
            f"- **{labels['evidence']}:** {feat.measured_evidence}",
        ]

    tail = evidence.get("low_gain_features") or []
    if tail:
        lines += [
            "",
            f"## {labels['low_gain_heading']}",
            "",
            f"| {labels['col_feature']} | {labels['col_kind']} | {labels['col_step']} | {labels['col_gain']} |",
            "|---|---|---|---:|",
        ]
        for row in tail:
            gain_s = "n/a" if row["gain_share"] is None else f"{row['gain_share'] * 100:.2f}%"
            step_s = row.get("step") or "—"
            lines.append(f"| `{row['feature']}` | `{row['kind']}` | `{step_s}` | {gain_s} |")

    return "\n".join(lines) + "\n"


def explain_run_features(
    run_dir: str | Path,
    *,
    model: Any,
    language: str = "en",
    max_features: int = DEFAULT_MAX_DETAILED,
    force: bool = False,
) -> FeatureGuideResult:
    """Generate (or load cached) focused Feature Breakdown for a finalized run."""
    run_path = Path(run_dir).expanduser().resolve()
    json_path = run_path / "feature_guide.json"
    md_path = run_path / "feature_guide.md"

    if not force and json_path.exists() and md_path.exists():
        with open(json_path, encoding="utf-8") as handle:
            cached_data = json.load(handle)
        if cached_data.get("language", "en") == language:
            guide = FeatureGuide.model_validate({"features": cached_data.get("features", [])})
            return FeatureGuideResult(
                guide=guide,
                markdown=md_path.read_text(encoding="utf-8"),
                markdown_path=md_path,
                json_path=json_path,
                language=language,
                cached=True,
            )

    from pydantic_ai import Agent

    from ..search.agent import resolve_model

    resolved_model = resolve_model(model)
    evidence = build_feature_evidence(run_path, max_features=max_features)
    prompt_payload = {
        "task": evidence["task"],
        "domain_context": evidence["domain_context"],
        "winning_steps": evidence["winning_steps"],
        "features_to_explain": evidence["features_to_explain"],
    }
    lang_instruction = (
        f"Write all narrative fields in language={language!r} "
        "(keep exact feature names in backticks)."
    )
    prompt = (
        f"{lang_instruction}\n\n"
        "Explain each feature in `features_to_explain` using this sanitized run evidence:\n\n"
        f"```json\n{json.dumps(prompt_payload, indent=2, default=str)}\n```"
    )
    explainer = Agent(
        resolved_model,
        output_type=FeatureGuide,
        system_prompt=_SYSTEM_PROMPT,
        defer_model_check=True,
    )
    result = explainer.run_sync(prompt)
    guide = result.output

    # Backfill exact measured gain_share & step_id from evidence and sort deterministically.
    meta_by_name = {r["feature"]: r for r in evidence["features_to_explain"]}
    for feat in guide.features:
        meta = meta_by_name.get(feat.feature)
        if meta is not None:
            if meta.get("gain_share") is not None:
                feat.gain_share = meta["gain_share"]
            if not feat.step and meta.get("step_id"):
                feat.step = meta["step_id"]
    guide.features.sort(
        key=lambda f: (
            -(f.gain_share if f.gain_share is not None else -1.0),
            f.feature,
        )
    )

    markdown = render_feature_guide_markdown(guide, evidence, language=language)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "language": language,
                **guide.model_dump(),
                "low_gain_features": evidence["low_gain_features"],
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
        handle.write("\n")
    md_path.write_text(markdown, encoding="utf-8")

    return FeatureGuideResult(
        guide=guide,
        markdown=markdown,
        markdown_path=md_path,
        json_path=json_path,
        language=language,
        cached=False,
    )
