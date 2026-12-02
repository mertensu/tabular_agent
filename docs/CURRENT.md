# Current state

One page only. Historical reasoning lives in `docs/decisions/`; completed
experiments live in `research/archive/`.

## Product today (v0.2 streamlined architecture)

`tabular_agent` is a **leakage-safe feature discovery agent** built on PydanticAI
and LightGBM. It splits input data before any tool runs, discovers replayable
features through a single unified tool surface, scores each table with one fast
early-stopped LightGBM ruler, and outputs a first-class model-agnostic
`FeaturePipeline` (`run.features`) plus a ready-to-serve LightGBM `Bundle`
(`run.bundle`) and Markdown/JSON reports (`run_report.md`, `run_report.json`).

Core guarantees:

- validation and holdout rows are inaccessible to all agent tools
- free-form feature transforms never receive the target
- batch-dependent transforms are refused
- fitted encoders (target, frequency, ordinal, native categorical, group stats,
  history, streams, future windows) cross-fit out-of-fold and serialize serving state
- unavailable serving columns cannot enter a shipped pipeline or model
- every table carries replayable lineage; the raw work table remains eligible

## Three-layer architecture

- `src/tabular_agent/features/` — composable, leakage-safe feature primitives
  (`encodings.py` with native composite keys, `group_stats.py` with batched `stats`,
  `history.py`, `streams.py`, `future_window.py`, `transform.py`, `rows.py`,
  `pipeline.py`, `refit.py`)
- `src/tabular_agent/search/` — single unified runtime profile (`agent.py`,
  `instructions.py`, `session.py`, `tools.py`, `diagnostics.py`, `ruler.py`,
  `finalize.py`, `journal.py`, `stop.py`, `brief.py`)
- `src/tabular_agent/reporting/` — feature catalog + Markdown/JSON reports only
  (`feature_catalog.py`, `report.py`)
- `src/tabular_agent/api.py` — public facade (`Agent`, `ForecastingAgent`,
  `DataPlan`, `FeaturePipeline`, `Bundle`, `Run`)

## Key design choices

1. **One unified profile, LightGBM only**: No `minimal` vs `full` split, no
   XGBoost/CatBoost/ElasticNet blends, no HTML dashboard, no capability-review
   or per-prediction SHAP subsystems. `Agent` (11 tools) and `ForecastingAgent`
   (14 tools) differ only by the temporal contract (`split_on`, `forecast_horizon`,
   temporal tools).
2. **One fast early-stopped search ruler, no all-tables finalize refit**:
   Every candidate table is scored once during search by `fit_search_ruler`
   (`lr=0.08`, `patience=50`, `max_rounds=1500`, single 85/15 inner-split fit),
   skipping unchanged model-visible feature matrices. Finalize picks the winning
   table directly from search-ruler scores (0094 noise gate), fits one
   high-capacity LightGBM (`lr=0.03`, `patience=200`, `max_rounds=5000`) on that
   winner only, and performs the 0092 single-winner `train + val` refit before
   scoring sealed holdout once.
3. **Stronger feature discovery loop**:
   - Free split-gain feedback (`new_column_gains`) returned on every table creation.
   - Fast CV-free `explore_data` + disk-cached `explore_residuals` (`oof_cache/`).
   - Native composite keys in `fit_encoding` (`[["a", "b"]]`) and batched
     `stats` in `fit_group_stats`.
   - Deterministic lineage surgery via `compose_tables` (merge sibling branches)
     and `prune_steps` (drop non-paying steps).
   - First-class `FeaturePipeline` (`run.features`) with standalone model-free
     `.save()` / `FeaturePipeline.load()`.
   - Declarative `DataPlan` contract serialization (`plan.save("plan.json")` /
     `ta.DataPlan.load("plan.json")`) so power users and external agents share
     one auditable, code-free intake contract.

## TODO / deliberately deferred

- **Extended joins in `DataPlan`**: single-key static many-to-one lookup joins
  (`JoinProposal`) already work and replay at serving. Deferred until a concrete
  dataset needs them: composite / differently-named join keys, separate
  train/test 1:1 satellite files, stream ID-bridge mappings, and non-temporal
  1:n child-table aggregates (`fit_child_aggregate`).
