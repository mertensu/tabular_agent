# tabular-agent

An LLM-driven, **leakage-safe feature discovery agent** for tabular data. Point it at a table or folder, confirm a few facts about the data, and get back:

- **`run.features`** — a standalone, model-agnostic `FeaturePipeline` (use with LightGBM, XGBoost, CatBoost, TabPFN/TabICL, neural nets, or linear models)
- **`run.bundle`** — a ready-to-serve early-stopped LightGBM predictor replaying that exact pipeline
- **`run.report()`** — an honest Markdown/JSON report separating search validation from a sealed holdout check

Every feature step is cross-fitted and replayable, free-form code never sees the target, validation/holdout rows are unreachable by any tool, and columns absent at serving time are blocked from entering the pipeline.

## Install

```bash
pip install git+https://github.com/mertensu/tabular_agent.git
```

Requires Python ≥ 3.11. Ships with lean prebuilt-wheel dependencies (LightGBM, scikit-learn, pandas, pyarrow, pydantic-ai).

## Quick start

```python
import tabular_agent as ta

agent = ta.Agent()                      # or ta.ForecastingAgent() for time-ordered data
plan = agent.inspect("path/to/folder")  # profiles files; proposes without guessing
print(plan.summary())

# Confirm the modeling contract (required before a run starts)
plan.target = "Sales"
plan.serving_columns = ["Store", "Date", "Promo"]
plan.split_on = False                   # or "Date" + plan.forecast_horizon = 42 for forecasts
plan.accept_identifier_proposals()
plan.reject_joins()
plan.save("plan.json")                  # optional: auditable contract (reload via ta.DataPlan.load)

run = agent.run(plan)
print(run.report())                     # Markdown report (also run.report("json"))
```

### Reuse the learned features (`run.features`) or predict (`run.bundle`)

```python
# 1. Model-agnostic feature pipeline
print(run.features.describe())                       # lineage + recipes
train_df = run.features.training_table()             # leakage-safe OOF training matrix
X_new = run.features.transform("path/to/new.csv")    # replay on raw serving rows

run.features.save("my_features")                     # standalone, model-free export
pipe = ta.FeaturePipeline.load("my_features")

# 2. Explain what the learned features compute & why they help (cached feature_guide.md)
guide = agent.explain_features(run)                  # or language="de"
print(guide.markdown)
print(guide.to_dataframe())

# 3. Ready-to-serve LightGBM bundle
preds = run.bundle.predict("path/to/new.csv")
run.bundle.save("my_model")
```

> Use `run.features.training_table()` for training (out-of-fold values, no target leakage) and `run.features.transform(...)` for new rows.

## LLM providers & local models

Pass any [PydanticAI](https://ai.pydantic.dev/) model string (`anthropic:...`, `openai:...`, `google:...`, `deepseek:...`, `openrouter:...`, etc.) and export the matching API key (default: `anthropic:claude-sonnet-4-6` via `ANTHROPIC_API_KEY`). A `<provider>/<model>` string routes through Requesty (`REQUESTY_API_KEY`).

For local OpenAI-compatible servers (Ollama, vLLM, llama.cpp), pass a preconfigured `OpenAIChatModel` with `base_url="http://localhost:11434/v1"` — no data leaves your machine. Pick a model with strong tool calling.

## `Agent` vs. `ForecastingAgent`

Both run the **same unified feature-discovery engine**; they differ only in the temporal contract:

| | `ta.Agent()` (i.i.d.) | `ta.ForecastingAgent()` (forecast) |
|---|---|---|
| Contract | `plan.split_on = False`, 20% sealed holdout by default | `plan.split_on = "<time_col>"` + positive `plan.forecast_horizon` (optional `future_known`, `streams`, `holdout_fraction`) |
| Tools | 11: `inspect_data`, `explore_data`, `explore_residuals`, `explore_journal`, `fit_encoding` (incl. composite keys), `fit_group_stats` (incl. batched stats), `transform_features`, `filter_rows`, `compose_tables`, `prune_steps`, `finalize_run` | Same 11 + `fit_history`, `fit_stream_aggregate`, `fit_future_covariate_window` |

## How it works

1. **Fast early-stopped search ruler**: Every candidate table is scored as soon as it is written by one early-stopped LightGBM ruler (`lr=0.08`, `patience=50`) on held-out validation rows, returning paired uncertainty and free `new_column_gains` split-gain feedback. Unchanged feature matrices skip fitting at zero budget cost.
2. **Single-winner finalize + refit**: The winning table is selected via noise-gated cumulative gain over its ancestors (falling back to the raw table if nothing beats it), fitted once with high-capacity early-stopped LightGBM (`lr=0.03`, `patience=200`), then refitted on `train + validation` before scoring sealed holdout rows once.

## Architecture

- [`src/tabular_agent/features/`](src/tabular_agent/features/) — leakage-safe encoders, transforms, pipeline replay, and lineage refit
- [`src/tabular_agent/search/`](src/tabular_agent/search/) — agent loop, search ruler, diagnostics, feature tools, and unified finalizer
- [`src/tabular_agent/reporting/`](src/tabular_agent/reporting/) — feature catalog and Markdown/JSON reports
- [`src/tabular_agent/api.py`](src/tabular_agent/api.py) — public facade (`Agent`, `ForecastingAgent`, `DataPlan`, `FeaturePipeline`, `Bundle`, `Run`)

## Security

Agent-written pandas code runs in a resource-limited subprocess with an empty environment (API keys are hidden) and ML libraries blocked. It is an isolation boundary rather than an OS sandbox — only run on trusted data or in a network-isolated container, and only load bundles you trust (see [`docs/sandbox-threat-model.md`](docs/sandbox-threat-model.md)).

## Development

```bash
uv sync --extra dev
uv run pytest
```

See [`docs/SETUP.md`](docs/SETUP.md), [`docs/CURRENT.md`](docs/CURRENT.md), and [`docs/decisions/`](docs/decisions/). MIT License ([`LICENSE`](LICENSE)).
