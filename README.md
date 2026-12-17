# tabular-agent

[![CI](https://github.com/mertensu/tabular_agent/actions/workflows/ci.yml/badge.svg)](https://github.com/mertensu/tabular_agent/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An LLM-driven, **leakage-safe feature discovery agent** for tabular data. Point it at a table or folder, confirm a few facts about the data, and get back:

- **`run.features`** — a standalone, model-agnostic `FeaturePipeline` (use with LightGBM, XGBoost, CatBoost, TabPFN/TabICL, neural nets, or linear models)
- **`run.bundle`** — a ready-to-serve early-stopped LightGBM predictor replaying that exact pipeline
- **`run.report()`** — an honest Markdown/JSON report separating search validation from a sealed holdout check
- **`run.explain_features()`** — an evidence-bound plain-language **Feature Breakdown** explaining what each learned feature computes and why it helps

## Why tabular-agent?

Most AutoML libraries optimize for black-box ensemble accuracy. `tabular-agent` optimizes for **trustworthy, reusable, explainable features**:

- **Leakage-safe by construction**: encoders are cross-fitted out-of-fold, free-form pandas code never sees the target, validation/holdout rows are unreachable by any tool, serving-only columns are enforced before scoring, and forecasting lags respect your horizon.
- **Model-agnostic features**: the search uses one fast LightGBM ruler to score feature hypotheses quickly, then exports a clean `FeaturePipeline` you can plug into *any* downstream model.
- **Explainable to stakeholders**: every feature traces back to exact Python code or encoder recipes, summarized on demand via `explain_features()` without sending raw data to the LLM.
- **No hidden LLM defaults**: you explicitly choose the model and provider (Anthropic, OpenAI, Google Gemini, DeepSeek, OpenRouter, or a local Ollama/vLLM server).

## Install

```bash
pip install git+https://github.com/mertensu/tabular_agent.git
```

Requires **Python ≥ 3.11** on **macOS, Linux, or Windows**. Ships with lean prebuilt-wheel dependencies (LightGBM, scikit-learn, pandas, pyarrow, pydantic-ai).

## Quick start

Try the self-contained synthetic demo first (`--dry-run` needs no API key):

```bash
python examples/quickstart.py --dry-run

export ANTHROPIC_API_KEY="..."   # or OPENAI_API_KEY / GEMINI_API_KEY
python examples/quickstart.py --model anthropic:claude-sonnet-4-6
```

Or run directly on your own table or folder:

```python
import tabular_agent as ta

agent = ta.Agent(model="anthropic:claude-sonnet-4-6")  # or ta.ForecastingAgent(...)
plan = agent.inspect("path/to/folder")                 # profiles files; zero LLM calls
print(plan.summary())

# Confirm the modeling contract (required before a run starts)
plan.target = "Sales"
plan.serving_columns = ["Store", "Date", "Promo"]
plan.split_on = False                   # or "Date" + plan.forecast_horizon = 42 for forecasts
plan.accept_identifier_proposals()
plan.reject_joins()
plan.save("plan.json")                  # optional: auditable contract (reload via ta.DataPlan.load)

run = agent.run(plan)                   # prints live progress per table & score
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

# 2. Plain-language Feature Breakdown (cached to feature_guide.md)
guide = agent.explain_features(run)                  # or language="de"
print(guide.markdown)
print(guide.to_dataframe())

# 3. Ready-to-serve LightGBM bundle
preds = run.bundle.predict("path/to/new.csv")
run.bundle.save("my_model")
```

> Use `run.features.training_table()` for training (out-of-fold values, no target leakage) and `run.features.transform(...)` for new rows.

## What a run looks like

While `agent.run(plan)` searches, it prints one live status line per step: which feature tool ran (`t1`, `t2`, ...), how many features it added, its held-out validation score vs. its parent step, and whether it set a new best:

```text
[tabular-agent] starting forecast run — target: demand | metric: rmspe (lower is better) | model: anthropic:claude-sonnet-4-6
[00:02] inspect_data -> raw (180,000 rows x 14 cols)
[00:14] t1 transform_features (+9 features) -> val rmspe 0.2333 (better by 0.0214) ★ best  [1 tables built, 59 left, 30 minutes left]
[00:26] t2 fit_encoding (+4 features) -> val rmspe 0.1471 (better by 0.0861) ★ best  [2 tables built, 58 left, 30 minutes left]
[00:41] t3 fit_history (+6 features) -> val rmspe 0.1407 (better by 0.0064) ★ best  [3 tables built, 57 left, 29 minutes left]
[01:18] finalize -> kept t3 | val rmspe 0.1214 | baseline 0.5120
[tabular-agent] done in 78.4s -> runs/.../run_report.md
```

And `agent.explain_features(run)` turns the winning pipeline into an auditable **Feature Breakdown** grounded strictly in recorded recipes and LightGBM split gain (no raw rows sent to the LLM):

<details open>
<summary><strong>Example output: <code>agent.explain_features(run)</code></strong></summary>

#### Feature Breakdown — `demand` (rmspe)

> *Importance = share of total training-loss reduction (split gain) across LightGBM trees. Correlated features split this credit; this measures model usage, not causal effect.*

| Feature | Kind | Step | Importance |
|---|---|---|---:|
| `unit_id_demand_364_mean` | `history` | `t3` | 35.7% |
| `unit_id_cat` | `categorical` | `t2` | 23.8% |
| `campaign_today` | `input` | `—` | 16.9% |
| `unit_id_demand_180_mean` | `history` | `t3` | 9.2% |
| `day_of_week` | `input` | `—` | 4.8% |
| `day_of_year` | `row_transform` | `t1` | 1.8% |

**`unit_id_demand_364_mean`** (`history` — **35.7% importance**)
- **What it computes:** Rolling 364-day mean of past `demand` per `unit_id` ordered by `date`, strictly lagging by the forecast horizon (no current or future rows).
- **Why it helps:** Captures each unit's full-year seasonal baseline so tree splits can focus on deviations driven by campaigns and calendar effects.
- **Measured evidence:** 35.7% LightGBM split-gain share (rank #1); step `t3` improved validation RMSPE by `0.0064` over `t2`.

</details>

## LLM providers & local models

`tabular-agent` has **no hardcoded default LLM**. Pass any [PydanticAI](https://ai.pydantic.dev/) `provider:model` string (or export `TABULAR_AGENT_MODEL` once) along with the matching API key:

| Provider | `model=` example | Environment variable |
|---|---|---|
| Anthropic | `anthropic:claude-sonnet-4-6` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai:gpt-4.1` | `OPENAI_API_KEY` |
| Google Gemini | `google-gla:gemini-2.5-pro` | `GEMINI_API_KEY` |
| DeepSeek | `deepseek:deepseek-chat` | `DEEPSEEK_API_KEY` |
| OpenRouter | `openrouter:anthropic/claude-sonnet-4-6` | `OPENROUTER_API_KEY` |

```bash
export TABULAR_AGENT_MODEL="anthropic:claude-sonnet-4-6"
export ANTHROPIC_API_KEY="..."
```

For local OpenAI-compatible servers (Ollama, vLLM, llama.cpp), pass a preconfigured `OpenAIChatModel` with `base_url="http://localhost:11434/v1"` — no data leaves your machine. Pick a model with strong tool calling.

## `Agent` vs. `ForecastingAgent`

Both run the **same unified feature-discovery engine**; they differ only in the temporal contract:

| | `ta.Agent()` (i.i.d.) | `ta.ForecastingAgent()` (forecast) |
|---|---|---|
| Contract | `plan.split_on = False`, 20% sealed holdout by default | `plan.split_on = "<time_col>"` + positive `plan.forecast_horizon` (optional `embargo`, `future_known`, `streams`, `holdout_fraction`) |
| Tools | 11: `inspect_data`, `explore_data`, `explore_residuals`, `explore_journal`, `fit_encoding` (incl. composite keys), `fit_group_stats` (incl. batched stats & relative deviations), `transform_features`, `filter_rows`, `compose_tables`, `prune_steps`, `finalize_run` | Same 11 + `fit_history`, `fit_stream_aggregate`, `fit_future_covariate_window` |

## How it works

![How tabular-agent works](docs/architecture.svg)

1. **Fast early-stopped search ruler**: Every candidate table is scored as soon as it is written by one early-stopped LightGBM ruler (`lr=0.08`, `patience=50`) on held-out validation rows, returning paired uncertainty and free `new_column_gains` split-gain feedback. Unchanged feature matrices skip fitting at zero budget cost.
2. **Single-winner finalize + refit**: The winning table is selected via noise-gated cumulative gain over its ancestors (falling back to the raw table if nothing beats it), fitted once with high-capacity early-stopped LightGBM (`lr=0.03`, `patience=200`), then refitted on `train + validation` before scoring sealed holdout rows once.

## Architecture

- [`src/tabular_agent/features/`](src/tabular_agent/features/) — leakage-safe encoders, transforms, pipeline replay, and lineage refit
- [`src/tabular_agent/search/`](src/tabular_agent/search/) — agent loop, search ruler, diagnostics, feature tools, and unified finalizer
- [`src/tabular_agent/reporting/`](src/tabular_agent/reporting/) — feature catalog, plain-language feature explainer, and Markdown/JSON reports
- [`src/tabular_agent/api.py`](src/tabular_agent/api.py) — public facade (`Agent`, `ForecastingAgent`, `DataPlan`, `FeaturePipeline`, `Bundle`, `Run`)

## Security

Agent-written pandas code runs in a resource-limited subprocess with an empty environment (API keys are hidden) and ML libraries blocked. It is an isolation boundary rather than an OS sandbox — only run on trusted data or in a network-isolated container, and only load bundles you trust (see [`docs/sandbox-threat-model.md`](docs/sandbox-threat-model.md)).

## Development

```bash
uv sync --extra dev
uv run pytest -n auto
```

See [`docs/SETUP.md`](docs/SETUP.md), [`docs/CURRENT.md`](docs/CURRENT.md), and [`docs/decisions/`](docs/decisions/). MIT License ([`LICENSE`](LICENSE)).
