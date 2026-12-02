# tabular-agent

Point it at your table, confirm a few facts about it, and get back a
**leakage-safe, replayable feature pipeline (`run.features`)**, a **ready-to-serve LightGBM bundle (`run.bundle`)**, and an honest Markdown/JSON report — no manual feature engineering, no leakage traps, no notebook plumbing on your side.

The core strength of `tabular-agent` is **trustworthy feature discovery**:
- The agent works through a small, leakage-safe toolset — every feature step is a fitted, replayable pipeline step, free-form code never sees the target, and validation/holdout rows are never reachable by any tool.
- Categorical encodings, group statistics, and temporal windows are cross-fitted out-of-fold so nothing can quietly leak into your validation score.
- Every candidate table is scored once during search by one fast early-stopped LightGBM ruler (no slow all-tables finalize refit, no multi-model blend bloat).
- The learned features are exposed as a first-class, model-agnostic `FeaturePipeline` (`run.features`) that you can export standalone and plug into any downstream estimator (LightGBM, XGBoost, CatBoost, TabPFN/TabICL, neural nets, linear models).

(What the sandbox does *not* stop is spelled out under [Security](#security-what-the-sandbox-does-and-does-not-do).)

## Install

Install directly from the repository:

```bash
pip install git+https://github.com/mertensu/tabular_agent.git
```

For a private repository, use SSH: `pip install git+ssh://git@github.com/mertensu/tabular_agent.git`. To pin a version, append `@<tag-or-commit>`.

Dependencies are lean and ship as prebuilt wheels (LightGBM, scikit-learn, pandas, pyarrow, pydantic-ai). Python ≥ 3.11.

## Choose an LLM provider

The API key is **not** passed to `ta.Agent(...)`. Set it in the environment; the provider selected by `model=` reads its own variable.

| Provider | `model=` example | Environment variable |
|---|---|---|
| Anthropic (default) | `anthropic:claude-sonnet-4-6` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai:gpt-5.2` | `OPENAI_API_KEY` |
| Google Gemini | `google:gemini-2.5-flash` | `GOOGLE_API_KEY` |
| Groq | `groq:<model-name>` | `GROQ_API_KEY` |
| Mistral | `mistral:<model-name>` | `MISTRAL_API_KEY` |
| OpenRouter | `openrouter:<provider/model>` | `OPENROUTER_API_KEY` |
| Fireworks | `fireworks:<model-name>` | `FIREWORKS_API_KEY` |
| DeepSeek | `deepseek:<model-name>` | `DEEPSEEK_API_KEY` |
| Requesty gateway | `<provider>/<model>` | `REQUESTY_API_KEY` |

```python
import tabular_agent as ta

agent = ta.Agent()                             # default: anthropic:claude-sonnet-4-6
openai_agent = ta.Agent(model="openai:gpt-5.2")
google_agent = ta.Agent(model="google:gemini-2.5-flash")
gateway_agent = ta.Agent(model="tensorx/deepseek-v4-flash")
```

Only the Requesty gateway path (`<provider>/<model>` with `/` and no `:`) also reads a gitignored `config.env` containing `REQUESTY_API_KEY=...`. Any provider must support reliable tool calling.

## Local and self-hosted models

Anything serving an OpenAI-compatible API works (Ollama, vLLM, llama.cpp `llama-server`, LM Studio, etc.):

```python
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
import tabular_agent as ta

llm = OpenAIChatModel(
    "your-local-model",
    provider=OpenAIProvider(base_url="http://localhost:11434/v1", api_key="-"),
)
agent = ta.Agent(model=llm)
```

Pick a model with strong tool calling and enough context. The leakage guarantees live in the tools, not the model, and running locally means your data never leaves your machine.

## Quick start

Point `inspect()` at a DataFrame, a file, or a folder containing `train.csv`, `test.csv`, static lookup tables, and an optional data dictionary (`data_description.txt`, `.md`, …):

```python
import tabular_agent as ta

agent = ta.ForecastingAgent()           # use ta.Agent() for independent (i.i.d.) rows
plan = agent.inspect("path/to/folder")  # profiles every file, proposes nothing final
print(plan.summary())
```

`inspect()` never guesses a modeling contract silently — it *proposes*, and you confirm in plain Python:

```python
plan.target = "Sales"
plan.serving_columns = ["Store", "Date", "Promo"]
plan.split_on = "Date"                   # False for ta.Agent() (i.i.d.)
plan.forecast_horizon = 42               # required for ta.ForecastingAgent()
plan.future_known = ["Promo"]            # optional: covariates known over the horizon
plan.objective = "poisson"               # optional: count target -> Poisson loss + deviance
plan.accept_identifier_proposals()       # or reject_identifier_proposals()
plan.reject_joins()                      # or accept_joins()

run = agent.run(plan)
```

### `ta.Agent` vs. `ta.ForecastingAgent`

Both run the **same unified feature-discovery engine** — there are no separate runtime profiles (`minimal` vs `full`). The only difference is the temporal contract:

| | `ta.Agent()` (i.i.d.) | `ta.ForecastingAgent()` (forecast) |
|---|---|---|
| Split contract | `plan.split_on = False`, 20% sealed holdout by default | `plan.split_on = "<time_col>"` and positive `plan.forecast_horizon` (optional `holdout_fraction=`) |
| Agent tools (11 / 14) | `inspect_data`, `explore_data`, `explore_residuals`, `explore_journal`, `fit_encoding` (incl. composite keys), `fit_group_stats` (incl. batched stats), `transform_features`, `filter_rows`, `compose_tables`, `prune_steps`, `finalize_run` | The same 11 tools, plus `fit_history`, `fit_stream_aggregate`, and `fit_future_covariate_window` |
| Search ruler | Fast early-stopped LightGBM (`lr=0.08`, `patience=50`, 1 fit on inner 85/15 split) + free split-gain feedback on every new table | Same (with chronological inner 85/15 split) |
| What ships | Winning `FeaturePipeline` + high-capacity early-stopped LightGBM (`lr=0.03`, `patience=200`), refitted once on train + validation | Same (history frozen at end of validation) |

## What you get back

### 1. Model-agnostic feature pipeline (`run.features`)

The learned features are a first-class artifact you can export and use with *any* model:

```python
# Readable lineage table: source columns, step kind, and exact recipe (no fitted lookup dumps)
print(run.features.describe())

# Leakage-safe OOF training matrix (train + val rows, matching the shipped refit)
train_df = run.features.training_table()
X_train = train_df[run.features.feature_names]
y_train = train_df[plan.target]

# Replay the exact fitted feature pipeline on new raw rows
X_new = run.features.transform("path/to/new_rows.csv")
enriched = run.features.transform("path/to/new_rows.csv", include_input=True)

# Export a standalone, model-free feature pipeline (no model.joblib required)
run.features.save("my_features")
pipe = ta.FeaturePipeline.load("my_features")
X_prod = pipe.transform("path/to/prod.csv")
```

Use `run.features.training_table()` for training (out-of-fold values, preventing target leakage) and `run.features.transform(...)` for new/serving rows.

### 2. Ready-to-serve LightGBM bundle (`run.bundle`)

```python
predictions = run.bundle.predict("path/to/new_rows.csv")  # or predict(df)
run.bundle.save("my_model")                               # self-contained bundle
loaded = ta.Bundle.load("my_model")
```

### 3. Honest Markdown and JSON reports (`run.report()`)

```python
print(run.report())             # Markdown report (run_report.md)
run.report_path("markdown")     # Path to run_report.md
run.report("json")              # Sanitized, machine-readable JSON (run_report.json)
```

## How scoring, selection, and refitting work

1. **One fast early-stopped ruler during search**: Every table is scored as soon as it is written by one early-stopped LightGBM fit (`lr=0.08`, `patience=50`, `max_rounds=1500` on an 85/15 inner split of the training rows, evaluated on the held-out validation slice). Every call returns `probe_score`, `probe_vs_source_table` (paired bootstrap SE or ordered block stability), and `new_column_gains` (free split-gain share of the newly added columns). Tables whose model-visible feature matrix did not change carry forward their parent's score without spending a fit or budget slot.
2. **Noise-gated table selection, no all-tables refit**: At finalization, the winning table is selected directly from search-ruler scores using the noise-gated cumulative-gain rule (`0094`). Finalize then runs **one** high-capacity early-stopped LightGBM fit (`lr=0.03`, `patience=200`, `max_rounds=5000`) on that winning table alone — eliminating the expensive all-tables finalize refit.
3. **Single-winner train + validation refit before shipping (`0092`)**: Once the winning table and tree count are fixed, the winning feature pipeline and model are refitted on `train + validation` rows so the shipped artifact uses all non-holdout data (and, on forecasts, the most recent history). Holdout rows stay completely sealed and score the final artifact once.

## Architecture

`src/tabular_agent/` is organized into three clear layers plus thin top-level primitives:

- `features/` — leakage-safe feature primitives (`encodings.py`, `group_stats.py`, `history.py`, `streams.py`, `future_window.py`, `transform.py`, `rows.py`, `pipeline.py`, `refit.py`)
- `search/` — agent loop, search ruler, diagnostics, feature tools, and unified finalizer (`agent.py`, `instructions.py`, `session.py`, `tools.py`, `diagnostics.py`, `ruler.py`, `finalize.py`, `journal.py`, `stop.py`, `brief.py`)
- `reporting/` — feature catalog and Markdown/JSON report generators (`feature_catalog.py`, `report.py`)
- `api.py` — public facade (`Agent`, `ForecastingAgent`, `DataPlan`, `FeaturePipeline`, `Bundle`, `Run`)

## Why the confirmation step

The agent will not silently guess a modeling contract. Columns present in training but absent at prediction time (e.g. same-day customer counts when forecasting tomorrow's sales) produce glowing validation scores and broken production models. `inspect()` flags training-only columns automatically and requires explicit confirmation of `target`, `serving_columns`, `split_on`, identifiers, and joins before any run starts.

## Security: what the sandbox does and does not do

Agent-written pandas code (`transform_features`, `filter_rows`, `explore_data`, `explore_residuals`, `explore_journal`) runs in a subprocess with CPU, memory, and time limits, its own temporary directory, and an empty environment (exported API keys are not visible). ML model libraries are blocked so the agent must use the leakage-safe fitted tools.

It is an isolation boundary, not an OS security sandbox (see [`docs/sandbox-threat-model.md`](docs/sandbox-threat-model.md)). Only run on trusted data or inside a network-isolated container, and only load bundles/pipelines you produced or trust.

## Contributing

```bash
uv sync --extra dev
uv run pytest
```

- Fresh-machine and dataset setup: [`docs/SETUP.md`](docs/SETUP.md)
- Current state: [`docs/CURRENT.md`](docs/CURRENT.md)
- Design decisions: [`docs/decisions/`](docs/decisions/)

## License

MIT — see [`LICENSE`](LICENSE).
