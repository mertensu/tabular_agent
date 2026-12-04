"""Self-contained 60-second quickstart for tabular-agent.

Generates a small synthetic retail demand dataset (no external downloads needed),
runs leakage-safe feature discovery with live progress output, exports the
model-agnostic FeaturePipeline, predicts on unseen serving rows, and generates a
plain-language Feature Breakdown.

Usage:
    # 1. Inspect the data & verify the modeling contract (no API key required):
    python examples/quickstart.py --dry-run

    # 2. Run feature discovery with your chosen LLM provider:
    export ANTHROPIC_API_KEY="..."   # or OPENAI_API_KEY / GEMINI_API_KEY
    python examples/quickstart.py --model anthropic:claude-sonnet-4-6
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

import tabular_agent as ta


def make_synthetic_retail(n_train: int = 2500, n_serve: int = 400, seed: int = 42):
    """Build a synthetic dataset with real nonlinear & group-relative signal."""
    rng = np.random.default_rng(seed)
    n = n_train + n_serve

    stores = np.array([f"S{i:02d}" for i in range(1, 26)])
    categories = np.array(["electronics", "apparel", "home", "sports", "grocery"])
    store_base = {s: rng.uniform(15.0, 60.0) for s in stores}
    store_sqft = {s: rng.integers(800, 4500) for s in stores}
    cat_price = {
        "electronics": 120.0,
        "apparel": 45.0,
        "home": 70.0,
        "sports": 60.0,
        "grocery": 12.0,
    }

    store_id = rng.choice(stores, size=n)
    category = rng.choice(categories, size=n)
    list_price = np.array([cat_price[c] for c in category]) * rng.uniform(0.75, 1.35, size=n)
    discount_pct = rng.choice([0.0, 0.05, 0.10, 0.20, 0.30], size=n, p=[0.45, 0.15, 0.15, 0.15, 0.10])
    price = np.round(list_price * (1.0 - discount_pct), 2)
    promo = (discount_pct >= 0.10).astype(int)
    day_of_week = rng.integers(0, 7, size=n)
    sqft = np.array([store_sqft[s] for s in store_id], dtype=float)

    # True signal depends on discount ratio, price relative to category, store scale, and promo.
    cat_avg = np.array([cat_price[c] for c in category])
    rel_price = price / cat_avg
    demand = (
        np.array([store_base[s] for s in store_id])
        * (0.6 + 0.4 * (sqft / 2500.0))
        * (1.0 + 2.4 * discount_pct + 0.55 * promo * discount_pct)
        * np.exp(-0.7 * (rel_price - 1.0))
        * (1.0 + 0.25 * (day_of_week >= 5))
        + rng.normal(0.0, 3.0, size=n)
    )
    units_sold = np.maximum(1.0, np.round(demand, 2))

    df = pd.DataFrame(
        {
            "row_id": np.arange(1, n + 1),
            "store_id": store_id,
            "category": category,
            "list_price": np.round(list_price, 2),
            "price": price,
            "promo": promo,
            "day_of_week": day_of_week,
            "store_sqft": sqft,
            # Training-only column (absent at serving time) — blocked by serving_columns:
            "realized_revenue": np.round(units_sold * price, 2),
            "units_sold": units_sold,
        }
    )
    train_df = df.iloc[:n_train].reset_index(drop=True)
    serve_df = df.iloc[n_train:].drop(columns=["units_sold", "realized_revenue"]).reset_index(drop=True)
    return train_df, serve_df


def main() -> int:
    parser = argparse.ArgumentParser(description="60-second quickstart for tabular-agent.")
    parser.add_argument(
        "--model",
        default=os.environ.get("TABULAR_AGENT_MODEL"),
        help="PydanticAI model string (e.g. 'anthropic:claude-sonnet-4-6', 'openai:gpt-4.1').",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=45.0,
        help="LightGBM fit-time budget in seconds (default: 45).",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language for explain_features() (e.g. 'en' or 'de').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only inspect the dataset and validate the DataPlan (no LLM calls).",
    )
    args = parser.parse_args()

    train_df, serve_df = make_synthetic_retail()
    agent = ta.Agent(model=args.model, fit_time_budget_s=args.budget, verbose=True)

    # 1. Inspect the data & confirm the modeling contract (zero LLM calls).
    plan = agent.inspect(train_df)
    plan.target = "units_sold"
    plan.serving_columns = list(serve_df.columns)  # blocks training-only 'realized_revenue'
    plan.split_on = False
    plan.accept_identifier_proposals()             # drops 'row_id' from modeling
    plan.reject_joins()
    plan.validate()
    print(plan.summary())

    if args.dry_run:
        print("\nDry run complete (no LLM calls made). Pass --model <provider:model> to run.")
        return 0

    if not args.model:
        print(
            "\nNo LLM model specified. Export a provider API key and pass --model, e.g.:\n"
            "  export ANTHROPIC_API_KEY='...'\n"
            "  python examples/quickstart.py --model anthropic:claude-sonnet-4-6\n"
            "or set TABULAR_AGENT_MODEL in your environment.",
            file=sys.stderr,
        )
        return 2

    # 2. Run leakage-safe feature discovery (prints live progress).
    run = agent.run(plan)
    print("\n" + run.report())

    # 3. Reuse the learned, model-agnostic feature pipeline anywhere.
    print("\nLearned features:")
    print(run.features.describe().to_string(index=False))
    X_train = run.features.training_table()
    X_serve = run.features.transform(serve_df)
    print(f"\nOOF training matrix: {X_train.shape} | Serving feature matrix: {X_serve.shape}")

    # 4. Generate a plain-language Feature Breakdown (cached to feature_guide.md).
    guide = agent.explain_features(run, language=args.language)
    print("\n" + guide.markdown)

    # 5. Predict directly with the shipped early-stopped LightGBM bundle.
    preds = run.bundle.predict(serve_df)
    print(f"\nFirst 5 predictions on unseen serving rows: {np.round(preds[:5], 2).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
