"""Minimal public-facade example.

Inspection proposes facts; the owner confirms target, serving boundary, split,
and every proposed static join before a run may start.
"""

import tabular_agent as ta

agent = ta.Agent(model="anthropic:claude-sonnet-4-6")
plan = agent.inspect("/path/to/data")

print(plan.target_candidates)
print(plan.ordering_candidates)
print(plan.proposed_identifier_columns)
print(plan.joins)

plan.target = "target"
plan.serving_columns = ["feature_a", "feature_b"]
plan.accept_identifier_proposals()  # or reject_identifier_proposals()
plan.split_on = False
plan.reject_joins()

run = agent.run(plan)
print(run.report())

# 1. Inspect and reuse the learned feature pipeline with any downstream model.
print(run.features.describe().to_string(index=False))

training = run.features.training_table()
X_train = training[run.features.feature_names]
y_train = training[plan.target]

X_serving = run.features.transform("/path/to/serving.csv")
serving_with_features = run.features.transform("/path/to/serving.csv", include_input=True)

# Export a standalone, model-free feature pipeline.
run.features.save("/tmp/my_features")
pipe = ta.FeaturePipeline.load("/tmp/my_features")

# 2. Or predict directly with the shipped early-stopped LightGBM bundle.
predictions = run.bundle.predict("/path/to/serving.csv")
