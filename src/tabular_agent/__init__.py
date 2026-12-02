"""tabular_agent: leakage-safe feature discovery and replayable tabular pipelines."""

from .api import (
    Agent,
    Bundle,
    DataPlan,
    FeatureExplanation,
    FeatureGuide,
    FeatureGuideResult,
    FeaturePipeline,
    ForecastingAgent,
    JoinProposal,
    Run,
)

__all__ = [
    "Agent",
    "Bundle",
    "DataPlan",
    "FeatureExplanation",
    "FeatureGuide",
    "FeatureGuideResult",
    "FeaturePipeline",
    "ForecastingAgent",
    "JoinProposal",
    "Run",
]
__version__ = "0.2.0"
