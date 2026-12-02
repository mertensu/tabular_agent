"""Run reports (Markdown + JSON) and human-readable feature catalogs."""

from .feature_catalog import describe_feature_rows, describe_features_frame
from .feature_explainer import (
    FeatureExplanation,
    FeatureGuide,
    FeatureGuideResult,
    build_feature_evidence,
    explain_run_features,
    render_feature_guide_markdown,
)
from .report import (
    SCHEMA_VERSION,
    accuracy_interval,
    add_report_warning,
    build_report,
    build_report_data,
    selected_holdout,
    shipped_holdout,
    target_composition,
    update_report_contract,
    work_fit_holdout,
    write_report,
    write_reports,
)

__all__ = [
    "FeatureExplanation",
    "FeatureGuide",
    "FeatureGuideResult",
    "SCHEMA_VERSION",
    "accuracy_interval",
    "add_report_warning",
    "build_feature_evidence",
    "build_report",
    "build_report_data",
    "describe_feature_rows",
    "describe_features_frame",
    "explain_run_features",
    "render_feature_guide_markdown",
    "selected_holdout",
    "shipped_holdout",
    "target_composition",
    "update_report_contract",
    "work_fit_holdout",
    "write_report",
    "write_reports",
]
