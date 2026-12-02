"""Stateless row-local feature transform (with batch-stability check)."""

import numpy as np
import pandas as pd

from ..sandbox import SandboxError, run_transform

__all__ = ["transform_features", "unstable_columns", "SandboxError"]


def _same_values(a: pd.Series, b: pd.Series) -> bool:
    """Equality that treats NaN as equal to NaN and tolerates float noise."""
    if a.dtype != b.dtype and not (
        pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)
    ):
        return False
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        return bool(
            np.allclose(
                a.to_numpy(dtype="float64"),
                b.to_numpy(dtype="float64"),
                equal_nan=True,
                rtol=1e-9,
                atol=1e-12,
            )
        )
    return bool(a.reset_index(drop=True).equals(b.reset_index(drop=True)))


def unstable_columns(df, code, out_full, *, timeout=30.0, seed=0):
    """Columns whose value depends on which other rows are in the frame."""
    n = len(df)
    if n < 4:
        return []
    subset = df.sample(n=max(2, n // 4), random_state=seed).sort_index()
    out_subset, _ = run_transform(subset, code, func_name="transform_features", timeout=timeout)

    bad = [c for c in out_full.columns if c not in out_subset.columns]
    bad += [c for c in out_subset.columns if c not in out_full.columns]
    for col in out_subset.columns:
        if col in out_full.columns and not _same_values(
            out_full.loc[subset.index, col], out_subset[col]
        ):
            bad.append(col)
    return sorted(set(bad))


def transform_features(df, code, *, timeout=30.0, check_stability=True):
    """Run stateless ``df -> df`` ``code`` against ``df``; return ``(df, summary)``."""
    out, summary = run_transform(df, code, func_name="transform_features", timeout=timeout)
    if check_stability:
        unstable = unstable_columns(df, code, out, timeout=timeout)
        if unstable:
            raise SandboxError(
                f"these columns depend on which other rows are in the frame: {unstable}. "
                "The same rows produced different values when transformed as part of a "
                "smaller batch, so at predict time they would not match training. "
                "Causes include pd.qcut, rank, dividing by df[...].mean()/std()/max(), "
                "and groupby transforms. Use fixed thresholds (pd.cut with explicit bins), "
                "fit_encoding for per-group target stats, or fit_group_stats for "
                "per-group stats of another column."
            )
    return out, summary
