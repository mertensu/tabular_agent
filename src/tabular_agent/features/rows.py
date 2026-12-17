"""Train-only row selection: evaluated once at fit time, never replayed at serve."""

import pandas as pd

from ..sandbox import SandboxError, run_filter

__all__ = ["select_rows", "SandboxError"]


def select_rows(df: pd.DataFrame, code: str, *, timeout: float | None = None):
    """Run agent-written ``keep_rows(df) -> bool Series``; return ``(kept, summary)``."""
    mask, summary = run_filter(df, code, func_name="keep_rows", timeout=timeout)
    kept = df.loc[mask]
    return kept, {
        "n_rows": int(summary["n_rows"]),
        "n_kept": int(summary["n_kept"]),
        "n_dropped": int(summary["n_rows"] - summary["n_kept"]),
    }
