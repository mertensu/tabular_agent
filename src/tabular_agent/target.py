"""Stateless, invertible target transforms (``'none'``, ``'log1p'``, ``'sqrt'``).

Transforms change the scale a regression model is fitted on (e.g. ``log1p`` for
``rmsle``/``rmspe``) and are always inverted before scoring or returning predictions.
"""

import numpy as np

__all__ = [
    "TARGET_TRANSFORMS",
    "apply_target",
    "invert_target",
    "check_target_domain",
    "default_target_transform",
]


def default_target_transform(metric: str, task_type: str) -> str:
    """Default target scale derived from the metric (``log1p`` for rmsle/rmspe)."""
    from .metrics import SUPPORTED_METRICS

    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"unknown metric: {metric}")
    if task_type != "regression":
        return "none"
    return "log1p" if metric in ("rmsle", "rmspe") else "none"


def _identity(y):
    return y


#: ``name -> (forward, inverse, requirement)``.
TARGET_TRANSFORMS = {
    "none": (_identity, _identity, None),
    "log1p": (np.log1p, np.expm1, "values >= 0"),
    "sqrt": (np.sqrt, np.square, "values >= 0"),
}


def _resolve(name: str):
    if name not in TARGET_TRANSFORMS:
        raise ValueError(
            f"unknown target_transform {name!r}. Available: "
            + ", ".join(repr(k) for k in TARGET_TRANSFORMS)
        )
    return TARGET_TRANSFORMS[name]


def check_target_domain(name: str, y, task_type: str) -> None:
    """Validate that ``name`` is legal for ``task_type`` and ``y``'s values."""
    _, _, requirement = _resolve(name)
    if name == "none":
        return
    if task_type != "regression":
        raise ValueError(
            f"target_transform={name!r} applies to regression only; this is a "
            f"{task_type} task, where the target is a class label and has no scale "
            "to transform. Use target_transform='none'."
        )
    if requirement is not None:
        arr = np.asarray(y, dtype=float)
        if requirement == "values >= 0" and np.nanmin(arr) < 0:
            raise ValueError(
                f"target_transform={name!r} requires {requirement}; the target's "
                f"minimum is {np.nanmin(arr):.4g}. Use 'none', or a transform "
                "defined on negatives."
            )


def apply_target(name: str, y):
    """Forward transform for fitting."""
    return _resolve(name)[0](np.asarray(y, dtype=float))


def invert_target(name: str, preds):
    """Inverse transform back to the original target scale."""
    _, inverse, requirement = _resolve(name)
    preds = np.asarray(preds, dtype=float)
    if name == "sqrt":
        preds = np.clip(preds, 0.0, None)
    elif name == "log1p":
        preds = np.clip(preds, -1.0 + 1e-9, None)
    out = inverse(preds)
    if requirement == "values >= 0":
        out = np.clip(out, 0.0, None)
    return out
