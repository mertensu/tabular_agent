"""LightGBM wrappers that accept arbitrary column names.

LightGBM refuses feature names containing ``" , : [ ] { }``. Column names come
from the data and from agent code (e.g. one-hot values like ``"Jan,Apr,Jul,Oct"``).
These thin subclasses deterministically sanitize column names on the way in while
everything outside the model keeps the original feature names.

Classes live at module level because fitted models are pickled into bundles.
"""

import re

import lightgbm as lgb
import pandas as pd

_UNSAFE = re.compile(r'[\[\]{}":,<>]')


def safe_feature_names(columns) -> list[str]:
    """Replace characters LightGBM refuses with ``_``, preserving uniqueness."""
    out, seen = [], set()
    for i, name in enumerate(str(c) for c in columns):
        safe = _UNSAFE.sub("_", name)
        if safe in seen:
            safe = f"{safe}__{i}"
        seen.add(safe)
        out.append(safe)
    return out


def _safe_frame(X):
    if not isinstance(X, pd.DataFrame):
        return X
    names = safe_feature_names(X.columns)
    return X if names == [str(c) for c in X.columns] else X.set_axis(names, axis=1)


class _SafeNames:
    def fit(self, X, y, **kwargs):
        eval_X = kwargs.get("eval_X")
        if isinstance(eval_X, tuple):
            kwargs["eval_X"] = tuple(_safe_frame(a) for a in eval_X)
        elif eval_X is not None:
            kwargs["eval_X"] = _safe_frame(eval_X)
        eval_set = kwargs.get("eval_set")
        if eval_set is not None:
            kwargs["eval_set"] = [(_safe_frame(ex), ey) for ex, ey in eval_set]
        return super().fit(_safe_frame(X), y, **kwargs)

    def predict(self, X, **kwargs):
        return super().predict(_safe_frame(X), **kwargs)

    def predict_proba(self, X, **kwargs):
        return super().predict_proba(_safe_frame(X), **kwargs)


class LGBMRegressor(_SafeNames, lgb.LGBMRegressor):
    pass


class LGBMClassifier(_SafeNames, lgb.LGBMClassifier):
    pass
