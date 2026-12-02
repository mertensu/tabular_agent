"""Leakage-safe categorical encodings: target, frequency, ordinal, and native categorical."""

import numpy as np
import pandas as pd

from ._common import _KEY_SEP


def _key_name(spec) -> str:
    return spec if isinstance(spec, str) else "__x__".join(spec)


def _key_parts(spec) -> list[str]:
    return [spec] if isinstance(spec, str) else list(spec)


def _normalize_key_specs(columns) -> list[str | list[str]]:
    out: list[str | list[str]] = []
    for item in columns:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, (list, tuple)):
            parts = [str(c) for c in item]
            if not parts:
                raise ValueError("composite key in columns must not be empty")
            out.append(parts[0] if len(parts) == 1 else parts)
        else:
            out.append(str(item))
    return out


def _extract_keys(df: pd.DataFrame, spec) -> pd.Series:
    parts = _key_parts(spec)
    keys = df[parts[0]].astype(str)
    for col in parts[1:]:
        keys = keys + _KEY_SEP + df[col].astype(str)
    return keys

#: The statistics of the target a group may be summarised by.
#:
#: ``mean`` is the classical target encoding and the only one that is smoothed.
#: The other three describe the *rest* of the group's target distribution, which
#: the mean alone throws away: how spread out it is, where its middle is when the
#: mean is dragged by a tail, and how many observations stand behind the estimate
#: at all.
#:
#: Deliberately not on the menu: ``min``/``max``, because an extreme of the
#: target within a group is essentially one row's target and survives
#: out-of-fold fitting only by luck of which fold that row landed in; and
#: ``sum``, which is ``count * mean`` and adds no information to a model that can
#: already see both.
TARGET_STATS = ("mean", "std", "median", "count")


class TargetEncoder:
    """Per-group statistics of the **target**, fitted once and looked up later.

    The classical case is ``stats=("mean",)`` — a category replaced by the
    average target of the rows sharing it — which is why the default emits
    exactly that and names the column ``<col>_te``.

    The mean alone is a lossy summary of a group, and the loss matters. Two
    categories with the same average can have completely different target
    distributions, and an estimate standing on three rows should not be read like
    one standing on three hundred. ``std`` and ``median`` describe the shape;
    ``count`` is the trust signal, and it was already being computed here as the
    smoothing denominator and then discarded.

    **Only the mean is smoothed**, and the asymmetry is deliberate rather than an
    omission. Smoothing shrinks a group's estimate toward the population value in
    proportion to how little evidence it has, and the weighted-average formula
    that does this is a statement about means. Shrinking a *median* toward the
    global median by a count weight, or a standard deviation toward the global
    standard deviation, would be inventing an estimator here and giving it the
    same name as a standard one. Instead the group's count is emitted as its own
    column and the model is left to learn how far to trust a thin group — which
    is the same information, expressed rather than baked in.

    Groups whose statistic is undefined are not stored, so the lookup falls
    through to the population value: a one-row group has no sample standard
    deviation, and "no usable estimate for this group" should mean the same thing
    whether the group was thin or was never seen at all. ``count`` is the
    exception, and unseen means ``0`` there — the same reasoning as
    :class:`FrequencyEncoder`'s unseen-means-zero.

    Every statistic here reads ``y``, so every one of them needs the out-of-fold
    discipline in :func:`oof_target_encode`. That is as true of ``count`` as of
    ``mean``: a per-fold count is not target-informed in itself, but it is fitted
    on the same rows and there is no benefit to giving it a second, looser path.
    """

    kind = "target"

    def __init__(self, columns: list[str | list[str]], smoothing: float = 10.0, stats=("mean",)):
        self.columns = _normalize_key_specs(columns)
        self.smoothing = float(smoothing)
        self.stats = tuple(dict.fromkeys(str(s) for s in stats))
        if not self.stats:
            raise ValueError("stats must name at least one statistic")
        unknown = [s for s in self.stats if s not in TARGET_STATS]
        if unknown:
            raise ValueError(
                f"unknown target statistic(s) {unknown}; use one or more of "
                f"{', '.join(TARGET_STATS)}"
            )
        self.mapping_: dict[str, dict[str, dict[str, float]]] = {}
        self.defaults_: dict[str, float] = {}
        self.global_mean_: float | None = None

    def column_name(self, col: str | list[str], stat: str) -> str:
        name = _key_name(col)
        return f"{name}_te" if stat == "mean" else f"{name}_te_{stat}"

    @property
    def output_columns(self) -> list[str]:
        return [self.column_name(c, s) for c in self.columns for s in self.stats]

    def fit(self, df: pd.DataFrame, y) -> "TargetEncoder":
        y = np.asarray(y, dtype=float)
        self.global_mean_ = float(np.mean(y))
        y_ser = pd.Series(y)

        self.defaults_ = {}
        for stat in self.stats:
            if stat == "count":
                self.defaults_[stat] = 0.0
            else:
                population = y_ser.agg(stat)
                self.defaults_[stat] = (
                    self.global_mean_ if pd.isna(population) else float(population)
                )

        wanted = list(dict.fromkeys([*self.stats, "count"]))
        for col in self.columns:
            name = _key_name(col)
            keys = _extract_keys(df, col).to_numpy()
            agg = pd.Series(y).groupby(keys).agg(wanted)
            per_stat: dict[str, dict[str, float]] = {}
            for stat in self.stats:
                if stat == "mean":
                    values = (agg["mean"] * agg["count"] + self.global_mean_ * self.smoothing) / (
                        agg["count"] + self.smoothing
                    )
                else:
                    values = agg[stat]
                per_stat[stat] = {
                    str(k): float(v) for k, v in values.items() if pd.notna(v)
                }
            self.mapping_[name] = per_stat
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in self.columns:
            name = _key_name(col)
            keys = _extract_keys(df, col)
            for stat in self.stats:
                mapped = keys.map(self.mapping_[name][stat])
                out[self.column_name(col, stat)] = (
                    pd.to_numeric(mapped, errors="coerce")
                    .fillna(self.defaults_[stat])
                    .astype(float)
                )
        return out

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "columns": self.columns,
            "smoothing": self.smoothing,
            "stats": list(self.stats),
            "mapping": self.mapping_,
            "defaults": self.defaults_,
            "global_mean": self.global_mean_,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TargetEncoder":
        # Encoders serialized before the other statistics existed have no
        # "stats" key and a flat {column: {category: value}} mapping. They are
        # mean-only by definition, and a bundle on disk has to keep predicting
        # exactly what it predicted when it was written.
        stats = d.get("stats", ["mean"])
        enc = cls(d["columns"], d["smoothing"], stats)
        enc.global_mean_ = d["global_mean"]
        if "stats" in d:
            enc.mapping_ = {
                c: {s: dict(m) for s, m in per_stat.items()}
                for c, per_stat in d["mapping"].items()
            }
            enc.defaults_ = dict(d["defaults"])
        else:
            enc.mapping_ = {c: {"mean": dict(m)} for c, m in d["mapping"].items()}
            enc.defaults_ = {"mean": enc.global_mean_}
        return enc


class FrequencyEncoder:
    """Category -> how common it is (spec §5.2, v1 set A, the non-leaky encoder).

    Uses only ``X`` (never the target), so it needs no out-of-fold machinery: a
    category's frequency is not target-informed and cannot leak. It exists to make
    string columns usable by models that do not consume raw categoricals (e.g.
    XGBoost) without inventing a target-mean the way :class:`TargetEncoder` does.
    Unknown categories seen only at predict time map to ``0`` (unseen == frequency
    zero), which is a sane, learned-vocabulary fallback.
    """

    kind = "frequency"

    def __init__(self, columns: list[str | list[str]], normalize: bool = True):
        self.columns = _normalize_key_specs(columns)
        self.normalize = bool(normalize)
        self.mapping_: dict[str, dict[str, float]] = {}

    @property
    def output_columns(self) -> list[str]:
        return [f"{_key_name(c)}_freq" for c in self.columns]

    def fit(self, df: pd.DataFrame, y=None) -> "FrequencyEncoder":
        for col in self.columns:
            name = _key_name(col)
            counts = _extract_keys(df, col).value_counts(normalize=self.normalize)
            self.mapping_[name] = {str(k): float(v) for k, v in counts.items()}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in self.columns:
            name = _key_name(col)
            mapped = _extract_keys(df, col).map(self.mapping_[name])
            out[name + "_freq"] = mapped.fillna(0.0).astype(float)
        return out

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "columns": self.columns,
            "normalize": self.normalize,
            "mapping": self.mapping_,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FrequencyEncoder":
        enc = cls(d["columns"], d["normalize"])
        enc.mapping_ = {c: dict(m) for c, m in d["mapping"].items()}
        return enc


class OrdinalEncoder:
    """Ordered category -> its rank, from an order the caller states explicitly.

    For columns whose categories genuinely have an order (``small < medium <
    large``, education level, Likert scales) integer codes are the *right*
    encoding: one tree split at ``<= medium`` captures the concept, where
    :class:`FrequencyEncoder` would scramble the order. Like the frequency
    encoder it never touches ``y``, so it needs no out-of-fold machinery.

    The order is a required parameter, never inferred. ``pd.factorize`` orders by
    first appearance and ``.cat.codes`` on an unordered dtype orders
    lexicographically -- both would encode ``Large/Medium/Small`` as ``0/1/2``
    and look perfectly fine while doing it. Making the order an argument that is
    serialized with the encoder is the whole point of this class.

    Fit is strict, predict is lenient: a value present in the fit data but
    missing from the declared order is an error (a typo or a forgotten level,
    not something to paper over), while a category first seen at predict time
    maps to ``unknown`` -- ``-1`` by default, i.e. below every declared level, so
    a single split isolates it.
    """

    kind = "ordinal"

    def __init__(self, categories: dict[str, list], unknown: float = -1.0):
        self.categories = {str(c): [str(v) for v in levels] for c, levels in categories.items()}
        self.columns = list(self.categories)
        self.unknown = float(unknown)
        self.mapping_: dict[str, dict[str, float]] = {}

    def fit(self, df: pd.DataFrame, y=None) -> "OrdinalEncoder":
        for col, levels in self.categories.items():
            if not levels:
                raise ValueError(
                    f"column {col!r}: no level order given. Pass every level in "
                    f"increasing order, e.g. ['small', 'medium', 'large']; the "
                    f"column's values are {sorted(df[col].astype(str).dropna().unique())[:10]}."
                )
            dupes = {v for v in levels if levels.count(v) > 1}
            if dupes:
                raise ValueError(
                    f"column {col!r}: duplicate levels in the declared order: {sorted(dupes)}"
                )
            self.mapping_[col] = {v: float(i) for i, v in enumerate(levels)}
            seen = set(df[col].astype(str).dropna().unique())
            undeclared = sorted(seen - set(levels))
            if undeclared:
                raise ValueError(
                    f"column {col!r}: values present in the data but missing from the "
                    f"declared order: {undeclared}. Declared was {levels}. Add them in "
                    f"the right position (an ordinal encoding is only meaningful if the "
                    f"order is complete)."
                )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in self.columns:
            mapped = df[col].astype(str).map(self.mapping_[col])
            out[col + "_ord"] = mapped.fillna(self.unknown).astype(float)
        return out

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "columns": self.columns,
            "categories": self.categories,
            "unknown": self.unknown,
            "mapping": self.mapping_,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OrdinalEncoder":
        enc = cls(d["categories"], d["unknown"])
        enc.mapping_ = {c: dict(m) for c, m in d["mapping"].items()}
        return enc


class CategoricalEncoder:
    """A column handed to the models as a category, its level set fitted state (0074).

    The other encodings turn a category into a number. This one keeps it a
    category: ``<col>_cat`` is a pandas categorical whose levels are the values
    seen at fit, in sorted order, and the model layer declares every such column
    to the model as categorical (`models._make_model`). LightGBM, XGBoost and
    CatBoost then split on groups of levels rather than on an arbitrary order.

    The levels are learned and stored, not read off the rows at predict time: a
    category's codes are positions in its level list, so a batch holding a few of
    the levels would otherwise code the same value differently from the table the
    model was fitted on. A value missing at fit or first seen at predict is
    missing in the output; the models read missing as its own branch.

    Any column can be declared, a numeric one included: an integer code whose
    order means nothing is the case it exists for. Its levels are the values as
    text, so a code reads the same whether it arrives as ``7`` or ``"7"``.
    """

    kind = "categorical"

    def __init__(self, columns: list[str]):
        self.columns = [str(c) for c in columns]
        self.levels_: dict[str, list[str]] = {}

    @property
    def output_columns(self) -> list[str]:
        return [c + "_cat" for c in self.columns]

    @staticmethod
    def _text(values: pd.Series) -> pd.Series:
        return values.astype(str).where(values.notna())

    def fit(self, df: pd.DataFrame, y=None) -> "CategoricalEncoder":
        for col in self.columns:
            levels = sorted(self._text(df[col]).dropna().unique().tolist())
            if not levels:
                raise ValueError(f"column {col!r} has no values to take levels from")
            self.levels_[col] = levels
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in self.columns:
            text = self._text(df[col])
            text = text.where(text.isin(self.levels_[col]))  # unseen -> missing
            out[col + "_cat"] = pd.Categorical(text, categories=self.levels_[col])
        return out

    def to_dict(self) -> dict:
        return {"kind": self.kind, "columns": self.columns, "levels": self.levels_}

    @classmethod
    def from_dict(cls, d: dict) -> "CategoricalEncoder":
        enc = cls(d["columns"])
        enc.levels_ = {c: list(v) for c, v in d["levels"].items()}
        return enc


def fit_encoding(df, columns, method="target", *, y=None, folds=None,
                 smoothing: float = 10.0, normalize: bool = True,
                 categories: dict[str, list] | None = None, unknown: float = -1.0,
                 stats=("mean",)):
    """Structured, leakage-safe encoding tool (spec §5.2).

    The typed entry point the MCP ``fit_encoding`` tool wraps. Unlike the
    free-code escape hatch (:func:`~tabular_agent.transform.transform_features`),
    an encoder that *learns from the target* is only reachable here, where the
    per-fold discipline that prevents leakage is enforced structurally.

    Returns ``(train_features, final_encoder)``:

    - ``train_features`` — the encoded column(s) to **train** on. For
      ``method="target"`` these are **out-of-fold** (honest); for
      ``method="frequency"`` they are the ordinary transform (no leakage to
      guard against).
    - ``final_encoder`` — fit on **all** rows, to add to the
      :class:`~tabular_agent.pipeline.Pipeline` and apply at predict.

    ``method="target"`` requires ``y`` and ``folds``. ``method="frequency"``
    requires neither. ``method="ordinal"`` requires ``categories`` -- the level
    order per column -- and no target either; use it when the column's
    categories are genuinely ordered, frequency/target when they are nominal.
    ``method="categorical"`` keeps the column a category for the models to split
    on directly (:class:`CategoricalEncoder`).

    ``stats`` applies to ``method="target"`` only and defaults to the mean, i.e.
    target encoding as it has always been. Ask for more of
    :data:`TARGET_STATS` to get the group's spread, middle and size as
    additional columns; see :class:`TargetEncoder` for why only the mean is
    smoothed.
    """
    if method == "target":
        if y is None or folds is None:
            raise ValueError("method='target' requires both y and folds (per-fold "
                             "out-of-fold fitting is what keeps it leakage-safe).")
        oof, final = oof_target_encode(df, y, columns, folds, smoothing=smoothing,
                                       stats=stats)
        return oof, final
    if method == "frequency":
        enc = FrequencyEncoder(columns, normalize=normalize).fit(df)
        return enc.transform(df)[enc.output_columns], enc
    if method == "ordinal":
        if categories is None:
            raise ValueError("method='ordinal' requires categories={column: [level, ...]} "
                             "(the order is never inferred, see OrdinalEncoder).")
        missing = [c for c in columns if c not in categories]
        if missing:
            raise ValueError(f"method='ordinal' is missing a level order for: {missing}")
        enc = OrdinalEncoder({c: categories[c] for c in columns}, unknown=unknown).fit(df)
        new = [c + "_ord" for c in columns]
        return enc.transform(df)[new], enc
    if method == "categorical":
        enc = CategoricalEncoder(columns).fit(df)
        new = [c + "_cat" for c in columns]
        return enc.transform(df)[new], enc
    raise ValueError(
        f"unknown encoding method: {method!r} "
        "(use 'target', 'frequency', 'ordinal' or 'categorical')"
    )


def oof_target_encode(df, y, columns, folds, smoothing: float = 10.0, stats=("mean",)):
    y = np.asarray(y, dtype=float)
    template = TargetEncoder(columns, smoothing, stats)
    names = template.output_columns
    oof = pd.DataFrame(index=df.index)
    for name in names:
        oof[name] = np.nan
    positions = {name: oof.columns.get_loc(name) for name in names}
    for tr, va in folds:
        enc = TargetEncoder(columns, smoothing, stats).fit(df.iloc[tr], y[tr])
        transformed = enc.transform(df.iloc[va])
        for name in names:
            oof.iloc[va, positions[name]] = transformed[name].to_numpy()
    final = TargetEncoder(columns, smoothing, stats).fit(df, y)
    return oof, final
