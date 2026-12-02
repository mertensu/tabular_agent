"""Past-only trailing window history encoder for ordered/forecast data."""

import numpy as np
import pandas as pd

from ._common import _KEY_SEP, _as_datetime, _require_numeric_value, _require_ordered_folds, to_periods

#: Most observations any one group may keep. A cap rather than a guideline: the
#: whole point of storing a tail is that the encoder's size depends on the number
#: of groups and this constant, never on how long the table is.
MAX_KEEP = 1000

#: What may be asked of a trailing window, and the menu is short on purpose.
#:
#: ``mean`` is the one the whole slice exists for. ``std`` says how settled the
#: group has been lately, which no other encoder can express. ``median`` is the
#: statistic that survives a spike, and 0050 is a record of a spike destroying a
#: model — the last open day before a holiday sold 53% above normal, and a mean
#: over a short window inherits that where a median shrugs it off.
#:
#: **``min``/``max`` are off the menu, for 0046's reason at a shorter range.** An
#: extreme over a trailing window is close to a single observation, and "a single
#: observation is not a summary" is exactly what 0049 was written about. **``sum``
#: is off it too**: it is ``count * mean`` and the count is emitted beside every
#: window already, so it is a column a model can form and does not need given.
WINDOW_STATS = ("mean", "std", "median")


def _clean_windows(windows) -> list[tuple[float, str]]:
    """``[(90, "mean"), ...]`` validated, de-duplicated, order preserved.

    Accepts what JSON hands back, so a tool call carrying ``[[90, "mean"]]``
    arrives here as nested lists and is treated the same as tuples.
    """
    cleaned: list[tuple[float, str]] = []
    for item in windows or ():
        try:
            length, stat = item
        except (TypeError, ValueError):
            raise ValueError(
                f"windows takes (length, statistic) pairs, got {item!r}. A length "
                "on its own does not say what to do with the observations in it — "
                f"write [({item!r}, 'mean')]."
            ) from None
        length = float(length)
        stat = str(stat)
        if length <= 0:
            raise ValueError(
                f"window lengths must be positive, got {length:g}. A window of zero "
                "spans nothing and a negative one runs into the future."
            )
        if stat not in WINDOW_STATS:
            raise ValueError(
                f"unknown window statistic {stat!r}; pick from {list(WINDOW_STATS)}. "
                "min/max and sum are deliberately absent — see WINDOW_STATS."
            )
        if (length, stat) not in cleaned:
            cleaned.append((length, stat))
    return cleaned


def _group_index(
    keys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group row positions by string key in one O(N log N) pass instead of O(G * N) scans."""
    n = len(keys)
    if n == 0:
        empty = np.empty(0, dtype=np.intp)
        return np.empty(0, dtype=object), empty, empty, empty
    codes, uniques = pd.factorize(keys, sort=False)
    order_idx = np.argsort(codes, kind="stable")
    sorted_codes = codes[order_idx]
    split_pts = np.flatnonzero(np.diff(sorted_codes)) + 1
    starts = np.empty(len(split_pts) + 1, dtype=np.intp)
    ends = np.empty(len(split_pts) + 1, dtype=np.intp)
    starts[0] = 0
    starts[1:] = split_pts
    ends[:-1] = split_pts
    ends[-1] = n
    group_codes = sorted_codes[starts]
    valid = group_codes >= 0
    return uniques[group_codes[valid]], order_idx, starts[valid], ends[valid]


class HistoryEncoder:
    """A group's own recent past, frozen at fit time and replayed as trailing windows.

    The fourth case, and the one the others cannot reach. :class:`TargetEncoder`
    and :class:`GroupStatsEncoder` summarise a group across *all* of its rows at
    once — the average, the spread — which throws away the order the rows came
    in. Nothing else in the vocabulary can say what level a group has been running
    at *lately*, because that is a statement about *when* as well as *how much*.

    What it stores, per group, is the tail of the series: the last ``keep``
    observations of ``value`` in ``order``. Bounded by construction — the
    encoder's size is (number of groups × ``keep``), never a function of how many
    rows the table has, which is what makes it storable in a lineage at all.

    **What it emits is always an average over a stretch, never the value of one
    row** (0072). That is the rule the whole class is organised around, and it has
    a price and a reason.

    A feature that is one row's value carries the noise of one row. Worse, in this
    encoder's fold geometry it does not stay one row's value: a *training* row
    reads its own fold's freeze, so across the folds the column takes thousands of
    values at ages spanning the whole table, while every *served* row reads the
    **final** freeze, so the column is one draw per group, constant for the whole
    horizon, with only its age moving. The model is fitted on a varying
    recent-value feature and served a frozen constant wearing the same name. Where
    that one draw lands on an unrepresentative period it is not idle but
    confidently wrong — measured at 0.014 rmspe on one dataset (the draw fell on a
    public holiday, and 98% of groups were shut) and 0.002 rmsle on another, each
    time against the table that would otherwise have shipped.

    A window has the same freeze and degrades gracefully instead: its left edge
    moves with the row, so each row averages its own stretch, and its ``_count``
    says how much it actually found.

    ``windows`` aggregate the stored tail rather than picking one point out of it.
    ``windows=[(90, "mean")]`` emits ``..._90_mean`` — the mean of every stored
    observation in ``[row - 90, row)`` — beside ``..._90_count``, how many
    observations that actually was.

    **The window is anchored at the row, never at the freeze point**, which is the
    single property that makes it worth building. A value anchored to the freeze is
    one draw shared by every served row, and 0050 is the record of that costing a
    working model two thirds of its score. ``[row - w, row)`` moves with the row,
    so each row averages its own stretch of the past.

    **The count is emitted with every window and is not optional.** A mean over
    two observations and a mean over ninety are the same number wearing the same
    name, and only one of them is a summary. A window that quietly averages two
    points on the rows that matter has collapsed back into the single draw this
    class exists to avoid, and the count is what makes that visible. It is emitted
    once per distinct window length, however many statistics that length was asked
    for.

    That is also the honest limit of the rule above: a window is only an average
    while it holds several observations. At exactly the forecast horizon it holds
    one — the freeze-point observation — which is the old ``_latest`` with extra
    arithmetic. The count says so; :func:`fit_history` refuses lengths below the
    horizon outright.

    **The right endpoint is strict.** The window ends *before* the row's own
    ordering value, so the row can never be inside its own summary. A self-included
    point in a mean over ninety is diluted to invisibility rather than showing up
    as a perfect correlation, so this cannot be left to the per-fold freeze the way
    a point lookup could (0048). A guarantee that only holds when the numbers are
    checked is not a guarantee.

    **Two families this class still knows how to compute and will not fit any
    more**: the last-known pair (``_latest`` / ``_latest_ago``) and true lags
    (``offsets`` → ``..._7_ago`` and its ``_exact`` flag). Both are one row's
    value, both are refused by :func:`fit_history` since 0072, and the machinery
    survives here for exactly one reason: **bundles written before that change must
    still load and predict.** An encoder restored by :meth:`from_dict` emits what
    it emitted when it was fitted, or the artifact silently produces a different
    column set than the model it serves was trained on (0055). Nothing new
    constructs them.

    Two properties worth stating, because they are why this is allowed where the
    obvious ``groupby().shift()`` is not:

    * **Batch independence.** The value comes from stored state, not from the
      frame in front of it. One row alone and a batch of a million get identical
      answers, because neither can see the other's rows. A ``shift()`` inside
      ``transform_features`` is batch-dependent by construction and 0011's
      stability check rejects it, correctly.
    * **The value column need not exist at predict time** — and for the target it
      never does. Only ``by`` and ``order`` are read at lookup. That is what makes
      a lag *of the target* expressible at all: it can only ever come from stored
      history, so there is no served frame it could be smuggled out of.
    """

    kind = "history"

    def __init__(self, by: list[str], value: str, order: str, offsets=(),
                 keep: int | None = None, windows=(), latest: bool | None = None):
        self.by = [str(c) for c in by]
        self.value = str(value)
        self.order = str(order)
        self.offsets = [float(o) for o in offsets]
        self.windows = _clean_windows(windows)
        #: Whether to emit the last-known pair. Defaults to "only when there is
        #: nothing else to emit", so a construction that predates 0072 — offsets
        #: alone, or nothing at all — still produces what it used to, while a
        #: windowed one does not acquire it. :meth:`from_dict` passes it
        #: explicitly, because a restored bundle's column set is not negotiable.
        self.latest = (
            bool(latest) if latest is not None else not (self.offsets or self.windows)
        )
        if not self.latest and not self.offsets and not self.windows:
            raise ValueError(
                "nothing to emit: no windows, no offsets, and latest=False. A "
                "history encoder needs at least one trailing window — see "
                "fit_history for why a single stored observation is no longer a "
                "feature this builds."
            )
        #: Distinct lengths in first-asked order — one count column each, not one
        #: per (length, statistic) pair, since the count is a property of the
        #: window and not of what was asked of it.
        self.window_lengths = list(dict.fromkeys(w for w, _ in self.windows))
        if not self.by:
            raise ValueError("by must name at least one column to group on")
        if self.value in self.by or self.order in self.by:
            raise ValueError(
                f"by={self.by} may not contain the value column {self.value!r} or the "
                "ordering column: grouping a series by its own timestamp gives one "
                "observation per group and no history at all"
            )
        if self.value == self.order:
            raise ValueError(
                f"value and order are both {self.value!r}; the history of a column "
                "against itself is the column"
            )
        if any(o <= 0 for o in self.offsets):
            raise ValueError(
                f"offsets must be positive, got {self.offsets}. An offset of zero is "
                "the row's own value and a negative one is the future."
            )
        # Enough tail to answer the furthest offset and fill the longest window,
        # assuming roughly one observation per unit of the ordering column.
        # Irregular series have to say so by passing `keep` — an assumption that is
        # wrong is better than a default that silently truncates, and the `_ago`
        # and `_count` columns show it when it happens.
        reach = max([*self.offsets, *self.window_lengths], default=0.0)
        self.keep = int(keep) if keep is not None else int(reach) + 1
        if not 1 <= self.keep <= MAX_KEEP:
            # A window longer than the cap is refused rather than quietly served
            # from a shortened tail. A window that spans a year and averages the
            # most recent 1000 observations of a series that has thousands is a
            # wrong number under a confident name, which is the failure this whole
            # area keeps producing.
            if keep is None and reach > MAX_KEEP:
                raise ValueError(
                    f"a reach of {reach:g} in {self.order!r} needs {int(reach) + 1} "
                    f"stored observations per group and the cap is {MAX_KEEP}. If the "
                    "series really is that dense, this is more history than an encoder "
                    "may carry; if it is sparser than one observation per unit — weekly "
                    "readings over a year-long window, say — pass keep explicitly to say "
                    "so, and the _count columns will show whether it was enough."
                )
            raise ValueError(f"keep must be between 1 and {MAX_KEEP}, got {self.keep}")
        self.history_: dict[str, list[list[float]]] = {}
        self.frozen_at_: float | None = None

    @property
    def base_name(self) -> str:
        return "_".join([*self.by, self.value])

    @property
    def output_columns(self) -> list[str]:
        names = []
        if self.latest:
            names += [f"{self.base_name}_latest", f"{self.base_name}_latest_ago"]
        for o in self.offsets:
            names += [f"{self.base_name}_{o:g}_ago", f"{self.base_name}_{o:g}_ago_exact"]
        for w, stat in self.windows:
            names.append(f"{self.base_name}_{w:g}_{stat}")
        for w in self.window_lengths:
            names.append(f"{self.base_name}_{w:g}_count")
        return names

    def _keys(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in [*self.by, self.order] if c not in df.columns]
        if missing:
            raise ValueError(
                f"cannot look up history: {missing} are not in this frame. The "
                "grouping columns and the ordering column are read at predict time "
                "as well as at fit time, so they have to exist in both."
            )
        keys = df[self.by[0]].astype(str)
        for col in self.by[1:]:
            keys = keys + _KEY_SEP + df[col].astype(str)
        return keys.to_numpy()

    def fit(self, df: pd.DataFrame, y=None) -> "HistoryEncoder":
        if self.value not in df.columns:
            raise ValueError(
                f"value column {self.value!r} is not in this frame; columns are "
                f"{list(df.columns)}"
            )
        _require_numeric_value(df[self.value], self.value)
        keys = self._keys(df)
        t = to_periods(df[self.order])
        values = pd.to_numeric(df[self.value], errors="coerce").to_numpy(dtype=float)
        valid = ~(np.isnan(t) | np.isnan(values))
        if not valid.any():
            self.history_ = {}
            self.frozen_at_ = None
            return self
        keys = keys[valid]
        t = t[valid]
        values = values[valid]
        # Stable sort by `t` first; stable grouping by key below preserves the exact
        # `t`-sorted (and tie-order) tail per group without per-group DataFrame slices.
        t_order = np.argsort(t, kind="stable")
        keys = keys[t_order]
        t = t[t_order]
        values = values[t_order]
        self.frozen_at_ = float(t[-1])

        uniques, order_idx, starts, ends = _group_index(keys)
        t_grouped = t[order_idx]
        v_grouped = values[order_idx]
        keep = self.keep
        self.history_ = {
            str(key): [
                t_grouped[max(s, e - keep):e].tolist(),
                v_grouped[max(s, e - keep):e].tolist(),
            ]
            for key, s, e in zip(uniques, starts, ends)
        }
        return self

    def _asof(self, keys: np.ndarray, t: np.ndarray, offset: float | None, grouped=None):
        """Most recent stored observation at or before ``t - offset``, and its age.

        ``offset=None`` means "the newest thing there is", which is the ``_last``
        pair. Age is always measured from **the row**, never from the anchor, so a
        lag that could not be answered exactly reports the distance to what it
        actually read rather than the distance it was asked for.
        """
        n = len(t)
        vals = np.full(n, np.nan)
        ages = np.full(n, np.nan)
        anchor = np.full(n, np.inf) if offset is None else t - offset
        uniques, order_idx, starts, ends = _group_index(keys) if grouped is None else grouped
        history = self.history_
        for key, s, e in zip(uniques, starts, ends):
            hist = history.get(str(key))
            if hist is None:
                continue
            ts = np.asarray(hist[0], dtype=float)
            vs = np.asarray(hist[1], dtype=float)
            rows = order_idx[s:e]
            idx = np.searchsorted(ts, anchor[rows], side="right") - 1
            found = idx >= 0
            if not found.any():
                continue
            picked = idx[found]
            hit_rows = rows[found]
            vals[hit_rows] = vs[picked]
            ages[hit_rows] = t[hit_rows] - ts[picked]
        # A row with no ordering value has no position to measure from, so it gets
        # nothing. Without this it would fall through `searchsorted`'s NaN-sorts-last
        # behaviour and quietly receive the newest observation in its group.
        nan_t = np.isnan(t)
        if nan_t.any():
            vals[nan_t] = np.nan
            ages[nan_t] = np.nan
        return vals, ages

    def _window_stats(self, keys: np.ndarray, t: np.ndarray, grouped=None) -> dict[str, np.ndarray]:
        """Aggregates of the stored tail over ``[row - w, row)``, per requested pair.

        Cumulative sums do the work: with the tail already sorted, the two ends of
        a window are one ``searchsorted`` each, and mean, count and standard
        deviation follow by subtraction. That is what keeps a window the same order
        of cost as a lag rather than a scan per row. ``median`` cannot be had that
        way and slices per unique ``(lo, hi)`` range.
        """
        n = len(t)
        wanted: dict[float, list[str]] = {w: [] for w in self.window_lengths}
        for w, stat in self.windows:
            wanted[w].append(stat)
        names = [f"{self.base_name}_{w:g}_{s}" for w, s in self.windows]
        names += [f"{self.base_name}_{w:g}_count" for w in self.window_lengths]
        out = {name: np.full(n, np.nan) for name in names}
        if not wanted or n == 0:
            return out

        need_std = any("std" in stats for stats in wanted.values())
        uniques, order_idx, starts, ends = _group_index(keys) if grouped is None else grouped
        history = self.history_
        base = self.base_name
        window_specs = [
            (
                w,
                "mean" in stats,
                "std" in stats,
                "median" in stats,
                out[f"{base}_{w:g}_count"],
                out.get(f"{base}_{w:g}_mean"),
                out.get(f"{base}_{w:g}_std"),
                out.get(f"{base}_{w:g}_median"),
            )
            for w, stats in wanted.items()
        ]

        for key, s, e in zip(uniques, starts, ends):
            hist = history.get(str(key))
            if hist is None:
                continue
            ts = np.asarray(hist[0], dtype=float)
            vs = np.asarray(hist[1], dtype=float)
            csum = np.empty(len(vs) + 1, dtype=float)
            csum[0] = 0.0
            np.cumsum(vs, out=csum[1:])
            if need_std:
                csq = np.empty(len(vs) + 1, dtype=float)
                csq[0] = 0.0
                np.cumsum(vs * vs, out=csq[1:])
            rows = order_idx[s:e]
            rt = t[rows]
            # `side="left"` on the right end is the strict endpoint: an observation
            # sharing the row's ordering value is not in the row's past, and letting
            # it in would put the row inside its own summary.
            hi = np.searchsorted(ts, rt, side="left")
            for w, want_mean, want_std, want_med, col_count, col_mean, col_std, col_med in window_specs:
                lo = np.searchsorted(ts, rt - w, side="left")
                count = (hi - lo).astype(float)
                filled = count > 0
                col_count[rows] = count
                if want_mean or want_std:
                    total = csum[hi] - csum[lo]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        mean = np.where(filled, total / np.where(filled, count, 1.0), np.nan)
                    if want_mean:
                        col_mean[rows] = mean
                if want_std:
                    pair = count > 1
                    sq = csq[hi] - csq[lo]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        var = (sq - count * mean * mean) / np.where(pair, count - 1.0, 1.0)
                    col_std[rows] = np.where(
                        pair, np.sqrt(np.maximum(var, 0.0)), np.nan
                    )
                if want_med:
                    med = np.full(len(rt), np.nan)
                    filled_idx = np.flatnonzero(filled)
                    if len(filled_idx):
                        cache: dict[tuple[int, int], float] = {}
                        for i in filled_idx:
                            span = (int(lo[i]), int(hi[i]))
                            m = cache.get(span)
                            if m is None:
                                m = float(np.median(vs[span[0]:span[1]]))
                                cache[span] = m
                            med[i] = m
                    col_med[rows] = med

        # Same reason as `_asof`: a row with no ordering value has no window to
        # take, and `searchsorted` would otherwise hand it an empty one at the end
        # of the tail — a count of 0 reading as "this group had nothing to say"
        # when the truth is that the row never asked.
        nan_t = np.isnan(t)
        if nan_t.any():
            for arr in out.values():
                arr[nan_t] = np.nan
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        keys = self._keys(df)
        t = to_periods(df[self.order])
        grouped = _group_index(keys)
        if self.latest:
            last, last_age = self._asof(keys, t, None, grouped=grouped)
            out[f"{self.base_name}_latest"] = last
            out[f"{self.base_name}_latest_ago"] = last_age
        for o in self.offsets:
            v, a = self._asof(keys, t, o, grouped=grouped)
            out[f"{self.base_name}_{o:g}_ago"] = v
            exact = np.where(np.isnan(a), np.nan, np.isclose(a, o).astype(float))
            out[f"{self.base_name}_{o:g}_ago_exact"] = exact
        for name, values in self._window_stats(keys, t, grouped=grouped).items():
            out[name] = values
        return out

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "by": self.by,
            "value": self.value,
            "order": self.order,
            "offsets": self.offsets,
            "keep": self.keep,
            # Pairs go out as lists so the round trip through JSON is the identity;
            # `_clean_windows` takes them back in either shape.
            "windows": [[w, s] for w, s in self.windows],
            "latest": self.latest,
            "history": self.history_,
            "frozen_at": self.frozen_at_,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "HistoryEncoder":
        # `windows` absent is a bundle written before this existed, and it loads as
        # what it was: last-known and offsets, no windows.
        #
        # `latest` absent is the same situation and the default must be `True`
        # rather than the constructor's `None`: every bundle written before 0072
        # emitted the pair unconditionally, so resolving it from the offsets and
        # windows here would hand back an encoder that produces *fewer columns
        # than the model it is loaded for was trained on*. That is a KeyError at
        # predict time on an artifact that used to work — 0055's failure, and the
        # reason this line is not `d.get("latest")`.
        enc = cls(d["by"], d["value"], d["order"], d.get("offsets", ()), d["keep"],
                  d.get("windows", ()), latest=d.get("latest", True))
        enc.history_ = {str(k): [list(v[0]), list(v[1])] for k, v in d["history"].items()}
        enc.frozen_at_ = d.get("frozen_at")
        return enc


def fit_history(df, by, value, order, *, folds, keep=None,
                forecast_horizon: float | None = None, windows=()):
    """A group's recent past as trailing windows, frozen per fold (the tool entry point).

    Returns ``(train_features, final_encoder)`` on the same contract as
    :func:`fit_encoding` and :func:`fit_group_stats`: the frame is what the model
    may **train** on, the encoder is what runs at **predict**.

    **The fold loop here looks like** :func:`fit_group_stats`'s **and is not the
    same thing, and the difference is load-bearing.** That one iterates folds to
    exclude *the row's own contribution* from a statistic it would otherwise be
    inside — which a strictly backward lag cannot suffer from at any group size,
    since the row at ``t`` only ever reads ``t - k``. This one iterates folds to
    reproduce *the serving horizon*: each fold's history is frozen at the end of
    its training prefix, so a validation row reads exactly what a served row at
    the same distance would read, and the score measures a model that can
    actually be deployed.

    The consequence for anyone extending this: fitting on "all rows outside the
    validation fold" would satisfy the older rule and be a straight future leak
    here, because *last known* is defined relative to the fitting set. Put a later
    block in that set and the newest observation comes from the future.

    Expect the feature to look **weaker** than a naive backward lag. It is
    supposed to. The gap between the two numbers is the size of the lie, not the
    size of the loss.

    **``windows`` is required, and single-row features are not built here** — no
    lags, no last-known pair (0072). Both are the value of one row, and one row's
    value carries one row's noise; a trailing average over the same stretch does
    not. The failure is not hypothetical arithmetic: this encoder's own freeze
    turns a single stored observation into a per-group **constant** across the
    whole served horizon, while the same column varies freely in training, and two
    datasets priced that at 0.014 and 0.002 against the table that would otherwise
    have shipped.

    What a lag was reached for is still expressible, and usually better: put the
    structure in the **key** and average over the stretch. "Sales on the same
    weekday a year ago" is ``by=[store, weekday]`` with a 364-length window, which
    is what the Rossmann winner's own feature set does, rather than an offset of
    364 that reads one day.

    ``windows`` are gated on ``forecast_horizon``. A row ``d`` ahead of the freeze
    has stored history only up to ``row - d``, so a window of ``w`` covers
    ``[row - w, row - d]`` and is **empty for every served row** when ``w < d``. At
    exactly the horizon it holds the freeze-point observation alone, which is the
    single draw this function exists to refuse, and the ``_count`` column says so.

    Under forward chaining the first block is validated by nothing, so those rows
    keep ``NaN`` — the same gap out-of-fold target encoding leaves, for the same
    reason.
    """
    windows = _clean_windows(windows)
    if not windows:
        raise ValueError(
            "fit_history needs at least one window, e.g. windows=[(90, 'mean')]. "
            "The last-known value and true lags are no longer fitted: both are one "
            "row's value, and this encoder's freeze makes a single stored "
            "observation a per-group constant for every row you predict while it "
            "varies across the folds you train on. Ask for a trailing average over "
            "the stretch instead — and if you wanted a seasonal lag, put the season "
            "in `by` and take a window over it."
        )
    if windows:
        if forecast_horizon is None:
            raise ValueError(
                f"windows={[(f'{w:g}', s) for w, s in windows]} need the task to "
                "declare how far ahead it forecasts. Set TaskSpec.forecast_horizon "
                "to the gap between the end of history and the earliest row you are "
                "asked to predict, in the ordering column's units. Without it there "
                "is no way to tell a window that spans real history from one that "
                "lands entirely in the gap and is empty for every row."
            )
        short = sorted({w for w, _ in windows if w < forecast_horizon})
        if short:
            raise ValueError(
                f"window lengths {[f'{w:g}' for w in short]} are shorter than the "
                f"declared forecast horizon of {forecast_horizon:g}. Stored history "
                "stops one horizon before the earliest row you predict, so a window "
                "that short covers only the gap and would be empty for every served "
                f"row. Use lengths longer than {forecast_horizon:g} — comfortably "
                "longer, or the window holds the freeze-point observation alone."
            )

    periods = to_periods(df[order])
    _require_ordered_folds(periods, folds)

    template = HistoryEncoder(by, value, order, (), keep, windows, latest=False)
    names = template.output_columns
    oof = pd.DataFrame(index=df.index)
    for name in names:
        oof[name] = np.nan
    positions = {name: oof.columns.get_loc(name) for name in names}
    for tr, va in folds:
        # `df.iloc[tr]` is the training *prefix* under forward chaining, which
        # `_require_ordered_folds` has already established. That is the freeze
        # point, and it is the whole mechanism.
        fold_enc = HistoryEncoder(by, value, order, (), keep, windows,
                                   latest=False).fit(df.iloc[tr])
        transformed = fold_enc.transform(df.iloc[va])
        for name in names:
            oof.iloc[va, positions[name]] = transformed[name].to_numpy()
    return oof, template.fit(df)
