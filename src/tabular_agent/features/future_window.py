"""Serving-legal windows over declared future-known covariates."""

import numpy as np
import pandas as pd

from ._common import _KEY_SEP, _as_datetime, _require_numeric_value, to_periods


#: What may be asked of a future-known covariate over a window (0091). Broader
#: than :data:`WINDOW_STATS` because there is no leakage tightrope here. Those
#: statistics summarise the *target's* past, where an extreme or a sum over a
#: short stretch is one draw of the thing being predicted wearing a summary's
#: name — the failure 0049 and 0072 are about. A future covariate is declared
#: *known* across the horizon, so an extreme or a total of it over the delivered
#: block is a fact the served model is handed, not a peek at the target. ``count``
#: is offered for the same honesty the hidden ``_count`` buys a history window: a
#: statistic over two observations and one over ninety are the same number under
#: the same name until the count separates them.
FUTURE_STATS = ("mean", "sum", "min", "max", "std", "count")

#: Calendar units a whole-period aggregate may key on. ``"block"`` is the whole
#: delivered serving block; the others floor the ordering timestamp so the group
#: is one calendar unit that never straddles a block boundary — the invariant
#: that keeps a forward-looking aggregate serving-legal (0091).
FUTURE_UNITS = ("hour", "day", "week", "month", "block")

#: Window families for :class:`FutureWindowEncoder`. ``period`` groups a whole
#: calendar unit (may look forward *within the delivered block*); ``trailing`` is
#: a causal rolling window that reaches back across the block start into the
#: covariate's stored past (0093); ``forward`` looks ahead of the row, bounded by
#: the block end. None of them crosses a series boundary.
FUTURE_FAMILIES = ("period", "trailing", "forward")


def _clean_future_aggregates(aggregates) -> list[dict]:
    """Validate and de-duplicate the aggregate specs, order preserved.

    Accepts what JSON hands back, so a tool call's ``{"family": "period", ...}``
    dicts arrive here and are normalised into a canonical shape: ``period`` keeps
    ``unit`` + ``stat``, ``trailing``/``forward`` keep an integer ``window`` +
    ``stat``. Everything else is refused here, loudly, rather than producing a
    column named for a window it never took.
    """
    cleaned: list[dict] = []
    for item in aggregates or ():
        if not isinstance(item, dict):
            raise ValueError(
                f"each aggregate is an object, got {item!r}. Write e.g. "
                "{'family': 'period', 'unit': 'day', 'stat': 'sum'} or "
                "{'family': 'trailing', 'window': 4, 'stat': 'mean'}."
            )
        family = str(item.get("family", "")).lower()
        if family not in FUTURE_FAMILIES:
            raise ValueError(
                f"unknown aggregate family {family!r}; pick from "
                f"{list(FUTURE_FAMILIES)}."
            )
        stat = str(item.get("stat", "mean")).lower()
        if stat not in FUTURE_STATS:
            raise ValueError(
                f"unknown statistic {stat!r}; pick from {list(FUTURE_STATS)}."
            )
        if family == "period":
            unit = str(item.get("unit", "")).lower()
            if unit not in FUTURE_UNITS:
                raise ValueError(
                    f"a 'period' aggregate needs a calendar unit; pick from "
                    f"{list(FUTURE_UNITS)}, got {unit!r}."
                )
            spec = {"family": "period", "unit": unit, "stat": stat}
        else:
            window = item.get("window")
            if window is None:
                raise ValueError(
                    f"a {family!r} aggregate needs a positive integer 'window' "
                    "(a number of rows within the delivered block)."
                )
            window = int(window)
            if window < 1:
                raise ValueError(
                    f"window must be a positive integer number of rows, got {window}."
                )
            spec = {"family": family, "window": window, "stat": stat}
        if spec not in cleaned:
            cleaned.append(spec)
    return cleaned


def _calendar_key(dt: pd.Series, unit: str) -> np.ndarray:
    """The ordering timestamp reduced to the calendar unit a period aggregate groups on."""
    if unit == "hour":
        return dt.dt.floor("h").to_numpy()
    if unit == "day":
        return dt.dt.floor("D").to_numpy()
    if unit == "week":
        return dt.dt.to_period("W").astype(str).to_numpy()
    if unit == "month":
        return dt.dt.to_period("M").astype(str).to_numpy()
    raise ValueError(f"no calendar key for unit {unit!r}")  # pragma: no cover


class FutureWindowEncoder:
    """Serving-legal windowed aggregates of a *future-known* covariate (0091).

    The exogenous counterpart to :class:`HistoryEncoder`, and the one it cannot
    reach. History aggregates the **target backward** — trailing windows frozen in
    the past, gated to be at least one horizon old, because the target is unknown
    across the horizon and a served row may read only its own past. A *future
    covariate* is the opposite case: the run's owner has declared (``future_known``,
    0091) that this column's values over the forecast horizon are available at
    issue time — a weather forecast, a planned promotion, a published price. So a
    statistic that looks **forward across the horizon** is not a leak; it is the
    standard, high-value forecasting family (M5, the Rossmann winner, Darts
    ``future_covariates``) that a purely backward tool structurally cannot express.

    **The block boundary is the invariant for looking forward.** Period and
    forward aggregates are keyed within one series and one *delivered serving
    block*, never crossing the block end: nothing after it is delivered. Trailing
    windows look backward, at the covariate's past, which is known, so they cross
    the block start (into stored values at predict time, 0093); nothing crosses a
    series boundary. A block is one stretch of the ordering
    column of length ``block_length`` (the forecast length), tiled backward from
    each series' end — because at serving the model is handed exactly one such
    block per series and must compute the same block-local statistic it computed
    in training. That, and nothing about the target, is what makes a forward-
    looking aggregate serving-legal: the target, and every training-only column,
    never enter the computation — only the declared covariate, the series key and
    the ordering column are read.

    **No freeze, so no fold loop.** :class:`HistoryEncoder` iterates folds to
    reproduce a serving freeze — a validation row must see only what a served row
    the same distance ahead would. This encoder has no freeze: the covariate is
    known across the block in training and at serving alike, so a block-local
    statistic is the *same computation* either side and carries no target
    information. It is fitted once and recomputed at predict time from the
    delivered frame — batch-dependent by construction, which is exactly why it is
    a lineage step and not a row-local ``transform_features`` (0011).

    Three families (:data:`FUTURE_FAMILIES`):

    * **period** — a whole calendar unit (``day``/``week``/…, or ``block`` for the
      whole delivered block), which *may look forward within the delivered block*.
      ``day_irr_sum``, ``day_t2m_max``, ``day_daylight_frac``.
    * **trailing** — a causal rolling window of ``window`` rows that reaches back
      across the block start (``roll4_t2m``, ``roll16_irr``). The covariate's past
      is known as well as its future, so the window is not cut where the block
      begins: in training it reads the rows before it, and at predict time it
      reads the series' last ``window - 1`` values, stored at fit (0093). The
      block start is an artefact of how forecasts are delivered, not a boundary
      of what is known about the covariate.
    * **forward** — a window of ``window`` rows starting at the row and running
      ahead, clipped at the block end (``next_3h_temp_mean``).

    **The realism caveat (0091), recorded so it is not forgotten.** Serving-legal
    under a contract that *delivers realised* future covariates (as a Kaggle test
    file does) is not the same as production-realistic: in operation a future
    covariate is a forecast issued at the cutoff whose quality decays with lead.
    Training honestly then needs the covariate *as it was known at each historical
    issue time*, not the realised values. This encoder builds the aggregates it is
    given; whether its inputs are realised or as-of-issue is a property of the data
    the owner supplied, and ``future_known`` is the owner asserting they are
    legitimately known.
    """

    kind = "future_window"

    def __init__(self, by, value: str, order: str, block_length: float | None,
                 aggregates=(), lookback: bool = True):
        self.by = [str(c) for c in by]
        #: Whether trailing windows reach back across the block start (0093).
        #: ``False`` only for encoders serialized before it existed, which reset
        #: there, so a bundle on disk keeps predicting what it predicted.
        self.lookback = bool(lookback)
        #: ``{series key: [periods, values]}``: the last ``window - 1`` covariate
        #: values per series at fit, which a trailing window at the start of a
        #: delivered block reads. Empty until fitted.
        self.tail_: dict[str, list[list[float]]] = {}
        #: Median spacing of the ordering column at fit, in periods. A stored tail
        #: is used only when it ends within 1.5 spacings of the delivered rows:
        #: older values are not the window's predecessors.
        self.spacing_: float | None = None
        self.value = str(value)
        self.order = str(order)
        #: `None` only when every aggregate is trailing: those cross block
        #: starts and never look for a block end.
        self.block_length = None if block_length is None else float(block_length)
        self.aggregates = _clean_future_aggregates(aggregates)
        if self.block_length is not None and self.block_length <= 0:
            raise ValueError(
                f"block_length must be positive, got {self.block_length:g}; it is "
                "the forecast length, the periods one delivered serving block covers."
            )
        blocked = sorted({s["family"] for s in self.aggregates if s["family"] != "trailing"})
        if self.block_length is None and blocked:
            raise ValueError(
                f"{' and '.join(blocked)} aggregates stop at the end of the delivered "
                "block, so they need its length: set TaskSpec.forecast_length to how "
                "many periods one forecast covers. Trailing windows do not need it."
            )
        if not self.aggregates:
            raise ValueError(
                "nothing to build: pass at least one aggregate, e.g. "
                "[{'family': 'period', 'unit': 'day', 'stat': 'sum'}]."
            )
        if self.value in self.by:
            raise ValueError(
                f"by={self.by} may not contain the covariate column {self.value!r}."
            )
        if self.value == self.order:
            raise ValueError(
                f"value and order are both {self.value!r}; a covariate cannot be its "
                "own ordering column."
            )

    @property
    def base_name(self) -> str:
        return "_".join([*self.by, self.value])

    @staticmethod
    def _column_name(base: str, spec: dict) -> str:
        if spec["family"] == "period":
            return f"{base}_{spec['unit']}_{spec['stat']}"
        tag = "roll" if spec["family"] == "trailing" else "fwd"
        return f"{base}_{tag}{spec['window']}_{spec['stat']}"

    @property
    def output_columns(self) -> list[str]:
        return [self._column_name(self.base_name, spec) for spec in self.aggregates]

    def _keys(self, df: pd.DataFrame) -> np.ndarray:
        """The series key per row, or a single constant series when ``by`` is empty."""
        if not self.by:
            return np.zeros(len(df), dtype=object)
        keys = df[self.by[0]].astype(str)
        for col in self.by[1:]:
            keys = keys + _KEY_SEP + df[col].astype(str)
        return keys.to_numpy()

    @property
    def _lookback_rows(self) -> int:
        """How many past values a trailing window can need beyond its own row."""
        windows = [s["window"] for s in self.aggregates if s["family"] == "trailing"]
        return max(windows) - 1 if windows and self.lookback else 0

    def _needs_calendar(self) -> bool:
        return any(
            s["family"] == "period" and s["unit"] != "block" for s in self.aggregates
        )

    def fit(self, df: pd.DataFrame, y=None) -> "FutureWindowEncoder":
        # Every aggregate is recomputed from the delivered frame at predict time.
        # The one thing stored is each series' most recent covariate values, for
        # trailing windows that reach back across the start of a delivered block.
        missing = [c for c in [*self.by, self.order, self.value] if c not in df.columns]
        if missing:
            raise ValueError(
                f"cannot build future-covariate windows: {missing} are not in this "
                "frame. The series key, the ordering column and the covariate are "
                "all read at fit and at predict time, so they have to exist in both."
            )
        _require_numeric_value(df[self.value], self.value)
        self.tail_ = {}
        periods = to_periods(df[self.order])
        steps = np.diff(np.unique(periods[np.isfinite(periods)]))
        self.spacing_ = float(np.median(steps)) if len(steps) else None
        keep = self._lookback_rows
        if keep:
            frame = pd.DataFrame({
                "k": self._keys(df), "p": periods,
                "v": pd.to_numeric(df[self.value], errors="coerce").to_numpy(dtype=float),
            }).dropna(subset=["p"]).sort_values(["k", "p"], kind="stable")
            for key, part in frame.groupby("k", sort=False):
                part = part.tail(keep)
                self.tail_[str(key)] = [part["p"].tolist(), part["v"].tolist()]
        return self

    def _recorded_past(self, known_past: pd.DataFrame | None) -> dict[str, list]:
        """``{series key: [periods, values]}`` from a caller's ``known_past`` frame."""
        if known_past is None:
            return {}
        missing = [c for c in [*self.by, self.order, self.value] if c not in known_past.columns]
        if missing:
            raise ValueError(
                f"known_past lacks {missing}: it has to carry the series key, the "
                f"ordering column and {self.value!r} for the periods before the "
                "delivered rows."
            )
        frame = pd.DataFrame({
            "k": self._keys(known_past), "p": to_periods(known_past[self.order]),
            "v": pd.to_numeric(known_past[self.value], errors="coerce").to_numpy(dtype=float),
        }).dropna(subset=["p"])
        return {str(k): [part["p"].to_numpy(), part["v"].to_numpy()]
                for k, part in frame.groupby("k", sort=False)}

    def _with_stored_past(self, work: pd.DataFrame,
                          known_past: pd.DataFrame | None = None) -> pd.DataFrame:
        """``work`` with each series' past prepended, or a refusal if it has a gap.

        The past is the caller's ``known_past`` where it has the period, else the
        tail stored at fit. Only values strictly before a series' first delivered
        row are read, and only the contiguous run that ends there. Prepended rows
        get negative ``_src`` so they can be dropped after the windows have read
        them.

        A series whose recorded past does not reach its first delivered row is
        refused (0095): its trailing windows would be computed over fewer periods
        than the model was trained on, and a short "open days in the last 14"
        reads as a closure. A series with nothing recorded before its first row is
        at its start, as it was in training, and needs no past.
        """
        need = self._lookback_rows
        if not need:
            return work
        supplied = self._recorded_past(known_past)
        first = work.groupby("_key")["_p"].min()
        parts, src, gaps = [work], -1, []
        for key, start in first.items():
            sources = [x for x in (supplied.get(str(key)), self.tail_.get(str(key))) if x]
            if not sources:
                continue
            p = np.concatenate([np.asarray(x[0], dtype=float) for x in sources])
            v = np.concatenate([np.asarray(x[1], dtype=float) for x in sources])
            before = p < start
            if not before.any():
                continue
            # First occurrence wins, so a supplied value replaces a stored one.
            p, idx = np.unique(p[before], return_index=True)
            v = v[before][idx]
            spacing = self.spacing_ if self.spacing_ else np.inf
            if start - p[-1] > 1.5 * spacing:
                gaps.append((key, p[-1], start))
                continue
            steps = np.diff(p)
            breaks = np.flatnonzero(steps > 1.5 * spacing)
            lo = breaks[-1] + 1 if len(breaks) else 0
            p, v = p[lo:][-need:], v[lo:][-need:]
            n = len(p)
            parts.append(pd.DataFrame({
                "_src": np.arange(src, src - n, -1), "_key": key, "_p": p, "_v": v,
            }))
            src -= n
        if gaps:
            raise ValueError(self._gap_message(gaps, need))
        if len(parts) == 1:
            return work
        ext = pd.concat(parts, ignore_index=True)
        return ext.sort_values(["_key", "_p", "_src"], kind="stable").set_index(
            "_src", drop=False)

    def _gap_message(self, gaps: list, need: int) -> str:
        key, last, start = gaps[0]

        def when(p):
            if self._order_is_date:
                t = pd.Timestamp("1970-01-01") + pd.Timedelta(days=float(p))
                return str(t.round("s").date() if t == t.normalize() else t.round("s"))
            return f"{p:g}"

        series = f"series {key!r}" if self.by else "the series"
        return (
            f"cannot compute the trailing windows over {self.value!r}: they need its "
            f"values on the {need} rows before each series' first delivered row, and for "
            f"{len(gaps)} series what this bundle recorded ends before that "
            f"({series}: last recorded {when(last)}, first delivered {when(start)}). "
            "A window over fewer rows than the model was trained on is a different "
            "feature, so it is not computed. Pass the values as "
            f"known_past=<rows with {[*self.by, self.order, self.value]}> covering at "
            f"least {need} rows per series before the first delivered row, or refit on rows "
            "that reach the forecast start."
        )

    def transform(self, df: pd.DataFrame,
                  known_past: pd.DataFrame | None = None) -> pd.DataFrame:
        """The windows for ``df``; ``known_past`` supplies the covariate's earlier values.

        ``known_past`` is only read by trailing windows, for periods before each
        series' first row in ``df``, and in preference to the tail stored at fit.
        It needs the series key, the ordering column and the covariate; nothing is
        predicted for its rows.
        """
        out = df.copy()
        # Dates (or ISO text read back from CSV) become days; only for messages.
        self._order_is_date = (self.order in df.columns
                               and not pd.api.types.is_numeric_dtype(df[self.order]))
        missing = [c for c in [*self.by, self.order, self.value] if c not in df.columns]
        if missing:
            raise ValueError(
                f"cannot look up future-covariate windows: {missing} are not in this "
                "frame. The series key, the ordering column and the covariate all "
                "have to exist at predict time as well as at fit time."
            )
        n = len(df)
        periods = to_periods(df[self.order])
        work = pd.DataFrame({
            "_src": np.arange(n),
            "_key": self._keys(df),
            "_p": periods,
            "_v": pd.to_numeric(df[self.value], errors="coerce").to_numpy().astype(float),
        }, index=np.arange(n))
        if self._needs_calendar():
            dt = _as_datetime(df[self.order])
            work["_dt"] = dt.to_numpy()
        # Stable sort by (series, ordering, source position). The source-position
        # tiebreaker keeps rows that share an ordering value — DST-fallback
        # duplicates, sub-unit ties — in the order they arrived rather than trusting
        # the timestamp to be unique, the same care `make_folds` and the research
        # builder take.
        work = work.sort_values(["_key", "_p", "_src"], kind="stable")

        # Block index within each series, tiled backward from the series end so the
        # newest block is 0 and matches the single block delivered at serving. A row
        # with no ordering value gets NaN and drops out of every group below.
        if self.block_length is None:  # trailing only: no block end is read
            work["_block"] = np.where(np.isnan(work["_p"].to_numpy()), np.nan, 0.0)
        else:
            gmax = work.groupby("_key")["_p"].transform("max").to_numpy()
            with np.errstate(invalid="ignore"):
                block = np.floor((gmax - work["_p"].to_numpy()) / self.block_length + 1e-9)
            work["_block"] = block
        past = self._with_stored_past(work, known_past) if self.lookback else work

        results: dict[str, pd.Series] = {}
        for spec in self.aggregates:
            name = self._column_name(self.base_name, spec)
            if spec["family"] == "period":
                if spec["unit"] == "block":
                    gkey = [work["_key"], work["_block"]]
                else:
                    gkey = [work["_key"], work["_block"],
                            _calendar_key(work["_dt"], spec["unit"])]
                results[name] = work["_v"].groupby(gkey, dropna=True).transform(spec["stat"])
            elif spec["family"] == "trailing":
                w, stat = spec["window"], spec["stat"]
                fn = lambda s, w=w, stat=stat: getattr(s.rolling(w, min_periods=1), stat)()
                if self.lookback:
                    # Per series only, across block starts, with the stored past
                    # in front of the delivered rows; then back to the real rows.
                    ext = past
                    rolled = ext["_v"].groupby(ext["_key"]).transform(fn)
                    results[name] = rolled[rolled.index >= 0]
                else:  # serialized before 0093: resets at every block start
                    bkey = [work["_key"], work["_block"]]
                    results[name] = work["_v"].groupby(bkey, dropna=True).transform(fn)
            else:  # forward: reverse, take a causal window, reverse back
                bkey = [work["_key"], work["_block"]]
                w, stat = spec["window"], spec["stat"]
                fn = lambda s, w=w, stat=stat: getattr(
                    s[::-1].rolling(w, min_periods=1), stat)()[::-1]
                results[name] = work["_v"].groupby(bkey, dropna=True).transform(fn)

        # Restore the caller's row order: results are indexed by `_src` (the
        # original position), so sorting the index back to 0..n-1 realigns every
        # column with `df` before it is written out.
        for name, series in results.items():
            out[name] = series.sort_index().to_numpy()
        return out

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "by": self.by,
            "value": self.value,
            "order": self.order,
            "block_length": self.block_length,
            "aggregates": [dict(spec) for spec in self.aggregates],
            "lookback": self.lookback,
            "tail": self.tail_,
            "spacing": self.spacing_,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FutureWindowEncoder":
        # `lookback` absent is an encoder written before 0093: its trailing windows
        # reset at the block start, and the model it ships with was trained on that.
        enc = cls(d["by"], d["value"], d["order"], d["block_length"],
                  d.get("aggregates", ()), lookback=d.get("lookback", False))
        enc.tail_ = {str(k): [list(v[0]), list(v[1])] for k, v in (d.get("tail") or {}).items()}
        enc.spacing_ = d.get("spacing")
        return enc


def fit_future_covariate_window(df, by, value, order, block_length, aggregates):
    """Serving-legal windowed aggregates of a future-known covariate (the tool entry).

    Returns ``(train_features, encoder)`` on the same contract as
    :func:`fit_history`: the frame is what the model may **train** on, the encoder
    is what runs at **predict**.

    **No fold loop, and that is the design rather than an omission** — the one
    place this departs from :func:`fit_history`. History iterates folds to freeze
    the target at each training prefix, because a validation row may see only the
    target's past. A future covariate is declared *known across the horizon*, so a
    block-local aggregate of it is the *same computation* in a training block and
    in the delivered serving block, reads no target, and leaks nothing. The
    training features are therefore just the encoder applied once to the whole
    frame — identical, column for column, to what replay produces at serving.
    """
    aggregates = _clean_future_aggregates(aggregates)
    if not aggregates:
        raise ValueError(
            "fit_future_covariate_window needs at least one aggregate, e.g. "
            "aggregates=[{'family': 'period', 'unit': 'day', 'stat': 'sum'}]."
        )
    encoder = FutureWindowEncoder(by, value, order, block_length, aggregates).fit(df)
    transformed = encoder.transform(df)
    features = transformed[encoder.output_columns]
    return features, encoder
