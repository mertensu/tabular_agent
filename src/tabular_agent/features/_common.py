"""Shared helpers for stateful feature encoders."""

import numpy as np
import pandas as pd

#: Separator joining a multi-column group key into the single string a JSON
#: object can use as a name. A control character rather than ``"_"`` or ``"|"``
#: because it cannot appear in a category label, so ``("a_b", "c")`` and
#: ``("a", "b_c")`` stay distinct keys instead of colliding into one group.
_KEY_SEP = "\x1f"

def to_periods(values) -> np.ndarray:
    """The ordering column as floats that can be subtracted from one another.

    Every number this module produces is a *difference* of ordering values — how
    far a row sits from the observation it reads — so the ordering column has to
    support subtraction. Dates become days, numbers stay themselves, and anything
    else is refused here rather than producing a difference in unnamed units.

    Refusing is the point. A run ordered on a string month (``"2015-07"``) sorts
    correctly and subtracts to nonsense, and the nonsense would arrive as a
    plausible-looking float in an ``_ago`` column.

    **Known limitation: dates always become days, whatever their granularity.**
    That is right for a daily panel and awkward for a second-resolution event log,
    where an age reads ``0.00347`` and an hour has to be asked for as an offset of
    ``0.0417``. Nothing here is *wrong* — the arithmetic holds and the ``_ago``
    columns stay honest — but the numbers are unusable at that scale. The fix is
    a declared unit rather than an inferred one (inferring it from the data would
    make column values depend on the spacing that happened to be present), and it
    is not built. A numeric ordering column sidesteps it entirely: it keeps its
    own units, so a log indexed in epoch seconds already works in seconds.
    """
    s = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(s):
        # Divided by a timedelta rather than scaled from the integer
        # representation, because pandas may hand back datetime64 in seconds,
        # milliseconds, microseconds or nanoseconds depending on how the column
        # was built. Assuming one of them puts every age out by a factor of a
        # thousand, which is exactly the kind of plausible-looking wrong number
        # the `_ago` columns exist to avoid. `NaT` falls through as `NaN`.
        return (s.to_numpy() - np.datetime64("1970-01-01")) / np.timedelta64(1, "D")
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.to_numpy().astype(float)
    if pd.api.types.is_string_dtype(s) or s.dtype == object:
        # A date column read back from CSV is a string, which is the normal case
        # for every table this harness loads — refusing it outright would refuse
        # the datasets history exists for. **ISO 8601 only**, and deliberately:
        # `pd.to_datetime` left to guess reads "01/02/2015" as either the 1st of
        # February or the 2nd of January depending on the rest of the column, and
        # a silently transposed calendar is precisely the plausible-looking wrong
        # number this function exists to refuse.
        try:
            parsed = pd.to_datetime(s, format="ISO8601")
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"cannot measure age along this column: its values are text that is "
                f"not ISO 8601 dates ({exc}). History needs an ordering column it can "
                "subtract. An ambiguous format like '01/02/2015' is not guessed at "
                "here, because guessing wrong silently transposes days and months — "
                "convert it to a real date or a number first."
            ) from exc
        return (parsed.to_numpy() - np.datetime64("1970-01-01")) / np.timedelta64(1, "D")
    raise ValueError(
        f"cannot measure age along a column of dtype {s.dtype}: history needs an "
        "ordering column it can subtract, so it must be a date/datetime or a "
        "number. A sortable value that cannot be subtracted orders the rows "
        "correctly and still gives no meaning to the distance between two of them."
    )


def _as_datetime(values) -> pd.Series:
    """The ordering column as real datetimes, for calendar-unit grouping.

    :func:`to_periods` reduces the ordering column to subtractable floats, which is
    all a distance needs; a calendar-unit aggregate needs the timestamp itself so
    it can be floored to a day or a week. A numeric ordering column is refused
    here — "the third Tuesday" has no meaning for a plain integer index — rather
    than silently reinterpreted as an epoch offset.
    """
    s = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if pd.api.types.is_string_dtype(s) or s.dtype == object:
        # ISO 8601 only, for `to_periods`' reason: a guessed format transposes days
        # and months silently, and a whole-day aggregate on the wrong day is exactly
        # the plausible wrong number this refusal exists to avoid.
        try:
            return pd.to_datetime(s, format="ISO8601")
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"a calendar-unit aggregate needs a real date/datetime ordering "
                f"column, and this one is text that is not ISO 8601 ({exc}). Convert "
                "it to a datetime, or use a window family (trailing/forward) that "
                "counts rows instead of calendar units."
            ) from exc
    raise ValueError(
        "a calendar-unit aggregate (period family) needs a date/datetime ordering "
        f"column; this one is {s.dtype}. A numeric order has no calendar, so group "
        "with a trailing or forward window of rows instead, or set the whole-block "
        "unit 'block'."
    )


def _require_numeric_value(column: pd.Series, name: str) -> None:
    """Refuse a value column these windows would silently turn into missing values.

    Window statistics are arithmetic, and the encoders read their value through
    ``pd.to_numeric(errors="coerce")``: a text column would not fail, it would
    become NaN wherever a value is not a number, and the feature would quietly
    describe something else — a holiday code '0'/'a'/'b' counts only the '0's.
    Raised as ValueError so the agent gets a correction, not a crashed run.
    """
    if pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
        return
    raise ValueError(
        f"value column {name!r} has dtype {column.dtype}, and window statistics need "
        "numbers: its non-numeric values would silently become missing. Pass a "
        "numeric column (e.g. a 0/1 indicator for one level), or encode it first."
    )

def _require_ordered_folds(periods: np.ndarray, folds) -> None:
    """Refuse folds whose training side is not wholly earlier than its validation side.

    This is checked as a *property* of the index pairs rather than by trusting a
    flag, because the property is the thing that matters: freezing history at the
    end of the training fold only means anything if the training fold is a prefix
    in time.

    Under random k-fold it is not. A validation row's most recent stored
    observation is then whichever of its neighbours happened to land in the other
    fold, so the age it reports is an artifact of the seed — change the seed and
    both the value and its age change, and neither corresponds to any serving
    situation. At serving time history ends at one point for every row and ages
    grow smoothly across the horizon; random folds punch holes in history that no
    served frame will ever have. That is a different distribution rather than a
    noisier one, which is why this refuses instead of warning.
    """
    for i, (tr, va) in enumerate(folds):
        if len(tr) == 0 or len(va) == 0:
            continue
        latest_train = np.nanmax(periods[tr])
        earliest_val = np.nanmin(periods[va])
        if not latest_train < earliest_val:
            raise ValueError(
                f"history needs forward-chaining folds and fold {i + 1} is not one: it "
                f"trains on rows up to {latest_train:g} and validates from "
                f"{earliest_val:g}, so the training side is not wholly in the past. "
                "Stored history frozen at a training fold that is scattered through "
                "time reports an age that depends on the fold seed rather than on the "
                "data, and matches no serving contract. Build folds with "
                "make_folds(..., order=<the ordering column>), which is what a run "
                "split on that column already does."
            )
