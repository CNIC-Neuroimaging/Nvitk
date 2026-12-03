"""
Analysis-frame operations: declarative row filters and derived columns.

Description
-----------
Pure-pandas building blocks shared by the Statmodels GUI and by notebooks. Two families:

``FilterRule`` / :func:`apply_filter_rules`
    A declarative, serializable description of a row filter (keep/exclude a set of levels, compare
    against a threshold, keep a numeric range, or drop Tukey-fence outliers). Rules compose: they are
    applied in order against the *same* frame, and each one reports how many rows it removed. A rule
    whose column is absent from the frame is **skipped and reported**, never treated as "drop
    everything": that is what lets a saved filter set survive a reload that changes the column set.

``DerivedColumn`` / :func:`apply_derived_columns`
    Named columns computed from existing ones, either by a canned transform (``log``, ``zscore``, ...)
    or by a free-form expression over the frame. They are materialized as real columns so they work
    everywhere a measurement does: as a formula LHS/RHS, as a plot axis, and as a filter target.

Both dataclasses round-trip through ``to_dict`` / ``from_dict`` so a GUI session can be saved to JSON.

Numerical conventions
---------------------
Out-of-domain inputs to ``log`` / ``sqrt`` / ``inverse`` become ``NaN``, never ``±inf``. Infinities
survive :func:`~nvitk.stats.mixedlm.fit_or_load_mixedlm`'s ``dropna`` and turn a whole fit into NaN
parameters with no error; ``NaN`` is dropped and counted in the fit metadata instead.
"""

from __future__ import annotations

# Dependencies
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from nvitk.core.logger import Logger

log = Logger()

# Comparison operators accepted by ``FilterRule(kind="compare")``.
FILTER_OPS = (">", ">=", "<", "<=", "==", "!=", "contains", "equals")

# Tukey fence multiplier used by the IQR outlier filter.
DEFAULT_IQR_K = 1.5

# Derived-column and measurement-alias names must be valid Python identifiers: ``fit_or_load_mixedlm``
# sanitizes every column through ``_safe_col``, so ``log(pi)`` would silently become ``log_pi_`` in the
# model frame and stop matching the analysis frame.
IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# Row filters
#: Relative tolerance for ``==`` / ``!=`` on a float column. Typing "3.8" must match a stored
#: 3.7999999999999998, and no measurement in this toolkit is meaningful to nine significant digits.
EQUALITY_RTOL = 1e-9


def comparable_text(series: pd.Series) -> pd.Series:
    """
    *series* as text for a string comparison, without the spurious ``.0`` on whole numbers.

    ``astype(str)`` renders a float column's ``0`` as ``"0.0"`` and a visit id read as a number as
    ``"4.0"``, so ``contains 4`` and ``equals 0`` (typed the way anybody types them) matched
    nothing. Integral values are rendered as integers here; everything else keeps its own repr.
    """
    text = series.astype(str)
    num = pd.to_numeric(series, errors="coerce")
    if not num.notna().any():
        return text
    integral = num.notna() & (num == num.round())
    if not integral.any():
        return text
    return text.mask(integral, num.round().astype("Int64").astype(str))


def _numeric_equality_mask(series: pd.Series, raw: str) -> pd.Series | None:
    """
    Boolean mask of ``series == raw`` compared as *numbers*, or ``None`` when that is not possible.

    ``None`` means one of the two sides is not numeric, and the caller should fall back to a text
    comparison. Within the numeric path the comparison is by closeness rather than by identity: a
    column holding 0.1 + 0.2 is not equal to the 0.3 someone typed, and nobody means that.
    """
    num = pd.to_numeric(series, errors="coerce")
    if not num.notna().any():
        return None
    try:
        target = float(raw)
    except (TypeError, ValueError):
        return None
    values = num.to_numpy(dtype=float, na_value=np.nan)
    close = np.isclose(values, target, rtol=EQUALITY_RTOL, atol=0.0, equal_nan=False)
    return pd.Series(close & ~np.isnan(values), index=series.index)


def apply_row_filter(df: pd.DataFrame, column: str, op: str, value: str) -> pd.DataFrame:
    """
    Filter *df* to rows where *column* satisfies *op* against *value*.

    ``>`` / ``>=`` / ``<`` / ``<=`` are always numeric. ``==`` / ``!=`` / ``equals`` compare as
    numbers when the column and the typed value both are, and as text otherwise: comparing them as
    text throughout is what made ``!= 0`` keep every zero, since ``str(0.0)`` is ``"0.0"`` and that
    is not the string ``"0"``. ``contains`` is a substring test by nature and stays textual, over
    the rendering :func:`comparable_text` produces.

    A missing value fails every comparison except ``!=``, where it passes: a row with no value is
    not equal to the thing being excluded, and dropping it would silently discard rows the
    filter was never about.

    Returns *df* unchanged if *column* is missing or blank.
    """
    if df.empty or not column or column not in df.columns:
        return df
    series = df[column]
    op = (op or "==").strip()
    raw = value.strip()

    if op in {">", ">=", "<", "<="}:
        num = pd.to_numeric(series, errors="coerce")
        try:
            threshold = float(raw)
        except ValueError:
            return df.iloc[0:0]
        if op == ">":
            mask = num > threshold
        elif op == ">=":
            mask = num >= threshold
        elif op == "<":
            mask = num < threshold
        else:
            mask = num <= threshold
        return df.loc[mask.fillna(False)]

    if op == "contains":
        return df.loc[comparable_text(series).str.contains(raw, case=False, na=False, regex=False)]

    # ``equals`` is the case-insensitive spelling of ``==``; both take the numeric path when they
    # can, so the level list and the typed value agree on what "0" means.
    numeric = _numeric_equality_mask(series, raw)
    if op == "!=":
        if numeric is not None:
            # Missing values pass: they are not the value being excluded.
            return df.loc[~numeric]
        return df.loc[comparable_text(series) != raw]
    if numeric is not None:
        return df.loc[numeric]
    text = comparable_text(series)
    if op == "equals":
        return df.loc[text.str.lower() == raw.lower()]
    return df.loc[text == raw]


def apply_iqr_filter(
    df: pd.DataFrame,
    column: str,
    *,
    k: float = DEFAULT_IQR_K,
    by: str | None = None,
) -> pd.DataFrame:
    """
    Drop rows whose *column* value falls outside the Tukey fences ``[Q1 - k·IQR, Q3 + k·IQR]``.

    With *by* set, the fences are computed within each level of that column. That is the meaningful
    scope for image measurements, whose magnitude depends on the region: a global fence is driven by
    the spread *between* regions rather than within them, so it misses real outliers inside each
    region and (when one region sits far from the rest) can discard that region wholesale. Rows
    with a missing value are kept; dropping them is the fit's job, not the filter's.
    """
    if df.empty or column not in df.columns:
        return df
    values = pd.to_numeric(df[column], errors="coerce")
    if not values.notna().any():
        return df

    def fence_mask(series: pd.Series) -> pd.Series:
        """Boolean mask of rows inside the Tukey fences of *series* (NaN kept)."""
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        if pd.isna(q1) or pd.isna(q3):
            return pd.Series(True, index=series.index)
        iqr = q3 - q1
        if iqr <= 0:  # degenerate spread: nothing is an outlier by this rule
            return pd.Series(True, index=series.index)
        lo, hi = q1 - k * iqr, q3 + k * iqr
        return series.isna() | series.between(lo, hi)

    if by and by in df.columns:
        mask = pd.Series(True, index=df.index)
        for _, idx in df.groupby(by, sort=False).groups.items():
            mask.loc[idx] = fence_mask(values.loc[idx])
    else:
        mask = fence_mask(values)
    return df.loc[mask]


def _apply_values_rule(df: pd.DataFrame, column: str, values: Sequence[str], exclude: bool) -> pd.DataFrame:
    """Keep (or, with *exclude*, drop) rows whose *column* level is listed in *values*."""
    wanted = {str(v) for v in values}
    if not wanted:
        return df
    hit = df[column].astype(str).isin(wanted)
    return df.loc[~hit] if exclude else df.loc[hit]


def _apply_range_rule(
    df: pd.DataFrame, column: str, low: float | None, high: float | None,
    *, keep_na: bool = False, outside: bool = False,
) -> pd.DataFrame:
    """
    Keep rows whose numeric *column* value lies in ``[low, high]`` (either bound may be open).

    With *outside*, the band is what gets dropped instead: rows below *low* **or** above *high*
    survive. That is the tails-only question ("show me the subjects this measurement is extreme
    in"), which is otherwise two mutually exclusive rules that no sequence of ANDed filters can
    express, since each rule sees the previous one's output.

    ``keep_na`` decides what a missing value means. By default it fails, which is right for a
    measurement: a row with no value cannot be shown to be inside the range. It is wrong for a
    metric that is only *defined* on some rows: a junction residual exists on the parent vessel
    and nowhere else, so failing the NaNs would drop every vessel that was never checked. The IQR
    rule already keeps NaN for the same reason. It applies to both directions: a missing value is
    no more outside the band than it is inside it.
    """
    num = pd.to_numeric(df[column], errors="coerce")
    if outside:
        # Union, not the complement of the inside mask: the complement would sweep in the NaNs,
        # which *keep_na* is there to decide about.
        mask = pd.Series(False, index=df.index)
        if low is not None:
            mask |= num < float(low)
        if high is not None:
            mask |= num > float(high)
        if low is None and high is None:
            mask = pd.Series(True, index=df.index)
    else:
        mask = pd.Series(True, index=df.index)
        if low is not None:
            mask &= num >= float(low)
        if high is not None:
            mask &= num <= float(high)
    mask = mask.fillna(False)
    if keep_na:
        mask |= num.isna()
    return df.loc[mask]


@dataclass(frozen=True)
class FilterRule:
    """
    One declarative row filter over a single column.

    Parameters
    ----------
    column : str
        Column the rule is anchored to.
    kind : {"values", "compare", "range", "iqr"}
        ``values``  keep/exclude an explicit set of levels (the vessel-exclusion case);
        ``compare`` apply *op* / *value* through :func:`apply_row_filter`;
        ``range``   keep rows inside ``[low, high]``, or outside it with *outside*;
        ``iqr``     drop Tukey-fence outliers, optionally per level of *by*.
    enabled : bool
        Disabled rules are kept (so the UI can toggle them) but contribute no filtering.
    """

    column: str
    kind: str
    # kind="compare"
    op: str = "=="
    value: str = ""
    # kind="values"
    values: tuple[str, ...] = ()
    exclude: bool = False
    # kind="range"
    low: float | None = None
    high: float | None = None
    #: Keep the tails instead of the band: rows below *low* or above *high*.
    outside: bool = False
    #: Treat a missing value as passing rather than failing. For a metric defined on
    #: only some rows, failing the NaNs would drop everything that was never checked.
    keep_na: bool = False
    # kind="iqr"
    k: float = DEFAULT_IQR_K
    by: str | None = None
    enabled: bool = True

    def label(self) -> str:
        """Short human-readable description, used as the chip text in the GUI."""
        if self.kind == "values":
            shown = list(self.values)[:4]
            more = len(self.values) - len(shown)
            body = ", ".join(shown) + (f", +{more}" if more > 0 else "")
            sign = "∉" if self.exclude else "∈"
            return f"{self.column} {sign} {{{body}}}"
        if self.kind == "compare":
            return f"{self.column} {self.op} {self.value}"
        if self.kind == "range":
            lo = "−∞" if self.low is None else f"{float(self.low):.4g}"
            hi = "+∞" if self.high is None else f"{float(self.high):.4g}"
            if self.outside:
                parts = []
                if self.low is not None:
                    parts.append(f"{self.column} < {lo}")
                if self.high is not None:
                    parts.append(f"{self.column} > {hi}")
                return " or ".join(parts) if parts else f"{self.column} (any)"
            return f"{lo} ≤ {self.column} ≤ {hi}"
        if self.kind == "iqr":
            scope = f"per {self.by}" if self.by else "global"
            return f"IQR {self.column} (k={float(self.k):g}, {scope})"
        return f"{self.column} [{self.kind}]"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict (tuples become lists)."""
        return {
            "column": self.column,
            "kind": self.kind,
            "op": self.op,
            "value": self.value,
            "values": list(self.values),
            "exclude": bool(self.exclude),
            "low": self.low,
            "high": self.high,
            "outside": bool(self.outside),
            "keep_na": bool(self.keep_na),
            "k": float(self.k),
            "by": self.by,
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FilterRule":
        """Rebuild a rule from :meth:`to_dict` output, tolerating missing keys."""
        return cls(
            column=str(data.get("column") or ""),
            kind=str(data.get("kind") or "compare"),
            op=str(data.get("op") or "=="),
            value=str(data.get("value") or ""),
            values=tuple(str(v) for v in (data.get("values") or ())),
            exclude=bool(data.get("exclude", False)),
            low=None if data.get("low") is None else float(data["low"]),
            high=None if data.get("high") is None else float(data["high"]),
            outside=bool(data.get("outside", False)),
            keep_na=bool(data.get("keep_na", False)),
            k=float(data.get("k", DEFAULT_IQR_K)),
            by=(str(data["by"]) if data.get("by") else None),
            enabled=bool(data.get("enabled", True)),
        )


def apply_filter_rules(
    df: pd.DataFrame,
    rules: Sequence[FilterRule],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Apply *rules* to *df* in order, reporting the effect of each.

    Parameters
    ----------
    df : pandas.DataFrame
        Frame to filter. Never mutated.
    rules : sequence of FilterRule
        Applied left to right; each sees the output of the previous one.

    Returns
    -------
    (filtered, report)
        *report* has one entry per rule: ``{"rule", "n_before", "n_after", "removed", "skipped",
        "reason"}``. A rule referencing a column that is not in the frame is skipped with
        ``reason="column not in frame"`` and removes nothing: a saved filter set must not silently
        empty a frame whose columns changed.
    """
    out = df
    report: list[dict[str, Any]] = []
    for rule in rules:
        entry: dict[str, Any] = {
            "rule": rule,
            "n_before": int(len(out)),
            "n_after": int(len(out)),
            "removed": 0,
            "skipped": False,
            "reason": "",
        }
        if not rule.enabled:
            entry.update(skipped=True, reason="disabled")
            report.append(entry)
            continue
        if not rule.column or rule.column not in out.columns:
            entry.update(skipped=True, reason="column not in frame")
            report.append(entry)
            log.debug("Filter skipped: column %r not in frame.", rule.column)
            continue

        if rule.kind == "values":
            out = _apply_values_rule(out, rule.column, rule.values, rule.exclude)
        elif rule.kind == "compare":
            out = apply_row_filter(out, rule.column, rule.op, rule.value)
        elif rule.kind == "range":
            out = _apply_range_rule(
                out, rule.column, rule.low, rule.high,
                keep_na=bool(rule.keep_na), outside=bool(rule.outside),
            )
        elif rule.kind == "iqr":
            by = rule.by if (rule.by and rule.by in out.columns) else None
            out = apply_iqr_filter(out, rule.column, k=float(rule.k), by=by)
        else:
            entry.update(skipped=True, reason=f"unknown kind {rule.kind!r}")
            report.append(entry)
            continue

        entry["n_after"] = int(len(out))
        entry["removed"] = entry["n_before"] - entry["n_after"]
        report.append(entry)
    return out, report


def filtered_columns(rules: Sequence[FilterRule]) -> set[str]:
    """Columns touched by at least one enabled rule (used to badge table headers)."""
    return {r.column for r in rules if r.enabled and r.column}


# Column types
#: ``key -> (menu label, one-line effect)``. A column's dtype is not cosmetic: patsy and R decide
#: whether a term is a slope or a set of contrasts from it, so ``visit`` stored as 1/2/3 enters a
#: model as a *linear trend in visit number* unless it is made a factor.
COLUMN_TYPES: dict[str, tuple[str, str]] = {
    "auto": ("Auto (as loaded)", "Clear the override and use the dtype the frame was built with."),
    "numeric": ("Numeric (continuous)", "One slope per unit. Unparseable values become NaN."),
    "factor": ("Factor (categorical)", "One contrast per level, against the first."),
    "integer": ("Integer", "Whole numbers, still continuous in a model."),
    "boolean": ("Boolean", "True/False from 0/1, yes/no, true/false."),
    "text": ("Text", "Plain strings; excluded from numeric summaries and plots."),
}

_TRUE_TOKENS = frozenset({"1", "true", "t", "yes", "y", "si", "sí"})
_FALSE_TOKENS = frozenset({"0", "false", "f", "no", "n"})


def cast_column(series: pd.Series, kind: str) -> pd.Series:
    """
    Recast one column to *kind*, one of :data:`COLUMN_TYPES`.

    Casting never raises on bad cells: a value that will not convert becomes missing, because the
    alternative (failing the whole frame because one row holds ``"n/a"``) is worse than losing
    that row from the model. The count of newly-missing cells is the caller's to report.

    ``factor`` goes through ``str`` before ``category`` so that a numerically-coded factor (visit
    1/2/3, APOE allele counts) gets levels ``"1"``/``"2"``/``"3"`` rather than a numeric
    categorical, which patsy would still treat as a number.

    Examples
    --------
    >>> cast_column(pd.Series([1, 2, 3]), "factor").dtype.name
    'category'
    >>> list(cast_column(pd.Series(["yes", "no"]), "boolean"))
    [True, False]
    """
    kind = str(kind).strip().lower()
    if kind in {"", "auto"}:
        return series
    if kind == "numeric":
        return pd.to_numeric(series, errors="coerce")
    if kind == "integer":
        return pd.to_numeric(series, errors="coerce").round().astype("Int64")
    if kind == "text":
        return series.astype("string")
    if kind == "factor":
        text = series.astype("string")
        return text.where(text.notna(), pd.NA).astype("category")
    if kind == "boolean":
        token = series.astype("string").str.strip().str.lower()
        truthy = token.isin(_TRUE_TOKENS)
        falsy = token.isin(_FALSE_TOKENS)
        known = truthy | falsy
        return truthy.where(known, pd.NA).astype("boolean")
    raise ValueError(f"Unknown column type {kind!r}. Known: {', '.join(COLUMN_TYPES)}.")


def _as_factor_preserving_order(series: "pd.Series") -> "pd.Categorical":
    """
    Coerce *series* to a pandas Categorical **without disturbing an existing level order**.

    ``pd.Categorical(series.astype(str))`` re-derives the categories by sorting, so a column whose
    reference level was deliberately set (the first category is what patsy and R contrast against
) silently reverts to alphabetical. That is invisible in the frame and only shows up as the
    wrong baseline in the coefficient table.

    Categories are stringified because R wants character levels, keeping their order; the rare
    collision (``1`` and ``"1"`` becoming one level) is de-duplicated rather than raising.
    """
    import pandas as pd

    if isinstance(series.dtype, pd.CategoricalDtype):
        ordered: list[str] = []
        for category in series.cat.categories:
            text = str(category)
            if text not in ordered:
                ordered.append(text)
        return pd.Categorical(series.astype(str), categories=ordered)
    return pd.Categorical(series.astype(str))


def factors_for_r(df: pd.DataFrame, *, columns: Sequence[str] = ()) -> pd.DataFrame:
    """
    A copy of *df* whose factors mean the same thing in R as in the rest of the toolkit.

    Two corrections, both invisible in the frame itself and visible only in the coefficient table:

    **Ordered categoricals are flattened.** R applies ``contr.poly`` to an ordered factor, so a
    binned column crosses over and comes back as ``gr_plaque.L`` / ``.Q`` / ``.C``: orthogonal
    polynomial *trend* contrasts, named after nothing that appears in the data, instead of one
    contrast per level against the reference. :func:`cut_into_bins` marks its result ordered so that
    patsy takes the lowest bin as the baseline and plots keep the bins in sequence; neither of those
    needs the ordering to survive into R, where its only effect is to change the contrast scheme out
    from under the panel's reference-level control.

    **Named *columns* are coerced to factors**, level order preserved: ``mmrm`` rejects a character
    repeated or subject variable outright, and lme4 would read a numeric subject id as a covariate.

    Level order is what carries the reference: both patsy and R contrast against a factor's *first*
    level, which is what makes :func:`set_reference_level` a reordering rather than formula surgery.
    """
    out = df.copy()
    for column in out.columns:
        series = out[column]
        if isinstance(series.dtype, pd.CategoricalDtype) and series.dtype.ordered:
            # astype(str) renders missing values as "nan", which is not among the categories and so
            # lands back as NaN: the levels are exactly the ones that were declared.
            out[column] = pd.Categorical(
                series.astype(str), categories=[str(c) for c in series.cat.categories]
            )
    for column in columns:
        if column and column in out.columns:
            out[column] = _as_factor_preserving_order(out[column])
    return out


def merge_levels(
    series: pd.Series,
    mapping: Sequence[tuple[str, str]],
    *,
    unmapped: str = "keep",
) -> pd.Categorical:
    """
    Pool levels of a categorical column into fewer groups.

    The categorical counterpart of :func:`cut_into_bins`. A six-level APOE genotype spends five
    degrees of freedom on contrasts nobody asked for and puts four subjects in ``E2/E2``; folding it
    to ``E4_carrier`` / ``E2_carrier`` / ``E3E3`` asks the question being posed, with
    groups large enough to estimate.

    Parameters
    ----------
    mapping : sequence of (level, group)
        Source level -> new group name. A level may appear once; the caller's validation catches
        duplicates before this is reached.
    unmapped : str
        ``"keep"`` leaves an unlisted level under its own name; the safe default, since a level
        that appears after the definition was written is then visible rather than silently pooled.
        ``"drop"`` makes it missing. Any other string becomes a catch-all group of that name.

    Returns
    -------
    pandas.Categorical
        Categories ordered as the groups were first named in *mapping*, so the first group is the
        model's reference unless one is set explicitly.

    Examples
    --------
    >>> s = pd.Series(["E3/E4", "E4/E4", "E3/E3", "E2/E3"])
    >>> list(merge_levels(s, [("E3/E4", "E4c"), ("E4/E4", "E4c")], unmapped="other"))
    ['E4c', 'E4c', 'other', 'other']
    """
    lookup = {str(level): str(group) for level, group in mapping}
    text = series.astype("string")

    def recode(value: Any) -> Any:
        if pd.isna(value):
            return pd.NA
        key = str(value)
        if key in lookup:
            return lookup[key]
        if unmapped == "keep":
            return key
        if unmapped == "drop":
            return pd.NA
        return unmapped

    recoded = text.map(recode).astype("string")

    # Order: the groups in the order they were named, then anything kept, then a catch-all last,
    # so the definition's first group is the reference and stray levels never displace it.
    ordered: list[str] = []
    for _level, group in mapping:
        if str(group) not in ordered:
            ordered.append(str(group))
    for value in recoded.dropna().unique():
        if str(value) not in ordered:
            ordered.append(str(value))
    return pd.Categorical(recoded, categories=ordered)


def set_reference_level(series: pd.Series, level: str) -> pd.Series:
    """
    Make *level* the first category of *series*, so models contrast every other level against it.

    Both patsy and R take a factor's **first** level as the treatment reference, so reordering the
    categories is all it takes: no formula surgery, no ``C(x, Treatment(...))`` that would have to
    be written differently for statsmodels and for lme4. Reordering is also lossless: no value
    changes, only the order the levels are declared in.

    A non-categorical series is converted first, because "reference level" has no meaning for a
    float. A *level* not present is refused rather than silently ignored: a reference that does not
    exist would leave the model contrasting against whatever happened to sort first.
    """
    text = series.astype("string")
    levels = [str(v) for v in pd.unique(text.dropna())]
    if str(level) not in levels:
        raise ValueError(
            f"{level!r} is not a level of this column. Present: {', '.join(sorted(levels)[:12])}"
            f"{'…' if len(levels) > 12 else ''}."
        )
    ordered = [str(level), *sorted(v for v in levels if v != str(level))]
    return pd.Categorical(text, categories=ordered, ordered=False)


def apply_reference_levels(
    df: pd.DataFrame, references: Mapping[str, str]
) -> tuple[pd.DataFrame, list[str]]:
    """Apply a ``{column: reference level}`` map, returning the frame and any problems as notes."""
    if not references:
        return df, []
    out = df
    notes: list[str] = []
    for column, level in references.items():
        if column not in out.columns or not str(level):
            continue
        try:
            recoded = set_reference_level(out[column], str(level))
        except ValueError as exc:
            notes.append(f"{column}: {exc}")
            continue
        if out is df:
            out = df.copy()
        out[column] = recoded
    return out, notes


def apply_column_types(
    df: pd.DataFrame, types: Mapping[str, str]
) -> tuple[pd.DataFrame, list[str]]:
    """
    Apply a ``{column: kind}`` map to *df*.

    Returns the frame and a list of human-readable notes: one per cast that lost values, so the
    UI can say "12 cells became missing" instead of leaving the user to notice a shrunken model.
    """
    if not types:
        return df, []
    out = df
    notes: list[str] = []
    for column, kind in types.items():
        if column not in out.columns or str(kind).lower() in {"", "auto"}:
            continue
        before = int(out[column].notna().sum())
        try:
            cast = cast_column(out[column], kind)
        except ValueError as exc:
            notes.append(str(exc))
            continue
        if out is df:
            out = df.copy()
        out[column] = cast
        lost = before - int(cast.notna().sum())
        if lost:
            notes.append(
                f"{column} → {COLUMN_TYPES.get(kind, (kind, ''))[0]}: {lost} value(s) "
                f"became missing."
            )
    return out, notes


def ensure_unique_columns(df: pd.DataFrame, *, context: str = "frame") -> pd.DataFrame:
    """
    Return *df* with string column names and no duplicates, on a fresh index.

    pandas tolerates two columns of the same name; polars and R both reject it outright, so a frame
    that is merely awkward in pandas becomes a hard failure the moment it crosses into either, with
    a message ("Polars dataframes require unique string names for columns") that says nothing about
    which column is at fault.

    Duplicates keep their first occurrence, since that is the one a formula referring to the name
    would have resolved to in pandas. Non-string names are stringified.
    """
    out = df
    names = [str(c) for c in out.columns]
    if list(out.columns) != names:
        out = out.copy()
        out.columns = names

    duplicated = [name for name, count in pd.Series(names).value_counts().items() if count > 1]
    if duplicated:
        log.warning(
            "Dropped duplicate column(s) from the %s, keeping the first of each: %s.",
            context,
            ", ".join(sorted(duplicated)),
        )
        out = out.loc[:, ~out.columns.duplicated(keep="first")]

    if not out.index.is_unique or not isinstance(out.index, pd.RangeIndex):
        out = out.reset_index(drop=True)
    return out


# Derived columns
def _zscore(series: pd.Series) -> pd.Series:
    """Standardize to zero mean / unit SD, ignoring NaN; constant input yields NaN."""
    num = pd.to_numeric(series, errors="coerce")
    sd = num.std(skipna=True)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.nan, index=series.index, dtype=float)
    return (num - num.mean(skipna=True)) / sd


def _numeric(series: pd.Series) -> pd.Series:
    """Coerce to float, turning non-numeric entries into NaN."""
    return pd.to_numeric(series, errors="coerce")


def _center(series: pd.Series) -> pd.Series:
    """Subtract the mean, ignoring NaN: the ``age_at_mri`` -> ``age_c`` transform.

    Centering leaves a regression's slope untouched and moves its intercept to the
    sample mean, which is what makes an intercept (and any lower-order term under
    an interaction) interpretable. Unlike :func:`_zscore` it does not rescale, so
    the coefficient stays in the covariate's own units.
    """
    num = _numeric(series)
    return num - num.mean(skipna=True)


#: Two-sided tail fraction clipped by the ``winsorize`` transform (0.5 % each side).
WINSOR_TAIL = 0.005


def _winsorize(series: pd.Series, tail: float = WINSOR_TAIL) -> pd.Series:
    """Clip at the *tail* / 1 − *tail* quantiles; a column with ≤ 5 distinct values is left as is.

    The guard keeps a score or a count with a handful of levels from having its top level pulled
    in, which would change what the level means rather than tame an outlier.
    """
    num = _numeric(series)
    if num.nunique(dropna=True) <= 5:
        return num
    lo, hi = num.quantile([tail, 1.0 - tail])
    return num.clip(lo, hi)


# Out-of-domain inputs are masked to NaN *before* the transform, so no entry can produce ±inf.
TRANSFORMS: dict[str, Callable[[pd.Series], pd.Series]] = {
    "log": lambda s: np.log(_numeric(s).where(_numeric(s) > 0)),
    "log1p": lambda s: np.log1p(_numeric(s).where(_numeric(s) > -1)),
    "sqrt": lambda s: np.sqrt(_numeric(s).where(_numeric(s) >= 0)),
    "center": _center,
    "zscore": _zscore,
    "inverse": lambda s: 1.0 / _numeric(s).where(_numeric(s) != 0),
    "rank": lambda s: _numeric(s).rank(method="average"),
    "winsorize": _winsorize,
}

TRANSFORM_LABELS: dict[str, str] = {
    "log": "log (natural)",
    "log1p": "log1p",
    "sqrt": "square root",
    "center": "centre (x − mean)",
    "zscore": "z-score",
    "inverse": "inverse (1/x)",
    "rank": "rank",
    "winsorize": "winsorize (clip 0.5 / 99.5 %)",
}

# Names an expression may reference beyond the frame's own columns. Everything else (including
# builtins) is unavailable; see :func:`evaluate_expression`.
_SAFE_NAMESPACE: dict[str, Any] = {
    "log": np.log,
    "log1p": np.log1p,
    "log10": np.log10,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "sign": np.sign,
    "clip": np.clip,
    "where": np.where,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "center": _center,
    "mean": np.nanmean,
    "std": np.nanstd,
    "median": np.nanmedian,
    "pi": np.pi,
    "e": np.e,
    "zscore": _zscore,
    "rank": lambda s: _numeric(pd.Series(s)).rank(method="average"),
    "winsorize": lambda s, tail=WINSOR_TAIL: _winsorize(pd.Series(s), tail),
}


def default_derived_name(source: str, transform: str) -> str:
    """Conventional name for a canned transform, e.g. ``("pi", "log") -> "log_pi"``.

    Centering is the exception: a centred covariate is conventionally suffixed, so
    ``("age", "center")`` gives ``age_c`` (the name the analysis frames already
    use), rather than ``center_age``.
    """
    if transform == "center":
        return f"{source}_c"
    return f"{transform}_{source}"


# Binned categorical columns
def parse_cut_points(text: str) -> tuple[float, ...]:
    """
    Parse a comma/space separated list of interior cut points, e.g. ``"0, 25, 100"``.

    Raises
    ------
    ValueError
        If a token is not a number, or the points are not strictly increasing: overlapping or
        repeated edges would make the bin a value falls into ambiguous.
    """
    tokens = [t for t in re.split(r"[,;\s]+", str(text or "").strip()) if t]
    if not tokens:
        raise ValueError("Enter at least one cut point.")
    points: list[float] = []
    for token in tokens:
        try:
            points.append(float(token))
        except ValueError as exc:
            raise ValueError(f"{token!r} is not a number.") from exc
    if any(b <= a for a, b in zip(points, points[1:])):
        raise ValueError("Cut points must be strictly increasing.")
    return tuple(points)


def default_bin_labels(n_bins: int, prefix: str) -> tuple[str, ...]:
    """``("cp0", "cp1", ...)`` for *n_bins* bins: the ``tacsctot_group`` convention."""
    return tuple(f"{prefix}{i}" for i in range(int(n_bins)))


def default_bin_name(source: str) -> str:
    """Conventional name for a binned column, mirroring ``tacsctot`` -> ``tacsctot_group``."""
    return f"{source}_group"


def bin_interval_labels(cut_points: Sequence[float], *, right: bool = True) -> list[str]:
    """
    Human-readable interval for each bin, e.g. ``["<= 0", "(0, 25]", "(25, 100]", "> 100"]``.

    The bins are always bracketed by ±∞, so every finite value lands in exactly one of them and
    nothing is silently dropped for being off the end of the scale.
    """
    points = list(cut_points)
    if not points:
        return []
    out: list[str] = []
    lo_op, hi_op = ("≤", ">") if right else ("<", "≥")
    out.append(f"{lo_op} {points[0]:g}")
    for lo, hi in zip(points, points[1:]):
        out.append(f"({lo:g}, {hi:g}]" if right else f"[{lo:g}, {hi:g})")
    out.append(f"{hi_op} {points[-1]:g}")
    return out


def suggest_cut_points(
    series: pd.Series,
    *,
    method: str,
    n_bins: int = 4,
    exclude_at_or_below: float | None = None,
    keep_excluded_group: bool = True,
) -> tuple[float, ...]:
    """
    Propose interior cut points for *series*.

    The result is meant to be written into the definition as explicit numbers, not recomputed on
    every load: cut points derived live from the data would shift whenever a filter changed, so the
    same named group would mean different things between two fits.

    Zero inflation
    --------------
    Quantiles of a zero-inflated column are mostly zero. A plaque volume where 45% of subjects have
    none puts the 33rd *and* 67th percentile at 0, so "tertiles" collapses to a single cut point and
    silently produces two groups instead of three: the tertiles are of the whole cohort, not of the
    subjects who have plaque. *exclude_at_or_below* takes the quantiles over the values
    above a threshold instead, which is nearly always the intended question, and
    *keep_excluded_group* then keeps the threshold itself as the first cut point so the excluded
    rows form their own reference group rather than being merged into the lowest tertile.

    Parameters
    ----------
    method : {"quantile", "equal_width"}
    n_bins : int
        Number of bins wanted **among the included values**; ``n_bins - 1`` interior cut points come
        from the distribution, plus the threshold when *keep_excluded_group* is set.
    exclude_at_or_below : float or None
        Hold values ``<= this`` out of the quantile / range computation. ``0.0`` is the common case.
    keep_excluded_group : bool
        Emit the threshold as an extra, lowest cut point so the held-out rows keep their own bin.

    Raises
    ------
    ValueError
        If the column is empty, or is too concentrated to yield *n_bins* distinct groups: the
        message names the exclusion option, since that is usually the fix.
    """
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        raise ValueError("The column has no numeric values to derive cut points from.")
    n_bins = max(2, int(n_bins))

    threshold = None if exclude_at_or_below is None else float(exclude_at_or_below)
    if threshold is not None:
        values = values[values > threshold]
        if values.empty:
            raise ValueError(
                f"Every value is at or below {threshold:g}, so there is nothing left to split."
            )

    if method == "quantile":
        quantiles = [i / n_bins for i in range(1, n_bins)]
        points = [float(values.quantile(q)) for q in quantiles]
    elif method == "equal_width":
        lo, hi = float(values.min()), float(values.max())
        step = (hi - lo) / n_bins
        points = [lo + step * i for i in range(1, n_bins)]
    else:
        raise ValueError(f"Unknown cut-point method {method!r}.")

    # Round to something a person would type, then drop duplicates a skewed column can produce.
    rounded = sorted({float(f"{p:.4g}") for p in points})
    if threshold is not None:
        # A point rounded onto (or below) the threshold would duplicate the threshold cut and make
        # an empty bin; the collapse check below then reports the real problem.
        rounded = [p for p in rounded if p > threshold]

    if len(rounded) < len(points):
        detail = (
            f"{len(points)} cut point(s) for {n_bins} bins collapsed to {len(rounded)} distinct "
            f"value(s) — the column is too concentrated"
        )
        if threshold is None:
            raise ValueError(
                f"{detail}. If it is zero-inflated, tick 'exclude values at or below' so the "
                "quantiles are taken over the non-zero values only."
            )
        raise ValueError(f"{detail} above {threshold:g} for {n_bins} bins. Ask for fewer bins.")
    if not rounded:
        raise ValueError("Could not derive distinct cut points from this column.")

    if threshold is not None and keep_excluded_group:
        rounded = [threshold, *rounded]
    return tuple(rounded)


def binarize_series(
    series: pd.Series, *, threshold: float, op: str = "gt"
) -> pd.Series:
    """
    Collapse a continuous column to 0/1 either side of *threshold*.

    The degenerate case of :func:`cut_into_bins`, kept separate because the answer wanted is a
    number rather than a label: "has any plaque at all" is a covariate you multiply by a
    coefficient, where ``plaque_group`` is a factor that spends a contrast per level.

    Parameters
    ----------
    op : {"gt", "ge", "lt", "le"}
        Which side scores **1**: ``gt`` is ``value > threshold`` (so at-or-below becomes 0), ``le``
        is its mirror image. ``ge`` / ``lt`` move the boundary itself to the other group.

    Returns
    -------
    pandas.Series
        Float 0.0 / 1.0, with missing input left missing, not an integer dtype, so a row with no
        value is dropped by a fit rather than silently counted as a zero.
    """
    values = pd.to_numeric(series, errors="coerce")
    cut = float(threshold)
    if op == "gt":
        hit = values > cut
    elif op == "ge":
        hit = values >= cut
    elif op == "lt":
        hit = values < cut
    elif op == "le":
        hit = values <= cut
    else:
        raise ValueError(f"Unknown binarize comparison {op!r}.")
    return hit.astype(float).where(values.notna())


#: Comparison that scores 1 for ``kind="binarize"``, and how to say it in a sentence.
BINARIZE_OPS: dict[str, str] = {
    "gt": "> threshold → 1   (at or below → 0)",
    "ge": "≥ threshold → 1   (below → 0)",
    "lt": "< threshold → 1   (at or above → 0)",
    "le": "≤ threshold → 1   (above → 0)",
}

#: Symbol for each comparison, for compact labels.
BINARIZE_SYMBOLS: dict[str, str] = {"gt": ">", "ge": "≥", "lt": "<", "le": "≤"}


def cut_into_bins(
    series: pd.Series,
    cut_points: Sequence[float],
    labels: Sequence[str],
    *,
    right: bool = True,
) -> pd.Series:
    """
    Bin a continuous *series* into an **ordered** categorical.

    The bins are ``(-inf, c0]``, ``(c0, c1]``, ..., ``(cn, +inf)`` when *right* is true, so a value
    equal to a cut point falls in the lower bin, which is what makes "exactly 0" its own group when
    ``0`` is the first cut point.

    Ordered rather than plain categorical: patsy then treats the first label as the reference level
    and plots keep the bins in their natural sequence rather than alphabetically.
    """
    values = pd.to_numeric(series, errors="coerce")
    edges = [-np.inf, *[float(c) for c in cut_points], np.inf]
    binned = pd.cut(values, bins=edges, labels=list(labels), right=bool(right), ordered=True)
    return pd.Series(binned, index=series.index)


def bin_counts(series: pd.Series, spec: "DerivedColumn") -> pd.Series:
    """Rows falling in each bin of *spec*, in bin order: the preview that makes cut points checkable."""
    binned = cut_into_bins(series, spec.cut_points, spec.bin_labels(), right=spec.right)
    return binned.value_counts().reindex(spec.bin_labels()).fillna(0).astype(int)


def evaluate_expression(df: pd.DataFrame, expression: str) -> pd.Series:
    """
    Evaluate *expression* against *df*'s columns and return the resulting series.

    The expression is compiled and evaluated with ``__builtins__`` stripped and a namespace holding
    only the frame's columns plus :data:`_SAFE_NAMESPACE`. That blocks the obvious mistakes
    (``__import__``, ``open``) but is **not** a sandbox: an expression is code the user typed, and
    should be treated with the same trust as the rest of the session. Expressions restored from a
    config file that the user did not author must be confirmed before evaluation.

    Raises
    ------
    ValueError
        If the expression is blank, fails to compile/evaluate, or does not produce a value that can
        be aligned to *df*'s index.
    """
    text = str(expression or "").strip()
    if not text:
        raise ValueError("Expression is empty.")

    namespace: dict[str, Any] = dict(_SAFE_NAMESPACE)
    namespace.update({str(c): df[c] for c in df.columns})
    try:
        value = eval(compile(text, "<derived>", "eval"), {"__builtins__": {}}, namespace)  # noqa: S307
    except Exception as exc:
        raise ValueError(f"{type(exc).__name__}: {exc}") from exc

    if isinstance(value, pd.Series):
        return value.reindex(df.index)
    if np.isscalar(value):
        return pd.Series(value, index=df.index)
    arr = np.asarray(value)
    if arr.ndim == 1 and len(arr) == len(df):
        return pd.Series(arr, index=df.index)
    raise ValueError(
        f"Expression produced a {type(value).__name__} that does not align with the frame "
        f"({len(df)} rows)."
    )


@dataclass(frozen=True)
class DerivedColumn:
    """
    A column computed from the analysis frame.

    Parameters
    ----------
    name : str
        Output column name. Must be a valid identifier; see :data:`IDENTIFIER_RE`.
    kind : {"transform", "expression", "bins", "binarize", "merge", "visits"}
        ``transform`` applies :data:`TRANSFORMS`\\ ``[transform]`` to *source*;
        ``expression`` evaluates *expression* via :func:`evaluate_expression`;
        ``bins`` cuts *source* into an ordered categorical at *cut_points*, the
        ``tacsctot`` -> ``tacsctot_group`` pattern;
        ``binarize`` collapses *source* to numeric 0/1 either side of *threshold*, the
        ``plaque_vol`` -> ``has_plaque`` pattern;
        ``merge`` pools levels of a categorical *source* into fewer groups via *mapping*, the
        ``apoe`` -> ``E4_carrier`` / ``E2_carrier`` / ``E3E3`` pattern;
        ``visits`` summarises a visit family (``plaque_v1`` ... ``plaque_v4``) per subject (change,
        AUC, slope...) via :func:`nvitk.stats.visit_series.visit_series_values`.
    mapping : tuple of (level, group)
        For ``kind="merge"``: which source level goes into which new group. Stored as pairs rather
        than a dict so the definition round-trips through JSON with a stable order.
    unmapped : str
        What happens to a level not named in *mapping*: ``"keep"`` leaves it under its own name,
        ``"drop"`` makes it missing, or any other string is used as a catch-all group label.
    cut_points : tuple of float
        Interior cut points for ``kind="bins"``. The bins are bracketed by ±∞, so ``(0, 25, 100)``
        gives four groups: ``<= 0``, ``(0, 25]``, ``(25, 100]``, ``> 100``.
    labels : tuple of str
        Explicit bin labels. When empty, ``label_prefix`` + index is used.
    threshold : float
        For ``kind="binarize"``: the boundary between the 0 and 1 groups.
    binarize_op : {"gt", "ge", "lt", "le"}
        For ``kind="binarize"``: which side of *threshold* scores 1. See :data:`BINARIZE_OPS`.
    """

    name: str
    kind: str = "transform"
    source: str = ""
    transform: str = ""
    expression: str = ""
    # kind="bins"
    cut_points: tuple[float, ...] = ()
    labels: tuple[str, ...] = ()
    label_prefix: str = "g"
    right: bool = True
    # kind="binarize"
    threshold: float = 0.0
    binarize_op: str = "gt"
    # kind="merge"
    mapping: tuple[tuple[str, str], ...] = ()
    unmapped: str = "keep"
    # kind="visits"
    #: Visit family (``<family>_v1``, ``<family>_v2``, ...) the summary is computed over.
    family: str = ""
    #: Operation from :data:`nvitk.stats.visit_series.VISIT_OPERATIONS`.
    visit_op: str = "delta"
    #: Visits to use (empty = every visit of the family).
    visits: tuple[str, ...] = ()
    #: Date / numeric visit family giving each visit's time ("" = the visit number).
    time_family: str = ""
    #: "From" / "to" visits for the two-visit operations ("" = first / last selected).
    visit_a: str = ""
    visit_b: str = ""
    #: Fewest non-missing visits a row needs for AUC, slope and the summaries.
    min_visits: int = 2

    def n_bins(self) -> int:
        """Number of bins this definition produces (one more than the interior cut points)."""
        return len(self.cut_points) + 1

    def bin_labels(self) -> tuple[str, ...]:
        """Labels for each bin: the explicit ones when given, else ``prefix0``, ``prefix1``, ..."""
        if self.labels:
            return tuple(self.labels)
        return default_bin_labels(self.n_bins(), self.label_prefix or "g")

    def merge_groups(self) -> dict[str, list[str]]:
        """``{new group: [source levels]}``, in the order the groups were first named."""
        groups: dict[str, list[str]] = {}
        for level, group in self.mapping:
            groups.setdefault(str(group), []).append(str(level))
        return groups

    def label(self) -> str:
        """Human-readable definition, e.g. ``"cp_group = bins(lcp: 0, 25, 100)"``."""
        if self.kind == "transform":
            return f"{self.name} = {self.transform}({self.source})"
        if self.kind == "bins":
            points = ", ".join(f"{c:g}" for c in self.cut_points)
            return f"{self.name} = bins({self.source}: {points}) → {', '.join(self.bin_labels())}"
        if self.kind == "binarize":
            symbol = BINARIZE_SYMBOLS.get(self.binarize_op, "?")
            return f"{self.name} = binarize({self.source} {symbol} {self.threshold:g} → 1)"
        if self.kind == "merge":
            groups = self.merge_groups()
            shown = "; ".join(f"{g} ← {'+'.join(v)}" for g, v in list(groups.items())[:3])
            more = f" (+{len(groups) - 3})" if len(groups) > 3 else ""
            return f"{self.name} = merge({self.source}: {shown}{more})"
        if self.kind == "visits":
            visits = ",".join(self.visits) if self.visits else "all"
            pair = ""
            if self.visit_op in ("delta", "pct_change", "annualized", "progressed"):
                pair = f" v{self.visit_a or 'first'}→v{self.visit_b or 'last'}"
            from nvitk.stats.visit_series import VISIT_OPERATIONS

            uses_time = VISIT_OPERATIONS.get(self.visit_op, ("", False, False))[2]
            time = f", t={self.time_family}" if self.time_family and uses_time else ""
            return f"{self.name} = {self.visit_op}({self.family}{pair}; visits {visits}{time})"
        return f"{self.name} = {self.expression}"

    def validate(self) -> str:
        """Return an error message describing why this column is unusable, or ``""`` if it is fine."""
        if not IDENTIFIER_RE.match(self.name or ""):
            return (
                f"{self.name!r} is not a valid column name — use letters, digits and underscores, "
                "starting with a letter or underscore."
            )
        if self.kind == "transform":
            if not self.source:
                return "No source column selected."
            if self.transform not in TRANSFORMS:
                return f"Unknown transform {self.transform!r}."
        elif self.kind == "expression":
            if not str(self.expression or "").strip():
                return "Expression is empty."
        elif self.kind == "bins":
            if not self.source:
                return "No source column selected."
            if not self.cut_points:
                return "Enter at least one cut point."
            if any(b <= a for a, b in zip(self.cut_points, self.cut_points[1:])):
                return "Cut points must be strictly increasing."
            labels = self.bin_labels()
            if len(labels) != self.n_bins():
                return (
                    f"{len(self.cut_points)} cut point(s) make {self.n_bins()} groups, "
                    f"but {len(labels)} label(s) were given."
                )
            if len(set(labels)) != len(labels):
                return "Bin labels must be unique."
        elif self.kind == "binarize":
            if not self.source:
                return "No source column selected."
            if self.binarize_op not in BINARIZE_OPS:
                return f"Unknown binarize comparison {self.binarize_op!r}."
            if not np.isfinite(float(self.threshold)):
                return "The threshold must be a finite number."
        elif self.kind == "merge":
            if not self.source:
                return "No source column selected."
            if not self.mapping:
                return "Assign at least one level to a group."
            seen: set[str] = set()
            for level, group in self.mapping:
                if not str(group).strip():
                    return f"Level {level!r} has no group name."
                if level in seen:
                    return f"Level {level!r} is assigned to more than one group."
                seen.add(level)
            if len(self.merge_groups()) < 2 and self.unmapped == "drop":
                return "Merging everything into one group leaves nothing to compare."
        elif self.kind == "visits":
            from nvitk.stats.visit_series import VISIT_OPERATIONS

            if not self.family:
                return "No visit family selected."
            if self.visit_op not in VISIT_OPERATIONS:
                return f"Unknown visit operation {self.visit_op!r}."
            if self.visit_a and self.visit_b and self.visit_a == self.visit_b:
                return "'From' and 'to' must be different visits."
            if int(self.min_visits) < 1:
                return "At least one visit is needed."
        else:
            return f"Unknown derived-column kind {self.kind!r}."
        return ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict."""
        return {
            "name": self.name,
            "kind": self.kind,
            "source": self.source,
            "transform": self.transform,
            "expression": self.expression,
            "cut_points": [float(c) for c in self.cut_points],
            "labels": list(self.labels),
            "label_prefix": self.label_prefix,
            "right": bool(self.right),
            "threshold": float(self.threshold),
            "binarize_op": self.binarize_op,
            "mapping": [[str(a), str(b)] for a, b in self.mapping],
            "unmapped": self.unmapped,
            "family": self.family,
            "visit_op": self.visit_op,
            "visits": list(self.visits),
            "time_family": self.time_family,
            "visit_a": self.visit_a,
            "visit_b": self.visit_b,
            "min_visits": int(self.min_visits),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DerivedColumn":
        """Rebuild from :meth:`to_dict` output, tolerating missing keys."""
        return cls(
            name=str(data.get("name") or ""),
            kind=str(data.get("kind") or "transform"),
            source=str(data.get("source") or ""),
            transform=str(data.get("transform") or ""),
            expression=str(data.get("expression") or ""),
            cut_points=tuple(float(c) for c in (data.get("cut_points") or ())),
            labels=tuple(str(v) for v in (data.get("labels") or ())),
            label_prefix=str(data.get("label_prefix") or "g"),
            right=bool(data.get("right", True)),
            threshold=float(data.get("threshold") or 0.0),
            binarize_op=str(data.get("binarize_op") or "gt"),
            mapping=tuple(
                (str(pair[0]), str(pair[1]))
                for pair in (data.get("mapping") or ())
                if len(pair) == 2
            ),
            unmapped=str(data.get("unmapped") or "keep"),
            family=str(data.get("family") or ""),
            visit_op=str(data.get("visit_op") or "delta"),
            visits=tuple(str(v) for v in (data.get("visits") or ())),
            time_family=str(data.get("time_family") or ""),
            visit_a=str(data.get("visit_a") or ""),
            visit_b=str(data.get("visit_b") or ""),
            min_visits=int(data.get("min_visits") or 2),
        )


def apply_derived_columns(
    df: pd.DataFrame,
    columns: Sequence[DerivedColumn],
) -> tuple[pd.DataFrame, list[str]]:
    """
    Append each derived column to a copy of *df*, in list order.

    Later entries may reference earlier ones, so ``log_pi`` then ``z_log_pi`` works. A column that
    fails (bad name, missing source, broken expression) is skipped and its error collected; the rest
    still land, so one typo does not cost the whole set.

    Returns
    -------
    (frame, errors)
    """
    if not columns:
        return df, []

    out = df.copy()
    errors: list[str] = []
    for spec in columns:
        problem = spec.validate()
        if problem:
            errors.append(f"{spec.name or '(unnamed)'}: {problem}")
            continue
        try:
            if spec.kind == "transform":
                if spec.source not in out.columns:
                    raise ValueError(f"source column {spec.source!r} is not in the frame")
                series = TRANSFORMS[spec.transform](out[spec.source])
            elif spec.kind == "merge":
                if spec.source not in out.columns:
                    raise ValueError(f"source column {spec.source!r} is not in the frame")
                out[spec.name] = merge_levels(
                    out[spec.source], spec.mapping, unmapped=spec.unmapped
                )
                continue
            elif spec.kind == "bins":
                if spec.source not in out.columns:
                    raise ValueError(f"source column {spec.source!r} is not in the frame")
                # Categorical result: keep it as-is, numeric coercion would destroy the labels.
                out[spec.name] = cut_into_bins(
                    out[spec.source], spec.cut_points, spec.bin_labels(), right=spec.right
                )
                continue
            elif spec.kind == "binarize":
                if spec.source not in out.columns:
                    raise ValueError(f"source column {spec.source!r} is not in the frame")
                series = binarize_series(
                    out[spec.source], threshold=spec.threshold, op=spec.binarize_op
                )
            elif spec.kind == "visits":
                from nvitk.stats.visit_series import visit_series_values

                series = visit_series_values(
                    out, spec.family, spec.visit_op,
                    visits=spec.visits, time_family=spec.time_family,
                    visit_a=spec.visit_a, visit_b=spec.visit_b,
                    threshold=spec.threshold, min_visits=spec.min_visits,
                )
            else:
                series = evaluate_expression(out, spec.expression)
        except Exception as exc:
            errors.append(f"{spec.name}: {exc}")
            log.debug("Derived column %r failed: %s", spec.name, exc)
            continue
        # Guard against a transform or expression that still produced infinities (e.g. ``a / b``
        # in a free-form expression): they would survive the fit's dropna and poison every estimate.
        out[spec.name] = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return out, errors


_NAME_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def derived_column_references(spec: DerivedColumn) -> set[str]:
    """
    Column names *spec* reads: its source, plus every identifier in an expression.

    Over-inclusive on purpose (an expression's function names come back too): callers intersect
    the result with the names they care about.
    """
    names: set[str] = set()
    if spec.source:
        names.add(str(spec.source))
    if spec.kind == "expression":
        names.update(_NAME_TOKEN_RE.findall(str(spec.expression or "")))
    return names


def rename_in_expression(expression: str, old: str, new: str) -> str:
    """Replace the identifier *old* by *new* in *expression*, whole tokens only."""
    return re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])", new, str(expression))


def rename_derived_references(spec: DerivedColumn, old: str, new: str) -> DerivedColumn:
    """*spec* with every reference to column *old* pointed at *new* (its own name included)."""
    from dataclasses import replace

    changes: dict[str, Any] = {}
    if spec.name == old:
        changes["name"] = new
    if spec.source == old:
        changes["source"] = new
    if spec.kind == "expression" and spec.expression:
        rewritten = rename_in_expression(spec.expression, old, new)
        if rewritten != spec.expression:
            changes["expression"] = rewritten
    return replace(spec, **changes) if changes else spec


def apply_column_renames(
    df: pd.DataFrame, renames: Mapping[str, str]
) -> tuple[pd.DataFrame, list[str]]:
    """
    Rename the columns of *df* named in *renames* (``{old: new}``).

    Entries whose old name is absent are skipped silently: a rename can target a column that only
    exists in one shape of the frame (before or after a melt), and the caller runs this once per
    shape. A rename onto a name the frame already holds is refused and reported, rather than
    producing two columns of one name.

    Returns
    -------
    (frame, errors)
    """
    if not renames:
        return df, []
    mapping: dict[str, str] = {}
    errors: list[str] = []
    present = set(map(str, df.columns))
    for old, new in renames.items():
        if old not in present or old == new:
            continue
        if new in present and new not in renames:
            errors.append(f"rename {old} → {new}: “{new}” is already a column")
            continue
        mapping[old] = new
    if not mapping:
        return df, errors
    return df.rename(columns=mapping), errors


# External tables
@dataclass(frozen=True)
class JoinSpec:
    """
    A table from outside the dataset joined onto the analysis frame by a key column.

    For variables that exist only as a file for now (a reader's annotations, a batch-corrected
    biomarker, an acquisition flag read from DICOM headers): the file is read on every rebuild,
    so editing it and reloading is enough. The join is many-to-one: each frame row (a subject, or
    a subject × territory) receives the one table row with the same key, and a key that repeats in
    the table is an error rather than a silent row multiplication.

    Parameters
    ----------
    path : str
        ``.parquet``, ``.csv``/``.tsv`` or ``.xlsx`` file.
    key : str
        Column present in both; ``subject_uid`` unless told otherwise. A table whose key is its
        index (a parquet written from a subject-indexed frame) works too.
    columns : tuple of str
        Columns to bring in; empty means all of them.
    prefix : str
        Prepended to every joined column, to keep two sources apart.
    """

    path: str
    key: str = "subject_uid"
    columns: tuple[str, ...] = ()
    prefix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "key": self.key, "columns": list(self.columns), "prefix": self.prefix}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "JoinSpec":
        return cls(
            path=str(data.get("path") or ""),
            key=str(data.get("key") or "subject_uid"),
            columns=tuple(str(c) for c in (data.get("columns") or ())),
            prefix=str(data.get("prefix") or ""),
        )

    @property
    def label(self) -> str:
        from pathlib import Path

        n = f"{len(self.columns)} columns" if self.columns else "all columns"
        return f"{Path(self.path).name} on {self.key} ({n}{', prefix ' + self.prefix if self.prefix else ''})"


def read_external_table(path: str, key: str | None = None) -> pd.DataFrame:
    """Read *path* into a frame, moving a named index (or *key* held as the index) into a column."""
    from pathlib import Path

    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Table {p} does not exist.")
    suffix = p.suffix.lower()
    if suffix == ".parquet":
        frame = pd.read_parquet(p)
    elif suffix in {".csv", ".tsv", ".txt"}:
        frame = pd.read_csv(p, sep=None, engine="python")
    elif suffix in {".xlsx", ".xls"}:
        frame = pd.read_excel(p)
    else:
        raise ValueError(f"Unsupported table type {suffix!r}: use parquet, csv/tsv or xlsx.")
    index_names = [n for n in (frame.index.names or []) if n]
    if index_names or (key and key not in frame.columns):
        frame = frame.reset_index()
        if key and key not in frame.columns and "index" in frame.columns:
            frame = frame.rename(columns={"index": key})
    frame.columns = [str(c) for c in frame.columns]
    return frame


def join_external_tables(
    base: pd.DataFrame | None,
    joins: Sequence[JoinSpec],
    *,
    cache: dict[Any, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame | None, list[str]]:
    """
    Left-join every :class:`JoinSpec` onto *base*; returns ``(frame, notes)``.

    With no *base* (nothing loaded from the dataset yet), the first table becomes the frame and
    the rest join onto it. Keys are compared as text, so ``"123"`` from a CSV matches an
    integer-typed id. A joined column whose name is already taken gets ``_ext`` appended, and the
    rename is reported in *notes*. *cache* maps ``(path, mtime)`` to the read table, so a rebuild
    does not re-read an unchanged file.
    """
    import os

    from .mixedlm import _safe_col

    notes: list[str] = []
    frame = base
    for spec in joins:
        try:
            mtime = os.path.getmtime(os.path.expanduser(spec.path))
        except OSError:
            notes.append(f"Joined table {spec.path} is missing — skipped.")
            continue
        cache_key = (spec.path, spec.key, mtime)
        table = None if cache is None else cache.get(cache_key)
        if table is None:
            table = read_external_table(spec.path, spec.key)
            if cache is not None:
                cache[cache_key] = table
        if spec.key not in table.columns:
            notes.append(f"{spec.label}: key column {spec.key!r} not in the table — skipped.")
            continue
        wanted = [c for c in (spec.columns or table.columns) if c in table.columns and c != spec.key]
        missing = [c for c in spec.columns if c not in table.columns]
        if missing:
            notes.append(f"{spec.label}: {len(missing)} column(s) no longer in the file: {', '.join(missing[:6])}.")
        part = table[[spec.key, *wanted]].copy()
        part[spec.key] = part[spec.key].astype(str)
        dup = part[spec.key].duplicated()
        if dup.any():
            raise ValueError(
                f"{spec.label}: key {spec.key!r} repeats in {int(dup.sum())} rows "
                f"(e.g. {part.loc[dup, spec.key].iloc[0]!r}); a joined table needs one row per key."
            )
        renames: dict[str, str] = {}
        taken = set() if frame is None else {str(c) for c in frame.columns}
        for col in wanted:
            new = _safe_col(f"{spec.prefix}{col}")
            if new in taken or new in renames.values():
                new = f"{new}_ext"
                notes.append(f"{spec.label}: {col!r} already in the frame, joined as {new!r}.")
            renames[col] = new
        part = part.rename(columns=renames)
        if frame is None:
            frame = part.reset_index(drop=True)
            notes.append(f"{spec.label}: {len(frame)} rows used as the analysis frame.")
            continue
        if spec.key not in frame.columns:
            notes.append(f"{spec.label}: the frame has no {spec.key!r} column — skipped.")
            continue
        left_key = frame[spec.key].astype(str)
        index = frame.index
        matched = int(left_key.isin(set(part[spec.key])).sum())
        merged = frame.assign(__join_key=left_key.values).merge(
            part.rename(columns={spec.key: "__join_key"}), on="__join_key", how="left", validate="m:1"
        )
        frame = merged.drop(columns="__join_key")
        frame.index = index  # a many-to-one left join keeps every row in order
        notes.append(f"{spec.label}: {len(wanted)} column(s), {matched}/{len(left_key)} rows matched.")
    return frame, notes


__all__ = [
    "BINARIZE_OPS",
    "EQUALITY_RTOL",
    "BINARIZE_SYMBOLS",
    "DEFAULT_IQR_K",
    "FILTER_OPS",
    "IDENTIFIER_RE",
    "JoinSpec",
    "WINSOR_TAIL",
    "join_external_tables",
    "read_external_table",
    "TRANSFORMS",
    "TRANSFORM_LABELS",
    "COLUMN_TYPES",
    "DerivedColumn",
    "FilterRule",
    "apply_column_renames",
    "apply_column_types",
    "apply_derived_columns",
    "apply_reference_levels",
    "apply_filter_rules",
    "apply_iqr_filter",
    "apply_row_filter",
    "bin_counts",
    "binarize_series",
    "cast_column",
    "comparable_text",
    "merge_levels",
    "bin_interval_labels",
    "cut_into_bins",
    "default_bin_labels",
    "default_bin_name",
    "default_derived_name",
    "derived_column_references",
    "ensure_unique_columns",
    "evaluate_expression",
    "factors_for_r",
    "filtered_columns",
    "parse_cut_points",
    "rename_derived_references",
    "rename_in_expression",
    "set_reference_level",
    "suggest_cut_points",
]
