"""
Association panels: many single-predictor models, one table, one false-discovery correction.

Description
-----------
A panel crosses a set of *predictors*, arranged in named domains (Flow, Pulsatility, Anatomy, ...),
with a set of *outcomes*, optionally grouped too (perfusion, transit, ...). Every cell is one
adjusted regression ``outcome ~ predictor + covariates`` and the panel reports the predictor's
coefficient, its confidence interval and p-value, then controls the false discovery rate
(Benjamini-Hochberg) across the panel, or within each domain or outcome.

Each cell is fitted by :func:`~nvitk.stats.regression.fit_ols` or
:func:`~nvitk.stats.regression.fit_glm` (binomial, logit link) with exactly the options a single
model in the Statmodels window takes, and the cell's ``formula`` column is that model, so any cell
can be reopened and inspected on its own and gives the same coefficient.

Covariates
----------
``covariates`` are added to every cell. :class:`CovariateRule` adds more where a marker needs
them: 4D-flow markers adjusted for hematocrit and protocol, timing markers for heart rate, an
intracranial volume for volumetric outcomes. A rule matches by glob pattern on the predictor, the
outcome, or either, and may also *require* indicator columns, restricting that cell's rows (only
subjects in the 4D-flow cohort for a 4D-flow marker) without filtering the whole frame.

The predictor and the outcome are never their own covariates, so a risk-factor panel can list
``age`` as a predictor while ``age`` is also a base covariate.

Engines and scale
-----------------
``engine="auto"`` fits a logistic model when the outcome is 0/1 and OLS otherwise. With
``standardize`` every continuous column is z-scored on the cell's complete-case rows (binary ones
left alone), so OLS cells read as SD per SD and logistic cells as log-odds per SD (odds ratio per
SD once exponentiated), the convention of a standardized association table.

A *modifier* turns the panel into an effect-modification screen: each cell fits
``outcome ~ predictor * modifier + covariates`` and reports the ``predictor:modifier`` term.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from nvitk.core.logger import Logger

log = Logger()

ENGINES: dict[str, str] = {
    "auto": "auto — logistic for 0/1 outcomes, OLS otherwise",
    "ols": "OLS for every outcome",
    "logit": "logistic for every outcome",
}
FDR_SCOPES: dict[str, str] = {
    "panel": "whole panel",
    "domain": "within each predictor domain",
    "outcome": "within each outcome",
    "outgroup": "within each outcome group",
}
RULE_ROLES = ("either", "predictor", "outcome")
RESULT_COLUMNS = [
    "domain", "x", "outgroup", "y", "term", "engine", "beta", "lo", "hi", "se", "p", "q", "n",
    "events", "covariates", "formula", "reason",
]

_SPLIT_RE = re.compile(r"[,\s|]+")


# Specification
@dataclass(frozen=True)
class CovariateRule:
    """
    Extra covariates (and row requirements) for the cells whose predictor/outcome match.

    Parameters
    ----------
    patterns : tuple of str
        Shell-style globs (``fl_*``, ``fl_pwv*``) or exact names.
    covariates : tuple of str
        Added to the matching cells' covariates.
    role : {"either", "predictor", "outcome"}
        Which side of the cell the patterns are matched against.
    require : tuple of str
        Indicator columns that must be set (> 0, True) for a row to enter the cell.
    """

    patterns: tuple[str, ...]
    covariates: tuple[str, ...] = ()
    role: str = "either"
    require: tuple[str, ...] = ()

    def matches(self, x: str, y: str) -> bool:
        names = {"predictor": (x,), "outcome": (y,), "either": (x, y)}.get(self.role, (x, y))
        return any(fnmatch.fnmatchcase(name, pat) for name in names for pat in self.patterns)

    def to_dict(self) -> dict[str, Any]:
        return {"patterns": list(self.patterns), "covariates": list(self.covariates),
                "role": self.role, "require": list(self.require)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CovariateRule":
        return cls(
            patterns=tuple(str(p) for p in data.get("patterns") or ()),
            covariates=tuple(str(c) for c in data.get("covariates") or ()),
            role=str(data.get("role") or "either"),
            require=tuple(str(c) for c in data.get("require") or ()),
        )


@dataclass(frozen=True)
class PanelSpec:
    """Everything that defines an association panel; round-trips through :meth:`to_dict`."""

    domains: tuple[tuple[str, tuple[str, ...]], ...] = ()
    outcomes: tuple[tuple[str, tuple[str, ...]], ...] = ()
    covariates: tuple[str, ...] = ()
    rules: tuple[CovariateRule, ...] = ()
    modifier: str = ""
    engine: str = "auto"
    standardize: bool = True
    robust: str = "HC3"
    cluster: str = ""
    fdr_scope: str = "panel"
    alpha: float = 0.05
    min_n: int = 30
    min_n_logit: int = 50
    min_events: int = 10
    name: str = ""

    # Convenience views
    @property
    def predictors(self) -> list[str]:
        return [x for _, xs in self.domains for x in xs]

    @property
    def outcome_columns(self) -> list[str]:
        return [y for _, ys in self.outcomes for y in ys]

    @property
    def n_cells(self) -> int:
        return len(self.predictors) * len(self.outcome_columns)

    def covariates_for(self, x: str, y: str) -> list[str]:
        """Base covariates plus every matching rule's, without the cell's own predictor/outcome."""
        covs = list(self.covariates)
        for rule in self.rules:
            if rule.matches(x, y):
                covs.extend(rule.covariates)
        drop = {x, y, self.modifier} - {""}
        return [c for c in dict.fromkeys(covs) if c not in drop]

    def requirements_for(self, x: str, y: str) -> list[str]:
        req: list[str] = []
        for rule in self.rules:
            if rule.matches(x, y):
                req.extend(rule.require)
        return list(dict.fromkeys(req))

    def referenced_columns(self) -> set[str]:
        cols = set(self.predictors) | set(self.outcome_columns) | set(self.covariates)
        for rule in self.rules:
            cols |= set(rule.covariates) | set(rule.require)
        if self.modifier:
            cols.add(self.modifier)
        if self.robust == "cluster" and self.cluster:
            cols.add(self.cluster)
        return cols

    def validate(self, df: pd.DataFrame | None) -> str:
        """A message describing the first problem, or ``""`` when the panel can run on *df*."""
        if df is None or df.empty:
            return "Load data before running a panel."
        if not self.predictors:
            return "List at least one predictor (one domain per line: 'Flow: a, b, c')."
        if not self.outcome_columns:
            return "List at least one outcome."
        missing = sorted(c for c in self.referenced_columns() if c not in df.columns)
        if missing:
            return f"Not in the frame: {', '.join(missing[:12])}" + (" …" if len(missing) > 12 else "")
        if self.engine not in ENGINES:
            return f"Unknown engine {self.engine!r}."
        if self.fdr_scope not in FDR_SCOPES:
            return f"Unknown FDR scope {self.fdr_scope!r}."
        if self.robust == "cluster" and not self.cluster:
            return "Cluster-robust standard errors need a cluster column."
        return ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domains": [[name, list(cols)] for name, cols in self.domains],
            "outcomes": [[name, list(cols)] for name, cols in self.outcomes],
            "covariates": list(self.covariates),
            "rules": [r.to_dict() for r in self.rules],
            "modifier": self.modifier,
            "engine": self.engine,
            "standardize": self.standardize,
            "robust": self.robust,
            "cluster": self.cluster,
            "fdr_scope": self.fdr_scope,
            "alpha": self.alpha,
            "min_n": self.min_n,
            "min_n_logit": self.min_n_logit,
            "min_events": self.min_events,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PanelSpec":
        def groups(raw: Any) -> tuple[tuple[str, tuple[str, ...]], ...]:
            return tuple((str(name), tuple(str(c) for c in cols)) for name, cols in (raw or ()))

        return cls(
            name=str(data.get("name") or ""),
            domains=groups(data.get("domains")),
            outcomes=groups(data.get("outcomes")),
            covariates=tuple(str(c) for c in data.get("covariates") or ()),
            rules=tuple(CovariateRule.from_dict(r) for r in data.get("rules") or ()),
            modifier=str(data.get("modifier") or ""),
            engine=str(data.get("engine") or "auto"),
            standardize=bool(data.get("standardize", True)),
            robust=str(data.get("robust") if data.get("robust") is not None else "HC3"),
            cluster=str(data.get("cluster") or ""),
            fdr_scope=str(data.get("fdr_scope") or "panel"),
            alpha=float(data.get("alpha") or 0.05),
            min_n=int(data.get("min_n") or 30),
            min_n_logit=int(data.get("min_n_logit") or 50),
            min_events=int(data.get("min_events") or 10),
        )


# Text forms (the GUI editors)
def _names(text: str) -> tuple[str, ...]:
    return tuple(t for t in _SPLIT_RE.split(text.strip()) if t)


def parse_groups(text: str, *, default: str = "") -> tuple[tuple[str, tuple[str, ...]], ...]:
    """
    ``"Flow: a, b\\nPulsatility: c d"`` → ``(("Flow", ("a", "b")), ("Pulsatility", ("c", "d")))``.

    A line without a colon is a group named *default* (or continues the previous unnamed group);
    blank lines and ``#`` comments are ignored.
    """
    out: list[tuple[str, list[str]]] = []
    for raw in str(text or "").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" in line:
            name, cols = line.split(":", 1)
            out.append((name.strip(), list(_names(cols))))
        elif out and out[-1][0] == default:
            out[-1][1].extend(_names(line))
        else:
            out.append((default, list(_names(line))))
    return tuple((name, tuple(dict.fromkeys(cols))) for name, cols in out if cols)


def format_groups(groups: Sequence[tuple[str, Sequence[str]]]) -> str:
    """Inverse of :func:`parse_groups`."""
    return "\n".join(f"{name}: {', '.join(cols)}" if name else ", ".join(cols) for name, cols in groups)


def parse_rules(text: str) -> tuple[CovariateRule, ...]:
    """
    One rule per line::

        fl_* -> hematocrit, fl_protocol16          # predictor or outcome matches
        fl_pwv*, fl_pitc*, fl_damp* -> heart_rate
        outcome: hippo_vol, wmh_vol -> etiv          # only when the outcome matches
        predictor: fl_*, tcbf* => in_flow           # rows must have in_flow true

    ``->`` adds covariates, ``=>`` adds row requirements; a line may carry both
    (``fl_* -> hematocrit => in_flow``).
    """
    rules: list[CovariateRule] = []
    for number, raw in enumerate(str(text or "").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        role = "either"
        head = re.match(r"^(predictor|outcome|either)\s*:\s*", line, flags=re.I)
        if head:
            role = head.group(1).lower()
            line = line[head.end():]
        require: tuple[str, ...] = ()
        if "=>" in line:
            line, req = line.split("=>", 1)
            require = _names(req)
        covs: tuple[str, ...] = ()
        if "->" in line:
            line, cov = line.split("->", 1)
            covs = _names(cov)
        patterns = _names(line)
        if not patterns or not (covs or require):
            raise ValueError(f"Rule line {number}: write 'patterns -> covariates' or 'patterns => indicator'.")
        rules.append(CovariateRule(patterns=patterns, covariates=covs, role=role, require=require))
    return tuple(rules)


def format_rules(rules: Sequence[CovariateRule]) -> str:
    """Inverse of :func:`parse_rules`."""
    lines = []
    for r in rules:
        text = ("" if r.role == "either" else f"{r.role}: ") + ", ".join(r.patterns)
        if r.covariates:
            text += " -> " + ", ".join(r.covariates)
        if r.require:
            text += " => " + ", ".join(r.require)
        lines.append(text)
    return "\n".join(lines)


# Fitting
def _is_binary(series: pd.Series) -> bool:
    values = pd.to_numeric(series, errors="coerce").dropna().unique()
    return len(values) > 0 and set(np.asarray(values, dtype=float)) <= {0.0, 1.0}


def _truthy(series: pd.Series) -> pd.Series:
    """Rows where an indicator is set: ``> 0`` numerically (True counts as 1, missing as not set).

    The same test as a ``column > 0`` filter chip, so a cell reopened as a single model with that
    filter sees exactly the rows the panel used.
    """
    if pd.api.types.is_bool_dtype(series):
        series = series.astype(float)
    return pd.to_numeric(series, errors="coerce").fillna(0) > 0


def _term_name(params: pd.Index, x: str, modifier: str) -> str | None:
    """The parameter reporting *x* (or *x*:*modifier*), allowing patsy's ``[T.level]`` suffixes."""
    wanted = f"{x}:{modifier}" if modifier else x
    if wanted in params:
        return wanted
    if modifier and f"{modifier}:{x}" in params:
        return f"{modifier}:{x}"
    for name in params:
        parts = str(name).split(":")
        if modifier and len(parts) == 2 and {p.split("[")[0] for p in parts} == {x, modifier}:
            return str(name)
        if not modifier and len(parts) == 1 and str(name).startswith(f"{x}[T."):
            return str(name)
    return None


def cell_formula(spec: PanelSpec, x: str, y: str) -> str:
    """The formula a cell is fitted with (sanitized names, as the model frame sees them)."""
    from .mixedlm import _safe_col

    rhs = f"{_safe_col(x)} * {_safe_col(spec.modifier)}" if spec.modifier else _safe_col(x)
    covs = [_safe_col(c) for c in spec.covariates_for(x, y)]
    return f"{_safe_col(y)} ~ " + " + ".join([rhs, *covs])


def fit_cell(df: pd.DataFrame, spec: PanelSpec, x: str, y: str, *, engine: str | None = None) -> dict[str, Any]:
    """Fit one cell; returns its result row (NaN statistics and a ``reason`` when it cannot run)."""
    from .mixedlm import _safe_col
    from .regression import fit_glm, fit_ols

    covs = spec.covariates_for(x, y)
    req = spec.requirements_for(x, y)
    formula = cell_formula(spec, x, y)
    row: dict[str, Any] = dict(
        x=x, y=y, term="", engine="", beta=np.nan, lo=np.nan, hi=np.nan, se=np.nan, p=np.nan,
        n=0, events=np.nan, covariates=", ".join(covs), formula=formula, reason="",
    )
    cluster = spec.cluster if spec.robust == "cluster" else ""
    needed = list(dict.fromkeys([y, x, *covs, *([spec.modifier] if spec.modifier else []), *([cluster] if cluster else [])]))
    data = df
    if req:
        mask = pd.Series(True, index=df.index)
        for col in req:
            mask &= _truthy(df[col])
        data = df.loc[mask]
    data = data[needed]
    complete = data.dropna()
    row["n"] = int(len(complete))

    kind = engine or spec.engine
    if kind == "auto":
        kind = "logit" if _is_binary(df[y]) else "ols"
    row["engine"] = kind
    if pd.to_numeric(complete[x], errors="coerce").nunique() < 2 and complete[x].nunique() < 2:
        row["reason"] = "predictor is constant"
        return row
    if kind == "logit":
        events = int(pd.to_numeric(complete[y], errors="coerce").sum())
        row["events"] = events
        if len(complete) < spec.min_n_logit:
            row["reason"] = f"n < {spec.min_n_logit}"
            return row
        if events < spec.min_events or len(complete) - events < spec.min_events:
            row["reason"] = f"fewer than {spec.min_events} events or non-events"
            return row
    elif len(complete) < spec.min_n:
        row["reason"] = f"n < {spec.min_n}"
        return row

    robust = spec.robust or None
    try:
        if kind == "logit":
            result, _, _ = fit_glm(
                data=data, formula=formula, family="binomial", link="logit",
                robust=robust, cluster=cluster or None, standardize=spec.standardize,
            )
        else:
            result, _, _ = fit_ols(
                data=data, formula=formula, robust=robust, cluster=cluster or None,
                standardize=spec.standardize,
            )
    except Exception as exc:  # noqa: BLE001 (a failed cell is a result, not an error)
        row["reason"] = f"fit failed: {exc}"
        return row

    params = result.params
    term = _term_name(params.index, _safe_col(x), _safe_col(spec.modifier) if spec.modifier else "")
    if term is None:
        row["reason"] = "term not estimated"
        return row
    ci = result.conf_int()
    row.update(
        term=term,
        beta=float(params[term]),
        lo=float(ci.loc[term, 0]),
        hi=float(ci.loc[term, 1]),
        se=float(result.bse[term]),
        p=float(result.pvalues[term]),
        n=int(result.nobs),
    )
    if not np.isfinite(row["p"]):
        row["reason"] = "p-value not finite (separation?)"
    return row


def bh_fdr(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values over the finite entries of *p* (NaN stays NaN)."""
    from statsmodels.stats.multitest import multipletests

    out = pd.Series(np.nan, index=p.index, dtype=float)
    ok = p.notna() & np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok].astype(float), method="fdr_bh")[1]
    return out


def apply_fdr(results: pd.DataFrame, scope: str = "panel") -> pd.Series:
    """FDR q-values for *results* within *scope* (see :data:`FDR_SCOPES`)."""
    key = {"panel": None, "domain": "domain", "outcome": "y", "outgroup": "outgroup"}.get(scope)
    if key is None:
        return bh_fdr(results["p"])
    q = pd.Series(np.nan, index=results.index, dtype=float)
    for _, part in results.groupby(key, sort=False):
        q[part.index] = bh_fdr(part["p"])
    return q


def run_panel(
    df: pd.DataFrame,
    spec: PanelSpec,
    *,
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> pd.DataFrame:
    """
    Fit every cell of *spec* on *df*; returns the tidy result table (:data:`RESULT_COLUMNS`).

    *progress* is called as ``progress(done, total)`` after each cell; a true *cancel()* stops the
    run between cells and raises :class:`InterruptedError`.
    """
    problem = spec.validate(df)
    if problem:
        raise ValueError(problem)
    columns = sorted(spec.referenced_columns())
    frame = df[columns]
    rows: list[dict[str, Any]] = []
    total = spec.n_cells
    done = 0
    for domain, xs in spec.domains:
        for x in xs:
            for outgroup, ys in spec.outcomes:
                for y in ys:
                    if cancel is not None and cancel():
                        raise InterruptedError(f"Panel cancelled after {done} of {total} cells.")
                    row = fit_cell(frame, spec, x, y)
                    row.update(domain=domain, outgroup=outgroup)
                    rows.append(row)
                    done += 1
                    if progress is not None:
                        progress(done, total)
    results = pd.DataFrame(rows)
    results["q"] = apply_fdr(results, spec.fdr_scope)
    return results.reindex(columns=RESULT_COLUMNS)


# Summaries
def effect_text(row: Mapping[str, Any]) -> str:
    """``+0.21 [+0.10, +0.32]`` for OLS cells, ``OR 1.45 [1.10, 1.90]`` for logistic ones."""
    if not np.isfinite(row.get("beta", np.nan)):
        return "–"
    if row.get("engine") == "logit":
        return f"OR {np.exp(row['beta']):.2f} [{np.exp(row['lo']):.2f}, {np.exp(row['hi']):.2f}]"
    return f"{row['beta']:+.2f} [{row['lo']:+.2f}, {row['hi']:+.2f}]"


def panel_summary(results: pd.DataFrame, *, alpha: float = 0.05) -> pd.DataFrame:
    """Tests, FDR hits and nominal hits per predictor domain, with a panel total."""
    r = results.assign(
        tested=results["p"].notna(),
        fdr=results["q"] < alpha,
        nominal=results["p"] < alpha,
    )
    by = r.groupby("domain", sort=False).agg(
        cells=("x", "size"), tests=("tested", "sum"), fdr_hits=("fdr", "sum"), nominal=("nominal", "sum")
    ).reset_index()
    total = pd.DataFrame([{
        "domain": "All", "cells": int(len(r)), "tests": int(r.tested.sum()),
        "fdr_hits": int(r.fdr.sum()), "nominal": int(r.nominal.sum()),
    }])
    return pd.concat([by, total], ignore_index=True)


def panel_hits(results: pd.DataFrame, *, alpha: float = 0.05, top: int | None = None) -> pd.DataFrame:
    """FDR hits sorted by q, or — when none survive — the nominal ones, flagged in ``level``."""
    hits = results[results["q"] < alpha].sort_values(["q", "p"])
    level = "FDR"
    if hits.empty:
        hits = results[results["p"] < alpha].sort_values("p")
        level = "nominal"
    hits = hits.assign(effect=[effect_text(r) for r in hits.to_dict("records")], level=level)
    return hits.head(top) if top else hits


# Figures
def _cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("nvitk_panel", ["#1F3B73", "#FFFFFF", "#B2182B"])


def panel_heatmap(
    results: pd.DataFrame,
    spec: PanelSpec,
    *,
    orientation: str = "portrait",
    vmax: float | None = None,
    labels: Mapping[str, str] | None = None,
    title: str | None = None,
):
    """
    Predictor × outcome heatmap of the panel's coefficients.

    Diverging colour on the model scale (β per SD, or log-OR per SD for logistic cells, whose text
    shows the odds ratio); cells with p ≥ alpha are faded to 30 %, FDR hits are written in bold
    and nominal ones in grey. Domains are labelled and separated along the predictor axis, outcome
    groups by rules along the other. ``orientation="landscape"`` puts the predictors on columns.
    """
    import matplotlib.pyplot as plt
    import matplotlib.transforms as mtrans
    from matplotlib.colors import Normalize

    lab = (lambda c: (labels or {}).get(c, c))
    rows = spec.predictors
    cols = spec.outcome_columns
    if results.empty:
        raise ValueError("The panel has no results to draw.")
    ix = pd.MultiIndex.from_frame(results[["x", "y"]])
    beta = pd.Series(results["beta"].values, index=ix).unstack().reindex(index=rows, columns=cols)
    pval = pd.Series(results["p"].values, index=ix).unstack().reindex(index=rows, columns=cols)
    qval = pd.Series(results["q"].values, index=ix).unstack().reindex(index=rows, columns=cols)
    eng = pd.Series(results["engine"].values, index=ix).unstack().reindex(index=rows, columns=cols)
    if vmax is None:
        finite = np.abs(beta.values[np.isfinite(beta.values.astype(float))])
        vmax = float(max(0.1, np.nanpercentile(finite, 95))) if finite.size else 0.3
    wide = orientation == "landscape"
    M, P, Q, E = (beta.T, pval.T, qval.T, eng.T) if wide else (beta, pval, qval, eng)
    nr, nc = M.shape
    if wide:
        fig, ax = plt.subplots(figsize=(max(9.0, 0.36 * nc + 3.5), 0.45 * nr + 3.0))
    else:
        fig, ax = plt.subplots(figsize=(max(6.5, 0.9 * nc + 4.0), 0.34 * nr + 2.8))
    values = M.values.astype(float)
    rgba = _cmap()(Normalize(-vmax, vmax, clip=True)(values))
    faded = ~(P.values.astype(float) < spec.alpha)
    rgba[faded, :3] = 1 - 0.3 * (1 - rgba[faded, :3])
    rgba[np.isnan(values)] = (0.95, 0.95, 0.95, 1.0)
    ax.imshow(rgba, aspect="auto", interpolation="nearest")
    for i in range(nr):
        for j in range(nc):
            b, p, q = values[i, j], P.iat[i, j], Q.iat[i, j]
            if not np.isfinite(b) or not (p < spec.alpha):
                continue
            text = f"{np.exp(b):.2f}" if E.iat[i, j] == "logit" else f"{b:+.2f}"
            strong = abs(b) > 0.7 * vmax
            ax.text(j, i, text, ha="center", va="center", fontsize=6.5 if wide else 7.5,
                    fontweight="bold" if q < spec.alpha else "normal", rotation=90 if wide else 0,
                    color="white" if strong else ("#111111" if q < spec.alpha else "#555555"))
    # Domain bands along the predictor axis, outcome-group rules along the other.
    start = 0
    for name, xs in spec.domains:
        if start:
            (ax.axvline if wide else ax.axhline)(start - 0.5, color="#333333", lw=0.9)
        if name:
            if wide:
                tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
                ax.text(start + (len(xs) - 1) / 2, 1.01, name, ha="center", va="bottom", fontsize=8.5,
                        fontweight="bold", color="#B2182B", transform=tr)
            else:
                tr = mtrans.blended_transform_factory(ax.transAxes, ax.transData)
                ax.text(1.01, start + (len(xs) - 1) / 2, name, ha="left", va="center", fontsize=9,
                        fontweight="bold", color="#B2182B", transform=tr)
        start += len(xs)
    start = 0
    for name, ys in spec.outcomes:
        if start:
            (ax.axhline if wide else ax.axvline)(start - 0.5, color="#333333", lw=0.9)
        start += len(ys)
    pred_labels = [lab(c) for c in rows]
    out_labels = [lab(c) for c in cols]
    if wide:
        ax.set_xticks(range(nc)); ax.set_xticklabels(pred_labels, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(nr)); ax.set_yticklabels(out_labels, fontsize=8.5)
    else:
        ax.set_yticks(range(nr)); ax.set_yticklabels(pred_labels, fontsize=8)
        ax.set_xticks(range(nc)); ax.set_xticklabels(out_labels, rotation=40, ha="right", fontsize=8.5)
    tested = int(results["p"].notna().sum())
    hits = int((results["q"] < spec.alpha).sum())
    scale = "standardized β (logistic: OR per SD)" if spec.standardize else "coefficient (logistic: OR)"
    term = f" · term {spec.modifier} interaction" if spec.modifier else ""
    ax.set_title(
        (title + "\n" if title else "")
        + f"{scale}{term}; bold = FDR q < {spec.alpha:g} ({hits}/{tested} tests, {FDR_SCOPES[spec.fdr_scope]}), "
        f"grey = nominal; faded = n.s.",
        loc="left", fontsize=9.5, pad=18 if wide else 6,
    )
    fig.tight_layout()
    return fig


def panel_forest(results: pd.DataFrame, spec: PanelSpec, *, top: int = 25, labels: Mapping[str, str] | None = None):
    """Forest of the strongest hits (FDR first, nominal when none), on the model scale."""
    import matplotlib.pyplot as plt

    lab = (lambda c: (labels or {}).get(c, c))
    hits = panel_hits(results, alpha=spec.alpha, top=top)
    if hits.empty:
        raise ValueError(f"No cell reaches p < {spec.alpha:g}.")
    hits = hits.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(hits) + 1.8))
    y = np.arange(len(hits))
    logit = (hits["engine"] == "logit").values
    for i, r in enumerate(hits.itertuples()):
        color = "#B2182B" if r.beta > 0 else "#1F3B73"
        filled = r.q < spec.alpha
        ax.plot([r.lo, r.hi], [i, i], color=color, lw=1.6)
        ax.plot(r.beta, i, "o", color=color, mfc=color if filled else "white", ms=6)
    ax.axvline(0, color="#888888", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{lab(r.x)} → {lab(r.y)}" + (" (log-OR)" if lg else "") for r, lg in zip(hits.itertuples(), logit)],
                       fontsize=8)
    ax.grid(axis="x", color="#eeeeee")
    level = hits["level"].iloc[0]
    ax.set_xlabel("standardized effect (95% CI)" if spec.standardize else "effect (95% CI)", fontsize=9)
    ax.set_title(f"{'FDR' if level == 'FDR' else 'Nominal (none survive FDR)'} hits; filled = q < {spec.alpha:g}",
                 loc="left", fontsize=10)
    fig.tight_layout()
    return fig


def panel_domain_bars(results: pd.DataFrame, spec: PanelSpec):
    """Tests vs FDR and nominal hits per predictor domain."""
    import matplotlib.pyplot as plt

    s = panel_summary(results, alpha=spec.alpha)
    s = s[s.domain != "All"]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(s) + 1.8))
    y = np.arange(len(s))[::-1]
    ax.barh(y, s.tests, color="#E6E6E6", label="tests")
    ax.barh(y, s.nominal, color="#9AA7C7", label=f"p < {spec.alpha:g}")
    ax.barh(y, s.fdr_hits, color="#1F3B73", label=f"FDR q < {spec.alpha:g}")
    for yy, (t, f) in zip(y, s[["tests", "fdr_hits"]].values):
        ax.text(t + 0.3, yy, f"{int(f)}/{int(t)}", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([d or "(unnamed)" for d in s.domain], fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_xlabel("cells", fontsize=9)
    ax.set_title("Hits per predictor domain", loc="left", fontsize=10)
    fig.tight_layout()
    return fig


PANEL_FIGURES: dict[str, str] = {
    "heatmap": "Heatmap — predictors as rows",
    "heatmap_wide": "Heatmap — predictors as columns",
    "forest": "Forest of hits",
    "domains": "Hits per domain",
}


def render_panel_info(bundle: Mapping[str, Any]) -> str:
    """Plain-text report of a panel run (the report's Raw tab and the saved ``report.txt``)."""
    spec: PanelSpec = bundle["spec"]
    results: pd.DataFrame = bundle["results"]
    lines = [
        "=" * 88,
        f"Association panel{(' — ' + spec.name) if spec.name else ''}",
        "=" * 88,
        f"Predictors: {len(spec.predictors)} in {len(spec.domains)} domain(s); outcomes: {len(spec.outcome_columns)}",
        f"Base covariates: {', '.join(spec.covariates) or '(none)'}",
    ]
    for rule in spec.rules:
        lines.append(f"Rule: {format_rules([rule])}")
    if spec.modifier:
        lines.append(f"Effect modification: reported term is predictor:{spec.modifier}")
    lines += [
        f"Engine: {ENGINES.get(spec.engine, spec.engine)}; standardized: {'yes' if spec.standardize else 'no'}; "
        f"SE: {spec.robust or 'classical'}{(' by ' + spec.cluster) if spec.robust == 'cluster' else ''}",
        f"FDR (Benjamini-Hochberg): {FDR_SCOPES.get(spec.fdr_scope, spec.fdr_scope)}, alpha {spec.alpha:g}",
        "",
        panel_summary(results, alpha=spec.alpha).to_string(index=False),
        "",
    ]
    hits = panel_hits(results, alpha=spec.alpha)
    if hits.empty:
        lines.append(f"No cell reaches p < {spec.alpha:g}.")
    else:
        lines.append(f"{hits['level'].iloc[0]} hits")
        lines.append("-" * 88)
        for r in hits.itertuples():
            lines.append(f"{r.x:<26} → {r.y:<24} {r.effect:<28} p={r.p:.3g}  q={r.q:.3g}  n={int(r.n)}")
    skipped = results[results["reason"].astype(str) != ""]
    if len(skipped):
        lines += ["", f"{len(skipped)} cell(s) not estimated:"]
        for reason, part in skipped.groupby("reason"):
            lines.append(f"  {reason}: {len(part)}")
    return "\n".join(lines) + "\n"


__all__ = [
    "ENGINES",
    "FDR_SCOPES",
    "PANEL_FIGURES",
    "RESULT_COLUMNS",
    "CovariateRule",
    "PanelSpec",
    "apply_fdr",
    "bh_fdr",
    "cell_formula",
    "effect_text",
    "fit_cell",
    "format_groups",
    "format_rules",
    "panel_domain_bars",
    "panel_forest",
    "panel_heatmap",
    "panel_hits",
    "panel_summary",
    "parse_groups",
    "parse_rules",
    "render_panel_info",
    "run_panel",
]
