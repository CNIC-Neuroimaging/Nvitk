"""Delete measurement rows by criteria: ``modality = asl``, ``variable_id in (smoothing, voxels)``…

The criteria are column → accepted values; a row is deleted when it matches **every** column
(values within one column are alternatives). A blank accepted value matches empty cells. Nothing is
deleted without at least one criterion.

:func:`preview_delete` counts what would go (by modality / variable / source file) without writing.
:func:`delete_rows` copies the table's Parquet file to ``<dataset>/backups/`` first, rewrites the
table without the matching rows, removes catalog entries of variables left with no rows in that
table, and rebuilds the query index.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

#: Columns the summaries break counts down by, when the table has them.
SUMMARY_COLUMNS = ("modality", "variable_id", "pipeline_id", "source_file")

Criteria = Mapping[str, Iterable[Any]]


def measurement_tables(repo: Any) -> list[str]:
    """The dataset's measurement tables (``kind == "measurements"``) that exist."""
    out = []
    for name in repo.catalog.list_tables():
        try:
            if repo.catalog.get_table(name).kind == "measurements":
                out.append(name)
        except Exception:  # noqa: BLE001
            continue
    return out


def _clean(criteria: Criteria | None) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for column, values in dict(criteria or {}).items():
        if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
            values = [values]
        accepted = {"" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v).strip() for v in values}
        if column and accepted:
            out[str(column)] = accepted
    return out


def match_mask(frame: pd.DataFrame, criteria: Criteria) -> pd.Series:
    """Rows of *frame* matching every criterion (see the module docstring). A criterion on a
    column the frame lacks matches nothing."""
    crit = _clean(criteria)
    if not crit:
        return pd.Series(False, index=frame.index)
    mask = pd.Series(True, index=frame.index)
    for column, accepted in crit.items():
        if column not in frame.columns:
            return pd.Series(False, index=frame.index)
        series = frame[column]
        if column == "frame_index" or pd.api.types.is_float_dtype(series):
            as_num = pd.to_numeric(series, errors="coerce")
            if as_num.notna().any() and bool((as_num.dropna() == as_num.dropna().round()).all()):
                series = as_num.astype("Int64")
        text = series.astype("string").str.strip().fillna("")
        mask &= text.isin(accepted)
    return mask


@dataclass
class DeletePreview:
    """What :func:`delete_rows` would remove."""

    table: str
    criteria: dict[str, list[str]]
    n_rows: int = 0
    n_total: int = 0
    n_subjects: int = 0
    by: pd.DataFrame = field(default_factory=pd.DataFrame)

    def summary(self, limit: int = 12) -> str:
        if not self.criteria:
            return "Give at least one condition."
        if not self.n_rows:
            return f"No row of {self.table} matches."
        lines = [f"{self.n_rows:,} of {self.n_total:,} row(s) of {self.table} match "
                 f"({self.n_subjects:,} subject(s))."]
        if not self.by.empty:
            keys = [c for c in self.by.columns if c != "n_rows"]
            for row in self.by.head(limit).itertuples(index=False):
                parts = [str(getattr(row, k)) or "(blank)" for k in keys]
                lines.append(f"  {' · '.join(parts)}: {row.n_rows:,}")
            if len(self.by) > limit:
                lines.append(f"  … {len(self.by) - limit} more group(s)")
        return "\n".join(lines)


@dataclass
class DeleteResult:
    """What :func:`delete_rows` did."""

    table: str
    n_deleted: int
    n_left: int
    backup: str = ""
    unregistered: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Deleted {self.n_deleted:,} row(s) of {self.table}; {self.n_left:,} left."]
        if self.backup:
            lines.append(f"Backup of the table before: {self.backup}")
        if self.unregistered:
            lines.append("Variables left without rows, removed from the catalog: " + ", ".join(self.unregistered[:12])
                         + ("…" if len(self.unregistered) > 12 else ""))
        return "\n".join(lines)


def _read(repo: Any, table: str) -> pd.DataFrame:
    if table not in measurement_tables(repo):
        raise ValueError(f"{table!r} is not a measurement table of this dataset.")
    return repo.get(table, cohort_id=False, use_sqlite=False)


def _preview(table: str, frame: pd.DataFrame, criteria: Criteria) -> tuple[DeletePreview, pd.Series]:
    crit = _clean(criteria)
    preview = DeletePreview(table=table, criteria={k: sorted(v) for k, v in crit.items()}, n_total=len(frame))
    mask = match_mask(frame, crit) if crit else pd.Series(False, index=frame.index)
    hit = frame[mask]
    preview.n_rows = int(mask.sum())
    if not hit.empty:
        if "subject_uid" in hit.columns:
            preview.n_subjects = int(hit["subject_uid"].nunique())
        keys = [c for c in SUMMARY_COLUMNS if c in hit.columns]
        if keys:
            parts = hit[keys].astype("string").fillna("")
            preview.by = (parts.groupby(keys, sort=True).size().rename("n_rows").reset_index()
                          .sort_values("n_rows", ascending=False).reset_index(drop=True))
    return preview, mask


def preview_delete(repo: Any, table: str, criteria: Criteria) -> DeletePreview:
    """Count the rows of *table* the criteria select (nothing is written)."""
    return _preview(table, _read(repo, table), criteria)[0]


def delete_rows(repo: Any, table: str, criteria: Criteria, *, backup: bool = True,
                unregister_orphans: bool = True, rebuild_index: bool = True) -> DeleteResult:
    """Delete the rows of *table* matching *criteria* (see the module docstring).

    Raises
    ------
    ValueError
        Without criteria, or for a table that is not a measurement table.
    """
    if not _clean(criteria):
        raise ValueError("No criteria: refusing to delete every row.")
    frame = _read(repo, table)
    preview, mask = _preview(table, frame, criteria)
    result = DeleteResult(table=table, n_deleted=preview.n_rows, n_left=len(frame) - preview.n_rows)
    if not preview.n_rows:
        return result
    path = Path(repo.catalog.get_table(table).path)
    if backup and path.exists():
        folder = Path(repo.root) / "backups"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{path.stem}-{datetime.now():%Y%m%d-%H%M%S}{path.suffix}"
        shutil.copy2(path, target)
        result.backup = str(target)
    removed_vars = set(frame.loc[mask, "variable_id"].astype("string").dropna()) if "variable_id" in frame else set()
    kept = frame[~mask].reset_index(drop=True)
    repo.write_table(table, kept, provenance={"pruned": preview.criteria, "deleted_rows": preview.n_rows},
                     build_sqlite_index=rebuild_index)
    if unregister_orphans and removed_vars:
        still = set(kept["variable_id"].astype("string").dropna()) if "variable_id" in kept else set()
        orphans = sorted(str(v) for v in removed_vars - still)
        if orphans:
            result.unregistered = repo.catalog.unregister_variables(orphans, table=table)
    return result


__all__ = [
    "DeletePreview",
    "DeleteResult",
    "delete_rows",
    "match_mask",
    "measurement_tables",
    "preview_delete",
]
