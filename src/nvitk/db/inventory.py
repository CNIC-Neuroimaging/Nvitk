"""What a dataset's measurement tables actually hold: modalities, pipelines, variables and regions.

Pickers (the Statmodels measurement selector, the delete tool) list what is *in* the table, never
a hardcoded list: a variable imported under another name, a new modality or a dropped one must show
up as it is. Reading the whole ``image_measurements`` table on every combo change would be slow, so
:func:`image_inventory` reads only the key columns with pyarrow, groups them to one row per
``(modality, pipeline_id, variable_id, region_id, source_file)`` (a few thousand rows for millions
of measurements) and caches that by the Parquet file's size and mtime.

Region sets
-----------
One variable can come from several atlases: ASL ``cbf_mean`` is published per Desikan / aseg parcel
(from one file) and per vascular territory (from another), and the vascular file again per
smoothing kernel, kept in the region id as a numeric suffix (``left_mca_8``). :func:`region_sets`
splits a variable's regions into those sets: one per source file (files with the same regions, such
as two batches of one atlas, are merged), and within a file one per suffix when (nearly) every
region carries one. Each set has a stable ``key`` that a saved analysis can name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

#: Columns the image inventory groups by.
IMAGE_KEYS = ("modality", "pipeline_id", "variable_id", "region_id", "source_file")

_CACHE: dict[tuple[str, str], tuple[tuple[int, int], pd.DataFrame]] = {}

#: A region id's variant suffix (smoothing kernel...): ``left_mca_8`` → ``left_mca`` + ``8``.
VARIANT_SUFFIX_RE = re.compile(r"^(?P<stem>.+?)_(?P<variant>\d+(?:p\d+)?)$")

#: Share of a file's regions that must carry a numeric suffix for the suffix to be a variant.
_VARIANT_SHARE = 0.8


def table_path(repo: Any, table: str) -> Path | None:
    """The Parquet file of *table*, or ``None`` when the dataset has no such table."""
    try:
        if not repo.catalog.table_exists(table):
            return None
        return Path(repo.catalog.get_table(table).path)
    except Exception:  # noqa: BLE001
        return None


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def table_inventory(repo: Any, table: str, keys: Iterable[str]) -> pd.DataFrame:
    """One row per distinct combination of *keys* in *table*, with ``n_rows`` and ``n_subjects``.

    Cached per file state, so a write to the table is seen on the next call. Missing key columns
    read as empty strings; an absent table gives an empty frame with the key columns."""
    keys = [str(k) for k in keys]
    empty = pd.DataFrame({**{k: pd.Series(dtype="string") for k in keys},
                          "n_rows": pd.Series(dtype="int64"), "n_subjects": pd.Series(dtype="int64")})
    path = table_path(repo, table)
    if path is None or not path.exists():
        return empty
    stamp = _stamp(path)
    cache_key = (str(path), "\x1f".join(keys))
    hit = _CACHE.get(cache_key)
    if hit is not None and hit[0] == stamp:
        return hit[1].copy()

    import pyarrow.parquet as pq

    present = set(pq.read_schema(path).names)
    wanted = [k for k in keys if k in present]
    columns = [*wanted, *(["subject_uid"] if "subject_uid" in present else [])]
    frame = pq.read_table(path, columns=columns).to_pandas()
    for k in keys:
        if k not in frame.columns:
            frame[k] = ""
        frame[k] = frame[k].astype("string").fillna("")
    if "subject_uid" not in frame.columns:
        frame["subject_uid"] = ""
    out = (frame.groupby(keys, dropna=False, sort=True)
           .agg(n_rows=("subject_uid", "size"), n_subjects=("subject_uid", "nunique"))
           .reset_index())
    out["n_rows"] = out["n_rows"].astype("int64")
    out["n_subjects"] = out["n_subjects"].astype("int64")
    _CACHE[cache_key] = (stamp, out)
    return out.copy()


def image_inventory(repo: Any) -> pd.DataFrame:
    """:func:`table_inventory` of ``image_measurements`` over :data:`IMAGE_KEYS`."""
    return table_inventory(repo, "image_measurements", IMAGE_KEYS)


def _pipeline_rows(repo: Any, inv: pd.DataFrame, modality: str, pipeline: str | None) -> pd.DataFrame:
    """*inv* restricted to *modality* and the pipeline a query for *pipeline* would read."""
    rows = inv[inv["modality"].str.lower() == str(modality).strip().lower()]
    token = str(pipeline or "").strip()
    if token and token.lower() not in {"latest", "default", "current", "last", "any"}:
        try:
            ids = repo.catalog.resolve_pipeline_selector(token, modality=modality) or [token]
        except Exception:  # noqa: BLE001
            ids = [token]
        rows = rows[rows["pipeline_id"].isin([str(i) for i in ids])]
    elif token.lower() != "any":
        try:
            default = repo.catalog.default_pipeline_id(str(modality))
        except Exception:  # noqa: BLE001
            default = None
        if default and (rows["pipeline_id"] == str(default)).any():
            rows = rows[rows["pipeline_id"] == str(default)]
    return rows


def image_modalities(repo: Any) -> list[tuple[str, int]]:
    """``(modality, n variables)`` for every modality ``image_measurements`` has rows of."""
    inv = image_inventory(repo)
    inv = inv[inv["modality"] != ""]
    counts = inv.groupby("modality")["variable_id"].nunique()
    return [(str(m), int(n)) for m, n in counts.items()]


def image_variables(repo: Any, modality: str, pipeline: str | None = None) -> pd.DataFrame:
    """The variables of *modality* (under *pipeline*, default: the catalog default when it has
    rows): ``variable_id``, ``n_rows``, ``n_subjects``, ``n_regions``, sorted by name."""
    rows = _pipeline_rows(repo, image_inventory(repo), modality, pipeline)
    rows = rows[rows["variable_id"] != ""]
    if rows.empty:
        return pd.DataFrame(columns=["variable_id", "n_rows", "n_subjects", "n_regions"])
    out = rows.groupby("variable_id").agg(n_rows=("n_rows", "sum"), n_subjects=("n_subjects", "max"),
                                          n_regions=("region_id", "nunique")).reset_index()
    return out.sort_values("variable_id").reset_index(drop=True)


@dataclass
class RegionSet:
    """The regions of one variable that come from one atlas (and one variant of it)."""

    key: str
    label: str
    region_ids: list[str] = field(default_factory=list)
    source_files: list[str] = field(default_factory=list)
    variant: str = ""
    n_rows: int = 0

    @property
    def stems(self) -> set[str]:
        return {split_variant(r)[0] if self.variant else r for r in self.region_ids}


def split_variant(region_id: str) -> tuple[str, str]:
    """``left_mca_8`` → ``("left_mca", "8")``; ids without a numeric suffix → ``(id, "")``."""
    m = VARIANT_SUFFIX_RE.match(str(region_id))
    return (m.group("stem"), m.group("variant")) if m else (str(region_id), "")


def _variant_sort(value: str) -> tuple[float, str]:
    try:
        return float(value.replace("p", ".")), value
    except ValueError:
        return float("inf"), value


def region_sets(repo: Any, modality: str, variable_id: str, pipeline: str | None = None) -> list[RegionSet]:
    """The region sets *variable_id* of *modality* is published over (see the module docstring),
    ordered by source file then variant. Empty when the variable has no rows."""
    rows = _pipeline_rows(repo, image_inventory(repo), modality, pipeline)
    rows = rows[(rows["variable_id"] == str(variable_id)) & (rows["region_id"] != "")]
    if rows.empty:
        return []
    by_file: dict[str, pd.DataFrame] = {f: g for f, g in rows.groupby("source_file", sort=True)}
    # Files with the same regions are one atlas delivered in several files (batches).
    groups: dict[frozenset[str], list[str]] = {}
    for name, block in by_file.items():
        groups.setdefault(frozenset(block["region_id"]), []).append(name)
    merged: dict[str, list[str]] = {}
    for regions, files in groups.items():
        # A file whose regions are a subset of another's (a partial re-delivery) joins it.
        host = next((fs for rs, fs in groups.items() if rs is not regions and regions < rs), None)
        merged.setdefault((host or files)[0], []).extend(files if host is None else files)
    out: list[RegionSet] = []
    for first, files in sorted(merged.items()):
        files = sorted(set(files))
        block = rows[rows["source_file"].isin(files)]
        counts = block.groupby("region_id")["n_rows"].sum()
        ids = sorted(counts.index.astype(str))
        name = Path(first).stem or first or "(no source file)"
        if len(files) > 1:
            name += f" +{len(files) - 1}"
        split = {r: split_variant(r) for r in ids}
        with_variant = [r for r in ids if split[r][1]]
        if ids and len(with_variant) >= _VARIANT_SHARE * len(ids):
            for variant in sorted({split[r][1] for r in with_variant}, key=_variant_sort):
                members = [r for r in ids if split[r][1] == variant]
                out.append(RegionSet(key=f"{first}@{variant}", label=f"{name} · {variant} ({len(members)} regions)",
                                     region_ids=members, source_files=files, variant=variant,
                                     n_rows=int(counts[members].sum())))
            rest = [r for r in ids if not split[r][1]]
            if rest:
                out.append(RegionSet(key=f"{first}@", label=f"{name} · no suffix ({len(rest)} regions)",
                                     region_ids=rest, source_files=files, n_rows=int(counts[rest].sum())))
            continue
        out.append(RegionSet(key=first, label=f"{name} ({len(ids)} regions)", region_ids=ids,
                             source_files=files, n_rows=int(counts.sum())))
    return out


#: Keys the Statmodels selector saved before region sets were read from the data.
LEGACY_ATLAS_KEYS = ("desikan", "vascular-0", "vascular-8", "vascular-12", "cortical", "subcortical")


def _is_vascular(rs: RegionSet) -> bool:
    return any(re.search(r"(^|_)(mca|aca|pca|basilar|watershed)($|_)", s) for s in rs.stems)


def resolve_region_set(sets: list[RegionSet], key: str | None) -> RegionSet | None:
    """The set *key* names: a :class:`RegionSet` key, or one of :data:`LEGACY_ATLAS_KEYS` matched by
    content (``vascular-8`` → the vascular set of variant 8, else the unsuffixed vascular set;
    ``desikan`` → the set with ``ctx_`` parcels; ``cortical`` / ``subcortical`` → by file name).
    ``None`` for an empty key or no match (load every region)."""
    token = str(key or "").strip()
    if not token or not sets:
        return None
    for rs in sets:
        if rs.key == token:
            return rs
    low = token.lower()
    if low.startswith("vascular"):
        variant = low.partition("-")[2]
        vascular = [rs for rs in sets if _is_vascular(rs)]
        return (next((rs for rs in vascular if rs.variant == variant), None)
                or next((rs for rs in vascular if not rs.variant), None)
                or (vascular[0] if vascular else None))
    if low == "desikan":
        return next((rs for rs in sets if any(r.startswith(("ctx_", "ctx-")) for r in rs.region_ids)), None)
    if low in {"cortical", "subcortical"}:
        def is_sub(rs: RegionSet) -> bool:
            return any("subcort" in f.lower() for f in rs.source_files)
        return next((rs for rs in sets if is_sub(rs) == (low == "subcortical")), None)
    # A key saved against files since renamed: match by file name without the extension.
    stem, _, variant = token.partition("@")
    return next((rs for rs in sets if Path(rs.key.partition("@")[0]).stem == Path(stem).stem
                 and rs.variant == variant), None)


__all__ = [
    "IMAGE_KEYS",
    "LEGACY_ATLAS_KEYS",
    "RegionSet",
    "image_inventory",
    "image_modalities",
    "image_variables",
    "region_sets",
    "resolve_region_set",
    "split_variant",
    "table_inventory",
    "table_path",
]
