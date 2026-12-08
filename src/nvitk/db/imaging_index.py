"""The imaging index: what the image GUI knows about XNAT projects and local image folders.

It is kept apart from the analysis datasets (:mod:`nvitk.db.repo`): the Data and QC tabs browse it,
the XNAT setup fills it, and no dataset has to be chosen for any of that. It is a small
:class:`~nvitk.db.repo.DataRepo` of its own, so the XNAT code reads and writes it unchanged:

- tables ``subjects``, ``subject_ids``, ``sessions``, ``scans``, ``assets``: the XNAT projects
  indexed so far (:func:`nvitk.db.xnat.sync_xnat_project`);
- ``catalog/xnat_rules.json``: the projects and the rules mapping series descriptions to
  sequences, and ``catalog/xnat_series.json``: the series descriptions met so far, so the ones no
  rule maps yet can be mapped (:mod:`nvitk.db.config.xnat_rules` reads them from here);
- ``catalog/local_folders.json``: local image folder layouts the Data tab walks, beyond the
  pipelines' own (``local_presets``, ``cohort_dir_rules``).

It lives in ``$NVITK_IMAGING_INDEX``, else ``<user data dir>/imaging_index``
(``~/.local/share/nvitk/imaging_index``). The first time it is opened it takes over what the
configured dataset held for XNAT (its rules, series, local folders and XNAT tables), so an
existing mapping keeps working.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from nvitk.core.logger import Logger

log = Logger()

ENV = "NVITK_IMAGING_INDEX"
LOCAL_FOLDERS_NAME = "local_folders.json"
#: The tables an XNAT refresh writes.
XNAT_TABLES = ("subjects", "subject_ids", "sessions", "scans", "assets")
_MIGRATED_MARK = ".migrated_from"

_repos: dict[str, Any] = {}


def index_root() -> Path:
    """Where the imaging index lives."""
    raw = os.environ.get(ENV, "").strip()
    if raw:
        return Path(raw).expanduser()
    from nvitk.core import config_paths

    return config_paths.default_data_dir() / "imaging_index"


def catalog_dir(root: Path | None = None) -> Path:
    return (root or index_root()) / "catalog"


def index_repo():
    """The index as a :class:`~nvitk.db.repo.DataRepo` (created, and migrated, on first use)."""
    from nvitk.db.repo import DataRepo

    root = index_root()
    key = str(root)
    if key not in _repos:
        fresh = not (root / "catalog").is_dir()
        root.mkdir(parents=True, exist_ok=True)
        repo = DataRepo(root, auto_scaffold=True)
        if fresh:
            _migrate_from_dataset(repo)
        _repos[key] = repo
    return _repos[key]


def _configured_dataset_root() -> Path | None:
    try:
        from nvitk.db.repo import resolve_dataset_root

        root = resolve_dataset_root()
    except Exception:  # noqa: BLE001 - no dataset configured: nothing to take over
        return None
    return root if root.is_dir() and root.resolve() != index_root().resolve() else None


def _migrate_from_dataset(repo: Any) -> None:
    """Copy the configured dataset's XNAT rules, series, local folders and XNAT tables into *repo*."""
    source = _configured_dataset_root()
    if source is None:
        return
    target = catalog_dir(Path(repo.root))
    target.mkdir(parents=True, exist_ok=True)
    for name in ("xnat_rules.json", "xnat_series.json"):
        src = source / "catalog" / name
        if src.is_file() and not (target / name).exists():
            shutil.copy2(src, target / name)
    try:
        from nvitk.db.config.dataset_config import load_dataset_config

        cfg = load_dataset_config(root=source)
        if cfg.local_presets or cfg.cohort_dir_rules:
            save_local_folders({"local_presets": cfg.local_presets, "cohort_dir_rules": cfg.cohort_dir_rules})
    except Exception as exc:  # noqa: BLE001 - an unreadable dataset config only loses the folders
        log.warning(f"imaging index: local folders not taken from {source}: {exc}")
    try:
        from nvitk.db.repo import DataRepo

        dataset = DataRepo(source)
        for table in XNAT_TABLES:
            if dataset.catalog.table_exists(table):
                frame = dataset._load_table_frame(table, use_sqlite=True)
                if not frame.empty:
                    repo.upsert_table(table, frame, provenance={"source": "migrated", "dataset": str(source)})
        repo.build_sqlite_index()
    except Exception as exc:  # noqa: BLE001 - the tables come back with the next XNAT refresh
        log.warning(f"imaging index: XNAT tables not taken from {source}: {exc}")
    (target / _MIGRATED_MARK).write_text(str(source), encoding="utf-8")
    log.info(f"imaging index: took over the XNAT setup of {source} -> {repo.root}")


def indexed_projects() -> list[str]:
    """The XNAT projects the index has sessions of."""
    repo = index_repo()
    if not repo.catalog.table_exists("sessions"):
        return []
    sessions = repo._load_table_frame("sessions", use_sqlite=True)
    if sessions.empty or "project_id" not in sessions.columns:
        return []
    return sorted({str(p) for p in sessions["project_id"].dropna().unique() if str(p).strip()})


def copy_project_to_dataset(dataset: Any, project_id: str, *, cohort_id: str | None = None) -> dict[str, int]:
    """Copy *project_id*'s subjects, ids, sessions, scans and assets from the index into *dataset*
    (a :class:`~nvitk.db.repo.DataRepo`) and enrol its subjects in *cohort_id* (default: the
    project's cohort in the scan mapping, else the project id). Returns the rows copied per table."""
    repo = index_repo()
    counts: dict[str, int] = {}
    if not repo.catalog.table_exists("sessions"):
        return counts
    sessions = repo._load_table_frame("sessions", filters={"project_id": str(project_id)}, use_sqlite=True)
    if sessions.empty:
        return counts
    session_uids = set(sessions["session_uid"].astype(str))
    subject_uids = set(sessions["subject_uid"].dropna().astype(str))
    frames = {"sessions": sessions}
    for table, key, keep in (("scans", "session_uid", session_uids), ("assets", "subject_uid", subject_uids),
                             ("subjects", "subject_uid", subject_uids), ("subject_ids", "subject_uid", subject_uids)):
        if repo.catalog.table_exists(table):
            frame = repo._load_table_frame(table, use_sqlite=True)
            if not frame.empty and key in frame.columns:
                frames[table] = frame[frame[key].astype(str).isin(keep)]
    provenance = {"source": "imaging_index", "project": str(project_id), "index": str(repo.root)}
    for table, frame in frames.items():
        if not frame.empty:
            dataset.upsert_table(table, frame, provenance=provenance)
        counts[table] = int(len(frame))
    if subject_uids:
        from nvitk.db.importers import upsert_cohort_membership_for_subjects
        from nvitk.db.xnat_projects import get_xnat_project

        try:
            default_cohort = get_xnat_project(project_id).cohort_id
        except KeyError:
            default_cohort = ""
        upsert_cohort_membership_for_subjects(
            dataset, (cohort_id or "").strip() or default_cohort or str(project_id), subject_uids,
            source_batch_id=f"imaging_index:{project_id}", membership_source="imaging_index",
        )
    dataset.build_sqlite_index()
    return counts


def local_folders() -> dict[str, Any]:
    """``{"local_presets": [...], "cohort_dir_rules": {...}}`` for the Data tab's local folders."""
    path = catalog_dir() / LOCAL_FOLDERS_NAME
    index_repo()  # migrates on first use
    if not path.is_file():
        return {"local_presets": [], "cohort_dir_rules": {}}
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {"local_presets": list(doc.get("local_presets") or []),
            "cohort_dir_rules": dict(doc.get("cohort_dir_rules") or {})}


def save_local_folders(doc: dict[str, Any]) -> Path:
    path = catalog_dir() / LOCAL_FOLDERS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


__all__ = [
    "ENV",
    "XNAT_TABLES",
    "catalog_dir",
    "copy_project_to_dataset",
    "index_repo",
    "index_root",
    "indexed_projects",
    "local_folders",
    "save_local_folders",
]
