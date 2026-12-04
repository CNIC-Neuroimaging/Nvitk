"""XNAT experiment-level resource upload helpers (pipeline-agnostic)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable

from nvitk.core.logger import Logger
from nvitk.db.xnat import _coalesce_attr, classify_scan

log = Logger()

DEFAULT_NEUROVASQ_SCAN_SEQUENCES: frozenset[str] = frozenset(
    {"TOF", "4DFLOW_AP", "4DFLOW_RL", "4DFLOW_FH"}
)

_UPLOAD_IGNORE_DIR_NAMES = frozenset({"__pycache__", ".git", ".ipynb_checkpoints"})
_UPLOAD_IGNORE_SUFFIXES = (".tmp", ".pyc", ".pyo")


def _resolve_subject(project: Any, label: str) -> Any | None:
    """Look up an XNAT subject object in *project* by *label* (direct key match, then a scan of
    label/id/name attributes); ``None`` if not found."""
    subjects_map = getattr(project, "subjects", None) or {}
    if label in subjects_map:
        return subjects_map[label]
    for _key, subj in subjects_map.items():
        uid = str(_coalesce_attr(subj, "label", "id", "name") or _key)
        if uid == label:
            return subj
    return None


def _experiment_label(experiment: Any) -> str:
    """XNAT experiment label (falling back to id), stripped."""
    return str(_coalesce_attr(experiment, "label", "id") or "").strip()


def _experiment_date(experiment: Any) -> Any:
    """*experiment*'s acquisition date as a ``pandas.Timestamp`` (``NaT`` if missing/unparseable)."""
    import pandas as pd

    return pd.to_datetime(_coalesce_attr(experiment, "date"), errors="coerce")


def _classify_experiment_sequences(
    experiment: Any,
    *,
    prefer_sequences: Iterable[str],
) -> set[str]:
    """Classify every scan in *experiment* and return the subset of *prefer_sequences* (sequence keys)
    that were found among them."""
    seq_set = {str(s).strip().upper() for s in prefer_sequences if str(s).strip()}
    found: set[str] = set()
    for scan in getattr(experiment, "scans", {}).values():
        series_description = str(
            _coalesce_attr(scan, "series_description", "type", "label") or ""
        )
        quality = str(_coalesce_attr(scan, "quality") or "")
        classification = classify_scan(series_description, quality)
        if classification is None:
            continue
        sequence = str(classification.get("sequence") or "").strip().upper()
        if sequence in seq_set:
            found.add(sequence)
    return found


def resolve_subject_experiment(
    project: Any,
    subject_label: str,
    *,
    prefer_sequences: Iterable[str] | None = None,
) -> tuple[Any, str]:
    """Return ``(experiment, experiment_label)`` for the best neurovasq MR session."""
    subject = _resolve_subject(project, subject_label)
    if subject is None:
        raise LookupError(
            f"Subject {subject_label!r} not found in XNAT project "
            f"{getattr(project, 'id', lambda: '?')()!r}"
        )

    seqs = prefer_sequences if prefer_sequences is not None else DEFAULT_NEUROVASQ_SCAN_SEQUENCES
    best_exp: Any | None = None
    best_label = ""
    best_score = -1
    best_date = None

    for experiment in getattr(subject, "experiments", {}).values():
        found = _classify_experiment_sequences(experiment, prefer_sequences=seqs)
        score = len(found)
        if score <= 0:
            continue
        exp_label = _experiment_label(experiment)
        exp_date = _experiment_date(experiment)
        if score > best_score:
            best_exp = experiment
            best_label = exp_label
            best_score = score
            best_date = exp_date
            continue
        if score == best_score and best_exp is not None:
            if best_date is None or (exp_date is not None and exp_date > best_date):
                best_exp = experiment
                best_label = exp_label
                best_date = exp_date

    if best_exp is None or not best_label:
        raise LookupError(
            f"No experiment with neurovasq scans found for subject {subject_label!r}"
        )
    return best_exp, best_label


def iter_upload_files(local_dir: Path) -> list[Path]:
    """List files under *local_dir* excluding obvious junk."""
    if not local_dir.is_dir():
        return []
    files: list[Path] = []
    for path in local_dir.rglob("*"):
        if not path.is_file():
            continue
        if any(part in _UPLOAD_IGNORE_DIR_NAMES for part in path.parts):
            continue
        if path.suffix.lower() in _UPLOAD_IGNORE_SUFFIXES:
            continue
        files.append(path)
    return files


def _resource_has_files(resource: Any) -> bool:
    """Return True when an xnatpy resource listing contains at least one file."""
    try:
        if hasattr(resource, "exists") and not resource.exists():
            return False
    except Exception:
        pass
    files = getattr(resource, "files", None)
    if files is None:
        return False
    if callable(files):
        try:
            files = files()
        except Exception:
            return False
    try:
        return bool(len(files))
    except TypeError:
        try:
            return bool(list(files))
        except Exception:
            return False


def _experiment_session(experiment: Any) -> Any:
    """*experiment*'s underlying ``xnat_session`` object, or raise ``RuntimeError`` if unavailable."""
    session = getattr(experiment, "xnat_session", None)
    if session is None:
        raise RuntimeError(
            f"Experiment {_experiment_label(experiment)!r} has no xnat_session"
        )
    return session


def _experiment_base_uri(experiment: Any) -> str:
    """REST base URI for *experiment* (``fulluri``/``uri`` attribute, else ``/data/experiments/<id>``);
    raises ``RuntimeError`` if none can be determined."""
    for attr in ("fulluri", "uri"):
        value = getattr(experiment, attr, None)
        if value:
            return str(value).rstrip("/")
    exp_id = str(_coalesce_attr(experiment, "id", "label") or "").strip()
    if exp_id:
        return f"/data/experiments/{exp_id}"
    raise RuntimeError(
        f"Cannot determine REST URI for experiment {_experiment_label(experiment)!r}"
    )


def _clear_experiment_resource_cache(experiment: Any) -> None:
    """Invalidate xnatpy's cached ``resources`` listing on *experiment* (and the resources object
    itself) so a subsequent access reflects a just-created resource."""
    for obj in (experiment, getattr(experiment, "resources", None)):
        if obj is None:
            continue
        clearcache = getattr(obj, "clearcache", None)
        if callable(clearcache):
            clearcache()


def _create_xnat_resource(experiment: Any, resource_label: str) -> Any:
    """Create an experiment resource via xnatpy REST (same as mixin create_resource)."""
    session = _experiment_session(experiment)
    uri = f"{_experiment_base_uri(experiment)}/resources/{resource_label}"
    log.info(f"Creating XNAT resource {resource_label!r}")
    session.put(uri)
    _clear_experiment_resource_cache(experiment)
    resource = session.create_object(uri)
    resources = getattr(experiment, "resources", None)
    if resources is not None and resource_label in resources:
        return resources[resource_label]
    return resource


def _get_or_create_resource(experiment: Any, resource_label: str) -> Any:
    """Return an experiment resource, creating it on xnatpy when missing."""
    resources = getattr(experiment, "resources", None)
    if resources is None:
        raise RuntimeError("Experiment has no resources collection")
    if resource_label in resources:
        return resources[resource_label]

    create_resource = getattr(experiment, "create_resource", None)
    if callable(create_resource):
        log.info(f"Creating XNAT resource {resource_label!r}")
        return create_resource(resource_label)

    return _create_xnat_resource(experiment, resource_label)


def _stale_resource_files(experiment: Any, resource_label: str, local_root: Path,
                          local_files: list[Path]) -> list[Any]:
    """The files of the experiment's *resource_label* that *local_files* (under *local_root*)
    do not have, by their path inside the resource; empty when the resource does not exist."""
    resources = getattr(experiment, "resources", None)
    if resources is None or resource_label not in resources:
        return []
    resource = resources[resource_label]
    clear = getattr(resource, "clearcache", None)
    if callable(clear):
        clear()  # the listing is cached: an upload just changed it
    keep = {f.relative_to(local_root).as_posix() for f in local_files}
    stale = []
    for remote in list(resource.files.values()):
        path = str(getattr(remote, "path", "") or getattr(remote, "id", "")).lstrip("/")
        if path and path not in keep:
            stale.append(remote)
    return stale


def xnat_resource_has_files(experiment: Any, resource_label: str) -> bool:
    """Return True when *resource_label* exists on *experiment* and has files."""
    resources = getattr(experiment, "resources", None)
    if resources is None:
        return False
    label = str(resource_label).strip()
    key = label if label in resources else None
    if key is None:
        label_l = label.lower()
        try:
            for candidate in resources.keys():
                if str(candidate).strip().lower() == label_l:
                    key = str(candidate)
                    break
        except Exception:
            return False
    if key is None:
        return False
    try:
        resource = resources[key]
    except (KeyError, TypeError, AttributeError):
        return False
    return _resource_has_files(resource)


def upload_directory_to_xnat_resource(
    experiment: Any,
    resource_label: str,
    local_dir: Path | str,
    *,
    overwrite: bool = False,
    replace: bool = False,
    dry_run: bool = False,
) -> int:
    """Upload *local_dir* to an experiment resource via xnatpy ``upload_dir``.

    *replace* makes the resource a mirror of *local_dir*: once the upload went through, the
    resource's files that *local_dir* does not have (left by earlier runs) are deleted. Nothing is
    deleted when the upload fails. Returns the number of files that would be / were uploaded.
    """
    root = Path(local_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Local upload directory not found: {root}")

    files = iter_upload_files(root)
    n_files = len(files)
    if dry_run:
        stale = _stale_resource_files(experiment, resource_label, root, files) if replace else []
        log.info(
            f"[dry-run] would POST resource {resource_label!r} "
            f"<- {root} ({n_files} file(s), overwrite={overwrite})"
            + (f" and delete {len(stale)} file(s) it no longer has" if replace else "")
        )
        return n_files

    staging_root: Path | None = None
    try:
        upload_root = root
        junk_present = any(
            part in _UPLOAD_IGNORE_DIR_NAMES for part in root.parts
        ) or any(p.suffix.lower() in _UPLOAD_IGNORE_SUFFIXES for p in files)
        if junk_present:
            staging_root = Path(tempfile.mkdtemp(prefix="nvitk-xnat-upload-"))
            staging_dest = staging_root / root.name
            shutil.copytree(
                root,
                staging_dest,
                ignore=shutil.ignore_patterns(
                    "__pycache__",
                    "*.pyc",
                    "*.pyo",
                    "*.tmp",
                    ".git",
                    ".ipynb_checkpoints",
                ),
            )
            upload_root = staging_dest
            files = iter_upload_files(upload_root)

        resource = _get_or_create_resource(experiment, resource_label)
        log.info(
            f"POST resource {resource_label!r} <- {root} "
            f"({len(files)} file(s), overwrite={overwrite})"
        )
        upload_dir = getattr(resource, "upload_dir", None)
        if not callable(upload_dir):
            raise RuntimeError(
                f"XNAT resource {resource_label!r} does not support upload_dir "
                f"(got {type(resource).__name__})"
            )
        upload_dir(str(upload_root), overwrite=overwrite or replace)
        if replace:
            stale = _stale_resource_files(experiment, resource_label, upload_root, files)
            for remote in stale:
                remote.delete()
            if stale:
                log.info(f"resource {resource_label!r}: deleted {len(stale)} file(s) of earlier runs")
        return len(files)
    finally:
        if staging_root is not None and staging_root.is_dir():
            shutil.rmtree(staging_root, ignore_errors=True)


__all__ = [
    "DEFAULT_NEUROVASQ_SCAN_SEQUENCES",
    "iter_upload_files",
    "resolve_subject_experiment",
    "upload_directory_to_xnat_resource",
    "xnat_resource_has_files",
]
