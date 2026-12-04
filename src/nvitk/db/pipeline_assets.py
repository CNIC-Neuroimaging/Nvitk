"""Register neurovasq / eICAB pipeline outputs in the ``assets`` catalog table.

Supports local results trees (``<results>/<subject>/eicab`` and ``.../neurovasq``) and
rows produced by :mod:`nvitk.db.xnat_pipeline_resources` from XNAT experiment
resources with the same labels (``eicab``, ``neurovasq``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from nvitk.core.logger import Logger
from nvitk.db.storage import utc_now_iso
from nvitk.pipes.neurovasq import config as qvt_cfg
from nvitk.pipes.neurovasq.stage1_eicab import _output_has_segmentation
from nvitk.pipes.neurovasq.util.io.qc_report import check_subject_stages

from .repo import DataRepo

log = Logger()

XNAT_RESOURCE_EICAB = qvt_cfg.STAGE1_EICAB_DIR
XNAT_RESOURCE_NEUROVASQ = qvt_cfg.QVT_SUBDIR
XNAT_RESOURCE_4DFLOWS = "4dflows"

from nvitk.db.config.xnat_rules import load_xnat_rules as _load_xnat_rules


def pipeline_resources() -> dict[str, dict[str, Any]]:
    """``pipeline_resources`` of the current dataset's XNAT rules (label -> slot, pipeline id, name...)."""
    return dict(_load_xnat_rules().pipeline_resources)


def bundle_resources() -> tuple[str, ...]:
    """Resource labels indexed / synced as bundle trees (``nvitk-xnat-pipeline-sync``)."""
    return tuple(k for k, v in pipeline_resources().items() if v.get("bundle"))


def gui_resources() -> tuple[str, ...]:
    """Downloadable experiment resources shown in the Data / QC browsers."""
    return tuple(k for k, v in pipeline_resources().items() if v.get("gui"))


def pipeline_filter_slots() -> tuple[str, ...]:
    """Pipeline slots the Data browser always offers as filters (even with an empty catalog)."""
    return _load_xnat_rules().pipeline_filter_slots or tuple(
        str(v["asset_slot"]) for v in pipeline_resources().values()
    )


#: The module constants older code imports, read from the current dataset's rules on access.
_LIVE = {
    "NEUROVASQ_PIPELINE_RESOURCES": bundle_resources,
    "GUI_PIPELINE_RESOURCES": gui_resources,
    "PIPELINE_RESOURCE_TO_SLOT": lambda: {k: str(v["asset_slot"]) for k, v in pipeline_resources().items()},
    "PIPELINE_RESOURCE_TO_PIPELINE_ID": lambda: {k: str(v.get("pipeline_id") or f"{k}_v1")
                                                 for k, v in pipeline_resources().items()},
    "PIPELINE_RESOURCE_TO_NAME": lambda: {k: str(v.get("name") or k) for k, v in pipeline_resources().items()},
    "PIPELINE_FILTER_SLOTS": pipeline_filter_slots,
}


def __getattr__(name: str) -> Any:
    if name in _LIVE:
        return _LIVE[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_DEFAULT_NEUROVASQ_QC_STAGES: tuple[str, ...] = (
    "stage2",
    "stage3",
    "stage4",
    "stage5",
    "stage6",
    "stage7",
)


def resource_label_to_asset_slot(resource_label: str) -> str:
    """Map an XNAT/local pipeline resource label (e.g. ``eicab``) to its ``asset_slot`` name, falling
    back to ``pipeline_<label>`` for unregistered labels."""
    key = str(resource_label).strip().lower()
    spec = pipeline_resources().get(key) or {}
    return str(spec.get("asset_slot") or f"pipeline_{key}")


def resource_label_to_pipeline_id(resource_label: str) -> str:
    """Map a pipeline resource label to its canonical ``pipeline_id``, falling back to
    ``pipeline_<label>`` for unregistered labels."""
    key = str(resource_label).strip().lower()
    spec = pipeline_resources().get(key)
    return str(spec.get("pipeline_id") or f"{key}_v1") if spec is not None else f"pipeline_{key}"


def _is_nifti(path: Path) -> bool:
    """True if *path* has a ``.nii`` or ``.nii.gz`` extension."""
    name = path.name.lower()
    return name.endswith(".nii.gz") or name.endswith(".nii")


def _count_tree_files(root: Path) -> int:
    """Total number of files anywhere under *root* (0 if *root* isn't a directory)."""
    if not root.is_dir():
        return 0
    return sum(1 for p in root.rglob("*") if p.is_file())


def _list_nifti_relpaths(root: Path, *, limit: int = 40) -> list[str]:
    """Paths (relative to *root*) of up to *limit* NIfTI files found anywhere under *root*, sorted."""
    if not root.is_dir():
        return []
    out: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or not _is_nifti(p):
            continue
        out.append(p.relative_to(root).as_posix())
        if len(out) >= limit:
            break
    return out


def describe_local_eicab_resource(resource_dir: Path) -> dict[str, Any]:
    """Summarize a local ``eicab`` output directory: completeness (has a segmentation), file count,
    and a sample of NIfTI file paths."""
    complete = _output_has_segmentation(resource_dir)
    return {
        "resource_label": XNAT_RESOURCE_EICAB,
        "complete": bool(complete),
        "n_files": _count_tree_files(resource_dir),
        "nifti_examples": _list_nifti_relpaths(resource_dir),
    }


def describe_local_neurovasq_resource(
    resource_dir: Path,
    *,
    required_stages: Iterable[str] = _DEFAULT_NEUROVASQ_QC_STAGES,
) -> dict[str, Any]:
    """Summarize a local ``neurovasq`` output directory: per-stage QC completeness (via
    :func:`~nvitk.pipes.neurovasq.util.io.qc_report.check_subject_stages`), overall completeness, file
    count, and a sample of NIfTI file paths."""
    subject = resource_dir.parent.name
    results_root = resource_dir.parent.parent
    checks = check_subject_stages(
        subject,
        list(required_stages),
        results_root=results_root,
        nifti_root=results_root,
    )
    stage_status = {c.stage: {"complete": c.complete, "detail": c.detail} for c in checks}
    complete = all(c.complete for c in checks)
    return {
        "resource_label": XNAT_RESOURCE_NEUROVASQ,
        "complete": bool(complete),
        "n_files": _count_tree_files(resource_dir),
        "required_stages": list(required_stages),
        "stage_status": stage_status,
        "nifti_examples": _list_nifti_relpaths(resource_dir),
    }


def describe_local_pipeline_resource(
    resource_dir: Path,
    resource_label: str,
    *,
    required_neurovasq_stages: Iterable[str] = _DEFAULT_NEUROVASQ_QC_STAGES,
) -> dict[str, Any]:
    """Dispatch to the resource-specific describer for *resource_label* (``eicab``/``neurovasq``), or fall
    back to a generic "does the directory have any files" summary for other pipeline resources."""
    label = str(resource_label).strip().lower()
    if label == XNAT_RESOURCE_EICAB:
        return describe_local_eicab_resource(resource_dir)
    if label == XNAT_RESOURCE_NEUROVASQ:
        return describe_local_neurovasq_resource(
            resource_dir,
            required_stages=required_neurovasq_stages,
        )
    return {
        "resource_label": label,
        "complete": resource_dir.is_dir() and any(resource_dir.rglob("*")),
        "n_files": _count_tree_files(resource_dir),
        "nifti_examples": _list_nifti_relpaths(resource_dir),
    }


def _bundle_asset_row(
    *,
    subject_uid: str,
    resource_label: str,
    source: str,
    asset_path: str,
    exists_locally: bool,
    session_uid: Any = pd.NA,
    experiment_label: str = "",
    source_batch_id: str,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one ``assets`` table row representing a whole pipeline-output bundle (not an individual
    file) for *subject_uid*/*resource_label*, embedding *extra_meta* (e.g. from
    :func:`describe_local_pipeline_resource`) as JSON metadata."""
    slot = resource_label_to_asset_slot(resource_label)
    pipeline_id = resource_label_to_pipeline_id(resource_label)
    pipeline_name = str((pipeline_resources().get(resource_label) or {}).get("name") or resource_label)
    meta: dict[str, Any] = {
        "resource_label": resource_label,
        "asset_slot": slot,
        "bundle": True,
    }
    if experiment_label:
        meta["experiment_label"] = experiment_label
    if extra_meta:
        meta.update(extra_meta)
    sess = session_uid if session_uid is not None else pd.NA
    asset_uid = f"{source}:{subject_uid}:{sess}:{resource_label}:bundle"
    return {
        "asset_uid": asset_uid,
        "subject_uid": subject_uid,
        "session_uid": sess,
        "modality": "pipeline",
        "asset_type": "pipeline_bundle",
        "asset_path": asset_path,
        "resource_label": resource_label,
        "source": source,
        "pipeline_name": pipeline_name,
        "pipeline_id": pipeline_id,
        "exists_locally": bool(exists_locally),
        "asset_slot": slot,
        "metadata_json": json.dumps(meta),
        "source_batch_id": source_batch_id,
        "updated_at": utc_now_iso(),
    }


def register_local_pipeline_tree(
    results_root: str | Path,
    *,
    resources: Iterable[str] | None = None,
    source: str = "local_pipeline",
    source_batch_id: str | None = None,
    required_neurovasq_stages: Iterable[str] = _DEFAULT_NEUROVASQ_QC_STAGES,
) -> pd.DataFrame:
    """Build ``assets`` rows for local ``eicab`` / ``neurovasq`` subject directories."""
    root = Path(results_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Results root is not a directory: {root}")

    batch = source_batch_id or f"local_pipeline_{utc_now_iso().replace(':', '').replace('-', '')}"
    rows: list[dict[str, Any]] = []
    bundles = bundle_resources()
    resource_set = {str(r).strip().lower() for r in (bundles if resources is None else resources) if str(r).strip()}

    for subject_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        subject_uid = subject_dir.name
        for resource_label in bundles:
            if resource_label not in resource_set:
                continue
            resource_dir = subject_dir / resource_label
            if not resource_dir.is_dir():
                continue
            detail = describe_local_pipeline_resource(
                resource_dir,
                resource_label,
                required_neurovasq_stages=required_neurovasq_stages,
            )
            rows.append(
                _bundle_asset_row(
                    subject_uid=subject_uid,
                    resource_label=resource_label,
                    source=source,
                    asset_path=str(resource_dir.resolve()),
                    exists_locally=True,
                    source_batch_id=batch,
                    extra_meta=detail,
                )
            )

    return pd.DataFrame(rows)


def upsert_local_pipeline_assets(
    repo: DataRepo,
    results_root: str | Path,
    *,
    resources: Iterable[str] | None = None,
    source: str = "local_pipeline",
    source_batch_id: str | None = None,
    required_neurovasq_stages: Iterable[str] = _DEFAULT_NEUROVASQ_QC_STAGES,
    dry_run: bool = False,
    build_sqlite_index: bool = False,
) -> pd.DataFrame:
    """Build local pipeline-bundle asset rows via :func:`register_local_pipeline_tree` and upsert them
    into the ``assets`` table (unless ``dry_run`` or the frame is empty)."""
    df = register_local_pipeline_tree(
        results_root,
        resources=resources,
        source=source,
        source_batch_id=source_batch_id,
        required_neurovasq_stages=required_neurovasq_stages,
    )
    if dry_run or df.empty:
        return df
    repo.upsert_table(
        "assets",
        df,
        provenance={
            "source": "local_pipeline",
            "results_root": str(Path(results_root).expanduser().resolve()),
        },
        build_sqlite_index=build_sqlite_index,
    )
    log.info(f"Indexed {len(df)} local pipeline asset row(s) from {results_root}")
    return df


__all__ = [
    "PIPELINE_RESOURCE_TO_PIPELINE_ID",
    "PIPELINE_RESOURCE_TO_SLOT",
    "NEUROVASQ_PIPELINE_RESOURCES",
    "XNAT_RESOURCE_EICAB",
    "XNAT_RESOURCE_NEUROVASQ",
    "describe_local_eicab_resource",
    "describe_local_pipeline_resource",
    "describe_local_neurovasq_resource",
    "register_local_pipeline_tree",
    "resource_label_to_asset_slot",
    "resource_label_to_pipeline_id",
    "upsert_local_pipeline_assets",
]
