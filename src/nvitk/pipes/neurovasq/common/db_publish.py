"""Publish neurovasq (4D-Flow) stage-6 measurements into the NVITK ``image_measurements`` table.

Long-form rows go under pipeline ``4dflow_v1`` (aliases ``neurovasq`` / ``latest`` / ``v1``; see
:func:`neurovasq_pipeline_catalog_spec`), which every publish registers as the dataset's default
4D-flow pipeline. It is the only 4D-flow version a dataset keeps: re-runs overwrite the values of
the same ``(subject_uid, pipeline_id, variable_id, region_id, frame_index)``, and
:mod:`nvitk.pipes.neurovasq.sync_measurements` replaces a subject's rows as a whole.

What it measures: stage-4 masks with the ICA / basilar region growing, the blood flood for the
A1 / M1 / P1 and A2 / M2 / P2, the ICA siphon correction, and a mid LOC on every A2 / M2 / P2
(regions ``LACA_A2`` ... ``RPCA_P2``); the A1 / M1 / P1 are named ``LACA_A1`` ... ``RPCA_P1``.

Sources (written by :mod:`nvitk.pipes.neurovasq.stage6_measure`):

- ``loc_measurements.csv``: per-LOC ``pi``, ``ri``, ``flow_mean`` (mL/min),
  ``cross_section_area`` (mm2), ``velocity_mean`` (mm/s), and the per-frame
  ``flow_tseries`` (mL/min). Includes surviving PCOMMs (``LPCOMM`` / ``RPCOMM``) when
  stage-5 placed mid-LOCs; ACOMM is never measured.
- ``vessel_hemodynamics.csv``: per-root ``pitc_slope`` / ``pitc_intercept`` / ``pwv``
  (Bjornfoot) / ``pwv_fielding_xcor`` and per-branch ``damping_index``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from nvitk.core.logger import Logger
from nvitk.db.exceptions import SettingsError, TableNotFoundError
from nvitk.db.repo import DataRepo, get_repo, get_repo_from_settings
from nvitk.db.settings_paths import sge_dataset_root_path
from nvitk.db.storage import utc_now_iso

log = Logger()

NEUROVASQ_PIPELINE_ID = "4dflow_v1"
#: ``source_table`` prefix of rows whose flows are signed (positive = the vessel's expected
#: direction, :mod:`~nvitk.pipes.neurovasq.util.hemodynamics.flow_direction`).
SIGNED_SOURCE_PREFIX = "neurovasq_stage6_signed"
NEUROVASQ_PIPELINE_NAME = "NeuroVasQ"
NEUROVASQ_MODALITY = "4dflow"
NEUROVASQ_PIPELINE_ALIASES = ("neurovasq", "latest", "current", "last", "v1", "1")

_UPSERT_KEY = ["subject_uid", "pipeline_id", "variable_id", "region_id", "frame_index"]
_ML_S_TO_ML_MIN = 60.0


def count_pcomm_rows(rows: pd.DataFrame) -> dict[str, int]:
    """Count published rows for LPCOMM / RPCOMM (by ``region_id``)."""
    if rows is None or rows.empty or "region_id" not in rows.columns:
        return {"LPCOMM": 0, "RPCOMM": 0, "total": 0}
    regions = rows["region_id"].astype(str)
    counts = {
        "LPCOMM": int((regions == "LPCOMM").sum()),
        "RPCOMM": int((regions == "RPCOMM").sum()),
    }
    counts["total"] = counts["LPCOMM"] + counts["RPCOMM"]
    return counts


def neurovasq_pipeline_catalog_spec() -> dict[str, Any]:
    """Dataset catalog entry registering ``4dflow_v1`` as the default 4D-flow pipeline."""
    return {
        "pipeline_id": NEUROVASQ_PIPELINE_ID,
        "pipeline_name": NEUROVASQ_PIPELINE_NAME,
        "modality": NEUROVASQ_MODALITY,
        "is_default": True,
        "aliases": list(NEUROVASQ_PIPELINE_ALIASES),
    }


def register_default_pipeline(repo: DataRepo, spec: dict[str, Any]) -> None:
    """Register *spec* as its modality's default pipeline in *repo*'s catalog
    (:meth:`~nvitk.db.catalog.DatasetCatalog.register_default_pipeline`). A read-only manifest
    only logs a warning: the rows are published all the same, under their ``pipeline_id``."""
    try:
        if repo.catalog.register_default_pipeline(spec):
            log.info("registered %s as the default %s pipeline", spec["pipeline_id"], spec["modality"])
    except OSError as exc:
        log.warning("could not register %s as the default %s pipeline (%s); its rows are published, "
                    "set it in measurement_pipelines.json by hand", spec["pipeline_id"], spec["modality"], exc)


def resolve_repo(repo: DataRepo | None = None, *, prefer_sge: bool | None = None) -> DataRepo:
    """Resolve a :class:`DataRepo`, preferring the cluster dataset under SGE."""
    if repo is not None:
        return repo
    use_sge = prefer_sge
    if use_sge is None:
        use_sge = os.environ.get("NVITK_SGE", "").lower() in ("1", "true", "yes")
    if use_sge and sge_dataset_root_path(must_exist=True) is not None:
        return get_repo(prefer_sge=True)
    got = get_repo_from_settings()
    if isinstance(got, tuple):
        return got[0]
    return got


def _sge_db_publish_enabled() -> bool:
    """True if running under SGE (``NVITK_SGE`` truthy) with a reachable cluster dataset root."""
    if os.environ.get("NVITK_SGE", "").lower() not in ("1", "true", "yes"):
        return False
    return sge_dataset_root_path(must_exist=True) is not None


def _measurement_row(
    *,
    subject_uid: str,
    variable_id: str,
    value: float,
    region_id: str,
    frame_index: Any,
    unit: str,
    source_file: str,
    updated_at: str,
    signed: bool = False,
) -> dict[str, Any]:
    """Build one ``image_measurements`` row dict for a neurovasq measurement value. *signed* marks
    flows measured with oriented plane normals (stage 6 since 2026-12-03; ``source_table``
    ``neurovasq_stage6_signed::…``), which stage 9 needs before it can use the PComm terms."""
    return {
        "subject_uid": str(subject_uid),
        "session_id": pd.NA,
        "modality": NEUROVASQ_MODALITY,
        "region_id": str(region_id) if region_id else pd.NA,
        "region_label": str(region_id) if region_id else pd.NA,
        "frame_index": frame_index if frame_index is not None else pd.NA,
        "variable_id": str(variable_id),
        "value_num": float(value),
        "value_text": pd.NA,
        "unit": unit,
        "value_kind": "float",
        "pipeline_id": NEUROVASQ_PIPELINE_ID,
        "pipeline_name": NEUROVASQ_PIPELINE_NAME,
        "qc_status": pd.NA,
        "source_asset": pd.NA,
        "source_table": f"{SIGNED_SOURCE_PREFIX if signed else 'neurovasq_stage6'}::{source_file}",
        "source_file": source_file,
        "source_sheet": pd.NA,
        "source_column": pd.NA,
        "source_batch_id": pd.NA,
        "measured_at": pd.NaT,
        "updated_at": updated_at,
    }


def _finite(value: Any) -> float | None:
    """Coerce *value* to a float, or ``None`` if it's missing/non-numeric."""
    v = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(v):
        return None
    return float(v)


def _select_init_loc_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one LOC row per ``vessel_name``: prefer ``init`` / ``segment_id==0``.

    Stage 5 writes ACA/MCA/PCA as init then fin under the same vessel name.
    Older CSVs without ``loc_role`` keep the first row per vessel (init order).
    """
    if df.empty or "vessel_name" not in df.columns:
        return df
    has_role = "loc_role" in df.columns
    has_seg = "segment_id" in df.columns
    keep_idx: list[Any] = []
    for _name, group in df.groupby("vessel_name", sort=False, dropna=False):
        if len(group) == 1:
            keep_idx.append(group.index[0])
            continue
        chosen_idx = None
        if has_role:
            roles = group["loc_role"].astype(str).str.strip().str.lower()
            init_mask = roles == "init"
            if init_mask.any():
                chosen_idx = group.index[init_mask][0]
        if chosen_idx is None and has_seg:
            segs = pd.to_numeric(group["segment_id"], errors="coerce")
            zero_mask = segs == 0
            if zero_mask.any():
                chosen_idx = group.index[zero_mask][0]
        if chosen_idx is None:
            chosen_idx = group.index[0]
        keep_idx.append(chosen_idx)
    return df.loc[keep_idx].reset_index(drop=True)


def _rows_from_loc_measurements(
    subject_uid: str, loc_csv: Path, updated_at: str
) -> list[dict[str, Any]]:
    """Build ``image_measurements`` rows (PI/RI/mean-flow scalars and per-frame flow time series) from
    a subject's ``loc_measurements.csv``, keeping one init-role row per vessel."""
    if not loc_csv.is_file():
        return []
    df = pd.read_csv(loc_csv)
    if df.empty:
        return []
    # Signed stage-6 output carries the flow convention it was oriented by.
    signed = "loc_flow_convention" in df.columns
    df = _select_init_loc_rows(df)
    flow_cols = sorted(
        (c for c in df.columns if str(c).startswith("loc_flow_ml_s_t")),
        key=lambda c: int(str(c).rsplit("_t", 1)[1]),
    )
    out: list[dict[str, Any]] = []
    src = "loc_measurements.csv"
    for _, row in df.iterrows():
        region = str(row.get("vessel_name") or "").strip()
        if not region:
            continue
        scalar_map = {
            "pi": (_finite(row.get("loc_pi")), "dimensionless"),
            "ri": (_finite(row.get("loc_ri")), "dimensionless"),
        }
        mean_flow = _finite(row.get("loc_mean_flow_ml_s"))
        if mean_flow is not None:
            scalar_map["flow_mean"] = (mean_flow * _ML_S_TO_ML_MIN, "mL/min")
        # Stage 9 gates every flow check on caliber: a vessel under the 0.8 mm
        # hypoplasia threshold carries almost no flow by anatomy, and without an
        # area it is scored against a patent-vessel band instead.
        area = _finite(row.get("loc_cross_section_area_mm2"))
        if area is not None:
            scalar_map["cross_section_area"] = (area, "mm2")
        # Signed since 2026-12-03 (positive = expected direction); a magnitude before.
        mean_velocity = _finite(row.get("loc_mean_velocity_mm_s"))
        if mean_velocity is not None:
            scalar_map["velocity_mean"] = (mean_velocity, "mm/s")
        for var, (val, unit) in scalar_map.items():
            if val is None:
                continue
            out.append(
                _measurement_row(
                    subject_uid=subject_uid,
                    variable_id=var,
                    value=val,
                    region_id=region,
                    frame_index=pd.NA,
                    unit=unit,
                    source_file=src,
                    updated_at=updated_at,
                    signed=signed,
                )
            )
        for col in flow_cols:
            val = _finite(row.get(col))
            if val is None:
                continue
            frame = int(str(col).rsplit("_t", 1)[1])
            out.append(
                _measurement_row(
                    subject_uid=subject_uid,
                    variable_id="flow_tseries",
                    value=val * _ML_S_TO_ML_MIN,
                    region_id=region,
                    frame_index=frame,
                    unit="mL/min",
                    source_file=src,
                    updated_at=updated_at,
                    signed=signed,
                )
            )
    return out


def _rows_from_vessel_hemodynamics(
    subject_uid: str, vessel_csv: Path, updated_at: str
) -> list[dict[str, Any]]:
    """Build ``image_measurements`` rows from a subject's ``vessel_hemodynamics.csv`` (PITC/PWV and
    related per-vessel indices)."""
    if not vessel_csv.is_file():
        return []
    df = pd.read_csv(vessel_csv)
    if df.empty:
        return []
    out: list[dict[str, Any]] = []
    src = "vessel_hemodynamics.csv"
    var_units = {
        "pitc_slope": "1/mm",
        "pitc_intercept": "dimensionless",
        "pwv": "m/s",
        "pwv_fielding_xcor": "m/s",
        "damping_index": "dimensionless",
    }
    col_to_var = {
        "pitc_slope": "pitc_slope",
        "pitc_intercept": "pitc_intercept",
        "pwv_bjornfoot_m_s": "pwv",
        "pwv_fielding_m_s": "pwv_fielding_xcor",
        "damping_index": "damping_index",
    }
    for _, row in df.iterrows():
        region = str(row.get("region_id") or "").strip()
        if not region:
            continue
        for col, var in col_to_var.items():
            if col not in df.columns:
                continue
            val = _finite(row.get(col))
            if val is None:
                continue
            out.append(
                _measurement_row(
                    subject_uid=subject_uid,
                    variable_id=var,
                    value=val,
                    region_id=region,
                    frame_index=pd.NA,
                    unit=var_units[var],
                    source_file=src,
                    updated_at=updated_at,
                )
            )
    return out


def build_image_measurement_rows_from_stage6(
    *,
    subject_uid: str,
    stage6_dir: Path,
) -> pd.DataFrame:
    """Long-form ``image_measurements`` rows from stage-6 CSV outputs."""
    stage6_dir = Path(stage6_dir)
    updated_at = utc_now_iso()
    rows = _rows_from_loc_measurements(
        subject_uid, stage6_dir / "loc_measurements.csv", updated_at
    )
    rows += _rows_from_vessel_hemodynamics(
        subject_uid, stage6_dir / "vessel_hemodynamics.csv", updated_at
    )
    return pd.DataFrame(rows)


def publish_stage6(
    *,
    subject_uid: str,
    stage6_dir: Path,
    repo: DataRepo | None = None,
    prefer_sge: bool | None = None,
    build_sqlite_index: bool = True,
    source_batch_id: str | None = None,
) -> pd.DataFrame:
    """Upsert stage-6 measurements into ``image_measurements`` (overwrite semantics), with
    ``4dflow_v1`` registered as the dataset's default 4D-flow pipeline."""
    repo = resolve_repo(repo, prefer_sge=prefer_sge)
    register_default_pipeline(repo, neurovasq_pipeline_catalog_spec())
    rows = build_image_measurement_rows_from_stage6(
        subject_uid=subject_uid, stage6_dir=stage6_dir
    )
    if rows.empty:
        log.warning("No neurovasq stage6 measurements to publish: %s", stage6_dir)
        return rows
    pcomm = count_pcomm_rows(rows)
    if pcomm["total"]:
        log.info(
            "stage6 publish %s: PCOMM rows LPCOMM=%d RPCOMM=%d (of %d total)",
            subject_uid,
            pcomm["LPCOMM"],
            pcomm["RPCOMM"],
            len(rows),
        )
    else:
        log.info(
            "stage6 publish %s: no LPCOMM/RPCOMM rows among %d measurement(s)",
            subject_uid,
            len(rows),
        )
    if source_batch_id and "source_batch_id" in rows.columns:
        rows = rows.copy()
        rows["source_batch_id"] = str(source_batch_id).strip()
    return repo.upsert_table(
        "image_measurements",
        rows,
        key_columns=_UPSERT_KEY,
        provenance={
            "importer": "neurovasq_stage6_publish",
            "pipeline": NEUROVASQ_PIPELINE_ID,
            "stage6_dir": str(stage6_dir),
        },
        build_sqlite_index=build_sqlite_index,
    )


def maybe_publish_stage6_on_sge(*, subject_uid: str, stage6_dir: Path) -> None:
    """Upsert stage-6 measurements into the cluster DB when running under SGE."""
    if not _sge_db_publish_enabled():
        return
    try:
        rows = publish_stage6(
            subject_uid=subject_uid,
            stage6_dir=stage6_dir,
            prefer_sge=True,
            build_sqlite_index=False,
        )
        if not rows.empty:
            log.info(
                "SGE DB: published %d image_measurements row(s) for %s / %s",
                len(rows),
                subject_uid,
                NEUROVASQ_PIPELINE_ID,
            )
    except Exception as exc:
        log.warning(
            "SGE DB publish skipped for %s / %s (%s): %s",
            subject_uid,
            NEUROVASQ_PIPELINE_ID,
            stage6_dir,
            exc,
        )


def try_publish_stage6(**kwargs: Any) -> tuple[pd.DataFrame | None, str | None]:
    """Best-effort :func:`publish_stage6`; returns ``(rows, error_message)``."""
    try:
        return publish_stage6(**kwargs), None
    except SettingsError as exc:
        return None, f"database not configured ({exc})"
    except TableNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001
        log.warning("neurovasq stage6 DB publish failed: %s", exc)
        return None, str(exc)


__all__ = [
    "NEUROVASQ_MODALITY",
    "NEUROVASQ_PIPELINE_ALIASES",
    "NEUROVASQ_PIPELINE_ID",
    "NEUROVASQ_PIPELINE_NAME",
    "build_image_measurement_rows_from_stage6",
    "count_pcomm_rows",
    "maybe_publish_stage6_on_sge",
    "publish_stage6",
    "neurovasq_pipeline_catalog_spec",
    "register_default_pipeline",
    "resolve_repo",
    "try_publish_stage6",
]
