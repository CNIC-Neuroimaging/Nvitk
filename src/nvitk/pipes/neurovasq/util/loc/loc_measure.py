"""Shared LOC-wise hemodynamic measurement (stage-6 core)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from nvitk.core.array import as_backend_array
from nvitk.core.backend import setup
from nvitk.measure.cross_section import (
    ThrAlgorithm,
    cross_section_at_loc,
    flow_series_ml_s,
    masked_plane_velocity_series,
)
from nvitk.measure.hemodynamics import (
    mean_velocity_mm_s,
    pulsatility_index,
    resistivity_index,
)
from nvitk.pipes.neurovasq.labels import neurovasq_vessel_name
from nvitk.pipes.neurovasq.util.hemodynamics.flow_direction import FlowDirection

setup(globals())


def measure_loc_row(
    row: dict[str, Any],
    *,
    mag: np.ndarray,
    cd: np.ndarray,
    vel_mag: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    voxel_spacing: tuple[float, float, float],
    cross_section_radius_vox: float = 10.0,
    measure_resegment: bool = False,
    thr_algorithm: ThrAlgorithm = "lsthr",
    cross_section_res: int = 0,
    cross_section_plane_interp: int = 1,
    cs_supersampling: bool = True,
    volume_seg: np.ndarray | None = None,
    direction: FlowDirection | None = None,
) -> dict[str, float | int | str]:
    """PI/RI and time series for one LOC row (stage-5 ``locs.csv`` format).

    The flow is **signed**: the LOC's tangent is first oriented by *direction*
    (:class:`~nvitk.pipes.neurovasq.util.hemodynamics.flow_direction.FlowDirection`; positive =
    the vessel's expected direction, ``loc_flow_convention``), so a reversal stays a reversal
    and the communicating arteries keep their direction. Without *direction* the stage-5 tangent
    is used as is (arbitrary sign)."""
    vid = int(row["vessel_id"])
    vname = (row.get("vessel_name") or "").strip() or neurovasq_vessel_name(vid)
    center = np.array(
        [
            float(row["centerline_x"]),
            float(row["centerline_y"]),
            float(row["centerline_z"]),
        ],
        dtype=np.float64,
    )
    tang = np.array(
        [float(row["tangent_x"]), float(row["tangent_y"]), float(row["tangent_z"])],
        dtype=np.float64,
    )
    oriented = direction.orient(vid, center, tang) if direction is not None else None
    if oriented is not None:
        tang = np.asarray(oriented.tangent, dtype=np.float64)
    xs = cross_section_at_loc(
        center,
        tang,
        mag=mag,
        cd=cd,
        vel_mag=vel_mag,
        voxel_spacing=voxel_spacing,
        radius_vox=cross_section_radius_vox,
        cross_section_res=cross_section_res,
        plane_interp_order=int(cross_section_plane_interp),
        cs_supersampling=cs_supersampling,
        measure_resegment=measure_resegment,
        thr_algorithm=thr_algorithm,
        volume_seg=volume_seg,
        volume_label_id=vid,
    )
    area_mm2 = float(xs.area_mm2)
    vel_ts = masked_plane_velocity_series(
        vx,
        vy,
        vz,
        xs,
        plane_interp_order=int(cross_section_plane_interp),
    )
    vel_ts = as_backend_array(vel_ts).astype(np.float64).reshape(-1)
    flow_ts = flow_series_ml_s(vel_ts, area_mm2)
    flow_2d = flow_ts.reshape(1, -1)
    mean_flow = float(np.mean(flow_ts))
    nt = int(vx.shape[3])

    loc_role = str(row.get("loc_role") or "").strip()
    seg_raw = row.get("segment_id")
    try:
        segment_id: int | str = int(seg_raw) if seg_raw not in (None, "") else ""
    except (TypeError, ValueError):
        segment_id = str(seg_raw) if seg_raw is not None else ""

    rec: dict[str, float | int | str] = {
        "vessel_id": vid,
        "vessel_name": vname,
        "segment_id": segment_id,
        "loc_role": loc_role,
        "loc_cross_section_radius_vox": float(cross_section_radius_vox),
        "loc_cross_section_area_mm2": float(area_mm2),
        "loc_mean_velocity_mm_s": float(mean_velocity_mm_s(vel_ts)),
        "loc_mean_flow_ml_s": mean_flow,
        "loc_pi": float(pulsatility_index(flow_2d)[0]),
        "loc_ri": float(resistivity_index(flow_2d)[0]),
        "loc_flow_sign": int(np.sign(mean_flow)) if np.isfinite(mean_flow) else 0,
        "loc_flow_convention": oriented.convention if oriented is not None else "",
        "loc_flow_direction_basis": oriented.basis if oriented is not None else "unoriented",
    }
    for t in range(nt):
        rec[f"loc_velocity_mm_s_t{t}"] = float(vel_ts[t])
        rec[f"loc_flow_ml_s_t{t}"] = float(flow_ts[t])
    return rec


def run_loc_measurements(
    loc_rows: list[dict[str, Any]],
    *,
    mag: np.ndarray,
    cd: np.ndarray,
    vel_mag: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    voxel_spacing: tuple[float, float, float],
    cross_section_radius_vox: float = 10.0,
    measure_resegment: bool = False,
    thr_algorithm: ThrAlgorithm = "lsthr",
    cross_section_res: int = 0,
    cross_section_plane_interp: int = 1,
    cs_supersampling: bool = True,
    volume_seg: np.ndarray | None = None,
    direction: FlowDirection | None = None,
) -> list[dict[str, float | int | str]]:
    """Measure all LOCs; returns rows suitable for ``loc_measurements.csv`` (signed flow,
    :func:`measure_loc_row`)."""
    if vx.ndim != 4:
        raise ValueError("Expected 4D phase volumes for LOC-wise time series.")
    out: list[dict[str, float | int | str]] = []
    for row in loc_rows:
        out.append(
            measure_loc_row(
                row,
                mag=mag,
                cd=cd,
                vel_mag=vel_mag,
                vx=vx,
                vy=vy,
                vz=vz,
                voxel_spacing=voxel_spacing,
                cross_section_radius_vox=cross_section_radius_vox,
                measure_resegment=measure_resegment,
                thr_algorithm=thr_algorithm,
                cross_section_res=cross_section_res,
                cross_section_plane_interp=cross_section_plane_interp,
                cs_supersampling=cs_supersampling,
                volume_seg=volume_seg,
                direction=direction,
            )
        )
    return out


__all__ = ["measure_loc_row", "run_loc_measurements"]
