"""Vessel-level 4D-flow hemodynamics: PITC and PWV from dense centerline sampling.

This is the mask-aware neurovasq analogue of the QVTplus post-processing PITC/PWV
pipeline. Instead of the MATLAB geometric connectivity search over a single binary
complex-difference (CD) skeleton, it walks a deterministic label-aware tree rooted
at the left ICA, right ICA, and basilar artery, sampling oblique cross-sections
along each vessel's own multilabel ``seg_4dflow`` mask. Sampling uses the same
named bifurcation branches as stage-4 centerline generation (trunk + side arms).

For each station along a vessel it records distance from the root, pulsatility
index (PI), waveform quality, cross-sectional area, and the flow time series. Those
feed:

- **PITC**: weighted linear fit of PI vs distance-from-root per root
  (:func:`~nvitk.measure.hemodynamics.pitc_fit`).
- **PWV**: Bjornfoot waveform-shift optimizer (default DB variable) and Fielding
  cross-correlation (QC), per root.
- **Damping index**: root PI vs downstream branch PI.

**Outputs** (consumed by :mod:`nvitk.pipes.neurovasq.stage6_measure`)

- ``profile_rows``: one row per sampled station (``pitc_profile.csv``).
- ``summary_rows``: one row per root and per branch (``vessel_hemodynamics.csv``).
"""

from __future__ import annotations

from numpy import dtype, ndarray
from numpy._typing._shape import _AnyShape
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.optimize

from nvitk.core.array import as_backend_array, to_numpy
from nvitk.core.backend import map_in_thread_pool
from nvitk.core.logger import Logger
from nvitk.measure.cross_section import (
    ThrAlgorithm,
    cross_section_at_loc,
    masked_plane_velocity_series,
)
from nvitk.measure.hemodynamics import (
    QUALITY_THRESH_DEFAULT,
    accept_pwv,
    cross_correlation_delay_seconds,
    damping_index,
    flow_pulsatile_ml_s,
    flow_per_heart_cycle_ml_s,
    bjornfoot_prepare_waveforms,
    pitc_fit,
    pulsatility_index_qvt,
    pwv_bjornfoot_optimize,
    pwv_fielding_xcor,
    quality_weights,
    station_quality_scores,
    stdv_from_mean_branch,
    time_to_upstroke_seconds,
)
from nvitk.morphology.centerline import centerline_tangents
from nvitk.pipes.neurovasq.labels import (
    NEUROVASQ_LACA_A2,
    NEUROVASQ_LMCA_M2,
    NEUROVASQ_LPCA_P2,
    NEUROVASQ_RACA_A2,
    NEUROVASQ_RMCA_M2,
    NEUROVASQ_RPCA_P2,
    NEUROVASQ_BASILAR,
    NEUROVASQ_COMM_IDS,
    NEUROVASQ_LACA,
    NEUROVASQ_LICA,
    NEUROVASQ_LMCA,
    NEUROVASQ_LPCA,
    NEUROVASQ_LVA,
    NEUROVASQ_RACA,
    NEUROVASQ_RICA,
    NEUROVASQ_RMCA,
    NEUROVASQ_RPCA,
    NEUROVASQ_RVA,
    neurovasq_vessel_name,
)

log = Logger()

_DEFAULT_STRIDE = 1
_DEFAULT_RADIUS_VOX = 10.0
_DEFAULT_BRANCH_WORKERS = max(1, min(4, os.cpu_count() or 4))


def _branch_sample_workers(n_branches: int) -> int:
    """Worker-thread count for per-branch sampling: 1 for a single branch, else
    ``NVITK_PITC_BRANCH_WORKERS`` if set, else the default capped at *n_branches*."""
    if n_branches <= 1:
        return 1
    env = os.environ.get("NVITK_PITC_BRANCH_WORKERS", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return max(1, min(_DEFAULT_BRANCH_WORKERS, n_branches))


@dataclass(frozen=True)
class RootGroup:
    """A PITC/PWV root vessel and its downstream branches."""

    region_id: str
    root_label: int
    branch_labels: tuple[int, ...]


# Label-aware tree (replaces QVTplus geometric SearchDist connectivity + manual
# Exclude/LR rows). Communicating arteries and PCAs on ICA trees are excluded
# from ICA PITC/PWV (PCAs belong under the basilar root only).
ROOT_GROUPS: tuple[RootGroup, ...] = (
    RootGroup("L_ICA", NEUROVASQ_LICA, (NEUROVASQ_LACA, NEUROVASQ_LMCA, NEUROVASQ_LACA_A2, NEUROVASQ_LMCA_M2)),
    RootGroup("R_ICA", NEUROVASQ_RICA, (NEUROVASQ_RACA, NEUROVASQ_RMCA, NEUROVASQ_RACA_A2, NEUROVASQ_RMCA_M2)),
    # VAs are proximal dual starts when present (not distal basilar branches).
    RootGroup("Basilar", NEUROVASQ_BASILAR, (NEUROVASQ_LPCA, NEUROVASQ_RPCA, NEUROVASQ_LPCA_P2, NEUROVASQ_RPCA_P2)),
)

# Hard allow-list per root so mis-tagged or overlapping stations never enter ICA PITC.
PITC_GROUP_ALLOWED_IDS: dict[str, frozenset[int]] = {
    "L_ICA": frozenset({NEUROVASQ_LICA, NEUROVASQ_LACA, NEUROVASQ_LMCA, NEUROVASQ_LACA_A2, NEUROVASQ_LMCA_M2}),
    "R_ICA": frozenset({NEUROVASQ_RICA, NEUROVASQ_RACA, NEUROVASQ_RMCA, NEUROVASQ_RACA_A2, NEUROVASQ_RMCA_M2}),
    "Basilar": frozenset({NEUROVASQ_BASILAR, NEUROVASQ_LPCA, NEUROVASQ_RPCA, NEUROVASQ_LPCA_P2, NEUROVASQ_RPCA_P2,
                          NEUROVASQ_LVA, NEUROVASQ_RVA}),
}


@dataclass
class StationGeometryViz:
    """One sampled cross-section station for Napari overlays."""

    vessel_id: int
    vessel_name: str
    station_index: int
    centerline_x: float
    centerline_y: float
    centerline_z: float
    distance_mm: float
    pi: float
    quality: float
    area_mm2: float
    used_for_pwv: bool = False
    pwv_weight_area: float = float("nan")
    pwv_weight_quality: float = float("nan")
    pwv_xcor_time_s: float = float("nan")
    pwv_time_to_upstroke_s: float = float("nan")
    pwv_bjornfoot_weighted_rms: float = float("nan")
    pwv_bjornfoot_delay_residual_s: float = float("nan")
    pwv_bjornfoot_waveform_corr: float = float("nan")


@dataclass
class VesselGeometryViz:
    """Oriented centerline polyline and its stations for one vessel."""

    vessel_id: int
    vessel_name: str
    polyline_oriented: np.ndarray
    distance_offset_mm: float
    stations: list[StationGeometryViz] = field(default_factory=list)


@dataclass
class RegionGeometryViz:
    """Per-root geometry for PITC/PWV Napari visualization."""

    region_id: str
    root_label: int
    root_polyline_oriented: np.ndarray
    root_init_xyz: np.ndarray
    root_fin_xyz: np.ndarray
    pitc_slope: float
    pitc_intercept: float
    pitc_r2: float
    pitc_n: int
    global_pi: float
    quality_thresh: float
    pwv_bjornfoot_m_s: Any = ""
    pwv_fielding_m_s: Any = ""
    pwv_r_fielding: Any = ""
    pwv_n_stations: int = 0
    vessels: dict[str, VesselGeometryViz] = field(default_factory=dict)
    excluded_segments: list[np.ndarray] = field(default_factory=list)
    # Extra proximal starts (e.g. LVA + RVA tips when both vertebrals are present).
    root_init_extra_xyz: list[np.ndarray] = field(default_factory=list)


@dataclass
class VesselHemodynamicsResult:
    """Station-level profile rows and per-region summary rows.

    ``region_plot_data`` is populated only when ``collect_plot_data=True`` and holds
    the per-station arrays (PI, quality, flow waveforms, PWV cross-correlation
    diagnostics) needed to render the paper-style measurement figures.

    ``geometry_by_region`` is populated alongside ``region_plot_data`` and holds
    oriented polylines, geometric root init/fin endpoints, and station XYZ for
    Napari overlays.

    ``volume_seg`` is the island-cleaned multilabel mask used for sampling (and
    for PITC branch mask export).
    """

    profile_rows: list[dict[str, Any]] = field(default_factory=list)
    summary_rows: list[dict[str, Any]] = field(default_factory=list)
    region_plot_data: dict[str, dict[str, Any]] = field(default_factory=dict)
    geometry_by_region: dict[str, RegionGeometryViz] = field(default_factory=dict)
    all_label_waveforms: dict[int, dict[str, Any]] = field(default_factory=dict)
    volume_seg: np.ndarray | None = None


# Geometry helpers


def _arc_length_mm(points_xyz: np.ndarray, voxel_spacing: tuple[float, float, float]) -> np.ndarray:
    """Cumulative arc length in mm along an ordered polyline (anisotropic spacing)."""
    pts = (as_backend_array(points_xyz)).astype("float64")
    if pts.shape[0] < 2:
        return np.zeros(pts.shape[0], dtype="float64")
    sp = as_backend_array(voxel_spacing).astype("float64").reshape(3)
    diffs = np.diff(pts, axis=0) * sp[None, :]
    seg = np.linalg.norm(diffs, axis=1)
    return np.concatenate([as_backend_array([0.0]), np.cumsum(as_backend_array(seg))])


def _orient_polyline(points_xyz: np.ndarray, anchor_xyz: np.ndarray) -> np.ndarray:
    """Return *points_xyz* ordered so index 0 is the endpoint nearest *anchor_xyz*."""
    pts = (as_backend_array(points_xyz)).astype("float64")
    if pts.shape[0] < 2:
        return pts
    anchor = as_backend_array(anchor_xyz).astype("float64").reshape(3)
    d_first = float(np.linalg.norm(pts[0] - anchor))
    d_last = float(np.linalg.norm(pts[-1] - anchor))
    return pts if d_first <= d_last else pts[::-1].copy()


def _root_proximal_anchor(points_xyz: np.ndarray) -> np.ndarray:
    """Proximal (inferior, min-Z) endpoint of a root vessel polyline."""
    pts = (as_backend_array(points_xyz)).astype("float64")
    if pts.shape[0] == 0:
        return np.zeros(3, dtype="float64")
    endpoints = np.vstack([pts[0], pts[-1]])
    return endpoints[int(np.argmin(endpoints[:, 2]))]


# Station sampling


def _assign_branch_qualities(
    rows: list[dict[str, Any]],
    *,
    quality_metric: str,
) -> None:
    """Attach per-station Q scores along one vessel branch."""
    if not rows:
        return
    flow_matrix = np.vstack([as_backend_array(r["flow_ts"]).astype("float64") for r in rows])
    areas = np.array([float(r["area_mm2"]) for r in rows], dtype=np.float64)
    circs = np.array([float(r["circularity"]) for r in rows], dtype=np.float64)
    fpc = flow_matrix.mean(axis=1)
    if quality_metric == "stdv_from_mean":
        quals = stdv_from_mean_branch(fpc, areas, circs, flow_matrix)
    else:
        quals = station_quality_scores(flow_matrix, metric="waveform")
    for row, q in zip(rows, quals):
        row["quality"] = float(q)
        row["quality_metric"] = quality_metric


def _sample_vessel_stations(
    points_xyz: np.ndarray,
    label_id: int,
    *,
    distance_offset_mm: float,
    cd: np.ndarray,
    mag: np.ndarray,
    vel_mag: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    volume_seg: np.ndarray,
    voxel_spacing: tuple[float, float, float],
    stride: int,
    radius_vox: float,
    measure_resegment: bool = False,
    label_constrain: bool = True,
    thr_algorithm: ThrAlgorithm = "lsthr",
    cross_section_res: int = 0,
    plane_interp_order: int = 1,
    cs_supersampling: bool = True,
    quality_metric: str = "stdv_from_mean",
    branch_name: str | None = None,
) -> list[dict[str, Any]]:
    """Sample cross-sections along one vessel; return per-station metric dicts."""
    pts = (as_backend_array(points_xyz)).astype("float64")
    if pts.shape[0] < 2:
        return []
    tangents = (centerline_tangents(pts, k_half=2))
    arc = _arc_length_mm(pts, voxel_spacing)
    step = max(1, int(stride))
    vname = str(branch_name) if branch_name else neurovasq_vessel_name(int(label_id))
    rows: list[dict[str, Any]] = []
    for idx in range(0, pts.shape[0], step):
        try:
            cs = cross_section_at_loc(
                pts[idx],
                tangents[idx],
                mag=mag,
                cd=cd,
                vel_mag=vel_mag,
                voxel_spacing=voxel_spacing,
                radius_vox=radius_vox,
                cross_section_res=cross_section_res,
                plane_interp_order=plane_interp_order,
                cs_supersampling=cs_supersampling,
                measure_resegment=measure_resegment,
                thr_algorithm=thr_algorithm,
                volume_seg=volume_seg,
                volume_label_id=int(label_id),
                label_constrain=label_constrain,
            )
        except Exception as exc:  # noqa: BLE001 - keep profiling other stations
            log.warning(f"label {label_id}: cross-section failed at station {idx}: {exc}")
            continue
        if cs.area_mm2 <= 0.0 or not bool(np.any(cs.mask_2d)):
            continue
        vel_ts = masked_plane_velocity_series(
            vx, vy, vz, cs, plane_interp_order=plane_interp_order
        )
        # Signed flow: the polyline runs proximal -> distal (root trunk from its inferior tip,
        # branches from the end nearest the root), so its tangents point downstream and a
        # positive Q is antegrade; a reversal keeps its sign.
        flow_ts = flow_pulsatile_ml_s(vel_ts, cs.area_mm2)
        pi = pulsatility_index_qvt(flow_ts)
        if not np.isfinite(pi):
            continue
        rows.append(
            {
                "vessel_id": int(label_id),
                "vessel_name": vname,
                "station_index": int(idx),
                "distance_mm": float(distance_offset_mm + arc[idx]),
                "pi": float(pi),
                "quality": 0.0,
                "quality_metric": quality_metric,
                "area_mm2": float(cs.area_mm2),
                "circularity": float(cs.circularity),
                "flow_mean_ml_s": flow_per_heart_cycle_ml_s(flow_ts),
                "flow_ts": flow_ts,
            }
        )
    _assign_branch_qualities(rows, quality_metric=quality_metric)
    return rows


def build_all_label_waveforms(
    centerlines: dict[int, np.ndarray],
    *,
    volume_seg: np.ndarray,
    cd: np.ndarray,
    mag: np.ndarray,
    vel_mag: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    voxel_spacing: tuple[float, float, float],
    radius_vox: float,
    region_waveforms: dict[int, dict[str, Any]] | None = None,
    affine: Any = None,
) -> dict[int, dict[str, Any]]:
    """Midpoint flow waveforms for every labeled centerline (arterial + venous), signed by the
    stage-6 flow convention (:mod:`~nvitk.pipes.neurovasq.util.hemodynamics.flow_direction`;
    *affine*: the image's voxel -> RAS, for its anatomical directions).

    Venous labels present in *volume_seg* are included even when *centerlines*
    only carries arterial tree polylines (PITC/PWV root groups).
    """
    from nvitk.morphology.centerline import compute_centerlines
    from nvitk.pipes.neurovasq.labels import NEUROVASQ_VENOUS_LABEL_IDS
    from nvitk.pipes.neurovasq.util.loc.loc_selection import pick_mid_loc_index

    cls = {int(k): (as_backend_array(v)).astype("float64") for k, v in centerlines.items()}
    present_venous = {
        int(v)
        for v in np.unique(as_backend_array(volume_seg))
        if int(v) in NEUROVASQ_VENOUS_LABEL_IDS
    }
    missing_venous = sorted(lid for lid in present_venous if lid not in cls)
    if missing_venous:
        venous_cls = compute_centerlines(
            volume_seg,
            labels=missing_venous,
            min_points=3,
        )
        for lid, pts in venous_cls.items():
            cls[int(lid)] = (as_backend_array(pts)).astype("float64")

    from nvitk.pipes.neurovasq.util.hemodynamics.flow_direction import FlowDirection

    direction = FlowDirection(volume_seg, voxel_spacing, affine)
    out: dict[int, dict[str, Any]] = dict(region_waveforms or {})
    for label_id in sorted(int(k) for k in cls.keys()):
        lid = int(label_id)
        if lid in out:
            continue
        pts = (as_backend_array(cls[lid])).astype("float64")
        if pts.shape[0] < 2:
            continue
        idx = pick_mid_loc_index(pts.shape[0], pts)
        tangents = (centerline_tangents(pts, k_half=2))
        tangent = direction.orient(lid, pts[idx], tangents[idx]).tangent
        is_venous = lid in NEUROVASQ_VENOUS_LABEL_IDS
        cs = None
        for use_resegment in ((False, True) if is_venous else (False,)):
            try:
                cs = cross_section_at_loc(
                    pts[idx],
                    tangent,
                    mag=mag,
                    cd=cd,
                    vel_mag=vel_mag,
                    voxel_spacing=voxel_spacing,
                    radius_vox=radius_vox,
                    measure_resegment=use_resegment,
                    volume_seg=volume_seg,
                    volume_label_id=lid,
                    label_constrain=not use_resegment,
                )
            except Exception:
                cs = None
                continue
            if cs is not None and cs.area_mm2 > 0.0 and bool(np.any(cs.mask_2d)):
                break
        if cs is None or cs.area_mm2 <= 0.0 or not bool(np.any(cs.mask_2d)):
            continue
        vel_ts = masked_plane_velocity_series(vx, vy, vz, cs)
        flow_ts = flow_pulsatile_ml_s(vel_ts, cs.area_mm2)
        out[lid] = {
            "vessel_name": neurovasq_vessel_name(lid),
            "mean": flow_ts,
            "std": np.zeros_like(flow_ts),
            "n_stations": 1,
        }
    return out


def _distance_offset_for_branch(
    root_pts: np.ndarray,
    branch_pts: np.ndarray,
    voxel_spacing: tuple[float, float, float],
) -> tuple[np.ndarray, float]:
    """Orient a branch away from the root distal end and return its distance offset.

    Offset = full root arc length + straight-line gap between the root distal
    endpoint and the branch proximal endpoint (in mm).
    """
    root_arc = _arc_length_mm(root_pts, voxel_spacing)
    root_distal = (as_backend_array(root_pts)).astype("float64")[-1]
    branch_oriented = _orient_polyline(branch_pts, root_distal)
    sp = as_backend_array(voxel_spacing).astype("float64").reshape(3)
    gap = float(np.linalg.norm((branch_oriented[0] - root_distal) * sp))
    return branch_oriented, float(root_arc[-1] + gap)


def _basilar_va_proximal_starts(
    named_branches_by_label: dict[int, list[tuple[str, np.ndarray]]],
) -> tuple[list[tuple[int, str, np.ndarray]], list[np.ndarray]] | None:
    """Return (LVA/RVA named trunks oriented proximal->distal, proximal tips) or None."""
    jobs: list[tuple[int, str, np.ndarray]] = []
    tips: list[np.ndarray] = []
    for lid in (int(NEUROVASQ_LVA), int(NEUROVASQ_RVA)):
        named = named_branches_by_label.get(lid) or []
        if not named:
            return None
        bname, bpts = named[0]
        oriented = _orient_polyline(bpts, _root_proximal_anchor(bpts))
        if oriented.shape[0] < 2:
            return None
        jobs.append((lid, str(bname), oriented))
        tips.append(oriented[0].copy())
    return jobs, tips


# Public entry point


def compute_vessel_hemodynamics(
    centerlines: dict[int, np.ndarray] | None = None,
    *,
    volume_seg: np.ndarray,
    cd: np.ndarray,
    mag: np.ndarray,
    vel_mag: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    voxel_spacing: tuple[float, float, float],
    temporal_resolution_s: float | None,
    stride: int = _DEFAULT_STRIDE,
    radius_vox: float = _DEFAULT_RADIUS_VOX,
    quality_thresh: float = QUALITY_THRESH_DEFAULT,
    quality_metric: str = "stdv_from_mean",
    measure_resegment: bool = False,
    label_constrain: bool = True,
    thr_algorithm: ThrAlgorithm = "lsthr",
    cross_section_res: int = 0,
    plane_interp_order: int = 1,
    cs_supersampling: bool = True,
    collect_plot_data: bool = False,
    prefer_polylines: dict[int, np.ndarray] | None = None,
    affine: Any = None,
) -> VesselHemodynamicsResult:
    """Compute per-root PITC/PWV and per-branch damping from dense centerline sampling.

    Arterial centerlines are regenerated from *volume_seg* with the same logic as
    stage-4 ``centerlines_mask_4dflow`` (:func:`~nvitk.pipes.neurovasq.util.centerline.centerline_io.centerlines_from_segmentation`),
    including **all named bifurcation branches** (e.g. ``LMCA-M1``, ``LMCA-M2a``).
    Every named branch is densely sampled into the root PITC/PWV station pool
    (matching stage-4/5 branch coverage). Optional *prefer_polylines* (stage-3
    arterial CLs) match the stage-4 export bias. Extra entries in *centerlines*
    (e.g. venous) are kept for waveform plots only.
    """
    from nvitk.core.array import to_numpy
    from nvitk.pipes.neurovasq.util.centerline.centerline_io import (
        centerlines_from_segmentation,
    )
    from nvitk.pipes.neurovasq.util.centerline.mask_cleaning import clean_volume_seg_for_pitc

    result = VesselHemodynamicsResult()
    extras = {
        int(k): (as_backend_array(v)).astype("float64")
        for k, v in (centerlines or {}).items()
    }
    prefer = {
        int(k): (as_backend_array(v)).astype("float64")
        for k, v in (prefer_polylines or {}).items()
        if v is not None
    }
    # Same regeneration as centerlines_mask_4dflow.nii.gz (named branches).
    cls_branches_raw = centerlines_from_segmentation(
        volume_seg,
        min_points=3,
        prefer_polylines=prefer or None,
    )
    # Named sub-branches per parent label (stage-4 bifurcation decomposition).
    named_branches_by_label: dict[int, list[tuple[str, np.ndarray]]] = {
        int(k): [
            (str(n), (as_backend_array(p)).astype("float64")) for n, p in v
        ]
        for k, v in cls_branches_raw.items()
        if v
    }
    # Trunk polyline per label (waveforms / presence checks).
    cls = {
        lid: named[0][1]
        for lid, named in named_branches_by_label.items()
        if named
    }
    # Seed island cleanup from *all* branch polylines so distal branches are kept.
    cls_seed = {
        lid: np.vstack([to_numpy(p) for _n, p in named])
        for lid, named in named_branches_by_label.items()
        if named
    }
    volume_seg = clean_volume_seg_for_pitc(volume_seg, cls_seed)
    result.volume_seg = to_numpy(volume_seg).astype(np.int32, copy=False)

    sample_kw = dict(
        cd=cd,
        mag=mag,
        vel_mag=vel_mag,
        vx=vx,
        vy=vy,
        vz=vz,
        volume_seg=result.volume_seg,
        voxel_spacing=voxel_spacing,
        stride=stride,
        radius_vox=radius_vox,
        measure_resegment=measure_resegment,
        label_constrain=label_constrain,
        thr_algorithm=thr_algorithm,
        cross_section_res=cross_section_res,
        plane_interp_order=plane_interp_order,
        cs_supersampling=cs_supersampling,
        quality_metric=quality_metric,
    )

    for group in ROOT_GROUPS:
        root_named = named_branches_by_label.get(int(group.root_label)) or []
        if not root_named:
            continue
        _root_trunk_name, root_trunk_pts = root_named[0]

        # Posterior tree: when both VAs are present, use dual proximal starts
        # (VA tips) instead of the single basilar inferior tip.
        va_starts = None
        if group.region_id == "Basilar":
            va_starts = _basilar_va_proximal_starts(named_branches_by_label)

        if va_starts is not None:
            # Orient basilar from confluence (near VA distal tips) -> superior.
            va_jobs, va_tips = va_starts
            confluence = np.mean(
                np.vstack([pts[-1] for _lid, _n, pts in va_jobs]), axis=0
            )
            root_pts = _orient_polyline(root_trunk_pts, confluence)
            va_lengths = [
                float(_arc_length_mm(pts, voxel_spacing)[-1]) for _lid, _n, pts in va_jobs
            ]
            basilar_offset = float(np.mean(va_lengths)) if va_lengths else 0.0
            root_init_extra = [t.copy() for t in va_tips]
            # Primary init for overlays: midpoint of the two VA proximal tips.
            root_init_primary = np.mean(np.vstack(va_tips), axis=0)
        else:
            root_pts = _orient_polyline(
                root_trunk_pts, _root_proximal_anchor(root_trunk_pts)
            )
            root_pts = _orient_polyline(root_pts, _root_proximal_anchor(root_pts))
            basilar_offset = 0.0
            root_init_extra = []
            root_init_primary = root_pts[0].copy()

        if va_starts is not None:
            log.info(
                f"PITC {group.region_id}: dual VA proximal starts "
                f"(LVA+RVA); basilar distance offset={basilar_offset:.2f} mm"
            )

        group_stations: list[dict[str, Any]] = []
        # branch_name -> (oriented polyline, distance offset mm, parent label id)
        vessel_polylines: dict[str, tuple[np.ndarray, float, int]] = {}
        branch_rows_by_name: dict[str, list[dict[str, Any]]] = {}
        branch_rows_by_label: dict[int, list[dict[str, Any]]] = {}

        # Sample every named root branch (ICA/basilar usually a single trunk).
        root_rows: list[dict[str, Any]] = []
        for bidx, (bname, bpts) in enumerate(root_named):
            if bidx == 0:
                pts_i = root_pts
                offset_i = float(basilar_offset)
            else:
                pts_i, offset_i = _distance_offset_for_branch(
                    root_pts, bpts, voxel_spacing
                )
                offset_i = float(offset_i) + float(basilar_offset)
            rows_i = _sample_vessel_stations(
                pts_i,
                int(group.root_label),
                distance_offset_mm=offset_i,
                branch_name=str(bname),
                **sample_kw,
            )
            for r in rows_i:
                r["root_region_id"] = group.region_id
            vessel_polylines[str(bname)] = (
                pts_i.copy(),
                float(offset_i),
                int(group.root_label),
            )
            branch_rows_by_name[str(bname)] = rows_i
            root_rows.extend(rows_i)
            group_stations.extend(rows_i)

        # Dual VA proximal starts: sample each VA from its own inferior tip (offset 0).
        if va_starts is not None:
            for lid, bname, pts_i in va_starts[0]:
                rows_i = _sample_vessel_stations(
                    pts_i,
                    int(lid),
                    distance_offset_mm=0.0,
                    branch_name=str(bname),
                    **sample_kw,
                )
                for r in rows_i:
                    r["root_region_id"] = group.region_id
                vessel_polylines[str(bname)] = (pts_i.copy(), 0.0, int(lid))
                branch_rows_by_name[str(bname)] = rows_i
                branch_rows_by_label.setdefault(int(lid), []).extend(rows_i)
                group_stations.extend(rows_i)

        eligible_labels = [
            int(blabel)
            for blabel in group.branch_labels
            if int(blabel) not in NEUROVASQ_COMM_IDS
            and named_branches_by_label.get(int(blabel))
        ]
        # Flatten to (parent_label, branch_name, pts): all bifurcation arms.
        named_jobs: list[tuple[int, str, np.ndarray]] = []
        for blabel in eligible_labels:
            for bname, bpts in named_branches_by_label[int(blabel)]:
                named_jobs.append((int(blabel), str(bname), bpts))

        def _sample_named(
            job: tuple[int, str, np.ndarray],
        ) -> tuple[int, str, list[dict[str, Any]], np.ndarray, float]:
            """Sample hemodynamic stations along one named branch job, tagging rows with the root's
            region id; returns ``(label, name, rows, branch_points, distance_offset)``."""
            blabel, bname, bpts = job
            branch_pts, offset = _distance_offset_for_branch(
                root_pts, bpts, voxel_spacing
            )
            offset = float(offset) + float(basilar_offset)
            brows = _sample_vessel_stations(
                branch_pts,
                blabel,
                distance_offset_mm=offset,
                branch_name=bname,
                **sample_kw,
            )
            for r in brows:
                r["root_region_id"] = group.region_id
            return blabel, bname, brows, branch_pts, offset

        workers = _branch_sample_workers(len(named_jobs))
        if workers <= 1:
            named_results = [_sample_named(job) for job in named_jobs]
        else:
            named_results = list(
                map_in_thread_pool(_sample_named, named_jobs, max_workers=workers)
            )
        for blabel, bname, brows, branch_pts, offset in named_results:
            vessel_polylines[str(bname)] = (
                branch_pts.copy(),
                float(offset),
                int(blabel),
            )
            branch_rows_by_name[str(bname)] = brows
            branch_rows_by_label.setdefault(int(blabel), []).extend(brows)
            group_stations.extend(brows)

        allowed = PITC_GROUP_ALLOWED_IDS[group.region_id]
        group_stations = [
            r
            for r in group_stations
            if int(r["vessel_id"]) in allowed
            and int(r["vessel_id"]) not in NEUROVASQ_COMM_IDS
        ]
        root_rows = [r for r in root_rows if int(r["vessel_id"]) in allowed]
        branch_rows_by_label = {
            int(lid): [r for r in rows if int(r["vessel_id"]) in allowed]
            for lid, rows in branch_rows_by_label.items()
            if int(lid) in allowed
        }
        branch_rows_by_name = {
            name: [r for r in rows if int(r["vessel_id"]) in allowed]
            for name, rows in branch_rows_by_name.items()
            if rows and int(rows[0]["vessel_id"]) in allowed
        }

        # Profile rows (drop the heavy flow_ts before persisting).
        for r in group_stations:
            result.profile_rows.append({k: v for k, v in r.items() if k != "flow_ts"})

        if len(group_stations) < 2:
            continue

        pis = np.array([r["pi"] for r in group_stations], dtype="float64")
        dists = np.array([r["distance_mm"] for r in group_stations], dtype="float64")
        quals = np.array([r["quality"] for r in group_stations], dtype="float64")
        fit = pitc_fit(pis, dists, quals, thresh=quality_thresh)
        n_used = int(fit.get("n") or 0)
        n_named = len(vessel_polylines)
        log.info(
            f"PITC {group.region_id}: slope={fit['pitc_slope']:.6g} "
            f"intercept={fit['pitc_intercept']:.6g} r2={fit['r2']:.4f} "
            f"global_pi={fit['global_pi']:.4f} "
            f"n_fit={n_used}/{len(group_stations)} (Q>{quality_thresh:g}) "
            f"named_branches={n_named}"
        )

        pwv_result = _root_pwv(
            group_stations,
            temporal_resolution_s,
            quality_thresh=quality_thresh,
            region_id=group.region_id,
        )

        if collect_plot_data:
            plot_data = _collect_region_plot_data(
                group,
                group_stations,
                root_rows,
                branch_rows_by_label,
                fit,
                pwv_result,
                temporal_resolution_s,
                quality_thresh=quality_thresh,
            )
            result.region_plot_data[group.region_id] = plot_data
            result.geometry_by_region[group.region_id] = _build_region_geometry(
                group,
                group_stations,
                vessel_polylines,
                root_pts,
                fit,
                pwv_result,
                plot_data,
                quality_thresh=quality_thresh,
                excluded_segments=[],
                root_init_xyz=root_init_primary,
                root_init_extra_xyz=root_init_extra,
            )

        result.summary_rows.append(
            {
                "region_id": group.region_id,
                "region_label": group.region_id,
                "row_kind": "root",
                "pitc_slope": fit["pitc_slope"],
                "pitc_intercept": fit["pitc_intercept"],
                "pitc_r2": fit["r2"],
                "pitc_n": fit["n"],
                "global_pi": fit["global_pi"],
                "pwv_bjornfoot_m_s": pwv_result["pwv_bjornfoot_m_s"],
                "pwv_fielding_m_s": pwv_result["pwv_fielding_m_s"],
                "pwv_r_fielding": pwv_result["pwv_r_fielding"],
                "pwv_n_stations": pwv_result["pwv_n_stations"],
                "damping_index": "",
            }
        )

        # Per-named-branch damping (reuse stations already in the PITC/PWV pool).
        root_pi = float(np.mean([r["pi"] for r in root_rows])) if root_rows else float("nan")
        for blabel in eligible_labels:
            if int(blabel) not in allowed:
                continue
            for bname, _bpts in named_branches_by_label.get(int(blabel)) or []:
                sub_rows = branch_rows_by_name.get(str(bname)) or []
                if not sub_rows:
                    continue
                branch_pi = float(np.mean([r["pi"] for r in sub_rows]))
                di = damping_index(root_pi, branch_pi)
                result.summary_rows.append(
                    {
                        "region_id": str(bname),
                        "region_label": str(bname),
                        "row_kind": "branch",
                        "pitc_slope": "",
                        "pitc_intercept": "",
                        "pitc_r2": "",
                        "pitc_n": "",
                        "global_pi": "",
                        "pwv_bjornfoot_m_s": "",
                        "pwv_fielding_m_s": "",
                        "pwv_r_fielding": "",
                        "pwv_n_stations": "",
                        "damping_index": di,
                    }
                )

    if collect_plot_data and cls:
        merged_region_wf: dict[int, dict[str, Any]] = {}
        for region in result.region_plot_data.values():
            for label, wf in region.get("vessel_waveforms", {}).items():
                prev = merged_region_wf.get(int(label))
                if prev is None or int(wf["n_stations"]) > int(prev["n_stations"]):
                    merged_region_wf[int(label)] = wf
        waveform_cls = dict(cls)
        for lid, pts in extras.items():
            if int(lid) not in waveform_cls:
                waveform_cls[int(lid)] = pts
        result.all_label_waveforms = build_all_label_waveforms(
            waveform_cls,
            volume_seg=result.volume_seg,
            cd=cd,
            mag=mag,
            vel_mag=vel_mag,
            vx=vx,
            vy=vy,
            vz=vz,
            voxel_spacing=voxel_spacing,
            radius_vox=radius_vox,
            region_waveforms=merged_region_wf,
            affine=affine,
        )

    return result


def _root_pwv(
    stations: list[dict[str, Any]],
    temporal_resolution_s: float | None,
    *,
    quality_thresh: float,
    region_id: str = "",
) -> dict[str, Any]:
    """Bjornfoot + Fielding PWV over high-quality stations ordered by distance."""
    tag = region_id or "root"
    empty = {
        "pwv_bjornfoot_m_s": "",
        "pwv_bjornfoot_raw_m_s": float("nan"),
        "pwv_bjornfoot_cost": float("nan"),
        "pwv_bjornfoot_weighted_rms": np.array([], dtype="float64"),
        "pwv_bjornfoot_expected_delay_s": np.array([], dtype="float64"),
        "pwv_bjornfoot_waveform_corr": np.array([], dtype="float64"),
        "pwv_fielding_m_s": "",
        "pwv_r_fielding": "",
        "pwv_n_stations": 0,
    }
    if temporal_resolution_s is None or float(temporal_resolution_s) <= 0:
        log.warning(f"PWV {tag}: skipped (missing/invalid temporal_resolution_s)")
        return empty
    good = [r for r in stations if r["quality"] > float(quality_thresh)]
    good.sort(key=lambda r: r["distance_mm"])
    if len(good) < 3:
        log.warning(
            f"PWV {tag}: skipped (only {len(good)} stations with Q>{quality_thresh:g})"
        )
        return empty
    dist_m = np.array([r["distance_mm"] for r in good], dtype="float64") / 1000.0
    quals = np.array([r["quality"] for r in good], dtype="float64")
    areas = np.array([r["area_mm2"] for r in good], dtype="float64")
    flow_matrix = np.vstack([r["flow_ts"] for r in good]).astype("float64")
    tr = float(temporal_resolution_s)

    # QVTplus PWV(1): Bjornfoot tag=0 (area/scaling² on velocity); PWV(2): Fielding XCor
    # with the same Bjornfoot weights (enc_PWV.m / enc_PWV_WO).
    _, fielding_weights, _ = bjornfoot_prepare_waveforms(
        flow_matrix,
        areas,
        qualities=quals,
        thresh=quality_thresh,
        weight_mode="area",
    )

    bj = pwv_bjornfoot_optimize(
        dist_m,
        flow_matrix,
        tr,
        areas=areas,
        qualities=quals,
        quality_thresh=quality_thresh,
        weight_mode="area",
    )
    fi = pwv_fielding_xcor(
        dist_m, flow_matrix, tr, weights=fielding_weights
    )
    bj_ok = accept_pwv(bj["pwv_m_s"])
    fi_ok = accept_pwv(fi["pwv_m_s"])
    bj_val = bj["pwv_m_s"] if bj_ok else ""
    fi_val = fi["pwv_m_s"] if fi_ok else ""
    d_span_mm = float(dist_m[-1] - dist_m[0]) * 1000.0 if dist_m.size else 0.0
    log.info(
        f"PWV {tag}: n={len(good)} d_span={d_span_mm:.1f} mm tr={tr * 1e3:.3f} ms | "
        f"Fielding raw={fi['pwv_m_s']:.4g} m/s "
        f"(accept={fi_ok}, r={fi['r']:.4f}, n_fit={fi['n']}) | "
        f"Bjornfoot raw={bj['pwv_m_s']:.4g} m/s (accept={bj_ok}) | "
        f"CSV fielding={fi_val if fi_val != '' else 'empty'} "
        f"bjornfoot={bj_val if bj_val != '' else 'empty'}"
    )
    return {
        "pwv_bjornfoot_m_s": bj_val,
        "pwv_bjornfoot_raw_m_s": bj.get("pwv_raw_m_s", float("nan")),
        "pwv_bjornfoot_cost": bj.get("cost", float("nan")),
        "pwv_bjornfoot_weighted_rms": bj.get(
            "weighted_residual_rms", np.array([], dtype="float64")
        ),
        "pwv_bjornfoot_expected_delay_s": bj.get(
            "expected_delay_s", np.array([], dtype="float64")
        ),
        "pwv_bjornfoot_waveform_corr": bj.get(
            "waveform_correlation", np.array([], dtype="float64")
        ),
        "pwv_fielding_m_s": fi_val,
        "pwv_r_fielding": fi["r"],
        "pwv_n_stations": int(len(good)),
    }


def _collect_region_plot_data(
    group: RootGroup,
    group_stations: list[dict[str, Any]],
    root_rows: list[dict[str, Any]],
    branch_rows_by_label: dict[int, list[dict[str, Any]]],
    fit: dict[str, Any],
    pwv_result: dict[str, Any],
    temporal_resolution_s: float | None,
    *,
    quality_thresh: float,
) -> dict[str, Any]:
    """Assemble per-station arrays for the PITC / PWV / flow-waveform figures."""
    stations = sorted(group_stations, key=lambda r: r["distance_mm"])
    distance_mm = np.array([r["distance_mm"] for r in stations], dtype="float64")
    pi = np.array([r["pi"] for r in stations], dtype="float64")
    quality = np.array([r["quality"] for r in stations], dtype="float64")

    # PWV diagnostics over Q>thresh stations (QVTplus enc_PWV_XCor dual-weight figure).
    # W1 = Bjornfoot area/scaling² (tag=0); W2 = Dempsey quality (tag=1).
    good = [r for r in stations if r["quality"] > float(quality_thresh)]
    excluded = [r for r in stations if r["quality"] <= float(quality_thresh)]
    good.sort(key=lambda r: r["distance_mm"])
    excluded.sort(key=lambda r: r["distance_mm"])
    pwv_dist_mm = np.array([r["distance_mm"] for r in good], dtype="float64")
    xcor_time_s = np.full(len(good), np.nan, dtype="float64")
    upstroke_s = np.full(len(good), np.nan, dtype="float64")
    excl_dist_mm = np.array([r["distance_mm"] for r in excluded], dtype="float64")
    excl_xcor_s = np.full(len(excluded), np.nan, dtype="float64")
    excl_upstroke_s = np.full(len(excluded), np.nan, dtype="float64")
    bj_weighted_rms = to_numpy(
        pwv_result.get("pwv_bjornfoot_weighted_rms", [])
    ).astype("float64").reshape(-1)
    bj_expected_delay_s = to_numpy(
        pwv_result.get("pwv_bjornfoot_expected_delay_s", [])
    ).astype("float64").reshape(-1)
    bj_waveform_corr = to_numpy(
        pwv_result.get("pwv_bjornfoot_waveform_corr", [])
    ).astype("float64").reshape(-1)
    w1 = np.zeros(len(good), dtype="float64")
    w2 = np.zeros(len(good), dtype="float64")
    tr = float(temporal_resolution_s) if temporal_resolution_s else 0.0
    if good and tr > 0:
        ref = as_backend_array(good[0]["flow_ts"]).astype("float64")
        flow_stack = np.vstack(
            [as_backend_array(r["flow_ts"]).astype("float64") for r in good]
        )
        areas = np.array([r["area_mm2"] for r in good], dtype="float64")
        quals = np.array([r["quality"] for r in good], dtype="float64")
        _, w1_arr, _ = bjornfoot_prepare_waveforms(
            flow_stack,
            areas,
            qualities=quals,
            thresh=quality_thresh,
            weight_mode="area",
        )
        w1 = as_backend_array(w1_arr).astype("float64")
        w2 = as_backend_array(
            quality_weights(quals, thresh=quality_thresh)
        ).astype("float64")
        for i, r in enumerate(good):
            delay_s, _corr = cross_correlation_delay_seconds(ref, r["flow_ts"], tr)
            xcor_time_s[i] = delay_s
            upstroke_s[i] = time_to_upstroke_seconds(
                as_backend_array(r["flow_ts"]).astype("float64"), tr
            )
        # Excluded stations: delays for grey display only (not used in PWV fits).
        for i, r in enumerate(excluded):
            if r.get("flow_ts") is None:
                continue
            delay_s, _corr = cross_correlation_delay_seconds(ref, r["flow_ts"], tr)
            excl_xcor_s[i] = delay_s
            excl_upstroke_s[i] = time_to_upstroke_seconds(
                as_backend_array(r["flow_ts"]).astype("float64"), tr
            )
    bj_delay_residual_s = np.full(len(good), np.nan, dtype="float64")
    n_delay = min(len(good), bj_expected_delay_s.size)
    if n_delay:
        bj_delay_residual_s[:n_delay] = (
            xcor_time_s[:n_delay] - bj_expected_delay_s[:n_delay]
        )

    # Per-vessel flow waveforms (mean +/- std across the vessel's own stations).
    vessel_waveforms: dict[int, dict[str, Any]] = {}
    for label, rows in [(group.root_label, root_rows), *branch_rows_by_label.items()]:
        flows = [
            as_backend_array(r["flow_ts"]).astype("float64")
            for r in rows
            if r.get("flow_ts") is not None
        ]
        if not flows:
            continue
        nt = min(f.size for f in flows)
        stack = np.vstack([f[:nt] for f in flows])
        vessel_waveforms[int(label)] = {
            "vessel_name": neurovasq_vessel_name(int(label)),
            "mean": stack.mean(axis=0),
            "std": stack.std(axis=0),
            "n_stations": int(stack.shape[0]),
        }

    return {
        "region_id": group.region_id,
        "distance_mm": distance_mm,
        "pi": pi,
        "quality": quality,
        "pitc_slope": fit.get("pitc_slope"),
        "pitc_intercept": fit.get("pitc_intercept"),
        "global_pi": fit.get("global_pi"),
        "quality_thresh": float(quality_thresh),
        "pwv_distance_mm": pwv_dist_mm,
        "pwv_xcor_time_s": xcor_time_s,
        "pwv_time_to_upstroke_s": upstroke_s,
        # Quality-excluded stations (grey on PWV figures; not in fits).
        "pwv_excluded_distance_mm": excl_dist_mm,
        "pwv_excluded_xcor_time_s": excl_xcor_s,
        "pwv_excluded_time_to_upstroke_s": excl_upstroke_s,
        # W1 = Bjornfoot area weights; W2 = Dempsey quality (QVTplus enc_PWV_XCor).
        "pwv_weight_area": w1,
        "pwv_weight_quality": w2,
        "pwv_bjornfoot_m_s": pwv_result.get("pwv_bjornfoot_m_s"),
        "pwv_bjornfoot_raw_m_s": pwv_result.get("pwv_bjornfoot_raw_m_s"),
        "pwv_bjornfoot_cost": pwv_result.get("pwv_bjornfoot_cost"),
        "pwv_bjornfoot_weighted_rms": bj_weighted_rms,
        "pwv_bjornfoot_delay_residual_s": bj_delay_residual_s,
        "pwv_bjornfoot_waveform_corr": bj_waveform_corr,
        "pwv_fielding_m_s": pwv_result.get("pwv_fielding_m_s"),
        "temporal_resolution_s": tr if tr > 0 else None,
        "vessel_waveforms": vessel_waveforms,
    }


def _build_region_geometry(
    group: RootGroup,
    group_stations: list[dict[str, Any]],
    vessel_polylines: dict[str, tuple[np.ndarray, float, int]],
    root_pts: np.ndarray,
    fit: dict[str, Any],
    pwv_result: dict[str, Any],
    plot_data: dict[str, Any],
    *,
    quality_thresh: float,
    excluded_segments: list[np.ndarray] | None = None,
    root_init_xyz: np.ndarray | None = None,
    root_init_extra_xyz: list[np.ndarray] | None = None,
) -> RegionGeometryViz:
    """Build Napari-ready geometry: oriented polylines, init/fin, station XYZ."""
    from nvitk.core.array import to_numpy

    root_arr = to_numpy(root_pts).astype("float64", copy=False)
    init_xyz = (
        to_numpy(root_init_xyz).astype("float64", copy=False).reshape(3)
        if root_init_xyz is not None
        else root_arr[0].copy()
    )
    extra_inits = [
        to_numpy(p).astype("float64", copy=False).reshape(3)
        for p in (root_init_extra_xyz or [])
        if p is not None
    ]
    pwv_meta_by_key: dict[tuple[str, int, float], int] = {}
    pwv_dist = to_numpy(plot_data.get("pwv_distance_mm", [])).astype("float64").reshape(-1)
    pwv_w1 = to_numpy(plot_data.get("pwv_weight_area", [])).astype("float64").reshape(-1)
    pwv_w2 = to_numpy(plot_data.get("pwv_weight_quality", [])).astype("float64").reshape(-1)
    pwv_xcor = to_numpy(plot_data.get("pwv_xcor_time_s", [])).astype("float64").reshape(-1)
    pwv_ttu = to_numpy(plot_data.get("pwv_time_to_upstroke_s", [])).astype("float64").reshape(-1)
    pwv_bj_rms = to_numpy(
        plot_data.get("pwv_bjornfoot_weighted_rms", [])
    ).astype("float64").reshape(-1)
    pwv_bj_delay_resid = to_numpy(
        plot_data.get("pwv_bjornfoot_delay_residual_s", [])
    ).astype("float64").reshape(-1)
    pwv_bj_corr = to_numpy(
        plot_data.get("pwv_bjornfoot_waveform_corr", [])
    ).astype("float64").reshape(-1)
    good_rows = [r for r in group_stations if r["quality"] > float(quality_thresh)]
    good_rows.sort(key=lambda r: r["distance_mm"])
    for i, r in enumerate(good_rows):
        pwv_meta_by_key[
            (str(r.get("vessel_name") or ""), int(r["station_index"]), float(r["distance_mm"]))
        ] = i

    vessels: dict[str, VesselGeometryViz] = {}
    for bname, (poly, offset, label_id) in vessel_polylines.items():
        poly_arr = to_numpy(poly).astype("float64", copy=False)
        station_rows = [
            r for r in group_stations if str(r.get("vessel_name") or "") == str(bname)
        ]
        stations: list[StationGeometryViz] = []
        for r in station_rows:
            idx = int(r["station_index"])
            if idx < 0 or idx >= poly_arr.shape[0]:
                continue
            xyz = poly_arr[idx]
            key = (str(bname), idx, float(r["distance_mm"]))
            pwv_i = pwv_meta_by_key.get(key)
            stations.append(
                StationGeometryViz(
                    vessel_id=int(label_id),
                    vessel_name=str(bname),
                    station_index=idx,
                    centerline_x=float(xyz[0]),
                    centerline_y=float(xyz[1]),
                    centerline_z=float(xyz[2]),
                    distance_mm=float(r["distance_mm"]),
                    pi=float(r["pi"]),
                    quality=float(r["quality"]),
                    area_mm2=float(r["area_mm2"]),
                    used_for_pwv=pwv_i is not None,
                    pwv_weight_area=float(pwv_w1[pwv_i]) if pwv_i is not None and pwv_i < pwv_w1.size else float("nan"),
                    pwv_weight_quality=float(pwv_w2[pwv_i]) if pwv_i is not None and pwv_i < pwv_w2.size else float("nan"),
                    pwv_xcor_time_s=float(pwv_xcor[pwv_i]) if pwv_i is not None and pwv_i < pwv_xcor.size else float("nan"),
                    pwv_time_to_upstroke_s=float(pwv_ttu[pwv_i]) if pwv_i is not None and pwv_i < pwv_ttu.size else float("nan"),
                    pwv_bjornfoot_weighted_rms=float(pwv_bj_rms[pwv_i]) if pwv_i is not None and pwv_i < pwv_bj_rms.size else float("nan"),
                    pwv_bjornfoot_delay_residual_s=float(pwv_bj_delay_resid[pwv_i]) if pwv_i is not None and pwv_i < pwv_bj_delay_resid.size else float("nan"),
                    pwv_bjornfoot_waveform_corr=float(pwv_bj_corr[pwv_i]) if pwv_i is not None and pwv_i < pwv_bj_corr.size else float("nan"),
                )
            )
        vessels[str(bname)] = VesselGeometryViz(
            vessel_id=int(label_id),
            vessel_name=str(bname),
            polyline_oriented=poly_arr,
            distance_offset_mm=float(offset),
            stations=stations,
        )

    return RegionGeometryViz(
        region_id=group.region_id,
        root_label=int(group.root_label),
        root_polyline_oriented=root_arr,
        root_init_xyz=init_xyz,
        root_fin_xyz=root_arr[-1].copy(),
        pitc_slope=float(fit.get("pitc_slope", float("nan"))),
        pitc_intercept=float(fit.get("pitc_intercept", float("nan"))),
        pitc_r2=float(fit.get("r2", float("nan"))),
        pitc_n=int(fit.get("n") or 0),
        global_pi=float(fit.get("global_pi", float("nan"))),
        quality_thresh=float(quality_thresh),
        pwv_bjornfoot_m_s=pwv_result.get("pwv_bjornfoot_m_s", ""),
        pwv_fielding_m_s=pwv_result.get("pwv_fielding_m_s", ""),
        pwv_r_fielding=pwv_result.get("pwv_r_fielding", ""),
        pwv_n_stations=int(pwv_result.get("pwv_n_stations") or 0),
        vessels=vessels,
        excluded_segments=[
            to_numpy(seg).astype("float32", copy=False)
            for seg in (excluded_segments or [])
            if seg is not None and np.asarray(seg).shape[0] >= 2
        ],
        root_init_extra_xyz=extra_inits,
    )


__all__ = [
    "PITC_GROUP_ALLOWED_IDS",
    "ROOT_GROUPS",
    "RegionGeometryViz",
    "RootGroup",
    "StationGeometryViz",
    "VesselGeometryViz",
    "VesselHemodynamicsResult",
    "build_all_label_waveforms",
    "compute_vessel_hemodynamics",
]
