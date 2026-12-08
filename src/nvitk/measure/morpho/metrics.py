"""Shape, radius, tortuosity, curvature, torsion, and branchpoint metrics."""

from __future__ import annotations

import json
from typing import Optional

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .geometry import arc_length, chord_length, cumulative_s, unit_vector
from .models import SkeletonTree, VesselInfo
from .skeleton import dijkstra_dist_from_root

def tortuosity_dm(pts: np.ndarray) -> float:
    """Distance-metric tortuosity: arc length / chord length (>=1; 1 = straight)."""
    L = arc_length(pts); C = chord_length(pts)
    return float(L / C) if np.isfinite(L) and np.isfinite(C) and C > 1e-8 else np.nan


def discrete_curvature(pts: np.ndarray) -> np.ndarray:
    """cow_morpho's discrete curvature at each interior point (NaN at the two endpoints).

    It computes ``|ab × ac| / (|ab|·|ac|·|bc|)`` = 2·area/(abc), which is **half** the Menger
    curvature (4·area/(abc) = 1/R): a circle of radius R reads 1/(2R). Kept as-is because every
    cow-parity output (``curvature_*_1_per_mm`` columns, VTP ``Curvature``, the legacy siphon mask,
    ``INFLECT_KAPPA_MIN`` / ``BEND_KAPPA_PEAK``) is defined on it; the scale-aware descriptors use
    :func:`menger_curvature` (true 1/mm).
    """
    n = len(pts)
    kappa = np.full(n, np.nan)
    for i in range(1, n - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        ab = b - a; ac = c - a
        la = np.linalg.norm(ab); lac = np.linalg.norm(ac); lbc = np.linalg.norm(c - b)
        if la < 1e-8 or lac < 1e-8 or lbc < 1e-8:
            continue
        kappa[i] = np.linalg.norm(np.cross(ab, ac)) / (la * lac * lbc)
    return kappa


def menger_curvature(pts: np.ndarray) -> np.ndarray:
    """True curvature 1/R (Menger: 4·area / product of the side lengths) at each interior point."""
    return 2.0 * discrete_curvature(pts)


def smooth_polyline(pts: np.ndarray, sigma_mm: float) -> np.ndarray:
    """Gaussian-smooth a polyline along arc length at scale *sigma_mm* (same points, same count).

    The path is resampled uniformly at its median step, filtered, and mapped back. Ends are padded
    by point reflection (``2·p₀ - p_k``), which keeps the end tangent: plain edge repetition would
    pull the ends inward, mirroring would fold the path back on itself.
    """
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    if n < 3 or not sigma_mm or sigma_mm <= 0:
        return pts.copy()
    s = cumulative_s(pts)
    if not np.isfinite(s[-1]) or s[-1] <= 0:
        return pts.copy()
    ds = float(np.median(np.diff(s)))
    if not np.isfinite(ds) or ds <= 1e-9:
        return pts.copy()
    su = np.arange(0.0, s[-1] + 0.5 * ds, ds)
    pu = np.column_stack([np.interp(su, s, pts[:, k]) for k in range(3)])
    sig = float(sigma_mm) / ds
    pad = min(len(pu) - 1, int(np.ceil(4.0 * sig)))
    if pad < 1:
        return pts.copy()
    head = 2.0 * pu[0] - pu[pad:0:-1]
    tail = 2.0 * pu[-1] - pu[-2:-pad - 2:-1]
    padded = np.vstack([head, pu, tail])
    sm = ndi.gaussian_filter1d(padded, sigma=sig, axis=0, mode="nearest")[pad:pad + len(pu)]
    return np.column_stack([np.interp(s, su, sm[:, k]) for k in range(3)])


def smoothed_curvature(pts: np.ndarray, sigma_mm: float) -> np.ndarray:
    """True curvature (1/mm, :func:`menger_curvature`) of the centerline smoothed at *sigma_mm*.

    Curvature measured on the raw 0.1 mm resampling is dominated by sampling noise (a voxel
    staircase or VMTK's piecewise-linear Voronoi path gives ≫0.1 mm⁻¹ everywhere); at a 1-2 mm
    scale it reflects the vessel's actual bends. End points take their neighbour's value.
    """
    k = menger_curvature(smooth_polyline(pts, sigma_mm))
    if len(k) >= 3:
        k[0], k[-1] = k[1], k[-2]
    return k


def discrete_torsion(pts: np.ndarray) -> np.ndarray:
    """Torsion of a 3-D polyline via arc-length derivatives (Frenet-frame formula, NaN where ill-conditioned)."""
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    torsion = np.full(n, np.nan)
    if n < 5:
        return torsion

    s = cumulative_s(pts)
    if len(np.unique(np.round(s, decimals=8))) < 5:
        return torsion

    try:
        r1 = np.gradient(pts, s, axis=0, edge_order=2)
        r2 = np.gradient(r1, s, axis=0, edge_order=2)
        r3 = np.gradient(r2, s, axis=0, edge_order=2)
    except Exception:
        return torsion

    cross12 = np.cross(r1, r2)
    denom = np.linalg.norm(cross12, axis=1) ** 2
    numer = np.einsum("ij,ij->i", cross12, r3)
    valid = np.isfinite(numer) & np.isfinite(denom) & (denom > 1e-12)
    torsion[valid] = numer[valid] / denom[valid]
    torsion[np.isfinite(denom) & (denom <= 1e-12)] = 0.0
    return torsion


def signed_turn_proxy(pts: np.ndarray) -> np.ndarray:
    """Per-point sign (+1/-1) of the local binormal relative to a median reference direction.

    Used to detect inflection points (sign flips) along a tortuous path.
    """
    n = len(pts); out = np.zeros(n)
    if n < 4:
        return out
    d = np.diff(pts, axis=0)
    dn = np.linalg.norm(d, axis=1, keepdims=True); dn[dn < 1e-12] = 1e-12
    t = d / dn
    b = np.cross(t[:-1], t[1:])
    bn = np.linalg.norm(b, axis=1, keepdims=True); bn[bn < 1e-12] = 1e-12
    b_unit = b / bn
    ref = np.median(b_unit, axis=0)
    rn = np.linalg.norm(ref)
    ref = ref / rn if rn >= 1e-8 else np.array([0.0, 0.0, 1.0])
    sgn = np.sign(b_unit @ ref)
    out[1:-1] = sgn; out[0] = out[1]; out[-1] = out[-2]
    return out


def smooth_1d(x: np.ndarray, win: int = 7) -> np.ndarray:
    """Reflect-padded moving-average smoothing of a 1-D signal with an odd window."""
    if win < 3:
        return x.copy()
    win = int(win) | 1
    kernel = np.ones(win) / win
    return np.convolve(np.pad(x, win // 2, mode="reflect"), kernel, mode="valid")


def inflection_count(kappa, turn_proxy, kappa_min, smooth_win) -> int:
    """Count sign changes of :func:`signed_turn_proxy` at points with curvature >= *kappa_min*."""
    k = smooth_1d(np.where(np.isfinite(kappa), kappa, 0.0), win=smooth_win)
    tp = np.where(np.isfinite(turn_proxy), turn_proxy, 0.0)
    valid = (k >= kappa_min) & (tp != 0)
    if valid.sum() < 3:
        return 0
    seq = tp[valid]
    comp = [seq[0]]
    for v in seq[1:]:
        if v != comp[-1]:
            comp.append(v)
    return max(0, len(comp) - 1)


def bend_peak_count(kappa, kappa_peak, smooth_win) -> int:
    """Count local curvature maxima at or above *kappa_peak* (smoothed curvature signal)."""
    k = smooth_1d(np.where(np.isfinite(kappa), kappa, 0.0), win=smooth_win)
    if len(k) < 3:
        return 0
    return sum(1 for i in range(1, len(k) - 1) if k[i] > k[i - 1] and k[i] >= k[i + 1] and k[i] >= kappa_peak)


def radius_from_edt(mask_bool, spacing, path_vox) -> np.ndarray:
    """Vessel radius (mm) at each path voxel, sampled from a spacing-aware distance transform."""
    dist = ndi.distance_transform_edt(mask_bool, sampling=spacing)
    return np.array([dist[i, j, k] for (i, j, k) in path_vox], dtype=float)


def radius_stats(r: np.ndarray) -> dict:
    """Summary radius statistics (mean/std/CV/min/percentiles) over finite values of *r*."""
    rr = r[np.isfinite(r)]
    if len(rr) == 0:
        return {"radius_mean_mm": np.nan, "radius_std_mm": np.nan, "radius_cv": np.nan, "radius_min_mm": np.nan, "radius_p05_mm": np.nan, "radius_p50_mm": np.nan, "radius_p95_mm": np.nan}
    mu = float(np.mean(rr)); sd = float(np.std(rr))
    return {
        "radius_mean_mm": mu,
        "radius_std_mm": sd,
        "radius_cv": float(sd / mu) if mu > 1e-8 else np.nan,
        "radius_min_mm": float(np.min(rr)),
        "radius_p05_mm": float(np.percentile(rr, 5)),
        "radius_p50_mm": float(np.percentile(rr, 50)),
        "radius_p95_mm": float(np.percentile(rr, 95)),
    }


def taper_slope(s, r) -> float:
    """Linear-fit slope of radius *r* vs arc length *s* (mm radius change per mm length)."""
    mask = np.isfinite(s) & np.isfinite(r)
    if mask.sum() < 3:
        return np.nan
    a, _ = np.polyfit(s[mask], r[mask], 1)
    return float(a)


def vector_from_node_along_neighbor(tree: SkeletonTree, node: int, nbr: int, spacing, n_steps: int = 5) -> Optional[np.ndarray]:
    """Estimate local branch direction from a branchpoint along a neighbor chain."""
    spacing = np.asarray(spacing, dtype=float)
    prev = node
    cur = nbr
    pts = [tree.pts_vox[node].astype(float) * spacing]
    for _ in range(n_steps):
        pts.append(tree.pts_vox[cur].astype(float) * spacing)
        nexts = [x for x in tree.neighbors[cur] if x != prev]
        if len(nexts) != 1:
            break
        prev, cur = cur, nexts[0]
    v = pts[-1] - pts[0]
    return unit_vector(v)


def _edge_mm(tree: SkeletonTree, a: int, b: int, spacing: np.ndarray) -> float:
    return float(np.linalg.norm((tree.pts_vox[a].astype(float) - tree.pts_vox[b].astype(float)) * spacing))


def _skeleton_ball(tree: SkeletonTree, seeds, radius_mm: float, spacing: np.ndarray) -> set:
    """Skeleton nodes within *radius_mm* (geodesic, along the skeleton) of any of *seeds*."""
    import heapq

    best = {int(s): 0.0 for s in seeds}
    heap = [(0.0, int(s)) for s in seeds]
    while heap:
        d, n = heapq.heappop(heap)
        if d > best.get(n, np.inf):
            continue
        for m in tree.neighbors[n]:
            dm = d + _edge_mm(tree, n, m, spacing)
            if dm <= radius_mm and dm < best.get(m, np.inf):
                best[m] = dm
                heapq.heappush(heap, (dm, m))
    return set(best)


def _branch_extent_mm(tree: SkeletonTree, start: int, blocked: set, spacing: np.ndarray, enough_mm: float) -> float:
    """Longest geodesic distance from *start* into its side of the tree (never entering *blocked*),
    stopping early once it reaches *enough_mm*."""
    import heapq

    best = {int(start): 0.0}
    heap = [(0.0, int(start))]
    far = 0.0
    while heap:
        d, n = heapq.heappop(heap)
        if d > best.get(n, np.inf):
            continue
        far = max(far, d)
        if far >= enough_mm:
            return far
        for m in tree.neighbors[n]:
            if m in blocked:
                continue
            dm = d + _edge_mm(tree, n, m, spacing)
            if dm < best.get(m, np.inf):
                best[m] = dm
                heapq.heappush(heap, (dm, m))
    return far


def _reachable_within(tree: SkeletonTree, start: int, blocked: set, spacing: np.ndarray, limit_mm: float) -> set:
    """Skeleton nodes reachable from *start* within *limit_mm* without entering *blocked*."""
    import heapq

    best = {int(start): 0.0}
    heap = [(0.0, int(start))]
    while heap:
        d, n = heapq.heappop(heap)
        if d > best.get(n, np.inf):
            continue
        for m in tree.neighbors[n]:
            if m in blocked:
                continue
            dm = d + _edge_mm(tree, n, m, spacing)
            if dm <= limit_mm and dm < best.get(m, np.inf):
                best[m] = dm
                heapq.heappush(heap, (dm, m))
    return set(best)


def branch_direction(tree: SkeletonTree, inside: int, exit_node: int, spacing, window_mm: float,
                     origin_mm: np.ndarray | None = None) -> tuple[Optional[np.ndarray], np.ndarray]:
    """Direction of the branch that leaves a junction zone at *exit_node* (its zone neighbour is
    *inside*): the principal axis of the skeleton points over the first *window_mm* of the branch,
    oriented away from the junction. Walks through plain (degree-2) nodes and stops at the next
    branch point or endpoint. Returns ``(unit vector or None, walked points in mm)``.

    Fitting a line to a window of points rather than taking one end-to-end step avoids the
    26-neighbour lattice directions a few voxels give (0, 35.3, 45, 54.7, 90 degrees...)."""
    spacing = np.asarray(spacing, dtype=float)
    prev, cur = int(inside), int(exit_node)
    pts = [tree.pts_vox[cur].astype(float) * spacing]
    arc = 0.0
    while arc < window_mm:
        nexts = [x for x in tree.neighbors[cur] if x != prev]
        if len(nexts) != 1:
            break
        prev, cur = cur, nexts[0]
        p = tree.pts_vox[cur].astype(float) * spacing
        arc += float(np.linalg.norm(p - pts[-1]))
        pts.append(p)
    P = np.asarray(pts, dtype=float)
    ref = tree.pts_vox[int(inside)].astype(float) * spacing if origin_mm is None else np.asarray(origin_mm, float)
    if len(P) >= 3:
        c = P.mean(axis=0)
        v = np.linalg.svd(P - c, full_matrices=False)[2][0]
        if np.dot(v, P[-1] - ref) < 0:
            v = -v
    else:
        v = P[-1] - ref
    return unit_vector(v), P


def junction_clusters(tree: SkeletonTree, radii_mm: np.ndarray, spacing, dist_root: np.ndarray) -> list[dict]:
    """Group the skeleton branch points into junctions: one bifurcation of a tubular vessel often
    skeletonises into two or three branch points a voxel or two apart. Starting from the branch
    point nearest the root, the junction zone is the skeleton within
    ``max(BRANCH_ANGLE_JUNCTION_MM, local radius)`` of any of its branch points, grown until no
    further branch point falls inside.

    Each junction: ``members`` (branch point indices), ``owner`` (the member nearest the root),
    ``zone`` (node set), ``radius_mm``, ``centre_mm``, ``exits`` ((inside, outside) node pairs where
    branches leave the zone), ``parent_exit`` (the exit nearest the root, or None)."""
    from nvitk.measure import morphometrics_config as _cfg

    spacing = np.asarray(spacing, dtype=float)
    r_min = float(getattr(_cfg, "BRANCH_ANGLE_JUNCTION_MM", 1.0))
    bps = sorted((int(b) for b in tree.branchpoints), key=lambda b: (float(dist_root[b]), b))
    bp_set = set(bps)
    assigned: set = set()
    out = []
    for bp in bps:
        if bp in assigned:
            continue
        members = {bp}
        while True:
            radius = max(r_min, float(np.nanmax([radii_mm[m] for m in members])))
            zone = _skeleton_ball(tree, members, radius, spacing)
            grown = (zone & bp_set) - assigned
            if grown <= members:
                break
            members |= grown
        assigned |= members
        exits = [(n, m) for n in zone for m in tree.neighbors[n] if m not in zone]
        parent_exit = None
        root_inside = tree.root is not None and int(tree.root) in zone
        if exits and not root_inside:
            parent_exit = min(exits, key=lambda e: float(dist_root[e[1]]))
        centre = np.mean([tree.pts_vox[m].astype(float) * spacing for m in members], axis=0)
        out.append({"members": sorted(members), "owner": bp, "zone": zone, "radius_mm": radius, "centre_mm": centre,
                    "exits": exits, "parent_exit": parent_exit})
    return out


def compute_branchpoint_metrics(label: int, component_id: int, tree: SkeletonTree, mask_bool: np.ndarray, spacing, vessel_info: VesselInfo) -> pd.DataFrame:
    """Per-branchpoint table: parent/daughter EDT radii, area-conservation ratio, and daughter-pair angles.

    Radii and the area ratio are probed at each skeleton branch point's own neighbours, as before.
    The angles are per *junction* (:func:`junction_clusters`) and written on its ``owner`` row (the
    other branch points of the same junction get NaN angles): each daughter's direction is fitted
    over ``BRANCH_ANGLE_WINDOW_MM`` of its skeleton beyond the junction zone
    (:func:`branch_direction`), and only daughters that extend at least
    ``max(BRANCH_ANGLE_MIN_BRANCH_MM, 2 × the junction radius)`` beyond the zone, and that lead
    away from the root, count, so skeletonisation spurs (end caps, wall bumps) and small skeleton
    loops never make an angle; two daughters that meet again within 3 × the window (a hole in the
    lumen) make no angle with each other."""
    from nvitk.measure import morphometrics_config as _cfg

    if tree.root is None:
        return pd.DataFrame()
    spacing = np.asarray(spacing, dtype=float)
    dist_root = tree.dist_from_root_mm if tree.dist_from_root_mm is not None else dijkstra_dist_from_root(tree, tree.root, spacing)
    edt = ndi.distance_transform_edt(mask_bool, sampling=spacing)
    node_r = np.asarray([float(edt[tuple(map(int, p))]) for p in tree.pts_vox], dtype=float)
    window = float(getattr(_cfg, "BRANCH_ANGLE_WINDOW_MM", 3.0))
    min_branch = float(getattr(_cfg, "BRANCH_ANGLE_MIN_BRANCH_MM", 2.0))
    junction_of: dict[int, dict] = {}
    for j_id, jn in enumerate(junction_clusters(tree, node_r, spacing, dist_root)):
        jn["id"] = j_id
        need = max(min_branch, 2.0 * jn["radius_mm"])
        vecs, valid, outs = [], 0, []
        for inside, outside in jn["exits"]:
            if jn["parent_exit"] is not None and (inside, outside) == jn["parent_exit"]:
                continue
            if float(dist_root[outside]) <= float(dist_root[inside]):
                continue  # runs back towards the root: a skeleton loop, not a daughter
            if _branch_extent_mm(tree, outside, jn["zone"], spacing, need) < need:
                continue  # a spur, not a branch
            v, _ = branch_direction(tree, inside, outside, spacing, window, origin_mm=jn["centre_mm"])
            if v is not None:
                vecs.append(v)
                outs.append(outside)
                valid += 1
        # two "daughters" that meet again just beyond the junction are a small loop of the mask
        # (a hole in the lumen), not a bifurcation: no angle between them
        reach = [_reachable_within(tree, o, jn["zone"], spacing, 3.0 * window) for o in outs]
        angles = []
        for i in range(len(vecs)):
            for k in range(i + 1, len(vecs)):
                if outs[k] in reach[i]:
                    continue
                angles.append(float(np.degrees(np.arccos(float(np.clip(np.dot(vecs[i], vecs[k]), -1.0, 1.0))))))
        jn["angles"] = angles
        jn["n_valid"] = valid
        for m in jn["members"]:
            junction_of[m] = jn
    rows = []
    for bp in tree.branchpoints:
        bp_mm = tree.pts_vox[bp].astype(float) * spacing
        parent_nbrs = [n for n in tree.neighbors[bp] if dist_root[n] < dist_root[bp]]
        daughter_nbrs = [n for n in tree.neighbors[bp] if dist_root[n] > dist_root[bp]]
        jn = junction_of.get(int(bp))
        owner = jn is not None and int(jn["owner"]) == int(bp)
        if not daughter_nbrs and not (owner and jn["angles"]):
            continue
        parent_nbr = parent_nbrs[int(np.argmin([dist_root[x] for x in parent_nbrs]))] if parent_nbrs else None
        parent_radius = float(edt[tuple(map(int, tree.pts_vox[bp]))])
        if parent_nbr is not None:
            parent_probe = tree.pts_vox[parent_nbr]
            parent_radius = float(edt[tuple(map(int, parent_probe))])
        daughter_radii = [float(edt[tuple(map(int, tree.pts_vox[dn]))]) for dn in daughter_nbrs]
        angles = list(jn["angles"]) if owner else []
        daughter_radii = np.asarray(daughter_radii, dtype=float)
        area_ratio = float(np.nansum(daughter_radii ** 2) / (parent_radius ** 2)) if parent_radius > 1e-8 else np.nan
        rows.append({
            "label": int(label), "component_id": int(component_id), "vessel_name": vessel_info.name,
            "branchpoint_index": int(bp), "x_mm": float(bp_mm[0]), "y_mm": float(bp_mm[1]), "z_mm": float(bp_mm[2]),
            "degree": int(tree.degree[bp]), "n_daughters": int(len(daughter_nbrs)),
            "parent_radius_edt_mm": float(parent_radius),
            "daughter_radii_edt_mm_json": json.dumps([float(x) for x in daughter_radii]),
            "daughter_parent_radius_ratios_json": json.dumps([float(x / parent_radius) if parent_radius > 1e-8 else None for x in daughter_radii]),
            "daughter_area_ratio_sum_r2_over_parent_r2": area_ratio,
            "daughter_pair_angles_deg_json": json.dumps(angles),
            "daughter_pair_angle_min_deg": float(np.nanmin(angles)) if angles else np.nan,
            "daughter_pair_angle_max_deg": float(np.nanmax(angles)) if angles else np.nan,
            "junction_id": int(jn["id"]) if jn is not None else -1,
            "junction_owner": bool(owner),
            "junction_n_branchpoints": int(len(jn["members"])) if jn is not None else 1,
            "junction_n_branches": int(jn["n_valid"]) if owner else np.nan,
        })
    return pd.DataFrame(rows)
