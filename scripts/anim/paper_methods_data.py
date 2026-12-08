"""Extract the data behind the NeuroVasQ Methods figure panels (Figs 2-7) into small caches.

Each figure's panels are drawn by :mod:`paper_methods_panels` from ``<cache>/figN.npz`` (2D arrays,
profiles and tables; no volumes). This script reads the pipeline outputs, runs the library where a
panel shows what a function does (the half-maximum profile, the siphon cut, the lesion detector,
the background fit, the flow direction, the cross-section planes on synthetic cylinders) and saves
only what is drawn, so the panels can be re-plotted without the volumes.

Sources (defaults below; every one is a CLI option):

- Fig. 2, 3, 5 (TOF, 4D flow): PESA1108809, the example subject of Fig. 1 and the animations
  (``--subject-root``: eicab/ and neurovasq/ of the current-code rerun; ``--nifti``; stage 7 from
  ``--stage7``);
- Fig. 2 d: the looped right ICA of PESA10195249 (``--siphon-eicab``), cut as ``siphon_cut_manim`` does;
- Fig. 4: the fetal-PCA calibration table (``--fetal-csv``, one row per side with the
  neuroradiologist's reading) and PESA4251844 (``--fetal-eicab``): a partial fetal left PCA (open
  1.3 mm P1, darker than its PComm) and a normal right side;
- Fig. 5 d: synthetic cylinders measured with the current code and with the pre-2026-12-03 copy
  (``--old-src``, voxel-index planes);
- Fig. 6: PESA11937025, whose left A1 reverses in diastole (stages 4-5 ``--hemo-root``, stage 6
  ``--hemo-stage6``).

Fig. 7 needs the cohort rerun; its panels are drawn from simulated data by the plotting script.

Run (nvitk environment, from the repository root)::

    PYTHONPATH=src python scripts/anim/paper_methods_data.py --cache <folder> [--only fig2 ...]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

SCRATCH = Path("/tmp/claude-11503/-home-imarcoss-nvitk/2d86ea01-dcf9-4518-b4bc-37178c9cb172/scratchpad")
RESULTS = Path("/data_lab_MCC/imarcoss/LabMCC/RESULTS/NeuroVasQ")
MORPHO = Path("/home/imarcoss/DATA/PESA-Brain/Morphometrics")
DEFAULTS = {
    "subject_root": SCRATCH / "regen/out/PESA1108809",
    "nifti": SCRATCH / "regen/nifti/PESA1108809",
    "stage7": RESULTS / "PESA1108809/neurovasq/stage7_morphometrics",
    "siphon_eicab": RESULTS / "PESA10195249/eicab",
    "fetal_csv": SCRATCH / "fetal_matched.csv",
    "fetal_eicab": RESULTS / "PESA4251844/eicab",
    "old_src": SCRATCH / "base_src",
    "hemo_root": Path("/home/imarcoss/DATA/LabVF/res_NeuroVasQ/PESA11937025/neurovasq"),
    "hemo_stage6": SCRATCH / "s6new/PESA11937025/qvtpy/stage6_measure",
}


# --------------------------------------------------------------------------------------------- io
def dumps(meta: dict) -> str:
    return json.dumps(meta, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load(path: Path, dtype=None):
    img = nib.load(str(path))
    a = np.asanyarray(img.dataobj)
    if dtype is not None:
        a = a.astype(dtype)
    return a, img.affine, np.asarray(img.header.get_zooms()[:3], float)


def radiological(a2d: np.ndarray) -> np.ndarray:
    """(i, j) array of a RAS+ volume -> image rows (j up) and columns (patient right on the left)."""
    return np.ascontiguousarray(a2d.T[::-1, ::-1])


def label_projection(labels: np.ndarray, weight: np.ndarray, axis: int) -> np.ndarray:
    """Per ray along *axis*: the label of the labelled voxel with the highest *weight* (TOF), so a
    projected label map shows the vessel a MIP shows."""
    w = np.where(labels > 0, weight, -np.inf)
    k = np.argmax(w, axis=axis)
    lab = np.take_along_axis(labels, np.expand_dims(k, axis), axis).squeeze(axis)
    return np.where(np.isfinite(np.max(w, axis=axis)), lab, 0)


def skeleton_points(mask: np.ndarray) -> np.ndarray:
    from skimage.morphology import skeletonize

    return np.argwhere(skeletonize(mask).astype(bool)).astype(float)


def local_frame(pts: np.ndarray, centre: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tangent (first PCA axis of the skeleton points within *radius*) and two normals: *u* as
    horizontal as possible (in the axial plane), *v* completing the frame."""
    near = pts[np.linalg.norm(pts - centre, axis=1) <= radius]
    c = near - near.mean(0)
    t = np.linalg.svd(c, full_matrices=False)[2][0]
    t /= np.linalg.norm(t)
    u = np.cross(t, [0.0, 0.0, 1.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(t, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(t, u)
    return t, u, v


def sample(vol: np.ndarray, pts_vox: np.ndarray, order: int = 1) -> np.ndarray:
    return ndi.map_coordinates(vol, pts_vox.T, order=order, mode="nearest")


def surface_depth(mask: np.ndarray, axis: int, from_high: bool, spacing, smooth: float = 0.7,
                  up: int = 1, labels: np.ndarray | None = None):
    """Depth map of the surface of *mask* seen along *axis* (from the high-index side when
    *from_high*): the first crossing of the smoothed mask at 0.5, with sub-voxel interpolation.

    Returns ``(depth_mm, hit_label)`` as 2D arrays in (remaining axes) order, depth NaN off the
    surface; *hit_label* is the (dilated) label at the hit voxel when *labels* is given. The
    plotting script shades it (normals from the depth gradient), a light-weight surface render
    without a GL context. *up* > 1 upsamples first (smoother surfaces on small crops)."""
    f = ndi.gaussian_filter(mask.astype(np.float32), smooth)
    sp = np.asarray(spacing, float)
    if up > 1:
        f = ndi.zoom(f, up, order=1)
        sp = sp / up
    f = np.moveaxis(f, axis, -1)
    if from_high:
        f = f[..., ::-1]
    inside = f >= 0.5
    hit = inside.any(-1)
    k = np.argmax(inside, axis=-1)
    km = np.maximum(k - 1, 0)
    f1 = np.take_along_axis(f, k[..., None], -1)[..., 0]
    f0 = np.take_along_axis(f, km[..., None], -1)[..., 0]
    frac = np.where(k > 0, (0.5 - f0) / np.maximum(f1 - f0, 1e-6), 0.0)
    depth = (km + np.clip(frac, 0, 1)) * sp[axis]
    depth = np.where(hit, depth, np.nan).astype(np.float32)
    lab_hit = None
    if labels is not None:
        lab = np.where(labels > 0, labels, ndi.grey_dilation(labels, size=3))
        if up > 1:
            lab = ndi.zoom(lab, up, order=0)
        lab = np.moveaxis(lab, axis, -1)
        if from_high:
            lab = lab[..., ::-1]
        kk = np.minimum(k + 1, lab.shape[-1] - 1)
        lab_hit = np.where(hit, np.take_along_axis(lab, kk[..., None], -1)[..., 0], 0).astype(np.int16)
    return depth, lab_hit


# ------------------------------------------------------------------------------------------ fig 2
def fig2(a, out: Path) -> None:
    root = Path(a.subject_root)
    e = root / "eicab"
    tof, aff, sp = load(e / "TOF_resampled.nii.gz", np.float32)
    raw, _, _ = load(e / "TOF_eICAB_WB.nii.gz", np.int16)
    pp, _, _ = load(e / "TOF_eICAB_WB_pp.nii.gz", np.int16)
    assert np.allclose(np.diag(aff)[:3], sp), "expects a RAS+ diagonal grid"
    pp_json = json.loads((e / "eicab_postprocess.json").read_text())
    res: dict[str, np.ndarray] = {}
    meta: dict = {"subject": root.name, "spacing_mm": sp.tolist()}

    # a: axial MIP of the circle-of-Willis slab; label maps of the raw and refined masks
    cow = np.isin(pp, [5, 6, 7, 8, 9, 10, 11, 12, 3])
    zz = np.flatnonzero(cow.any((0, 1)))
    z0, z1 = int(zz.min()) - 6, int(zz.max()) + 6
    sl = np.s_[:, :, max(z0, 0): z1]
    roi = np.isin(pp, [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 22, 23, 24])[sl].any(2)
    ii, jj = np.nonzero(roi)
    pad = int(round(6 / sp[0]))
    i0, i1 = max(ii.min() - pad, 0), min(ii.max() + pad + 1, tof.shape[0])
    j0, j1 = max(jj.min() - pad, 0), min(jj.max() + pad + 1, tof.shape[1])
    box = np.s_[i0:i1, j0:j1, max(z0, 0): z1]
    res["a_mip"] = radiological(tof[box].max(2))
    res["a_raw"] = radiological(label_projection(raw[box], tof[box], 2))
    res["a_pp"] = radiological(label_projection(pp[box], tof[box], 2))
    meta["a"] = {"slab_mm": [float(z0 * sp[2]), float(z1 * sp[2])], "pixel_mm": float(sp[0]),
                 "box_vox": [int(i0), int(i1), int(j0), int(j1), int(z0), int(z1)]}

    # b: intensity across the left ICA (eICAB 1), raw vs refined extent, at a straight point where
    #    the raw mask is as much wider than the refined one as is typical (60-80th percentile)
    lid = 1
    sk = skeleton_points(pp == lid)
    sk = sk[raw[tuple(sk.astype(int).T)] == lid]
    er = ndi.distance_transform_edt(raw == lid, sampling=sp)[tuple(sk.astype(int).T)]
    ep = ndi.distance_transform_edt(pp == lid, sampling=sp)[tuple(sk.astype(int).T)]
    diff = er - ep
    lo_, hi_ = np.percentile(diff, [60, 80])
    cand = np.flatnonzero((diff >= lo_) & (diff <= hi_))
    straight = []
    for i in cand:
        near = sk[np.linalg.norm((sk - sk[i]) * sp, axis=1) <= 3.0] * sp
        sv = np.linalg.svd(near - near.mean(0), compute_uv=False)
        straight.append(sv[1] / max(sv[0], 1e-9) if len(near) > 4 else 1.0)
    pick = sk[cand[int(np.argmin(straight))]]
    t, u, v = local_frame(sk * sp, pick * sp, 3.0)
    steps = np.arange(-5.0, 5.0 + 1e-9, 0.05)
    line_mm = pick * sp + steps[:, None] * u
    line_v = line_mm / sp
    res["b_s"] = steps
    res["b_tof"] = sample(tof, line_v, 1)
    res["b_raw"] = sample((raw == lid).astype(np.float32), line_v, 1)
    res["b_pp"] = sample((pp == lid).astype(np.float32), line_v, 1)
    # local core (skeleton within 3 mm along the vessel) and background (1-3 mm shell of the raw mask)
    near_sk = sk[np.linalg.norm((sk - pick) * sp, axis=1) <= 3.0].astype(int)
    c_loc = float(np.median(tof[tuple(near_sk.T)]))
    cube = tuple(slice(max(int(p) - 12, 0), int(p) + 13) for p in pick)
    dist_out = ndi.distance_transform_edt(raw[cube] == 0, sampling=sp)
    shell = (dist_out >= 1.0) & (dist_out <= 3.0)
    grid = np.stack(np.meshgrid(*[np.arange(s.start, s.start + n) for s, n in zip(cube, shell.shape)],
                                indexing="ij"), -1)
    shell &= np.linalg.norm((grid - pick) * sp, axis=-1) <= 4.0
    b_loc = float(np.median(tof[cube][shell]))
    lab_info = pp_json["resegmentation"]["labels"][str(lid)]
    meta["b"] = {"label": lid, "point_vox": pick.tolist(), "core": c_loc, "background": b_loc,
                 "threshold": b_loc + 0.5 * (c_loc - b_loc), "label_core_median": lab_info["core_median"],
                 "label_background_median": lab_info["background_median"],
                 "volume_change_pct": lab_info["volume_change_pct"]}
    # the cross-section plane through the point (8 x 8 mm at 0.05 mm)
    g = np.arange(-4.0, 4.0 + 1e-9, 0.05)
    U, V = np.meshgrid(g, g, indexing="xy")
    plane_mm = pick * sp + U[..., None] * u + V[..., None] * v
    pv = (plane_mm / sp).reshape(-1, 3)
    res["b_plane_tof"] = sample(tof, pv, 1).reshape(U.shape)
    res["b_plane_raw"] = sample((raw == lid).astype(np.float32), pv, 1).reshape(U.shape)
    res["b_plane_pp"] = sample((pp == lid).astype(np.float32), pv, 1).reshape(U.shape)
    res["b_plane_g"] = g
    res["b_frame"] = np.stack([t, u, v])

    # c: anterior surface renders of the raw and refined trees (coronal, radiological)
    anyraw, anypp = raw > 0, pp > 0
    cat = np.where(anypp & ~anyraw, 2, np.where(anypp, 1, 0)).astype(np.int16)
    d_pp, lab_pp = surface_depth(anypp, 1, True, sp, labels=pp)
    _, cat_pp = surface_depth(anypp, 1, True, sp, labels=cat)
    d_raw, lab_raw = surface_depth(anyraw, 1, True, sp, labels=raw)
    res["c_depth_pp"] = radiological(d_pp)
    res["c_label_pp"] = radiological(lab_pp)
    res["c_cat_pp"] = radiological(cat_pp)
    res["c_depth_raw"] = radiological(d_raw)
    res["c_label_raw"] = radiological(lab_raw)
    res["c_mip"] = radiological(tof.max(1))
    ext = {}
    for k in ("1", "2"):
        info = pp_json["extension"]["labels"].get(k, {})
        zr = np.flatnonzero((raw == int(k)).any((0, 1)))
        ext[k] = {"raw_bottom_z_vox": int(zr.min()) if len(zr) else None,
                  "length_mm": info.get("length_mm"), "stop": info.get("stop"),
                  "open_end_vox": info.get("open_end_vox")}
    meta["c"] = {"extension": ext, "distal": pp_json["wb"]["distal_growth"]["labels"],
                 "nz": int(tof.shape[2]), "pixel_mm": float(sp[0])}

    # d: the siphon contact cut (PESA13727025, right ICA), at full resolution
    res_d, meta_d = siphon(Path(a.siphon_eicab))
    res.update(res_d)
    meta["d"] = meta_d
    np.savez_compressed(out / "fig2.npz", meta=dumps(meta), **res)


def siphon(eicab_dir: Path, lid: int = 2) -> tuple[dict, dict]:
    from nvitk.core.backend import set_global_backend

    set_global_backend("numpy")
    import nvitk.morphology.siphon_cut as sc

    sys.path.insert(0, str(Path(__file__).parent))
    from siphon_cut_precompute import Recorder

    lab, aff, sp = load(eicab_dir / "TOF_eICAB_CW.nii.gz", np.int32)
    tof, _, _ = load(eicab_dir / "TOF_resampled.nii.gz", np.float64)
    own = lab == lid
    idx = np.argwhere(own)
    lo = np.maximum(idx.min(0) - 4, 0)
    hi = np.minimum(idx.max(0) + 5, own.shape)
    box = tuple(slice(int(p), int(q)) for p, q in zip(lo, hi))
    before = own[box]
    tb = tof[box]
    m1, _ = sc.pretess(before, tb, mode="remove", protect=(lab[box] != 0) & ~before)
    with Recorder(sc) as rec:
        m, cut, rep = sc.repair_loops(m1, tb, affine=aff, spacing=sp, label_name="RICA")
    off = np.array([s.start for s in sc._bbox(sc._host_bool(m1), 3)])
    g = next(gr for gr in rec.groups if any(c["ok"] and c["cut"].any() for c in gr["calls"]))
    loop = g["loop"]
    nodes = np.asarray(loop.nodes, float) + off
    entry = {"cut_mm3": rep.get("removed_mm3"), "genus_before": sc.betti(before).to_dict(),
             "genus_after": sc.betti(m).to_dict()}
    cut_vox = before & ~m
    cat = np.where(cut_vox, 2, np.where(before, 1, 0)).astype(np.int16)
    # surface renders along every axis and side (the plotting script picks the view)
    out: dict[str, np.ndarray] = {"d_nodes": nodes, "d_bridge": np.isin(np.arange(len(nodes)), list(loop.bridge)),
                                  "d_contact_idx": np.asarray(g["run"], int)}
    for ax in range(3):
        for hi in (0, 1):
            key = f"{ax}{hi}"
            out[f"d_before_{key}"], out[f"d_beforecat_{key}"] = surface_depth(before, ax, bool(hi), sp, smooth=0.8,
                                                                              up=2, labels=cat)
            out[f"d_after_{key}"], _ = surface_depth(m, ax, bool(hi), sp, smooth=0.8, up=2)
            out[f"d_cut_{key}"], _ = surface_depth(cut_vox, ax, bool(hi), sp, smooth=0.6, up=2)
            out[f"d_mip_{key}"] = tb.max(ax)
    # the slice through the contact, across the cut sheet (the axis along which the cut is thinnest
    # in projection is the one the sheet contains; slice perpendicular to it)
    cidx = np.argwhere(cut_vox)
    cc = np.round(cidx.mean(0)).astype(int)
    thin = int(np.argmin([np.isfinite(out[f"d_cut_{a}0"]).sum() for a in range(3)]))
    sl = [slice(None)] * 3
    sl[thin] = int(cc[thin])
    sl = tuple(sl)
    out["d_slice_tof"] = tb[sl]
    out["d_slice_before"] = before[sl]
    out["d_slice_after"] = m[sl]
    out["d_slice_cut"] = cut_vox[sl]
    ax = 0
    keep = [1, 2]
    meta = {"slice_axis": thin, "slice_index": int(cc[thin]), "cut_centre_vox": cc.tolist(), "subject": eicab_dir.parent.name, "label": lid, "axis": ax, "keep_axes": keep, "shape": list(before.shape),
            "pixel_mm": float(sp[0]), "cut_mm3": entry.get("cut_mm3"), "genus_before": entry["genus_before"],
            "genus_after": entry["genus_after"], "contact": {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                                                             for k, v in g["contact"].items()}}
    return out, meta


# ------------------------------------------------------------------------------------------ fig 3
MAIN_PATHS = ["LICA_M1", "RICA_M1", "BASILAR_M1", "LACA_A1_M1", "RACA_A1_M1", "LMCA_M1", "RMCA_M1",
              "LPCA_P1_M1", "RPCA_P1_M1", "LPCA_P2_M1", "RPCA_P2_M1", "LACA_A2_M1", "RACA_A2_M1",
              "LMCA_M2_M1", "RMCA_M2_M1"]


def fig3(a, out: Path) -> None:
    import pandas as pd

    st7 = Path(a.stage7)
    e = st7.parent.parent / "eicab"
    pp, aff, sp = load(e / "TOF_eICAB_WB_pp.nii.gz", np.int16)
    tof, _, _ = load(e / "TOF_resampled.nii.gz", np.float32)
    res: dict[str, np.ndarray] = {}
    meta: dict = {"subject": st7.parent.parent.name, "pixel_mm": float(sp[0])}
    paths = {}
    for f in sorted((st7 / "points").glob("*.csv")):
        d = pd.read_csv(f)
        paths[f.stem] = d
    # a: basal view (from below, anterior up, patient right on the left) of the circle of Willis
    keep = np.isin(pp, [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 22, 23, 24])
    cow = np.isin(pp, [3, 5, 6, 7, 8, 11, 12])
    zz = np.flatnonzero(np.isin(pp, [5, 6, 7, 8, 11, 12]).any((0, 1)))
    z0, z1 = max(int(zz.min()) - 8, 0), min(int(zz.max()) + 24, pp.shape[2])
    ii, jj = np.nonzero(cow.any(2))
    pad = int(round(14 / sp[0]))
    i0, i1 = max(ii.min() - pad, 0), min(ii.max() + pad + 1, pp.shape[0])
    j0, j1 = max(jj.min() - pad, 0), min(jj.max() + pad + 1, pp.shape[1])
    box = np.s_[i0:i1, j0:j1, z0:z1]
    dpt, lab = surface_depth(keep[box], 2, False, sp, labels=pp[box])
    res["a_depth"] = radiological(dpt)
    res["a_label"] = radiological(lab)
    meta["a"] = {"box_vox": [i0, i1, j0, j1, z0, z1]}
    # polylines in the panel's image coordinates (mm from the left / from the bottom)
    def img_xy(d):
        ijk = d[["x_mm", "y_mm", "z_mm"]].values / sp
        x = (i1 - 1 - ijk[:, 0] + 0.5) * sp[0]
        y = (ijk[:, 1] - j0 + 0.5) * sp[1]
        return np.c_[x, y]
    lines = []
    for name, d in paths.items():
        main = name in MAIN_PATHS
        lab_id = int(d["label"].iloc[0])
        inside = (d["z_mm"].values / sp[2] >= z0) & (d["z_mm"].values / sp[2] < z1)
        if inside.mean() < 0.5:
            continue
        xy = img_xy(d)
        lines.append({"name": name, "label": lab_id, "main": main, "xy": xy.tolist(),
                      "mis": d["maximum_inscribed_sphere_radius_mm"].fillna(0).tolist()})
    # junctions: path ends within 1.5 mm of another label's path
    allp = [(ln["label"], np.asarray(ln["xy"])) for ln in lines if ln["main"]]
    ends = []
    for k, (lb, xy) in enumerate(allp):
        for pt in (xy[0], xy[-1]):
            dmin = min((np.min(np.linalg.norm(o - pt, axis=1)) for kk, (lo, o) in enumerate(allp) if lo != lb), default=99)
            if dmin < 1.5:
                ends.append(pt.tolist())
    meta["a"]["lines"] = lines
    meta["a"]["junctions"] = ends
    del ii, jj

    # b: one cross-section of the left M1 with the 36 rays (non-circular lumen: r_CS > r_MIS)
    d = paths["LMCA_M1"]
    lid = int(d["label"].iloc[0])
    pts = d[["x_mm", "y_mm", "z_mm"]].values
    r_cs, r_mis = d["radius_mm"].values, d["maximum_inscribed_sphere_radius_mm"].values
    ratio = r_cs / np.maximum(r_mis, 1e-6)
    s_ = d["s_mm"].values
    ok = (s_ > 3) & (s_ < s_.max() - 3) & np.isfinite(ratio)
    target = np.nanpercentile(ratio[ok], 80)
    k = int(np.flatnonzero(ok)[np.argmin(np.abs(ratio[ok] - target))])
    t = pts[min(k + 5, len(pts) - 1)] - pts[max(k - 5, 0)]
    t /= np.linalg.norm(t)
    u = np.cross(t, [0, 0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(t, u)
    g = np.arange(-3.5, 3.5 + 1e-9, 0.02)
    U, V = np.meshgrid(g, g, indexing="xy")
    plane = (pts[k] + U[..., None] * u + V[..., None] * v).reshape(-1, 3) / sp
    res["b_plane_mask"] = sample((pp == lid).astype(np.float32), plane, 1).reshape(U.shape)
    res["b_plane_tof"] = sample(tof, plane, 1).reshape(U.shape)
    res["b_g"] = g
    ang = np.deg2rad(np.arange(0, 360, 10))
    rr = np.arange(0, 3.5, 0.01)
    lens = []
    for th in ang:
        q = (pts[k] + np.outer(rr, np.cos(th) * u + np.sin(th) * v)) / sp
        m = sample((pp == lid).astype(np.float32), q, 1) >= 0.5
        out_ = np.flatnonzero(~m)
        lens.append(rr[out_[0]] if len(out_) else rr[-1])
    res["b_rays"] = np.c_[np.rad2deg(ang), lens]
    meta["b"] = {"path": "LMCA_M1", "point": k, "s_mm": float(s_[k]), "r_cs_csv": float(r_cs[k]),
                 "r_mis": float(r_mis[k]), "r_cs_rays": float(np.median(lens))}

    # c: the LICA radius profile with the robust reference, thresholds, blanking and the lesion
    from nvitk.measure import morphometrics_config as cfg
    from nvitk.measure.morpho import caliber, robust_reference as rref

    d = paths["LICA_M1"]
    P = d[["x_mm", "y_mm", "z_mm"]].values
    # junctions on this path: the starts of the other main paths that leave from it
    jn = []
    for name in MAIN_PATHS:
        if name == "LICA_M1" or name not in paths:
            continue
        q = paths[name][["x_mm", "y_mm", "z_mm"]].values
        for end in (q[0], q[-1]):
            dd = np.linalg.norm(P - end, axis=1)
            if dd.min() < 2.5:
                jn.append(end)
    jn = np.asarray(jn) if jn else None
    caliber.set_extra_detection_junctions(jn)
    det = d["stenosis_detection_radius_mm"].values
    rl = rref.detect_lesions_robust(d["s_mm"].values, d["radius_mm"].values, det, P)
    blank = caliber.blanking_mask(P, det, caliber.detection_junctions())
    caliber.set_extra_detection_junctions(None)
    res["c_s"] = d["s_mm"].values
    res["c_r"] = d["radius_mm"].values
    res["c_signal"] = rl.signal
    res["c_ref"] = rl.reference
    res["c_ref_saved"] = d["robust_reference_radius_mm"].values
    res["c_blank"] = blank
    res["c_siphon"] = d["siphon_mask_point"].values.astype(bool)
    res["c_sten"] = d["is_stenotic"].values.astype(bool)
    res["c_enl"] = d["is_enlarged"].values.astype(bool)
    les = pd.read_csv(st7 / "lesions.csv")
    les = les[les["path_id"] == "LICA_M1"]
    meta["c"] = {"sigma": rl.sigma, "thresholds_pct": list(rl.thresholds_pct),
                 "tip_exclude_mm": [2 * float(np.nanmedian(rl.reference[:50])), 2 * float(np.nanmedian(rl.reference[-50:]))],
                 "end_exclude_mm": max(cfg.STENOSIS_EXCLUDE_END_MM, cfg.ENLARGEMENT_EXCLUDE_END_MM),
                 "lesions": les[["kind", "point_start", "point_end", "length_mm", "diameter_percent", "area_percent",
                                 "confidence", "confidence_class", "reference_radius_mm", "extreme_radius_mm"]].to_dict("records"),
                 "ref_max_abs_diff_vs_saved": float(np.nanmax(np.abs(rl.reference - d["robust_reference_radius_mm"].values)))}
    np.savez_compressed(out / "fig3.npz", meta=dumps(meta), **res)


# ------------------------------------------------------------------------------------------ fig 4
def fig4(a, out: Path) -> None:
    import shutil

    from nvitk.measure import morphometrics_config as cfg
    from nvitk.measure.morpho.export_utils.vessel_tables import label_core_intensity

    shutil.copy(a.fetal_csv, out / "fig4_sides.csv")
    e = Path(a.fetal_eicab)
    tof, aff, sp = load(e / "TOF_resampled.nii.gz", np.float32)
    pp, _, _ = load(e / "TOF_eICAB_WB_pp.nii.gz", np.int16)
    sides = {"L": {"P1": 11, "PComm": 9, "P2": 13, "ICA": 1}, "R": {"P1": 12, "PComm": 10, "P2": 14, "ICA": 2}}
    focus = np.isin(pp, [9, 10, 11, 12])
    zz = np.flatnonzero(focus.any((0, 1)))
    z0, z1 = int(zz.min()) - 4, int(zz.max()) + 5
    ii, jj = np.nonzero(focus.any(2))
    pad = int(round(5 / sp[0]))
    i0, i1 = max(ii.min() - pad, 0), min(ii.max() + pad + 1, pp.shape[0])
    j0, j1 = max(jj.min() - pad, 0), min(jj.max() + pad + 1, pp.shape[1])
    box = np.s_[i0:i1, j0:j1, z0:z1]
    res = {"a_mip": radiological(tof[box].max(2)), "a_label": radiological(label_projection(pp[box], tof[box], 2))}
    meta: dict = {"subject": e.parent.name, "pixel_mm": float(sp[0]), "junction_mm": float(cfg.FETAL_INFLOW_JUNCTION_MM),
                  "sides": {}}
    from skimage.morphology import skeletonize

    jx = float(cfg.FETAL_INFLOW_JUNCTION_MM)
    for side, ids in sides.items():
        info = {}
        for name in ("P1", "PComm"):
            lid = ids[name]
            m = pp == lid
            if not m.any():
                continue
            val = label_core_intensity(pp, lid, tof, sp)
            sk = np.argwhere(skeletonize(m[box]).astype(bool))
            others = (pp[box] != 0) & ~m[box]
            dist = ndi.distance_transform_edt(~others, sampling=sp)
            incl = dist[tuple(sk.T)] > jx
            x = (i1 - i0 - 1 - sk[:, 0] + 0.5) * sp[0]
            y = (sk[:, 1] + 0.5) * sp[1]
            info[name] = {"label": lid, "core": val, "xy": np.c_[x, y].tolist(), "included": incl.tolist(),
                          "values": tof[box][tuple(sk.T)].tolist()}
        if "P1" in info and "PComm" in info:
            info["ratio"] = info["P1"]["core"] / info["PComm"]["core"]
        meta["sides"][side] = info
    np.savez_compressed(out / "fig4.npz", meta=dumps(meta), **res)


# ------------------------------------------------------------------------------------------ fig 5
CYL_SCRIPT = """
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
from nvitk.measure.cross_section import cross_section_at_loc
R = 3.0
sp = np.array([0.5, 0.5, 1.0]); shape = (np.array([40.0, 40.0, 40.0]) / sp).astype(int)
c_mm = shape * sp / 2
out = []
for ang in range(0, 86, 5):
    a = np.deg2rad(ang); d = np.array([np.sin(a) * np.cos(0.6), np.sin(a) * np.sin(0.6), np.cos(a)])
    ii = np.indices(shape).reshape(3, -1).T * sp - c_mm
    dist = np.linalg.norm(ii - np.outer(ii @ d, d), axis=1)
    seg = (dist <= R).reshape(shape).astype(np.int32)
    center = c_mm / sp; t_vox = d / sp; t_vox /= np.linalg.norm(t_vox)
    cs = cross_section_at_loc(center, t_vox, mag=seg.astype(float), cd=seg.astype(float), vel_mag=seg.astype(float),
                              voxel_spacing=tuple(sp), radius_vox=10, cs_supersampling=True, measure_resegment=False,
                              volume_seg=seg, volume_label_id=1)
    out.append([ang, 100 * (cs.area_mm2 / (np.pi * R * R) - 1)])
print(json.dumps(out))
"""


def fig5(a, out: Path) -> None:
    from nvitk.core.backend import set_global_backend

    set_global_backend("numpy")
    from nvitk.io.conversors._phase2volume_bg import static_tissue_mask, velocity_background_3vector
    from nvitk.io.conversors.phase2volume import discover_phase_inputs
    from nvitk.io.imageio import imread
    from nvitk.measure.hemodynamics import velocity_mm_s_from_phases
    from nvitk.pipes.neurovasq.stage6_measure import _load_contrast, _load_seg_4dflow

    nifti_root = Path(a.nifti).parent
    subject = Path(a.nifti).name
    out_root = Path(a.subject_root).parent
    inputs = discover_phase_inputs(nifti_root / subject)
    mag, cd, _ = _load_contrast(nifti_root, subject)
    seg = np.asarray(_load_seg_4dflow(out_root, subject))
    img = nib.load(str(inputs.ap_phase_path))
    codes = nib.aff2axcodes(img.affine)
    sp = np.asarray(img.header.get_zooms()[:3], float)
    vx, vy, vz = velocity_mm_s_from_phases(*(np.asarray(imread(pth).data, np.float64) for pth in
                                             (inputs.ap_phase_path, inputs.rl_phase_path, inputs.fh_phase_path)))
    mag3 = np.asarray(mag, float)
    static = static_tissue_mask(mag3, vx, vy, vz, exclude=seg)
    (bx, by, bz), info = velocity_background_3vector(vx, vy, vz, mag3, exclude=seg)
    vbar = [np.mean(v, axis=-1) for v in (vx, vy, vz)]
    del vx, vy, vz
    # the axial slice through the circle of Willis (most labelled voxels), as stored
    si = [k for k, c in enumerate(codes) if c in "SI"][0]
    counts = np.isin(seg, [4, 5, 6, 7, 8, 9]).sum(axis=tuple(k for k in range(3) if k != si))
    zc = int(np.argmax(counts))
    take = lambda v: np.take(v, zc, axis=si)  # noqa: E731
    from skimage.filters import threshold_otsu

    head = mag3 > threshold_otsu(mag3[np.isfinite(mag3)])
    excl = ndi.binary_dilation(seg > 0, iterations=2)
    res = {"a_mag": take(mag3), "a_head": take(head), "a_static": take(static), "a_vessel": take(excl),
           "a_bx": take(bx), "a_by": take(by), "a_bz": take(bz)}
    for c, v, b in zip("xyz", vbar, (bx, by, bz)):
        res[f"b_before_{c}"] = v[static].astype(np.float32)
        res[f"b_after_{c}"] = (v - b)[static].astype(np.float32)
    meta: dict = {"subject": subject, "codes": "".join(codes), "si_axis": si, "slice": zc, "pixel_mm": sp.tolist(),
                  "info": {k: v for k, v in info.items() if isinstance(v, (int, float, bool, str))},
                  "component_names": {"x": "AP phase", "y": "RL phase", "z": "FH phase"}}

    # c / d: plane construction on an anisotropic grid; area error on synthetic cylinders
    curves = {}
    for name, src in (("mm", Path(__file__).resolve().parents[2] / "src"), ("voxel", Path(a.old_src))):
        r = subprocess.run([sys.executable, "-c", CYL_SCRIPT, str(src)], capture_output=True, text=True, check=True)
        curves[name] = json.loads(r.stdout.strip().splitlines()[-1])
    meta["cyl"] = {"radius_mm": 3.0, "spacing_mm": [0.5, 0.5, 1.0], "curves": curves}

    # e: the ICA tangent orientation, a fixed "superior" convention vs geodesic from the inlet
    from nvitk.morphology.centerline import centerline_tangents, compute_centerlines
    from nvitk.pipes.neurovasq.util.hemodynamics.flow_direction import FlowDirection

    fd = FlowDirection(seg, tuple(sp), img.affine)
    cls = compute_centerlines(seg, labels=[1, 2], min_points=10)
    lin = img.affine[:3, :3]
    meta["ica"] = {}
    for lid, pts in cls.items():
        pts = np.asarray(pts, float)
        tan = np.asarray(centerline_tangents(pts, k_half=2), float)
        sup = np.array([t if (lin @ t)[2] >= 0 else -t for t in tan])
        geo = np.array([fd.orient(lid, c, t).tangent for c, t in zip(pts, tan)])
        ras = (img.affine @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
        meta["ica"][str(lid)] = {"ras": ras.tolist(), "sup": (sup @ lin.T).tolist(), "geo": (geo @ lin.T).tolist(),
                                 "disagree": float(np.mean(np.sum(sup * geo, axis=1) < 0))}
    np.savez_compressed(out / "fig5.npz", meta=dumps(meta), **res)


# ------------------------------------------------------------------------------------------ fig 6
def fig6(a, out: Path) -> None:
    import pandas as pd

    root = Path(a.hemo_root)
    s6 = Path(a.hemo_stage6)
    seg, aff, sp = load(root / "stage4_4dflow_segmentation" / "seg_4dflow.nii.gz", np.int16)
    codes = "".join(nib.aff2axcodes(aff))
    art = (seg > 0) & (seg < 30)
    ii, jj, kk = np.nonzero(art)
    zlo = int(np.percentile(kk, 1))
    pad = 6
    i0, i1 = max(ii.min() - pad, 0), min(ii.max() + pad + 1, seg.shape[0])
    j0, j1 = max(jj.min() - pad, 0), min(jj.max() + pad + 1, seg.shape[1])
    box = np.s_[i0:i1, j0:j1, zlo:]
    dpt, lab = surface_depth(art[box], 2, False, sp, smooth=0.6, up=2, labels=np.where(art, seg, 0)[box])
    res = {"a_depth": radiological(dpt), "a_label": radiological(lab)}
    locs = pd.read_csv(root / "stage5_loc_generation" / "locs.csv")
    meas = pd.read_csv(s6 / "loc_measurements.csv")
    locs = locs[locs.vessel_id < 30]
    planes = []
    for _, r in locs.iterrows():
        t = np.array([r.tangent_x, r.tangent_y, r.tangent_z], float)
        m = meas[(meas.vessel_id == r.vessel_id) & (meas.loc_role == r.loc_role)]
        area = float(m.loc_cross_section_area_mm2.iloc[0]) if len(m) else float(r.loc_cross_section_area_mm2)
        # image coordinates of the (x2 upsampled) basal render: x from the left, y from the bottom (mm)
        x = (i1 - 1 - r.centerline_x + 0.5) * sp[0]
        y = (r.centerline_y - j0 + 0.5) * sp[1]
        planes.append({"vessel_id": int(r.vessel_id), "name": r.vessel_name, "role": r.loc_role, "xy": [x, y],
                       "t_img": [-t[0] * sp[0], t[1] * sp[1]], "area_mm2": area})
    nt = len([c for c in meas.columns if c.startswith("loc_flow_ml_s_t")])
    waves = {}
    for _, m in meas.iterrows():
        if m.vessel_id >= 30:
            continue
        waves[f"{m.vessel_name}_{m.loc_role}"] = {
            "vessel_id": int(m.vessel_id), "flow": [float(m[f"loc_flow_ml_s_t{t}"]) for t in range(nt)],
            "pi": float(m.loc_pi), "mean": float(m.loc_mean_flow_ml_s), "sign": int(m.loc_flow_sign),
            "convention": str(m.loc_flow_convention)}
    bundle = json.loads((s6 / "hemo_viz_bundle.json").read_text())

    def arr(o):
        if isinstance(o, dict) and "__ndarray__" in o:
            return np.asarray(o["data"], dtype=o.get("dtype", "float64")).reshape(o["shape"]).tolist()
        return o
    regions = {k: {kk: arr(vv) for kk, vv in v.items()} for k, v in bundle["region_plot_data"].items()}
    geom = {k: {kk: arr(vv) for kk, vv in v.items() if not kk.startswith("root_")} for k, v in bundle["geometry_by_region"].items()}
    meta = {"subject": root.parent.name, "codes": codes, "pixel_mm": float(sp[0]) / 2, "planes": planes, "waves": waves,
            "nt": nt, "regions": regions, "geometry": geom}
    np.savez_compressed(out / "fig6.npz", meta=dumps(meta), **res)


# ------------------------------------------------------------------------------------------- main
FIGS = {"fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None, help="figures to extract (fig2 ... fig6)")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=Path, default=v)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGS.items():
        if a.only and name not in a.only:
            continue
        print("extracting", name, flush=True)
        fn(a, a.cache)


if __name__ == "__main__":
    main()
