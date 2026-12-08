"""How the stage-7 angle features are measured: one figure, each panel its own image.

The angle descriptors of the morphometric tables (``segments.csv`` / ``vessel_summary.csv`` and the
report), drawn on real centrelines of the example subject (PESA1108809, left ICA, the path that
carries the C7 stenosis of the Methods figures) with the library functions that compute them, so
every number in a panel is the one the pipeline writes:

- a, chord orientation: ``chord_polar_angle_deg`` (from the superior axis) and
  ``chord_azimuth_angle_deg`` (in the axial plane, 0 = right, 90 = anterior) of the end-to-end
  chord (:func:`nvitk.measure.morpho.vessel_features._direction_angles`);
- b, tangent polar angle along the path: ``polar_angle_min_deg`` and
  ``polar_angle_accumulated_change_deg`` (Σ|Δθ|) on the centreline smoothed at 1 mm;
- c, curvature: ``sum_of_angles_deg_per_mm`` (∫κ ds / L, in degrees) and ``n_turns`` (curvature
  peaks above 2 × ``BEND_KAPPA_PEAK``, one smoothing scale apart);
- d, bends: the report's RDP bend events and their deflection angles (180° − the interior angle
  at the bend, against the neighbouring keypoints), whose sum / L is the report's
  ``sum_of_angles_metric_deg_per_mm``;
- e, branching angle: ``branching_angle_min/max_deg``: skeleton branch points of one junction
  grouped, a line fitted to each daughter's skeleton beyond the junction zone, spurs and loops
  left out (:func:`nvitk.measure.morpho.metrics.compute_branchpoint_metrics`), shown on a synthetic
  Y vessel voxelised at 0.5 mm, with the measured angle against the true one over a sweep.

Run (nvitk environment, from the repository root)::

    PYTHONPATH=src python scripts/anim/paper_angle_features.py --out <folder>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

import paper_methods_panels as mp  # noqa: E402  (style, helpers)
from paper_methods_panels import ACCENT, INK, MUTED, WARN, figure, ax_mm, overlay, chip, save, sheet  # noqa: E402
from vessel_palette import EICAB_COLORS  # noqa: E402

STAGE7 = Path("/data_lab_MCC/imarcoss/LabMCC/RESULTS/NeuroVasQ/PESA1108809/neurovasq/stage7_morphometrics")
ICA = EICAB_COLORS[1]


# ------------------------------------------------------------------------------------------- data
def load_path(stage7: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(stage7 / "points" / f"{name}.csv")


def angle_data(pts: np.ndarray) -> dict:
    """Everything panels a-d draw, from the library functions."""
    from scipy.signal import find_peaks

    from nvitk.measure import morphometrics_config as cfg
    from nvitk.measure.morpho.export_utils.compute_tortuosity_metrics import compute_metrics
    from nvitk.measure.morpho.metrics import smooth_polyline, smoothed_curvature
    from nvitk.measure.morpho.vessel_features import _arc, _direction_angles, path_features

    out: dict = {}
    s = _arc(pts)
    out["s"] = s
    out["feat"] = path_features(pts, np.full(len(pts), np.nan), np.ones(len(pts)))
    sigma = float(cfg.FEATURE_CURVATURE_SMOOTH_MM)
    smooth = smooth_polyline(pts, sigma)
    tang = np.gradient(smooth, axis=0)
    out["polar"] = np.array([_direction_angles(t, None)[0] for t in tang])
    kappa = smoothed_curvature(pts, sigma)
    out["kappa"] = kappa
    k = np.where(np.isfinite(kappa), kappa, 0.0)
    ds = float(np.median(np.diff(s))) or 1.0
    peaks, _ = find_peaks(k, height=2.0 * float(cfg.BEND_KAPPA_PEAK), distance=max(1, int(round(sigma * 2.0 / ds))))
    out["peaks"] = peaks
    out["kappa_thr"] = 2.0 * float(cfg.BEND_KAPPA_PEAK)
    summ, pw = compute_metrics("path", pts)
    out["rdp_summary"] = summ
    out["rdp_points"] = pw[["x_mm", "y_mm", "z_mm"]].values
    out["rdp_bend"] = pw["is_bend"].values.astype(bool)
    out["rdp_angle"] = pw["bend_angle_deg"].values
    return out


def branching_sweep() -> tuple[dict, np.ndarray]:
    """A synthetic Y vessel (parent and two daughters, 0.5 mm voxels) through the pipeline's
    skeleton tree and :func:`compute_branchpoint_metrics`: one example in the image plane (r = 1 mm,
    70 degrees), then the vessel's ``branching_angle_max`` against the true angle over a sweep, in
    the image plane and at random 3D orientations, r = 0.75 and 1.5 mm."""
    from scipy import ndimage as ndi

    from nvitk.measure import morphometrics_config as cfg
    from nvitk.measure.morpho.metrics import branch_direction, compute_branchpoint_metrics, junction_clusters
    from nvitk.measure.morpho.models import VesselInfo
    from nvitk.measure.morpho.skeleton import dijkstra_dist_from_root, skeleton_tree_from_mask

    sp = np.array([0.5, 0.5, 0.5])
    info = VesselInfo("Y", "synthetic Y", "", None, "", "", [], None)

    def build(alpha_deg: float, rot: np.ndarray, r: float = 1.0):
        L = 12.0
        a = np.deg2rad(alpha_deg / 2)
        dirs = [np.array([0, -1.0, 0]), np.array([np.sin(a), np.cos(a), 0]), np.array([-np.sin(a), np.cos(a), 0])]
        dirs = [rot @ d for d in dirs]
        n = int(2 * L / sp[0]) + 8
        c = np.array([n / 2] * 3) * sp
        P = np.indices((n, n, n)).reshape(3, -1).T * sp - c
        m = np.zeros(len(P), bool)
        for d in dirs:
            t = np.clip(P @ d, 0, L)
            m |= np.linalg.norm(P - np.outer(t, d), axis=1) <= r
        mask = m.reshape(n, n, n)
        tree = skeleton_tree_from_mask(mask, spacing=sp)
        root_mm = c + dirs[0] * L
        ends = np.array(tree.endpoints)
        tree.root = int(ends[np.argmin(np.linalg.norm(tree.pts_vox[ends] * sp - root_mm, axis=1))])
        tree.dist_from_root_mm = dijkstra_dist_from_root(tree, tree.root, sp)
        return mask, tree, compute_branchpoint_metrics(1, 1, tree, mask, sp, info), c

    # the example: 70 degrees in the image plane; the junction that carries the angle
    mask, tree, df, c = build(70.0, np.eye(3))
    edt = ndi.distance_transform_edt(mask, sampling=sp)
    node_r = np.array([edt[tuple(map(int, p))] for p in tree.pts_vox])
    jns = junction_clusters(tree, node_r, sp, tree.dist_from_root_mm)
    jn = min(jns, key=lambda q: np.linalg.norm(q["centre_mm"] - c))
    d = tree.dist_from_root_mm
    windows = []
    for inside, outside in jn["exits"]:
        if jn["parent_exit"] is not None and (inside, outside) == jn["parent_exit"]:
            continue
        if d[outside] <= d[inside]:
            continue
        v, pts = branch_direction(tree, inside, outside, sp, float(cfg.BRANCH_ANGLE_WINDOW_MM), origin_mm=jn["centre_mm"])
        windows.append((v, pts))
    row = df[df["junction_owner"] & df["daughter_pair_angle_max_deg"].notna()]
    example = {"mask_mip": mask.any(2), "skeleton": tree.pts_vox * sp, "centre": jn["centre_mm"],
               "zone": np.array([tree.pts_vox[k] for k in jn["zone"]]) * sp, "zone_r": jn["radius_mm"],
               "windows": windows, "angle": float(row["daughter_pair_angle_max_deg"].iloc[0]), "true": 70.0,
               "spacing": sp, "window_mm": float(cfg.BRANCH_ANGLE_WINDOW_MM)}
    rng = np.random.default_rng(3)
    rows = []
    for alpha in np.arange(20, 151, 10):
        for k in range(5):
            if k == 0:
                rot = np.eye(3)
            else:
                q = rng.normal(size=4)
                q /= np.linalg.norm(q)
                w, x, y, z = q
                rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            for r in (0.75, 1.5):
                _, _, dfk, _ = build(float(alpha), rot, r)
                lo = dfk["daughter_pair_angle_min_deg"].dropna()
                hi = dfk["daughter_pair_angle_max_deg"].dropna()
                rows.append([alpha, k, r, float(lo.min()) if len(lo) else np.nan, float(hi.max()) if len(hi) else np.nan])
    return example, np.asarray(rows)


# ------------------------------------------------------------------------------------------ plots
def sagittal(p):
    """Sagittal drawing coordinates: anterior to the left (as the 2D figures), superior up."""
    return -p[:, 1], p[:, 2]


def colored_path(ax, x, y, v, cmap, vmin, vmax, lw=2.2):
    seg = np.stack([np.c_[x[:-1], y[:-1]], np.c_[x[1:], y[1:]]], axis=1)
    lc = LineCollection(seg, cmap=cmap, norm=plt.Normalize(vmin, vmax), lw=lw, capstyle="round")
    lc.set_array(np.asarray(v)[:-1])
    ax.add_collection(lc)
    return lc


def panel_a(pts, D, out, written):
    """Chord orientation in 3D: polar angle from S, azimuth in the axial plane from R."""
    f = D["feat"]
    th, ph = f["chord_polar_angle_deg"], f["chord_azimuth_angle_deg"]
    P = pts - pts[0]
    chord = P[-1]
    W, H = 64.0, 66.0
    fig = figure(W, H)
    ax = fig.add_axes([0.0, 0.08, 1.0, 0.92], projection="3d", proj_type="ortho")
    ax.view_init(elev=18, azim=-62)
    ax.set_axis_off()
    L = np.linalg.norm(chord) * 0.55
    # axial plane through the origin
    g = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * L * 1.15
    ax.plot(g[:, 0], g[:, 1], 0 * g[:, 0], color="#D9DCE1", lw=0.5)
    ax.plot_trisurf([-L * 1.15, L * 1.15, L * 1.15, -L * 1.15], [-L * 1.15, -L * 1.15, L * 1.15, L * 1.15], [0, 0, 0, 0],
                    color="#EEF2F7", alpha=0.5, lw=0)
    ax.plot(P[:, 0], P[:, 1], P[:, 2], color=ICA, lw=3.2, alpha=0.45, solid_capstyle="round")
    ax.plot(P[:, 0], P[:, 1], P[:, 2], color=ICA, lw=0.7)
    for v, lab in ((np.array([1, 0, 0]), "R"), (np.array([0, 1, 0]), "A"), (np.array([0, 0, 1]), "S")):
        e = v * L
        ax.quiver(0, 0, 0, *e, color=MUTED, lw=0.6, arrow_length_ratio=0.08)
        ax.text(*(e * 1.1), lab, fontsize=6, color=MUTED, ha="center", va="center", fontweight="bold")
    ax.quiver(0, 0, 0, *chord, color=INK, lw=1.1, arrow_length_ratio=0.06)
    proj = np.array([chord[0], chord[1], 0.0])
    ax.plot([0, proj[0]], [0, proj[1]], [0, 0], color=ACCENT, lw=0.8, ls=(0, (3, 1.6)))
    ax.plot([proj[0], chord[0]], [proj[1], chord[1]], [0, chord[2]], color=MUTED, lw=0.5, ls=(0, (1, 1.2)))
    # polar arc: from S to the chord
    u = chord / np.linalg.norm(chord)
    s_ax = np.array([0, 0, 1.0])
    rarc = L * 0.45
    tt = np.linspace(0, 1, 40)
    arc = np.array([(np.cos(t * np.deg2rad(th)) * s_ax + np.sin(t * np.deg2rad(th)) *
                     (u - (u @ s_ax) * s_ax) / np.linalg.norm(u - (u @ s_ax) * s_ax)) * rarc for t in tt])
    ax.plot(arc[:, 0], arc[:, 1], arc[:, 2], color=WARN, lw=0.9)
    mid = arc[len(arc) // 2] * 1.25
    ax.text(*mid, f"θ = {th:.1f}°", fontsize=5.5, color=WARN, ha="left")
    # azimuth arc: from R to the projection, in the axial plane
    phis = np.linspace(0, np.deg2rad(ph), 40)
    ra = L * 0.35
    ax.plot(ra * np.cos(phis), ra * np.sin(phis), 0 * phis, color=ACCENT, lw=0.9)
    pm = phis[len(phis) // 2]
    ax.text(ra * 1.6 * np.cos(pm), ra * 1.6 * np.sin(pm), -L * 0.18, f"φ = {ph:.1f}°", fontsize=5.5, color=ACCENT)
    ax.text(*(chord * 1.04), "chord", fontsize=5, color=INK)
    m = np.abs(np.r_[P.ravel(), L * 1.2]).max()
    ax.set_xlim(-m * 0.7, m * 0.7)
    ax.set_ylim(-m * 0.7, m * 0.7)
    ax.set_zlim(-m * 0.15, m * 1.0)
    try:
        ax.set_box_aspect((1, 1, 0.9))
    except Exception:  # noqa: BLE001
        pass
    ov = overlay(fig)
    ov.text(2, H - 6.0, "θ: chord_polar_angle (from superior)", fontsize=5, color=WARN, va="center")
    ov.text(2, H - 3.0, "φ: chord_azimuth_angle (axial plane; 0° right, 90° anterior)", fontsize=5, color=ACCENT,
            va="center")
    ov.text(W - 2, 2, "left ICA", fontsize=5, color=MUTED, ha="right", va="top")
    save(fig, out, "angles_a_chord_orientation", written)


def panel_b(pts, D, out, written):
    """Tangent polar angle along the path: minimum and accumulated change."""
    s, th = D["s"], D["polar"]
    f = D["feat"]
    W, H = 120.0, 52.0
    fig = figure(W, H)
    axp = ax_mm(fig, 2, 4, 34, 40)
    x, y = sagittal(pts)
    lc = colored_path(axp, x, y, th, "viridis_r", 0, 180, lw=2.4)
    k = int(np.nanargmin(th))
    axp.plot(x[k], y[k], "o", ms=3, mfc="white", mec=INK, mew=0.6, zorder=5)
    axp.set_aspect("equal")
    axp.autoscale()
    axp.axis("off")
    cax = ax_mm(fig, 37, 10, 1.4, 26)
    cb = fig.colorbar(lc, cax=cax)
    cb.set_ticks([0, 90, 180])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=4.5, width=0.4, length=1.5)
    cb.set_label("θ (°)", fontsize=5, labelpad=1)
    ax = ax_mm(fig, 52, 4, 56, 38)
    ax.plot(s, th, color=INK, lw=0.8)
    ax.plot(s[k], th[k], "o", ms=3, mfc="white", mec=INK, mew=0.6, zorder=5)
    ax.annotate(f"min θ = {f['polar_angle_min_deg']:.1f}°\n(most vertical)", xy=(s[k], th[k]), xytext=(s[k] - 26, 6),
                fontsize=5, arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=1, shrinkB=2))
    ax.axhline(90, color="#D9DCE1", lw=0.5)
    ax.text(s[-1], 91, "horizontal", fontsize=4.6, color=MUTED, ha="right", va="bottom")
    ax.set_ylim(0, 180)
    ax.set_yticks([0, 45, 90, 135, 180])
    ax.set_xlim(0, s[-1])
    ax.set_xlabel("arc length $s$ (mm)")
    ax.set_ylabel("tangent polar angle θ(s) (°)")
    ax2 = ax.twinx()
    acc = np.r_[0, np.cumsum(np.abs(np.diff(th)))]
    ax2.plot(s, acc, color=ACCENT, lw=0.9, ls=(0, (3, 1.6)))
    ax2.set_ylabel("Σ|Δθ| (°)", color=ACCENT)
    ax2.tick_params(axis="y", colors=ACCENT)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(ACCENT)
    ax2.set_ylim(0, acc[-1] * 1.08)
    ax.text(0.02, 0.98, f"Σ|Δθ| = accumulated change = {f['polar_angle_accumulated_change_deg']:.0f}°",
            transform=ax.transAxes, fontsize=5, color=ACCENT, ha="left", va="top")
    ov = overlay(fig)
    ov.text(2, H - 2.2, "left ICA, sagittal (anterior left); colour = θ of the tangent; centreline smoothed at 1 mm",
            fontsize=5, color=MUTED, va="center")
    save(fig, out, "angles_b_polar_along_path", written)


def panel_c(pts, D, out, written):
    """Curvature: ∫κ ds per mm (sum of angles) and turns (peaks above the threshold)."""
    s, kap, pk = D["s"], D["kappa"], D["peaks"]
    f = D["feat"]
    W, H = 120.0, 52.0
    fig = figure(W, H)
    axp = ax_mm(fig, 2, 4, 34, 40)
    x, y = sagittal(pts)
    lc = colored_path(axp, x, y, np.nan_to_num(kap), "magma_r", 0, 0.5, lw=2.4)
    for i, p in enumerate(pk, 1):
        axp.plot(x[p], y[p], "o", ms=2.6, mfc="white", mec=INK, mew=0.5, zorder=5)
        axp.text(x[p] + 1.2, y[p] + 0.6, str(i), fontsize=4.2, color=INK, zorder=6)
    axp.set_aspect("equal")
    axp.autoscale()
    axp.axis("off")
    cax = ax_mm(fig, 37, 10, 1.4, 26)
    cb = fig.colorbar(lc, cax=cax)
    cb.set_ticks([0, 0.25, 0.5])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=4.5, width=0.4, length=1.5)
    cb.set_label("κ (mm$^{-1}$)", fontsize=5, labelpad=1)
    ax = ax_mm(fig, 52, 4, 62, 38)
    k0 = np.nan_to_num(kap)
    ax.fill_between(s, k0, color=WARN, alpha=0.15, lw=0)
    ax.plot(s, k0, color=INK, lw=0.8)
    ax.axhline(D["kappa_thr"], color=ACCENT, lw=0.6, ls=(0, (3, 1.6)))
    ax.plot(s[pk], k0[pk], "o", ms=2.4, mfc="white", mec=INK, mew=0.5)
    for i, p in enumerate(pk, 1):
        ax.text(s[p], k0[p] + 0.015, str(i), fontsize=4.2, ha="center", va="bottom")
    ax.set_xlim(0, s[-1])
    ax.set_ylim(0, max(0.55, np.nanmax(k0) * 1.12))
    ax.set_xlabel("arc length $s$ (mm)")
    ax.set_ylabel("curvature κ(s) (mm$^{-1}$)")
    tot = np.degrees(f["total_curvature_rad"])
    ax.text(0.02, 0.97, f"∫κ ds = {tot:.0f}° over {f['length_mm']:.0f} mm\n"
            f"sum of angles = {f['sum_of_angles_deg_per_mm']:.1f}° mm$^{{-1}}$\n"
            f"turns = {int(f['n_turns'])} (peaks above {D['kappa_thr']:.2f} mm$^{{-1}}$, dashed)", transform=ax.transAxes, fontsize=5, ha="left", va="top")
    ov = overlay(fig)
    ov.text(2, H - 2.2, "left ICA, sagittal; shaded area = total curvature; numbered = turns (κ peaks ≥ 1 mm apart)",
            fontsize=5, color=MUTED, va="center")
    save(fig, out, "angles_c_curvature_turns", written)


def panel_d(pts, D, out, written):
    """RDP bends and their deflection angles (report metric)."""
    P = D["rdp_points"]
    bend = D["rdp_bend"]
    ang = D["rdp_angle"]
    summ = D["rdp_summary"]
    idx = np.flatnonzero(bend)
    keys = np.r_[0, idx, len(P) - 1]
    W, H = 64.0, 62.0
    fig = figure(W, H)
    ax = ax_mm(fig, 2, 2, 60, 50)
    x, y = sagittal(P)
    ax.plot(x, y, color=ICA, lw=3.0, alpha=0.4, solid_capstyle="round")
    ax.plot(x, y, color=ICA, lw=0.6)
    ax.plot(x[keys], y[keys], color=INK, lw=0.6, ls=(0, (3, 1.6)), marker="o", ms=1.8, mfc=INK)
    for n, i in enumerate(idx):
        a, b = keys[n], keys[n + 2]
        v1 = np.array([x[a] - x[i], y[a] - y[i]])
        v2 = np.array([x[b] - x[i], y[b] - y[i]])
        a1, a2 = np.arctan2(v1[1], v1[0]), np.arctan2(v2[1], v2[0])
        ext = np.array([x[i], y[i]]) - 3.0 * v1 / np.linalg.norm(v1)  # continuation of the incoming leg
        ax.plot([x[i], ext[0]], [y[i], ext[1]], color=WARN, lw=0.4, ls=(0, (1, 1)))
        a0 = np.arctan2(-v1[1], -v1[0])
        d = (a2 - a0 + np.pi) % (2 * np.pi) - np.pi
        tt = np.linspace(a0, a0 + d, 30)
        ax.plot(x[i] + 2.2 * np.cos(tt), y[i] + 2.2 * np.sin(tt), color=WARN, lw=0.8)
        tm = a0 + d / 2
        ax.text(x[i] + 4.0 * np.cos(tm), y[i] + 4.0 * np.sin(tm), f"{ang[i]:.0f}°", fontsize=5, color=WARN,
                ha="center", va="center", path_effects=mp.halo("white", 1.2))
        del a1
    ax.set_aspect("equal")
    ax.autoscale()
    ax.margins(0.08)
    ax.axis("off")
    ov = overlay(fig)
    ov.text(2, H - 7.0, f"{int(summ['bend_count'])} bends (RDP keypoints, dashed); deflection = 180° − interior angle",
            fontsize=5, color=INK, va="center")
    ov.text(2, H - 4.2, f"Σ = {summ['bend_angle_sum_deg']:.0f}° / {np.linalg.norm(np.diff(P, axis=0), axis=1).sum():.0f} mm"
            f" = {summ['sum_of_angles_metric_deg_per_mm']:.1f}° mm$^{{-1}}$ (report)", fontsize=5, color=INK, va="center")
    ov.text(2, H - 1.6, "angles measured in 3D; drawn on the sagittal projection", fontsize=4.6, color=MUTED, va="center")
    save(fig, out, "angles_d_rdp_bends", written)


def panel_e(example, sweep, out, written):
    """Branching angle: junction zone, a line fitted to each daughter's first millimetres, the
    angle between them; measured vs true over a sweep."""
    W, H = 120.0, 56.0
    fig = figure(W, H)
    sp = example["spacing"]
    mip = example["mask_mip"]
    n = mip.shape[0]
    ext = (0, n * sp[0], 0, n * sp[1])
    ax = ax_mm(fig, 2, 3, 48, 48)
    ax.imshow(np.where(mip.T, 1.0, np.nan), origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=4,
              interpolation="nearest")
    sk = example["skeleton"]
    ax.plot(sk[:, 0], sk[:, 1], "s", ms=1.3, mfc="#9AA1AB", mec="none")
    z = example["zone"]
    ax.plot(z[:, 0], z[:, 1], "s", ms=1.6, mfc="#F2A541", mec="none", zorder=3)
    c = example["centre"]
    vecs = []
    for k, (v, pts) in enumerate(example["windows"]):
        col = (ACCENT, "#8E44AD")[k % 2]
        ax.plot(pts[:, 0], pts[:, 1], "s", ms=1.8, mfc=col, mec="none", zorder=4)
        ax.annotate("", xy=(c[0] + 7.5 * v[0], c[1] + 7.5 * v[1]), xytext=(c[0], c[1]),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color=col, mutation_scale=6), zorder=5)
        vecs.append(v)
    if len(vecs) >= 2:
        a1, a2 = np.arctan2(vecs[0][1], vecs[0][0]), np.arctan2(vecs[1][1], vecs[1][0])
        d = (a2 - a1 + np.pi) % (2 * np.pi) - np.pi
        tt = np.linspace(a1, a1 + d, 30)
        ax.plot(c[0] + 3.2 * np.cos(tt), c[1] + 3.2 * np.sin(tt), color=WARN, lw=0.9)
        tm = a1 + d / 2
        ax.text(c[0] + 5.2 * np.cos(tm), c[1] + 5.2 * np.sin(tm), f"{example['angle']:.0f}°", fontsize=6, color=WARN,
                ha="center", va="center", fontweight="bold")
    ax.plot(c[0], c[1], "o", ms=3.0, mfc=INK, mec="white", mew=0.5, zorder=6)
    ax.set_xlim(c[0] - 10, c[0] + 10)
    ax.set_ylim(c[1] - 9, c[1] + 11)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(c[0] - 9.5, c[1] + 10.5, f"true angle {example['true']:.0f}°", fontsize=5, color=MUTED, va="top")
    mp.scalebar(ax, c[0] + 4.5, c[1] - 8.5, 5, "5 mm", color=INK)
    # sweep
    ax2 = ax_mm(fig, 64, 4, 50, 40)
    ax2.plot([10, 160], [10, 160], color="#D9DCE1", lw=0.6)
    ip = sweep[:, 1] == 0
    jit = np.random.default_rng(0).uniform(-2.5, 2.5, len(sweep))
    ax2.scatter(sweep[~ip, 0] + jit[~ip], sweep[~ip, 4], s=5, c=MUTED, alpha=0.8, lw=0, label="random 3D orientation")
    ax2.scatter(sweep[ip, 0] + jit[ip], sweep[ip, 4], s=7, c=ACCENT, lw=0, label="in the image plane")
    err = sweep[:, 4] - sweep[:, 0]
    ax2.text(158, 6, f"r = 0.75 and 1.5 mm, n = {len(sweep)}: mean |error| {np.nanmean(np.abs(err)):.1f}°, "
             f"95th pct {np.nanpercentile(np.abs(err), 95):.0f}°", fontsize=4.6, color=INK, ha="right", va="bottom")
    ax2.set_xlim(10, 160)
    ax2.set_ylim(0, 180)
    ax2.set_xlabel("true angle between the daughters (°)")
    ax2.set_ylabel("branching angle measured (°)")
    ax2.legend(loc="upper left", fontsize=4.8)
    ov = overlay(fig)
    chip(ov, 3, H - 2.6, "#F2A541", "junction zone (max(1 mm, r) along the skeleton)", "dot")
    chip(ov, 48, H - 2.6, ACCENT, f"fitted over {example['window_mm']:.0f} mm per daughter", "dot")
    ov.text(W - 2, H - 2.6, "synthetic Y vessel, 0.5 mm voxels", fontsize=5, color=MUTED, va="center", ha="right")
    save(fig, out, "angles_e_branching_angle", written)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage7", type=Path, default=STAGE7)
    ap.add_argument("--path", default="LICA_M1")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = load_path(a.stage7, a.path)
    pts = d[["x_mm", "y_mm", "z_mm"]].values  # the grid the stage-7 tables are measured on
    D = angle_data(pts)
    written: list[Path] = []
    panel_a(pts, D, a.out, written)
    panel_b(pts, D, a.out, written)
    panel_c(pts, D, a.out, written)
    panel_d(pts, D, a.out, written)
    example, sweep = branching_sweep()
    panel_e(example, sweep, a.out, written)
    sheet(written, a.out / "angles_sheet.png", cols=2)
    for p in written:
        print(p)


if __name__ == "__main__":
    main()
