"""The NeuroVasQ Methods figure panels (Figs 2-7), each panel its own image.

Draws every panel of the figure plan in the Methods draft as a separate figure, at its print size
(Nature: 183 mm full width, so a third of the page is ~58 mm), from the caches written by
:mod:`paper_methods_data`. Text is Liberation Sans 5-7 pt and stays live text in the SVG
(Illustrator-editable); vessels use the figures' palette (:mod:`vessel_palette`). Panels are not
lettered: they are meant to be composed (and lettered) in Illustrator.

Writes ``<out>/figN<panel>_<name>.{svg,pdf,png}`` and a contact sheet per figure
(``figN_sheet.png``). Fig. 7 needs the cohort rerun: its panels are drawn from simulated data, say
so in a corner tag and in the file name (``_simulated``).

Run (any Python with matplotlib)::

    python scripts/anim/paper_methods_panels.py --cache <cache> --out <folder> [--only fig2 ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from vessel_palette import EICAB_COLORS, NEUROVASQ_COLORS, ADDED, CUT  # noqa: E402

INK = "#1B1D23"
MUTED = "#6B7280"
GRID = "#D9DCE1"
RAW = "#D6453D"        # eICAB as delivered
REFINED = "#2B6CB0"    # after the NeuroVasQ refinement
ACCENT = "#2B6CB0"
WARN = "#C2352B"
SOFT = "#EEF2F7"
KEPT = "#C3CAD4"
MM = 1 / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6, "axes.labelsize": 6, "axes.titlesize": 6, "xtick.labelsize": 5, "ytick.labelsize": 5,
    "legend.fontsize": 5, "axes.linewidth": 0.5, "lines.linewidth": 0.75, "patch.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "mathtext.default": "regular",
    "legend.frameon": False, "legend.handlelength": 1.4, "legend.borderaxespad": 0.2,
})


# ------------------------------------------------------------------------------------------ utils
def figure(w_mm: float, h_mm: float):
    return plt.figure(figsize=(w_mm * MM, h_mm * MM))


def ax_mm(fig, x, y, w, h, **kw):
    """Axes at (x, y, w, h) mm from the figure's top-left corner."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def gray_image(ax, img, extent, lo=1.0, hi=99.7, gamma=0.8, cmap="gray"):
    v0, v1 = np.percentile(img, [lo, hi])
    x = np.clip((img - v0) / max(v1 - v0, 1e-9), 0, 1) ** gamma
    ax.imshow(x, cmap=cmap, extent=extent, interpolation="bilinear", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def label_rgba(lab, table=EICAB_COLORS, alpha=0.6):
    out = np.zeros(lab.shape + (4,))
    for k, c in table.items():
        m = lab == k
        if m.any():
            out[m] = (*to_rgb(c), alpha)
    return out


def mask_rgba(m, color, alpha):
    out = np.zeros(m.shape + (4,))
    out[m.astype(bool)] = (*to_rgb(color), alpha)
    return out


def contour(ax, m, extent, color, lw=0.4, ls="-", **kw):
    m = np.asarray(m, float)
    if not m.any():
        return
    h, w = m.shape
    x0, x1, y0, y1 = extent  # imshow extent (left, right, bottom, top) with origin upper
    xs = np.linspace(x0, x1, w + 1)
    ys = np.linspace(y1, y0, h + 1)
    xc, yc = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    ax.contour(xc, yc, m, levels=[0.5], colors=[color], linewidths=lw, linestyles=ls, **kw)


def scalebar(ax, x, y, length, label, color="white", lw=1.0, fs=5, above=True):
    ax.plot([x, x + length], [y, y], color=color, lw=lw, solid_capstyle="butt")
    ax.text(x + length / 2, y + (0.6 if above else -0.6), label, color=color, fontsize=fs, ha="center",
            va="bottom" if above else "top")


def orient(ax, letters, color="white", fs=5, inset=1.2):
    """Orientation letters at the image edges: dict side -> letter (top/bottom/left/right)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    top, bot = (y1, y0) if y1 > y0 else (y0, y1)
    d = (abs(x1 - x0) + abs(y1 - y0)) / 2 * 0.0
    pos = {"top": (xm, max(y0, y1) - inset, "center", "top"), "bottom": (xm, min(y0, y1) + inset, "center", "bottom"),
           "left": (min(x0, x1) + inset, ym, "left", "center"), "right": (max(x0, x1) - inset, ym, "right", "center")}
    del top, bot, d
    for side, t in letters.items():
        x, y, ha, va = pos[side]
        ax.text(x, y, t, color=color, fontsize=fs, ha=ha, va=va, fontweight="bold")


def halo(color="white", lw=1.6):
    return [pe.withStroke(linewidth=lw, foreground=color)]


def chip(ax, x, y, color, text, kind="fill", fs=5, w=2.6, h=1.6, tc=INK, alpha=0.75, **tk):
    """A legend chip in data coordinates of an overlay axes (mm)."""
    if kind == "fill":
        ax.add_patch(Rectangle((x, y - h / 2), w, h, fc=color, ec="none", alpha=alpha))
    elif kind == "outline":
        ax.add_patch(Rectangle((x, y - h / 2), w, h, fc="none", ec=color, lw=0.6))
    elif kind == "line":
        ax.plot([x, x + w], [y, y], color=color, lw=0.9, **{k: v for k, v in tk.items() if k in ("ls",)})
    elif kind == "dot":
        ax.plot([x + w / 2], [y], "o", ms=2.4, mfc=color, mec="none")
    ax.text(x + w + 0.8, y, text, fontsize=fs, va="center", ha="left", color=tc)


def overlay(fig):
    """A full-figure axes in mm (x right, y down) for annotations and legends."""
    W, H = fig.get_size_inches() / MM
    ov = fig.add_axes([0, 0, 1, 1], zorder=20)
    ov.set_xlim(0, W)
    ov.set_ylim(H, 0)
    ov.axis("off")
    ov.patch.set_alpha(0)
    return ov


def save(fig, out: Path, name: str, written: list):
    for ext in ("svg", "pdf", "png"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=600 if ext == "png" else None, facecolor="white")
    written.append(out / f"{name}.png")
    plt.close(fig)


def sheet(paths: list[Path], out: Path, cols: int = 3):
    """Contact sheet of the panels (for review only)."""
    from PIL import Image

    ims = [Image.open(p).convert("RGB") for p in paths]
    scale = 0.35
    ims = [im.resize((int(im.width * scale), int(im.height * scale))) for im in ims]
    rows = (len(ims) + cols - 1) // cols
    cw = max(im.width for im in ims)
    rh = [max(im.height for im in ims[r * cols:(r + 1) * cols]) for r in range(rows)]
    S = Image.new("RGB", (cols * cw + (cols + 1) * 20, sum(rh) + (rows + 1) * 20), "#c8ccd2")
    y = 20
    for r in range(rows):
        x = 20
        for im in ims[r * cols:(r + 1) * cols]:
            S.paste(im, (x, y))
            x += cw + 20
        y += rh[r] + 20
    S.save(out)


def shade(depth: np.ndarray, px: float, light=(-0.45, 0.55, 0.70), ambient=0.38, smooth=0.9, cue=0.12):
    """Lambert + Blinn shading of a depth map (mm, NaN off the surface) seen along +z: the
    surface render of the data script. Returns (diffuse shade in [0, 1], specular, valid)."""
    from scipy import ndimage as ndi

    valid = np.isfinite(depth)
    if not valid.any():
        return np.zeros_like(depth), np.zeros_like(depth), valid
    d = np.where(valid, depth, 0.0)
    w = valid.astype(float)
    ds = ndi.gaussian_filter(d, smooth) / np.maximum(ndi.gaussian_filter(w, smooth), 1e-6)
    idx = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    df = ds[tuple(idx)]
    g_row, g_col = np.gradient(df, px)
    n = np.dstack([-g_col, g_row, np.ones_like(df)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    L = np.asarray(light, float)
    L /= np.linalg.norm(L)
    H = L + np.array([0.0, 0.0, 1.0])
    H /= np.linalg.norm(H)
    diff = np.clip(n @ L, 0, 1)
    spec = np.clip(n @ H, 0, 1) ** 40
    lo, hi = np.nanpercentile(depth, [2, 98]) if valid.sum() > 10 else (0, 1)
    depth_cue = 1 - cue * np.clip((ds - lo) / max(hi - lo, 1e-6), 0, 1)
    edge = valid & ~ndi.binary_erosion(valid)
    s = (ambient + (1 - ambient) * diff) * depth_cue * np.where(edge, 0.72, 1.0)
    return np.where(valid, s, 0), np.where(valid, spec, 0), valid


def render_rgba(depth, px, colors_rgb, alpha=1.0, spec_k=0.35, **kw):
    """RGBA image of a shaded surface; *colors_rgb* (h, w, 3) or one colour."""
    s, sp, valid = shade(depth, px, **kw)
    c = np.broadcast_to(np.asarray(colors_rgb, float), depth.shape + (3,)) if np.ndim(colors_rgb) == 1 else colors_rgb
    rgb = np.clip(c * s[..., None] + spec_k * sp[..., None], 0, 1)
    out = np.zeros(depth.shape + (4,))
    out[..., :3] = rgb
    out[..., 3] = np.where(valid, alpha, 0)
    return out


def label_colors(lab, table=EICAB_COLORS, default="#B9BFC8"):
    out = np.tile(np.asarray(to_rgb(default)), lab.shape + (1,))
    for k, c in table.items():
        out[lab == k] = to_rgb(c)
    return out


def npz(cache: Path, name: str):
    z = np.load(cache / f"{name}.npz", allow_pickle=False)
    return z, json.loads(str(z["meta"]))


# ------------------------------------------------------------------------------------------ fig 2
def fig2(cache: Path, out: Path) -> list[Path]:
    z, meta = npz(cache, "fig2")
    written: list[Path] = []
    fig2a(z, meta, out, written)
    fig2b(z, meta, out, written)
    fig2c(z, meta, out, written)
    fig2d(z, meta, out, written)
    return written


def fig2a(z, meta, out, written):
    """MIP of the circle-of-Willis slab: refined labels filled, eICAB labels outlined; zoom on the
    left M1."""
    mip, raw, pp = z["a_mip"], z["a_raw"], z["a_pp"]
    px = meta["a"]["pixel_mm"]
    h, w = mip.shape
    ext = (0, w * px, 0, h * px)
    W, H = 58.0, 64.0
    fig = figure(W, H)
    side = 54.0
    ax = ax_mm(fig, 2, 2, side, side * h / w if h < w else side)
    gray_image(ax, mip, ext, gamma=0.75)
    ax.imshow(label_rgba(pp, alpha=0.55), extent=ext, interpolation="nearest")
    for k in np.unique(raw[raw > 0]):
        contour(ax, raw == k, ext, "white", lw=0.35)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    # zoom box on the left M1 (patient left = image right)
    rr, cc = np.nonzero(pp == 7)  # the left M1 (patient left = image right)
    cx = (np.median(cc) + 0.5) * px
    cy = (h - np.median(rr) - 0.5) * px
    zs = 10.0
    ax.add_patch(Rectangle((cx - zs / 2, cy - zs / 2), zs, zs, fc="none", ec="#FFD166", lw=0.6))
    scalebar(ax, ext[1] - 13, 2.2, 10, "10 mm")
    orient(ax, {"left": "R", "right": "L", "top": "A", "bottom": "P"})
    # inset
    axi = ax_mm(fig, 3.0, 2 + side * h / w - 19.5 if h < w else 2 + side - 19.5, 18.5, 18.5)
    gray_image(axi, mip, ext, gamma=0.75)
    axi.imshow(label_rgba(pp, alpha=0.55), extent=ext, interpolation="nearest")
    for k in np.unique(raw[raw > 0]):
        contour(axi, raw == k, ext, "white", lw=0.45)
    axi.set_xlim(cx - zs / 2, cx + zs / 2)
    axi.set_ylim(cy - zs / 2, cy + zs / 2)
    for s in axi.spines.values():
        s.set_visible(True)
        s.set_edgecolor("#FFD166")
        s.set_linewidth(0.6)
    ov = overlay(fig)
    y = 59.5
    chip(ov, 3, y, EICAB_COLORS[7], "refined label (fill)", "fill")
    chip(ov, 29, y, "#555555", "eICAB label (outline)", "outline")
    ov.text(W - 2, H - 1.2, f"TOF MIP, {meta['a']['slab_mm'][1] - meta['a']['slab_mm'][0]:.0f} mm axial slab",
            fontsize=4.5, color=MUTED, ha="right", va="bottom")
    save(fig, out, "fig2a_labels_on_mip", written)


def fig2b(z, meta, out, written):
    """Half-maximum re-segmentation across the left ICA: the cross-section and the profile."""
    b = meta["b"]
    c, bg = b["core"], b["background"]
    s, I = z["b_s"], z["b_tof"]
    W, H = 88.0, 44.0
    fig = figure(W, H)
    # left: the plane perpendicular to the centreline
    g = z["b_plane_g"]
    ext = (g[0], g[-1], g[0], g[-1])
    axp = ax_mm(fig, 2, 5, 30, 30)
    img = z["b_plane_tof"][::-1]
    gray_image(axp, img, ext, lo=0.5, hi=99.9, gamma=1.0)
    contour(axp, z["b_plane_raw"][::-1], ext, RAW, lw=0.9)
    contour(axp, z["b_plane_pp"][::-1], ext, "#8EC1FF", lw=0.9)
    half = 3.8
    axp.plot([-half, half], [0, 0], color="#FFD166", lw=0.5, ls=(0, (2, 1.4)))
    axp.set_xlim(-half, half)
    axp.set_ylim(-half, half)
    scalebar(axp, 1.0, -3.3, 2.0, "2 mm")
    # right: the profile along the dashed line, normalised to (c, b)
    ax = ax_mm(fig, 43, 5, 41, 28)
    n = lambda v: (np.asarray(v) - bg) / (c - bg)  # noqa: E731

    def span(m):
        idx = np.flatnonzero(np.asarray(m) >= 0.5)
        return (s[idx.min()], s[idx.max()]) if len(idx) else (np.nan, np.nan)

    r0, r1 = span(z["b_raw"])
    p0, p1 = span(z["b_pp"])
    ax.axvspan(r0, r1, color=RAW, alpha=0.08, lw=0, zorder=0)
    ax.axvspan(p0, p1, color=REFINED, alpha=0.13, lw=0, zorder=0)
    ax.axhline(1.0, color=MUTED, lw=0.5, zorder=1)
    ax.axhline(0.0, color=MUTED, lw=0.5, zorder=1)
    ax.axhline(0.5, color=ACCENT, lw=0.6, ls=(0, (3, 1.6)), zorder=1)
    ax.plot(s, n(I), color=INK, lw=0.9, zorder=4)
    xl = s[0] + 0.6
    ax.text(s[-1] - 1.6, 1.03, "core $c$", ha="right", va="bottom", fontsize=5, color=MUTED)
    ax.text(xl, -0.03, "background $b$", ha="left", va="top", fontsize=5, color=MUTED)
    ax.text(xl, 0.53, "$T = b + (c - b)/2$", ha="left", va="bottom", fontsize=5, color=ACCENT)
    ylo = -0.56
    ax.set_ylim(ylo, 1.22)
    yr, yp = -0.27, -0.49
    ax.plot([r0, r1], [yr, yr], color=RAW, lw=1.4, solid_capstyle="butt")
    ax.plot([p0, p1], [yp, yp], color=REFINED, lw=1.4, solid_capstyle="butt")
    ax.text((r0 + r1) / 2, yr + 0.03, f"eICAB {r1 - r0:.1f} mm", fontsize=5, color=RAW, va="bottom", ha="center")
    ax.text((p0 + p1) / 2, yp + 0.03, f"half max {p1 - p0:.1f} mm", fontsize=5, color=REFINED, va="bottom", ha="center")
    ax.set_xlim(s[0] + 0.5, s[-1] - 1.5)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("distance across the vessel (mm)")
    ax.set_ylabel("TOF signal (normalised)")
    ov = overlay(fig)
    ov.text(2, 3.6, "left ICA, plane perpendicular to the centreline", fontsize=5, ha="left", va="bottom", color=MUTED)
    chip(ov, 3, 39.5, RAW, "eICAB", "line")
    chip(ov, 15, 39.5, "#8EC1FF", "refined (half max)", "line")
    save(fig, out, "fig2b_half_max_profile", written)


def fig2c(z, meta, out, written):
    """Anterior surface render of the refined tree over the eICAB one: ICA extension to the image
    floor and distal growth added, what the half-maximum and the AChA removal took away."""
    px = meta["c"]["pixel_mm"]
    d_pp, d_raw = z["c_depth_pp"], z["c_depth_raw"]
    h, w = d_pp.shape
    rows = np.flatnonzero(np.isfinite(d_pp).any(1) | np.isfinite(d_raw).any(1))
    cols = np.flatnonzero(np.isfinite(d_pp).any(0) | np.isfinite(d_raw).any(0))
    r0, r1 = max(rows.min() - 6, 0), min(rows.max() + 7, h)
    c0, c1 = max(cols.min() - 6, 0), min(cols.max() + 7, w)
    sl = np.s_[r0:r1, c0:c1]
    d_pp, d_raw = d_pp[sl], d_raw[sl]
    lab, cat = z["c_label_pp"][sl], z["c_cat_pp"][sl]
    hh, ww = d_pp.shape
    ext = (0, ww * px, 0, hh * px)
    W = 88.0
    aw = W - 4
    ah = aw * hh / ww
    H = ah + 9
    fig = figure(W, H)
    ax = ax_mm(fig, 2, 1.5, aw, ah)
    ax.set_facecolor("white")
    ghost = render_rgba(d_raw, px, np.array(to_rgb(RAW)) * 0.55 + 0.45, alpha=0.9, spec_k=0.1)
    ax.imshow(ghost, extent=ext, interpolation="bilinear")
    col = np.tile(np.asarray(to_rgb(KEPT)), lab.shape + (1,))
    col[cat == 2] = to_rgb(ADDED)
    ax.imshow(render_rgba(d_pp, px, col), extent=ext, interpolation="bilinear")
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    # the eICAB end of each ICA and the image floor
    nz = meta["c"]["nz"]
    floor_y = (nz - r1) * px  # rows are z from the top: row r <-> z = nz-1-r
    for k, e in meta["c"]["extension"].items():
        zb = e["raw_bottom_z_vox"]
        y = (zb - (nz - r1)) * px
        x = (w - 1 - e["open_end_vox"][0] - c0) * px
        ax.plot([x - 5, x + 5], [y, y], color=INK, lw=0.5, ls=(0, (2, 1.2)))
        ax.text(x + (5.5 if k == "1" else -5.5), y, "eICAB end", fontsize=4.5, color=INK,
                ha="left" if k == "1" else "right", va="center")
    ax.text(ext[1] / 2, 0.6, "image floor", fontsize=5, color=MUTED, ha="center", va="bottom")
    del floor_y
    scalebar(ax, ext[1] - 14, 4, 10, "10 mm", color=INK)
    orient(ax, {"left": "R", "right": "L"}, color=INK)
    ov = overlay(fig)
    y = H - 3.2
    chip(ov, 3, y, KEPT, "eICAB, kept", "fill", alpha=1)
    chip(ov, 22, y, ADDED, "added (ICA to the floor, distal growth)", "fill", alpha=0.9)
    chip(ov, 66, y, "#EBA29C", "removed", "fill", alpha=0.9)
    save(fig, out, "fig2c_extension_growth", written)


def fig2d(z, meta, out, written, view="21"):
    """The siphon contact: the looped ICA with its skeleton loop and the contact, a slice across
    the contact, and the ICA after the minimum cut."""
    d = meta["d"]
    px = d["pixel_mm"] / 2  # renders were upsampled x2
    db, dcat, da = z[f"d_before_{view}"], z[f"d_beforecat_{view}"], z[f"d_after_{view}"]
    h, w = db.shape
    ext = (0, w * px, 0, h * px)
    W, H = 116.0, 44.0
    fig = figure(W, H)
    base = np.array(to_rgb(EICAB_COLORS[2]))
    pw = 36.0
    ph = pw * h / w
    y0 = 6.0
    titles = ("looped ICA (β₁ = 1), skeleton loop", "slice across the contact: one lumen",
              "after the cut (β₁ = 0): two limbs")
    # 1: before, with the loop and the contact
    ax = ax_mm(fig, 2, y0, pw, ph)
    col = np.tile(base, db.shape + (1,))
    col[dcat == 2] = to_rgb(CUT)
    ax.imshow(render_rgba(db, px, col), extent=ext, interpolation="bilinear")
    ax_axis = int(view[0])
    keep = [k for k in range(3) if k != ax_axis]
    nodes = z["d_nodes"][:, keep] * 2 + 0.5  # upsampled pixel (row, col)
    lx, ly = (nodes[:, 1] + 0.5) * px, (h - nodes[:, 0] - 0.5) * px
    ax.plot(np.r_[lx, lx[:1]], np.r_[ly, ly[:1]], color=INK, lw=0.6, path_effects=halo("white", 1.4))
    ci = z["d_contact_idx"]
    ax.plot(lx[ci], ly[ci], "o", ms=1.6, mfc=CUT, mec="white", mew=0.3)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.axis("off")
    scalebar(ax, 0.8, 0.8, 5, "5 mm", color=INK)
    # 2: slice across the contact (same orientation as the render when slicing along its axis)
    tof, bm, cm = z["d_slice_tof"], z["d_slice_before"], z["d_slice_cut"]
    sp0 = d["pixel_mm"]
    sh, sw = tof.shape
    sext = (0, sw * sp0, 0, sh * sp0)
    ax2 = ax_mm(fig, 2 + pw + 6, y0, pw * 0.9, pw * 0.9 * sh / sw)
    gray_image(ax2, tof, sext, gamma=0.9)
    contour(ax2, bm, sext, "#FFD166", lw=0.7)
    ax2.imshow(mask_rgba(cm, CUT, 0.9), extent=sext, interpolation="nearest")
    scalebar(ax2, 1.0, 1.0, 5, "5 mm")
    # 3: the same slice after the cut: the limbs are separate
    from scipy import ndimage as ndi

    ax3 = ax_mm(fig, 2 + pw + 6 + pw * 0.9 + 6, y0, pw * 0.9, pw * 0.9 * sh / sw)
    gray_image(ax3, tof, sext, gamma=0.9)
    comp, nc = ndi.label(z["d_slice_after"])
    for k, c in zip(range(1, nc + 1), ("#FFD166", "#7FD1FF", "#B9F18C")):
        contour(ax3, comp == k, sext, c, lw=0.7)
    xs = (2, 2 + pw + 6, 2 + pw + 6 + pw * 0.9 + 6)
    ws = (pw, pw * 0.9, pw * 0.9)
    del da
    for x0, wd, t in zip(xs, ws, titles):
        fig.text((x0 + wd / 2) / W, 1 - (y0 - 1.2) / H, t, ha="center", va="bottom", fontsize=5.5)
    ov = overlay(fig)
    yl = H - 3.0
    chip(ov, 3, yl, INK, "skeleton loop", "line")
    chip(ov, 26, yl, CUT, "contact nodes / minimum cut", "dot")
    chip(ov, 60, yl, "#FFD166", "ICA outline (slices)", "outline")
    ov.text(W - 2, yl, f"cut {d['cut_mm3']:.0f} mm³ of {d['genus_before']['n_voxels'] * 0.125:.0f} mm³",
            fontsize=5, ha="right", va="center", color=MUTED)
    save(fig, out, "fig2d_siphon_contact_cut", written)


# ------------------------------------------------------------------------------------------ fig 3
def fig3(cache: Path, out: Path) -> list[Path]:
    z, meta = npz(cache, "fig3")
    written: list[Path] = []
    fig3a(z, meta, out, written)
    fig3b(z, meta, out, written)
    fig3c(z, meta, out, written)
    return written


def fig3a(z, meta, out, written):
    """Basal view of the refined circle of Willis: surface, centrelines, maximal inscribed spheres
    and junctions."""
    px = meta["pixel_mm"]
    dep, lab = z["a_depth"], z["a_label"]
    h, w = dep.shape
    ext = (0, w * px, 0, h * px)
    W = 88.0
    aw = W - 4
    ah = aw * h / w
    H = ah + 8
    fig = figure(W, H)
    ax = ax_mm(fig, 2, 1, aw, ah)
    col = label_colors(lab)
    col = col * 0.55 + 0.45  # pale surface so the centrelines read on top
    ax.imshow(render_rgba(dep, px, col, spec_k=0.25), extent=ext, interpolation="bilinear")
    for ln in meta["a"]["lines"]:
        xy = np.asarray(ln["xy"])
        if ln["main"]:
            ax.plot(xy[:, 0], xy[:, 1], color=EICAB_COLORS.get(ln["label"], INK), lw=0.9,
                    path_effects=halo("white", 1.7), solid_capstyle="round", zorder=5)
            mis = np.asarray(ln["mis"])
            step = max(int(7.0 / 0.1), 1)  # one sphere every ~7 mm (0.1 mm resampling)
            for k in range(step // 2, len(xy) - step // 3, step):
                if mis[k] > 0:
                    ax.add_patch(plt.Circle((xy[k, 0], xy[k, 1]), mis[k], fc="white", alpha=0.35, ec="none", zorder=6))
                    ax.add_patch(plt.Circle((xy[k, 0], xy[k, 1]), mis[k], fc="none", ec=INK, lw=0.35, zorder=6))
    for jx, jy in meta["a"]["junctions"]:
        ax.plot(jx, jy, "o", ms=2.2, mfc=INK, mec="white", mew=0.4, zorder=7)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.axis("off")
    scalebar(ax, ext[1] - 13, 2.0, 10, "10 mm", color=INK)
    orient(ax, {"left": "R", "right": "L", "top": "A", "bottom": "P"}, color=INK, inset=0.6)
    ov = overlay(fig)
    y = H - 3.0
    chip(ov, 3, y, INK, "centreline (vessel colour)", "line")
    ov.add_patch(plt.Circle((40.6, y), 1.0, fc="none", ec=INK, lw=0.4))
    ov.text(42.4, y, "maximal inscribed sphere", fontsize=5, va="center")
    chip(ov, 66, y, INK, "junction", "dot")
    ov.text(W - 2, 2.4, "basal view", fontsize=5, color=MUTED, ha="right", va="top")
    save(fig, out, "fig3a_surface_centrelines", written)


def fig3b(z, meta, out, written):
    """Radius estimators at one centreline point: 36 rays to the first wall crossing (median =
    r_CS) and the maximal inscribed sphere (r_MIS)."""
    b = meta["b"]
    g = z["b_g"]
    ext = (g[0], g[-1], g[0], g[-1])
    W, H = 58.0, 56.0
    fig = figure(W, H)
    ax = ax_mm(fig, 3, 5, 42, 42)
    gray_image(ax, z["b_plane_tof"][::-1], ext, lo=0.5, hi=99.9, gamma=1.0)
    ax.imshow(mask_rgba(z["b_plane_mask"][::-1] >= 0.5, EICAB_COLORS[7], 0.22), extent=ext, interpolation="bilinear")
    contour(ax, z["b_plane_mask"][::-1], ext, "white", lw=0.7)
    rays = z["b_rays"]
    th = np.deg2rad(rays[:, 0])
    L = rays[:, 1]
    for t_, l_ in zip(th, L):
        ax.plot([0, l_ * np.cos(t_)], [0, l_ * np.sin(t_)], color="#FFD166", lw=0.35)
    ax.plot(L * np.cos(th), L * np.sin(th), "o", ms=1.3, mfc="#FFD166", mec="none")
    tt = np.linspace(0, 2 * np.pi, 200)
    ax.plot(b["r_cs_rays"] * np.cos(tt), b["r_cs_rays"] * np.sin(tt), color="#FFD166", lw=0.9)
    ax.plot(b["r_mis"] * np.cos(tt), b["r_mis"] * np.sin(tt), color="#7FD1FF", lw=0.9, ls=(0, (2.5, 1.5)))
    ax.plot(0, 0, "+", color="white", ms=4, mew=0.6)
    lim = 2.4
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    scalebar(ax, lim - 1.3, -lim + 0.25, 1.0, "1 mm")
    # ray lengths, sorted: the median is r_CS
    axr = ax_mm(fig, 47, 5, 9, 42)
    Ls = np.sort(L)
    axr.barh(np.arange(len(Ls)), Ls, height=0.8, color="#E9B949", lw=0)
    axr.axvline(b["r_cs_rays"], color=INK, lw=0.6)
    axr.axvline(b["r_mis"], color="#2B8CC4", lw=0.6, ls=(0, (2.5, 1.5)))
    axr.set_ylim(-0.5, len(Ls) - 0.5)
    axr.set_yticks([])
    axr.spines["left"].set_visible(False)
    axr.set_xlim(0, max(Ls) * 1.05)
    axr.set_xticks([0, 1])
    axr.set_xlabel("ray (mm)", fontsize=5, labelpad=1)
    ov = overlay(fig)
    y = H - 3.6
    chip(ov, 3, y, "#FFD166", f"$r_{{CS}}$ = median of 36 rays = {b['r_cs_rays']:.2f} mm", "line")
    chip(ov, 3, y - 2.6, "#7FD1FF", f"$r_{{MIS}}$ = maximal inscribed sphere = {b['r_mis']:.2f} mm", "line", ls=(0, (2.5, 1.5)))
    ov.text(3, 1.6, "left M1, plane perpendicular to the centreline", fontsize=5, color=MUTED, va="top")
    save(fig, out, "fig3b_radius_estimators", written)


def fig3c(z, meta, out, written):
    """Calibre lesion detection along the left ICA: smoothed radius, robust reference, core
    thresholds, exclusions and the detected stenosis."""
    c = meta["c"]
    s, sig, ref = z["c_s"], z["c_signal"], z["c_ref"]
    W, H = 120.0, 52.0
    fig = figure(W, H)
    ax = ax_mm(fig, 11, 6, 104, 34)
    tl, te = c["thresholds_pct"]
    ymax = np.nanmax(sig) * 1.25
    # exclusions: path ends (tip ramps) and junction blanking
    tip0, tip1 = c["tip_exclude_mm"]
    for a0, a1 in ((s[0], s[0] + tip0), (s[-1] - tip1, s[-1])):
        ax.axvspan(a0, a1, color="#E5E7EB", lw=0, zorder=0)
    bl = z["c_blank"]
    for a0, a1 in runs(s, bl):
        ax.axvspan(a0, a1, color="#E5E7EB", lw=0, zorder=0, hatch="////", ec="#C7CBD1")
    sip = z["c_siphon"]
    for a0, a1 in runs(s, sip):
        ax.annotate("", xy=(a0, ymax * 0.97), xytext=(a1, ymax * 0.97),
                    arrowprops=dict(arrowstyle="<->", lw=0.5, color=MUTED, shrinkA=0, shrinkB=0))
        ax.text((a0 + a1) / 2, ymax * 0.985, "siphon", fontsize=5, color=MUTED, ha="center", va="bottom")
    ax.plot(s, z["c_r"], color="#B8BEC7", lw=0.5, zorder=2)
    lo_t = ref * (1 - tl / 100)
    hi_t = ref * (1 + te / 100)
    ax.plot(s, lo_t, color=ACCENT, lw=0.5, ls=(0, (1, 1.2)), zorder=3)
    ax.plot(s, hi_t, color=ACCENT, lw=0.5, ls=(0, (1, 1.2)), zorder=3)
    ax.plot(s, ref, color=ACCENT, lw=0.9, ls=(0, (4, 2)), zorder=4)
    ax.plot(s, sig, color=INK, lw=0.9, zorder=5)
    st = z["c_sten"]
    ax.fill_between(s, sig, ref, where=st, color=WARN, alpha=0.25, lw=0, zorder=1)
    for a0, a1 in runs(s, st):
        ax.plot([a0, a1], [0.12, 0.12], color=WARN, lw=2.2, solid_capstyle="butt")
    for a0, a1 in runs(s, z["c_enl"]):
        ax.plot([a0, a1], [0.12, 0.12], color=ACCENT, lw=2.2, solid_capstyle="butt")
    if c["lesions"]:
        L = c["lesions"][0]
        i0, i1 = L["point_start"], L["point_end"]
        k = i0 + int(np.argmin(sig[i0:i1 + 1]))
        ax.annotate(f"stenosis: {L['diameter_percent']:.0f} % diameter, {L['length_mm']:.1f} mm\n"
                    f"confidence {L['confidence_class']}", xy=(s[k], sig[k]), xytext=(s[k] - 30, 0.42),
                    fontsize=5, color=WARN, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=WARN, shrinkA=1, shrinkB=1))
    ax.set_xlim(s[0], s[-1])
    ax.set_ylim(0, ymax)
    ax.set_xlabel("arc length from the ICA origin $s$ (mm)")
    ax.set_ylabel("radius (mm)")
    k5 = int(np.searchsorted(s, s[0] + 6.0))
    ax.text(s[k5], hi_t[k5] + 0.06, f"+{te:.0f} %", fontsize=5, color=ACCENT, ha="left", va="bottom")
    ax.text(s[k5], lo_t[k5] - 0.06, f"−{tl:.0f} %", fontsize=5, color=ACCENT, ha="left", va="top")
    ov = overlay(fig)
    y = H - 2.6
    chip(ov, 11, y, "#B8BEC7", "$r_{CS}$", "line")
    chip(ov, 24, y, INK, "smoothed $\\tilde r$", "line")
    chip(ov, 44, y, ACCENT, "robust reference $r_{ref}$", "line", ls=(0, (4, 2)))
    chip(ov, 75, y, ACCENT, "±max(20 %, 3σ)", "line", ls=(0, (1, 1.2)))
    ov.add_patch(Rectangle((99, y - 0.8), 2.6, 1.6, fc="#E5E7EB", ec="#C7CBD1", hatch="////", lw=0.3))
    ov.text(102.4, y, "junction / end", fontsize=5, va="center")
    save(fig, out, "fig3c_lesion_detection", written)


def runs(s, mask):
    """(start, end) arc lengths of the True runs of *mask*."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.r_[0, m.astype(int), 0])
    a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return [(s[i], s[j]) for i, j in zip(a, b)]


# ------------------------------------------------------------------------------------------ fig 4
FETAL_T = 1.1


def fetal_table(cache: Path):
    import pandas as pd

    m = pd.read_csv(cache / "fig4_sides.csv")
    for c in ("p1_absent", "p1_small", "p1_hypo", "topo"):
        m[c] = m[c].astype(bool)
    return m


def fetal_rule(m, t):
    """The pipeline rule (vessel_tables.fetal_pca_rows): topology, then P1 absent, or too small /
    under 1 mm unless its TOF signal shows flow (ratio >= t), or ratio < t."""
    small = (m.p1_small | m.p1_hypo) & ~(m.ratio >= t)
    return (m.topo & (m.p1_absent | small | (m.ratio < t))).values


def old_rule(m):
    return (m.topo & (m.p1_absent | m.p1_small | m.p1_hypo)).values


def kappa(pred, y):
    pred, y = np.asarray(pred, bool), np.asarray(y, bool)
    tp, fp = (pred & y).sum(), (pred & ~y).sum()
    fn, tn = (~pred & y).sum(), (~pred & ~y).sum()
    n = len(y)
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    return (po - pe) / (1 - pe), tp / max(tp + fn, 1), tn / max(tn + fp, 1)


def roc(score, y):
    """ROC of *score* (higher = positive): (fpr, tpr, auc)."""
    order = np.argsort(-score, kind="mergesort")
    y = np.asarray(y, bool)[order]
    tpr = np.r_[0, np.cumsum(y) / y.sum()]
    fpr = np.r_[0, np.cumsum(~y) / (~y).sum()]
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


def fig4(cache: Path, out: Path) -> list[Path]:
    z, meta = npz(cache, "fig4")
    m = fetal_table(cache)
    written: list[Path] = []
    fig4a(z, meta, out, written)
    fig4b(m, out, written)
    fig4c(m, out, written)
    fig4d(m, out, written)
    return written


def fig4a(z, meta, out, written):
    """Core TOF signal of P1 and PComm on both sides of one subject: skeleton voxels (dots), the
    ones within 1 mm of another label left out (open)."""
    mip, lab = z["a_mip"], z["a_label"]
    px = meta["pixel_mm"]
    h, w = mip.shape
    ext = (0, w * px, 0, h * px)
    W = 58.0
    aw = W - 4
    ah = aw * h / w
    H = ah + 16
    fig = figure(W, H)
    ax = ax_mm(fig, 2, 6, aw, ah)
    gray_image(ax, mip, ext, gamma=0.85)
    ax.imshow(label_rgba(lab, alpha=0.30), extent=ext, interpolation="nearest")
    for k in (9, 10, 11, 12):
        contour(ax, lab == k, ext, EICAB_COLORS[k], lw=0.5)
    for side, info in meta["sides"].items():
        for name in ("P1", "PComm"):
            if name not in info:
                continue
            v = info[name]
            xy = np.asarray(v["xy"])
            inc = np.asarray(v["included"], bool)
            col = EICAB_COLORS[v["label"]]
            ax.plot(xy[inc, 0], xy[inc, 1], "o", ms=1.9, mfc=col, mec="white", mew=0.35, zorder=5)
            ax.plot(xy[~inc, 0], xy[~inc, 1], "o", ms=1.9, mfc="none", mec="white", mew=0.4, zorder=5)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    scalebar(ax, ext[1] - 6.5, 1.0, 5, "5 mm")
    orient(ax, {"top": "A"}, inset=0.4)
    ov = overlay(fig)
    for side, x, ha in (("R", 2.5, "left"), ("L", W - 2.5, "right")):
        info = meta["sides"][side]
        if "ratio" not in info:
            continue
        r = info["ratio"]
        fetal = r < FETAL_T
        ov.text(x, 1.6, f"{'right' if side == 'R' else 'left'}: $I_{{P1}}/I_{{PComm}}$ = {r:.2f}", fontsize=5.5, ha=ha,
                va="top", color=WARN if fetal else INK, fontweight="bold" if fetal else "normal")
        ov.text(x, 4.0, "fetal type (partial)" if fetal else "adult type", fontsize=5, ha=ha, va="top",
                color=WARN if fetal else MUTED)
    y = H - 6.8
    chip(ov, 3, y, EICAB_COLORS[11], "P1", "dot")
    chip(ov, 12, y, EICAB_COLORS[9], "PComm", "dot")
    ov.plot([27.3], [y], "o", ms=1.9, mfc="none", mec=INK, mew=0.4)
    ov.text(28.8, y, f"excluded (< {meta['junction_mm']:.0f} mm from a label)", fontsize=5, va="center")
    ov.text(3, H - 2.6, "core signal = median TOF on the skeleton", fontsize=5, color=MUTED, va="center")
    save(fig, out, "fig4a_core_signal", written)


def fig4b(m, out, written):
    """P1/PComm core-signal ratio by the neuroradiologist's reading (sides with both measured)."""
    d = m.dropna(subset=["ratio"])
    W, H = 44.0, 52.0
    fig = figure(W, H)
    ax = ax_mm(fig, 10, 3, 32, 40)
    rng = np.random.default_rng(1)
    for k, (cls, col, name) in enumerate(((0, "#6B7280", "adult type"), (1, WARN, "fetal type"))):
        v = np.log10(d.loc[d.fetal == cls, "ratio"].values)
        parts = ax.violinplot([v], positions=[k], widths=0.8, showextrema=False, bw_method=0.25)
        for b in parts["bodies"]:
            b.set_facecolor(col)
            b.set_alpha(0.18)
            b.set_edgecolor("none")
        ax.plot(k + rng.uniform(-0.17, 0.17, len(v)), v, "o", ms=0.9, mfc=col, mec="none", alpha=0.55)
        med = np.median(v)
        ax.plot([k - 0.28, k + 0.28], [med, med], color=INK, lw=0.9)
        ax.text(k + 0.31, med, f"{10 ** med:.2f}", fontsize=5, va="center", ha="left")
        ax.text(k, -1.32, f"{name}\nn = {len(v)}", fontsize=5, ha="center", va="top")
    ax.axhline(np.log10(FETAL_T), color=ACCENT, lw=0.6, ls=(0, (3, 1.6)))
    ax.text(1.5, np.log10(FETAL_T) + 0.03, f"τ = {FETAL_T}", fontsize=5, color=ACCENT, ha="right", va="bottom")
    ticks = [0.1, 0.3, 1, 3, 10]
    ax.set_yticks(np.log10(ticks))
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.set_ylim(-1.25, 1.25)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("$I_{P1}/I_{PComm}$ (log scale)")
    save(fig, out, "fig4b_ratio_by_reading", written)


def fig4c(m, out, written):
    """ROC of the intensity ratio and of the diameter ratio against the reading."""
    W, H = 52.0, 52.0
    fig = figure(W, H)
    ax = ax_mm(fig, 10, 3, 38, 38)
    ax.plot([0, 1], [0, 1], color=GRID, lw=0.5)
    d = m.dropna(subset=["ratio"])
    f1, t1, a1 = roc(-d.ratio.values, d.fetal.values)
    d2 = m.dropna(subset=["dratio"])
    f2, t2, a2 = roc(-d2.dratio.values, d2.fetal.values)
    ax.plot(f2, t2, color=MUTED, lw=0.8, ls=(0, (3, 1.6)), label=f"diameter ratio, AUC {a2:.3f} (n = {len(d2)})")
    ax.plot(f1, t1, color=ACCENT, lw=1.0, label=f"intensity ratio, AUC {a1:.3f} (n = {len(d)})")
    pred = d.ratio.values < FETAL_T
    y = d.fetal.values.astype(bool)
    se, sp_ = (pred & y).sum() / y.sum(), (~pred & ~y).sum() / (~y).sum()
    ax.plot(1 - sp_, se, "o", ms=3, mfc=WARN, mec="white", mew=0.4, zorder=5)
    ax.annotate(f"τ = {FETAL_T}: sens. {se:.2f}, spec. {sp_:.2f}", xy=(1 - sp_, se), xytext=(0.30, 0.40), fontsize=5,
                color=WARN, arrowprops=dict(arrowstyle="-", lw=0.4, color=WARN, shrinkA=1, shrinkB=2))
    ax.set_xlim(-0.01, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("1 − specificity")
    ax.set_ylabel("sensitivity")
    ax.legend(loc="lower right", fontsize=4.6, handlelength=1.8)
    ax.set_aspect("equal")
    # zoom on the top-left corner
    axz = ax_mm(fig, 25, 5, 15, 15)
    axz.plot(f2, t2, color=MUTED, lw=0.6, ls=(0, (3, 1.6)))
    axz.plot(f1, t1, color=ACCENT, lw=0.8)
    axz.plot(1 - sp_, se, "o", ms=2.4, mfc=WARN, mec="white", mew=0.3)
    axz.set_xlim(0, 0.2)
    axz.set_ylim(0.6, 1.0)
    axz.set_xticks([0, 0.2])
    axz.set_yticks([0.6, 1.0])
    axz.tick_params(labelsize=4.5)
    for s_ in ("top", "right"):
        axz.spines[s_].set_visible(True)
    save(fig, out, "fig4c_roc", written)


def fig4d(m, out, written):
    """Cohen's κ against the threshold τ in the two subject-level calibration folds."""
    W, H = 52.0, 52.0
    fig = figure(W, H)
    ax = ax_mm(fig, 10, 3, 38, 38)
    grid = np.round(np.arange(0.5, 2.001, 0.025), 3)
    rng = np.random.default_rng(0)
    subs = m.subject.unique()
    rng.shuffle(subs)
    cols = ("#2B6CB0", "#8E44AD")
    for k in range(2):
        c = m[m.subject.isin(set(subs[k::2]))]
        y = c.fetal.values.astype(bool)
        kap = np.array([kappa(fetal_rule(c, t), y)[0] for t in grid])
        ax.plot(grid, kap, color=cols[k], lw=0.9, label=f"fold {k + 1} ({c.subject.nunique()} subjects)")
        kb = int(np.argmax(kap))
        ax.plot(grid[kb], kap[kb], "o", ms=2.6, mfc=cols[k], mec="white", mew=0.4)
    y = m.fetal.values.astype(bool)
    k_old = kappa(old_rule(m), y)[0]
    ax.axhline(k_old, color=WARN, lw=0.6, ls=(0, (3, 1.6)))
    ax.text(1.98, k_old + 0.01, f"diameter-only rule, κ = {k_old:.2f}", fontsize=5, color=WARN, ha="right", va="bottom")
    k_all, se, sp_ = kappa(fetal_rule(m, FETAL_T), y)
    ax.axvline(FETAL_T, color=MUTED, lw=0.5, ls=(0, (1, 1.2)))
    ax.text(FETAL_T + 0.03, 0.12, f"τ = {FETAL_T}: κ = {k_all:.2f}\n(all {len(m)} sides)", fontsize=5, color=INK,
            va="bottom")
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel("threshold τ on $I_{P1}/I_{PComm}$")
    ax.set_ylabel("Cohen's κ vs. neuroradiologist")
    ax.legend(loc="upper right", fontsize=4.8)
    save(fig, out, "fig4d_kappa_threshold", written)


# ------------------------------------------------------------------------------------------ fig 5
def fig5(cache: Path, out: Path) -> list[Path]:
    z, meta = npz(cache, "fig5")
    written: list[Path] = []
    fig5a(z, meta, out, written)
    fig5b(z, meta, out, written)
    fig5c(meta, out, written)
    fig5d(meta, out, written)
    fig5e(meta, out, written)
    return written


def _crop_to(mask2d, pad=4):
    r = np.flatnonzero(mask2d.any(1))
    c = np.flatnonzero(mask2d.any(0))
    return np.s_[max(r.min() - pad, 0): r.max() + pad + 1, max(c.min() - pad, 0): c.max() + pad + 1]


def fig5a(z, meta, out, written):
    """Static tissue on one axial slice and the fitted background of each velocity component."""
    px = meta["pixel_mm"][0]
    head = radiological(z["a_head"])
    sl = _crop_to(head)
    mag = radiological(z["a_mag"])[sl]
    head = head[sl]
    static = radiological(z["a_static"])[sl]
    ves = radiological(z["a_vessel"])[sl]
    h, w = mag.shape
    ext = (0, w * px, 0, h * px)
    W, H = 120.0, 50.0
    fig = figure(W, H)
    side = 40.0
    ax = ax_mm(fig, 2, 4, side * w / h if w < h else side, side)
    gray_image(ax, mag, ext, gamma=0.8)
    ax.imshow(mask_rgba(static, "#4C9BE8", 0.45), extent=ext, interpolation="nearest")
    ax.imshow(mask_rgba(ves & head, WARN, 0.85), extent=ext, interpolation="nearest")
    contour(ax, head, ext, "#FFD166", lw=0.5)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    scalebar(ax, ext[1] - 24, 3, 20, "20 mm")
    orient(ax, {"left": "R", "right": "L", "top": "A"}, inset=1.5)
    lim = 20.0
    names = (("a_bx", "$b_x$ (R–L)"), ("a_by", "$b_y$ (A–P)"), ("a_bz", "$b_z$ (S–I)"))
    x0 = 2 + side * w / h + 6 if w < h else 2 + side + 6
    sw = 22.0
    for k, (key, title) in enumerate(names):
        from scipy import ndimage as ndi

        b = np.where(ndi.binary_fill_holes(head), radiological(z[key])[sl], np.nan)
        axb = ax_mm(fig, x0 + k * (sw + 2), 9, sw, sw * h / w)
        im = axb.imshow(b, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext, interpolation="bilinear")
        axb.axis("off")
        axb.set_title(title, fontsize=5.5, pad=2)
        rms = float(np.sqrt(np.nanmean(b ** 2)))
        axb.text(ext[1] / 2, -1.5, f"RMS {rms:.1f} mm s$^{{-1}}$", fontsize=5, ha="center", va="top", color=MUTED)
    cax = ax_mm(fig, x0 + 3 * (sw + 2) - 1, 11, 1.6, sw * h / w - 4)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-lim, 0, lim])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=4.5, width=0.4, length=1.5)
    cb.set_label("mm s$^{-1}$", fontsize=5, labelpad=1)
    ov = overlay(fig)
    y = H - 2.6
    chip(ov, 3, y, "#4C9BE8", "static tissue (fit)", "fill", alpha=0.6)
    chip(ov, 26, y, WARN, "vessels + 2 voxels", "fill", alpha=0.85)
    chip(ov, 48, y, "#FFD166", "head (Otsu)", "outline")
    ov.text(x0 + 1.5 * sw + 2, 3.2, "fitted background (2nd-order polynomial per component)", fontsize=5, ha="center",
            va="center", color=MUTED)
    save(fig, out, "fig5a_static_tissue_background", written)


def fig5b(z, meta, out, written):
    """Time-mean velocity in static tissue, before and after the correction, per component."""
    W, H = 52.0, 58.0
    fig = figure(W, H)
    bins = np.linspace(-40, 40, 161)
    names = (("x", "R–L"), ("y", "A–P"), ("z", "S–I"))
    for k, (c, nm) in enumerate(names):
        ax = ax_mm(fig, 9, 3 + k * 16, 40, 12)
        b, a = z[f"b_before_{c}"], z[f"b_after_{c}"]
        hb, _ = np.histogram(b, bins, density=True)
        ha, _ = np.histogram(a, bins, density=True)
        xc = (bins[:-1] + bins[1:]) / 2
        ax.fill_between(xc, hb, color=WARN, alpha=0.18, lw=0, step="mid")
        ax.step(xc, hb, color=WARN, lw=0.6, where="mid")
        ax.fill_between(xc, ha, color=ACCENT, alpha=0.18, lw=0, step="mid")
        ax.step(xc, ha, color=ACCENT, lw=0.6, where="mid")
        ax.axvline(0, color=INK, lw=0.4)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.text(-39, ax.get_ylim()[1] * 0.95, f"$\\bar v_{c}$ ({nm})", fontsize=5.5, va="top")
        ax.text(39, ax.get_ylim()[1] * 0.95, f"mean {np.mean(b):+.1f} → {np.mean(a):+.1f}\nRMS {np.sqrt(np.mean(b ** 2)):.1f} → "
                f"{np.sqrt(np.mean(a ** 2)):.1f}", fontsize=4.6, va="top", ha="right", color=INK)
        if k < 2:
            ax.set_xticklabels([])
    ax.set_xlabel("time-mean velocity in static tissue (mm s$^{-1}$)")
    ov = overlay(fig)
    chip(ov, 4, H - 2.4, WARN, "before", "fill", alpha=0.4)
    chip(ov, 17, H - 2.4, ACCENT, "after", "fill", alpha=0.4)
    ov.text(W - 1, H - 2.4, f"{len(z['b_before_x']) / 1e6:.2f} M static voxels", fontsize=4.6, ha="right", va="center",
            color=MUTED)
    save(fig, out, "fig5b_static_velocity_before_after", written)


def fig5c(meta, out, written):
    """Plane construction on an anisotropic grid (0.5 x 1.0 mm in-plane view): perpendicular in
    millimetres vs perpendicular in voxel indices."""
    sp = np.array([0.5, 1.0])
    R = 1.5
    ang = np.deg2rad(40.0)  # vessel direction, from the vertical (mm)
    d = np.array([np.sin(ang), np.cos(ang)])
    n_mm = d
    n_vox = d / sp ** 2
    n_vox /= np.linalg.norm(n_vox)
    W, H = 58.0, 58.0
    fig = figure(W, H)
    ax = ax_mm(fig, 2, 2, 54, 46)
    L = 6.0
    for x in np.arange(-L, L + 1e-9, sp[0]):
        ax.plot([x, x], [-L, L], color=GRID, lw=0.25, zorder=0)
    for y in np.arange(-L, L + 1e-9, sp[1]):
        ax.plot([-L, L], [y, y], color=GRID, lw=0.25, zorder=0)
    perp = np.array([d[1], -d[0]])
    t = np.linspace(-9, 9, 2)
    for sgn in (-1, 1):
        e = sgn * R * perp
        ax.plot(t * d[0] + e[0], t * d[1] + e[1], color=EICAB_COLORS[1], lw=0.6)
    poly = np.array([-9 * d + R * perp, 9 * d + R * perp, 9 * d - R * perp, -9 * d - R * perp])
    ax.fill(poly[:, 0], poly[:, 1], color=EICAB_COLORS[1], alpha=0.18, lw=0)
    ax.plot(t * d[0], t * d[1], color=EICAB_COLORS[1], lw=0.5, ls=(0, (3, 2)))

    def chord(n):
        u = np.array([n[1], -n[0]])
        cosang = abs(u @ perp)
        half = R / cosang
        return np.array([-half * u, half * u]), 2 * half

    (c_mm, len_mm), (c_vx, len_vx) = chord(n_mm), chord(n_vox)
    ax.plot(c_mm[:, 0], c_mm[:, 1], color=ACCENT, lw=1.4, solid_capstyle="butt", zorder=5)
    ax.plot(c_vx[:, 0], c_vx[:, 1], color=WARN, lw=1.1, ls=(0, (2.5, 1.3)), zorder=6)
    ax.text(c_mm[1, 0] + 0.15, c_mm[1, 1] - 0.35, f"perpendicular in mm\n2r = {len_mm:.1f} mm", fontsize=5, color=ACCENT,
            ha="left", va="top")
    ax.text(c_vx[0, 0] - 0.2, c_vx[0, 1] + 0.1, f"perpendicular in voxel indices\n{len_vx:.1f} mm (+{100 * (len_vx / len_mm - 1):.0f} %)",
            fontsize=5, color=WARN, ha="right", va="bottom")
    ax.set_xlim(-L, L)
    ax.set_ylim(-L * 46 / 54, L * 46 / 54)
    ax.set_aspect("equal")
    ax.axis("off")
    ov = overlay(fig)
    ov.text(W / 2, H - 4.0, "voxel 0.5 × 1.0 mm (grid); vessel 40° from the long axis", fontsize=5, ha="center",
            va="center", color=MUTED)
    save(fig, out, "fig5c_plane_construction", written)


def fig5d(meta, out, written):
    """Cross-sectional area error on synthetic cylinders against inclination."""
    cy = meta["cyl"]
    W, H = 58.0, 52.0
    fig = figure(W, H)
    ax = ax_mm(fig, 10, 3, 44, 38)
    v = np.asarray(cy["curves"]["voxel"])
    m = np.asarray(cy["curves"]["mm"])
    ax.axhline(0, color=GRID, lw=0.5)
    ax.plot(v[:, 0], v[:, 1], "o-", color=WARN, lw=0.8, ms=1.8, label="voxel-index plane (before)")
    ax.plot(m[:, 0], m[:, 1], "o-", color=ACCENT, lw=0.9, ms=1.8, label="millimetre plane (NeuroVasQ)")
    ax.set_xlim(-2, 87)
    ax.set_xticks([0, 30, 60, 90][:3] + [85])
    ax.set_xlabel("vessel inclination to the slice axis (°)")
    ax.set_ylabel("area error (%)")
    ax.legend(loc="center right", fontsize=4.8, bbox_to_anchor=(1.0, 0.45))
    ax.text(86, m[:, 1].max() + 6, f"{m[:, 1].min():+.0f} to {m[:, 1].max():+.0f} %", fontsize=5, color=ACCENT,
            ha="right", va="bottom")
    ov = overlay(fig)
    ov.text(W / 2, H - 2.6, f"cylinder r = {cy['radius_mm']:.0f} mm, voxels 0.5 × 0.5 × 1.0 mm", fontsize=5,
            ha="center", va="center", color=MUTED)
    save(fig, out, "fig5d_area_error_cylinders", written)


def fig5e(meta, out, written):
    """Orientation of the tangents along the left ICA: fixed 'superior' convention vs geodesic
    distance from the inferior inlet (sagittal projection)."""
    ica = meta["ica"]["1"]
    P = np.asarray(ica["ras"])
    sup = np.asarray(ica["sup"])
    geo = np.asarray(ica["geo"])
    agree = np.sum(sup * geo, axis=1) > 0
    # sagittal projection: anterior to the left (as the 2D figures), superior up
    X, Y = -P[:, 1], P[:, 2]
    W, H = 88.0, 52.0
    fig = figure(W, H)
    for k, (title, T, col) in enumerate((("fixed “superior” convention", sup, None),
                                         ("geodesic from the inferior inlet", geo, ACCENT))):
        ax = ax_mm(fig, 2 + k * 43, 6, 41, 40)
        ax.plot(X, Y, color=EICAB_COLORS[1], lw=5.5, alpha=0.30, solid_capstyle="round")
        ax.plot(X, Y, color=EICAB_COLORS[1], lw=0.6)
        step = 3
        for i in range(1, len(P) - 1, step):
            tx, ty = -T[i, 1], T[i, 2]
            nrm = np.hypot(tx, ty) + 1e-9
            c = col if col else (MUTED if agree[i] else WARN)
            ax.annotate("", xy=(X[i] + 2.2 * tx / nrm, Y[i] + 2.2 * ty / nrm), xytext=(X[i], Y[i]),
                        arrowprops=dict(arrowstyle="-|>", lw=0.6, color=c, mutation_scale=4.5, shrinkA=0, shrinkB=0))
        if k == 1:
            i0 = int(np.argmin(Y))
            ax.plot(X[i0], Y[i0], "o", ms=3, mfc=ACCENT, mec="white", mew=0.4, zorder=5)
            ax.text(X[i0], Y[i0] - 1.2, "inferior inlet", fontsize=5, color=ACCENT, va="top", ha="center")
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=5.5, pad=1)
        pad = 3
        ax.set_xlim(X.min() - pad, X.max() + pad)
        ax.set_ylim(Y.min() - pad, Y.max() + pad)
    ov = overlay(fig)
    y = H - 2.6
    chip(ov, 3, y, WARN, f"points against the course of the vessel ({100 * (1 - agree.mean()):.0f} % of the left ICA)", "line")
    ov.text(W - 2, 2.0, "sagittal, anterior left", fontsize=5, color=MUTED, ha="right", va="top")
    save(fig, out, "fig5e_flow_direction", written)


def radiological(a):
    return np.ascontiguousarray(np.asarray(a).T[::-1, ::-1])


# ------------------------------------------------------------------------------------------ fig 6
SHORT = {"LICA": "L ICA", "RICA": "R ICA", "BASILAR": "BA", "LACA": "L A1", "RACA": "R A1", "LMCA": "L M1",
         "RMCA": "R M1", "LPCA": "L P1", "RPCA": "R P1", "LPCOMM": "L PComm", "RPCOMM": "R PComm"}


def fig6(cache: Path, out: Path) -> list[Path]:
    z, meta = npz(cache, "fig6")
    written: list[Path] = []
    fig6a(z, meta, out, written)
    fig6b(meta, out, written)
    fig6c(meta, out, written)
    fig6d(meta, out, written)
    return written


def fig6a(z, meta, out, written):
    """Measurement planes on the 4D-flow labels (basal view); arrows, positive flow."""
    px = meta["pixel_mm"]
    dep, lab = z["a_depth"], z["a_label"]
    h, w = dep.shape
    ext = (0, w * px, 0, h * px)
    W = 88.0
    aw = W - 4
    ah = aw * h / w
    H = ah + 7
    fig = figure(W, H)
    ax = ax_mm(fig, 2, 1, aw, ah)
    col = label_colors(lab, NEUROVASQ_COLORS) * 0.6 + 0.4
    ax.imshow(render_rgba(dep, px, col, spec_k=0.2), extent=ext, interpolation="bilinear")
    for pl in meta["planes"]:
        x, y = pl["xy"]
        t = np.asarray(pl["t_img"], float)
        t /= np.linalg.norm(t) + 1e-9
        n = np.array([-t[1], t[0]])
        r = np.sqrt(pl["area_mm2"] / np.pi) + 0.6
        c = NEUROVASQ_COLORS.get(pl["vessel_id"], INK)
        ax.plot([x - r * n[0], x + r * n[0]], [y - r * n[1], y + r * n[1]], color=INK, lw=1.3,
                solid_capstyle="butt", path_effects=halo("white", 2.2), zorder=6)
        w_ = meta["waves"].get(f"{pl['name']}_{pl['role']}")
        sgn = w_["sign"] if w_ else 1
        ax.annotate("", xy=(x + 4.0 * sgn * t[0], y + 4.0 * sgn * t[1]), xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK, mutation_scale=6, shrinkA=0, shrinkB=0), zorder=7)
        off = r + 2.6
        ax.text(x - off * n[0], y - off * n[1], SHORT.get(pl["name"], pl["name"]), fontsize=5,
                ha="center", va="center", color=c, fontweight="bold", path_effects=halo("white", 1.4), zorder=8)
        del c
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.axis("off")
    scalebar(ax, ext[1] - 12, 1.5, 10, "10 mm", color=INK)
    orient(ax, {"left": "R", "right": "L", "top": "A"}, color=INK, inset=0.5)
    ov = overlay(fig)
    y = H - 3.0
    ov.plot([3, 6.5], [y, y], color=INK, lw=1.3, solid_capstyle="butt")
    ov.text(7.5, y, "measuring plane", fontsize=5, va="center")
    ov.annotate("", xy=(30, y), xytext=(26.5, y), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK, mutation_scale=6))
    ov.text(31, y, "positive (antegrade) flow", fontsize=5, va="center")
    ov.text(W - 2, 2.2, "basal view", fontsize=5, color=MUTED, ha="right", va="top")
    save(fig, out, "fig6a_measuring_planes", written)


def fig6b(meta, out, written):
    """Signed flow over the cardiac cycle: an ICA, an M1 and the A1 that reverses in diastole."""
    W, H = 58.0, 52.0
    fig = figure(W, H)
    ax = ax_mm(fig, 10, 3, 45, 38)
    show = [("LICA_mid", None), ("LMCA_init", None), ("LACA_init", "reverses")]
    nt = len(next(iter(meta["waves"].values()))["flow"])
    tt = (np.arange(nt) + 0.5) / nt
    ax.axhline(0, color=INK, lw=0.4)
    for key, note in show:
        w_ = meta["waves"][key]
        q = np.asarray(w_["flow"])
        c = NEUROVASQ_COLORS.get(w_["vessel_id"], INK)
        name = SHORT.get(key.split("_")[0], key)
        ax.plot(tt, q, "o-", color=c, lw=1.0, ms=1.8, label=f"{name}  PI {w_['pi']:.2f}", zorder=4)
        if note:
            ax.fill_between(tt, q, 0, where=q < 0, color=c, alpha=0.25, lw=0, interpolate=True)
            ax.plot(tt, np.abs(q), color=c, lw=0.6, ls=(0, (2, 1.4)), alpha=0.8)
            pi_abs = (np.abs(q).max() - np.abs(q).min()) / np.abs(q).mean()
            k = int(np.argmin(q))
            ax.annotate(f"reverse flow\n(|Q| would give PI {pi_abs:.2f})", xy=(tt[k], q[k]), xytext=(0.30, -0.95),
                        fontsize=4.8, color=c, arrowprops=dict(arrowstyle="-", lw=0.4, color=c, shrinkA=1, shrinkB=1))
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.5, 7.4)
    ax.set_xlabel("cardiac phase (fraction of RR)")
    ax.set_ylabel("flow $Q(t)$ (mL s$^{-1}$)")
    ax.legend(loc="upper left", fontsize=4.8, ncol=1)
    save(fig, out, "fig6b_signed_waveforms", written)


def fig6c(meta, out, written):
    """Pulsatility index along both carotid trees; marker size, station quality; line, weighted
    fit (slope = PITC)."""
    W, H = 58.0, 52.0
    fig = figure(W, H)
    ax = ax_mm(fig, 10, 3, 45, 38)
    for key, vid, name in (("L_ICA", 1, "left"), ("R_ICA", 2, "right")):
        r = meta["regions"][key]
        d, pi, q = np.asarray(r["distance_mm"]), np.asarray(r["pi"]), np.asarray(r["quality"])
        thr = r["quality_thresh"]
        c = NEUROVASQ_COLORS[vid]
        ok = q >= thr
        top = 2.0
        ax.scatter(d[ok], np.minimum(pi[ok], top), s=1.2 + 2.2 * (q[ok] - thr), c=c, alpha=0.55, lw=0)
        ax.scatter(d[~ok], np.minimum(pi[~ok], top), s=1.0, facecolors="none", edgecolors="#B8BEC7", lw=0.3)
        off = pi > top
        ax.scatter(d[off], np.full(off.sum(), top), s=4, marker="^", facecolors="none", edgecolors="#9AA1AB", lw=0.3)
        xx = np.array([0, d.max()])
        ax.plot(xx, r["pitc_intercept"] + r["pitc_slope"] * xx, color=c, lw=1.0,
                label=f"{name} ICA tree: PITC {1000 * r['pitc_slope']:.2f} × 10$^{{-3}}$ mm$^{{-1}}$")
    ax.set_xlabel("distance along the tree from the root (mm)")
    ax.set_ylabel("pulsatility index")
    ax.legend(loc="lower right", fontsize=4.6)
    ax.set_xlim(left=0)
    ax.set_ylim(0.0, 2.05)
    ov = overlay(fig)
    ax.scatter([], [])
    ov.text(W - 2, H - 2.2, "size, station quality; open, below the threshold; ▲ off scale", fontsize=4.6, ha="right", va="center", color=MUTED)
    save(fig, out, "fig6c_pitc", written)


def fig6d(meta, out, written):
    """Pulse-wave velocity along the left ICA tree: cross-correlation delays against distance,
    weighted fit and the joint waveform-shift estimate."""
    r = meta["regions"]["L_ICA"]
    d = np.asarray(r["pwv_distance_mm"])
    t = 1000 * np.asarray(r["pwv_xcor_time_s"])
    wgt = np.asarray(r["pwv_weight_area"])
    W, H = 58.0, 52.0
    fig = figure(W, H)
    ax = ax_mm(fig, 10, 3, 45, 38)
    de, te = np.asarray(r["pwv_excluded_distance_mm"]), 1000 * np.asarray(r["pwv_excluded_xcor_time_s"])
    ax.scatter(de, te, s=1.0, marker="x", c="#B8BEC7", lw=0.3)
    ax.scatter(d, t, s=0.8 + 4 * wgt / wgt.max(), c=INK, alpha=0.6, lw=0)
    A = np.c_[np.ones_like(d), d]
    sw = np.sqrt(wgt)
    coef = np.linalg.lstsq(A * sw[:, None], t * sw, rcond=None)[0]
    xx = np.array([0, max(d.max(), 1)])
    c_f = r["pwv_fielding_m_s"]
    c_b = r["pwv_bjornfoot_m_s"]
    ax.plot(xx, coef[0] + xx / c_f, color=INK, lw=0.9, label=f"weighted fit: {c_f:.1f} m s$^{{-1}}$")
    ax.plot(xx, coef[0] + xx / c_b, color=ACCENT, lw=0.9, ls=(0, (3, 1.6)),
            label=f"joint waveform shift: {c_b:.1f} m s$^{{-1}}$")
    ax.set_xlabel("distance along the tree (mm)")
    ax.set_ylabel("arrival delay (ms)")
    ax.legend(loc="upper left", fontsize=4.8)
    ax.set_ylim(-40, 140)
    ov = overlay(fig)
    ov.text(W - 2, H - 2.2, f"dot size, area weight; ×, excluded; Δt = {1000 * r['temporal_resolution_s']:.0f} ms/frame",
            fontsize=4.6, ha="right", va="center", color=MUTED)
    save(fig, out, "fig6d_pwv", written)


# ------------------------------------------------------------------------------------------ fig 7
def simulated_tag(fig, W):
    fig.text(1 - 1.5 / W, 0.995, "SIMULATED DATA — layout only", fontsize=5, color=WARN, ha="right", va="top",
             fontweight="bold")


def fig7(cache: Path, out: Path) -> list[Path]:
    """Cohort consistency and AutoQC: drawn from simulated data until the cohort is rerun."""
    del cache
    rng = np.random.default_rng(7)
    written: list[Path] = []
    # a: relative conservation residual per junction rule
    rules = [("L carotid\nsplit", 0.20, 0.07), ("R carotid\nsplit", 0.20, 0.07), ("basilar\ninflow", 0.20, 0.09),
             ("posterior\nsplit", 0.30, 0.13), ("L P1+PComm\n→ P2", 0.30, 0.15), ("R P1+PComm\n→ P2", 0.30, 0.15),
             ("venous\ndrainage", 0.20, 0.08)]
    W, H = 88.0, 52.0
    fig = figure(W, H)
    ax = ax_mm(fig, 11, 4, 74, 34)
    for k, (name, tol, sd) in enumerate(rules):
        ax.add_patch(Rectangle((k - 0.42, -tol), 0.84, 2 * tol, fc=SOFT, ec="none", zorder=0))
        v = rng.normal(0.01, sd, 400) + rng.standard_t(4, 400) * sd * 0.2
        ax.boxplot([v], positions=[k], widths=0.5, showfliers=True, patch_artist=True,
                   boxprops=dict(fc="white", ec=INK, lw=0.5), medianprops=dict(color=ACCENT, lw=0.9),
                   whiskerprops=dict(color=INK, lw=0.5), capprops=dict(color=INK, lw=0.5),
                   flierprops=dict(marker="o", ms=1.0, mfc=MUTED, mec="none", alpha=0.6))
    ax.axhline(0, color=MUTED, lw=0.4, ls=(0, (1, 1.2)))
    ax.set_xticks(range(len(rules)))
    ax.set_xticklabels([r[0] for r in rules], fontsize=4.6)
    ax.set_ylabel("relative residual ρ")
    ax.set_ylim(-0.6, 0.6)
    ax.set_xlim(-0.6, len(rules) - 0.4)
    ov = overlay(fig)
    ov.add_patch(Rectangle((11, H - 3.4), 2.6, 1.6, fc=SOFT, ec="none"))
    ov.text(14.4, H - 2.6, "tolerance of the rule class (±0.20 arterial / venous, ±0.30 distal)", fontsize=5, va="center")
    simulated_tag(fig, W)
    save(fig, out, "fig7a_conservation_residuals_simulated", written)

    # b: Bland-Altman, ICA inflow vs A1 + M1 + signed PComm outflow
    W, H = 58.0, 52.0
    fig = figure(W, H)
    ax = ax_mm(fig, 11, 4, 44, 38)
    n = 600
    q_in = rng.normal(250, 55, n)
    q_out = q_in * rng.normal(0.98, 0.07, n)
    mean, diff = (q_in + q_out) / 2, q_in - q_out
    md, sd = diff.mean(), diff.std(ddof=1)
    ax.scatter(mean, diff, s=1.2, c=INK, alpha=0.4, lw=0)
    for v, ls, lab in ((md, "-", f"bias {md:+.0f}"), (md + 1.96 * sd, (0, (3, 1.6)), f"+1.96 SD {md + 1.96 * sd:+.0f}"),
                       (md - 1.96 * sd, (0, (3, 1.6)), f"−1.96 SD {md - 1.96 * sd:+.0f}")):
        ax.axhline(v, color=ACCENT if ls != "-" else INK, lw=0.7, ls=ls)
        ax.text(mean.max(), v + 2, lab, fontsize=4.8, ha="right", va="bottom", color=ACCENT if ls != "-" else INK)
    ax.set_xlabel("mean of inflow and outflow (mL min$^{-1}$)")
    ax.set_ylabel("ICA − (A1 + M1 + PComm) (mL min$^{-1}$)")
    simulated_tag(fig, W)
    save(fig, out, "fig7b_bland_altman_simulated", written)

    # c: AutoQC flag rate per vessel
    W, H = 52.0, 52.0
    fig = figure(W, H)
    ax = ax_mm(fig, 16, 4, 32, 38)
    vessels = ["ICA", "VA", "BA", "M1", "A1", "P1", "PComm", "M2 / A2 / P2", "sinuses"]
    rate = np.array([3, 9, 5, 7, 11, 13, 22, 26, 6], float) + rng.normal(0, 0.8, len(vessels))
    y = np.arange(len(vessels))[::-1]
    ax.barh(y, rate, color=ACCENT, alpha=0.75, height=0.62, lw=0)
    for yy, r_ in zip(y, rate):
        ax.text(r_ + 0.6, yy, f"{r_:.0f} %", fontsize=4.8, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(vessels, fontsize=5)
    ax.set_xlabel("scans flagged by AutoQC (%)")
    ax.set_xlim(0, 32)
    simulated_tag(fig, W)
    save(fig, out, "fig7c_autoqc_flag_rate_simulated", written)
    return written


FIGS = {"fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6, "fig7": fig7}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGS.items():
        if a.only and name not in a.only:
            continue
        paths = fn(a.cache, a.out)
        sheet(paths, a.out / f"{name}_sheet.png", cols=2)
        for p in paths:
            print(p)


if __name__ == "__main__":
    main()
