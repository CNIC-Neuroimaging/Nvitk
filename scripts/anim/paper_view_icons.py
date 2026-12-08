"""View icons for the NeuroVasQ figures: a brain seen axially, coronally and sagittally.

Each icon is the brain silhouette in that view (pink, with sulci), plus, in two styles:

- ``eye``: an eye glyph on the side the view is taken from, and a small axis triad (as the
  hand-made icons of the first figure drafts);
- ``axes``: the two in-plane anatomical directions as labelled arrows (R / A / S), matching the
  orientation of the figures' 2D images (radiological: patient right on the image left; sagittal
  with anterior on the left).

Run with the nvitk environment (matplotlib, scipy)::

    python scripts/anim/paper_view_icons.py --out <folder>

Writes ``view_<axial|coronal|sagittal>_<eye|axes>.{svg,pdf,png}`` (transparent PNG, 1200 px wide)
and ``view_<view>_plain`` (the brain alone).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import splev, splprep

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42})

FILL = "#F4A7AC"
FILL_DARK = "#E9868F"   # cerebellum / brainstem
SULCUS = "#D9707B"
RIM = "#E27F89"
INK = "#1B1D23"
SIZE_MM = 14.0  # native icon height


def smooth_closed(pts, n=400):
    p = np.asarray(pts, float)
    tck, _ = splprep([np.r_[p[:, 0], p[0, 0]], np.r_[p[:, 1], p[0, 1]]], s=0, per=True)
    x, y = splev(np.linspace(0, 1, n), tck)
    return np.c_[x, y]


def smooth_open(pts, n=80):
    p = np.asarray(pts, float)
    k = min(3, len(p) - 1)
    tck, _ = splprep([p[:, 0], p[:, 1]], s=0, k=k)
    x, y = splev(np.linspace(0, 1, n), tck)
    return np.c_[x, y]


def mirror_half(half):
    """Outline from its image-left half (listed from the top midline point, anticlockwise)."""
    h = np.asarray(half, float)
    other = h[::-1].copy()
    other[:, 0] *= -1
    return np.r_[h, other[1:-1]] if np.isclose(h[-1, 0], 0) else np.r_[h, other]


# --- silhouettes (unit box about ±1, y up)
AXIAL_HALF = [(0.0, 0.88), (-0.22, 1.0), (-0.47, 0.94), (-0.66, 0.72), (-0.76, 0.38), (-0.79, 0.0),
              (-0.76, -0.40), (-0.64, -0.74), (-0.41, -0.95), (-0.17, -1.0), (0.0, -0.92)]
CORONAL_HALF = [(0.0, 0.74), (-0.26, 0.90), (-0.56, 0.82), (-0.78, 0.54), (-0.88, 0.14), (-0.86, -0.20),
                (-0.74, -0.44), (-0.54, -0.54), (-0.36, -0.46), (-0.20, -0.32), (0.0, -0.30)]
SAG_CEREBRUM = [(-0.96, 0.08), (-0.88, 0.48), (-0.58, 0.78), (-0.12, 0.88), (0.36, 0.79), (0.74, 0.52),
                (0.95, 0.14), (0.90, -0.12), (0.66, -0.26), (0.30, -0.24), (-0.02, -0.36), (-0.32, -0.46),
                (-0.62, -0.42), (-0.84, -0.22)]
SAG_CEREBELLUM = [(0.30, -0.26), (0.62, -0.24), (0.84, -0.34), (0.80, -0.56), (0.56, -0.70), (0.32, -0.62),
                  (0.22, -0.44)]
SAG_STEM = [(0.06, -0.30), (0.24, -0.34), (0.24, -0.60), (0.20, -0.98), (0.06, -0.98), (0.04, -0.60)]


def sulci(rng, outline, n, length=0.40, margin=0.05, bend=1.1, gap=0.085, mid=None):
    """Short curling sulcus curves inside *outline*, kept *gap* apart (and *mid* away from the
    midline when the pattern is mirrored)."""
    path = MPath(outline)
    lo, hi = outline.min(0), outline.max(0)
    out: list = []
    tries = 0
    while len(out) < n and tries < 20000:
        tries += 1
        p0 = lo + rng.random(2) * (hi - lo)
        if mid is not None and (p0[0] > -mid):
            continue
        if not path.contains_point(p0, radius=-margin):
            continue
        ang = rng.uniform(0, 2 * np.pi)
        turn = rng.choice([-1, 1])
        pts = [p0]
        for k in range(5):
            if k == 2 and rng.random() < 0.5:
                turn = -turn  # S-shaped
            ang += turn * rng.uniform(0.3, bend)
            pts.append(pts[-1] + length / 5 * np.array([np.cos(ang), np.sin(ang)]))
        c = smooth_open(pts, 40)
        if mid is not None and c[:, 0].max() > -mid * 0.5:
            continue
        if any(np.min(np.linalg.norm(c[:, None] - o[None], axis=2)) < gap for o in out):
            continue
        out.append(c)
    return out


def brain(ax, view: str, seed: int = 7):
    rng = np.random.default_rng(seed)
    lw_s = 0.45
    if view in ("axial", "coronal"):
        outline = smooth_closed(mirror_half(AXIAL_HALF if view == "axial" else CORONAL_HALF))
        body = PathPatch(MPath(outline), fc=FILL, ec=RIM, lw=0.5, zorder=1)
        ax.add_patch(body)
        for s in sulci(rng, outline, 17 if view == "axial" else 14, mid=0.09):
            for sx in (s, s * [-1, 1]):  # mirror-symmetric hemispheres
                ln, = ax.plot(sx[:, 0], sx[:, 1], color=SULCUS, lw=lw_s, solid_capstyle="round", zorder=2)
                ln.set_clip_path(body)
        if view == "axial":
            fiss = np.array([[0, 0.90], [0, -0.92]])
        else:
            fiss = np.array([[0, 0.76], [0, 0.0]])
            stem = smooth_closed([(-0.15, -0.18), (0.0, -0.14), (0.15, -0.18), (0.11, -0.62), (0.09, -0.92),
                                  (0.0, -0.95), (-0.09, -0.92), (-0.11, -0.62)], 160)
            ax.add_patch(PathPatch(MPath(stem), fc=FILL_DARK, ec=RIM, lw=0.4, zorder=0.8))
        ax.plot(fiss[:, 0], fiss[:, 1], color=SULCUS, lw=0.7, zorder=2.5, solid_capstyle="round")
    else:
        stem = smooth_closed(SAG_STEM, 150)
        ax.add_patch(PathPatch(MPath(stem), fc=FILL_DARK, ec=RIM, lw=0.4, zorder=0.8))
        cb = smooth_closed(SAG_CEREBELLUM, 200)
        cbp = PathPatch(MPath(cb), fc=FILL_DARK, ec=RIM, lw=0.4, zorder=0.9)
        ax.add_patch(cbp)
        for k in range(6):  # folia
            yy = -0.30 - 0.065 * k
            xs = np.linspace(0.2, 0.9, 30)
            ln, = ax.plot(xs, yy - 0.05 * np.sin((xs - 0.2) * 3.2), color=SULCUS, lw=0.35, zorder=1)
            ln.set_clip_path(cbp)
        outline = smooth_closed(SAG_CEREBRUM)
        body = PathPatch(MPath(outline), fc=FILL, ec=RIM, lw=0.5, zorder=1.2)
        ax.add_patch(body)
        for s in sulci(rng, outline, 26):
            ln, = ax.plot(s[:, 0], s[:, 1], color=SULCUS, lw=lw_s, solid_capstyle="round", zorder=2)
            ln.set_clip_path(body)
        sylv = smooth_open([(-0.52, -0.22), (-0.20, -0.06), (0.10, 0.04), (0.30, 0.14)])
        ax.plot(sylv[:, 0], sylv[:, 1], color=SULCUS, lw=0.7, zorder=2.5, solid_capstyle="round")
        cen = smooth_open([(0.02, 0.86), (-0.04, 0.55), (0.04, 0.32), (0.00, 0.10)])
        ln, = ax.plot(cen[:, 0], cen[:, 1], color=SULCUS, lw=0.6, zorder=2.5, solid_capstyle="round")
        ln.set_clip_path(body)


def eye(ax, xy, direction, size=0.40, lw=0.8):
    """Profile eye at *xy* looking along *direction* (unit vector): lids opening toward the
    target, a cornea arc and the pupil."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    c = np.asarray(xy, float)
    apex = c - d * size * 0.55
    tip1 = c + d * size * 0.45 + n * size * 0.55
    tip2 = c + d * size * 0.45 - n * size * 0.55
    ax.plot(*np.c_[tip1, apex, tip2], color=INK, lw=lw, solid_joinstyle="miter", solid_capstyle="butt",
            zorder=6)
    t = np.linspace(-1.05, 1.05, 30)
    r = size * 0.42
    arc = c + d * size * 0.02 + (np.outer(np.cos(t), d) + np.outer(np.sin(t), n)) * r
    ax.plot(arc[:, 0], arc[:, 1], color=INK, lw=lw * 0.75, zorder=6)
    ax.add_patch(Circle(c + d * size * 0.05, size * 0.16, color=INK, zorder=6))


def triad(ax, xy, axes2d, size=0.36, lw=0.6):
    """Origin dot and three axis arrows (2D directions of x, y, z)."""
    o = np.asarray(xy, float)
    ax.add_patch(Circle(o, size * 0.09, color=INK, zorder=6))
    for v in axes2d:
        v = np.asarray(v, float)
        ax.add_patch(FancyArrowPatch(o, o + v * size, arrowstyle="-|>", mutation_scale=3.2, lw=lw, color=INK,
                                     shrinkA=0, shrinkB=0, zorder=6))


def dir_arrows(ax, origin, items, size=0.40, fs=5.0):
    """Labelled anatomical direction arrows: items = [(unit vector, label)]."""
    o = np.asarray(origin, float)
    for v, lab in items:
        v = np.asarray(v, float)
        ax.add_patch(FancyArrowPatch(o, o + v * size, arrowstyle="-|>", mutation_scale=3.6, lw=0.6, color=INK,
                                     shrinkA=0, shrinkB=0, zorder=6))
        ax.text(*(o + v * (size + 0.13)), lab, fontsize=fs, fontweight="bold", color=INK, ha="center",
                va="center", zorder=6)


VIEWS = {
    # eye position and look direction; triad (x, y, z) in 2D; anatomical in-plane arrows
    "axial": {"eye": ((0.0, 1.36), (0, -1)), "triad": ((0.86, -1.02), [(1, 0), (0, 1), (-0.6, -0.45)]),
              "dirs": ((-0.98, -1.0), [((-1, 0), "R"), ((0, 1), "A")])},
    "coronal": {"eye": ((-1.10, -0.86), (0.78, 0.62)), "triad": ((0.92, 0.88), [(1, 0), (0, 1), (-0.6, -0.45)]),
                "dirs": ((-1.06, -0.90), [((-1, 0), "R"), ((0, 1), "S")])},
    "sagittal": {"eye": ((1.30, 0.30), (-1, 0)), "triad": ((-0.95, -0.86), [(1, 0), (0, 1), (-0.6, -0.45)]),
                 "dirs": ((-0.98, -0.95), [((-1, 0), "A"), ((0, 1), "S")])},
}


def render(view: str, style: str, out: Path, png_px: int) -> list[Path]:
    fig = plt.figure(figsize=(1, 1))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_aspect("equal")
    ax.axis("off")
    brain(ax, view)
    v = VIEWS[view]
    if style == "eye":
        eye(ax, *v["eye"])
        triad(ax, *v["triad"])
    elif style == "axes":
        dir_arrows(ax, *v["dirs"])
    ax.autoscale_view()
    ax.relim()
    # fit the canvas to the drawing
    fig.canvas.draw()
    bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    x0, y0, x1, y1 = bb.x0, bb.y0, bb.x1, bb.y1
    pad = 0.06
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    w, h = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad
    scale = SIZE_MM / 25.4 / 2.2  # inches per unit (≈ the brain's 2-unit height at SIZE_MM)
    fig.set_size_inches(w * scale, h * scale)
    stem = out / f"view_{view}_{style}"
    paths = []
    for ext in ("svg", "pdf", "png"):
        p = stem.with_suffix("." + ext)
        kw = {"dpi": png_px / (w * scale)} if ext == "png" else {}
        fig.savefig(p, transparent=True, **kw)
        paths.append(p)
    plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("media/paper_figures/view_icons"))
    ap.add_argument("--png-px", type=int, default=1200)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for view in VIEWS:
        for style in ("eye", "axes", "plain"):
            for p in render(view, style, a.out, a.png_px):
                print(p)


if __name__ == "__main__":
    main()
