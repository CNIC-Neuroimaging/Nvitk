"""Circle-of-Willis schematic (vector asset for the NeuroVasQ figures), in three versions.

- ``cow``: the circle as eICAB labels it: ICAs, A1 (with a short A2 stub), AComm, M1, PComm, P1,
  P2 and basilar;
- ``cow_distal``: plus the distal segments the refinement grows (A2, two M2 trunks per side, longer
  P2);
- ``cow_distal_sinuses``: plus the four venous sinuses NeuroVasQ measures (superior sagittal,
  straight, left and right transverse), drawn posterior to the circle.

Basal view, anterior up, patient right on the image left (as the 2D images of the figures). The
colours are the figures' vessel palette (:mod:`vessel_palette`, the eICAB colour of each vessel;
right side lighter). Each vessel is its own path, named by its label (``gid``), so it is a
separate object in Illustrator.

Run with any Python that has matplotlib (the nvitk environment)::

    python scripts/anim/paper_cow_icon.py --out <folder>

Writes ``<version>.svg`` / ``.pdf`` / ``.png`` (transparent, 4000 px wide) and the same with a
``_labels`` suffix (vessel names as live text).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

from vessel_palette import NEUROVASQ_COLORS as C  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42})

CX = 300.0      # midline (drawing units, y down; 1 unit = 0.1 mm at the native size)
LW = 14.0       # vessel stroke width (units)
UNIT_MM = 0.1
INK = "#1B1D23"

# --- right half (image left); the left half is the mirror. Each entry: label id per side, cubic
#     Bézier control points (x, y), drawn in list order (later on top).
#     ids: (right, left) in the NeuroVasQ label table.
T = (160.0, 190.0)    # ICA terminus
JA = (273.0, 72.0)    # A1 / AComm / A2 junction
JP = (214.0, 322.0)   # PComm / P1 / P2 junction
BT = (300.0, 352.0)   # basilar tip

BASE = [
    ("PCA P2", (22, 21), [JP, (186, 350), (163, 390), (157, 432)]),
    ("PComm", (11, 10), [(167, 196), (198, 236), (214, 272), JP]),
    ("PCA P1", (9, 8), [BT, (297, 302), (254, 292), JP]),
    ("MCA M1", (7, 6), [T, (120, 190), (84, 176), (54, 148)]),
    ("ACA A1", (5, 4), [T, (204, 150), (250, 112), JA]),
    ("ACA A2 stub", (5, 4), [JA, (275, 62), (276, 54), (276, 44)]),
    ("ICA", (2, 1), [T, (218, 188), (266, 220), (236, 246)]),
]
DISTAL = [
    ("PCA P2 distal", (22, 21), [(157, 432), (152, 472), (162, 508), (186, 536)]),
    ("MCA M2 superior", (20, 19), [(54, 148), (36, 130), (22, 104), (16, 70)]),
    ("MCA M2 inferior", (20, 19), [(54, 148), (30, 158), (10, 176), (-6, 204)]),
    ("ACA A2", (18, 17), [JA, (276, 30), (270, -10), (256, -52)]),
]
MIDLINE = [
    ("BA", 3, [BT, (300, 400), (300, 450), (300, 492)]),
    ("AComm", 12, [JA, (279, 101), (321, 101), (2 * CX - JA[0], JA[1])]),
]
TORCULA = (300.0, 650.0)
SINUSES_HALF = [("TS", (34, 33), [TORCULA, (240, 654), (180, 640), (146, 598)])]
SINUSES_MID = [
    ("StrS", 32, [(300, 566), (300, 594), (300, 622), TORCULA]),
    ("SSS", 31, [TORCULA, (300, 678), (300, 706), (300, 738)]),
]

LABELS_BASE = [  # (text, x, y, ha) for the right half; mirrored for the left (except midline)
    ("ICA", 262, 262, "center"), ("A1", 196, 128, "right"), ("M1", 92, 206, "center"),
    ("PComm", 186, 268, "right"), ("P1", 257, 334, "center"), ("P2", 160, 372, "right"),
]
LABELS_MID = [("AComm", 300, 124, "center"), ("BA", 314, 470, "left")]
LABELS_DISTAL = [("A2", 252, -10, "right"), ("M2", 8, 128, "right"), ("M2", -6, 230, "center")]
LABELS_SIN = [("TS", 206, 672, "center")]
LABELS_SIN_MID = [("StrS", 314, 596, "left"), ("SSS", 314, 714, "left")]

VERSIONS = {
    "cow": {"distal": False, "sinuses": False},
    "cow_distal": {"distal": True, "sinuses": False},
    "cow_distal_sinuses": {"distal": True, "sinuses": True},
}


def mirror(pts):
    return [(2 * CX - x, y) for x, y in pts]


def segments(distal: bool, sinuses: bool) -> list[tuple[str, str, list]]:
    """(gid, colour, control points) in drawing order."""
    out: list = []
    if sinuses:
        for name, (r, l), pts in SINUSES_HALF:
            out += [(f"R {name}", C[r], pts), (f"L {name}", C[l], mirror(pts))]
        out += [(name, C[i], pts) for name, i, pts in SINUSES_MID]
    out.append(("BA", C[3], MIDLINE[0][2]))
    groups = BASE[:]
    if distal:  # distal pieces under their parents; A2 replaces the stub
        p2, pcomm, p1, m1, a1, _stub, ica = BASE
        p2d, m2s, m2i, a2 = DISTAL
        groups = [p2d, p2, pcomm, p1, m2s, m2i, m1, a2, a1, ica]
    for name, (r, l), pts in groups:
        out += [(f"R {name}", C[r], pts), (f"L {name}", C[l], mirror(pts))]
    out.append(("AComm", C[12], MIDLINE[1][2]))
    return out


def labels(distal: bool, sinuses: bool) -> list[tuple[str, float, float, str]]:
    def both(items):
        res = []
        for t, x, y, ha in items:
            res.append((t, x, y, ha))
            res.append((t, 2 * CX - x, y, {"right": "left", "left": "right"}.get(ha, ha)))
        return res

    out = both(LABELS_BASE) + LABELS_MID
    if distal:
        out += both(LABELS_DISTAL)
    if sinuses:
        out += both(LABELS_SIN) + LABELS_SIN_MID
    return out


def draw(version: str, spec: dict, with_labels: bool, out: Path, png_px: int) -> list[Path]:
    segs = segments(spec["distal"], spec["sinuses"])
    labs = labels(spec["distal"], spec["sinuses"]) if with_labels else []
    pts = np.array([p for _, _, ps in segs for p in ps], float)
    x0, y0 = pts.min(0) - LW
    x1, y1 = pts.max(0) + LW
    if with_labels:
        x0, x1 = x0 - 30, x1 + 30
        y0 -= 26
        y1 += 4
    m = 6.0
    x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
    w_in, h_in = (x1 - x0) * UNIT_MM / 25.4, (y1 - y0) * UNIT_MM / 25.4
    pt_per_unit = UNIT_MM / 25.4 * 72
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.axis("off")
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]
    for gid, col, ps in segs:
        patch = PathPatch(MPath(ps, codes), fill=False, ec=col, lw=LW * pt_per_unit, capstyle="round",
                          joinstyle="round")
        patch.set_gid(gid.replace(" ", "_"))
        ax.add_patch(patch)
    fs = 26 * pt_per_unit  # label size: 2.6 mm cap-to-descender at the native size
    for t, x, y, ha in labs:
        ax.text(x, y, t, fontsize=fs, ha=ha, va="center", color=INK)
    if with_labels:
        ax.text(x0 + 8, y0 + 8, "R", fontsize=fs, fontweight="bold", ha="left", va="top", color=INK)
        ax.text(x1 - 8, y0 + 8, "L", fontsize=fs, fontweight="bold", ha="right", va="top", color=INK)
    stem = out / (version + ("_labels" if with_labels else ""))
    paths = []
    for ext in ("svg", "pdf", "png"):
        p = stem.with_suffix("." + ext)
        kw = {"dpi": png_px / w_in} if ext == "png" else {}
        fig.savefig(p, transparent=True, **kw)
        paths.append(p)
    plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("media/paper_figures/cow_icon"))
    ap.add_argument("--png-px", type=int, default=4000, help="PNG width in pixels")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for v, spec in VERSIONS.items():
        for lab in (False, True):
            for p in draw(v, spec, lab, a.out, a.png_px):
                print(p)


if __name__ == "__main__":
    main()
