"""Fig. 1 of the NeuroVasQ paper: the two processing branches, on one example subject.

Layout (183 mm wide, Nature Portfolio specs from :mod:`paper_figures`): two parallel rows sharing
four columns, so every step of the 4D-flow branch sits under its TOF counterpart.

=====  ==============  ======================  ==========================  ==========================
row    1 acquisition   2 angiographic views    3 segmentation              4 measurements
=====  ==============  ======================  ==========================  ==========================
a TOF  3D TOF render   axial/coronal/sagittal  i eICAB labels,             iii morphometrics per
                       MIPs                    ii refinement + distal      vessel: calibre, shape,
                                               growth                      lesions, variants
b 4D   magnitude, the  i background-corrected  iii label transfer, lumen   iv hemodynamics: per
flow   three velocity  CD angiogram, same      segmentation; velocity      vessel (plane, Q(t), PI,
       encodings,      three MIPs              on the mask                 RI) and per tree (PI(d) →
       cardiac frames                                                      PITC, delay(d) → PWV)
=====  ==============  ======================  ==========================  ==========================

Step **b ii** (rigid TOF → CD registration) bridges the two rows in column 3: it is where the TOF
labels enter the 4D-flow branch. Per-vessel measurements use the same vessel (left ICA) in both rows.

The 3D tiles are the animations' keyframes (``--paper --keyframes``); the 2D images are drawn from
the subject's NIfTI files, cached in ``<out>/fig1_inputs.npz`` so later runs need only the cache.

Run in the nvitk environment (nibabel, matplotlib, Pillow)::

    python scripts/anim/paper_fig1_overview.py --keyframes media/paper_keyframes \\
        --nifti <nifti root>/<subject> --seg <results>/<subject>/neurovasq/stage4_4dflow_segmentation/seg_4dflow.nii.gz

Writes ``<out>/figure1_pipeline_overview.{pdf,svg,png}`` (SVG keeps the text as text, for Illustrator).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

import paper_figures as pf  # noqa: E402  (rcParams, plot helpers)
from vessel_palette import NEUROVASQ_COLORS  # noqa: E402

plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})

HERE = Path(__file__).resolve().parent
MM = pf.MM
INK, INK_SOFT, GHOST = pf.INK, pf.INK_SOFT, pf.GHOST
C4D = "#2B6CB0"   # 4D flow branch accent (blue)
CTOF = "#C26A0A"  # TOF branch accent (orange)

W, H = 183.0, 142.0
CX = (1.0, 33.5, 87.0, 134.0)   # column left edges (mm): acquisition, views, segmentation, measurements
CW = (29.5, 50.5, 44.0, 48.0)
RA = (9.0, 58.0)                # row a (TOF) content band, top/bottom (mm)
RB = (80.0, 141.0)              # row b (4D flow); the gap holds step b ii


# ---------------------------------------------------------------------------------------------
# input images (cached)
# ---------------------------------------------------------------------------------------------

def _canon(path: Path):
    import nibabel as nib

    img = nib.as_closest_canonical(nib.load(str(path)))
    return img, np.asarray(img.dataobj, dtype=np.float32)


def _crop(a: np.ndarray, frac: float = 0.06, pad: int = 3) -> tuple[slice, slice]:
    m = a > frac * np.nanpercentile(a, 99.5)
    ys, xs = np.nonzero(m)
    return (slice(max(ys.min() - pad, 0), ys.max() + pad + 1), slice(max(xs.min() - pad, 0), xs.max() + pad + 1))


def build_inputs(nifti: Path, seg_path: Path, hemo_npz: Path) -> dict:
    """2D arrays for panel a, in display orientation (rows top→bottom, radiological columns)."""
    import nibabel as nib

    out: dict = {}
    # --- TOF: MIPs, rows = superior/anterior first, columns = patient right first
    tof_img, tof = _canon(nifti / "TOF" / "TOF.nii.gz")
    zx, zy, zz = (float(z) for z in tof_img.header.get_zooms()[:3])
    ax_ = tof.max(2).T[::-1, ::-1]          # (y, x): anterior up, right on the left
    co = tof.max(1).T[::-1, ::-1]           # (z, x)
    sa = tof.max(0).T[::-1, ::-1]           # (z, y): anterior on the left
    for k, a, (dr, dc) in (("tof_ax", ax_, (zy, zx)), ("tof_co", co, (zz, zx)), ("tof_sa", sa, (zz, zy))):
        rs, cs = _crop(a)
        out[k] = a[rs, cs]
        out[k + "_px"] = np.array([dr, dc])
    out["tof_zooms"] = np.array([zx, zy, zz])

    # --- 4D flow
    flow = nifti / "4DFlow"
    mags, phs = [], {}
    for enc in ("RL", "AP", "FH"):
        mags.append(_canon(next((flow / enc).glob("*_m.nii.gz")))[1])
        ph_img, phs[enc] = _canon(next((flow / enc).glob("*_ph.nii.gz")))
    zooms = [float(z) for z in ph_img.header.get_zooms()[:3]]
    mbar = np.mean([m.mean(3) for m in mags], axis=0)
    seg = np.asarray(nib.as_closest_canonical(nib.load(str(seg_path))).dataobj)
    art = (seg > 0) & (seg < 30)
    z = int(np.argmax(art.sum((0, 1))))
    h = np.load(hemo_npz, allow_pickle=True)
    meta = json.loads(str(h["meta"]))
    names = meta["loc_names"]
    q = np.asarray(h["loc_flow"], float) * 60.0  # mL/min, (loc, t)
    k_sys = int(np.argmax(q[names.index("LICA")]))
    sl = lambda v: v[:, :, z].T[::-1, ::-1]  # noqa: E731  (y, x) like the TOF axial
    m2 = sl(mbar)
    rs, cs = _crop(m2, 0.12)
    out["mag"] = m2[rs, cs]
    for enc in ("RL", "AP", "FH"):
        out["ph_" + enc] = sl(phs[enc][..., k_sys])[rs, cs]
    out["flow_px"] = np.array([zooms[1], zooms[0]])
    out["flow_zooms"] = np.array(zooms)
    out["ph_lim"] = float(np.nanmax(np.abs(np.stack([phs[e] for e in phs]))))
    cd_img, cd = _canon(flow / "ComplexDifference_3D.nii.gz")
    cdm = cd.max(2).T[::-1, ::-1]
    out["cd_mip"] = cdm[rs, cs]
    for k, a, px in (("cd_co", cd.max(1).T[::-1, ::-1], (zooms[2], zooms[0])),
                     ("cd_sa", cd.max(0).T[::-1, ::-1], (zooms[2], zooms[1]))):
        r2, c2 = _crop(a, 0.08)
        out[k] = a[r2, c2]
        out[k + "_px"] = np.array(px)
    out["nt"] = int(meta["nt"])
    out["rr_s"] = float(meta["period_s"])
    out["k_sys"] = k_sys
    out["q"] = q
    out["loc_names"] = np.array(names)
    out["z_slice_mm"] = float(z * zooms[2])
    return out


# ---------------------------------------------------------------------------------------------
# drawing helpers (mm coordinates, origin top-left)
# ---------------------------------------------------------------------------------------------

class Canvas:
    def __init__(self):
        self.fig = plt.figure(figsize=(W * MM, H * MM))
        self.ov = self.fig.add_axes([0, 0, 1, 1], zorder=10)
        self.ov.set_xlim(0, W)
        self.ov.set_ylim(H, 0)
        self.ov.axis("off")
        self.ov.patch.set_alpha(0)
        self.under = self.fig.add_axes([0, 0, 1, 1], zorder=-10)
        self.under.set_xlim(0, W)
        self.under.set_ylim(H, 0)
        self.under.axis("off")

    def axes(self, x, y, w, h, **kw):
        ax = self.fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)
        return ax

    def text(self, x, y, s, size=6, weight="normal", color=INK, ha="left", va="top", **kw):
        return self.ov.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, **kw)

    def frame(self, x, y, w, h, color, dashed=False, fill=None, lw=0.6, r=1.6, layer="under"):
        ax = self.under if layer == "under" else self.ov
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", lw=lw,
                                    ec=color, fc=fill or "none", ls=(0, (3, 2)) if dashed else "-"))

    def arrow(self, pts, color=INK_SOFT, lw=0.6, head=True):
        pts = [tuple(p) for p in pts]
        for a, b in zip(pts[:-2], pts[1:-1]):
            self.ov.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, solid_capstyle="butt")
        self.ov.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>" if head else "-",
                                          mutation_scale=4.5, lw=lw, color=color, shrinkA=0, shrinkB=0))

    def badge(self, x, y, n, color):
        self.ov.add_patch(Circle((x, y), 1.55, color=color, lw=0))
        self.ov.text(x, y + 0.05, str(n), fontsize=5.5, fontweight="bold", color="white", ha="center", va="center")


def image(cv: Canvas, arr: np.ndarray, x, y, w, h, px=(1.0, 1.0), cmap="gray", vmin=None, vmax=None,
          align="center", dpi=600):
    """Draw *arr* (pixel size *px* mm, rows×cols) fitted inside the box, aspect kept; returns the
    drawn rect (x, y, w, h) in mm."""
    hh, ww = arr.shape[0] * px[0], arr.shape[1] * px[1]
    s = min(w / ww, h / hh)
    dw, dh = ww * s, hh * s
    dx = x + (w - dw) / 2 if align == "center" else x
    dy = y + (h - dh) / 2
    ax = cv.axes(dx, dy, dw, dh)
    ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="lanczos")
    ax.set_axis_off()
    return dx, dy, dw, dh


def keyframe_img(cv: Canvas, png: Path, x, y, w, h, dpi=600, margin=0.03, box=None):
    im = Image.open(png).convert("RGB")
    a = np.asarray(im.convert("L"))
    if box is None:
        ys, xs = np.nonzero(a < 246)
        box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    x0, y0, x1, y1 = box
    mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin)
    im = im.crop((max(x0 - mx, 0), max(y0 - my, 0), min(x1 + mx, im.width), min(y1 + my, im.height)))
    s = min(w / im.width, h / im.height)
    dw, dh = im.width * s, im.height * s
    target = (max(int(dw * MM * dpi), 1), max(int(dh * MM * dpi), 1))
    if target[0] < im.width:
        im = im.resize(target, Image.LANCZOS)
    ax = cv.axes(x + (w - dw) / 2, y + (h - dh) / 2, dw, dh)
    ax.imshow(np.asarray(im), interpolation="none", aspect="auto")
    ax.set_axis_off()
    return x + (w - dw) / 2, y + (h - dh) / 2, dw, dh


def kf(root: Path, scene: str, name: str) -> dict:
    return pf.Keyframes(root / scene)[name]


def views(cv: Canvas, ax_, co, sa, px_ax, px_co, px_sa, x, y, w, h, vmax, tag):
    """Axial MIP on the left, coronal over sagittal on the right, as on the scanner console."""
    wa = w * 0.60
    rx, ry, rw, rh = image(cv, ax_, x, y, wa, h, px_ax, vmax=vmax)
    cv.text(rx + 0.7, ry + 0.6, "R", size=5, color="white", weight="bold")
    cv.text(rx + rw - 0.6, ry + rh - 0.5, f"{tag}, axial", size=4.5, color="white", ha="right", va="bottom")
    bx, bw = x + wa + 1.4, w - wa - 1.4
    hh = (h - 5.0) / 2
    r1 = image(cv, co, bx, y, bw, hh, px_co, vmax=vmax)
    cv.text(r1[0] + r1[2] / 2, r1[1] + r1[3] + 0.4, "Coronal", size=4.5, ha="center")
    r2 = image(cv, sa, bx, y + hh + 3.4, bw, hh, px_sa, vmax=vmax)
    cv.text(r2[0] + r2[2] / 2, r2[1] + r2[3] + 0.4, "Sagittal", size=4.5, ha="center")


def step(cv: Canvas, x, y, n, title: str, detail: str, color: str):
    """Step badge (roman numeral), bold title and a grey detail line."""
    if n:
        cv.ov.add_patch(FancyBboxPatch((x, y + 0.15), 3.6 if len(n) > 2 else 2.9, 2.4,
                                       boxstyle="round,pad=0,rounding_size=1.1", fc=color, ec="none"))
        cv.text(x + (1.8 if len(n) > 2 else 1.45), y + 1.35, n, size=5, weight="bold", color="white",
                ha="center", va="center")
    dx = (4.4 if len(n) > 2 else 3.7) if n else 0.0
    cv.text(x + dx, y + 0.3, title, size=6, weight="bold")
    if detail:
        cv.text(x + dx, y + 2.75, detail, size=4.8, color=INK_SOFT, linespacing=1.1)


def mini_axes(ax, xlabel=None, ylabel=None):
    ax.tick_params(labelsize=4.5, length=1.0, pad=0.6, width=0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.4)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=4.8, labelpad=0.8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=4.8, labelpad=0.8)
    ax.patch.set_alpha(0)


def hbar(cv: Canvas, cb: dict, x, y, w, label):
    cax = cv.axes(x, y, w, 0.9)
    cax.imshow(np.linspace(0, 1, 256)[None, :], cmap=pf.ramp(cb["stops"]), aspect="auto")
    cax.set_xticks([0, 255], [f"{cb['lo']:g}", f"{cb['hi']:g}"])
    cax.set_yticks([])
    for s in cax.spines.values():
        s.set_visible(False)
    cax.tick_params(length=1.0, pad=0.6, labelsize=4.5)
    cv.text(x - 0.8, y + 0.45, label, size=4.5, ha="right", va="center")


# ---------------------------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------------------------

def compose(inp: dict, kroot: Path, out: Path, dpi: int) -> list[Path]:
    cv = Canvas()
    NP, EF, TM, HD = "NeuroVasQPipeline", "EicabFull", "TofMorphometrics", "FlowHemodynamics"
    L_ICA = NEUROVASQ_COLORS[1]

    for c, s in enumerate(("Acquisition", "Angiographic views", "Segmentation", "Measurements")):
        cv.text(CX[c] + CW[c] / 2, 0.2, s, size=5, color=INK_SOFT, ha="center")
        cv.ov.plot([CX[c], CX[c] + CW[c]], [2.6, 2.6], color=GHOST, lw=0.4)

    # ================================================================== a · morphometric branch (TOF)
    y0, y1 = RA
    tz = inp["tof_zooms"]
    cv.text(0, y0 - 4.4, "a", size=8, weight="bold")
    cv.text(4.0, y0 - 4.05, "Morphometric branch", size=7, weight="bold", color=CTOF)
    cv.text(31.0, y0 - 3.9, f"3D TOF MRA · {tz[0]:.2f} × {tz[1]:.2f} × {tz[2]:.2f} mm", size=5, color=INK_SOFT)
    cv.frame(CX[0] - 0.6, y0 - 0.8, CX[3] + CW[3] - CX[0] + 1.2, y1 - y0 + 1.6, CTOF, lw=0.5)

    # a1: 3D TOF
    x, w = CX[0], CW[0]
    step(cv, x, y0, "", "3D TOF MRA", "volume render", CTOF)
    keyframe_img(cv, kf(kroot, EF, "tof_mip")["png"], x, y0 + 6.0, w, y1 - y0 - 7.0, dpi=dpi)
    # a2: MIPs
    vmax = np.percentile(inp["tof_ax"], 99.8)
    views(cv, inp["tof_ax"], inp["tof_co"], inp["tof_sa"], inp["tof_ax_px"], inp["tof_co_px"], inp["tof_sa_px"],
          CX[1], y0 + 1.0, CW[1], y1 - y0 - 2.0, vmax, "MIP")
    # a3: i eICAB, ii refinement
    x, w = CX[2], CW[2]
    hh = (y1 - y0) / 2
    step(cv, x, y0, "i", "eICAB labels", "circle-of-Willis CNN", CTOF)
    keyframe_img(cv, kf(kroot, EF, "eicab_raw")["png"], x, y0 + 5.6, w, hh - 6.0, dpi=dpi)
    step(cv, x, y0 + hh, "ii", "Refinement, distal growth", "half-maximum lumen, ICA to the floor,\n"
         "Frangi-tree growth, siphon cut", CTOF)
    keyframe_img(cv, kf(kroot, EF, "wb_pp")["png"], x, y0 + hh + 7.6, w, hh - 7.8, dpi=dpi)
    # a4: iii morphometrics, one vessel
    x, w = CX[3], CW[3]
    step(cv, x, y0, "iii", "Morphometrics, per vessel", "left ICA shown; every labelled vessel", CTOF)
    cells = [("Calibre", "inscribed sphere, cross-\nsection radius", kf(kroot, TM, "cross_sections")),
             ("Shape", "length, tortuosity,\ncurvature, angles", kf(kroot, TM, "curvature")),
             ("Lesions", "stenosis, dilation vs a\nrobust reference", kf(kroot, TM, "lesion")),
             ("Variants", "absent, hypoplastic,\nfetal PCA", kf(kroot, TM, "variants"))]
    gw, gh = (w - 1.6) / 2, (y1 - y0 - 6.2) / 2
    for i, (title, det, d) in enumerate(cells):
        cx, cy = x + (i % 2) * (gw + 1.6), y0 + 6.2 + (i // 2) * gh
        cv.text(cx, cy, title, size=5.5, weight="bold", color=CTOF)
        cv.text(cx, cy + 2.2, det, size=4.5, color=INK_SOFT, linespacing=1.05)
        keyframe_img(cv, d["png"], cx, cy + 6.4, gw, gh - 7.0, dpi=dpi, margin=0.0)
    d = kf(kroot, TM, "curvature")
    hbar(cv, d["data"]["colorbar"], x + w - 7.0, y0 + 6.2 + 0.3, 6.5, "κ (mm$^{-1}$)")

    # ================================================================== bridge · b ii registration
    x, w = CX[2], CW[2]
    by0, by1 = RA[1] + 3.2, RB[0] - 6.0
    step(cv, x, by0 + 0.6, "ii", "Rigid registration", "TOF onto the CD angiogram\n(6 DOF); TOF labels follow", C4D)
    rx, ry, rw, rh = keyframe_img(cv, kf(kroot, NP, "registered")["png"], x + w * 0.52, by0, w * 0.48,
                                  by1 - by0, dpi=dpi)
    xm = rx + rw / 2
    cv.arrow([(xm, RA[1] + 0.9), (xm, ry + 0.2)], color=CTOF, lw=0.7)
    cv.arrow([(xm, ry + rh - 0.2), (xm, RB[0] - 0.9)], color=C4D, lw=0.7)
    cv.text(xm + 1.0, RA[1] + 1.0, "TOF + labels", size=4.5, color=CTOF)
    # the fixed image comes from b i
    gx = CX[2] - 1.6
    cv.arrow([(gx, RB[0] - 0.9), (gx, ry + rh * 0.72), (rx - 0.4, ry + rh * 0.72)], color=C4D, lw=0.6)
    cv.text(gx - 0.8, ry + rh * 0.72 + 1.4, "fixed:\nCD", size=4.5, color=C4D, ha="right", linespacing=1.0)

    # ================================================================== b · hemodynamic branch (4D flow)
    y0, y1 = RB
    fz, nt = inp["flow_zooms"], int(inp["nt"])
    cv.text(0, y0 - 4.4, "b", size=8, weight="bold")
    cv.text(4.0, y0 - 4.05, "Hemodynamic branch", size=7, weight="bold", color=C4D)
    cv.text(31.0, y0 - 3.9, f"4D flow MRI · {fz[0]:.2f} × {fz[1]:.2f} × {fz[2]:.2f} mm", size=5, color=INK_SOFT)
    cv.frame(CX[0] - 0.6, y0 - 0.8, CX[3] + CW[3] - CX[0] + 1.2, y1 - y0 + 1.6, C4D, lw=0.5)

    # b1: magnitude, three encodings, cardiac frames
    x, w = CX[0], CW[0]
    step(cv, x, y0, "", "4D flow MRI", "magnitude + three phase encodings", C4D)
    m = inp["mag"]
    iy, ih, mw = y0 + 6.6, 21.0, 19.0
    mx0 = x + 1.0
    for k in (2, 1):
        cv.under.add_patch(Rectangle((mx0 + 1.1 * k, iy - 1.1 * k), mw, ih, fc="#3A3D44", ec="white", lw=0.4))
    rx, ry, rw, rh = image(cv, m, mx0, iy, mw, ih, inp["flow_px"], vmax=np.percentile(m, 99.7))
    cv.text(rx + 0.7, ry + 0.6, "R", size=5, color="white", weight="bold")
    cv.text(rx + rw / 2, ry + rh + 0.5, "Magnitude $\\bar{M}$", size=4.8, ha="center")
    lim = float(inp["ph_lim"])
    spd = np.sqrt(sum(inp["ph_" + e] ** 2 for e in ("RL", "AP", "FH")))
    ys, xs = np.nonzero(spd > np.percentile(spd, 99.7))
    cy, cx = int(np.median(ys)), int(np.median(xs))
    hh = int(0.30 * m.shape[0])
    zr = slice(max(cy - hh, 0), min(cy + hh, m.shape[0]))
    zc = slice(max(cx - hh, 0), min(cx + hh, m.shape[1]))
    sx, sy = rw / m.shape[1], rh / m.shape[0]
    cv.ov.add_patch(Rectangle((rx + zc.start * sx, ry + zr.start * sy), (zc.stop - zc.start) * sx,
                              (zr.stop - zr.start) * sy, fill=False, ec="#F2C14E", lw=0.5, ls=(0, (2, 1.2))))
    py, pw = iy + ih + 4.0, (w - 2.0) / 3
    for i, enc in enumerate(("RL", "AP", "FH")):
        r = image(cv, inp["ph_" + enc][zr, zc], x + i * (pw + 1.0), py, pw, pw, inp["flow_px"], vmin=-lim, vmax=lim)
        cv.ov.add_patch(Rectangle(r[:2], r[2], r[3], fill=False, ec="#F2C14E", lw=0.5, ls=(0, (2, 1.2))))
        cv.text(r[0] + r[2] / 2, r[1] + r[3] + 0.4, f"$v_{{{enc}}}$", size=5, ha="center")
    cv.text(x, py + pw + 3.4, f"velocity at peak systole, ±{lim:.0f} cm s$^{{-1}}$", size=4.5, color=INK_SOFT)
    ty = py + pw + 8.2
    cv.ov.plot([x + 0.5, x + w - 0.5], [ty, ty], color=INK_SOFT, lw=0.4)
    ks = int(inp["k_sys"])
    for k in range(nt):
        tx = x + 0.5 + (k + 0.5) / nt * (w - 1.0)
        cv.ov.add_patch(Circle((tx, ty), 0.45 if k != ks else 0.7, fc=C4D if k != ks else "white",
                               ec=C4D, lw=0.5, zorder=5))
    cv.text(x, ty + 1.3, f"{nt} frames over one cardiac cycle\n(RR {inp['rr_s'] * 1000:.0f} ms); "
            "open: frame shown", size=4.5, color=INK_SOFT, linespacing=1.1)
    # b2: i background correction, CD angiogram
    x, w = CX[1], CW[1]
    step(cv, x, y0, "i", "Velocity field, CD angiogram", "static-tissue background correction;\n"
         "complex difference (CD) from $\\bar{M}$ and |v|", C4D)
    cvmax = np.percentile(inp["cd_mip"], 99.8)
    views(cv, inp["cd_mip"], inp["cd_co"], inp["cd_sa"], inp["flow_px"], inp["cd_co_px"], inp["cd_sa_px"],
          x, y0 + 8.0, w, y1 - y0 - 9.0, cvmax, "CD MIP")
    # b3: iii label transfer + lumen, velocity on the mask
    x, w = CX[2], CW[2]
    hh = (y1 - y0) / 2
    step(cv, x, y0, "iii", "Label transfer, lumen", "TOF labels seed per-vessel thresholds\n"
         "on CD, region growing, distal flood", C4D)
    keyframe_img(cv, kf(kroot, NP, "final")["png"], x, y0 + 6.2, w, hh - 6.4, dpi=dpi)
    d = kf(kroot, HD, "velocity_systole")
    cv.text(x, y0 + hh + 0.2, "Velocity on the mask", size=5.5, weight="bold", color=C4D)
    cv.text(x, y0 + hh + 2.4, "peak systole; AP, RL, FH combined", size=4.5, color=INK_SOFT)
    keyframe_img(cv, d["png"], x, y0 + hh + 4.4, w, hh - 9.4, dpi=dpi)
    hbar(cv, d["data"]["colorbar"], x + w - 13.0, y1 - 3.4, 12.0, "speed (cm s$^{-1}$)")
    # b4: iv hemodynamics
    x, w = CX[3], CW[3]
    step(cv, x, y0, "iv", "Hemodynamics", "left ICA shown; every labelled vessel and tree", C4D)
    hh = (y1 - y0 - 6.0) / 2
    # per vessel
    vy = y0 + 6.0
    d = kf(kroot, HD, "loc_plane")
    q = d["data"]
    cv.text(x, vy, "Per vessel", size=5.5, weight="bold", color=C4D)
    cv.text(x, vy + 2.2, "plane normal to the\ncentreline; signed\nflow, every frame", size=4.5, color=INK_SOFT,
            linespacing=1.05)
    keyframe_img(cv, d["png"], x, vy + 7.6, w * 0.36, hh - 8.0, dpi=dpi)
    ax = cv.axes(x + w * 0.36 + 5.2, vy + 1.0, w * 0.64 - 5.6, hh - 9.4)
    fx, qq = np.asarray(q["frames_x"], float), np.asarray(q["q_ml_min"], float)
    ax.plot(np.r_[fx, fx[0] + 1], np.r_[qq, qq[0]], color=L_ICA, lw=0.7)
    ax.scatter(fx, qq, s=1.6, color=L_ICA, lw=0, zorder=3)
    ax.axhline(q["q_mean_ml_min"], color=INK_SOFT, lw=0.45, ls=(0, (2, 1.2)))
    kmax, kmin = int(np.argmax(qq)), int(np.argmin(qq))
    ax.annotate("", (fx[kmax], qq[kmax]), (fx[kmax], qq[kmin]),
                arrowprops=dict(arrowstyle="<->", lw=0.45, color=INK, mutation_scale=3, shrinkA=0, shrinkB=0))
    ax.annotate("", (fx[kmax], qq[kmin]), (fx[kmin], qq[kmin]),
                arrowprops=dict(arrowstyle="-", lw=0.35, color=GHOST, ls=(0, (1, 1)), shrinkA=0, shrinkB=0))
    ax.text(fx[kmax] - 0.06, qq[kmax] * 0.97, "max − min", fontsize=4.5, va="top", ha="right")
    ax.text(0.02, q["q_mean_ml_min"] * 1.03, "$\\bar{Q}$", fontsize=4.8, color=INK_SOFT, ha="left", va="bottom",
            transform=ax.get_yaxis_transform())
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    top = float(np.ceil(qq.max() / 50) * 50)
    ax.set_ylim(0, top)
    ax.set_yticks([0, top])
    mini_axes(ax, "cardiac cycle", "Q (mL min$^{-1}$)")
    cv.text(x + w * 0.36 + 1.0, vy + hh - 4.6,
            f"$\\bar{{Q}}$ {q['q_mean_ml_min']:.0f} mL min$^{{-1}}$ · area {q['area_mm2']:.1f} mm$^2$\n"
            f"PI {q['pi']:.2f} = (max − min) / $\\bar{{Q}}$ · RI {q['ri']:.2f}", size=4.6, linespacing=1.15)
    # per tree
    ty0 = vy + hh + 0.4
    cv.ov.plot([x, x + w], [ty0 - 0.6, ty0 - 0.6], color=GHOST, lw=0.4)
    d1, d2 = kf(kroot, HD, "pitc"), kf(kroot, HD, "pwv")
    cv.text(x, ty0, "Per tree", size=5.5, weight="bold", color=C4D)
    cv.text(x, ty0 + 2.2, "every station from the\nroot; PI coloured", size=4.5, color=INK_SOFT, linespacing=1.05)
    keyframe_img(cv, d1["png"], x, ty0 + 5.6, w * 0.36, hh - 9.4, dpi=dpi)
    hbar(cv, d1["data"]["colorbar"], x + 3.0, y1 - 3.4, 9.0, "PI")
    px0, pw2 = x + w * 0.36 + 5.2, w * 0.64 - 5.6
    ph = (hh - 9.0) / 2
    p = d1["data"]
    dd, pi, good = (np.asarray(p[k], float) for k in ("distance_mm", "pi", "good"))
    good = good.astype(bool)
    ax = cv.axes(px0, ty0 + 2.6, pw2, ph - 1.0)
    cb = p["colorbar"]
    ax.scatter(dd[~good], pi[~good], s=0.6, color=GHOST, lw=0)
    ax.scatter(dd[good], pi[good], s=0.9, c=pi[good], cmap=pf.ramp(cb["stops"]), vmin=cb["lo"], vmax=cb["hi"], lw=0)
    xs = np.array([0.0, np.nanmax(dd)])
    ax.plot(xs, p["intercept"] + p["slope_per_mm"] * xs, color="#7A1631", lw=0.6)
    ax.set_xlim(0, xs[1])
    ax.set_ylim(0, cb["hi"])
    ax.set_xticklabels([])
    mini_axes(ax, None, "PI")
    ax.text(0.02, 1.02, f"PITC {p['slope_per_mm'] * 100:+.2f} per 100 mm", transform=ax.transAxes, ha="left",
            va="bottom", fontsize=4.5, color="#7A1631")
    v = d2["data"]
    pp = np.asarray([[np.nan if e is None else e for e in r] for r in v["points"]], float)
    keep = np.isfinite(pp[:, 0]) & np.isfinite(pp[:, 1]) & (pp[:, 3] == 1)
    ax = cv.axes(px0, ty0 + ph + 3.0, pw2, ph - 0.6)
    ax.scatter(pp[keep, 0], pp[keep, 1] * 1e3, s=0.8, color="#2E86C1", lw=0)
    ax.plot(xs, (v["intercept_s"] + v["slope_s_per_mm"] * xs) * 1e3, color="#1D3A8A", lw=0.6)
    ax.set_xlim(0, xs[1])
    ax.set_ylim(-50, 150)
    ax.set_yticks([0, 100])
    mini_axes(ax, "distance from the root (mm)", "delay (ms)")
    ax.text(0.02, 0.96, f"PWV {v['pwv_m_s']:.1f} m s$^{{-1}}$", transform=ax.transAxes, ha="left", va="top",
            fontsize=4.5, color="#1D3A8A")

    # flow between columns (same row)
    for (yy0, yy1), col in ((RA, CTOF), (RB, C4D)):
        ym = yy0 + (yy1 - yy0) * 0.5
        for c in (1, 2, 3):
            cv.arrow([(CX[c - 1] + CW[c - 1] + 0.3, ym), (CX[c] - 0.3, ym)], color=col)

    out.mkdir(parents=True, exist_ok=True)
    stem = out / "figure1_pipeline_overview"
    paths = []
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 300})):
        pth = stem.with_suffix("." + ext)
        cv.fig.savefig(pth, facecolor="white", **kw)
        paths.append(pth)
    plt.close(cv.fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keyframes", type=Path, default=Path("media/paper_keyframes"))
    ap.add_argument("--out", type=Path, default=Path("media/paper_figures"))
    ap.add_argument("--nifti", type=Path, help="subject folder with 4DFlow/ and TOF/ (only to build the cache)")
    ap.add_argument("--seg", type=Path, help="seg_4dflow.nii.gz of the subject (slice choice; only for the cache)")
    ap.add_argument("--hemo", type=Path, default=HERE / "hemo_stages.npz")
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    cache = a.out / "fig1_inputs.npz"
    if a.nifti is not None:
        a.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **build_inputs(a.nifti, a.seg, a.hemo))
    if not cache.is_file():
        raise SystemExit(f"no {cache}: pass --nifti and --seg once to build it")
    inp = dict(np.load(cache, allow_pickle=True))
    for p in compose(inp, a.keyframes, a.out, a.dpi):
        print(p)


if __name__ == "__main__":
    main()
