"""Figure panels for the NeuroVasQ paper, composed from the animations' keyframes.

The four NeuroVasQ scenes (``eicab_full``, ``neurovasq_pipeline``, ``morpho``, ``hemo``) mark the
states worth a still with :meth:`gl_scene.GLScene.keyframe`; rendering them with
``--paper --keyframes DIR`` writes, per still, a 3840 × 2160 PNG of the 3D layer (no text) and a
JSON sidecar (colour key, labels projected to pixels, camera, and the numbers behind the scene's
plots). This script lays those out as journal figures:

- 183 mm wide (two columns), at most 170 mm tall (Nature Portfolio);
- Arial (Liberation Sans, metric-identical, when Arial is not installed), 5-7 pt text, panel
  letters 8 pt bold lowercase, 0.5 pt lines, editable text (TrueType 42);
- the 3D stills cropped to their content (one crop for the panels that share a viewpoint, so
  they compare) and embedded at ``--dpi`` (600 default) at their printed size;
- the scenes' plots redrawn as vector plots from the sidecar data; the vessel colour key once per
  figure, a panel's own key (removed / added, cut, ...) inside it.

Run with any Python that has matplotlib and Pillow (the nvitk environment; not the manim one)::

    python scripts/anim/paper_figures.py                       # media/paper_keyframes -> media/paper_figures
    python scripts/anim/paper_figures.py --keyframes DIR --out DIR --only morphometry

Each figure is written as ``<name>.pdf`` (vector, for the journal) and ``<name>.png`` (300 dpi
preview). They are drafts of the figures, not final art: the panel choice and the wording of the
headings live in ``FIGURES`` below.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

MM = 1 / 25.4
FIG_W = 183.0  # mm, two columns
MAX_H = 170.0  # mm
GAP = 2.0      # mm between panels
HEAD = 3.4     # mm above each panel for its letter and heading
INK = "#1B1D23"
INK_SOFT = "#6B717A"
GHOST = "#B9BEC6"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6, "axes.labelsize": 6, "axes.titlesize": 6, "xtick.labelsize": 5, "ytick.labelsize": 5,
    "legend.fontsize": 5, "axes.linewidth": 0.5, "lines.linewidth": 0.75, "patch.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.default": "regular",  # exponents in the text font (Liberation Sans has no superscript minus)
})

VESSEL_RE = re.compile(r"^(L|R)?(ICA|ACA|MCA|PCA|PComm|AComm|VA|BA|SCA|AChA)( [AMP][12])?$|^(SSS|StrS|LTS|RTS)$")


def P(key: str, title: str, kind: str = "img", **opts) -> dict:
    """A panel: the keyframe *key* drawn as *kind* (``img`` or a plot in ``PLOTS``)."""
    return {"key": key, "title": title, "kind": kind, **opts}


#: figure -> scene folder and rows of (height mm, panels); each panel gets an equal share of the row
FIGURES: dict[str, dict] = {
    "stage1_tof_segmentation": {"scene": "EicabFull", "rows": [
        (36, [P("tof_mip", "TOF MRA (MIP)"), P("eicab_raw", "eICAB labels"),
              P("reseg_change", "Half-maximum re-segmentation"), P("ica_extension", "ICAs to the image floor")]),
        (36, [P("distal_tree", "Vesselness tree"), P("distal_fronts", "Distal growth"),
              P("wb_pp", "WB_pp"), P("cw_pp", "CW_pp (distal growth dimmed)")]),
        (40, [P("siphon_loop", "Siphon loop (β₁ = 1)"), P("siphon_contact", "Bridge and contact"),
              P("siphon_cut", "Minimum vertex cut"), P("siphon_open", "Opened (β₁ = 0)")]),
    ]},
    "stages2_5_4dflow_processing": {"scene": "NeuroVasQPipeline", "rows": [
        (44, [P("acquisitions", "TOF and 4D-flow angiograms", crop="mip"),
              P("registered", "Rigid registration (FLIRT)", crop="mip"),
              P("centerlines", "Labels and centerlines in the 4D-flow grid")]),
        (44, [P("threshold", "Local threshold per vessel"), P("region_growing", "Region growing"),
              P("flood_tree", "Vesselness tree")]),
        (44, [P("flood", "Distal expansion"), P("final", "4D-flow segmentation"),
              P("locs", "Measuring planes (LOCs)", labels=False)]),
    ]},
    "stage6_hemodynamics": {"scene": "FlowHemodynamics", "rows": [
        (52, [P("velocity_systole", "Velocity field, peak systole"), P("pathlines", "Particle pathlines")]),
        (38, [P("loc_plane", "Through-plane velocity (LICA)"), P("loc_plane", "Flow through the plane", "q_t"),
              P("all_locs", "All LOCs", labels=False), P("all_locs", "Mean flow per LOC", "flow_bars")]),
        (40, [P("pitc", "Pulsatility along the tree"), P("pitc", "PI transmission", "pitc_plot"),
              P("pwv", "Left ICA tree"), P("pwv", "Pulse wave velocity", "pwv_plot")]),
    ]},
    "stage7_morphometry": {"scene": "TofMorphometrics", "rows": [
        (36, [P("voxels", "Post-processed labels"), P("surface_close", "Surface mesh"),
              P("centerlines", "Centerlines (VMTK)"), P("surfaces", "Surfaces")]),
        (38, [P("inscribed_sphere", "Maximum inscribed sphere"), P("cross_sections", "Cross-sections"),
              P("cross_sections", "Radius profile", "radius_profile"),
              P("variants", "Variants (second subject)")]),
        (38, [P("curvature", "Curvature"), P("siphon_mask", "Siphon mask"), P("lesion", "Stenosis"),
              P("lesion", "Radius vs reference", "lesion_profile")]),
    ]},
}


# ---------------------------------------------------------------------------------------------
# keyframes
# ---------------------------------------------------------------------------------------------

class Keyframes:
    def __init__(self, folder: Path):
        self.items: dict[str, dict] = {}
        for js in sorted(folder.glob("*.json")):
            d = json.loads(js.read_text())
            d["png"] = js.with_suffix(".png")
            self.items[d["name"]] = d

    def __getitem__(self, key: str) -> dict:
        if key not in self.items:
            raise KeyError(f"no keyframe {key!r} (have {sorted(self.items)})")
        return self.items[key]

    @staticmethod
    def view_id(d: dict) -> str:
        return json.dumps({k: np.round(np.asarray(v, float), 3).tolist() for k, v in sorted(d["camera"].items())})

    def content_box(self, d: dict, thresh: int = 246) -> tuple[int, int, int, int]:
        a = np.asarray(Image.open(d["png"]).convert("L"))
        ys, xs = np.nonzero(a < thresh)
        if not len(xs):
            return 0, 0, a.shape[1], a.shape[0]
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def crops_for(fig_spec: dict, kf: Keyframes) -> dict[str, tuple[int, int, int, int]]:
    """One crop per viewpoint (or per panel ``crop`` group): the union of its panels' content,
    padded 3 %."""
    pans = {p["key"]: p for _, row in fig_spec["rows"] for p in row if p["kind"] == "img"}
    groups: dict[str, list] = {}
    for k, p in pans.items():
        groups.setdefault(p.get("crop") or Keyframes.view_id(kf[k]), []).append(k)
    out = {}
    for ks in groups.values():
        boxes = np.array([kf.content_box(kf[k]) for k in ks])
        x0, y0 = boxes[:, :2].min(0)
        x1, y1 = boxes[:, 2:].max(0)
        w, h = kf[ks[0]]["size"]
        pad = 0.03 * max(x1 - x0, y1 - y0)
        box = (int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(w, x1 + pad)), int(min(h, y1 + pad)))
        for k in ks:
            out[k] = box
    return out


# ---------------------------------------------------------------------------------------------
# drawing helpers
# ---------------------------------------------------------------------------------------------

def units(text: str) -> str:
    """``ml min⁻¹`` -> mathtext exponent, set in the text font."""
    return text.replace("⁻¹", "$^{-1}$")


def halo(t, width: float = 1.2):
    t.set_path_effects([pe.withStroke(linewidth=width, foreground="white")])
    return t


def spread(ys: list[float], gap: float) -> list[float]:
    """Push label rows apart to at least *gap* (source px), keeping their order and mean."""
    if len(ys) < 2:
        return list(ys)
    order = np.argsort(ys)
    v = np.asarray(ys, float)[order]
    for _ in range(50):
        moved = False
        for i in range(1, len(v)):
            if v[i] - v[i - 1] < gap:
                d = (gap - (v[i] - v[i - 1])) / 2
                v[i - 1] -= d
                v[i] += d
                moved = True
        if not moved:
            break
    out = np.empty_like(v)
    out[order] = v
    return out.tolist()


def ramp(stops) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("r", list(stops))


def colorbar(ax, cb: dict, loc=(0.58, 0.06, 0.38, 0.035)) -> None:
    cax = ax.inset_axes(loc)
    cax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=ramp(cb["stops"]), extent=(0, 1, 0, 1))
    cax.set_xticks([0, 1], [f"{cb['lo']:g}", f"{cb['hi']:g}"])
    cax.set_yticks([])
    cax.tick_params(length=1.5, pad=1, labelsize=5)
    for s in cax.spines.values():
        s.set_visible(False)
    cax.set_title(units(cb["label"]), fontsize=5, pad=1.5)


def panel_key(ax, entries: list, loc: str = "lower left") -> None:
    if not entries:
        return
    handles = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="none") for _, c in entries]
    ax.legend(handles, [n for n, _ in entries], loc=loc, frameon=False, handlelength=0.9, handleheight=0.9,
              handletextpad=0.4, borderaxespad=0.2, labelspacing=0.25, fontsize=5)


def draw_img(ax, d: dict, box, pan: dict, dpi: int, w_mm: float, h_mm: float) -> None:
    im = Image.open(d["png"]).convert("RGB").crop(box)
    # embed at *dpi* for the size it is printed at ("contain" fit in the cell)
    scale = min(w_mm / im.width, h_mm / im.height)  # mm per source px
    target = (max(1, round(im.width * scale * MM * dpi)), max(1, round(im.height * scale * MM * dpi)))
    if target[0] < im.width:
        im = im.resize(target, Image.LANCZOS)
    a = np.asarray(im)
    ax.imshow(a, interpolation="none", extent=(box[0], box[2], box[3], box[1]))
    ax.set_xlim(box[0] + (box[2] - box[0]) / 2 - w_mm / scale / 2, box[0] + (box[2] - box[0]) / 2 + w_mm / scale / 2)
    ax.set_ylim(box[1] + (box[3] - box[1]) / 2 + h_mm / scale / 2, box[1] + (box[3] - box[1]) / 2 - h_mm / scale / 2)
    ax.set_axis_off()
    if pan.get("labels", True):
        labs = [lab for lab in d["labels"] if box[0] <= lab["px"][0] <= box[2] and box[1] <= lab["px"][1] <= box[3]]
        ys = spread([lab["px"][1] for lab in labs], 2.1 / scale)  # 5 pt lines ~2 mm apart
        for lab, yy in zip(labs, ys):
            halo(ax.text(lab["px"][0], yy, lab["text"], color=lab["color"], fontsize=5, ha="center", va="bottom",
                         fontweight="bold"))
    own = [(n, c) for n, c in d["legend"] if not VESSEL_RE.match(n)]
    panel_key(ax, own)
    if "colorbar" in d["data"]:
        colorbar(ax, d["data"]["colorbar"])


# ---------------------------------------------------------------------------------------------
# plots redrawn from the sidecar data
# ---------------------------------------------------------------------------------------------

def _arr(x) -> np.ndarray:
    return np.asarray([np.nan if v is None else v for v in x], float)


def radius_profile(ax, d: dict) -> None:
    x = d["data"]
    s = _arr(x["s_mm"])
    ax.plot(s, _arr(x["r_mis"]), color=x["mis_color"], label="Inscribed sphere")
    ax.plot(s, _arr(x["r_cs"]), color=x["cs_color"], label="Cross-section")
    sec = np.asarray(x["sections"], float)
    ax.plot(sec[:, 0], sec[:, 1], "o", ms=2, color=x["cs_color"], mec="white", mew=0.3)
    ax.set_xlabel("Arc length (mm)")
    ax.set_ylabel("Radius (mm)")
    ax.set_ylim(0, np.nanmax(_arr(x["r_cs"])) * 1.3)
    ax.legend(frameon=False, loc="lower left", handlelength=1.2)
    ax.text(0.02, 0.97, x["vessel"].replace("_", " "), transform=ax.transAxes, fontsize=5, color=INK_SOFT, va="top")


def lesion_profile(ax, d: dict) -> None:
    x = d["data"]
    s, r, ref = _arr(x["s_mm"]), _arr(x["radius"]), _arr(x["reference"])
    ok = np.isfinite(ref)
    ax.fill_between(s[ok], 0.8 * ref[ok], 1.2 * ref[ok], color=x["ref_color"], alpha=0.16, lw=0, label="Reference ±20 %")
    ax.plot(s, ref, color=x["ref_color"], label="Reference")
    ax.plot(s, r, color=x["radius_color"], label="Radius")
    if x.get("lesion"):
        a, b = x["lesion"]
        ax.axvspan(a, b, color=x["lesion_color"], alpha=0.14, lw=0)
        m = (s >= a) & (s <= b)
        ax.plot(s[m], r[m], color=x["lesion_color"], lw=1.2, label="Stenosis")
        info = x.get("lesion_info") or {}
        if info.get("diameter_percent") is not None:
            ax.text(0.02, 0.97, f"{abs(float(info['diameter_percent'])):.0f} % over {float(info.get('length_mm') or 0):.1f} mm",
                    transform=ax.transAxes, fontsize=5, color=x["lesion_color"], va="top")
    ax.set_xlabel("Arc length (mm)")
    ax.set_ylabel("Radius (mm)")
    ax.set_ylim(0, np.nanmax(np.r_[r[np.isfinite(r)], 1.2 * ref[ok]]) * 1.2)
    ax.legend(frameon=False, loc="lower left", handlelength=1.2, ncol=2, columnspacing=0.8)


def q_t(ax, d: dict) -> None:
    x = d["data"]
    fx, q = _arr(x["frames_x"]), _arr(x["q_ml_min"])
    xx = np.r_[fx, 1.0]
    qq = np.r_[q, q[0]]
    ax.plot(xx, qq, color="#C8222C")
    ax.plot(fx, q, "o", ms=1.8, color="#C8222C")
    ax.axhline(x["q_mean_ml_min"], color=INK_SOFT, lw=0.5, ls="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Fraction of the cardiac cycle")
    ax.set_ylabel("Flow (ml min$^{-1}$)")
    ax.text(0.98, 0.04, f"mean {x['q_mean_ml_min']:.0f} ml min$^{{-1}}$\nPI {x['pi']:.2f}   RI {x['ri']:.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5)


def flow_bars(ax, d: dict) -> None:
    rows = d["data"]["flow"]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r["q_ml_min"] for r in rows], color=[r["color"] for r in rows], height=0.72)
    ax.set_yticks(y, [r["loc"] for r in rows], fontsize=4.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Mean flow (ml min$^{-1}$)")
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(rows) - 0.4)


def pitc_plot(ax, d: dict) -> None:
    x = d["data"]
    dd, pi, good = _arr(x["distance_mm"]), _arr(x["pi"]), np.asarray(x["good"], bool)
    cb = x["colorbar"]
    ax.scatter(dd[~good], pi[~good], s=1.2, color=GHOST, lw=0, label=f"Quality ≤ {x['quality_thresh']:g}")
    ax.scatter(dd[good], pi[good], s=1.6, c=pi[good], cmap=ramp(cb["stops"]), vmin=cb["lo"], vmax=cb["hi"], lw=0)
    xs = np.array([0.0, np.nanmax(dd)])
    ax.plot(xs, x["intercept"] + x["slope_per_mm"] * xs, color="#7A1631")
    ax.set_xlabel("Distance from the root (mm)")
    ax.set_ylabel("Pulsatility index")
    ax.set_xlim(left=0)
    ax.set_ylim(0, cb["hi"])
    ax.text(0.98, 0.04, f"slope {x['slope_per_mm']:+.4f} mm$^{{-1}}$\nn = {x['n']}", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=5, color="#7A1631")
    ax.legend(frameon=False, loc="lower left", handletextpad=0.2, markerscale=2)


def pwv_plot(ax, d: dict) -> None:
    x = d["data"]
    pp = np.asarray([[np.nan if v is None else v for v in r] for r in x["points"]], float)
    ok = np.isfinite(pp[:, 0]) & np.isfinite(pp[:, 1])
    kept, outl, qex = (ok & (pp[:, 3] == c) for c in (1, 0, -1))
    ylo, yhi = -50.0, 150.0
    qex &= (pp[:, 1] * 1e3 >= ylo) & (pp[:, 1] * 1e3 <= yhi)
    wmax = max(float(np.nanmax(pp[kept, 2])), 1e-9) if kept.any() else 1.0
    ax.scatter(pp[qex, 0], pp[qex, 1] * 1e3, s=1.0, color=GHOST, lw=0, label=f"Quality ≤ {x['quality_thresh']:g}")
    ax.scatter(pp[outl, 0], pp[outl, 1] * 1e3, s=3, facecolors="none", edgecolors="#C0392B", lw=0.4, label="Outlier")
    ax.scatter(pp[kept, 0], pp[kept, 1] * 1e3, s=0.6 + 4 * np.sqrt(pp[kept, 2] / wmax), color="#2E86C1", lw=0,
               alpha=0.85, label="Fitted")
    xs = np.array([0.0, np.nanmax(pp[ok, 0])])
    ax.plot(xs, (x["intercept_s"] + x["slope_s_per_mm"] * xs) * 1e3, color="#1D3A8A")
    ax.set_ylim(ylo, yhi)
    ax.set_xlim(left=0)
    ax.set_xlabel("Distance from the root (mm)")
    ax.set_ylabel("Delay (ms)")
    ax.text(0.02, 0.96, f"PWV {x['pwv_m_s']:.2f} m s$^{{-1}}$", transform=ax.transAxes, ha="left", va="top", fontsize=5,
            color="#1D3A8A")
    ax.legend(frameon=False, loc="lower right", handletextpad=0.2, markerscale=1.5)


PLOTS = {"radius_profile": radius_profile, "lesion_profile": lesion_profile, "q_t": q_t, "flow_bars": flow_bars,
         "pitc_plot": pitc_plot, "pwv_plot": pwv_plot}
PLOT_MARGINS = {"flow_bars": (11.0, 6.5, 1.0, 1.0)}  # left, bottom, right, top (mm) inside the cell
DEFAULT_MARGINS = (7.5, 6.5, 1.5, 1.0)


# ---------------------------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------------------------

def compose(name: str, spec: dict, kf: Keyframes, out: Path, dpi: int) -> list[Path]:
    crops = crops_for(spec, kf)
    vessels: dict[str, str] = {}
    for _, row in spec["rows"]:
        for p in row:
            if p["kind"] == "img":
                for n, c in kf[p["key"]]["legend"]:
                    if VESSEL_RE.match(n):
                        vessels.setdefault(n, c)
    key_h = 5.0 if vessels else 0.0
    H = sum(h + HEAD for h, _ in spec["rows"]) + GAP * (len(spec["rows"]) - 1) + key_h
    if H > MAX_H:
        print(f"  ! {name}: {H:.0f} mm tall, over the {MAX_H:.0f} mm page")
    fig = plt.figure(figsize=(FIG_W * MM, H * MM))

    def axes(x: float, y: float, w: float, h: float):
        return fig.add_axes([x / FIG_W, 1 - (y + h) / H, w / FIG_W, h / H])

    letter = iter("abcdefghijklmnopqrstuvwxyz")
    y = 0.0
    for h, row in spec["rows"]:
        w = (FIG_W - GAP * (len(row) - 1)) / len(row)
        for i, pan in enumerate(row):
            x = i * (w + GAP)
            fig.text(x / FIG_W, 1 - (y + 0.2) / H, next(letter), fontsize=8, fontweight="bold", va="top")
            fig.text((x + 3.2) / FIG_W, 1 - (y + 0.55) / H, pan["title"], fontsize=6, va="top")
            d = kf[pan["key"]]
            if pan["kind"] == "img":
                ax = axes(x, y + HEAD, w, h)
                draw_img(ax, d, crops[pan["key"]], pan, dpi, w, h)
            else:
                ml, mb, mr, mt = PLOT_MARGINS.get(pan["kind"], DEFAULT_MARGINS)
                ax = axes(x + ml, y + HEAD + mt, w - ml - mr, h - mt - mb)
                PLOTS[pan["kind"]](ax, d)
        y += h + HEAD + GAP
    if vessels:
        kax = axes(0, H - key_h, FIG_W, key_h)
        kax.set_axis_off()
        handles = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="none") for c in vessels.values()]
        kax.legend(handles, list(vessels), loc="center", ncol=min(len(vessels), 12), frameon=False, fontsize=5,
                   handlelength=0.9, handleheight=0.9, handletextpad=0.35, columnspacing=0.9, borderaxespad=0)
    out.mkdir(parents=True, exist_ok=True)
    pdf, png = out / f"{name}.pdf", out / f"{name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    return [pdf, png]


def main() -> None:
    here = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--keyframes", type=Path, default=here / "media" / "paper_keyframes")
    ap.add_argument("--out", type=Path, default=here / "media" / "paper_figures")
    ap.add_argument("--dpi", type=int, default=600, help="raster resolution of the 3D panels at print size")
    ap.add_argument("--only", nargs="*", help="figure names (substring match)")
    a = ap.parse_args()
    for name, spec in FIGURES.items():
        if a.only and not any(o in name for o in a.only):
            continue
        folder = a.keyframes / spec["scene"]
        if not folder.is_dir():
            print(f"skip {name}: no keyframes in {folder}")
            continue
        for f in compose(name, spec, Keyframes(folder), a.out, a.dpi):
            print(f"{f}  ({f.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
