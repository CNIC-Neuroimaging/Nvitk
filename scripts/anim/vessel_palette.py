"""Vessel colours and mask style shared by the dense animations and the paper figures.

Masks use Matplotlib's ``tab20`` by eICAB label id, as the figures' hand-made mask panels do: each
left/right pair is one hue, left saturated and right light (``tab20`` pairs). Ids 1-20 take
``tab20[id - 1]``; the distal splits that eICAB has no colour for take the ``tab20b`` pair closest
to their parent (A2 olive-green next to the green A1, M2 brick next to the red M1), and the venous
sinuses take the indigo ``tab20b`` hues, which no artery uses. Masks are drawn nearly flat
(:data:`MASK_STYLE`), so a frame reads like the figure panels.
"""

from __future__ import annotations

import numpy as np


def rgb(color: str) -> np.ndarray:
    """``#RRGGBB`` -> float RGB in [0, 1] (as :func:`anim_voxels.rgb`; kept here so the palette
    imports without manim, for the matplotlib figures)."""
    c = color.lstrip("#")
    return np.array([int(c[i : i + 2], 16) for i in (0, 2, 4)], dtype=float) / 255.0

#: Matplotlib tab20 / tab20b (hex, in order), so the palette imports without Matplotlib.
TAB20 = ("#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a", "#d62728", "#ff9896", "#9467bd",
         "#c5b0d5", "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d",
         "#17becf", "#9edae5")
TAB20B = ("#393b79", "#5254a3", "#6b6ecf", "#9c9ede", "#637939", "#8ca252", "#b5cf6b", "#cedb9c", "#8c6d31",
          "#bd9e39", "#e7ba52", "#e7cb94", "#843c39", "#ad494a", "#d6616b", "#e7969c", "#7b4173", "#a55194",
          "#ce6dbd", "#de9ed6")

#: eICAB label ids (nvitk.pipes.neurovasq.labels EICAB_*): 1 LICA ... 20 RVA in tab20 order.
EICAB_COLORS = {i: TAB20[i - 1] for i in range(1, 21)}
EICAB_COLORS.update({21: TAB20B[4], 22: TAB20B[6],     # ACA A2
                     23: TAB20B[12], 24: TAB20B[15]})  # MCA M2
EICAB_NAMES = {1: "LICA", 2: "RICA", 3: "BA", 4: "AComm", 5: "LACA", 6: "RACA", 7: "LMCA", 8: "RMCA",
               9: "LPComm", 10: "RPComm", 11: "LPCA P1", 12: "RPCA P1", 13: "LPCA P2", 14: "RPCA P2",
               15: "LSCA", 16: "RSCA", 17: "LAChA", 18: "RAChA", 19: "LVA", 20: "RVA", 21: "LACA A2",
               22: "RACA A2", 23: "LMCA M2", 24: "RMCA M2"}

#: neurovasq label ids (nvitk.pipes.neurovasq.labels NEUROVASQ_*): the eICAB colour of the same vessel; sinuses indigo.
_Q2E = {1: 1, 2: 2, 3: 3, 4: 5, 5: 6, 6: 7, 7: 8, 8: 11, 9: 12, 10: 9, 11: 10, 12: 4, 13: 19, 14: 20, 17: 21, 18: 22,
        19: 23, 20: 24, 21: 13, 22: 14}
NEUROVASQ_COLORS = {**{q: EICAB_COLORS[e] for q, e in _Q2E.items()},
                30: TAB20[14], 31: TAB20B[0], 32: TAB20B[2], 33: TAB20B[1], 34: TAB20B[3]}
NEUROVASQ_NAMES = {1: "LICA", 2: "RICA", 3: "BA", 4: "LACA A1", 5: "RACA A1", 6: "LMCA M1", 7: "RMCA M1", 8: "LPCA P1",
               9: "RPCA P1", 10: "LPComm", 11: "RPComm", 12: "AComm", 13: "LVA", 14: "RVA", 17: "LACA A2",
               18: "RACA A2", 19: "LMCA M2", 20: "RMCA M2", 21: "LPCA P2", 22: "RPCA P2", 31: "SSS", 32: "StrS",
               33: "LTS", 34: "RTS"}

GHOST = "#D8DEE6"   # context (vesselness tree, unclaimed voxels): lighter than the light grey RSCA

#: Voxel masks: nearly flat, no specular, no cube edges (``gl_render.Voxels`` keywords).
MASK_STYLE = dict(amb=0.88, spec=0.0, edge_dark=0.0)
REMOVED = "#E8443A"
ADDED = "#2E9E4F"
CUT = "#D6336C"
PLANE = "#E0262B"  # measurement planes, as in Fig. 1
PATH = "#1B1D23"


def colors_of(labels: np.ndarray, table: dict[int, str] = EICAB_COLORS, default: str = GHOST) -> np.ndarray:
    """RGB (n, 3) float32 per label id."""
    lut = np.tile(rgb(default), (256, 1))
    for k, c in table.items():
        lut[int(k) % 256] = rgb(c)
    return lut[np.asarray(labels, int) % 256].astype("f4")


def sequential(t: np.ndarray, stops=("#F7E7A6", "#F2A541", "#D9482B", "#7A1631")) -> np.ndarray:
    """A warm sequential ramp (low → high) at *t* ∈ [0, 1], (n, 3)."""
    t = np.clip(np.asarray(t, float), 0.0, 1.0)
    cs = np.array([rgb(c) for c in stops])
    x = t * (len(cs) - 1)
    i = np.clip(np.floor(x).astype(int), 0, len(cs) - 2)
    f = (x - i)[..., None]
    return (cs[i] * (1 - f) + cs[i + 1] * f).astype("f4")


def diverging(t: np.ndarray, stops=("#2C6FBB", "#9DC3E6", "#F4F4F4", "#F2A07B", "#C2352B")) -> np.ndarray:
    """Blue - white - red at *t* ∈ [-1, 1], (n, 3)."""
    return sequential((np.asarray(t, float) + 1.0) / 2.0, stops)


def speed_ramp(t: np.ndarray) -> np.ndarray:
    """Flow speed: deep blue (slow) → cyan → yellow → red (fast), *t* ∈ [0, 1]."""
    return sequential(t, ("#1D3A8A", "#2E86C1", "#3FC1C9", "#F2D43D", "#F08A24", "#C8222C"))


__all__ = ["ADDED", "CUT", "EICAB_COLORS", "EICAB_NAMES", "GHOST", "MASK_STYLE", "PATH", "PLANE", "NEUROVASQ_COLORS", "NEUROVASQ_NAMES", "REMOVED",
           "colors_of", "diverging", "sequential", "speed_ramp"]
