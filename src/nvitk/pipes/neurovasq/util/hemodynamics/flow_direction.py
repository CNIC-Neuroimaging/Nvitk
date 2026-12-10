"""Which way along a vessel counts as positive flow (stage-6 planes).

A centerline tangent has no preferred sign: the polyline order of stages 3-5 is arbitrary, so a
LOC's plane normal points up- or downstream by chance. Stage 6 used to take ``|v̄(t)|`` frame by
frame to hide that, which rectifies any reversal, biases slow vessels upwards and loses the
direction of the communicating arteries. Instead each tangent is oriented by a fixed convention
and the flow is kept signed: positive = the expected (antegrade) direction.

Conventions (neurovasq labels):

- ICA and vertebrals: away from their inferior inlet (the label's lowest end, where it enters the
  field of view), measured along the vessel; the basilar away from its contact with the
  vertebrals (its inferior end without them). "Superior" alone is not enough: the cavernous and
  supraclinoid ICA run horizontally and even downwards around the siphon, so a plane there would
  be signed by chance.
- A1 / M1 (from the ICA), P1 (from the basilar), PComm (ICA -> PCA): away from the upstream
  vessel. A2 / M2 / P2: away from their proximal segment (A2 also from the AComm, P2 also from
  the PComm).
- AComm: left -> right (+R), a convention; its sign is the result.
- Superior sagittal and straight sinuses: towards the confluence (their contact with the other
  sinuses); transverse sinuses: away from it (drainage).

"Away from" is measured geodesically inside the vessel label (distance from its contact with the
upstream labels, compared 2 mm up- and downstream of the plane), so a curving vessel (a
pericallosal A2, a P2 around the midbrain) is oriented by its course, not by a straight line.
Where the segmentation leaves a gap, the vessel's voxels closest to the upstream labels (within
20 mm) stand in for the contact.
When the geodesic test is undecided, the Euclidean direction from the contact is used; without
a contact (the upstream label missing), a fixed anatomical direction (``fallback``; superior for
the ICA / basilar / vertebrals).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nvitk.core.array import to_numpy

#: label -> (mode, upstream / reference labels, anatomical RAS direction). Modes: "axis" (the
#: RAS direction), "inlet" (away from the label's own inferior end), "away" / "toward" (from / to
#: the contact with the reference labels). The RAS direction is the last fallback.
FLOW_DIRECTION_RULES: dict[int, tuple[str, tuple[int, ...], tuple[float, float, float]]] = {
    1: ("inlet", (), (0.0, 0.0, 1.0)),       # LICA: from the skull-base inlet
    2: ("inlet", (), (0.0, 0.0, 1.0)),       # RICA
    3: ("away", (13, 14), (0.0, 0.0, 1.0)),  # BASILAR: from the vertebrals (else its inferior end)
    13: ("inlet", (), (0.0, 0.0, 1.0)),      # LVA
    14: ("inlet", (), (0.0, 0.0, 1.0)),      # RVA
    4: ("away", (1,), (1.0, 1.0, 0.0)),      # LACA (A1): medial, anterior
    5: ("away", (2,), (-1.0, 1.0, 0.0)),     # RACA (A1)
    6: ("away", (1,), (-1.0, 0.0, 0.0)),     # LMCA (M1): lateral
    7: ("away", (2,), (1.0, 0.0, 0.0)),      # RMCA (M1)
    8: ("away", (3,), (-1.0, 0.0, 0.0)),     # LPCA (P1): lateral
    9: ("away", (3,), (1.0, 0.0, 0.0)),      # RPCA (P1)
    10: ("away", (1,), (0.0, -1.0, 0.0)),    # LPCOMM: ICA -> PCA
    11: ("away", (2,), (0.0, -1.0, 0.0)),    # RPCOMM
    12: ("axis", (), (1.0, 0.0, 0.0)),       # ACOMM: left -> right
    17: ("away", (4, 12), (0.0, 1.0, 1.0)),  # LACA_A2
    18: ("away", (5, 12), (0.0, 1.0, 1.0)),  # RACA_A2
    19: ("away", (6,), (-1.0, 0.0, 1.0)),    # LMCA_M2
    20: ("away", (7,), (1.0, 0.0, 1.0)),     # RMCA_M2
    21: ("away", (8, 10), (0.0, -1.0, 0.0)),  # LPCA_P2
    22: ("away", (9, 11), (0.0, -1.0, 0.0)),  # RPCA_P2
    31: ("toward", (32, 33, 34), (0.0, -1.0, -1.0)),  # SSSV -> confluence
    32: ("toward", (31, 33, 34), (0.0, -1.0, -1.0)),  # STRV -> confluence
    33: ("away", (31, 32, 34), (-1.0, 0.0, 0.0)),     # LTSV: confluence -> left
    34: ("away", (31, 32, 33), (1.0, 0.0, 0.0)),      # RTSV: confluence -> right
}

_PROBE_MM = (2.0, 1.0, 3.0, 4.0)
_MIN_COS = 0.2
#: Largest gap between a vessel and its reference labels still taken as their contact.
_MAX_GAP_MM = 20.0
#: Labels whose sources fall back to their own inferior end when the reference labels are absent.
_INLET_FALLBACK = frozenset({3})
#: How far above a label's lowest point its inlet extends.
_INLET_MM = 2.0


@dataclass
class OrientedTangent:
    """A tangent oriented by :func:`orient_tangent` (voxel units, unit length)."""

    tangent: np.ndarray
    flipped: bool
    #: How the sign was decided: ``axis``, ``geodesic``, ``euclidean`` or ``fallback``.
    basis: str
    #: The convention, e.g. ``axis:+S``, ``away:1``, ``toward:32,33,34``.
    convention: str


def _ras_name(v: tuple[float, float, float]) -> str:
    names = (("L", "R"), ("P", "A"), ("I", "S"))
    return "+" + "".join(names[k][int(v[k] > 0)] for k in range(3) if abs(v[k]) > 0)


@dataclass
class FlowDirection:
    """Orients tangents for one subject: *volume_seg* (neurovasq labels; may be None, then only the
    anatomical directions are used), *voxel_spacing* and the image *affine* (voxel -> RAS mm)."""

    volume_seg: Any
    voxel_spacing: tuple[float, float, float]
    affine: Any = None
    _geo: dict[int, tuple[Any, tuple[slice, ...], Any]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._sp = np.asarray(self.voxel_spacing, dtype=np.float64).reshape(-1)[:3]
        self._seg = None if self.volume_seg is None else to_numpy(self.volume_seg).astype(np.int32, copy=False)
        aff = None if self.affine is None else np.asarray(to_numpy(self.affine), dtype=np.float64)
        # Voxel -> RAS direction (without an affine: image axes taken as RAS, the neurovasq layout).
        self._lin = aff[:3, :3] if aff is not None and aff.shape[0] >= 3 else np.diag(self._sp)

    # geodesic distance from the contact with the reference labels, inside the vessel label
    def _geodesic(self, label: int, refs: tuple[int, ...], inlet: bool = False):
        if label in self._geo:
            return self._geo[label]
        from scipy import ndimage as ndi
        from skimage.graph import MCP_Geometric

        out = (None, None, None)
        seg = self._seg
        vessel = seg == int(label)
        if vessel.any():
            box = ndi.find_objects(vessel.astype(np.uint8))[0]
            box = tuple(slice(max(0, s.start - 3), min(n, s.stop + 3)) for s, n in zip(box, seg.shape))
            sub = seg[box]
            ves = sub == int(label)
            contact = None
            if refs:
                ref = np.isin(sub, [int(r) for r in refs])
                contact = ves & ndi.binary_dilation(ref, structure=np.ones((3, 3, 3), dtype=bool), iterations=2, brute_force=True)
                if not contact.any():
                    contact = self._nearest_to_refs(ves, box, refs)
            if (contact is None or not contact.any()) and inlet:
                contact = self._inferior_end(ves, box)
            if contact is not None and contact.any():
                costs = np.where(ves, 1.0, np.inf)
                dist, _ = MCP_Geometric(costs, sampling=tuple(self._sp)).find_costs(np.argwhere(contact))
                centre = np.argwhere(contact).mean(axis=0) + np.array([s.start for s in box], dtype=np.float64)
                out = (dist, box, centre)
        self._geo[label] = out
        return out

    def _inferior_end(self, ves, box):
        """The label's voxels within ``_INLET_MM`` (along RAS superior) of its lowest point: where
        an ICA or vertebral enters the field of view."""
        pts = np.argwhere(ves)
        if pts.size == 0:
            return None
        offset = np.array([s.start for s in box], dtype=np.float64)
        z = (pts + offset) @ self._lin[2]  # RAS superior coordinate (up to a constant)
        out = np.zeros_like(ves)
        low = pts[z <= float(z.min()) + _INLET_MM]
        out[tuple(low.T)] = True
        return out

    def _nearest_to_refs(self, ves, box, refs: tuple[int, ...]):
        """When the vessel does not touch its reference labels (a gap in the segmentation): its
        voxels within 1 mm of the closest approach to them, if that is within
        ``_MAX_GAP_MM``; else None."""
        from scipy.spatial import cKDTree

        ref_pts = np.argwhere(np.isin(self._seg, [int(r) for r in refs]))
        if ref_pts.size == 0:
            return None
        ves_pts = np.argwhere(ves)
        offset = np.array([s.start for s in box])
        d, _ = cKDTree(ref_pts * self._sp).query((ves_pts + offset) * self._sp)
        if not np.isfinite(d).any() or float(d.min()) > _MAX_GAP_MM:
            return None
        out = np.zeros_like(ves)
        near = ves_pts[d <= float(d.min()) + 1.0]
        out[tuple(near.T)] = True
        return out

    def _sample(self, dist, box, point_vox: np.ndarray) -> float:
        idx = np.rint(point_vox).astype(int) - np.array([s.start for s in box])
        if np.any(idx < 0) or np.any(idx >= np.array(dist.shape)):
            return float("nan")
        val = float(dist[tuple(idx)])
        return val if np.isfinite(val) else float("nan")

    def orient(self, label: int, center_vox, tangent_vox) -> OrientedTangent:
        """*tangent_vox* (at *center_vox*, voxel units) flipped, if needed, so it points the way
        positive flow goes in vessel *label* (:data:`FLOW_DIRECTION_RULES`). Unknown labels are
        returned unchanged (basis ``none``)."""
        t = np.asarray(to_numpy(tangent_vox), dtype=np.float64).reshape(3)
        t = t / (np.linalg.norm(t) + 1e-12)
        c = np.asarray(to_numpy(center_vox), dtype=np.float64).reshape(3)
        rule = FLOW_DIRECTION_RULES.get(int(label))
        if rule is None:
            return OrientedTangent(t, False, "none", "")
        mode, refs, axis = rule
        ras_axis = np.asarray(axis, dtype=np.float64)
        t_ras = self._lin @ t
        t_ras = t_ras / (np.linalg.norm(t_ras) + 1e-12)

        def _by_axis(basis: str) -> OrientedTangent:
            flip = float(np.dot(t_ras, ras_axis)) < 0.0
            conv = f"axis:{_ras_name(axis)}" if mode == "axis" else (
                "inlet:inferior" if mode == "inlet" else f"{mode}:{','.join(map(str, refs))}")
            return OrientedTangent(-t if flip else t, flip, basis, conv)

        if mode == "axis" or self._seg is None:
            return _by_axis("axis" if mode == "axis" else "fallback")
        # positive flow: increasing (away / inlet) or decreasing (toward) geodesic distance
        sign = -1.0 if mode == "toward" else 1.0
        conv = "inlet:inferior" if mode == "inlet" else f"{mode}:{','.join(map(str, refs))}"
        inlet = mode == "inlet" or int(label) in _INLET_FALLBACK
        dist, box, contact = self._geodesic(int(label), refs, inlet=inlet)
        if dist is None:
            return _by_axis("fallback")
        t_mm = t * self._sp
        t_mm = t_mm / (np.linalg.norm(t_mm) + 1e-12)
        for h in _PROBE_MM:
            step = h * t_mm / self._sp
            ahead, behind = self._sample(dist, box, c + step), self._sample(dist, box, c - step)
            if np.isfinite(ahead) and np.isfinite(behind) and abs(ahead - behind) > 0.25 * h:
                flip = sign * (ahead - behind) < 0.0
                return OrientedTangent(-t if flip else t, flip, "geodesic", conv)
        away = (c - contact) * self._sp
        n = float(np.linalg.norm(away))
        if n > 1e-6 and abs(float(np.dot(t_mm, away / n))) >= _MIN_COS:
            flip = sign * float(np.dot(t_mm, away)) < 0.0
            return OrientedTangent(-t if flip else t, flip, "euclidean", conv)
        return _by_axis("fallback")


__all__ = ["FLOW_DIRECTION_RULES", "FlowDirection", "OrientedTangent"]
