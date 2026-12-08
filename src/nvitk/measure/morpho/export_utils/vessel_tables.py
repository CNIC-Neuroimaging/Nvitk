"""Compact morphometrics tables: one row per vessel, per segment, per lesion, and per subject.

``vessel_summary.csv`` (sheet ``Vessel_Summary``) is the primary output: one row per labelled
vessel (all its components and segments combined), with

- presence / components / segments / bifurcations;
- size: non-overlapping centerline length, main-path length / chord, volume, surface area;
- calibre (MIS and cross-section): mean / median / std / p05 / p95 / min / max diameter, proximal /
  distal (``FEATURE_END_WINDOW_MM``) and last 5 / 10 mm diameters, min/max ratio, taper,
  bifurcation-blanked mean / min;
- shape: arc/chord tortuosity (DM), tortuosity of the first 10 / last 10 / last 20 mm, bending
  length, smoothed curvature mean / p95 / max, total curvature ∫κ ds, curvature energy ∫κ² ds,
  sum of angles, torsion, turns, chord polar / azimuth angles, accumulated polar change;
- topology: branching angles and the Murray area ratio of its bifurcations;
- lesions: stenosis / enlargement counts, maxima, total length, and the high-confidence counts.

The main path is the longest measured root->terminal path of the vessel's largest component (its
proximal-to-distal course); lengths that describe the whole vessel tree use the non-overlapping
segments. See :mod:`nvitk.measure.morpho.vessel_features` for the descriptor definitions.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from nvitk.measure import morphometrics_config as _cfg
from nvitk.measure.morpho.vessel_features import lesion_rows, path_features

_IDENTITY = ("case_id", "label", "vessel_name", "full_name", "side", "pair", "territory")


def _identity(case_id: str, label: int, vessel_info: Any) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "label": int(label),
        "vessel_name": getattr(vessel_info, "name", f"label_{label}"),
        "full_name": getattr(vessel_info, "full_name", ""),
        "side": getattr(vessel_info, "side", ""),
        "pair": getattr(vessel_info, "pair", "") or "",
        "territory": getattr(vessel_info, "territory", ""),
    }


def _points(res: Mapping[str, Any]) -> np.ndarray:
    return np.column_stack([res["x_mm"], res["y_mm"], res["z_mm"]]).astype(float)


def _radii(res: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    n = len(res["x_mm"])
    mis = np.asarray(res.get("maximum_inscribed_sphere_radius_mm", np.full(n, np.nan)), dtype=float)
    cs = np.asarray(res.get("radius_mm", np.full(n, np.nan)), dtype=float)
    return mis, cs


def component_tables(
    *,
    case_id: str,
    label: int,
    component_id: int,
    vessel_info: Any,
    path_results: Sequence[Mapping[str, Any]],
    split_results: Sequence[Mapping[str, Any]],
    branch_df: pd.DataFrame,
    tree_summary: Mapping[str, Any],
    axes: Any | None = None,
    extra_junctions: np.ndarray | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Per-component rows (run inside the worker, where the per-point arrays live).
    *extra_junctions* (mm): bifurcations shared with the other half of a split vessel, which bound
    the lesions like the component's own (not counted as its bifurcations)."""
    junctions = (
        branch_df[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=float)
        if branch_df is not None and not branch_df.empty and {"x_mm", "y_mm", "z_mm"} <= set(branch_df.columns)
        else np.empty((0, 3))
    )
    lesion_junctions = junctions
    if extra_junctions is not None and len(extra_junctions):
        lesion_junctions = np.vstack([junctions.reshape(-1, 3), np.asarray(extra_junctions, dtype=float).reshape(-1, 3)])
    ident = _identity(case_id, label, vessel_info)
    contexts = [r for r in path_results if len(r.get("x_mm", [])) >= 2] or list(split_results)

    seg_list = [seg for seg in split_results if len(seg.get("x_mm", [])) >= 2]
    lesions = [
        {**ident, "component_id": int(component_id), **row}
        for row in lesion_rows(contexts, seg_list, junctions=lesion_junctions)
    ]
    segments = []
    for seg in seg_list:
        mis, cs = _radii(seg)
        name = str(seg.get("anatomic_segment_name") or seg.get("tree_label") or "")
        segments.append({
            **ident,
            "component_id": int(component_id),
            "segment": name,
            "path_id": str(seg.get("path_id", "")),
            "is_terminal": bool(seg.get("is_terminal", False)),
            "geometry_source": str(seg.get("geometry_source", "centerline")),
            **path_features(_points(seg), mis, cs, junctions=junctions, axes=axes),
            "n_stenoses": sum(1 for r in lesions if r["kind"] == "stenosis" and r["segment"] == name),
            "n_enlargements": sum(1 for r in lesions if r["kind"] == "enlargement" and r["segment"] == name),
        })

    main = max(contexts, key=lambda r: float(r.get("length_mm", 0.0) or 0.0), default=None)
    vessel: dict[str, Any] = {**ident, "component_id": int(component_id)}
    if main is not None:
        mis, cs = _radii(main)
        main_feats = path_features(_points(main), mis, cs, junctions=junctions, axes=axes)
        vessel.update({f"main_{k}" if k in ("length_mm", "chord_length_mm", "n_points") else k: v
                       for k, v in main_feats.items()})
    vessel["centerline_length_mm"] = float(sum(float(s.get("length_mm", 0.0) or 0.0) for s in segments))
    vessel["n_segments"] = len(segments)
    vessel["n_bifurcations"] = int(len(junctions))
    if branch_df is not None and not branch_df.empty:
        if "daughter_pair_angle_min_deg" in branch_df:
            lo = branch_df["daughter_pair_angle_min_deg"].dropna()
            hi = branch_df["daughter_pair_angle_max_deg"].dropna()
            vessel["branching_angle_min_deg"] = float(lo.min()) if len(lo) else np.nan
            vessel["branching_angle_max_deg"] = float(hi.max()) if len(hi) else np.nan
        if "daughter_area_ratio_sum_r2_over_parent_r2" in branch_df:
            vessel["murray_area_ratio_median"] = float(np.nanmedian(branch_df["daughter_area_ratio_sum_r2_over_parent_r2"]))
    for key in ("volume_mm3", "surface_area_mm2", "mesh_volume_mm3"):
        if key in tree_summary:
            vessel[key] = tree_summary[key]
    return {"segments": segments, "lesions": lesions, "vessels": [vessel]}


def _lesion_summary(lesions: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kind in ("stenosis", "enlargement"):
        sub = lesions[lesions["kind"] == kind] if not lesions.empty else lesions
        out[f"n_{kind}"] = int(len(sub))
        out[f"n_{kind}_high_confidence"] = int((sub["confidence_class"] == "high").sum()) if len(sub) else 0
        out[f"{kind}_taper_percent_max"] = float(sub["taper_percent"].max()) if len(sub) else 0.0
        out[f"{kind}_diameter_percent_max"] = float(sub["diameter_percent"].max()) if len(sub) else np.nan
        out[f"{kind}_length_total_mm"] = float(sub["length_mm"].sum()) if len(sub) else 0.0
        if len(sub):
            worst = sub.sort_values("taper_percent", ascending=False).iloc[0]
            out[f"{kind}_worst_segment"] = worst["segment"]
            out[f"{kind}_worst_from_origin_mm"] = worst["start_s_from_vessel_origin_mm"]
            out[f"{kind}_worst_confidence"] = worst["confidence"]
    return out


def vessel_summary(
    vessel_rows: Iterable[Mapping[str, Any]],
    lesion_rows_: Iterable[Mapping[str, Any]],
    mapping: Mapping[int, Any] | None = None,
) -> pd.DataFrame:
    """One row per label: the largest component's main-path features, totals over all components,
    lesion summary. Labels of the topology that are absent get a ``present = False`` row."""
    vdf = pd.DataFrame(list(vessel_rows))
    ldf = pd.DataFrame(list(lesion_rows_))
    rows = []
    if not vdf.empty:
        for label, grp in vdf.groupby("label", sort=True):
            grp = grp.sort_values("centerline_length_mm", ascending=False)
            row = dict(grp.iloc[0])
            row.pop("component_id", None)
            row["present"] = True
            row["n_components"] = int(len(grp))
            for key in ("centerline_length_mm", "n_segments", "n_bifurcations", "volume_mm3", "surface_area_mm2"):
                if key in grp:
                    row[key] = float(np.nansum(grp[key].to_numpy(dtype=float)))
            sub = ldf[ldf["label"] == label] if not ldf.empty else ldf
            row.update(_lesion_summary(sub))
            rows.append(row)
    present = {int(r["label"]) for r in rows}
    for label, info in sorted((mapping or {}).items()):
        if int(label) not in present:
            rows.append({**_identity(rows[0]["case_id"] if rows else "", int(label), info), "present": False})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    lead = [c for c in (*_IDENTITY, "present", "n_components") if c in df.columns]
    return df[lead + [c for c in df.columns if c not in lead]].sort_values("label").reset_index(drop=True)


def _neighbours(name: str, infos: Mapping[str, Any]) -> set[str]:
    """The vessels *name* is joined to in the topology: its ``flow_from`` / ``flow_to`` and those
    naming it in theirs."""
    info = infos.get(name)
    out: set[str] = set()
    if info is not None:
        out |= {str(getattr(info, "flow_from", "") or "")} | {str(v) for v in (getattr(info, "flow_to", None) or [])}
    for other, oi in infos.items():
        if other != name and (name == str(getattr(oi, "flow_from", "") or "")
                              or name in [str(v) for v in (getattr(oi, "flow_to", None) or [])]):
            out.add(other)
    return {n for n in out if n and n != "systemic"}


#: Below this fraction of the main vessels present, a mask is a part of the circle (a selection,
#: a crop), not a whole one, and its absent vessels say nothing: no hypoplasia rows.
HYPOPLASIA_MIN_PRESENT_FRACTION = 0.5


def _measured_vessels(vessels: pd.DataFrame) -> set[str]:
    """Names of the vessels present **and measured**: a centerline longer than zero and a finite
    median diameter. A label with a few voxels and no centerline is in the mask but not measured
    (a hypoplasia, ``too_small``)."""
    out: set[str] = set()
    for _, r in vessels.iterrows():
        if not bool(r.get("present", False)):
            continue
        length = pd.to_numeric(r.get("centerline_length_mm", np.nan), errors="coerce")
        diam = pd.to_numeric(r.get("diameter_median_mm", np.nan), errors="coerce")
        if "centerline_length_mm" in r and not (np.isfinite(length) and length > 0):
            continue
        if "diameter_median_mm" in r and not np.isfinite(diam):
            continue
        out.add(str(r.get("vessel_name")))
    return out


def hypoplasia_rows(
    vessels: pd.DataFrame,
    mapping: Mapping[int, Any] | None,
    voxels: Mapping[int, Any] | None = None,
    *,
    min_present_fraction: float = HYPOPLASIA_MIN_PRESENT_FRACTION,
) -> list[dict[str, Any]]:
    """One ``kind = "hypoplasia"`` lesion row per main vessel (``HYPOPLASIA_MAIN_VESSELS``) without
    a measured mask / mesh: ``absent`` from the mask, or ``too_small`` when it has voxels (*voxels*,
    label -> input volumetry) but too few for a centerline.

    Confidence 1.0 (high) when a topological neighbour is present (the territory is still
    reached, so the absence is local), and 0.3 (low, ``neighbours_absent``) when none is, which
    suggests a field-of-view or segmentation dropout. Flags name the common variants:
    ``fetal_pca`` (a P1 absent, its PComm and P2 present) and ``a1_aplasia`` (an ACA absent, the
    AComm and the other ACA present). The rows carry no location or path. A vessel in the mask
    without a measured centerline (no length, no diameter) counts as ``too_small``.

    With fewer than *min_present_fraction* of the main vessels present the mask is taken for a
    part of the circle (a label selection, a crop) and no row is made. With the profile's
    ``PROCESS_SELECTED_TAGS_ONLY``, only the selected tags are checked.
    """
    if vessels.empty or not mapping:
        return []
    infos = {str(getattr(info, "name", f"label_{lid}")): info for lid, info in mapping.items()}
    labels = {str(getattr(info, "name", f"label_{lid}")): int(lid) for lid, info in mapping.items()}
    present = _measured_vessels(vessels)
    # In the mask at all (measured or not): what the neighbour / variant checks look at.
    in_mask = {str(n) for n, p in zip(vessels.get("vessel_name", []), vessels.get("present", [])) if bool(p)}
    case_id = str(vessels["case_id"].dropna().iloc[0]) if "case_id" in vessels and vessels["case_id"].notna().any() else ""
    main = [n for n in _cfg.HYPOPLASIA_MAIN_VESSELS if n in infos]
    if getattr(_cfg, "PROCESS_SELECTED_TAGS_ONLY", False):
        selected = {int(t) for t in getattr(_cfg, "SELECTED_TAGS", ())}
        main = [n for n in main if labels[n] in selected]
    if not main or sum(n in present for n in main) < float(min_present_fraction) * len(main):
        return []
    rows: list[dict[str, Any]] = []
    for name in main:
        if name in present:
            continue
        neigh = _neighbours(name, infos)
        info_vox = (voxels or {}).get(labels[name]) or {}
        n_vox = int(info_vox.get("n_voxels", 0)) if isinstance(info_vox, Mapping) else int(info_vox or 0)
        flags = ["too_small" if n_vox > 0 else "absent"]
        conf = 1.0 if neigh & in_mask else 0.3
        if conf < 1.0:
            flags.append("neighbours_absent")
        side = name[0] if name[:1] in ("L", "R") else ""
        other = {"L": "R", "R": "L"}.get(side, "")
        if name.endswith("PCA_P1") and {f"{side}PCOMM", f"{side}PCA_P2"} <= in_mask:
            flags.append("fetal_pca")
        if name.endswith("ACA_A1") and {"ACOMM", f"{other}ACA_A1"} <= in_mask:
            flags.append("a1_aplasia")
        rows.append({
            **_identity(case_id, labels[name], infos[name]),
            "kind": "hypoplasia", "segment": "", "path_id": "",
            "length_mm": np.nan, "taper_percent": np.nan, "extreme_radius_mm": np.nan,
            "reference_radius_mm": np.nan, "reference": "none",
            "diameter_percent": np.nan, "area_percent": np.nan,
            "confidence": conf, "confidence_class": "high" if conf >= 0.7 else ("moderate" if conf >= 0.4 else "low"),
            "confidence_flags": ";".join(flags),
            "x_mm": np.nan, "y_mm": np.nan, "z_mm": np.nan,
        })
    return rows


def add_hypoplasia_columns(vessels: pd.DataFrame, rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """``hypoplasia`` (bool), ``hypoplasia_confidence_class`` and ``hypoplasia_flags`` per vessel,
    from the hypoplasia lesion *rows*."""
    if vessels.empty:
        return vessels
    rows = [r for r in rows if str(r.get("kind", "hypoplasia")) == "hypoplasia"]
    by_name = {str(r["vessel_name"]): str(r["confidence_class"]) for r in rows}
    flags = {str(r["vessel_name"]): str(r.get("confidence_flags", "")) for r in rows}
    out = vessels.copy()
    out["hypoplasia"] = out["vessel_name"].astype(str).isin(by_name)
    out["hypoplasia_confidence_class"] = out["vessel_name"].astype(str).map(by_name).fillna("")
    out["hypoplasia_flags"] = out["vessel_name"].astype(str).map(flags).fillna("")
    return out


def locate_a1_hypoplasia(
    rows: list[dict[str, Any]],
    multilabel: np.ndarray,
    mapping: Mapping[int, Any] | None,
    spacing: Sequence[float],
) -> None:
    """Give each A1 hypoplasia row (in place) a position, where the missing A1 would run: midway
    between the end of its ICA (the ICA voxel nearest the target below) and the AComm (its
    centroid), or without an AComm the end of the other side's A1 (its voxel nearest the ICA).
    Rows without both ends keep no position. ``index × spacing`` mm, like the other lesions."""
    if not mapping or multilabel is None:
        return
    labels = {str(getattr(info, "name", f"label_{lid}")): int(lid) for lid, info in mapping.items()}
    sp = np.asarray(list(spacing)[:3], dtype=float)

    def voxels(name: str) -> np.ndarray:
        lid = labels.get(name)
        return np.argwhere(multilabel == lid).astype(float) if lid is not None else np.empty((0, 3))

    for row in rows:
        name = str(row.get("vessel_name", ""))
        if str(row.get("kind")) != "hypoplasia" or not name.endswith("ACA_A1") or name[:1] not in ("L", "R"):
            continue
        side = name[0]
        other = "R" if side == "L" else "L"
        ica = voxels(f"{side}ICA")
        if not len(ica):
            continue
        acomm = voxels("ACOMM")
        if len(acomm):
            target = acomm.mean(0)
        else:
            a1 = voxels(f"{other}ACA_A1")
            if not len(a1):
                continue
            target = a1[int(np.argmin(np.linalg.norm(a1 - ica.mean(0), axis=1)))]
        ica_end = ica[int(np.argmin(np.linalg.norm(ica - target, axis=1)))]
        mid = 0.5 * (ica_end + target) * sp
        row.update(x_mm=float(mid[0]), y_mm=float(mid[1]), z_mm=float(mid[2]))


def _touches(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether masks *a* and *b* are 26-adjacent (or overlap)."""
    from scipy import ndimage as ndi

    if not a.any() or not b.any():
        return False
    return bool((ndi.binary_dilation(a, structure=np.ones((3, 3, 3), dtype=bool)) & b).any())


def label_core_intensity(
    multilabel: np.ndarray,
    label_id: int,
    intensity: np.ndarray,
    spacing: Sequence[float],
) -> float:
    """Median *intensity* on the skeleton of label *label_id*, leaving out the skeleton voxels
    within ``FETAL_INFLOW_JUNCTION_MM`` of another label (bright junctions); all skeleton voxels
    when fewer than 3 remain. NaN without the label or a skeleton. On TOF this core signal follows
    the blood velocity (inflow enhancement) and is free of the partial volume at the wall."""
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize

    mask = multilabel == int(label_id)
    if not mask.any():
        return float("nan")
    box = ndi.find_objects(mask.astype(np.uint8))[0]
    sp = np.asarray(list(spacing)[:3], dtype=float)
    pad = int(np.ceil(float(_cfg.FETAL_INFLOW_JUNCTION_MM) / float(sp.min()))) + 1
    box = tuple(slice(max(0, s.start - pad), min(n, s.stop + pad)) for s, n in zip(box, mask.shape))
    m = mask[box]
    skel = skeletonize(m).astype(bool)
    if not skel.any():
        return float("nan")
    others = (multilabel[box] != 0) & ~m
    if others.any():
        dist = ndi.distance_transform_edt(~others, sampling=sp)
        core = skel & (dist > float(_cfg.FETAL_INFLOW_JUNCTION_MM))
        if int(core.sum()) >= 3:
            skel = core
    return float(np.median(np.asarray(intensity)[box][skel]))


def p1_pcomm_inflow(
    multilabel: np.ndarray,
    mapping: Mapping[int, Any] | None,
    intensity: np.ndarray | None,
    spacing: Sequence[float],
) -> dict[str, float]:
    """Per side (``"L"`` / ``"R"``), the P1 / PComm ratio of their TOF core signals
    (:func:`label_core_intensity`): below 1 the P1 carries the slower flow. Sides without both
    vessels, or without *intensity*, are left out."""
    if intensity is None or not mapping or multilabel is None:
        return {}
    labels = {str(getattr(info, "name", f"label_{lid}")): int(lid) for lid, info in mapping.items()}
    out: dict[str, float] = {}
    for side in ("L", "R"):
        p1, pcomm = labels.get(f"{side}PCA_P1"), labels.get(f"{side}PCOMM")
        if p1 is None or pcomm is None:
            continue
        i_p1 = label_core_intensity(multilabel, p1, intensity, spacing)
        i_pc = label_core_intensity(multilabel, pcomm, intensity, spacing)
        if np.isfinite(i_p1) and np.isfinite(i_pc) and i_pc > 0:
            out[side] = float(i_p1 / i_pc)
    return out


def fetal_pca_rows(
    multilabel: np.ndarray,
    mapping: Mapping[int, Any] | None,
    vessels: pd.DataFrame,
    hypoplasia: Iterable[Mapping[str, Any]],
    spacing: Sequence[float],
    inflow: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """One ``kind = "fetal"`` lesion row per side with a fetal posterior cerebral artery: the P2 fed
    from the ICA through the PComm, the P1 absent, hypoplastic, or carrying clearly less flow than
    the PComm.

    Conditions, per side:
    - the P1 is absent; too small to measure (a ``hypoplasia`` row) or with a median diameter
      below ``HYPOPLASIA_DIAMETER_MM``, unless its TOF signal shows it carrying flow (P1 / PComm
      ratio measured and ≥ ``FETAL_P1_INFLOW_RATIO``); or present with a TOF core signal below
      ``FETAL_P1_INFLOW_RATIO`` × the PComm's (*inflow*: side -> P1 / PComm ratio, from
      :func:`p1_pcomm_inflow`; a partial fetal PCA);
    - the PComm and the P2 are in the mask;
    - in the label volume (*multilabel*), the PComm touches the ICA, and the P2 either directly or
      through the P1.

    Flags: ``p1_absent`` / ``p1_too_small`` / ``p1_hypoplastic`` / ``p1_low_inflow``, and
    ``via_p1`` when the PComm reaches the P2 through the P1's voxels. Confidence 1.0. The row sits
    at the PComm's centroid (``index × spacing`` mm, like the other lesions) and carries the
    ``p1_pcomm_inflow_ratio`` (NaN when not measured)."""
    if not mapping or multilabel is None:
        return []
    labels = {str(getattr(info, "name", f"label_{lid}")): int(lid) for lid, info in mapping.items()}
    infos = {str(getattr(info, "name", f"label_{lid}")): info for lid, info in mapping.items()}
    by_name = {str(r["vessel_name"]): r for _, r in vessels.iterrows()} if not vessels.empty else {}
    hyp = {str(r["vessel_name"]): str(r.get("confidence_flags", "")) for r in hypoplasia
           if str(r.get("kind", "")) == "hypoplasia"}
    case_id = str(vessels["case_id"].dropna().iloc[0]) if "case_id" in vessels and vessels["case_id"].notna().any() else ""
    thr = float(_cfg.HYPOPLASIA_DIAMETER_MM)
    sp = np.asarray(list(spacing)[:3], dtype=float)
    rows: list[dict[str, Any]] = []
    for side in ("L", "R"):
        p1, pcomm, p2, ica = f"{side}PCA_P1", f"{side}PCOMM", f"{side}PCA_P2", f"{side}ICA"
        if not {p1, pcomm, p2, ica} <= set(labels):
            continue
        if p1 in hyp:
            p1_state = "p1_too_small" if "too_small" in hyp[p1] else "p1_absent"
        else:
            r = by_name.get(p1)
            d = float(r.get("diameter_median_mm", np.nan)) if r is not None else np.nan
            if r is None or not bool(r.get("present", False)):
                p1_state = "p1_absent"
            elif not np.isfinite(d):
                p1_state = "p1_too_small"
            elif np.isfinite(d) and d < thr:
                p1_state = "p1_hypoplastic"
            elif (inflow or {}).get(side, np.nan) < float(_cfg.FETAL_P1_INFLOW_RATIO):
                p1_state = "p1_low_inflow"
            else:
                continue
        # A P1 in the mask but small (no centerline, or < 1 mm) is fetal only if its TOF signal does
        # not show it carrying the PCA's flow: VMTK also fails on normal-sized P1s (on the PESA
        # calibration the non-fetal "too small" P1s had a median of 176 voxels and a ratio of 1.6).
        ratio = float((inflow or {}).get(side, np.nan))
        if p1_state in ("p1_too_small", "p1_hypoplastic") and np.isfinite(ratio) \
                and ratio >= float(_cfg.FETAL_P1_INFLOW_RATIO):
            continue
        m_pc = multilabel == labels[pcomm]
        m_p2 = multilabel == labels[p2]
        if not m_pc.any() or not m_p2.any() or not _touches(m_pc, multilabel == labels[ica]):
            continue
        flags = [p1_state]
        if not _touches(m_pc, m_p2):
            m_p1 = multilabel == labels[p1]
            if not (_touches(m_pc, m_p1) and _touches(m_p1, m_p2)):
                continue
            flags.append("via_p1")
        centre = np.argwhere(m_pc).mean(0) * sp
        rows.append({
            **_identity(case_id, labels[p2], infos[p2]),
            "kind": "fetal", "segment": "", "path_id": "",
            "length_mm": np.nan, "taper_percent": np.nan, "extreme_radius_mm": np.nan,
            "reference_radius_mm": np.nan, "reference": "none",
            "diameter_percent": np.nan, "area_percent": np.nan,
            "confidence": 1.0, "confidence_class": "high", "confidence_flags": ";".join(flags),
            "x_mm": float(centre[0]), "y_mm": float(centre[1]), "z_mm": float(centre[2]),
            "p1_pcomm_inflow_ratio": float((inflow or {}).get(side, np.nan)),
        })
    return rows


#: Circle-of-Willis variant segments of the eICAB topology (vessel_name -> variant name).
_COW_VARIANT_VESSELS = {
    "LACA_A1": "left_A1", "RACA_A1": "right_A1", "ACOMM": "AComm",
    "LPCOMM": "left_PComm", "RPCOMM": "right_PComm",
    "LPCA_P1": "left_P1", "RPCA_P1": "right_P1",
}


def subject_summary(vessels: pd.DataFrame, lesions: Iterable[Mapping[str, Any]] = (),
                    inflow: Mapping[str, float] | None = None) -> pd.DataFrame:
    """One row per subject: CoW variants (absent / hypoplastic / present, and a fetal PCA per side
    from the ``fetal`` rows of *lesions*), the P1 / PComm TOF inflow ratio per side (*inflow*,
    NaN when not measured), completeness, left/right asymmetry indices (2|L-R|/(L+R)) of paired
    vessels, totals and lesion counts."""
    if vessels.empty:
        return pd.DataFrame()
    fetal_sides = {str(r.get("side", "")) for r in lesions if str(r.get("kind", "")) == "fetal"}
    row: dict[str, Any] = {"case_id": vessels["case_id"].dropna().iloc[0] if "case_id" in vessels else ""}
    by_name = {str(r["vessel_name"]): r for _, r in vessels.iterrows()}
    thr = float(_cfg.HYPOPLASIA_DIAMETER_MM)
    complete = 0
    for name, variant in _COW_VARIANT_VESSELS.items():
        r = by_name.get(name)
        if r is not None and "too_small" in str(r.get("hypoplasia_flags", "")):
            state = "hypoplastic"  # in the mask, too small to measure
        elif r is None or not bool(r.get("present", False)):
            state = "absent"
        else:
            d = float(r.get("diameter_median_mm", np.nan))
            state = "hypoplastic" if np.isfinite(d) and d < thr else "present"
            complete += state == "present"
        row[f"{variant}_status"] = state
        row[f"{variant}_diameter_median_mm"] = float(r.get("diameter_median_mm", np.nan)) if r is not None else np.nan
    row["left_fetal_pca"] = "L" in fetal_sides
    row["right_fetal_pca"] = "R" in fetal_sides
    row["left_p1_pcomm_inflow_ratio"] = float((inflow or {}).get("L", np.nan))
    row["right_p1_pcomm_inflow_ratio"] = float((inflow or {}).get("R", np.nan))
    row["cow_variant_segments_present"] = int(complete)
    row["cow_complete"] = bool(complete == len(_COW_VARIANT_VESSELS))
    present = vessels[vessels.get("present", True) == True]  # noqa: E712
    row["n_vessels_present"] = int(len(present))
    row["total_centerline_length_mm"] = float(np.nansum(present.get("centerline_length_mm", pd.Series(dtype=float))))
    for kind in ("stenosis", "enlargement"):
        for col in (f"n_{kind}", f"n_{kind}_high_confidence"):
            row[f"total_{col}"] = int(np.nansum(present.get(col, pd.Series(dtype=float))))
    if "hypoplasia" in vessels:
        hyp = vessels["hypoplasia"].fillna(False).astype(bool)
        row["total_n_hypoplasia"] = int(hyp.sum())
        row["total_n_hypoplasia_high_confidence"] = int(
            (hyp & (vessels.get("hypoplasia_confidence_class", pd.Series("", index=vessels.index)) == "high")).sum())
    for metric in ("main_length_mm", "diameter_median_mm", "tortuosity_dm", "curvature_mean_1_per_mm"):
        for pair, grp in present.groupby("pair"):
            if not pair or len(grp) != 2 or metric not in grp:
                continue
            sides = {str(s): float(v) for s, v in zip(grp["side"], grp[metric])}
            left, right = sides.get("L", np.nan), sides.get("R", np.nan)
            if np.isfinite(left) and np.isfinite(right) and (left + right) > 0:
                row[f"{pair}_{metric}_asymmetry_index"] = float(2.0 * abs(left - right) / (left + right))
    return pd.DataFrame([row])


__all__ = ["add_hypoplasia_columns", "component_tables", "fetal_pca_rows", "hypoplasia_rows",
           "label_core_intensity", "locate_a1_hypoplasia", "p1_pcomm_inflow", "subject_summary",
           "vessel_summary"]
