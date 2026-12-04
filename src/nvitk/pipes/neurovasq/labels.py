"""Vessel label IDs: eICAB input masks vs neurovasq pipeline outputs.

**eICAB (input)**: integers in ``*_eICAB_CW.nii(.gz)`` / ``*_eICAB_WB.nii(.gz)`` (0-18), plus the
post-process's 21-24 (A2 / M2 in ``*_eICAB_WB_pp``; 19 / 20 unused).
Morphometrics topology for these ids: ``measure/morpho/topology/eicab_topology.json``.

**neurovasq (pipeline)**: integers in ``centerlines_mask``, ``seg_4dflow``, LOCs, and
measurement tables. Arterial ids come from :func:`relabel_eicab_mask_to_neurovasq` (AChA dropped).
Since 2026-10-28 the ACA / MCA / PCA are split into proximal labels 4-9 (A1 / M1 / P1) and distal
ones 17-22 (A2 / M2 / P2); ids 15 / 16 are unused (the SCAs are not segmented). Venous sinuses use
fixed ids 31-34.
Reference morphometrics topology (unused by stage-7):
``measure/morpho/topology/neurovasq_topology.json``.

**Outputs**

- :data:`NEUROVASQ_CENTERLINE_AND_SEG_LABEL_BY_ID`: combined arterial + venous id->name map.
- Group frozensets (``NEUROVASQ_ACA_IDS``, ``NEUROVASQ_DISTAL_IDS``, ...) for stage-4 heuristics.
"""

from __future__ import annotations

import re

from nvitk.core.array import as_backend_array
from nvitk.core.backend import setup

setup(globals())

# eICAB: input multilabel mask (0-18)

EICAB_BACKGROUND: int = 0

EICAB_LICA: int = 1
EICAB_RICA: int = 2
EICAB_BASILAR: int = 3
EICAB_ACOMM: int = 4
EICAB_LACA: int = 5
EICAB_RACA: int = 6
EICAB_LMCA: int = 7
EICAB_RMCA: int = 8
EICAB_LPCOMM: int = 9
EICAB_RPCOMM: int = 10
EICAB_LPCA_P1: int = 11
EICAB_RPCA_P1: int = 12
EICAB_LPCA_P2: int = 13
EICAB_RPCA_P2: int = 14
EICAB_LSCA: int = 15
EICAB_RSCA: int = 16
EICAB_LACHA: int = 17
EICAB_RACHA: int = 18
# Added by the eICAB post-process (not eICAB outputs), in the distal-grown ``*_WB_pp`` mask: the
# ACAs' and MCAs' growth beyond eICAB's own labels (eICAB's ACA / MCA labels 5-8 are then the
# A1 / M1).
EICAB_LACA_A2: int = 21
EICAB_RACA_A2: int = 22
EICAB_LMCA_M2: int = 23
EICAB_RMCA_M2: int = 24
#: Post-process distal growth: proximal label -> the label its growth is written as.
EICAB_DISTAL_SPLIT: dict[int, int] = {
    EICAB_LACA: EICAB_LACA_A2,
    EICAB_RACA: EICAB_RACA_A2,
    EICAB_LMCA: EICAB_LMCA_M2,
    EICAB_RMCA: EICAB_RMCA_M2,
}

EICAB_BASI: int = EICAB_BASILAR
EICAB_LABEL_4_UNDOCUMENTED: int = EICAB_ACOMM

EICAB_ID_TO_NAME: dict[int, str] = {
    EICAB_BACKGROUND: "BACKGROUND",
    EICAB_LICA: "LICA",
    EICAB_RICA: "RICA",
    EICAB_BASILAR: "BASILAR",
    EICAB_ACOMM: "ACOMM",
    EICAB_LACA: "LACA_A1",
    EICAB_RACA: "RACA_A1",
    EICAB_LMCA: "LMCA_M1",
    EICAB_RMCA: "RMCA_M1",
    EICAB_LPCOMM: "LPCOMM",
    EICAB_RPCOMM: "RPCOMM",
    EICAB_LPCA_P1: "LPCA_P1",
    EICAB_RPCA_P1: "RPCA_P1",
    EICAB_LPCA_P2: "LPCA_P2",
    EICAB_RPCA_P2: "RPCA_P2",
    EICAB_LSCA: "LSCA",
    EICAB_RSCA: "RSCA",
    EICAB_LACHA: "LACHA",
    EICAB_RACHA: "RACHA",
    EICAB_LACA_A2: "LACA_A2",
    EICAB_RACA_A2: "RACA_A2",
    EICAB_LMCA_M2: "LMCA_M2",
    EICAB_RMCA_M2: "RMCA_M2",
}

EICAB_VESSEL_LABEL_IDS: frozenset[int] = frozenset(i for i in EICAB_ID_TO_NAME if i > 0)

EICAB_QVTPLUS_DOCUMENTED_COW: frozenset[int] = frozenset(
    {
        EICAB_LICA,
        EICAB_RICA,
        EICAB_BASILAR,
        EICAB_LACA,
        EICAB_RACA,
        EICAB_LMCA,
        EICAB_RMCA,
    }
)

_EICAB_NAME_TO_ID_RAW: dict[str, int] = {
    "LICA": EICAB_LICA,
    "RICA": EICAB_RICA,
    "BASILAR": EICAB_BASILAR,
    "BASI": EICAB_BASILAR,
    "BAS": EICAB_BASILAR,
    "ACOMM": EICAB_ACOMM,
    "ACOM": EICAB_ACOMM,
    "LACA": EICAB_LACA,
    "RACA": EICAB_RACA,
    "LMCA": EICAB_LMCA,
    "RMCA": EICAB_RMCA,
    "LACA_A1": EICAB_LACA,
    "RACA_A1": EICAB_RACA,
    "LMCA_M1": EICAB_LMCA,
    "RMCA_M1": EICAB_RMCA,
    "LACA_A2": EICAB_LACA_A2,
    "RACA_A2": EICAB_RACA_A2,
    "LMCA_M2": EICAB_LMCA_M2,
    "RMCA_M2": EICAB_RMCA_M2,
    "LPCOMM": EICAB_LPCOMM,
    "RPCOMM": EICAB_RPCOMM,
    "LPCA_P1": EICAB_LPCA_P1,
    "RPCA_P1": EICAB_RPCA_P1,
    "LPCA_P2": EICAB_LPCA_P2,
    "RPCA_P2": EICAB_RPCA_P2,
    "LPCA": EICAB_LPCA_P1,
    "RPCA": EICAB_RPCA_P1,
    "LSCA": EICAB_LSCA,
    "RSCA": EICAB_RSCA,
    "LACHA": EICAB_LACHA,
    "RACHA": EICAB_RACHA,
}

EICAB_NAME_TO_ID: dict[str, int] = {k.upper(): v for k, v in _EICAB_NAME_TO_ID_RAW.items()}

# neurovasq: arterial labels (centerline backbone + seg_4dflow)

NEUROVASQ_BACKGROUND: int = 0

NEUROVASQ_LICA: int = 1
NEUROVASQ_RICA: int = 2
NEUROVASQ_BASILAR: int = 3
NEUROVASQ_LACA: int = 4
NEUROVASQ_RACA: int = 5
NEUROVASQ_LMCA: int = 6
NEUROVASQ_RMCA: int = 7
NEUROVASQ_LPCA: int = 8
NEUROVASQ_RPCA: int = 9
NEUROVASQ_LPCOMM: int = 10
NEUROVASQ_RPCOMM: int = 11
NEUROVASQ_ACOMM: int = 12
NEUROVASQ_LVA: int = 13
NEUROVASQ_RVA: int = 14
# Since 2026-10-28 the ACA / MCA / PCA labels 4-9 (NEUROVASQ_LACA ... NEUROVASQ_RPCA) are the proximal segments
# (A1 / M1 / P1) and their distal parts (A2 / M2 / P2 and beyond) have labels of their own.
NEUROVASQ_LACA_A2: int = 17
NEUROVASQ_RACA_A2: int = 18
NEUROVASQ_LMCA_M2: int = 19
NEUROVASQ_RMCA_M2: int = 20
NEUROVASQ_LPCA_P2: int = 21
NEUROVASQ_RPCA_P2: int = 22

NEUROVASQ_ARTERIAL_ID_TO_NAME: dict[int, str] = {
    NEUROVASQ_BACKGROUND: "BACKGROUND",
    NEUROVASQ_LICA: "LICA",
    NEUROVASQ_RICA: "RICA",
    NEUROVASQ_BASILAR: "BASILAR",
    NEUROVASQ_LACA: "LACA_A1",
    NEUROVASQ_RACA: "RACA_A1",
    NEUROVASQ_LMCA: "LMCA_M1",
    NEUROVASQ_RMCA: "RMCA_M1",
    NEUROVASQ_LPCA: "LPCA_P1",
    NEUROVASQ_RPCA: "RPCA_P1",
    NEUROVASQ_LPCOMM: "LPCOMM",
    NEUROVASQ_RPCOMM: "RPCOMM",
    NEUROVASQ_ACOMM: "ACOMM",
    NEUROVASQ_LVA: "LVA",
    NEUROVASQ_RVA: "RVA",
    NEUROVASQ_LACA_A2: "LACA_A2",
    NEUROVASQ_RACA_A2: "RACA_A2",
    NEUROVASQ_LMCA_M2: "LMCA_M2",
    NEUROVASQ_RMCA_M2: "RMCA_M2",
    NEUROVASQ_LPCA_P2: "LPCA_P2",
    NEUROVASQ_RPCA_P2: "RPCA_P2",
}

NEUROVASQ_ARTERIAL_NAME_TO_ID: dict[str, int] = {
    name: int(lid) for lid, name in NEUROVASQ_ARTERIAL_ID_TO_NAME.items() if int(lid) > 0
}
# Names before the split (older outputs): the whole ACA / MCA / PCA, now its proximal label.
NEUROVASQ_ARTERIAL_NAME_TO_ID.update({"LACA": NEUROVASQ_LACA, "RACA": NEUROVASQ_RACA, "LMCA": NEUROVASQ_LMCA,
                                  "RMCA": NEUROVASQ_RMCA, "LPCA": NEUROVASQ_LPCA, "RPCA": NEUROVASQ_RPCA})

NEUROVASQ_ARTERIAL_LABEL_IDS: frozenset[int] = frozenset(
    lid for lid in NEUROVASQ_ARTERIAL_ID_TO_NAME if int(lid) > 0
)

# Vessel groups for stage-4 bbox padding (array axes i=X, j=Y, k=Z). ACA / MCA / PCA: the
# proximal (A1 / M1 / P1) labels; the *_DISTAL_* groups hold their A2 / M2 / P2.
NEUROVASQ_ICA_BASILAR_IDS: frozenset[int] = frozenset({NEUROVASQ_LICA, NEUROVASQ_RICA, NEUROVASQ_BASILAR})
NEUROVASQ_ACA_IDS: frozenset[int] = frozenset({NEUROVASQ_LACA, NEUROVASQ_RACA})
NEUROVASQ_MCA_IDS: frozenset[int] = frozenset({NEUROVASQ_LMCA, NEUROVASQ_RMCA})
NEUROVASQ_PCA_IDS: frozenset[int] = frozenset({NEUROVASQ_LPCA, NEUROVASQ_RPCA})
NEUROVASQ_ACA_A2_IDS: frozenset[int] = frozenset({NEUROVASQ_LACA_A2, NEUROVASQ_RACA_A2})
NEUROVASQ_MCA_M2_IDS: frozenset[int] = frozenset({NEUROVASQ_LMCA_M2, NEUROVASQ_RMCA_M2})
NEUROVASQ_PCA_P2_IDS: frozenset[int] = frozenset({NEUROVASQ_LPCA_P2, NEUROVASQ_RPCA_P2})
NEUROVASQ_DISTAL_IDS: frozenset[int] = NEUROVASQ_ACA_A2_IDS | NEUROVASQ_MCA_M2_IDS | NEUROVASQ_PCA_P2_IDS
#: Proximal label -> the label of its distal part (stage 4 writes what a proximal label floods
#: beyond its own lumen under the distal one).
NEUROVASQ_PROXIMAL_TO_DISTAL: dict[int, int] = {
    NEUROVASQ_LACA: NEUROVASQ_LACA_A2, NEUROVASQ_RACA: NEUROVASQ_RACA_A2,
    NEUROVASQ_LMCA: NEUROVASQ_LMCA_M2, NEUROVASQ_RMCA: NEUROVASQ_RMCA_M2,
    NEUROVASQ_LPCA: NEUROVASQ_LPCA_P2, NEUROVASQ_RPCA: NEUROVASQ_RPCA_P2,
}
NEUROVASQ_COMM_IDS: frozenset[int] = frozenset({NEUROVASQ_LPCOMM, NEUROVASQ_RPCOMM, NEUROVASQ_ACOMM})
NEUROVASQ_PCOMM_IDS: frozenset[int] = frozenset({NEUROVASQ_LPCOMM, NEUROVASQ_RPCOMM})
NEUROVASQ_VERTEBRAL_IDS: frozenset[int] = frozenset({NEUROVASQ_LVA, NEUROVASQ_RVA})
NEUROVASQ_NON_COMM_ARTERIAL_IDS: frozenset[int] = (
    NEUROVASQ_ARTERIAL_LABEL_IDS - NEUROVASQ_COMM_IDS - NEUROVASQ_VERTEBRAL_IDS
)

# Stage 4: gentler crop filtering for the small arteries (PCAs, comms).
NEUROVASQ_SMALL_ARTERIAL_IDS: frozenset[int] = NEUROVASQ_PCA_IDS | NEUROVASQ_PCA_P2_IDS | NEUROVASQ_COMM_IDS

# neurovasq: venous labels (fixed 31-34)

NAME_SSSV: str = "SSSV"
NAME_STRV: str = "STRV"
NAME_LTSV: str = "LTSV"
NAME_RTSV: str = "RTSV"

NAME_RCOMM: str = "RCOMM"
NAME_LCOMM: str = "LCOMM"
NAME_COMM: str = "COMM"

NEUROVASQ_SSSV: int = 31
NEUROVASQ_STRV: int = 32
NEUROVASQ_LTSV: int = 33
NEUROVASQ_RTSV: int = 34

VENOUS_LABEL_SSSV: int = NEUROVASQ_SSSV
VENOUS_LABEL_STRV: int = NEUROVASQ_STRV
VENOUS_LABEL_LTSV: int = NEUROVASQ_LTSV
VENOUS_LABEL_RTSV: int = NEUROVASQ_RTSV

VENOUS_LABEL_BY_NAME: dict[str, int] = {
    NAME_SSSV: VENOUS_LABEL_SSSV,
    NAME_STRV: VENOUS_LABEL_STRV,
    NAME_LTSV: VENOUS_LABEL_LTSV,
    NAME_RTSV: VENOUS_LABEL_RTSV,
}

VENOUS_NAME_BY_LABEL: dict[int, str] = {v: k for k, v in VENOUS_LABEL_BY_NAME.items()}

MATLAB_QVT_VENOUS_VESSEL_NAMES: tuple[str, ...] = (NAME_SSSV, NAME_STRV, NAME_LTSV, NAME_RTSV)

NEUROVASQ_VENOUS_LABEL_IDS: frozenset[int] = frozenset(VENOUS_NAME_BY_LABEL.keys())

# Stage 4: the basilar's region-growing walls include the registered eICAB SCAs (not segmented in
# neurovasq), so it cannot leak into them.
EICAB_RG_BARRIER_LABEL_IDS: frozenset[int] = frozenset({EICAB_LSCA, EICAB_RSCA})

# neurovasq: reserved / unused on backbone+seg

NEUROVASQ_VENOUS_UNKNOWN_LABEL: int = 30
NEUROVASQ_VENOUS_REGION_BASE: int = 31
NEUROVASQ_UNKNOWN_LABEL: int = 35

VENOUS_UNKNOWN_LABEL: int = NEUROVASQ_VENOUS_UNKNOWN_LABEL
VENOUS_REGION_BASE: int = NEUROVASQ_VENOUS_REGION_BASE
UNKNOWN_LABEL: int = NEUROVASQ_UNKNOWN_LABEL

NEUROVASQ_RESERVED_LABEL_BY_ID: dict[int, str] = {
    NEUROVASQ_VENOUS_UNKNOWN_LABEL: "NEUROVASQ_VENOUS_UNKNOWN",
    NEUROVASQ_UNKNOWN_LABEL: "NEUROVASQ_UNKNOWN",
}

# eICAB -> neurovasq mapping (stage 3 relabel)

EICAB_LABEL_IDS_OMITTED: frozenset[int] = frozenset({EICAB_LACHA, EICAB_RACHA})

EICAB_TO_NEUROVASQ_LABEL: dict[int, int] = {
    EICAB_BACKGROUND: NEUROVASQ_BACKGROUND,
    EICAB_LICA: NEUROVASQ_LICA,
    EICAB_RICA: NEUROVASQ_RICA,
    EICAB_BASILAR: NEUROVASQ_BASILAR,
    EICAB_ACOMM: NEUROVASQ_ACOMM,
    EICAB_LACA: NEUROVASQ_LACA,
    EICAB_RACA: NEUROVASQ_RACA,
    EICAB_LMCA: NEUROVASQ_LMCA,
    EICAB_RMCA: NEUROVASQ_RMCA,
    EICAB_LPCOMM: NEUROVASQ_LPCOMM,
    EICAB_RPCOMM: NEUROVASQ_RPCOMM,
    EICAB_LPCA_P1: NEUROVASQ_LPCA,
    EICAB_RPCA_P1: NEUROVASQ_RPCA,
    EICAB_LPCA_P2: NEUROVASQ_LPCA_P2,
    EICAB_RPCA_P2: NEUROVASQ_RPCA_P2,
    EICAB_LSCA: NEUROVASQ_BACKGROUND,
    EICAB_RSCA: NEUROVASQ_BACKGROUND,
    EICAB_LACHA: NEUROVASQ_BACKGROUND,
    EICAB_RACHA: NEUROVASQ_BACKGROUND,
    EICAB_LACA_A2: NEUROVASQ_LACA_A2,
    EICAB_RACA_A2: NEUROVASQ_RACA_A2,
    EICAB_LMCA_M2: NEUROVASQ_LMCA_M2,
    EICAB_RMCA_M2: NEUROVASQ_RMCA_M2,
}

NEUROVASQ_TO_EICAB_LABELS: dict[int, tuple[int, ...]] = {
    NEUROVASQ_LICA: (EICAB_LICA,),
    NEUROVASQ_RICA: (EICAB_RICA,),
    NEUROVASQ_BASILAR: (EICAB_BASILAR,),
    NEUROVASQ_LACA: (EICAB_LACA,),
    NEUROVASQ_RACA: (EICAB_RACA,),
    NEUROVASQ_LMCA: (EICAB_LMCA,),
    NEUROVASQ_RMCA: (EICAB_RMCA,),
    NEUROVASQ_LPCA: (EICAB_LPCA_P1,),
    NEUROVASQ_RPCA: (EICAB_RPCA_P1,),
    NEUROVASQ_LPCOMM: (EICAB_LPCOMM,),
    NEUROVASQ_RPCOMM: (EICAB_RPCOMM,),
    NEUROVASQ_ACOMM: (EICAB_ACOMM,),
    NEUROVASQ_LACA_A2: (EICAB_LACA_A2,),
    NEUROVASQ_RACA_A2: (EICAB_RACA_A2,),
    NEUROVASQ_LMCA_M2: (EICAB_LMCA_M2,),
    NEUROVASQ_RMCA_M2: (EICAB_RMCA_M2,),
    NEUROVASQ_LPCA_P2: (EICAB_LPCA_P2,),
    NEUROVASQ_RPCA_P2: (EICAB_RPCA_P2,),
}

# Combined tables (centerline backbone + seg_4dflow)

NEUROVASQ_CENTERLINE_AND_SEG_LABEL_BY_ID: dict[int, str] = {
    **NEUROVASQ_ARTERIAL_ID_TO_NAME,
    **VENOUS_NAME_BY_LABEL,
}
NEUROVASQ_CENTERLINE_AND_SEG_LABEL_BY_ID.pop(NEUROVASQ_BACKGROUND, None)

NEUROVASQ_CENTERLINE_BACKBONE_LABEL_BY_ID: dict[int, str] = NEUROVASQ_CENTERLINE_AND_SEG_LABEL_BY_ID
NEUROVASQ_SEG_4DFLOW_LABEL_BY_ID: dict[int, str] = NEUROVASQ_CENTERLINE_AND_SEG_LABEL_BY_ID

NEUROVASQ_CENTERLINE_AND_SEG_NAME_TO_LABEL: dict[str, int] = {
    **NEUROVASQ_ARTERIAL_NAME_TO_ID,
    **{str(k).upper(): int(v) for k, v in VENOUS_LABEL_BY_NAME.items()},
}

NEUROVASQ_CENTERLINE_BACKBONE_NAME_TO_LABEL: dict[str, int] = NEUROVASQ_CENTERLINE_AND_SEG_NAME_TO_LABEL
NEUROVASQ_SEG_4DFLOW_NAME_TO_LABEL: dict[str, int] = NEUROVASQ_CENTERLINE_AND_SEG_NAME_TO_LABEL

NEUROVASQ_CENTERLINE_AND_SEG_LABEL_IDS: frozenset[int] = frozenset(
    NEUROVASQ_CENTERLINE_AND_SEG_LABEL_BY_ID.keys()
)

# Relabel + lookup helpers


def relabel_eicab_mask_to_neurovasq(volume: np.ndarray) -> np.ndarray:
    """Map warped eICAB labels to neurovasq arterial ids (merge PCA; drop SCA/AChA)."""
    vol = as_backend_array(volume)
    out = np.zeros_like(vol, dtype=np.int32)
    for eicab_id, qvt_id in EICAB_TO_NEUROVASQ_LABEL.items():
        if int(eicab_id) <= 0 or int(qvt_id) <= 0:
            continue
        out[vol == int(eicab_id)] = int(qvt_id)
    return out


def eicab_vessel_name(label_id: int) -> str:
    """Name for an **eICAB** mask integer."""
    lid = int(label_id)
    if lid in EICAB_ID_TO_NAME:
        return EICAB_ID_TO_NAME[lid]
    return f"EICAB_UNKNOWN_{lid}"


def eicab_label_from_name(name: str) -> int | None:
    """eICAB label id for a known input-mask vessel name, or None."""
    key = name.strip().upper()
    out = EICAB_NAME_TO_ID.get(key)
    return None if out is None else int(out)


def neurovasq_vessel_name(label_id: int) -> str:
    """Name for a neurovasq label in ``centerlines_mask`` / ``seg_4dflow``."""
    lid = int(label_id)
    if lid in NEUROVASQ_CENTERLINE_AND_SEG_LABEL_BY_ID:
        return NEUROVASQ_CENTERLINE_AND_SEG_LABEL_BY_ID[lid]
    if lid in NEUROVASQ_RESERVED_LABEL_BY_ID:
        return NEUROVASQ_RESERVED_LABEL_BY_ID[lid]
    return f"NEUROVASQ_UNKNOWN_{lid}"


def neurovasq_label_from_name(name: str) -> int | None:
    """neurovasq label id for a pipeline vessel name (arterial or venous), or None."""
    key = name.strip().upper()
    out = NEUROVASQ_CENTERLINE_AND_SEG_NAME_TO_LABEL.get(key)
    return None if out is None else int(out)


# Branched vessels (a trunk plus bifurcation branches): the distal A2 / M2 / P2 labels. The proximal
# A1 / M1 / P1 are one short segment each since the split, often only a few 4D-flow voxels long,
# and stay single paths (the branch decomposition would drop them as too short).
NEUROVASQ_BRANCHED_LABEL_IDS: frozenset[int] = frozenset(NEUROVASQ_DISTAL_IDS)

_BRANCH_SUFFIX_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def neurovasq_branch_names(label_id: int, n_branches: int) -> list[str]:
    """Anatomical names for the branches of one arterial label.

    A distal label (A2 / M2 / P2) names its branches ``{vessel}-a``, ``{vessel}-b``, ... (e.g.
    ``LMCA_M2-a``). Every other label (the proximal A1 / M1 / P1, ICA, basilar, comms,
    vertebrals) names its trunk after the vessel (``LMCA_M1``) and any extra branch
    ``{vessel}-b2``, ``{vessel}-b3``, ...
    """
    base = neurovasq_vessel_name(int(label_id))
    n = max(1, int(n_branches))
    if int(label_id) in NEUROVASQ_DISTAL_IDS:
        return [f"{base}-{_BRANCH_SUFFIX_LETTERS[i % len(_BRANCH_SUFFIX_LETTERS)]}" for i in range(n)]
    return [base] + [f"{base}-b{i + 1}" for i in range(1, n)]


_SPLIT_PROXIMAL_RE = re.compile(r"^([LR](?:ACA|MCA|PCA))[_\-]?(?:A1|M1|P1)$", re.IGNORECASE)


def neurovasq_legacy_vessel_name(name: str) -> str:
    """The name a vessel had before the A1 / M1 / P1 split (2026-10-28): ``LMCA_M1`` -> ``LMCA``,
    ``RPCA_P1`` -> ``RPCA``; any other name unchanged. Labels 4-9 measure the same vessel as before
    (the A1 / M1 / P1 was where their LOCs sat), so cohort tables keyed on the old names keep
    matching new runs."""
    m = _SPLIT_PROXIMAL_RE.match(str(name).strip())
    return m.group(1).upper() if m else str(name)


_SPLIT_BRANCH_RE = re.compile(r"^([LR](?:ACA|MCA|PCA))[_\-]?([AMP][12])(?:-?[a-z]|-b\d+)?$", re.IGNORECASE)
_EXTRA_BRANCH_RE = re.compile(r"-b\d+$", re.IGNORECASE)


def neurovasq_vessel_of_branch(name: str) -> str:
    """The vessel a branch-level region id belongs to: ``LMCA_M2-a`` (and the pre-2026-10-28
    ``LMCA-M2a``) -> ``LMCA_M2``, ``LMCA-M1`` -> ``LMCA_M1``, ``LICA-b2`` -> ``LICA``; a vessel name
    unchanged. Stage 6 publishes some variables (``damping_index``) per branch (see
    :func:`neurovasq_branch_names`)."""
    text = str(name).strip()
    m = _SPLIT_BRANCH_RE.match(text)
    if m:
        return f"{m.group(1)}_{m.group(2)}".upper()
    return _EXTRA_BRANCH_RE.sub("", text)


def neurovasq_branch_parent_label(branch_name: str) -> int | None:
    """Parent neurovasq label id for a branch name like ``LMCA-M2a`` (or bare name)."""
    key = str(branch_name).strip()
    base = key.split("-", 1)[0].upper()
    return neurovasq_label_from_name(base)


__all__ = [
    "neurovasq_legacy_vessel_name",
    "neurovasq_vessel_of_branch",
    "NEUROVASQ_LACA_A2",
    "NEUROVASQ_RACA_A2",
    "NEUROVASQ_LMCA_M2",
    "NEUROVASQ_RMCA_M2",
    "NEUROVASQ_LPCA_P2",
    "NEUROVASQ_RPCA_P2",
    "NEUROVASQ_ACA_A2_IDS",
    "NEUROVASQ_MCA_M2_IDS",
    "NEUROVASQ_PCA_P2_IDS",
    "NEUROVASQ_DISTAL_IDS",
    "NEUROVASQ_PROXIMAL_TO_DISTAL",
    "EICAB_RG_BARRIER_LABEL_IDS",

    "EICAB_ACOMM",
    "EICAB_BACKGROUND",
    "EICAB_BASI",
    "EICAB_BASILAR",
    "EICAB_ID_TO_NAME",
    "EICAB_LABEL_4_UNDOCUMENTED",
    "EICAB_LABEL_IDS_OMITTED",
    "EICAB_LACA",
    "EICAB_LACHA",
    "EICAB_LACA_A2",
    "EICAB_LMCA_M2",
    "EICAB_DISTAL_SPLIT",
    "EICAB_LICA",
    "EICAB_LMCA",
    "EICAB_LPCA_P1",
    "EICAB_LPCA_P2",
    "EICAB_LPCOMM",
    "EICAB_LSCA",
    "EICAB_NAME_TO_ID",
    "EICAB_QVTPLUS_DOCUMENTED_COW",
    "EICAB_RACA",
    "EICAB_RACHA",
    "EICAB_RACA_A2",
    "EICAB_RMCA_M2",
    "EICAB_RICA",
    "EICAB_RMCA",
    "EICAB_RPCA_P1",
    "EICAB_RPCA_P2",
    "EICAB_RPCOMM",
    "EICAB_RSCA",
    "EICAB_TO_NEUROVASQ_LABEL",
    "EICAB_VESSEL_LABEL_IDS",
    "MATLAB_QVT_VENOUS_VESSEL_NAMES",
    "NAME_COMM",
    "NAME_LCOMM",
    "NAME_LTSV",
    "NAME_RCOMM",
    "NAME_RTSV",
    "NAME_SSSV",
    "NAME_STRV",
    "NEUROVASQ_ACOMM",
    "NEUROVASQ_ACA_IDS",
    "NEUROVASQ_ARTERIAL_ID_TO_NAME",
    "NEUROVASQ_BRANCHED_LABEL_IDS",
    "neurovasq_branch_names",
    "neurovasq_branch_parent_label",
    "NEUROVASQ_ARTERIAL_LABEL_IDS",
    "NEUROVASQ_ARTERIAL_NAME_TO_ID",
    "NEUROVASQ_COMM_IDS",
    "NEUROVASQ_PCOMM_IDS",
    "NEUROVASQ_ICA_BASILAR_IDS",
    "NEUROVASQ_LVA",
    "NEUROVASQ_NON_COMM_ARTERIAL_IDS",
    "NEUROVASQ_RVA",
    "NEUROVASQ_VERTEBRAL_IDS",
    "NEUROVASQ_MCA_IDS",
    "NEUROVASQ_PCA_IDS",
    "NEUROVASQ_SMALL_ARTERIAL_IDS",
    "NEUROVASQ_BACKGROUND",
    "NEUROVASQ_BASILAR",
    "NEUROVASQ_CENTERLINE_AND_SEG_LABEL_BY_ID",
    "NEUROVASQ_CENTERLINE_AND_SEG_LABEL_IDS",
    "NEUROVASQ_CENTERLINE_AND_SEG_NAME_TO_LABEL",
    "NEUROVASQ_CENTERLINE_BACKBONE_LABEL_BY_ID",
    "NEUROVASQ_CENTERLINE_BACKBONE_NAME_TO_LABEL",
    "NEUROVASQ_LACA",
    "NEUROVASQ_LICA",
    "NEUROVASQ_LMCA",
    "NEUROVASQ_LPCA",
    "NEUROVASQ_LPCOMM",
    "NEUROVASQ_LTSV",
    "NEUROVASQ_RESERVED_LABEL_BY_ID",
    "NEUROVASQ_RACA",
    "NEUROVASQ_RICA",
    "NEUROVASQ_RMCA",
    "NEUROVASQ_RPCA",
    "NEUROVASQ_RPCOMM",
    "NEUROVASQ_RTSV",
    "NEUROVASQ_SEG_4DFLOW_LABEL_BY_ID",
    "NEUROVASQ_SEG_4DFLOW_NAME_TO_LABEL",
    "NEUROVASQ_SSSV",
    "NEUROVASQ_STRV",
    "NEUROVASQ_TO_EICAB_LABELS",
    "NEUROVASQ_UNKNOWN_LABEL",
    "NEUROVASQ_VENOUS_LABEL_IDS",
    "NEUROVASQ_VENOUS_REGION_BASE",
    "NEUROVASQ_VENOUS_UNKNOWN_LABEL",
    "UNKNOWN_LABEL",
    "VENOUS_LABEL_BY_NAME",
    "VENOUS_LABEL_LTSV",
    "VENOUS_LABEL_RTSV",
    "VENOUS_LABEL_SSSV",
    "VENOUS_LABEL_STRV",
    "VENOUS_NAME_BY_LABEL",
    "VENOUS_REGION_BASE",
    "VENOUS_UNKNOWN_LABEL",
    "eicab_label_from_name",
    "eicab_vessel_name",
    "neurovasq_label_from_name",
    "neurovasq_vessel_name",
    "relabel_eicab_mask_to_neurovasq",
]
