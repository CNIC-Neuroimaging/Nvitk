"""Registry of integer label id -> human name maps for GUI label selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

# Schema entry


@dataclass(frozen=True)
class LabelSchema:
    """Named label vocabulary (pipeline output or model taxonomy)."""

    key: str
    title: str
    group: str
    id_to_name: Mapping[int, str]
    description: str = ""

    def name_for(self, label_id: int) -> str | None:
        """Human name registered for *label_id*, or ``None`` if this schema doesn't have one."""
        return self.id_to_name.get(int(label_id))

    def display(self, label_id: int) -> str:
        """Display string for *label_id*: ``"<name> (<id>)"`` if named, else ``"Label <id>"``."""
        name = self.name_for(label_id)
        if name:
            return f"{name} ({label_id})"
        return f"Label {label_id}"


def _invert(name_to_id: Mapping[str, int]) -> dict[int, str]:
    """Flip a ``{name: id}`` mapping to ``{id: name}``, for building an :class:`LabelSchema`."""
    return {int(v): str(k) for k, v in name_to_id.items()}


def _build_pipeline_schemas() -> dict[str, LabelSchema]:
    """Build the registry of :class:`LabelSchema` entries for every known pipeline label vocabulary
    (eICAB, NeuroVasQ, PESA-HEALTH, Dixon)."""
    from nvitk.pipes.pesa_health.ct_pet_v5.labels import (
        BODY_LABELS,
        FAT_BATCH_LABELS,
        FAT_LABELS,
        MO_LABELS,
        MUSCLES_LABELS,
        ORGANS_LABELS,
    )
    from nvitk.pipes.pesa_health.dixon_v5.labels import HEAD_LABELS, LEGS_LABELS, THORAX_LABELS
    from nvitk.pipes.neurovasq.labels import EICAB_ID_TO_NAME, NEUROVASQ_CENTERLINE_AND_SEG_LABEL_BY_ID
    from nvitk.pipes.topbrain.labels import label_map as topbrain_label_map

    return {
        "generic": LabelSchema(
            "generic",
            "Generic (numeric only)",
            "General",
            {},
            "Show label ids without a named vocabulary.",
        ),
        "eicab": LabelSchema(
            "eicab",
            "eICAB (Circle of Willis input)",
            "Segmentation / vessels",
            dict(EICAB_ID_TO_NAME),
            "eICAB multilabel masks (*_eICAB_*.nii).",
        ),
        "neurovasq-4dflow": LabelSchema(
            "neurovasq-4dflow",
            "NeuroVasQ — 4D flow / centerline",
            "Pipelines / NeuroVasQ",
            dict(NEUROVASQ_CENTERLINE_AND_SEG_LABEL_BY_ID),
            "seg_4dflow.nii, centerlines_mask.nii, LOCs.",
        ),
        "pesa-health-mo": LabelSchema(
            "pesa-health-mo",
            "PESA-HEALTH — MO (vertebrae L3/L4)",
            "Pipelines / PESA-HEALTH",
            _invert(MO_LABELS),
            "MO.nii from ct-pet-v5 postprocess.",
        ),
        "pesa-health-fat": LabelSchema(
            "pesa-health-fat",
            "PESA-HEALTH — FAT",
            "Pipelines / PESA-HEALTH",
            _invert(FAT_LABELS),
            "FAT.nii (visceral / subcutaneous).",
        ),
        "pesa-health-fat-batch": LabelSchema(
            "pesa-health-fat-batch",
            "PESA-HEALTH — FAT batch",
            "Pipelines / PESA-HEALTH",
            _invert(FAT_BATCH_LABELS),
            "FAT_BATCH.nii (vertebra-limited).",
        ),
        "pesa-health-body": LabelSchema(
            "pesa-health-body",
            "PESA-HEALTH — BODY",
            "Pipelines / PESA-HEALTH",
            _invert(BODY_LABELS),
            "BODY.nii merged trunk + extremities.",
        ),
        "pesa-health-organs": LabelSchema(
            "pesa-health-organs",
            "PESA-HEALTH — organs",
            "Pipelines / PESA-HEALTH",
            _invert(ORGANS_LABELS),
            "ORGANS.nii (liver, spleen, pancreas).",
        ),
        "pesa-health-muscles": LabelSchema(
            "pesa-health-muscles",
            "PESA-HEALTH — muscles",
            "Pipelines / PESA-HEALTH",
            _invert(MUSCLES_LABELS),
            "MUSCLES.nii (quads, paravertebral, deltoid, trapezius).",
        ),
        "dixon-head": LabelSchema(
            "dixon-head",
            "Dixon — HEAD",
            "Pipelines / PESA-HEALTH Dixon",
            _invert(HEAD_LABELS),
            "HEAD.nii from dixon-v5.",
        ),
        "dixon-thorax": LabelSchema(
            "dixon-thorax",
            "Dixon — THORAX",
            "Pipelines / PESA-HEALTH Dixon",
            _invert(THORAX_LABELS),
            "THORAX.nii from dixon-v5.",
        ),
        "dixon-legs": LabelSchema(
            "dixon-legs",
            "Dixon — LEGS",
            "Pipelines / PESA-HEALTH Dixon",
            _invert(LEGS_LABELS),
            "LEGS.nii from dixon-v5.",
        ),
        # TopBrain
        # Three vocabularies that share the value range 1-34 and diverge above it. Keeping them
        # as separate schemas is what stops label 35 being shown as "VoG" on a mask where it
        # means "R-ICA-C1-C5"; :func:`guess_schema_from_layer` picks between them.
        "topbrain-ta36": LabelSchema(
            "topbrain-ta36",
            "TopBrain — TA36 (36-class, CTA+MRA)",
            "Pipelines / TopBrain",
            topbrain_label_map("ta36"),
            "labelsTr_topbrain_v2_topaneu36class, Dataset501 masks and predictions. "
            "Modality-agnostic; 35/36 are the infraclinoid ICA segments.",
        ),
        "topbrain-v1-ct": LabelSchema(
            "topbrain-v1-ct",
            "TopBrain — v1 CTA (40-class, with veins)",
            "Pipelines / TopBrain",
            topbrain_label_map("v1_ct"),
            "labelsTr_topbrain_v1_ct, Dataset502. CTA only; 35-40 are the venous classes "
            "(VoG, StS, ICVs, BVR, SSS).",
        ),
        "topbrain-v1-mr": LabelSchema(
            "topbrain-v1-mr",
            "TopBrain — v1 MRA (42-class, with extracranial)",
            "Pipelines / TopBrain",
            topbrain_label_map("v1_mr"),
            "labelsTr_topbrain_v1_mr, Dataset503. MRA only; 35-42 are the extracranial "
            "carotid branches (ECA, STA, MaxA, MMA).",
        ),
    }


def _build_totalsegmentator_schemas() -> dict[str, LabelSchema]:
    """Build one :class:`LabelSchema` per registered TotalSegmentator task, keyed ``ts:<task>``."""
    from nvitk.segmentation.total_segmentator.class_maps import AVAILABLE_TASKS, get_class_map

    out = {}
    for task in AVAILABLE_TASKS:
        key = f"ts:{task}"
        cmap = get_class_map(task)
        out[key] = LabelSchema(
            key,
            f"TotalSegmentator — {task}",
            "TotalSegmentator",
            dict(cmap),
            f"Raw multi-label output for TS task '{task}'.",
        )
    return out


def _build_fastsurfer_schemas() -> dict[str, LabelSchema]:
    """FastSurfer's label sets, named from the lookup tables in the installed FastSurfer tree.

    Without a tree the whole-brain sets fall back to nvitk's own Desikan-Killiany table
    (cortex only); the sub-module sets are left out.
    """
    try:
        from nvitk.segmentation.fastsurfer.outputs import lut_for

        freesurfer = {k: v[0] for k, v in lut_for("freesurfer").items()}
        fastsurfer = {k: v[0] for k, v in lut_for("fastsurfer").items()}
    except Exception:  # noqa: BLE001 (no tree, no pyyaml: the fallback below)
        freesurfer = fastsurfer = {}
    if not freesurfer:
        from nvitk.segmentation.dkt import _aparc_label_table

        freesurfer = _aparc_label_table()
    # CerebNet and HypVINN write FreeSurfer's ids (601-631 with the cerebellar white
    # matter 7/46; 961-984), not their own LUTs' indices.
    cerebnet = {k: v for k, v in freesurfer.items() if 601 <= k <= 631 or k in (7, 46)}
    hypvinn = {k: v for k, v in freesurfer.items() if 961 <= k <= 984}
    callosum = {k: freesurfer.get(k, f"CC {k}") for k in range(250, 256)}
    aparc = {k: freesurfer.get(k, name) for k, name in (fastsurfer or freesurfer).items()}
    aparc.update(callosum)
    aseg = {k: v for k, v in aparc.items() if k < 1000}
    out = {
        "fastsurfer_aparc_aseg": LabelSchema(
            "fastsurfer_aparc_aseg", "FastSurfer — aparc.DKTatlas+aseg", "FastSurfer", aparc,
            "Whole-brain segmentation: subcortical structures and DKT cortical parcels "
            "(FreeSurfer numbering).",
        ),
        "fastsurfer_aseg": LabelSchema(
            "fastsurfer_aseg", "FastSurfer — aseg", "FastSurfer", aseg,
            "aparc+aseg reduced to aseg (cortex as one label per hemisphere).",
        ),
        "fastsurfer_cc": LabelSchema(
            "fastsurfer_cc", "FastSurfer — corpus callosum", "FastSurfer", callosum,
            "Corpus callosum segments, posterior to anterior.",
        ),
    }
    if cerebnet:
        out["cerebnet"] = LabelSchema(
            "cerebnet", "FastSurfer — cerebellum (CerebNet)", "FastSurfer", cerebnet,
            "Cerebellar lobules, vermis and white matter.",
        )
    if hypvinn:
        out["hypvinn"] = LabelSchema(
            "hypvinn", "FastSurfer — hypothalamus (HypVINN)", "FastSurfer", hypvinn,
            "Hypothalamic sub-structures and adjacent regions.",
        )
    return out


#: The three TopBrain schema keys, in the order the challenge introduced them.
TOPBRAIN_SCHEMA_KEYS: tuple[str, ...] = ("topbrain-ta36", "topbrain-v1-ct", "topbrain-v1-mr")

_SCHEMAS: dict[str, LabelSchema] | None = None


def all_schemas() -> dict[str, LabelSchema]:
    """Lazy-built catalog of every registered label schema."""
    global _SCHEMAS
    if _SCHEMAS is None:
        merged = _build_pipeline_schemas()
        merged.update(_build_totalsegmentator_schemas())
        try:
            merged.update(_build_fastsurfer_schemas())
        except Exception:  # noqa: BLE001 (naming is cosmetic)
            pass
        _SCHEMAS = merged
    return _SCHEMAS


def register_schema(schema: LabelSchema) -> LabelSchema:
    """Add (or replace) *schema* in the catalog, e.g. an imported atlas's label table.

    Registered schemas are offered in every label picker and found by
    :func:`guess_schema_from_layer` like the built-in ones.
    """
    all_schemas()[schema.key] = schema
    return schema


def schema_keys() -> list[str]:
    """Sorted schema keys (generic first, then pipelines, then TotalSegmentator)."""
    schemas = all_schemas()

    def _sort_key(k: str) -> tuple[int, str]:
        """Sort key placing schema *k* by its display group order, then title, alphabetically."""
        s = schemas[k]
        order = {"General": 0, "Segmentation / vessels": 1, "Pipelines / NeuroVasQ": 2,
                 "Pipelines / TopBrain": 3,
                 "Pipelines / PESA-HEALTH": 4, "Pipelines / PESA-HEALTH Dixon": 5,
                 "TotalSegmentator": 6, "FastSurfer": 7, "Atlases": 8}
        return (order.get(s.group, 99), s.title)

    return sorted(schemas.keys(), key=_sort_key)


def get_schema(key: str | None) -> LabelSchema | None:
    """Look up the schema registered under *key* (``"generic"`` or falsy *key* returns the generic
    schema); ``None`` if unregistered."""
    if not key or key == "generic":
        return all_schemas().get("generic")
    return all_schemas().get(key)


def schema_for_totalsegmentator_task(task: str) -> str:
    """Schema key matching a TotalSegmentator CLI task name."""
    key = f"ts:{task.strip()}"
    if key in all_schemas():
        return key
    return "generic"


# Filename / layer-name hints -> schema key (first match wins).
_GUESS_RULES: tuple[tuple[str, str], ...] = (
    # TopBrain first: its release directory names are unambiguous, and the three label sets
    # collide above value 34, so a wrong guess renames real anatomy rather than just failing.
    ("topaneu36class", "topbrain-ta36"),
    ("topbrainta36", "topbrain-ta36"),
    ("dataset501", "topbrain-ta36"),
    ("topbrain_v1_ct", "topbrain-v1-ct"),
    ("topbrainv1ct", "topbrain-v1-ct"),
    ("dataset502", "topbrain-v1-ct"),
    ("topbrain_v1_mr", "topbrain-v1-mr"),
    ("topbrainv1mr", "topbrain-v1-mr"),
    ("dataset503", "topbrain-v1-mr"),
    # FastSurfer / FreeSurfer output names.
    ("aparc.dktatlas+aseg", "fastsurfer_aparc_aseg"),
    ("aparc+aseg", "fastsurfer_aparc_aseg"),
    ("aseg.auto", "fastsurfer_aseg"),
    ("cerebellum.cerebnet", "cerebnet"),
    ("hypothalamus.hypvinn", "hypvinn"),
    ("callosum.cc", "fastsurfer_cc"),
    ("eicab", "eicab"),
    ("seg_4dflow", "neurovasq-4dflow"),
    ("centerlines_mask", "neurovasq-4dflow"),
    ("centerline", "neurovasq-4dflow"),
    ("fat_batch", "pesa-health-fat-batch"),
    ("fat.nii", "pesa-health-fat"),
    ("fat_", "pesa-health-fat"),
    ("mo.nii", "pesa-health-mo"),
    ("organs", "pesa-health-organs"),
    ("muscles", "pesa-health-muscles"),
    ("body.nii", "pesa-health-body"),
    ("head.nii", "dixon-head"),
    ("thorax", "dixon-thorax"),
    ("legs.nii", "dixon-legs"),
)


#: Substrings marking a mask as TopBrain when the label set itself is not named in the path:
#: predictions, for instance, live under a trainer-named directory.
_TOPBRAIN_HINTS: tuple[str, ...] = ("topbrain", "topcow", "topaneu")


def _max_label_value(layer: Any) -> int | None:
    """Largest label value in *layer*, or ``None`` if it cannot be read cheaply.

    One pass over an integer mask; a few tens of milliseconds even for the ~70 M-voxel
    angiographic volumes this catalog is used with. Any failure (lazy array, unreadable dtype,
    non-integer data) returns ``None`` so the caller falls back to name matching rather than
    raising inside a GUI event handler.
    """
    try:
        from nvitk.core.array import to_numpy

        data = getattr(layer, "data", None)
        if data is None:
            return None
        array = to_numpy(data)
        if array.size == 0 or array.dtype.kind not in "iub":
            return None
        return int(array.max())
    except Exception:
        return None


def _guess_topbrain_schema(layer: Any, blob: str) -> str | None:
    """Disambiguate the three TopBrain label sets when the path does not name one.

    The release stores all three under the *same* filenames (``topcow_ct_001.nii.gz``), and our
    own predictions land in a directory named after the trainer, so the label set often cannot
    be recovered from the path at all. Two independent signals settle it:

    * **modality**, from the ``topcow_{ct|mr}_`` filename convention: ``v1_ct`` masks only
      exist for CTA and ``v1_mr`` only for MRA;
    * **the largest label value present**, since the sets top out at 36, 40 and 42.

    A maximum of 36 or below is reported as TA36: that is this pipeline's own output, and it is
    also the safe answer, because every value it names means the same thing in all three sets
    except 35/36, which is exactly the range a higher maximum resolves.
    """
    if not any(hint in blob for hint in _TOPBRAIN_HINTS):
        return None

    maximum = _max_label_value(layer)
    if maximum is None:
        return "topbrain-ta36"

    if maximum > 40:
        return "topbrain-v1-mr"  # 41/42 (MMA) exist only here
    if maximum > 36:
        # 37-40 are venous on CTA and extracranial on MRA; the filename says which.
        if "topcow_mr" in blob or "_mr_" in blob:
            return "topbrain-v1-mr"
        if "topcow_ct" in blob or "_ct_" in blob:
            return "topbrain-v1-ct"
        return None  # ambiguous: let the user choose rather than guess wrong
    return "topbrain-ta36"


def guess_schema_from_layer(layer: Any | None) -> str | None:
    """Heuristic schema from layer name or ``nvitk_metadata['source']``."""
    if layer is None:
        return None
    from nvitk.gui.core.spatial import nvitk_metadata_from_layer

    meta = nvitk_metadata_from_layer(layer)
    blob = " ".join(
        str(x).lower()
        for x in (meta.get("source"), getattr(layer, "name", None), meta.get("series_description"))
        if x
    )
    for needle, key in _GUESS_RULES:
        if needle in blob:
            return key
    # Only reached when nothing in the path named a label set; TopBrain masks routinely land
    # here, so fall back to inspecting the data itself.
    guess = _guess_topbrain_schema(layer, blob)
    if guess is not None:
        return guess
    # Nothing named it: rank every vocabulary by how well it covers the ids actually present,
    # and take a clear winner only (a weak match is worse than "generic").
    ranked = rank_schemas(layer, top=2)
    if ranked and ranked[0][1] >= 0.9 and (len(ranked) == 1 or ranked[0][1] - ranked[1][1] >= 0.15):
        return ranked[0][0]
    return None


def _name_tokens(text: str) -> set[str]:
    import re

    return {t for t in re.split(r"[^a-z0-9]+", str(text).lower()) if len(t) > 2}


def rank_schemas(layer: Any | None, *, top: int = 3) -> list[tuple[str, float]]:
    """Vocabularies ranked for *layer*, best first, as ``(key, score)`` with a score in 0..~2.

    The score adds how much of the layer's id set the vocabulary names (the main term), a
    penalty for ids it lacks beyond its range, and a bonus when the layer's name, source or
    series description shares words with the vocabulary's title or key (``"aseg"``, ``"dkt"``,
    ``"totalseg"``, an atlas name...). Name rules that recognise a pipeline output outright
    (:func:`guess_schema_from_layer`) still win before this is consulted.
    """
    if layer is None:
        return []
    try:
        from nvitk.gui.labels.visibility import layer_label_ids

        ids = {int(i) for i in layer_label_ids(layer) if int(i) != 0}
    except Exception:  # noqa: BLE001
        ids = set()
    from nvitk.gui.core.spatial import nvitk_metadata_from_layer

    meta = nvitk_metadata_from_layer(layer)
    tokens = _name_tokens(" ".join(str(x) for x in (meta.get("source"), getattr(layer, "name", ""), meta.get("series_description")) if x))
    scored: list[tuple[str, float]] = []
    for key, schema in all_schemas().items():
        if key == "generic" or not schema.id_to_name:
            continue
        named = set(int(i) for i in schema.id_to_name)
        score = 0.0
        if ids:
            covered = len(ids & named) / len(ids)
            beyond = len({i for i in ids if i > max(named)}) / len(ids)
            score += covered - beyond
            # A huge vocabulary trivially covers a few ids; prefer the one that fits the count.
            score -= 0.1 * min(abs(len(named) - len(ids)) / max(len(named), 1), 1.0)
        overlap = tokens & (_name_tokens(schema.title) | _name_tokens(key))
        if overlap:
            score += 0.5
        scored.append((key, round(score, 3)))
    scored.sort(key=lambda kv: kv[1], reverse=True)
    return [kv for kv in scored[: max(int(top), 1)] if kv[1] > 0]


#: Attribute holding the vocabulary chosen (or guessed) for a layer's ids. On the
#: layer object, not its metadata: it is a display choice, not something to export.
_SCHEMA_ATTR = "_nvitk_label_schema"


def layer_schema_key(layer: Any | None) -> str | None:
    """The vocabulary for *layer*'s ids: the one picked for it, else the guess.

    Kept per layer, so a picker that moves between two segmentations names each
    with its own vocabulary instead of carrying the last one across. The guess is
    cached too (on TopBrain masks it inspects the data), including a failed one.
    """
    if layer is None:
        return None
    stored = getattr(layer, _SCHEMA_ATTR, None)
    if stored is not None:
        return stored or None
    guessed = guess_schema_from_layer(layer)
    try:
        setattr(layer, _SCHEMA_ATTR, guessed or "")
    except Exception:  # noqa: BLE001
        pass
    return guessed


def remember_layer_schema(layer: Any | None, key: str | None) -> None:
    """Record *key* as the vocabulary picked for *layer*."""
    if layer is None:
        return
    try:
        setattr(layer, _SCHEMA_ATTR, str(key or ""))
    except Exception:  # noqa: BLE001
        pass


# Names given by hand

#: Metadata key of the names given to a layer's labels by hand, ``{id: name}``.
#: They win over the vocabulary's. In the metadata, unlike the vocabulary choice:
#: they are the user's annotation, so they travel with the layer and with the
#: layers derived from it.
LABEL_NAMES_KEY = "nvitk_label_names"


def custom_label_names(layer: Any | None) -> dict[int, str]:
    """The names given to *layer*'s labels by hand (``{}`` when none)."""
    meta = getattr(layer, "metadata", None)
    raw = meta.get(LABEL_NAMES_KEY) if isinstance(meta, dict) else None
    if not isinstance(raw, Mapping):
        return {}
    out: dict[int, str] = {}
    for key, value in raw.items():
        try:
            # A saved session may have turned the ids into strings.
            out[int(key)] = str(value)
        except (TypeError, ValueError):
            continue
    return out


def label_name(layer: Any | None, label_id: int) -> str | None:
    """*label_id*'s name on *layer*: the one given by hand, else the vocabulary's."""
    name = custom_label_names(layer).get(int(label_id))
    if name:
        return name
    try:
        key = layer_schema_key(layer)
    except Exception:  # noqa: BLE001 (naming is cosmetic)
        key = None
    schema = get_schema(key) if key else None
    return schema.name_for(label_id) if schema else None


def label_display(layer: Any | None, label_id: int) -> str:
    """``"<name> (<id>)"`` when *label_id* has a name on *layer*, else ``"Label <id>"``."""
    name = label_name(layer, label_id)
    return f"{name} ({int(label_id)})" if name else f"Label {int(label_id)}"


def set_label_name(layer: Any | None, label_id: int, name: str | None) -> bool:
    """Name *label_id* on *layer*; an empty *name* drops the hand-given one, so the
    vocabulary's shows again. True when something changed."""
    if layer is None:
        return False
    names = custom_label_names(layer)
    lid = int(label_id)
    text = str(name or "").strip()
    if (names.get(lid) or "") == text:
        return False
    if text:
        names[lid] = text
    else:
        names.pop(lid, None)
    meta = dict(getattr(layer, "metadata", None) or {})
    if names:
        meta[LABEL_NAMES_KEY] = dict(sorted(names.items()))
    else:
        meta.pop(LABEL_NAMES_KEY, None)
    layer.metadata = meta
    return True


__all__ = [
    "LABEL_NAMES_KEY",
    "LabelSchema",
    "TOPBRAIN_SCHEMA_KEYS",
    "all_schemas",
    "custom_label_names",
    "get_schema",
    "guess_schema_from_layer",
    "label_display",
    "label_name",
    "layer_schema_key",
    "rank_schemas",
    "register_schema",
    "remember_layer_schema",
    "schema_for_totalsegmentator_task",
    "schema_keys",
    "set_label_name",
]
