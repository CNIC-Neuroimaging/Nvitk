"""The pipelines the GUI runs: their stages in run order, presets, and the folders they read.

Each pipeline is a cohort CLI (``nvitk-neurovasq``, ``nvitk-pesa-health-ctpet``,
``nvitk-pesa-health-dixon``) that reads and writes folders on disk; the form
(:mod:`nvitk.gui.pipeline.form`) only chooses the stages, the subjects and the folders, and passes
the rest of the CLI's options through an "Advanced" section.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Stage:
    """One stage: its CLI id (``--stages`` token), number shown, label and description."""

    id: str
    number: str
    label: str
    description: str = ""


@dataclass(frozen=True)
class PipelineDef:
    """A GUI pipeline: CLI command, stage groups in run order, presets, and its folder options."""

    cli_command: str
    #: ``module:function`` of the CLI's Click command (its options fill the Advanced section).
    entry: str
    title: str
    groups: tuple[tuple[str, tuple[Stage, ...]], ...]
    presets: dict[str, tuple[str, ...]]
    #: Folder role -> the CLI option that sets it.
    folders: dict[str, str] = field(default_factory=dict)
    #: The option choosing where the images come from, and its (folders, XNAT) values.
    source_option: str = ""
    source_values: tuple[str, str] = ("", "")
    #: CLI options the form sets itself, so the Advanced section leaves them out.
    handled_options: frozenset[str] = frozenset()

    @property
    def stages(self) -> tuple[Stage, ...]:
        return tuple(s for _, group in self.groups for s in group)


#: Folder role -> label in the form.
FOLDER_LABELS = {"dicom": "DICOM folder", "nifti": "NIfTI folder", "results": "Results folder"}

_COMMON_HANDLED = frozenset({
    "stages", "stages_spec", "subjects", "submit", "backend", "dicom_root", "nifti_root",
    "output_root", "results_root", "help", "config_dir",
})


_NEUROVASQ_DESCRIPTIONS = {
    "stage0_d": "Download the subjects' TOF and 4D flow DICOMs from XNAT (Data source: XNAT).",
    "stage0_c": "Convert to NIfTI; compute the 4D flow angiography, complex difference and velocity volumes.",
    "stage1": "eICAB Circle-of-Willis segmentation of the TOF, then the post-process (half-max, siphon, distal).",
    "stage7": "Calibre, tortuosity, branching angles, stenoses and enlargements on the TOF segmentation.",
    "stage2": "Rigid FLIRT of eICAB's resampled TOF onto the 4D flow angiography.",
    "stage3": "eICAB labels in 4D flow space, arterial centerlines and venous sinuses.",
    "stage4": "Per-vessel threshold of the complex difference and blood flood (A1/M1/P1 → A2/M2/P2).",
    "stage4t": "Stage 4 on every cardiac phase (optional, slow).",
    "stage5": "Measurement planes (LOCs) on each vessel's centerline.",
    "stage6": "Signed flow, velocity, PI, RI and pulse-wave velocity on the planes.",
    "stage8_xnat_upload": "Upload the eICAB and NeuroVasQ results to the subjects' XNAT sessions.",
    "stage9_autoqc": "Score the published measurements against literature ranges (cohort, database only).",
}

_NEUROVASQ_NUMBERS = {
    "stage0_d": "0", "stage0_c": "0", "stage1": "1", "stage2": "2", "stage3": "3", "stage4": "4",
    "stage4t": "4t", "stage5": "5", "stage6": "6", "stage7": "7", "stage8_xnat_upload": "8",
    "stage9_autoqc": "9",
}


def _neurovasq() -> PipelineDef:
    from nvitk.pipes.neurovasq.stages import STAGE_GROUPS, STAGE_LABELS, STAGE_PRESETS

    groups = tuple(
        (title, tuple(
            Stage(sid, _NEUROVASQ_NUMBERS[sid], STAGE_LABELS[sid], _NEUROVASQ_DESCRIPTIONS.get(sid, ""))
            for sid in ids
        ))
        for title, ids in STAGE_GROUPS
    )
    return PipelineDef(
        "nvitk-neurovasq",
        "nvitk.pipes.neurovasq.run:main",
        "NeuroVasQ",
        groups,
        dict(STAGE_PRESETS),
        folders={"dicom": "--dicom-root", "nifti": "--nifti-root", "results": "--output-root"},
        source_option="--from-source",
        source_values=("local", "xnat"),
        handled_options=_COMMON_HANDLED | {"from_source"},
    )


def _pesa(cli: str, entry: str, title: str, descriptions: tuple[str, str, str]) -> PipelineDef:
    labels = ("Segment", "Post-process masks", "Measure and export")
    stages = tuple(
        Stage(f"stage{i}", str(i), label, text)
        for i, (label, text) in enumerate(zip(labels, descriptions, strict=True), 1)
    )
    return PipelineDef(
        cli,
        entry,
        title,
        (("Stages", stages),),
        {"Full": ("stage1", "stage2", "stage3")},
        folders={"dicom": "--dicom-root", "nifti": "--nifti-root", "results": "--results-root"},
        source_option="--input-source",
        source_values=("paths", "xnat"),
        handled_options=_COMMON_HANDLED | {"input_source"},
    )


def _build() -> dict[str, PipelineDef]:
    return {
        "nvitk-neurovasq": _neurovasq(),
        "nvitk-pesa-health-ctpet": _pesa(
            "nvitk-pesa-health-ctpet", "nvitk.pipes.pesa_health.ct_pet_v5.run:main", "PESA-H CT-PET", (
            "TotalSegmentator on the CT: organ, muscle and fat masks.",
            "Clean the masks; the PET removes the bladder and refines the fat.",
            "Volumes and SUV statistics per mask; an Excel per subject.",
        )),
        "nvitk-pesa-health-dixon": _pesa(
            "nvitk-pesa-health-dixon", "nvitk.pipes.pesa_health.dixon_v5.run:main", "PESA-H Dixon", (
            "Segment the fat regions of each body part on the Dixon images.",
            "Clean the masks.",
            "Fat fraction and T2* per region; an Excel per subject.",
        )),
    }


PIPELINE_DEFS: dict[str, PipelineDef] = _build()


def pipeline_def_for_script(script_name: str) -> PipelineDef | None:
    """The :class:`PipelineDef` of CLI *script_name*, or ``None``."""
    return PIPELINE_DEFS.get(script_name)


__all__ = ["FOLDER_LABELS", "PIPELINE_DEFS", "PipelineDef", "Stage", "pipeline_def_for_script"]
