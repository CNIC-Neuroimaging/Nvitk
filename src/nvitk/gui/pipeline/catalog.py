"""The pipeline CLIs the Tools panel runs (their stages and options: :mod:`nvitk.gui.pipeline.stages`)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineGuiSpec:
    """Tool id, label, CLI command and description of one pipeline."""

    id: str
    label: str
    cli_command: str
    description: str = ""


PIPELINE_TOOLS: tuple[PipelineGuiSpec, ...] = (
    PipelineGuiSpec(
        "pipeline_neurovasq",
        "NeuroVasQ pipeline",
        "nvitk-neurovasq",
        "TOF morphometrics (eICAB, calibre, tortuosity, lesions) and 4D flow hemodynamics "
        "(registration, lumen segmentation, flow, PI, RI, PWV) for a cohort.",
    ),
    PipelineGuiSpec(
        "pipeline_pesa_health_ctpet",
        "PESA-H CT-PET pipeline",
        "nvitk-pesa-health-ctpet",
        "Whole-body CT-PET: TotalSegmentator masks, PET-guided clean-up, volumes and SUVs.",
    ),
    PipelineGuiSpec(
        "pipeline_pesa_health_dixon",
        "PESA-H Dixon pipeline",
        "nvitk-pesa-health-dixon",
        "Dixon fat: regional fat segmentation, clean-up, fat fraction and T2*.",
    ),
)
