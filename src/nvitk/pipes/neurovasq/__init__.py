"""Python-native QVT+ cerebrovascular pipeline (neurovasq).

Orchestrates DICOM acquisition, NIfTI conversion, eICAB CoW segmentation, 4D-flow
registration, centerline extraction, local complex-difference segmentation, LOC
placement, and phase-based hemodynamics. Entry points:

- :mod:`nvitk.pipes.neurovasq.run`: master CLI ``nvitk-neurovasq`` (local or SGE).
- :mod:`nvitk.pipes.neurovasq.run_flowshow`: interactive 4D-flow viewer ``nvitk-neurovasq-flowshow``.
- :mod:`nvitk.pipes.neurovasq.config`: host paths, stage directory names, cluster defaults.
- :mod:`nvitk.pipes.neurovasq.labels`: eICAB vs neurovasq multilabel id tables.

Per-subject results live under ``<output_root>/<subject>/neurovasq/<stage_dir>/`` (see
:data:`~nvitk.pipes.neurovasq.config.QVT_SUBDIR` and ``STAGE*_DIR`` constants).
"""

from __future__ import annotations

__all__ = []

