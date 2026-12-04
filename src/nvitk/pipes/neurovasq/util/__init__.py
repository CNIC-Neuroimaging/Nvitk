"""Shared helpers for neurovasq stages (import submodules explicitly).

Layout (by pipeline domain):

- :mod:`nvitk.pipes.neurovasq.util.io`: paths, SGE, cluster/XNAT upload, QC reports
- :mod:`nvitk.pipes.neurovasq.util.eicab`: eICAB masks/postprocess, brain mask, morpho paths
- :mod:`nvitk.pipes.neurovasq.util.centerline`: centerline I/O, venous, flow masks, cleaning
- :mod:`nvitk.pipes.neurovasq.util.segmentation`: stage-4 vessel CD segmentation helpers
- :mod:`nvitk.pipes.neurovasq.util.loc`: LOC selection and LOC measurements
- :mod:`nvitk.pipes.neurovasq.util.hemodynamics`: PITC/PWV, plots, viz bundle, measure QC
"""

from __future__ import annotations

__all__ = [
    "centerline",
    "eicab",
    "hemodynamics",
    "io",
    "loc",
    "segmentation",
]
