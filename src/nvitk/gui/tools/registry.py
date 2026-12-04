"""GUI tool catalog: categories, operations, and parameter schemas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from nvitk.gui.pipeline.catalog import PIPELINE_TOOLS
from nvitk.measure.morpho.anatomy_axes import SPECIES_AUTO, SPECIES_CHOICES
from nvitk.measure.morpho.topology_io import topology_choices as _morpho_topology_choices
from nvitk.measure.morphometrics_config import DEFAULT_PROFILE as _MORPHO_DEFAULT_PROFILE
from nvitk.measure.morphometrics_config import ENLARGEMENT_RADIUS_SOURCE_LABELS as _ENLARGEMENT_RADIUS_LABELS
from nvitk.measure.morphometrics_config import LESION_DETECTION_METHODS as _LESION_DETECTION_METHODS
from nvitk.measure.morphometrics_config import PROFILES as _MORPHO_PROFILE_MAP
from nvitk.morphology.skeleton_methods import (
    SKELETON_METHOD_CHOICES,
    SKELETON_METHOD_LABELS,
    VMTK_COVERAGE_CHOICES,
    VMTK_COVERAGE_LABELS,
)

_MORPHO_PROFILES: tuple[str, ...] = tuple(sorted(_MORPHO_PROFILE_MAP))
#: "Enlargement radius" picker: the profile's own ENLARGEMENT_RADIUS_SOURCE, or an override.
MORPHO_PROFILE_VALUE = "profile value"
_ENLARGEMENT_RADIUS_CHOICES: tuple[str, ...] = (MORPHO_PROFILE_VALUE, *_ENLARGEMENT_RADIUS_LABELS.values())

ParamKind = Literal[
    "int",
    "float",
    "bool",
    "choice",
    "str",
    "layer",
]


@dataclass(frozen=True)
class ParamSpec:
    """One tool parameter's GUI widget spec: name, label, kind, default, and (for numeric/choice
    kinds) bounds or allowed values."""

    name: str
    label: str
    kind: ParamKind = "float"
    default: Any = None
    min: float | None = None
    max: float | None = None
    choices: tuple[str, ...] = ()


RunMode = Literal["layer", "notify", "pipeline"]


@dataclass(frozen=True)
class GuiToolSpec:
    """Registry entry for one GUI tool: id, category, label, its parameters, layer/3D requirements,
    and how running it should behave (``run_mode``)."""

    id: str
    category: str
    label: str
    params: tuple[ParamSpec, ...] = ()
    needs_reference_layer: bool = False
    needs_3d: bool = False
    run_mode: RunMode = "layer"
    cli_command: str = ""
    description: str = ""
    #: False only for a tool that has nothing to do with the active layer at all: it reads a
    #: directory, a database, or a results folder, and manages its own output (napari layers, a
    #: dialog). Defaults to True because almost every tool here operates on the active layer's
    #: data; the Tools panel's "no layers loaded" gate consults this before running anything.
    requires_layer: bool = True
    #: The operation is meaningful **per label**, so a multi-label selection runs it once on each
    #: label and recombines the results with the original ids, instead of on their binary union.
    #:
    #: Set this only where per-label and per-union differ and the per-label reading is the
    #: one a user means. Connected components qualifies: on a union, two touching labels report one
    #: component and a disjoint smaller label is dropped outright. The mask set-ops (``seg_mask_*``)
    #: do not (a union is exactly what they are for), and neither does ``label_cc``, which
    #: *assigns* new ids and would need a documented offset scheme per label rather than a flag.
    multilabel: bool = False
    #: The result lives on the **reference layer's** grid, not the active layer's: the output layer
    #: takes the reference layer's placement and grid metadata (affine, spacing, axes, ...) and the
    #: active layer's everything else, so it is drawn (and saved), where the reference is.
    output_on_reference_grid: bool = False
    #: A geometric transform: it moves voxels without changing what they hold. On a label map it
    #: runs on the label ids themselves (only the selected ones when labels are picked), always
    #: nearest-neighbour, and returns a label map (like its ``nvitk-transform`` counterpart)
    #: instead of transforming the binary union the label target modes reduce the layer to.
    geometric: bool = False
    #: Where the tool browser places it (a :class:`~nvitk.gui.tools.taxonomy.ToolMeta`); ``None``
    #: lets :data:`~nvitk.gui.tools.taxonomy.TABLE` (or the category) decide.
    meta: Any = None


#: Ids of tools since folded into another: ``old id -> (new id, params the old id fixes)``.
#: Recorded steps and scripts written against the old id keep running.
TOOL_ID_ALIASES: dict[str, tuple[str, dict[str, Any]]] = {
    "img_mask_keep_inside": (
        "seg_mask_image", {"mask_mode": "keep inside the labels", "fill_with": "value"},
    ),
    "img_mask_keep_outside": (
        "seg_mask_image", {"mask_mode": "remove inside the labels", "fill_with": "value"},
    ),
}

TOOL_IDS_USING_LABEL_PICKER: frozenset[str] = frozenset({
    "siphon_correct",
    "label_cc",
    "remove_small_components",
    "seg_region_grow",
    "seg_blood_flood",
    "seg_split_lr_cc",
    "seg_combine_labels",
    "seg_remove_labels",
    "centerline_detect_junctions",
    "centerline_cut_junctions",
    "centerline_to_polyline",
    "vmtk_centerline_network",
    "centerline_center",
    "viz_pet_hotspots",
    "viz_vessel_cpr",
    "viz_cross_sections_generic",
    "viz_ortho_views",
    "viz_flowshow",
    "viz_flow_traces",
})

_CATEGORY_ORDER = (
    "Restoration",
    "Reconstruction",
    "Filters",
    "Morphology",
    "Centerline",
    "Segmentation",
    "FastSurfer",
    "FreeSurfer",
    "FSL",
    "ASL perfusion",
    "Registration",
    "Visualization",
    "Transform",
    "Interpolation",
    "Time & frequency",
    "Measure",
    "Lab",
    "Pipelines",
)

_LABEL_ID = ParamSpec("label_id", "Label id", "int", 1, min=0, max=9999)
_LABEL_IDS = ParamSpec("label_ids", "Label id(s) comma-separated", "str", "1")
_NEW_ID = ParamSpec("new_id", "Output label id", "int", 1, min=0, max=9999)
_OUTPUT_DIR = ParamSpec("output_dir", "Output directory", "str", "")
_WORKING_DIR = ParamSpec("working_dir", "Working directory", "str", "")
#: Shared by every tool that skeletonizes a mask: VMTK (default), the native scikit-image
#: thinning, or EXPIGEO ray casting (experimental). See nvitk.morphology.skeleton_methods.
_SKELETON_METHOD = ParamSpec(
    "skeleton_method",
    "Skeletonization method",
    "choice",
    SKELETON_METHOD_LABELS["vmtk"],
    choices=SKELETON_METHOD_CHOICES,
)
#: VMTK centerlines: every branch, loop and fragment, or one tree from the widest end point.
_VMTK_COVERAGE = ParamSpec(
    "vmtk_coverage",
    "VMTK centerlines",
    "choice",
    VMTK_COVERAGE_LABELS["full"],
    choices=VMTK_COVERAGE_CHOICES,
)


def _sk(name: str) -> tuple[str, ...]:
    """A method list from :mod:`nvitk.filters.skimage_filters`, by constant name.

    Read from the implementation so the picker cannot offer a variant the wrapper
    does not handle, or miss one it does.
    """
    try:
        from nvitk.filters import skimage_filters as _f

        return tuple(getattr(_f, name))
    except Exception:  # noqa: BLE001 (the registry must import without skimage)
        return ("otsu",)


def _totalseg_task_choices() -> tuple[str, ...]:
    """Available TotalSegmentator task names, falling back to a small hardcoded set if the class-map
    registry can't be imported."""
    try:
        from nvitk.segmentation.total_segmentator.class_maps import AVAILABLE_TASKS

        return AVAILABLE_TASKS
    except Exception:
        return ("total", "total_mr", "brain_structures", "body")


def _topbrain_model_choices() -> tuple[str, ...]:
    """Trained ToPBrain models, read from stage 2's provenance markers."""
    try:
        from nvitk.gui.tools.topbrain_models import model_choices

        return model_choices()
    except Exception:
        return ("ta36",)


def _topbrain_modality_choices() -> tuple[str, ...]:
    """How to harmonise the input before predicting."""
    try:
        from nvitk.gui.tools.topbrain_models import MODALITY_CHOICES

        return MODALITY_CHOICES
    except Exception:
        return ("auto", "mr", "ct", "already harmonised")


_TOPBRAIN_MODELS = _topbrain_model_choices()

_TASK = ParamSpec(
    "task",
    "TotalSegmentator task",
    "choice",
    "total",
    choices=_totalseg_task_choices(),
)
_CORRECTION_IDS = ParamSpec("correction_ids", "ICA label ids (e.g. 1,2)", "str", "1,2")

_MORPH_PARAMS = (
    ParamSpec("footprint", "Footprint (radius voxels)", "int", 1, min=1, max=32),
    ParamSpec("iterations", "Iterations", "int", 1, min=1, max=20),
    ParamSpec("mode", "Mode", "choice", "binary", choices=("binary", "gray")),
    ParamSpec("connectivity", "Connectivity", "int", 2, min=1, max=3),
)

def _registration_choices() -> dict[str, tuple[str, ...]]:
    """Option lists of the registration backends, read from the wrappers themselves."""
    out: dict[str, tuple[str, ...]] = {
        "flirt_dof": ("6", "7", "9", "12"),
        "flirt_cost": ("corratio", "mutualinfo", "normmi", "normcorr", "leastsq", "labeldiff"),
        "flirt_interp": ("trilinear", "nearestneighbour", "sinc", "spline"),
        "ants_transform": ("SyN", "Rigid", "Affine"),
        "ants_aff_metric": ("mattes", "GC", "meansquares"),
        "ants_syn_metric": ("mattes", "CC", "meansquares", "demons"),
        "ants_interpolator": ("linear", "nearestNeighbor", "genericLabel"),
        "fireants_transform": ("rigid+affine+syn",),
        "fireants_loss": ("cc", "mi", "mse"),
    }
    try:
        from nvitk.registration.fsl import flirt as _flirt

        out["flirt_dof"] = tuple(str(d) for d in _flirt.FLIRT_DOF)
        out["flirt_cost"] = tuple(_flirt.FLIRT_COSTS)
        out["flirt_interp"] = tuple(_flirt.FLIRT_INTERPS)
    except Exception:  # noqa: BLE001 (the registry must import without nipype)
        pass
    try:
        from nvitk.registration import ants as _ants

        transforms = list(_ants.ANTSPY_TRANSFORM_CHOICES)
        # SyN first: the default, and the most common ask.
        transforms.remove("SyN")
        out["ants_transform"] = ("SyN", *transforms)
        out["ants_aff_metric"] = tuple(_ants.ANTSPY_AFF_METRICS)
        out["ants_syn_metric"] = tuple(_ants.ANTSPY_SYN_METRICS)
        out["ants_interpolator"] = tuple(_ants.ANTSPY_INTERPOLATORS)
    except Exception:  # noqa: BLE001
        pass
    try:
        from nvitk.registration import fireants as _fa

        out["fireants_transform"] = tuple(_fa.FIREANTS_TRANSFORMS)
        out["fireants_loss"] = tuple(_fa.FIREANTS_LOSSES)
    except Exception:  # noqa: BLE001
        pass
    return out


_REG_CHOICES = _registration_choices()
_REG_ALSO_WARP = ParamSpec(
    "reg_also_warp", "Also warp layers (comma-separated names)", "str", ""
)
#: A label map / segmentation in the moving image's space, carried through the
#: registration with the same transform, always nearest neighbour.
_REG_LABEL_LAYER = ParamSpec(
    "reg_label_layer", "Label / segmentation layer to warp (optional, moving space)", "layer", ""
)

_TOOLS: tuple[GuiToolSpec, ...] = (
    GuiToolSpec(
        "bilateral",
        "Restoration",
        "Bilateral filter",
        (
            ParamSpec("sigma_spatial", "Sigma spatial (0=auto)", "float", 0.0, min=0),
            ParamSpec("sigma_color", "Sigma color (0=auto)", "float", 0.0, min=0),
            ParamSpec("do_3d", "3D filter (else slice-wise)", "bool", False),
            ParamSpec("axis", "Slice axis (2D-on-3D)", "int", 0, min=0, max=2),
        ),
    ),
    GuiToolSpec(
        "n4_bias",
        "Restoration",
        "N4 bias field correction (ANTs)",
        (
            ParamSpec("reference_layer", "Mask layer (optional)", "layer", ""),
            ParamSpec("shrink_factor", "Shrink factor", "int", 4, min=1, max=16),
            ParamSpec("spline_param", "Spline param (0=ANTs default)", "float", 0.0, min=0),
            ParamSpec("rescale_intensities", "Rescale intensities", "bool", False),
        ),
        needs_3d=True,
    ),
    GuiToolSpec(
        "mri_super_resolution",
        "Restoration",
        "MRI super-resolution (ANTsPyNet)",
        (
            ParamSpec("expansion_factor", "Expansion factor (1,1,2 | 1,1,3 | 1,1,4 | 1,1,6 | 2,2,2 | 2,2,4)", "str", "1,1,2"),
            ParamSpec(
                "sr_feature",
                "Feature backbone",
                "choice",
                "vgg",
                choices=("vgg", "grader"),
            ),
        ),
        needs_3d=True,
    ),
    GuiToolSpec(
        "recon_background_correction",
        "Reconstruction",
        "Background phase correction (polynomial)",
        (
            ParamSpec("bgc_order", "Polynomial order", "choice", "2", choices=("2", "3")),
            ParamSpec("bgc_percentile", "Fit on the lowest % of the image", "float", 25.0, min=1.0, max=90.0),
            ParamSpec("bgc_time_mode", "3D+t: background fitted", "choice", "per frame",
                      choices=("per frame", "time mean")),
            ParamSpec("bgc_signed", "Signed image (phase / velocity): fit on the lowest |values|, no clipping",
                      "bool", False),
            ParamSpec("bgc_mask_layer", "Fit only inside (optional mask)", "layer", ""),
            ParamSpec("bgc_add_background", "Also add the fitted background", "bool", False),
        ),
        run_mode="notify",
        description=(
            "neurovasq's background correction of the 4D-flow complex difference: a smooth spatial "
            "polynomial (order 2 or 3) fitted on the image's background voxels and subtracted. "
            "3D images, and 3D+t series frame by frame (or one background from the temporal mean)."
        ),
    ),
    GuiToolSpec(
        "sliding_threshold",
        "Filters",
        "Sliding threshold",
        (
            ParamSpec("step", "Step", "float", 0.001, min=0.0001, max=0.1),
            ParamSpec("up_thresh", "Upper threshold frac", "float", 0.8, min=0.1, max=1.0),
            ParamSpec("smf", "Smoothing window", "int", 10, min=1, max=200),
            ParamSpec("shift_hm", "Shift HM (half-max on curvature)", "bool", True),
        ),
    ),
    GuiToolSpec(
        "hessian_filter",
        "Filters",
        "Hessian (skimage)",
        (
            ParamSpec(
                "hessian_sigmas",
                "Sigmas (comma-separated)",
                "str",
                "1,3,5,7,9",
            ),
            ParamSpec("black_ridges", "Black ridges (else bright)", "bool", False),
            ParamSpec("hessian_alpha", "Alpha", "float", 0.5, min=0.01, max=10.0),
            ParamSpec("hessian_beta", "Beta", "float", 0.5, min=0.01, max=10.0),
            ParamSpec("hessian_gamma", "Gamma", "float", 15.0, min=0.1, max=100.0),
        ),
    ),
    GuiToolSpec(
        "jerman_filter",
        "Filters",
        "Jerman vesselness",
        (
            ParamSpec(
                "jerman_sigmas",
                "Sigmas (comma-separated)",
                "str",
                "1,3,5,7,9",
            ),
            ParamSpec("black_ridges", "Black ridges (else bright)", "bool", False),
            ParamSpec("jerman_tau", "Tau", "float", 0.5, min=0.5, max=1.0),
        ),
    ),
    GuiToolSpec(
        "snakes_filter",
        "Filters",
        "Snakes (active contours)",
        (
            ParamSpec("reference_layer", "Init contour mask layer", "layer", ""),
            ParamSpec("snakes_alpha", "Alpha (tension)", "float", 0.01, min=0.0, max=5.0),
            ParamSpec("snakes_beta", "Beta (rigidity)", "float", 0.1, min=0.0, max=50.0),
            ParamSpec("snakes_w_line", "w_line (intensity)", "float", 0.0, min=-10.0, max=10.0),
            ParamSpec("snakes_w_edge", "w_edge (edges)", "float", 1.0, min=-10.0, max=10.0),
            ParamSpec("snakes_gamma", "Gamma (time step)", "float", 0.01, min=1e-5, max=1.0),
            ParamSpec("snakes_max_iter", "Max iterations", "int", 2500, min=10, max=20000),
            ParamSpec("snakes_sigma", "Gaussian sigma", "float", 1.0, min=0.0, max=20.0),
            ParamSpec("snakes_n_points", "Control points", "int", 400, min=16, max=4000),
            ParamSpec("snakes_axis", "3D slice axis", "int", 0, min=0, max=2),
        ),
        needs_reference_layer=True,
    ),
    GuiToolSpec(
        "sk_ridge", "Filters", "Ridge / vesselness (skimage)",
        (
            ParamSpec("sk_method", "Method", "choice", "frangi", choices=_sk("RIDGE_METHODS")),
            ParamSpec("hessian_sigmas", "Sigma scales (comma-separated)", "str", ""),
            ParamSpec("black_ridges", "Dark ridges on a bright background", "bool", False),
        ),
        description=(
            "Frangi, Sato or Meijering ridge enhancement. Bright ridges by "
            "default, which is the contrast-filled-vessel case."
        ),
    ),
    GuiToolSpec(
        "vmtk_vessel_enhancement",
        "Filters",
        "Vessel enhancement (VMTK)",
        (
            ParamSpec("vmtk_method", "Method", "choice", "frangi", choices=("frangi", "sato", "ved", "vedm")),
            ParamSpec("sigma_min", "Smallest scale σ (mm)", "float", 0.5, min=0.05, max=20.0),
            ParamSpec("sigma_max", "Largest scale σ (mm)", "float", 3.0, min=0.05, max=50.0),
            ParamSpec("sigma_steps", "Scales", "int", 5, min=1, max=20),
            ParamSpec("bright_vessels", "Bright vessels (TOF / CTA)", "bool", True),
            ParamSpec("ved_iterations", "VED iterations", "int", 1, min=1, max=20),
        ),
        needs_3d=True,
        run_mode="notify",
        description=(
            "vmtkimagevesselenhancement: multiscale Frangi or Sato vesselness, or vesselness-"
            "enhancing diffusion (VED / VED-M, Manniesing 2006) that smooths along the vessels "
            "and keeps their edges. Scales are in millimetres. Adds a new image layer."
        ),
    ),
    GuiToolSpec(
        "sk_edge", "Filters", "Edges (skimage)",
        (
            ParamSpec("sk_method", "Operator", "choice", "sobel", choices=_sk("EDGE_METHODS")),
            ParamSpec("sk_direction", "Direction", "choice", "magnitude",
                      choices=_sk("EDGE_DIRECTIONS")),
            ParamSpec("sk_axis", "Slice axis (2D-only variants)", "int", 0, min=0, max=3),
        ),
        description=(
            "Sobel, Scharr, Prewitt, Roberts or Farid. The gradient magnitude runs "
            "in 3D; the directional variants are 2D in scikit-image, so those are "
            "applied plane by plane along the slice axis."
        ),
    ),
    GuiToolSpec(
        "sk_laplace", "Filters", "Laplacian (skimage)",
        (ParamSpec("sk_radius", "Kernel size", "int", 3, min=1, max=31),),
        description="Second-derivative edge and blob response.",
    ),
    GuiToolSpec(
        "sk_blur", "Filters", "Gaussian / difference of Gaussians (skimage)",
        (
            ParamSpec("sk_method", "Method", "choice", "gaussian", choices=_sk("BLUR_METHODS")),
            ParamSpec("sk_sigma", "Sigma", "float", 1.0, min=0.0, max=64.0),
            ParamSpec("sk_sigma_high", "High sigma (DoG)", "float", 2.0, min=0.0, max=128.0),
        ),
        description=(
            "Gaussian smoothing, or a band-pass between two Gaussians. The high "
            "sigma must exceed the low one."
        ),
    ),
    GuiToolSpec(
        "sk_median", "Filters", "Median (skimage)",
        (ParamSpec("sk_radius", "Radius (voxels)", "int", 1, min=1, max=32),),
        description="Median over a cube of the given radius; removes salt-and-pepper noise.",
    ),
    GuiToolSpec(
        "sk_unsharp", "Filters", "Unsharp mask (skimage)",
        (
            ParamSpec("sk_radius_f", "Radius", "float", 1.0, min=0.1, max=64.0),
            ParamSpec("sk_amount", "Amount", "float", 1.0, min=0.0, max=10.0),
        ),
        description="Sharpen by adding back a scaled high-frequency residual.",
    ),
    GuiToolSpec(
        "sk_butterworth", "Filters", "Butterworth (skimage)",
        (
            ParamSpec("sk_cutoff", "Cutoff (fraction of Nyquist)", "float", 0.1,
                      min=0.001, max=0.499),
            ParamSpec("sk_order", "Order", "int", 2, min=1, max=16),
            ParamSpec("sk_highpass", "High pass", "bool", True),
        ),
        description="Frequency-domain high- or low-pass with a smooth roll-off.",
    ),
    GuiToolSpec(
        "sk_gabor", "Filters", "Gabor (skimage)",
        (
            ParamSpec("sk_frequency", "Frequency", "float", 0.2, min=0.01, max=2.0),
            ParamSpec("sk_theta", "Orientation (degrees)", "float", 0.0, min=0.0, max=180.0),
            ParamSpec("sk_axis", "Slice axis", "int", 0, min=0, max=3),
        ),
        description=(
            "Oriented texture response, as the magnitude of the two quadrature "
            "filters. 2D in scikit-image, so a volume is filtered plane by plane."
        ),
    ),
    GuiToolSpec(
        "sk_threshold_global", "Filters", "Global threshold (skimage)",
        (ParamSpec("sk_method", "Rule", "choice", "otsu", choices=_sk("GLOBAL_THRESHOLDS")),),
        multilabel=True,
        description=(
            "Binarise with one automatically-chosen cut: Otsu, Li, Yen, IsoData, "
            "mean, minimum or triangle."
        ),
    ),
    GuiToolSpec(
        "sk_threshold_multiotsu", "Filters", "Multi-Otsu threshold (skimage)",
        (ParamSpec("sk_classes", "Classes", "int", 3, min=2, max=8),),
        multilabel=True,
        description="Split the intensities into several bands; the output is the band index.",
    ),
    GuiToolSpec(
        "sk_threshold_local", "Filters", "Local threshold (skimage)",
        (
            ParamSpec("sk_method", "Rule", "choice", "local", choices=_sk("LOCAL_THRESHOLDS")),
            ParamSpec("sk_block", "Window size (odd)", "int", 35, min=3, max=999),
            ParamSpec("sk_offset", "Offset", "float", 0.0, min=-1e6, max=1e6),
            ParamSpec("sk_axis", "Slice axis", "int", 0, min=0, max=3),
        ),
        multilabel=True,
        description=(
            "Threshold against a locally-computed surface — Gaussian mean, Niblack "
            "or Sauvola — which holds up where uneven illumination defeats a single "
            "global cut."
        ),
    ),
    GuiToolSpec(
        "sk_threshold_hysteresis", "Filters", "Hysteresis threshold (skimage)",
        (
            ParamSpec("sk_low", "Low", "float", 0.0, min=-1e6, max=1e6),
            ParamSpec("sk_high", "High", "float", 0.0, min=-1e6, max=1e6),
        ),
        multilabel=True,
        description=(
            "Keep everything above the low cut that connects to something above the "
            "high one. Both zero picks Otsu for the high cut and half of it for the low."
        ),
    ),
    GuiToolSpec(
        "sk_rank", "Filters", "Rank filter (skimage)",
        (
            ParamSpec("sk_method", "Filter", "choice", "mean", choices=_sk("RANK_METHODS")),
            ParamSpec("sk_radius", "Radius (voxels)", "int", 2, min=1, max=32),
            ParamSpec("sk_axis", "Slice axis", "int", 0, min=0, max=3),
        ),
        description=(
            "Local-rank statistics over a footprint — mean, median, entropy, "
            "gradient, autolevel and the rest. Computed on an 8-bit copy, plane by "
            "plane."
        ),
    ),
    GuiToolSpec("dilate", "Morphology", "Dilate", _MORPH_PARAMS, multilabel=True),
    GuiToolSpec("erode", "Morphology", "Erode", _MORPH_PARAMS, multilabel=True),
    GuiToolSpec("open", "Morphology", "Open", _MORPH_PARAMS, multilabel=True),
    GuiToolSpec("close", "Morphology", "Close", _MORPH_PARAMS, multilabel=True),
    GuiToolSpec(
        "fill_holes",
        "Morphology",
        "Fill holes",
        (ParamSpec("connectivity", "Connectivity", "int", 1, min=1, max=3),),
        multilabel=True,
    ),
    GuiToolSpec(
        "label_cc",
        "Morphology",
        "Label connected components",
        (ParamSpec("connectivity", "Connectivity", "int", 1, min=1, max=3),),
    ),
    GuiToolSpec(
        "remove_small_components",
        "Morphology",
        "Remove small components",
        (
            ParamSpec("min_size", "Min size (voxels)", "int", 64, min=1, max=1_000_000),
            ParamSpec("connectivity", "Connectivity", "int", 1, min=1, max=3),
        ),
        multilabel=True,
    ),
    GuiToolSpec(
        "morph_biggest_cc",
        "Morphology",
        "Connected components",
        (
            ParamSpec("n_largest", "Keep N largest", "int", 1, min=1, max=1000),
            ParamSpec("connectivity", "Connectivity", "int", 1, min=1, max=3),
        ),
        needs_3d=True,
        multilabel=True,
    ),
    GuiToolSpec(
        "skeletonize",
        "Morphology",
        "Skeletonize / centerline",
        (_SKELETON_METHOD,),
        needs_3d=True,
        multilabel=True,
        description=(
            "1-voxel centerline skeleton of each label. VMTK (default) traces Voronoi "
            "centerlines on the label surface between its skeleton end points and draws them "
            "into the volume; native is scikit-image thinning; raycast (experimental) is "
            "EXPIGEO ray probing of the surface."
        ),
    ),
    GuiToolSpec(
        "centerline_detect_junctions",
        "Centerline",
        "Detect skeleton junctions",
        (
            ParamSpec("min_junction_degree", "Min skeleton degree", "int", 3, min=2, max=26),
            ParamSpec("reskeletonize", "Re-skeletonize mask (thick masks only)", "bool", False),
            _SKELETON_METHOD,
        ),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Mark skeleton branch points (degree ≥ N) on a 3D centerline mask."
        ),
    ),
    GuiToolSpec(
        "centerline_to_polyline",
        "Centerline",
        "To polyline",
        (
            ParamSpec(
                "min_branch_points",
                "Min branch points (0 = keep all)",
                "int",
                0,
                min=0,
                max=5000,
            ),
            ParamSpec(
                "skeletonize_mode",
                "Skeletonize input",
                "choice",
                "auto",
                choices=("auto", "always", "never"),
            ),
            ParamSpec("prune_spur_points", "Prune spurs under N points (0 = off)", "int", 0, min=0, max=200),
            ParamSpec("bridge_max_gap", "Bridge gaps up to N voxels (0 = off)", "int", 0, min=0, max=50),
            ParamSpec("smooth_window", "Smoothing window (1 = off)", "int", 5, min=1, max=20),
            ParamSpec("edge_width", "Path line width", "float", 0.35, min=0.05, max=5.0),
            _SKELETON_METHOD,
        ),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Convert a centerline mask into smoothed Napari path shapes. Per label: "
            "longest main path plus every unique branch edge through bifurcations "
            "(no dropped corridors). The graph is built on 1-voxel-thin skeletons; a "
            "thicker mask makes every voxel look like a junction and the paths come "
            "out fragmented, so “auto” thins it first when it is not already thin. "
            "Bridging reconnects a mask broken into pieces; spur pruning drops "
            "skeletonisation whiskers; min branch points is the only length prune."
        ),
    ),
    GuiToolSpec(
        "polyline_to_centerline",
        "Centerline",
        "From polyline (centerline image)",
        (
            ParamSpec("polyline_layer", "Polyline layer (Shapes / mesh polylines / Points)", "layer", ""),
            ParamSpec("label_id", "Label of unlabelled paths (0 = the mask's label under it, else 1)", "int", 0,
                      min=0, max=65535),
        ),
        needs_3d=True,
        run_mode="notify",
        description=(
            "The reverse of To polyline: draws the paths of a Shapes layer (To polyline, CPR, centerline "
            "network, centring), the Mesh panel's centerline polylines or an ordered Points layer as a "
            "1-voxel, 26-connected centerline image on the active layer's grid, each path with its own "
            "label id (paths without one take the label below, the mask's label under them, or 1). "
            "The result can feed any tool that takes a centerline image."
        ),
    ),
    GuiToolSpec(
        "vmtk_centerline_network",
        "Centerline",
        "Centerline network (VMTK)",
        (
            _SKELETON_METHOD,
            _VMTK_COVERAGE,
            ParamSpec("network_scope", "Network of", "choice", "all selected labels together",
                      choices=("all selected labels together", "each label separately")),
            ParamSpec("edge_width", "Path line width", "float", 0.35, min=0.05, max=5.0),
            ParamSpec("point_size", "Radius point size", "float", 0.6, min=0.05, max=10.0),
        ),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Sub-voxel centerlines of each selected label, split into branches, with the "
            "maximum-inscribed-sphere radius. VMTK: all branches (default) traces every branch, "
            "loop and separate piece, adding VMTK runs from further end points and between the ends "
            "of any skeleton branch still missed; the tree option is one run from the widest end "
            "to every other end, which skips one segment of each loop and other pieces. Native: "
            "re-centred scikit-image skeleton; raycast: EXPIGEO, experimental. The selected labels "
            "form one network by default, so the bifurcations between vessels (on label boundaries) "
            "are traced; each branch and point is tagged with its label. Draws the branch paths and "
            "radius-coloured points and reports branches, junctions, length and median diameter "
            "per label."
        ),
    ),
    GuiToolSpec(
        "centerline_center",
        "Centerline",
        "Centre centerline on the lumen",
        (
            ParamSpec("centerline_layer", "Centerline layer (none = skeleton of the mask)", "layer", ""),
            ParamSpec("center_iterations", "Centring iterations", "int", 5, min=1, max=50),
            ParamSpec("center_smooth_mm", "Smoothing along the line (mm)", "float", 0.3, min=0.0, max=10.0),
            ParamSpec("center_step_mm", "Sample step (mm, 0 = half a voxel)", "float", 0.0, min=0.0, max=5.0),
            ParamSpec("edge_width", "Path line width", "float", 0.35, min=0.05, max=5.0),
            ParamSpec("point_size", "Radius point size", "float", 0.6, min=0.05, max=10.0),
        ),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Moves a centerline onto the lumen centre of the active vessel mask (the selected "
            "labels, else every label): along the line, each point goes to the centroid of the "
            "lumen cross-section, then up the inscribed-radius ridge, where VMTK's centerlines "
            "run. The centerline can be any Shapes path (To polyline, CPR, centerline network), "
            "Mesh-panel centerline lines or points, or a skeleton mask; with none, the mask's own "
            "skeleton is centred. Adds the centred paths and radius-coloured points, and reports "
            "the shift and the inscribed radius before and after."
        ),
    ),
    GuiToolSpec(
        "centerline_cut_junctions",
        "Centerline",
        "Cut centerline at junction points",
        (
            ParamSpec("new_label_start", "First new label id (0=auto)", "int", 0, min=0, max=9999),
            ParamSpec("reskeletonize", "Re-skeletonize mask (thick masks only)", "bool", False),
            _SKELETON_METHOD,
        ),
        needs_3d=True,
        run_mode="layer",
        description=(
            "Split a label at junction markers from Detect skeleton junctions."
        ),
    ),
    GuiToolSpec(
        "siphon_correct",
        "Morphology",
        "ICA siphon centerline correction",
        (
            ParamSpec("reference_layer", "TOF / MRA image layer", "layer", ""),
            _CORRECTION_IDS,
            ParamSpec("siphon_pretess", "Pretess: remove edge / corner-only contacts", "bool", True),
            ParamSpec("siphon_resegment", "Re-segment both ICAs with one threshold", "choice", "none",
                      choices=("none", "common")),
            ParamSpec("siphon_max_cut_mm3", "Largest cut, mm³", "float", 20.0, min=0.5, max=200.0),
            _OUTPUT_DIR,
        ),
        needs_reference_layer=True,
        needs_3d=True,
        run_mode="notify",
        description=(
            "Opens the ICA siphon where its two limbs touch on TOF and closes a loop. The segmentation "
            "is kept and only the contact is removed (an intensity-weighted minimum cut). Adds the "
            "corrected labels, the removed voxels and the centerlines as layers."
        ),
    ),
    GuiToolSpec(
        "mask_genus",
        "Morphology",
        "Mask genus (topology β₁)",
        (),
        needs_3d=True,
        run_mode="notify",
    ),
    GuiToolSpec(
        "seg_get_label",
        "Segmentation",
        "Extract label → binary mask",
        (_LABEL_ID,),
    ),
    GuiToolSpec(
        "seg_combine_labels",
        "Segmentation",
        "Combine labels → mask",
        (_LABEL_IDS, _NEW_ID),
    ),
    GuiToolSpec(
        "seg_remove_labels",
        "Segmentation",
        "Remove label ids",
        (_LABEL_IDS,),
    ),
    GuiToolSpec(
        "seg_mask_image",
        "Segmentation",
        "Mask image: keep / remove regions",
        (
            ParamSpec(
                "mask_mode", "Mode", "choice", "keep inside the labels",
                choices=("keep inside the labels", "remove inside the labels"),
            ),
            ParamSpec("image_layer", "Image (none = the active layer)", "layer", ""),
            ParamSpec("mask_layer", "Mask / segmentation (none = the active layer)", "layer", ""),
            ParamSpec("mask_label_ids", "Mask label id(s) (empty = the labels shown)", "str", ""),
            ParamSpec(
                "fill_with", "Removed voxels become", "choice", "image minimum",
                choices=("image minimum", "value", "NaN"),
            ),
            ParamSpec("fill_value", "Value (with “value”)", "float", 0.0, min=-1e9, max=1e9),
            ParamSpec("margin_mm", "Margin mm (+ grows, − shrinks)", "float", 0.0, min=-200.0, max=200.0),
            ParamSpec("crop", "Crop to the kept region", "bool", False),
            ParamSpec("replace", "Replace the image (else a new layer)", "bool", False),
        ),
        description=(
            "Keep the voxels of an image that lie in a mask's labels — or remove them — "
            "using a binary or multilabel segmentation. The image and the mask can be "
            "either way round: leave one on “none” and it is the active layer. Labels: the "
            "ids typed, else the ones shown on the mask (its filter in the layer list or the "
            "Labels tab), else all. A mask on another grid is resampled; a 3D mask applies "
            "to every frame of a 3D+t image."
        ),
    ),
    GuiToolSpec(
        "seg_pet_ureter",
        "Segmentation",
        "PET ureter segmentation",
        (
            ParamSpec("reference_layer", "PET image layer", "layer", ""),
            ParamSpec("organ_layer", "Organ labels layer (optional)", "layer", ""),
            ParamSpec("body_layer", "Body mask layer", "layer", ""),
            ParamSpec("kidney_r_id", "Kidney right label id", "int", 2, min=0, max=9999),
            ParamSpec("kidney_l_id", "Kidney left label id", "int", 3, min=0, max=9999),
            ParamSpec("bladder_id", "Bladder label id", "int", 21, min=0, max=9999),
            ParamSpec("radius_mm", "Ureter tube radius (mm)", "float", 6.0, min=0.5, max=30.0),
            ParamSpec("w_pet", "PET cost weight", "float", 5.0, min=0.1, max=50.0),
            ParamSpec("suv_kind", "SUV kind", "choice", "bw", choices=("bw", "lbm", "bsa", "ibw")),
            ParamSpec("philips_factor", "Use Philips SUV factor tag", "bool", True),
            ParamSpec("revert_scaling", "Revert per-slice rescale", "bool", False),
        ),
        needs_reference_layer=True,
        needs_3d=True,
        run_mode="layer",
    ),
    GuiToolSpec(
        "seg_convex_hull_slice",
        "Segmentation",
        "Convex hull (slice-wise)",
        (ParamSpec("hull_axis", "Slice axis (0/1/2)", "int", 2, min=0, max=2),),
        needs_3d=True,
        multilabel=True,
    ),
    GuiToolSpec(
        "seg_convex_hull_3d",
        "Segmentation",
        "Convex hull (3D)",
        (),
        needs_3d=True,
        multilabel=True,
    ),
    GuiToolSpec(
        "seg_distance_transform",
        "Segmentation",
        "Distance transform (EDT)",
        (
            ParamSpec("radius_mm", "Tube radius mm (0=full map)", "float", 0.0, min=0.0, max=100.0),
            ParamSpec("edt_use_spacing", "Distance in mm (layer spacing)", "bool", True),
        ),
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_mask_union",
        "Segmentation",
        "Mask union (OR)",
        (
            ParamSpec("reference_layer", "Second mask layer", "layer", ""),
            ParamSpec("reference_label_ids", "Reference label id(s) (comma-separated)", "str", ""),
        ),
        needs_reference_layer=True,
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_mask_intersection",
        "Segmentation",
        "Mask intersection (AND)",
        (
            ParamSpec("reference_layer", "Second mask layer", "layer", ""),
            ParamSpec("reference_label_ids", "Reference label id(s) (comma-separated)", "str", ""),
        ),
        needs_reference_layer=True,
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_mask_subtract",
        "Segmentation",
        "Mask subtract (A \\ B)",
        (
            ParamSpec("reference_layer", "Subtract mask B layer", "layer", ""),
            ParamSpec("reference_label_ids", "Reference label id(s) (comma-separated)", "str", ""),
        ),
        needs_reference_layer=True,
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_mask_xor",
        "Segmentation",
        "Mask XOR",
        (
            ParamSpec("reference_layer", "Second mask layer", "layer", ""),
            ParamSpec("reference_label_ids", "Reference label id(s) (comma-separated)", "str", ""),
        ),
        needs_reference_layer=True,
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_mask_complement",
        "Segmentation",
        "Mask complement (NOT)",
        (
            ParamSpec("reference_layer", "Limit to ROI layer (optional)", "layer", ""),
        ),
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_biggest_cc",
        "Segmentation",
        "Connected components",
        (ParamSpec("n_largest", "Keep N largest", "int", 1, min=1, max=1000),),
        multilabel=True,
    ),
    GuiToolSpec(
        "seg_split_lr_cc",
        "Segmentation",
        "Split L/R (connected components)",
        (),
        needs_3d=True,
        run_mode="notify",
    ),
    GuiToolSpec(
        "seg_split_lr_midline",
        "Segmentation",
        "Split L/R (midline plane)",
        (ParamSpec("plane_x", "Midline X (voxel, 0=auto)", "int", 0, min=0),),
        needs_3d=True,
        run_mode="notify",
    ),
    GuiToolSpec(
        "seg_region_grow",
        "Segmentation",
        "Region growing (intensity)",
        (
            ParamSpec(
                "pipeline_preset",
                "Pipeline preset",
                "choice",
                "Custom",
                choices=(
                    "Custom",
                    "NeuroVasQ default (frac=0.45)",
                    "NeuroVasQ explore (frac=0.25)",
                    "NeuroVasQ ICA test (frac=0.45)",
                ),
            ),
            ParamSpec("reference_layer", "Intensity image layer", "layer", ""),
            ParamSpec("barrier_layer", "Barrier mask layer", "layer", ""),
            ParamSpec("centerline_barrier_layer", "Barrier centerline layer", "layer", ""),
            ParamSpec("barrier_other_labels", "Barrier: other labels on active mask", "bool", False),
            ParamSpec("mask_barrier_dilation_vox", "Mask barrier dilation (vox)", "int", 1, min=0, max=32),
            ParamSpec("centerline_barrier_dilation_vox", "Centerline barrier dilation (vox)", "int", 3, min=0, max=32),
            ParamSpec("seed_from_label", "Seed from label centroid", "bool", False),
            ParamSpec("seed_z", "Seed Z", "int", 0, min=0),
            ParamSpec("seed_y", "Seed Y", "int", 0, min=0),
            ParamSpec("seed_x", "Seed X", "int", 0, min=0),
            ParamSpec("threshold", "Intensity fraction", "float", 0.0, min=0.0, max=1.0),
        ),
        needs_reference_layer=True,
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_blood_flood",
        "Segmentation",
        "Blood flood (vessel tree)",
        (
            ParamSpec(
                "blood_flood_mode",
                "Mode",
                "choice",
                "expand",
                choices=("expand", "from_scratch"),
            ),
            ParamSpec(
                "reference_layer",
                "Intensity image (expand mode)",
                "layer",
                "",
            ),
            ParamSpec(
                "mask_layer",
                "ROI / brain mask (from-scratch, optional)",
                "layer",
                "",
            ),
            ParamSpec("barrier_layer", "Barrier mask layer (optional)", "layer", ""),
            ParamSpec("hyst_low_factor", "Hysteresis low factor", "float", 3.0, min=0.1, max=20.0),
            ParamSpec("hyst_high_factor", "Hysteresis high factor", "float", 0.5, min=0.01, max=5.0),
            ParamSpec("thicken_iter", "Thicken iterations", "int", 0, min=0, max=20),
            ParamSpec(
                "thin_vesselness_percentile",
                "Thin vesselness percentile (<0 off)",
                "float",
                55.0,
                min=-1.0,
                max=100.0,
            ),
            ParamSpec(
                "frangi_sigmas",
                "Frangi sigmas (comma-separated)",
                "str",
                "0.5,1.0,1.5,2.0,2.5",
            ),
            ParamSpec("min_cc_voxels", "Min tree CC size (from-scratch)", "int", 5, min=1, max=100000),
            ParamSpec("connectivity", "Connectivity", "int", 3, min=1, max=3),
        ),
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_mouse_brain",
        "Segmentation",
        "Mouse brain (ANTsPyNet)",
        (
            ParamSpec(
                "mouse_brain_mode",
                "Mode",
                "choice",
                "extraction",
                choices=("extraction", "parcellation"),
            ),
            ParamSpec(
                "mouse_modality",
                "Modality (extraction)",
                "choice",
                "t2",
                choices=("t2", "ex5coronal", "ex5sagittal"),
            ),
            ParamSpec(
                "which_parcellation",
                "Parcellation scheme",
                "choice",
                "nick",
                choices=("nick", "tct", "jay"),
            ),
            ParamSpec("do_n4", "N4 bias correction first", "bool", True),
            ParamSpec("fix_spacing", "Auto-fix unit spacing → ~20 mm FOV", "bool", True),
            ParamSpec("binarize", "Binarize extraction (thresh 0.5)", "bool", True),
            ParamSpec("return_isotropic_output", "Isotropic output resampling", "bool", False),
            ParamSpec("reference_layer", "Brain mask layer (parcellation, optional)", "layer", ""),
        ),
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_brain_extraction",
        "Segmentation",
        "Brain extraction (ANTsPyNet)",
        (
            ParamSpec(
                "brain_modality",
                "Modality",
                "choice",
                "t1",
                choices=(
                    "t1",
                    "t1nobrainer",
                    "t1combined",
                    "t1threetissue",
                    "t1hemi",
                    "t1lobes",
                    "flair",
                    "t2",
                    "t2star",
                    "bold",
                    "fa",
                    "mra",
                    "t1t2infant",
                    "t1infant",
                    "t2infant",
                ),
            ),
            ParamSpec("image2_layer", "Second modality layer (optional)", "layer", ""),
        ),
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_mra_vessel",
        "Segmentation",
        "MRA-TOF vessel segmentation (ANTsPyNet)",
        (
            ParamSpec("mask_layer", "Brain mask layer (optional; auto if none)", "layer", ""),
            ParamSpec("prediction_batch_size", "Prediction batch size", "int", 2, min=1, max=64),
            ParamSpec("patch_stride_length", "Patch stride length", "int", 32, min=8, max=128),
        ),
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_dkt",
        "Segmentation",
        "DKT parcellation (ANTsPyNet)",
        (
            ParamSpec("dkt_preprocessing", "Preprocessing", "bool", True),
            ParamSpec("dkt_lobar", "Lobar parcellation", "bool", False),
            ParamSpec("dkt_denoising", "Denoising", "bool", True),
            ParamSpec("dkt_version", "Model version", "int", 0, min=0, max=2),
        ),
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_adjust_masks",
        "Segmentation",
        "Adjust masks (overlap slices only)",
        (ParamSpec("reference_layer", "Second mask layer", "layer", ""),),
        needs_reference_layer=True,
        needs_3d=True,
    ),
    GuiToolSpec(
        "seg_totalsegmentator",
        "Segmentation",
        "TotalSegmentator (CLI)",
        (_OUTPUT_DIR, _TASK),
        needs_3d=True,
        multilabel=True,
        description=(
            "Segment the active volume with TotalSegmentator and add the multilabel "
            "mask as a Labels layer. Runs locally, or on the cluster via Run SGE."
        ),
    ),
    GuiToolSpec(
        "seg_topbrain",
        "Segmentation",
        "ToPBrain vessels (nnU-Net)",
        (
            ParamSpec(
                "topbrain_model",
                "Model",
                "choice",
                _TOPBRAIN_MODELS[0],
                choices=_TOPBRAIN_MODELS,
            ),
            ParamSpec(
                "topbrain_modality",
                "Modality",
                "choice",
                "auto",
                choices=_topbrain_modality_choices(),
            ),
            ParamSpec("topbrain_postprocess", "Post-process the prediction", "bool", True),
            ParamSpec(
                "topbrain_min_volume_mm3",
                "Drop islands under (mm³)",
                "float",
                5.0,
                min=0.0,
                max=1000.0,
            ),
            ParamSpec("topbrain_largest_only", "Keep only the largest island per class", "bool", False),
            ParamSpec(
                "topbrain_repair_gaps_mm",
                "Repair gaps up to (mm, 0 = off)",
                "float",
                0.0,
                min=0.0,
                max=20.0,
            ),
            ParamSpec("topbrain_folds", "Folds (blank = every finished fold)", "str", ""),
            _OUTPUT_DIR,
        ),
        needs_3d=True,
        multilabel=True,
        description=(
            "Segment the brain vasculature of the active volume with a trained "
            "ToPBrain nnU-Net, and add the result as a multilabel Labels layer. The "
            "model list is read from stage 2's provenance on whichever roots this "
            "host can see, so it is what you can actually run — each entry shows the "
            "class count, the loss and how many folds finished. “Modality” harmonises "
            "the input the way training did; leave it on auto unless the volume is "
            "already in nnU-Net raw form, in which case pick “already harmonised” "
            "(predicting on unharmonised intensities is silently wrong, not an "
            "error). Post-processing removes islands; gap repair is off by default "
            "because it is a hypothesis about the failure mode and belongs tuned on "
            "cross-validation. Runs on GPU when GPU computing is on, otherwise CPU, "
            "or on the cluster via Run SGE."
        ),
    ),
    GuiToolSpec(
        "seg_eicab",
        "Segmentation",
        "eICAB cluster (CLI)",
        (_OUTPUT_DIR,),
        run_mode="notify",
    ),
    GuiToolSpec(
        "seg_eicab_postprocess",
        "Segmentation",
        "eICAB post-process (refine, extend, grow, siphon)",
        (
            ParamSpec("reference_layer", "TOF / MRA image layer", "layer", ""),
            ParamSpec("eicab_pp_remove_acha", "Drop the anterior choroidal arteries (17, 18)", "bool", True),
            ParamSpec("eicab_pp_resegment", "Re-segment every label at its local half maximum", "bool", True),
            ParamSpec("eicab_pp_extend", "ICAs down to the image floor (multi-scale Frangi)", "bool", True),
            ParamSpec("eicab_pp_loop_fill", "ICA loops below the siphon: fill the inner-wall notches", "bool", True),
            ParamSpec("eicab_pp_distal", "Also the WB_pp layer: ACAs / MCAs / PCAs / SCAs grown along the Frangi tree", "bool", True),
            ParamSpec("eicab_pp_aca_guard", "ACAs: AComm sides + midline guard", "bool", True),
            ParamSpec("eicab_pp_siphon", "ICA siphon correction (minimum cut)", "bool", True),
            ParamSpec("eicab_pp_distal_ids", "Label ids grown distally", "str", "5,6,7,8,13,14,15,16"),
            ParamSpec("eicab_pp_icas", "ICA label ids (to the floor, siphon)", "str", "1,2"),
            _OUTPUT_DIR,
        ),
        needs_reference_layer=True,
        needs_3d=True,
        run_mode="notify",
        description=(
            "Stage 1's eICAB post-process on a label layer: the anterior choroidals dropped, each label re-drawn "
            "at its local half maximum, the ICAs followed to the image floor along a multi-scale "
            "Frangi tree (the basilar is not extended) and their loops below the siphon filled where the "
            "inner wall came out dark, each label kept to its largest component with its holes "
            "filled after every step, and the ICA siphon loops cut: the CW_pp layer. With the distal growth, also the WB_pp layer: the ACAs / MCAs / PCAs / SCAs grown "
            "distally in competition, the ACA / MCA growth labelled A2 / M2. The table lists, per label, the "
            "voxels before / after, each extension, the distal growth and the siphon cuts."
        ),
    ),
    GuiToolSpec(
        "viz_vessel_cpr",
        "Visualization",
        "Vessel CPR (flattened vessel)",
        (
            ParamSpec("image_layer", "Intensity image (optional)", "layer", ""),
            ParamSpec("wall_layer", "Wall mask (optional)", "layer", ""),
            ParamSpec("centerline_layer", "Centerlines (optional: image, Shapes paths, mesh polylines or Points)", "layer", ""),
            ParamSpec("step_mm", "Station spacing (mm)", "float", 0.5, min=0.1, max=5.0),
            ParamSpec("upsample", "Upsample image + mask (1 = off)", "float", 1.0, min=1.0, max=4.0),
            ParamSpec("join_gap_vox", "Join vessel pieces up to N voxels (0 = off)", "int", 8, min=0, max=50),
            _SKELETON_METHOD,
        ),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Straighten a vessel by curved planar reformation. The active layer is the "
            "lumen mask and the label selection picks which vessels to flatten; the "
            "image, a wall mask and ready-made centerlines are all optional. The image "
            "is resampled along the centerline so the vessel is drawn flat left-to-right, "
            "with the lumen and wall overlaid and the long axis in millimetres. Click a "
            "column to see that station's true cross-section and where it is in 3D. "
            "Centerlines are skeletonised from the mask when none is supplied, and a "
            "vessel that arrives in several disconnected pieces is threaded back "
            "together first so the whole of it is reformatted."
        ),
    ),
    GuiToolSpec(
        "viz_ortho_views",
        "Visualization",
        "Orthogonal views (axial / coronal / sagittal)",
        (),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Open the three orthogonal slice views of the active volume in one dock, "
            "linked by a shared crosshair. From there the same three cuts can be shown "
            "as planes in the 3D canvas, and the volume clipped at one of them to see "
            "inside it."
        ),
    ),
    GuiToolSpec(
        "viz_pet_hotspots",
        "Visualization",
        "PET / SUV hotspots (Napari)",
        (
            ParamSpec("reference_layer", "Intensity / SUV layer", "layer", ""),
            ParamSpec("hotspot", "Hotspot mode", "choice", "top_percent", choices=("top_percent", "top_k", "threshold")),
            ParamSpec("top_percent", "Top percent", "float", 0.1, min=0.01, max=100.0),
            ParamSpec("max_points", "Max points", "int", 20000, min=100, max=500000),
            ParamSpec("point_size", "Point size", "float", 6.0, min=0.1, max=100.0),
            ParamSpec(
                "cmap",
                "SUV colormap",
                "choice",
                "viridis",
                choices=("viridis", "turbo", "magma", "inferno", "plasma", "cividis", "hot", "coolwarm"),
            ),
        ),
        needs_reference_layer=True,
        needs_3d=True,
        run_mode="notify",
    ),
    GuiToolSpec(
        "viz_flowshow",
        "Visualization",
        "4D flow vectors (Napari)",
        (
            ParamSpec("ap_layer", "AP phase layer", "layer", ""),
            ParamSpec("rl_layer", "RL phase layer", "layer", ""),
            ParamSpec("fh_layer", "FH phase layer", "layer", ""),
            ParamSpec("reference_layer", "Vessel mask layer", "layer", ""),
            ParamSpec("time_index", "Initial cardiac phase", "int", 0, min=0, max=64),
            ParamSpec("max_points", "Max vector glyphs", "int", 4000, min=100, max=100000),
            ParamSpec(
                "length_scale",
                "Max arrow length in voxels (at 95th %ile speed)",
                "float",
                5.0,
                min=0.5,
                max=50.0,
            ),
            ParamSpec("cmap", "Speed colormap", "str", "turbo"),
            ParamSpec(
                "sync_dims",
                "Update vectors when dims slider moves",
                "bool",
                True,
            ),
        ),
        needs_reference_layer=True,
        needs_3d=True,
        run_mode="notify",
    ),
    GuiToolSpec(
        "viz_flow_traces",
        "Visualization",
        "4D Flow particle tracing (VMTK)",
        (
            ParamSpec("ap_layer", "AP phase layer", "layer", ""),
            ParamSpec("rl_layer", "RL phase layer", "layer", ""),
            ParamSpec("fh_layer", "FH phase layer", "layer", ""),
            ParamSpec("reference_layer", "Spatial reference layer (optional)", "layer", ""),
            ParamSpec("time_index", "Initial cardiac phase", "int", 0, min=0, max=64),
            ParamSpec("trace_mode", "Trace mode", "choice", "streamlines", choices=("streamlines", "pathlines")),
            ParamSpec(
                "trace_display",
                "Display (particles use pathlines)",
                "choice",
                "lines",
                choices=("lines", "particles", "both"),
            ),
            ParamSpec("n_seeds", "Seed count", "int", 64, min=1, max=10000),
            ParamSpec(
                "max_length",
                "Max length (mm; pathline horizon in seconds if pathlines)",
                "float",
                35.0,
                min=0.01,
                max=500.0,
            ),
            ParamSpec("dt_seconds", "Time between phases (s)", "float", 1.0, min=0.001, max=60.0),
            ParamSpec("min_speed", "Drop seeds slower than (mm/s)", "float", 1.0, min=0.0, max=10000.0),
            ParamSpec("stream_seed", "Random seed", "int", 42, min=0, max=999999),
            ParamSpec(
                "integration_direction",
                "Integration direction (streamlines)",
                "choice",
                "forward",
                choices=("forward", "backward", "both"),
            ),
            ParamSpec("seed_mode", "Seed placement", "choice", "planar", choices=("planar", "volume")),
            ParamSpec("seed_plane_axis", "Planar seed axis (0/1/2)", "int", 2, min=0, max=2),
            ParamSpec("seed_plane_side", "Planar seed side", "choice", "min", choices=("min", "max")),
            ParamSpec(
                "color_metric",
                "Color by",
                "choice",
                "speed",
                choices=("speed", "integration_time", "arc_length", "fixed"),
            ),
            ParamSpec(
                "cmap",
                "Colormap",
                "choice",
                "turbo",
                choices=("turbo", "viridis", "plasma", "inferno", "magma", "cividis", "coolwarm", "hsv"),
            ),
            ParamSpec("per_vertex_color", "Per-vertex color gradient", "bool", True),
            ParamSpec("resample_paths", "Resample paths uniformly", "bool", False),
            ParamSpec("resample_spacing_vox", "Resample spacing (vox)", "float", 0.5, min=0.1, max=5.0),
            ParamSpec("edge_width", "Path line width (vox)", "float", 0.25, min=0.05, max=10.0),
            ParamSpec("opacity", "Trace opacity", "float", 0.55, min=0.05, max=1.0),
            ParamSpec("sync_dims", "Update traces when dims slider moves", "bool", True),
            ParamSpec("particle_size", "Particle size (world units, mm)", "float", 1.0, min=0.05, max=20.0),
            ParamSpec("particle_trail", "Particle trail (dots)", "int", 4, min=0, max=30),
            ParamSpec(
                "particle_cycle_seconds", "Particle playback: one cycle in (s)", "float", 4.0, min=0.25, max=120.0
            ),
            ParamSpec("particle_autoplay", "Start particle playback", "bool", True),
        ),
        needs_reference_layer=True,
        needs_3d=True,
        run_mode="notify",
        description=(
            "Particle traces through the 4D-flow velocity field with VMTK's temporal stream "
            "tracer (vmtkparticletracer), in millimetres and seconds. Streamlines follow the "
            "frozen phase under the dims slider; pathlines are released at that phase and "
            "advected through the cardiac cycle (periodic) for 'max length' seconds. Seeds are "
            "random mask voxels (planar: the min/max slab along an axis). Every phase is traced "
            "up front, so scrubbing and playback are instant. Display 'particles' replays the "
            "pathlines of every release phase as moving spheres looping through the cycle (colour "
            "as above, fading trail); 'both' adds them over the lines. Play / pause, speed, size and "
            "trail stay adjustable in the 'Flow particles' panel."
        ),
    ),
    GuiToolSpec(
        "viz_cross_sections_generic",
        "Visualization",
        "Cross-sections (mask + image)",
        (
            ParamSpec("image_layer", "Intensity image (optional)", "layer", ""),
            ParamSpec("centerline_layer", "Centerlines (optional: image, Shapes paths, mesh polylines or Points)", "layer", ""),
            ParamSpec("cross_section_radius_vox", "Plane half-size (vox)", "float", 12.0,
                      min=2.0, max=200.0),
            ParamSpec("cross_section_res", "Plane resolution (0=auto)", "int", 0, min=0, max=1024),
            ParamSpec("interp_vals", "Samples per voxel (auto res)", "int", 4, min=1, max=16),
            ParamSpec("measure_resegment", "Resegment in cross-section plane", "bool", False),
            ParamSpec("cs_supersampling", "Supersample plane (~4x)", "bool", True),
            ParamSpec("thr_algorithm", "2D threshold method", "choice", "lsthr",
                      choices=("lsthr", "otsu", "lthr")),
            ParamSpec("centerline_window", "Tangent window", "choice", "5", choices=("5", "3")),
            ParamSpec("show_segmentation_3d", "Show segmentation in 3D", "bool", True),
            _SKELETON_METHOD,
        ),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Click a centerline in 3D to measure the vessel's true perpendicular "
            "cross-section. The active layer is the segmentation mask; the image "
            "and ready-made centerlines are optional — without centerlines they "
            "are skeletonised from the mask. Unlike the 4D-flow tool this needs no "
            "phase volumes and reads nothing off disk, so it works on any "
            "segmentation. Branches are named through the label mapping, and flow "
            "waveforms are simply absent since there is no velocity to measure."
        ),
    ),
    GuiToolSpec(
        "viz_vessel_cross_sections",
        "Visualization",
        "Vessel cross-sections",
        (
            ParamSpec("cd_layer", "Complex difference image layer", "layer", ""),
            ParamSpec("ap_layer", "AP phase layer", "layer", ""),
            ParamSpec("rl_layer", "RL phase layer", "layer", ""),
            ParamSpec("fh_layer", "FH phase layer", "layer", ""),
            ParamSpec("segmentation_layer", "Segmentation mask (optional)", "layer", ""),
            ParamSpec("cross_section_radius_vox", "Plane half-size (vox)", "float", 12.0, min=1.0),
            ParamSpec("cross_section_res", "Plane resolution (0=auto)", "int", 0, min=0, max=1024),
            ParamSpec("interpolate_plane", "Interpolate plane sampling", "bool", True),
            ParamSpec("interp_vals", "Samples per voxel (auto res)", "int", 4, min=1, max=16),
            ParamSpec("measure_resegment", "Resegment in cross-section plane", "bool", False),
            ParamSpec(
                "cs_supersampling",
                "Supersample plane (~4×)",
                "bool",
                True,
            ),
            ParamSpec(
                "thr_algorithm",
                "2D threshold method",
                "choice",
                "lsthr",
                choices=("otsu", "lsthr", "lthr"),
            ),
            ParamSpec(
                "centerline_window",
                "Tangent window",
                "choice",
                "5",
                choices=("3", "5"),
            ),
            ParamSpec("show_segmentation_3d", "Show segmentation in 3D", "bool", True),
        ),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Active layer = centerline mask; pick CD, phases, and optional segmentation. "
            "Click in 3D for oblique cross-sections; optional supersampling (~4×) for "
            "finer in-plane resegmentation or mask upsampling. Flow is signed along each "
            "vessel's flow direction (stage-6 conventions; arrows mark the oriented tangent "
            "at every measured station). Dock toggles: flow direction along all vessels, and "
            "animated through-plane flow vectors on the picked plane."
        ),
    ),
    GuiToolSpec(
        "viz_vessel_hemo",
        "Visualization",
        "PITC / PWV hemodynamics",
        (
            ParamSpec("ap_layer", "AP phase layer", "layer", ""),
            ParamSpec("rl_layer", "RL phase layer", "layer", ""),
            ParamSpec("fh_layer", "FH phase layer", "layer", ""),
            ParamSpec("reference_layer", "Angio / CD layer", "layer", ""),
            ParamSpec(
                "heart_rate_json",
                "Cardiac metadata JSON (HeartRate)",
                "str",
                "",
            ),
            ParamSpec(
                "root_region",
                "Root region",
                "choice",
                "All",
                choices=("All", "L_ICA", "R_ICA", "Basilar"),
            ),
            ParamSpec("quality_thresh", "Quality threshold", "float", 2.5, min=0.0, max=4.0),
            ParamSpec(
                "quality_metric",
                "Quality metric",
                "choice",
                "stdv_from_mean",
                choices=("stdv_from_mean", "waveform"),
            ),
            ParamSpec("stride", "Station stride", "int", 1, min=1, max=50),
            ParamSpec(
                "cross_section_radius_vox",
                "Cross-section radius (vox)",
                "float",
                10.0,
                min=1.0,
            ),
            ParamSpec("measure_resegment", "Resegment in-plane", "bool", False),
            ParamSpec(
                "cs_supersampling",
                "Supersample plane (~4×)",
                "bool",
                True,
            ),
            ParamSpec("label_constrain", "Constrain to vessel label", "bool", True),
            ParamSpec(
                "station_point_size",
                "Station point size",
                "float",
                2.5,
                min=0.1,
                max=100.0,
            ),
        ),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Active layer = stage-4 multilabel segmentation. Requires AP/RL/FH and "
            "angio/CD layers. Runs PITC and PWV together; switch plots and station "
            "coloring in the diagnostics dock."
        ),
    ),
    GuiToolSpec(
        "viz_tof_morphometrics",
        "Visualization",
        "TOF morphometrics (stage7)",
        (
            ParamSpec(
                "stage7_dir",
                "Stage-7 morphometrics directory",
                "str",
                "",
            ),
            ParamSpec(
                "reference_layer",
                "Reference image layer (affine)",
                "layer",
                "",
            ),
            ParamSpec(
                "color_by",
                "Color samples by",
                "choice",
                "radius",
                choices=("radius", "stenosis", "curvature"),
            ),
            ParamSpec("point_size", "Sample point size", "float", 2.0, min=0.1, max=50.0),
            ParamSpec("edge_width", "Centerline width", "float", 0.35, min=0.05, max=5.0),
        ),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Load stage-7 centerline VTPs from neurovasq/stage7_morphometrics/centerlines/. "
            "Paths are drawn as polylines; samples are colored by radius, stenosis, or "
            "curvature. Set stage7_dir to the subject stage7 folder."
        ),
    ),
    GuiToolSpec(
        "export_view_png",
        "Visualization",
        "Export 3D view (PNG)",
        (
            ParamSpec("output_path", "Output PNG path", "str", "view.png"),
            ParamSpec("canvas_only", "Canvas only (no window chrome)", "bool", True),
        ),
        run_mode="notify",
        description=(
            "Save a PNG of the Napari 3D canvas (camera, orientation, colormap) "
            "matching the current viewer."
        ),
    ),
    GuiToolSpec(
        "export_view_gif",
        "Visualization",
        "Export 3D view (GIF, 4D)",
        (
            ParamSpec("output_path", "Output GIF path", "str", "view.gif"),
            ParamSpec("gif_fps", "Frames per second", "float", 8.0, min=0.5, max=60.0),
            ParamSpec("time_axis", "Time axis (-1=auto)", "int", -1, min=-1, max=7),
            ParamSpec("canvas_only", "Canvas only (no window chrome)", "bool", True),
        ),
        run_mode="notify",
        description=(
            "Animate the 3D view over the time/cardiac slider (4D images or synced "
            "4D flow-vector overlays)."
        ),
    ),
    GuiToolSpec(
        "volume_projection",
        "Transform",
        "Volume projection",
        (
            ParamSpec("projection_axis", "Axis (-1=auto Z)", "int", -1, min=-1, max=7),
            ParamSpec(
                "projection_method",
                "Method",
                "choice",
                "max",
                choices=("max", "mean", "median", "min", "std", "sum"),
            ),
        ),
        description=(
            "Collapse a 3D or 4D image along one axis (max, mean, median, min, std, sum)."
        ),
    ),
    # Interpolation
    GuiToolSpec(
        "interp_resample_axes",
        "Interpolation",
        "Resample axes (up / down-sample)",
        (
            ParamSpec("interp_axes", "Axes (e.g. all · 2 · X,Y · T)", "str", "all"),
            ParamSpec("interp_mode", "Target given as", "choice", "factor", choices=("factor", "spacing", "size")),
            ParamSpec("interp_values", "Factor / spacing / size (one, or one per axis)", "str", "2"),
            ParamSpec(
                "interp_order", "Interpolation", "choice", "linear",
                choices=("nearest", "linear", "quadratic", "cubic", "quartic", "quintic"),
            ),
            ParamSpec("interp_antialias", "Anti-alias axes that shrink", "bool", True),
            ParamSpec(
                "interp_label_method", "Masks: nearest or shape-based (smooth)", "choice", "shape",
                choices=("shape", "nearest"),
            ),
        ),
        run_mode="notify",
        description=(
            "Up- or down-sample any axes — spatial, or time on a 3D+t layer — by a factor "
            "(2 doubles, 0.5 halves), to a spacing (mm / s) or to a voxel count. The field of "
            "view is kept and the result overlays the source. Masks resample by nearest "
            "neighbour or shape-based interpolation, which turns a staircase into a smooth "
            "surface when upsampling."
        ),
    ),
    GuiToolSpec(
        "interp_block_reduce",
        "Interpolation",
        "Downsample by blocks (mean / max / majority)",
        (
            ParamSpec("interp_axes", "Axes (e.g. all · 2 · X,Y · T)", "str", "all"),
            ParamSpec("interp_factors", "Block size (one, or one per axis)", "str", "2"),
            ParamSpec(
                "interp_reduce", "Reduction", "choice", "mean",
                choices=("mean", "max", "min", "median", "sum", "mode"),
            ),
        ),
        run_mode="notify",
        description=(
            "Integer downsampling: each block of voxels becomes one, by its mean, max, min, "
            "median or sum. Label maps take a majority vote (mode), so no new ids appear."
        ),
    ),
    GuiToolSpec(
        "interp_mask_slices",
        "Interpolation",
        "Interpolate mask between slices",
        (
            ParamSpec("interp_slice_axes", "Axes (auto = sparsest per label; e.g. 2 or X,Z)", "str", "auto"),
            ParamSpec(
                "interp_slice_method", "Method", "choice", "shape", choices=("shape", "nearest"),
            ),
            ParamSpec("interp_max_gap", "Skip gaps longer than (slices, 0 = any)", "int", 0, min=0, max=10000),
            ParamSpec("interp_overwrite", "May overwrite other labels", "bool", False),
        ),
        run_mode="notify",
        description=(
            "Draw a mask on every few slices and fill the ones between: each shown label is "
            "morphed from one annotated slice to the next (shape-based, signed distance) or "
            "copied from the nearest. Several axes are filled independently and united. "
            "'Replace active' writes into the layer itself."
        ),
    ),
    GuiToolSpec(
        "interp_fill_slices",
        "Interpolation",
        "Fill missing slices",
        (
            ParamSpec("interp_axis", "Axis (e.g. 2 or Z)", "str", "2"),
            ParamSpec("interp_slices", "Slices (e.g. 10,14-16; empty = auto)", "str", ""),
            ParamSpec("interp_order", "Interpolation", "choice", "linear", choices=("nearest", "linear")),
        ),
        run_mode="notify",
        description=(
            "Rebuild dropped or corrupted slices from their neighbours along an axis — the "
            "listed ones, or by default every slice that holds a NaN or is empty between "
            "slices with data."
        ),
    ),
    # Time (3D+t)
    GuiToolSpec(
        "time_extract_frame",
        "Time & frequency",
        "3D+t: extract time frame",
        (ParamSpec("time_frame", "Frame (-1 = current)", "int", -1, min=-1, max=100000),),
        run_mode="notify",
        description="One time point of the active 3D+t layer as a 3D layer on its spatial grid.",
    ),
    GuiToolSpec(
        "time_projection",
        "Time & frequency",
        "3D+t: temporal projection",
        (
            ParamSpec(
                "time_method", "Method", "choice", "max",
                choices=("max", "mean", "min", "std", "sum", "median", "ttp", "auc"),
            ),
        ),
        run_mode="notify",
        description=(
            "Collapse time: MIP, mean, std… or perfusion-style maps — ttp (time to peak, s) "
            "and auc (area under the curve)."
        ),
    ),
    GuiToolSpec(
        "time_curve",
        "Time & frequency",
        "3D+t: time–intensity curve",
        (
            ParamSpec("time_mask_layer", "Region mask (none = cursor voxel)", "layer", ""),
            ParamSpec("time_label_id", "Label id (0 = all non-zero)", "int", 0, min=0, max=99999),
            ParamSpec("time_append", "Add to the plotted curves", "bool", True),
        ),
        run_mode="notify",
        description=(
            "Plot intensity over time at the cursor voxel, or averaged over a mask (label) — "
            "bolus tracking, enhancement, cine. On a monoenergetic stack it plots the spectral "
            "curve (HU vs keV). Curves can be saved as CSV."
        ),
    ),
    GuiToolSpec(
        "time_interpolate_frames",
        "Time & frequency",
        "3D+t: interpolate time frames",
        (
            ParamSpec("interp_time_mode", "Target given as", "choice", "factor", choices=("factor", "size", "spacing")),
            ParamSpec("interp_time_value", "Factor / frame count / frame interval (s)", "float", 2.0, min=0.001, max=100000.0),
            ParamSpec(
                "interp_order", "Interpolation", "choice", "linear",
                choices=("nearest", "linear", "quadratic", "cubic", "quartic", "quintic"),
            ),
        ),
        run_mode="notify",
        description=(
            "Resample the time axis of a 3D+t layer: more frames for a smoother cine or "
            "fewer to match another series. The frame interval (t_res) is updated."
        ),
    ),
    GuiToolSpec(
        "time_stack_layers",
        "Time & frequency",
        "3D+t: stack layers into a time series",
        (
            ParamSpec("stack_layers", "Layers (comma-separated; empty = visible on this grid)", "str", ""),
            ParamSpec("stack_t_res", "Frame interval s (0 = index / phase)", "float", 0.0, min=0.0, max=3600.0),
        ),
        run_mode="notify",
        description=(
            "Combine 3D image layers on one grid into a single 3D+t layer, ordered by energy for "
            "monoenergetic spectral results (40/70/100 keV…) or by cardiac phase when the layers "
            "carry one (e.g. 73 %, 78 %, 83 % reconstructions)."
        ),
    ),
    # Frequency (k-space)
    GuiToolSpec(
        "kspace_fft",
        "Time & frequency",
        "K-space (FFT)",
        (
            ParamSpec("kspace_mode", "Transform", "choice", "3d", choices=("3d", "2d")),
            ParamSpec(
                "kspace_component", "Show", "choice", "log_magnitude",
                choices=("log_magnitude", "magnitude", "phase", "real", "imag"),
            ),
            ParamSpec("kspace_add_phase", "Also add the phase layer", "bool", False),
            ParamSpec("kspace_centered", "Centred (DC in the middle)", "bool", True),
        ),
        run_mode="notify",
        description=(
            "Spatial FFT of the active image (3D, or 2D slice-by-slice; 3D+t per time point). "
            "Adds the k-space log-magnitude on the same grid and keeps the complex data for "
            "'Inverse FFT'. Uses the GPU when GPU computing is on."
        ),
    ),
    GuiToolSpec(
        "kspace_ifft",
        "Time & frequency",
        "Inverse FFT (from k-space)",
        (
            ParamSpec("kspace_mask_layer", "k-space mask (optional)", "layer", ""),
            ParamSpec("kspace_mask_remove", "Remove the masked region instead of keeping it", "bool", False),
        ),
        run_mode="notify",
        description=(
            "Back to image space from the active k-space layer. Paint a Labels mask over the "
            "k-space to keep (or remove) frequencies — e.g. the centre only for a blurred image, "
            "a line to remove a spike artefact."
        ),
    ),
    GuiToolSpec(
        "kspace_filter",
        "Time & frequency",
        "K-space filter (low/high/band-pass)",
        (
            ParamSpec(
                "kspace_filter_kind", "Filter", "choice", "lowpass",
                choices=("lowpass", "highpass", "bandpass", "bandstop"),
            ),
            ParamSpec("kspace_cutoff", "Cutoff (× Nyquist)", "float", 0.5, min=0.01, max=1.8),
            ParamSpec("kspace_cutoff_high", "Upper cutoff, band filters (× Nyquist)", "float", 0.8, min=0.01, max=1.8),
            ParamSpec("kspace_window", "Edge", "choice", "hann", choices=("hann", "gaussian", "butterworth", "ideal")),
            ParamSpec("kspace_mode", "Transform", "choice", "3d", choices=("3d", "2d")),
        ),
        run_mode="notify",
        description=(
            "FFT → radial weighting → inverse FFT. Cutoffs are fractions of the Nyquist "
            "frequency of each axis; 'ideal' edges ring (Gibbs), the others roll off smoothly."
        ),
    ),
    GuiToolSpec(
        "reg_flirt_rigid",
        "Registration",
        "FLIRT register (rigid / affine)",
        (
            ParamSpec("reference_layer", "Fixed / reference layer", "layer", ""),
            _OUTPUT_DIR,
            ParamSpec(
                "dof",
                "Degrees of freedom (6 rigid · 7 +scale · 9 traditional · 12 affine)",
                "choice",
                "6",
                choices=_REG_CHOICES["flirt_dof"],
            ),
            ParamSpec("cost", "Cost function", "choice", "corratio", choices=_REG_CHOICES["flirt_cost"]),
            ParamSpec("flirt_searchr", "Search range ±deg, all axes (0 = FLIRT default ±90)", "float", 0.0, min=0.0, max=180.0),
            ParamSpec("flirt_no_search", "No search (images already roughly aligned)", "bool", False),
            ParamSpec("flirt_interp", "Output interpolation", "choice", "trilinear", choices=_REG_CHOICES["flirt_interp"]),
            ParamSpec("flirt_bins", "Histogram bins", "int", 256, min=16, max=1024),
            _REG_LABEL_LAYER,
            _REG_ALSO_WARP,
            ParamSpec("warped_name", "Warped output filename", "str", "moving_warped.nii.gz"),
            ParamSpec("matrix_name", "Matrix output filename", "str", "affine.mat"),
        ),
        needs_reference_layer=True,
        run_mode="notify",
        description=(
            "FSL FLIRT: align the active (moving) layer to the reference. 6 DOF is rigid, "
            "7 adds a global scale, 9 per-axis scales, 12 a full affine. Writes the .mat "
            "matrix and adds the resliced moving image. A label / segmentation layer in the "
            "moving space is resliced with the same matrix, nearest neighbour; 'Also warp' "
            "reslices more layers (masks with nearest neighbour)."
        ),
    ),
    GuiToolSpec(
        "reg_flirt_apply",
        "Registration",
        "FLIRT apply transform",
        (
            ParamSpec("reference_layer", "Reference space layer", "layer", ""),
            ParamSpec("mat_path", "FLIRT matrix (.mat)", "str", ""),
            ParamSpec("out_path", "Output NIfTI path (empty=temp)", "str", ""),
            ParamSpec("interp", "Interpolation", "choice", "trilinear", choices=_REG_CHOICES["flirt_interp"]),
        ),
        needs_reference_layer=True,
        run_mode="notify",
        description="Reslice the active layer into the reference space with an existing FLIRT .mat.",
    ),
    GuiToolSpec(
        "reg_ants_register",
        "Registration",
        "ANTsPy register",
        (
            ParamSpec("reference_layer", "Fixed / reference layer", "layer", ""),
            _OUTPUT_DIR,
            ParamSpec("type_of_transform", "Transform type", "choice", "SyN", choices=_REG_CHOICES["ants_transform"]),
            ParamSpec("ants_aff_metric", "Linear-stage metric", "choice", "mattes", choices=_REG_CHOICES["ants_aff_metric"]),
            ParamSpec("ants_syn_metric", "Deformable-stage metric", "choice", "mattes", choices=_REG_CHOICES["ants_syn_metric"]),
            ParamSpec("ants_aff_iterations", "Linear iterations per level", "str", "2100,1200,1200,10"),
            ParamSpec("ants_reg_iterations", "Deformable iterations per level", "str", "40,20,0"),
            ParamSpec("ants_aff_sampling", "Linear metric sampling (bins / radius)", "int", 32, min=1, max=512),
            ParamSpec("ants_syn_sampling", "Deformable metric sampling (bins / radius)", "int", 32, min=1, max=512),
            ParamSpec("ants_grad_step", "Gradient step", "float", 0.2, min=0.001, max=5.0),
            ParamSpec("ants_flow_sigma", "Update-field smoothing (flow sigma)", "float", 3.0, min=0.0, max=50.0),
            ParamSpec("ants_total_sigma", "Total-field smoothing (total sigma)", "float", 0.0, min=0.0, max=50.0),
            ParamSpec("ants_random_seed", "Random seed (0 = random)", "int", 0, min=0, max=2**31 - 1),
            ParamSpec("ants_fixed_mask", "Fixed mask layer (optional)", "layer", ""),
            ParamSpec("ants_moving_mask", "Moving mask layer (optional)", "layer", ""),
            ParamSpec("ants_initial_transform", "Initial transform file (optional)", "str", ""),
            _REG_LABEL_LAYER,
            _REG_ALSO_WARP,
            ParamSpec("write_composite_transform", "Write composite transform", "bool", False),
            ParamSpec("verbose", "Verbose", "bool", False),
        ),
        needs_reference_layer=True,
        run_mode="notify",
        description=(
            "ants.registration of the active (moving) layer to the reference: Rigid, Affine, "
            "SyN, the antsRegistrationSyN[r/a/s/b] presets… with the stage metrics, iteration "
            "schedules and smoothing exposed. Adds the warped image and lists the forward "
            "transforms. A label / segmentation layer in the moving space is mapped with them "
            "(genericLabel, nearest-neighbour-like); 'Also warp' maps more layers (masks with "
            "genericLabel)."
        ),
    ),
    GuiToolSpec(
        "reg_ants_apply",
        "Registration",
        "ANTsPy apply transforms",
        (
            ParamSpec("reference_layer", "Fixed / reference layer", "layer", ""),
            ParamSpec("transform_paths", "Transforms (comma-separated paths)", "str", ""),
            ParamSpec("ants_invert", "Invert flags (comma-separated 0/1, optional)", "str", ""),
            ParamSpec("out_path", "Output NIfTI path (empty=temp)", "str", ""),
            ParamSpec("interpolator", "Interpolator", "choice", "linear", choices=_REG_CHOICES["ants_interpolator"]),
            ParamSpec("verbose", "Verbose", "bool", False),
        ),
        needs_reference_layer=True,
        run_mode="notify",
        description=(
            "ants.apply_transforms: map the active layer into the reference space. List the "
            "transforms in ANTs order (warp first, then affine); invert flags apply per "
            "transform (1 on an affine .mat to go fixed → moving). Use genericLabel or "
            "nearestNeighbor for masks."
        ),
    ),
    GuiToolSpec(
        "reg_fireants_register",
        "Registration",
        "FireANTs register (GPU)",
        (
            ParamSpec("reference_layer", "Fixed / reference layer", "layer", ""),
            _OUTPUT_DIR,
            ParamSpec("fireants_transform", "Stages", "choice", "rigid+affine+syn", choices=_REG_CHOICES["fireants_transform"]),
            ParamSpec("fireants_loss", "Similarity loss", "choice", "cc", choices=_REG_CHOICES["fireants_loss"]),
            ParamSpec("fireants_scales", "Pyramid scales (downsampling per level)", "str", "4,2,1"),
            ParamSpec("fireants_iterations", "Iterations per level (linear stages)", "str", "200,100,50"),
            ParamSpec("fireants_def_iterations", "Iterations per level, deformable (empty = same)", "str", ""),
            ParamSpec("fireants_lr", "Learning rate (0 = FireANTs default)", "float", 0.0, min=0.0, max=10.0),
            ParamSpec("fireants_cc_kernel", "CC kernel size (voxels)", "int", 5, min=3, max=15),
            ParamSpec("fireants_smooth_warp", "Warp smoothing sigma", "float", 0.5, min=0.0, max=10.0),
            ParamSpec("fireants_smooth_grad", "Gradient smoothing sigma", "float", 1.0, min=0.0, max=10.0),
            ParamSpec("device", "Device (e.g. cuda:0, cpu)", "str", "cuda:0"),
            _REG_LABEL_LAYER,
            _REG_ALSO_WARP,
            ParamSpec("verbose", "Verbose", "bool", False),
        ),
        needs_reference_layer=True,
        run_mode="notify",
        description=(
            "GPU registration with FireANTs: any chain of moments → rigid → affine → greedy / "
            "SyN, each stage starting from the previous one, with a multi-resolution pyramid. "
            "Transforms are saved in ANTs format, so 'FireANTs apply' or ANTsPy maps more images. "
            "A label / segmentation layer in the moving space is mapped with them (genericLabel); "
            "'Also warp' maps more layers."
        ),
    ),
    GuiToolSpec(
        "reg_fireants_apply",
        "Registration",
        "FireANTs apply transforms",
        (
            ParamSpec("reference_layer", "Fixed / reference layer", "layer", ""),
            ParamSpec("transform_paths", "Transforms (comma-separated paths)", "str", ""),
            ParamSpec("out_path", "Output NIfTI path (empty=temp)", "str", ""),
            ParamSpec("interpolator", "Interpolator", "choice", "linear", choices=_REG_CHOICES["ants_interpolator"]),
        ),
        needs_reference_layer=True,
        run_mode="notify",
        description="Map the active layer into the reference space with FireANTs (ANTs-format) transforms.",
    ),
    GuiToolSpec(
        "orient_volume",
        "Transform",
        "View / reorient orientation",
        (
            ParamSpec("orient_mode", "Action", "choice", "view", choices=("view", "reorient")),
            ParamSpec(
                "target_orientation",
                "Target orientation",
                "choice",
                "RAS",
                choices=("RAS", "LPS", "LAS", "RPS", "RSA", "LPI", "LSA", "RPI", "LIA", "RIA"),
            ),
        ),
        needs_3d=True,
        description=(
            "Show NIfTI axis codes (RAS/LPS/…) or mirror/permute the Napari display "
            "to a target layout (e.g. RAS→LAS flips left/right in the viewer)."
        ),
    ),
    GuiToolSpec(
        "reorient_volume",
        "Transform",
        "Reorient (permute / reference / mouse)",
        (
            ParamSpec(
                "reorient_mode",
                "Mode",
                "choice",
                "mouse",
                choices=("mouse", "reference", "manual"),
            ),
            ParamSpec("reference_layer", "Reference layer (optional)", "layer", ""),
            ParamSpec(
                "target_orientation",
                "Target orientation",
                "choice",
                "LAS",
                choices=("RAS", "LPS", "LAS", "RPS", "RSA", "LPI", "LSA", "RPI", "LIA", "RIA"),
            ),
            ParamSpec("permute_order", "Permute order (e.g. 0,2,1)", "str", "0,1,2"),
            ParamSpec("flip_x", "Flip axis 0 (X)", "bool", False),
            ParamSpec("flip_y", "Flip axis 1 (Y)", "bool", False),
            ParamSpec("flip_z", "Flip axis 2 (Z)", "bool", False),
            ParamSpec(
                "reset_affine",
                "Reset affine to target codes (ignore wrong header)",
                "bool",
                False,
            ),
        ),
        needs_3d=True,
        description=(
            "Physically reorient voxel data: mouse preset (AP on Z → AP on Y, LAS), "
            "match a reference layer's axis codes, or manual permute/flips/target. "
            "Use reset-affine when the header axes do not match anatomy."
        ),
    ),
    GuiToolSpec(
        "rotate_volume",
        "Transform",
        "Rotate volume",
        (
            ParamSpec("angle_degrees", "Angle (degrees, CCW)", "float", 90.0, min=-360, max=360),
            ParamSpec("axis", "Rotate around axis", "int", 2, min=0, max=2),
            ParamSpec("order", "Interpolation order (0=labels)", "int", 1, min=0, max=5),
            ParamSpec("reshape", "Expand canvas to fit", "bool", False),
        ),
        needs_3d=True,
        description=(
            "Rotate the active 3D layer around axis 0/1/2 (default Z). "
            "Use order 0 for label masks. Keep reshape off to preserve shape."
        ),
        geometric=True,
    ),
    GuiToolSpec(
        "swap_axes",
        "Transform",
        "Swap axes",
        (
            ParamSpec("swap_axis0", "First axis", "int", 0, min=0, max=3),
            ParamSpec("swap_axis1", "Second axis", "int", 1, min=0, max=3),
        ),
        needs_3d=True,
        description=(
            "Exchange two array axes of the active volume (e.g. 0↔2 to turn XYZ into ZYX). "
            "Spacing/affine columns are updated when metadata is present."
        ),
        geometric=True,
    ),
    GuiToolSpec(
        "isotropy",
        "Transform",
        "Isotropy (resample anisotropic axis)",
        (
            ParamSpec("axis", "Axis (-1=auto)", "int", -1, min=-1, max=2),
            ParamSpec("factor", "Factor (0=auto)", "float", 0.0, min=0),
            ParamSpec("order", "Interpolation order", "int", 1, min=0, max=5),
        ),
        needs_3d=True,
        geometric=True,
    ),
    GuiToolSpec(
        "resample_to",
        "Transform",
        "Resample to reference layer grid",
        (
            ParamSpec("reference_layer", "Reference layer", "layer", ""),
            ParamSpec("order", "Interpolation order (label maps use 0)", "int", 1, min=0, max=5),
        ),
        needs_reference_layer=True,
        output_on_reference_grid=True,
        geometric=True,
    ),
    GuiToolSpec(
        "oblique_slice",
        "Transform",
        "Oblique slice (mid-volume plane)",
        (
            ParamSpec("radius_vox", "Half-size (voxels)", "float", 40.0, min=1),
            ParamSpec("res", "Output resolution", "int", 256, min=16, max=1024),
            ParamSpec("order", "Interpolation order", "int", 1, min=0, max=5),
        ),
        needs_3d=True,
        geometric=True,
    ),
    GuiToolSpec(
        "neurovasq_locs",
        "Measure",
        "NeuroVasQ LOCs (generate / load CSV)",
        (
            ParamSpec("loc_mode", "LOC mode", "choice", "load_csv", choices=("load_csv", "generate")),
            ParamSpec("locs_csv", "LOCs CSV path", "str", ""),
            ParamSpec("subject", "Subject id (generate)", "str", ""),
            ParamSpec("nifti_root", "NIfTI root (generate)", "str", ""),
            ParamSpec("output_root", "Output root (generate)", "str", ""),
            ParamSpec("loc_arterial_strategy", "Arterial strategy", "choice", "neurovasq", choices=("neurovasq", "midpoint")),
            ParamSpec("cross_section_radius_vox", "Cross-section radius (vox)", "float", 10.0, min=1.0),
        ),
        run_mode="notify",
        cli_command="neurovasq-stage5-loc",
    ),
    GuiToolSpec(
        "measure_loc_hemodynamics",
        "Measure",
        "LOC hemodynamics (PI / RI)",
        (
            ParamSpec("locs_csv", "LOCs CSV path", "str", ""),
            ParamSpec("subject", "Subject id (disk phases)", "str", ""),
            ParamSpec("nifti_root", "NIfTI root", "str", ""),
            ParamSpec("output_root", "Pipeline output root", "str", ""),
            ParamSpec("ap_layer", "AP phase layer (optional)", "layer", ""),
            ParamSpec("rl_layer", "RL phase layer (optional)", "layer", ""),
            ParamSpec("fh_layer", "FH phase layer (optional)", "layer", ""),
            ParamSpec("cross_section_radius_vox", "Cross-section radius (vox)", "float", 10.0, min=1.0),
            ParamSpec("measure_resegment", "Resegment in-plane", "bool", False),
            ParamSpec("cs_supersampling", "Supersample plane (~4×)", "bool", True),
        ),
        run_mode="notify",
    ),
    GuiToolSpec(
        "measure_mask_hemodynamics",
        "Measure",
        "Mask hemodynamics (pseudo-LOC / voxel avg)",
        (
            ParamSpec("ap_layer", "AP phase layer", "layer", ""),
            ParamSpec("rl_layer", "RL phase layer", "layer", ""),
            ParamSpec("fh_layer", "FH phase layer", "layer", ""),
            ParamSpec("reference_layer", "Angio / CD layer (optional)", "layer", ""),
            ParamSpec(
                "hemo_method",
                "Method",
                "choice",
                "both",
                choices=("pseudo_loc", "voxel_avg", "both"),
            ),
            ParamSpec("cross_section_radius_vox", "Pseudo-LOC radius (vox)", "float", 10.0, min=1.0),
            ParamSpec("measure_resegment", "Resegment in-plane", "bool", False),
            ParamSpec("cs_supersampling", "Supersample plane (~4×)", "bool", True),
        ),
        needs_reference_layer=True,
        run_mode="notify",
    ),
    GuiToolSpec("volume_mm3", "Measure", "Volume (mm³)", (), run_mode="notify"),
    GuiToolSpec("volume_cc", "Measure", "Volume (cc)", (), run_mode="notify"),
    GuiToolSpec(
        "measure_centerline_arc_length",
        "Measure",
        "Centerline arc length (debug)",
        (
            ParamSpec("label_id", "Label id (0 = all / longest)", "int", 0, min=0, max=9999),
            ParamSpec("reskeletonize", "Re-skeletonize mask (thick masks only)", "bool", False),
            _SKELETON_METHOD,
        ),
        needs_3d=True,
        run_mode="notify",
        description="Report polyline arc length in voxels and mm for debugging.",
    ),
    GuiToolSpec(
        "measure_morphometrics",
        "Measure",
        "Morphometrics",
        (
            ParamSpec("output_dir", "Output directory", "str", ""),
            ParamSpec(
                "topology",
                "Topology JSON",
                "choice",
                "none",
                choices=_morpho_topology_choices(),
            ),
            ParamSpec(
                "species",
                "Species",
                "choice",
                SPECIES_AUTO,
                choices=SPECIES_CHOICES,
            ),
            ParamSpec(
                "profile",
                "Parameter profile",
                "choice",
                _MORPHO_DEFAULT_PROFILE,
                choices=_MORPHO_PROFILES,
            ),
            ParamSpec(
                "centerline_backend",
                "Centerline method",
                "choice",
                SKELETON_METHOD_LABELS["vmtk"],
                choices=SKELETON_METHOD_CHOICES,
            ),
            ParamSpec("bridge_gaps_vox", "Bridge same-label gaps up to N voxels (0 = off)", "int", 0,
                      min=0, max=50),
            ParamSpec("siphon_legacy", "cow_morpho's siphon mask (legacy, covers whole vessels)", "bool",
                      False),
            ParamSpec("enlargement_radius", "Enlargement radius", "choice", MORPHO_PROFILE_VALUE,
                      choices=_ENLARGEMENT_RADIUS_CHOICES),
            ParamSpec("smooth_cross_section", "Running median of the cross-section radius (enlargements)",
                      "bool", False),
            ParamSpec("case_id", "Case id (empty = the layer name)", "str", ""),
            ParamSpec("show_lesions", "Show lesions as points", "bool", True),
            ParamSpec("n_workers", "Parallel vessel jobs (1 = one at a time)", "int", 1, min=1, max=64),
            ParamSpec("skip_existing", "Skip if Excel exists", "bool", False),
            ParamSpec("lesion_detection", "Stenosis / enlargement detection", "choice", MORPHO_PROFILE_VALUE,
                      choices=(MORPHO_PROFILE_VALUE, *_LESION_DETECTION_METHODS)),
            ParamSpec("taubin", "Taubin-smooth the labels (off: masks already at the half maximum)", "bool", False),
            ParamSpec("verbose", "Print the progress per vessel (log / terminal)", "bool", False),
        ),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Run vessel-wise TOF morphometrics on the selected multilabel Labels layer. "
            "Choose a topology JSON under measure/morpho/topology "
            "(eicab_topology.json for TOF/eICAB; mouse_root_topology.json for the "
            "Mouse TOF CoW labels; neurovasq_topology.json is the 4D-flow label "
            "reference), or 'none' for topology-agnostic per-label metrics. "
            "Species 'auto' reads the topology's _meta block. The profile 'eicab_cw' "
            "is tuned for eICAB Circle-of-Willis masks (cow_morpho parity, VMTK "
            "centerlines, calibrated siphon mask; the legacy switch restores cow's); "
            "bridging same-label gaps departs from that tuning. Enlargement radius and the "
            "cross-section median override the profile's enlargement test, for comparison. "
            "Parallel vessel jobs > 1 measures that many vessels (label / component jobs) at "
            "once, one process each (VMTK is memory-hungry: a few is plenty). "
            "Shows the centerlines, "
            "the vessel surfaces and the lesions (orange stenoses, blue enlargements, "
            "opaque by confidence, sized by severity; hover one for its details, click it "
            "for its calibre profile in the Lesion inspector), and opens the results window: "
            "per vessel every measure (calibre, end-window diameters, blanking, "
            "first/last-N-mm tortuosity, curvature integrals, direction angles, branching, "
            "lesion severity and confidence, plus the earlier path, volumetry and "
            "tortuosity metrics), with Colour labels by colouring the labels and the "
            "surfaces by any of them; per lesion (click to show it), per segment and per "
            "subject. Leave Output directory empty to show results in the GUI only."
        ),
    ),
    GuiToolSpec(
        "masked_stats",
        "Measure",
        "Masked intensity stats",
        (ParamSpec("reference_layer", "Intensity image layer", "layer", ""),),
        needs_reference_layer=True,
        run_mode="notify",
    ),
    GuiToolSpec(
        "integrated_intensity",
        "Measure",
        "Integrated intensity",
        (ParamSpec("reference_layer", "Intensity image layer", "layer", ""),),
        needs_reference_layer=True,
        run_mode="notify",
    ),
    GuiToolSpec(
        "suv_stats",
        "Measure",
        "SUV statistics",
        (
            ParamSpec("reference_layer", "PET image layer (optional)", "layer", ""),
            ParamSpec("suv_kind", "SUV kind", "choice", "bw", choices=("bw", "lbm", "bsa", "ibw")),
            ParamSpec("philips_factor", "Use Philips SUV factor tag", "bool", True),
            ParamSpec("revert_scaling", "Revert per-slice rescale", "bool", False),
        ),
        run_mode="notify",
    ),
    GuiToolSpec(
        "intensity_similarity",
        "Measure",
        "Image intensity similarity",
        (ParamSpec("reference_layer", "Second image layer", "layer", ""),),
        needs_reference_layer=True,
        run_mode="notify",
        description=(
            "Compare voxel intensities of the active image vs a second layer "
            "(Pearson, Spearman, MAE, RMSE). Resamples the second image onto the "
            "active grid when affines differ. No mask required."
        ),
    ),
    GuiToolSpec(
        "measure_generate_suv",
        "Measure",
        "Generate SUV volume from PET",
        (
            ParamSpec("suv_kind", "SUV kind", "choice", "bw", choices=("bw", "lbm", "bsa", "ibw")),
            ParamSpec("philips_factor", "Use Philips SUV factor tag", "bool", True),
            ParamSpec("revert_scaling", "Revert per-slice rescale", "bool", False),
        ),
        needs_3d=True,
        run_mode="layer",
    ),
    GuiToolSpec(
        "dice",
        "Measure",
        "Dice vs reference layer",
        (ParamSpec("reference_layer", "Reference mask/labels", "layer", ""),),
        needs_reference_layer=True,
        run_mode="notify",
    ),
    GuiToolSpec(
        "volsim",
        "Measure",
        "Volume similarity (VOLSIM) vs reference",
        (ParamSpec("reference_layer", "Reference mask/labels", "layer", ""),),
        needs_reference_layer=True,
        run_mode="notify",
        description=(
            "1 - |FN - FP| / (2·TP + FP + FN): how close the two masks are in size, "
            "independently of whether they overlap. Two equal-volume masks score 1.0 "
            "even when disjoint, so read it beside Dice, never instead of it."
        ),
    ),
    GuiToolSpec(
        "mcc",
        "Measure",
        "Matthews correlation (MCC) vs reference",
        (ParamSpec("reference_layer", "Reference mask/labels", "layer", ""),),
        needs_reference_layer=True,
        run_mode="notify",
        description=(
            "Correlation over the whole confusion matrix, in [-1, 1]. Unlike Dice it "
            "also has to get the background right, which makes it the more honest "
            "score on a mask that is mostly background. 0 is chance agreement."
        ),
    ),
    GuiToolSpec(
        "jaccard",
        "Measure",
        "Jaccard vs reference layer",
        (ParamSpec("reference_layer", "Reference mask/labels", "layer", ""),),
        needs_reference_layer=True,
        run_mode="notify",
    ),
    GuiToolSpec(
        "voxel_metrics",
        "Measure",
        "Voxel overlap metrics",
        (ParamSpec("reference_layer", "Reference mask/labels", "layer", ""),),
        needs_reference_layer=True,
        run_mode="notify",
    ),
    GuiToolSpec(
        "surface_metrics",
        "Measure",
        "Surface distance metrics",
        (ParamSpec("reference_layer", "Reference mask/labels", "layer", ""),),
        needs_reference_layer=True,
        run_mode="notify",
    ),
    GuiToolSpec(
        "measure_voxelwise",
        "Measure",
        "Voxelwise analysis (FSL randomise)",
        (),
        run_mode="notify",
        cli_command="nvitk-voxelwise",
        requires_layer=False,
        description=(
            "Cohort voxelwise GLM with permutation FWE correction. Opens its own window to "
            "configure the image directory, cohort, EVs and contrasts — or to point at a prepared "
            "4D stack and design.mat/.con/.fts — and run locally or on the cluster, or to load a "
            "finished results folder. Corrected maps land as layers over the MNI template; the "
            "3-D scene is under Visualization."
        ),
    ),
    GuiToolSpec(
        "viz_voxelwise_3d",
        "Visualization",
        "Voxelwise 3D scene",
        (),
        run_mode="notify",
        requires_layer=False,
        description=(
            "Suprathreshold voxels inside a translucent brain shell, in 3-D. Opens its own window "
            "to pick the results folder, the map (corrected 1-p or the t-statistic), the "
            "contrasts, the threshold window and whether clusters are drawn as iso-surfaces or "
            "coloured points."
        ),
    ),
    GuiToolSpec(
        "viz_brain_vascular_map",
        "Visualization",
        "Brain regions ↔ vascular map",
        (),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Which brain regions each vessel irrigates. The active layer is the vessel mask (eICAB, "
            "TopBrain, NeuroVasQ...). Opens a dock to parcellate an image (ANTsPyNet DKT or FastSurfer on "
            "a T1w MRI, TotalSegmentator brain structures on a CT, or an existing label layer) into "
            "Desikan-Killiany-Tourville regions or lobes, optionally registering that image to the "
            "vessels' own image (FLIRT / ANTs, linear). Draws every vessel in its label colour inside "
            "a faint brain; clicking a vessel in 3D highlights it, dims the rest, and shows the "
            "regions in its territory (nearest-vessel territories, passed down the arterial tree) "
            "with their supplied share."
        ),
    ),
    GuiToolSpec(
        "lab_mouse_tof_cow",
        "Lab",
        "Mouse TOF CoW",
        (),
        needs_3d=True,
        run_mode="notify",
        description=(
            "Stage 1: N4 → blood flood from-scratch → label CCs on the active TOF volume. "
            "Stage 2: click CCs on the labeled layer; Add CC to tree / Tree done for "
            "Left ICA → Right ICA → Basilar (output labels 1/2/3)."
        ),
    ),
)

_PIPELINE_GUI: tuple[GuiToolSpec, ...] = tuple(
    GuiToolSpec(
        p.id,
        "Pipelines",
        p.label,
        (_WORKING_DIR,),
        run_mode="pipeline",
        cli_command=p.cli_command,
        description=p.description,
    )
    for p in PIPELINE_TOOLS
)

_TOOLS = _TOOLS + _PIPELINE_GUI

# FastSurfer (nvitk.gui.tools.fastsurfer_tools)


def _fastsurfer_default(kind: str) -> str:
    """The remembered FreeSurfer installation / license, to prefill the surface tools."""
    try:
        from nvitk.segmentation.fastsurfer import config as _fs

        if kind == "dest":
            return str(_fs.default_freesurfer_dest())
        path = _fs.freesurfer_home() if kind == "home" else _fs.fs_license()
        return str(path) if path else ""
    except Exception:  # noqa: BLE001 (the registry must import without FastSurfer)
        return ""


_FS_SUBJECTS = ParamSpec("output_dir", "Subjects directory (blank = temporary)", "str", "")
_FS_SID = ParamSpec("fs_sid", "Subject id (blank = layer name)", "str", "")
_FS_NATIVE = ParamSpec("fs_native_image", "Results on the input's own grid (native image)", "bool", True)
_FS_VOX = ParamSpec(
    "fs_vox_size", "Voxel size when not native", "choice", "min", choices=("min", "1", "0.9", "0.8", "0.7")
)
_FS_BIAS = ParamSpec("fs_biasfield", "Bias-field correction + PV-corrected stats", "bool", True)
_FS_COMPUTE = (
    ParamSpec("fs_viewagg_device", "View aggregation on", "choice", "auto", choices=("auto", "cuda", "cpu")),
    ParamSpec("fs_batch", "Inference batch size", "int", 1, min=1, max=16),
    ParamSpec("fs_threads", "Threads (0 = auto)", "int", 0, min=0, max=128),
)
_FS_SURFACE = (
    ParamSpec("fs_freesurfer_home", "FreeSurfer home (7.4.1)", "str", _fastsurfer_default("home")),
    ParamSpec("fs_license", "FreeSurfer license file", "str", _fastsurfer_default("license")),
    ParamSpec("fs_3t", "3T Talairach atlas", "bool", False),
    ParamSpec("fs_parallel", "Both hemispheres at once", "bool", True),
    ParamSpec("fs_no_surfreg", "Skip spherical registration (faster)", "bool", False),
    ParamSpec("fs_fsaparc", "Also FreeSurfer's own aparc", "bool", False),
    ParamSpec("fs_ignore_fs_version", "Accept another FreeSurfer version", "bool", False),
)
_FS_MODULE_PARAMS = (_FS_SUBJECTS, _FS_SID, _FS_NATIVE, _FS_VOX, _FS_BIAS, *_FS_COMPUTE)

_FASTSURFER_TOOLS: tuple[GuiToolSpec, ...] = (
    GuiToolSpec(
        "fastsurfer_seg",
        "FastSurfer",
        "Whole-brain segmentation (aseg + DKT, all modules)",
        (
            _FS_SUBJECTS,
            _FS_SID,
            ParamSpec("fs_cereb", "Cerebellum (CerebNet)", "bool", True),
            ParamSpec("fs_hypothal", "Hypothalamus (HypVINN)", "bool", True),
            ParamSpec("fs_cc", "Corpus callosum segmentation + shape", "bool", True),
            ParamSpec("fs_t2_layer", "T2 layer for HypVINN (optional)", "layer", ""),
            ParamSpec("fs_reg_mode", "T1/T2 registration", "choice", "coreg", choices=("coreg", "robust", "none")),
            _FS_NATIVE,
            _FS_VOX,
            _FS_BIAS,
            ParamSpec("fs_tal_reg", "Talairach registration (eTIV; needs the license)", "bool", False),
            ParamSpec("fs_qc_snap", "QC snapshots", "bool", False),
            *_FS_COMPUTE,
        ),
        run_mode="notify",
        cli_command="nvitk-fastsurfer seg",
    ),
    GuiToolSpec(
        "fastsurfer_cereb", "FastSurfer", "Cerebellum sub-segmentation (CerebNet)", _FS_MODULE_PARAMS,
        run_mode="notify", requires_layer=False, cli_command="nvitk-fastsurfer cereb",
    ),
    GuiToolSpec(
        "fastsurfer_hypothal",
        "FastSurfer",
        "Hypothalamus sub-segmentation (HypVINN)",
        (*_FS_MODULE_PARAMS[:2], ParamSpec("fs_t2_layer", "T2 layer (optional)", "layer", ""),
         ParamSpec("fs_reg_mode", "T1/T2 registration", "choice", "coreg", choices=("coreg", "robust", "none")),
         *_FS_MODULE_PARAMS[2:]),
        run_mode="notify", requires_layer=False, cli_command="nvitk-fastsurfer hypothal",
    ),
    GuiToolSpec(
        "fastsurfer_cc", "FastSurfer", "Corpus callosum segmentation + shape", _FS_MODULE_PARAMS,
        run_mode="notify", requires_layer=False, cli_command="nvitk-fastsurfer cc",
    ),
    GuiToolSpec(
        "fastsurfer_surf", "FastSurfer", "Cortical surfaces (recon-surf)", (_FS_SUBJECTS, _FS_SID, *_FS_SURFACE,
                                                                          _FS_COMPUTE[2]),
        run_mode="notify", requires_layer=False, cli_command="nvitk-fastsurfer surf",
    ),
    GuiToolSpec(
        "fastsurfer_full",
        "FastSurfer",
        "Full pipeline (segmentation + surfaces)",
        (_FS_SUBJECTS, _FS_SID, ParamSpec("fs_t2_layer", "T2 layer for HypVINN (optional)", "layer", ""),
         ParamSpec("fs_vox_size", "Voxel size", "choice", "min", choices=("min", "1", "0.9", "0.8", "0.7")),
         _FS_BIAS, *_FS_SURFACE, *_FS_COMPUTE),
        run_mode="notify", cli_command="nvitk-fastsurfer run",
    ),
    GuiToolSpec(
        "fastsurfer_long",
        "FastSurfer",
        "Longitudinal (template + time points)",
        (
            ParamSpec("fs_long_layers", "Time-point T1 layers (comma-separated names)", "str", ""),
            ParamSpec("fs_template_id", "Template id", "str", "template"),
            ParamSpec("fs_long_parallel", "Time points at once (0 = one)", "int", 0, min=0, max=16),
            _FS_SUBJECTS,
            *_FS_SURFACE[:2],
        ),
        run_mode="notify", requires_layer=False, cli_command="nvitk-fastsurfer long",
    ),
    GuiToolSpec(
        "fastsurfer_load_subject",
        "FastSurfer",
        "Load a FastSurfer / FreeSurfer subject",
        (
            ParamSpec("fs_subject_dir", "Subject directory (…/subjects/<id>)", "str", ""),
            ParamSpec("fs_load_surfaces", "Load surfaces", "bool", True),
        ),
        run_mode="notify", requires_layer=False,
    ),
    GuiToolSpec(
        "fastsurfer_segstats",
        "FastSurfer",
        "Partial-volume corrected label statistics",
        (ParamSpec("fs_norm_layer", "Intensity layer (bias-corrected T1, optional)", "layer", ""), _OUTPUT_DIR),
        run_mode="notify", cli_command="nvitk-fastsurfer segstats",
    ),
    GuiToolSpec(
        "fastsurfer_reduce_aseg",
        "FastSurfer",
        "aparc+aseg → aseg + brain mask",
        (ParamSpec("fs_fixwm", "Relabel disconnected white matter", "bool", True), _OUTPUT_DIR),
        run_mode="notify", cli_command="nvitk-fastsurfer reduce-to-aseg",
    ),
    GuiToolSpec(
        "fastsurfer_conform",
        "FastSurfer",
        "Conform to FastSurfer space (isotropic, 256³, LIA)",
        (ParamSpec("fs_conform_vox", "Voxel size", "choice", "1", choices=("1", "min", "any")), _OUTPUT_DIR),
        run_mode="notify", cli_command="nvitk-fastsurfer conform",
    ),
    GuiToolSpec(
        "fastsurfer_install_freesurfer",
        "FastSurfer",
        "Install FreeSurfer 7.4.1 (for surfaces)",
        (
            ParamSpec("fs_install_dest", "Install into", "str", _fastsurfer_default("dest")),
            ParamSpec("fs_license", "FreeSurfer license file (optional)", "str", ""),
        ),
        run_mode="notify", requires_layer=False, cli_command="nvitk-fastsurfer install-freesurfer",
    ),
)

_TOOLS = _TOOLS + _FASTSURFER_TOOLS


# FreeSurfer topology tools (nvitk.gui.tools.freesurfer_tools)
# Listed only when FreeSurfer (and each tool's programs) is found; see visible_tool_ids().


def _fs_license_default() -> str:
    try:
        from nvitk.gui.tools.freesurfer_tools import default_license

        return default_license()
    except Exception:  # noqa: BLE001 (the registry must import regardless)
        return ""


_FS_LICENSE_PARAM = ParamSpec("freesurfer_license", "FreeSurfer license file (blank = found one)", "str",
                              _fs_license_default())
_FS_LABEL = ParamSpec("freesurfer_label", "Label (0 = every nonzero voxel)", "int", 0, min=0, max=9999)
_FS_REF = ParamSpec("reference_layer", "Image the mask came from (TOF, T1; optional)", "layer", "")


def _fs(tool_id: str, label: str, params: tuple[ParamSpec, ...], description: str, *, category: str = "FreeSurfer",
        license_param: bool = True) -> GuiToolSpec:
    return GuiToolSpec(tool_id, category, label, (*params, *((_FS_LICENSE_PARAM,) if license_param else ()), _OUTPUT_DIR),
                       run_mode="notify", needs_3d=tool_id not in _FS_SURFACE_TOOLS, description=description,
                       cli_command="nvitk-freesurfer" if category == "FreeSurfer" else "")


_FS_SURFACE_TOOLS = frozenset({"freesurfer_main_component", "freesurfer_euler", "freesurfer_smooth",
                               "freesurfer_inflate", "freesurfer_qsphere", "fastsurfer_spectral_sphere"})
_FS_CHAIN = (_FS_LABEL, _FS_REF,
             ParamSpec("freesurfer_defect_seg", "Defects as a volume (defect-seg)", "bool", True))

_FREESURFER_TOOLS: tuple[GuiToolSpec, ...] = (
    _fs("freesurfer_pretess", "Pretess (mri_pretess)", (_FS_LABEL, _FS_REF),
        "mri_pretess: makes the label's edge / corner-only contacts face contacts (it adds the brighter voxel), "
        "so marching cubes sees the same topology as a 26-connected count. nvitk's own pretess removes instead "
        "(ICA siphon correction)."),
    _fs("freesurfer_mc", "Marching cubes (mri_mc)", (_FS_LABEL, ParamSpec(
        "freesurfer_connectivity", "Connectivity (1 = 6+, 2 = 18, 3 = 6, 4 = 26)", "int", 1, min=1, max=4)),
        "mri_mc: the label's surface, as FreeSurfer and FastSurfer tessellate (Surface layer, scanner RAS)."),
    _fs("freesurfer_main_component", "Main component (surface)", (),
        "mris_extract_main_component on the active Surface layer."),
    _fs("freesurfer_euler", "Euler number / defects (surface)", (),
        "mris_euler_number on the active Surface layer: Euler number, holes (handles) and defect index, beside "
        "nvitk's own V − E + F count."),
    _fs("freesurfer_smooth", "Smooth (mris_smooth)", (ParamSpec("freesurfer_iterations", "Iterations", "int", 10,
                                                                min=1, max=500),),
        "mris_smooth -nw on the active Surface layer."),
    _fs("freesurfer_inflate", "Inflate (mris_inflate)", (), "mris_inflate on the active Surface layer."),
    _fs("freesurfer_qsphere", "Quick sphere (mris_sphere -q)", (),
        "mris_sphere -q on the active (inflated, genus-0) Surface layer: the map the topology fixers start from."),
    _fs("freesurfer_fix_topology", "Fix topology (mris_fix_topology)", (*_FS_CHAIN, ParamSpec(
        "freesurfer_sphere", "Sphere", "choice", "qsphere", choices=("qsphere", "spectral"))),
        "The whole chain on a mask, in recon-all order: pretess → mri_mc → main component → smooth → inflate → "
        "sphere → mris_fix_topology (genetic search) → remove intersections, then defect-seg. Opens the surface "
        "before and after, the defects and an Euler report. Built for the cortex: offered to test and compare "
        "(e.g. with the ICA siphon correction)."),
    _fs("freesurfer_topo_fixer", "Topology fixer (mris_topo_fixer)", (*_FS_CHAIN, ParamSpec(
        "freesurfer_sphere", "Sphere", "choice", "qsphere", choices=("qsphere", "spectral"))),
        "As Fix topology, with mris_topo_fixer (recon-all's fallback when mris_fix_topology leaves defects)."),
    _fs("fastsurfer_spectral_sphere", "Spectral sphere (FastSurfer)", (),
        "FastSurfer's spectral spherical projection (lapy) of the active genus-0 Surface layer: what FastSurfer "
        "uses instead of mris_sphere -q. No FreeSurfer needed.", category="FastSurfer", license_param=False),
    _fs("fastsurfer_topology_chain", "Topology chain (recon-surf order)", _FS_CHAIN,
        "FastSurfer's recon-surf surface stream on a mask: pretess → mri_mc → main component → smooth → inflate → "
        "spectral sphere → mris_fix_topology → orientation rewrite. Needs FastSurfer and FreeSurfer.",
        category="FastSurfer"),
)

_TOOLS = _TOOLS + _FREESURFER_TOOLS

#: Tools shown only when their external software is found (nvitk.gui.tools.freesurfer_tools).
_GATED_TOOL_IDS = frozenset(t.id for t in _FREESURFER_TOOLS)

# FSL (nvitk.gui.tools.fsl_tools)


def _fsl_choices(module: str, name: str, fallback: tuple[str, ...]) -> tuple[str, ...]:
    """An option list from the :mod:`nvitk.fsl` wrapper itself, so the picker cannot drift from it."""
    try:
        import importlib

        value = getattr(importlib.import_module(f"nvitk.fsl.{module}"), name)
        return tuple(value)
    except Exception:  # noqa: BLE001 (the registry must import regardless)
        return fallback


def _fsl(tool_id: str, label: str, params: tuple[ParamSpec, ...] = (), *, layer: bool = True,
         cli: str = "") -> GuiToolSpec:
    return GuiToolSpec(tool_id, "FSL", label, (*params, _OUTPUT_DIR), run_mode="notify", requires_layer=layer,
                       cli_command=f"nvitk-fsl {cli}" if cli else "")


_FSL_MASK = ParamSpec("fsl_mask_layer", "Brain mask layer", "layer", "")
_FSL_BVECS = ParamSpec("fsl_bvecs", "bvecs file (blank = next to the layer's source)", "str", "")
_FSL_BVALS = ParamSpec("fsl_bvals", "bvals file (blank = next to the layer's source)", "str", "")
_FSL_REF = ParamSpec("fsl_ref_layer", "Reference layer", "layer", "")
_FSL_IMG_TYPE = ParamSpec("fsl_img_type", "Image type", "choice", "T1", choices=("T1", "T2", "PD"))

_FSL_TOOLS: tuple[GuiToolSpec, ...] = (
    # structural
    _fsl("fsl_bet", "BET brain extraction", (
        ParamSpec("fsl_f", "Fractional intensity (smaller = larger brain)", "float", 0.5, min=0.0, max=1.0),
        ParamSpec("fsl_g", "Vertical gradient in f", "float", 0.0, min=-1.0, max=1.0),
        ParamSpec("fsl_bet_mode", "Variant", "choice", "standard",
                  choices=_fsl_choices("structural", "BET_MODES", ("standard",))),
        ParamSpec("fsl_mask", "Brain mask", "bool", True),
        ParamSpec("fsl_skull", "Skull image", "bool", False),
    ), cli="bet"),
    _fsl("fsl_fast", "FAST tissue segmentation (+ bias correction)", (
        ParamSpec("fsl_classes", "Tissue classes", "int", 3, min=2, max=6), _FSL_IMG_TYPE,
        ParamSpec("fsl_bias", "Bias-field correction", "bool", True),
    ), cli="fast"),
    _fsl("fsl_first", "FIRST subcortical segmentation", (
        ParamSpec("fsl_structures", "Structures (blank = all; e.g. L_Hipp,R_Hipp)", "str", ""),
        ParamSpec("fsl_brain_extracted", "Input is brain-extracted", "bool", False),
        ParamSpec("fsl_first_method", "Boundary correction", "choice", "auto", choices=("auto", "fast", "none")),
    ), cli="first"),
    _fsl("fsl_anat", "fsl_anat structural pipeline", (
        _FSL_IMG_TYPE,
        ParamSpec("fsl_strong_bias", "Strong bias field", "bool", False),
        ParamSpec("fsl_no_crop", "No FOV cropping", "bool", False),
        ParamSpec("fsl_no_nonlinreg", "No non-linear registration", "bool", False),
        ParamSpec("fsl_no_subcortseg", "No FIRST", "bool", False),
    ), cli="anat"),
    _fsl("fsl_siena", "SIENA two-time-point atrophy (PBVC)", (
        ParamSpec("fsl_layer2", "Second time point layer", "layer", ""),
        ParamSpec("fsl_bet_opts", "BET options (e.g. -f 0.3)", "str", ""),
        ParamSpec("fsl_ventricles", "Ventricular analysis (VIENA)", "bool", False),
    ), cli="siena"),
    _fsl("fsl_sienax", "SIENAX normalised brain volume", (
        ParamSpec("fsl_bet_opts", "BET options (e.g. -f 0.3)", "str", ""),
        ParamSpec("fsl_regional", "Regional (peripheral GM, ventricular CSF)", "bool", False),
    ), cli="sienax"),
    _fsl("fsl_reorient2std", "Reorient to standard (fslreorient2std)", cli="reorient2std"),
    _fsl("fsl_robustfov", "Crop neck (robustfov)", (
        ParamSpec("fsl_brain_size", "Brain size in z (mm)", "float", 170.0, min=50.0, max=300.0),
    ), cli="robustfov"),
    _fsl("fsl_deface", "Deface (fsl_deface)", (
        ParamSpec("fsl_f", "BET fractional intensity", "float", 0.5, min=0.0, max=1.0),
        ParamSpec("fsl_bias", "Bias-correct first", "bool", False),
    ), cli="deface"),
    _fsl("fsl_lesion_filling", "Lesion filling", (
        ParamSpec("fsl_lesion_layer", "Lesion mask layer", "layer", ""),
        ParamSpec("fsl_wm_layer", "White-matter mask layer (optional)", "layer", ""),
    ), cli="lesion-filling"),
    # registration
    _fsl("fsl_fnirt", "FNIRT non-linear registration", (
        _FSL_REF,
        ParamSpec("fsl_affine", "FLIRT affine input→reference (.mat, recommended)", "str", ""),
        ParamSpec("fsl_fnirt_config", "Configuration", "choice", "T1_2_MNI152_2mm",
                  choices=_fsl_choices("registration", "FNIRT_CONFIGS", ("T1_2_MNI152_2mm",))),
    ), cli="fnirt"),
    _fsl("fsl_applywarp", "applywarp (warp / affine onto a reference)", (
        _FSL_REF,
        ParamSpec("fsl_warp", "Warp field / coefficients file", "str", ""),
        ParamSpec("fsl_premat", "Affine before the warp (.mat)", "str", ""),
        ParamSpec("fsl_interp", "Interpolation (labels always nn)", "choice", "trilinear",
                  choices=_fsl_choices("registration", "APPLYWARP_INTERP", ("trilinear", "nn"))),
    ), cli="applywarp"),
    _fsl("fsl_invwarp", "invwarp (invert the active warp layer)", (
        ParamSpec("fsl_ref_layer", "Original input space layer", "layer", ""),
    ), cli="invwarp"),
    _fsl("fsl_convert_xfm", "convert_xfm (invert / concatenate matrices)", (
        ParamSpec("fsl_xfm_mode", "Operation", "choice", "inverse", choices=("inverse", "concatenate")),
        ParamSpec("fsl_matrix", "Matrix (.mat; for concatenate: applied first)", "str", ""),
        ParamSpec("fsl_matrix2", "Second matrix (concatenate)", "str", ""),
        ParamSpec("fsl_output_matrix", "Output .mat (blank = run folder)", "str", ""),
    ), layer=False, cli="convert-xfm"),
    _fsl("fsl_mcflirt", "MCFLIRT motion correction (4D)", (
        ParamSpec("fsl_ref_vol", "Reference volume (-1 = middle)", "int", -1, min=-1, max=10000),
        ParamSpec("fsl_mean_vol", "Register to the mean volume", "bool", False),
        ParamSpec("fsl_cost", "Cost", "choice", "normcorr",
                  choices=_fsl_choices("registration", "MCFLIRT_COSTS", ("normcorr",))),
    ), cli="mcflirt"),
    _fsl("fsl_epi_reg", "epi_reg (EPI → T1, BBR)", (
        ParamSpec("fsl_t1_layer", "T1 (whole head) layer", "layer", ""),
        ParamSpec("fsl_t1brain_layer", "T1 brain layer", "layer", ""),
        ParamSpec("fsl_wmseg_layer", "White-matter segmentation layer (optional)", "layer", ""),
    ), cli="epi-reg"),
    # diffusion
    _fsl("fsl_topup", "TOPUP susceptibility field (b0 pair)", (
        ParamSpec("fsl_datain", "Acquisition parameters file (datain)", "str", ""),
        ParamSpec("fsl_topup_config", "Configuration", "choice", "b02b0.cnf",
                  choices=_fsl_choices("diffusion", "TOPUP_CONFIGS", ("b02b0.cnf",))),
    ), cli="topup"),
    _fsl("fsl_eddy", "EDDY eddy-current / motion correction (DWI)", (
        _FSL_MASK, ParamSpec("fsl_acqp", "acqp file", "str", ""), ParamSpec("fsl_index", "index file", "str", ""),
        _FSL_BVECS, _FSL_BVALS, ParamSpec("fsl_topup_base", "TOPUP basename (optional)", "str", ""),
        ParamSpec("fsl_repol", "Replace outlier slices (--repol)", "bool", True),
    ), cli="eddy"),
    _fsl("fsl_dtifit", "DTIFIT tensor fit (FA, MD …)", (
        _FSL_MASK, _FSL_BVECS, _FSL_BVALS, ParamSpec("fsl_wls", "Weighted least squares", "bool", False),
    ), cli="dtifit"),
    _fsl("fsl_bedpostx", "BEDPOSTX fibre orientations (DWI)", (
        _FSL_MASK, _FSL_BVECS, _FSL_BVALS, ParamSpec("fsl_fibres", "Fibres per voxel", "int", 3, min=1, max=3),
    ), cli="bedpostx"),
    _fsl("fsl_probtrackx2", "PROBTRACKX2 tractography (active layer = seed)", (
        ParamSpec("fsl_bedpostx_dir", "BEDPOSTX folder (….bedpostX)", "str", ""),
        ParamSpec("fsl_samples", "Samples per seed voxel", "int", 5000, min=100, max=100000),
        ParamSpec("fsl_waypoint_layer", "Waypoint mask layer (optional)", "layer", ""),
        ParamSpec("fsl_exclusion_layer", "Exclusion mask layer (optional)", "layer", ""),
    ), cli="probtrackx2"),
    _fsl("fsl_tbss", "TBSS skeleton (cohort FA maps)", (
        ParamSpec("fsl_fa_list", "FA maps (comma-separated paths, or a folder)", "str", ""),
        ParamSpec("fsl_tbss_target", "Registration target", "choice", "FMRIB58",
                  choices=("FMRIB58", "most_representative")),
        ParamSpec("fsl_threshold", "Skeleton FA threshold", "float", 0.2, min=0.0, max=1.0),
    ), layer=False, cli="tbss"),
    _fsl("fsl_xtract", "XTRACT standard tracts", (
        ParamSpec("fsl_bedpostx_dir", "BEDPOSTX folder (….bedpostX)", "str", ""),
        ParamSpec("fsl_species", "Species", "choice", "HUMAN",
                  choices=_fsl_choices("diffusion", "XTRACT_SPECIES", ("HUMAN",))),
        ParamSpec("fsl_std2diff", "standard → diffusion warp (blank = <bpx>/xfms)", "str", ""),
        ParamSpec("fsl_diff2std", "diffusion → standard warp", "str", ""),
        ParamSpec("fsl_tracts", "Tracts (blank = all)", "str", ""),
    ), layer=False, cli="xtract"),
    # functional
    _fsl("fsl_melodic", "MELODIC ICA (4D)", (
        ParamSpec("fsl_dim", "Components (0 = automatic)", "int", 0, min=0, max=500),
        ParamSpec("fsl_approach", "Approach", "choice", "symm",
                  choices=_fsl_choices("functional", "MELODIC_APPROACHES", ("symm",))),
        ParamSpec("fsl_tr", "TR (s, 0 = from header)", "float", 0.0, min=0.0, max=60.0),
    ), cli="melodic"),
    _fsl("fsl_susan", "SUSAN noise reduction", (
        ParamSpec("fsl_sigma", "Smoothing sigma (mm)", "float", 2.0, min=0.1, max=50.0),
        ParamSpec("fsl_bt", "Brightness threshold (negative = 10% of robust range)", "float", -1.0,
                  min=-1.0, max=1e9),
    ), cli="susan"),
    _fsl("fsl_slicetimer", "Slice-timing correction (4D)", (
        ParamSpec("fsl_tr", "TR (s)", "float", 2.0, min=0.01, max=60.0),
        ParamSpec("fsl_slice_order", "Acquisition order", "choice", "bottom-up",
                  choices=_fsl_choices("functional", "SLICE_ORDERS", ("bottom-up",))),
        ParamSpec("fsl_timings", "Slice timings file (optional)", "str", ""),
    ), cli="slicetimer"),
    _fsl("fsl_fugue", "FUGUE field-map unwarping (EPI)", (
        ParamSpec("fsl_fmap_layer", "Field map layer (rad/s)", "layer", ""),
        ParamSpec("fsl_dwell", "Effective echo spacing (s)", "float", 0.0005, min=0.0, max=1.0),
        ParamSpec("fsl_unwarpdir", "Unwarp direction", "choice", "y",
                  choices=_fsl_choices("functional", "UNWARP_DIRECTIONS", ("y",))),
    ), cli="fugue"),
    _fsl("fsl_prepare_fieldmap", "Prepare field map (active layer = phase)", (
        ParamSpec("fsl_mag_layer", "Brain-extracted magnitude layer", "layer", ""),
        ParamSpec("fsl_delta_te", "Echo time difference (ms)", "float", 2.46, min=0.01, max=100.0),
        ParamSpec("fsl_scanner", "Scanner", "choice", "SIEMENS",
                  choices=_fsl_choices("functional", "FIELDMAP_SCANNERS", ("SIEMENS",))),
    ), cli="prepare-fieldmap"),
    # utilities
    _fsl("fsl_maths", "fslmaths", (
        ParamSpec("fsl_ops", "Operations (e.g. -thr 100 -bin; {layer:NAME} for another layer)", "str", ""),
        ParamSpec("fsl_odt", "Output data type (blank = input's)", "choice", "",
                  choices=("", "char", "short", "int", "float", "double")),
    ), cli="maths"),
    _fsl("fsl_stats", "fslstats summary", (
        ParamSpec("fsl_mask_layer", "Mask layer (optional)", "layer", ""),
        ParamSpec("fsl_stats_options", "Options", "str", "-R -r -M -S -V"),
    ), cli="stats"),
    _fsl("fsl_meants", "fslmeants (mean time series in a mask)", (
        ParamSpec("fsl_mask_layer", "Mask layer", "layer", ""),
    ), cli="meants"),
    _fsl("fsl_cluster", "cluster (clusters above a threshold)", (
        ParamSpec("fsl_threshold", "Threshold", "float", 3.1, min=-1e9, max=1e9),
        ParamSpec("fsl_connectivity", "Connectivity", "choice", "26", choices=("6", "18", "26")),
        ParamSpec("fsl_min_extent", "Minimum cluster size (voxels)", "int", 0, min=0, max=10_000_000),
    ), cli="cluster"),
    _fsl("fsl_smoothest", "smoothest (smoothness of a z-stat)", (
        ParamSpec("fsl_mask_layer", "Mask layer", "layer", ""),
    ), cli="smoothest"),
    _fsl("fsl_command", "Run any FSL command", (
        ParamSpec("fsl_command", "Command ({layer:NAME} inputs, {out:NAME} outputs)", "str", ""),
        ParamSpec("fsl_long", "Long-running (background job)", "bool", False),
    ), layer=False, cli="run"),
    GuiToolSpec(
        "fsl_install", "FSL", "Install nvitk's FSL core", (
            ParamSpec("fsl_install_structural", "Structural", "bool", True),
            ParamSpec("fsl_install_registration", "Registration", "bool", True),
            ParamSpec("fsl_install_diffusion", "Diffusion", "bool", True),
            ParamSpec("fsl_install_functional", "Functional", "bool", True),
            ParamSpec("fsl_install_asl", "ASL perfusion (BASIL)", "bool", True),
            ParamSpec("fsl_install_cuda", "GPU builds (eddy, bedpostx, probtrackx2)", "bool", True),
        ),
        run_mode="notify", requires_layer=False, cli_command="nvitk-fsl install",
    ),
)

_TOOLS = _TOOLS + _FSL_TOOLS

# ASL perfusion: FSL BASIL (nvitk.gui.tools.fsl_tools)


def _asl(tool_id: str, label: str, params: tuple[ParamSpec, ...] = (), *, cli: str = "") -> GuiToolSpec:
    return GuiToolSpec(tool_id, "ASL perfusion", label, (*params, _OUTPUT_DIR), run_mode="notify",
                       cli_command=f"nvitk-fsl {cli}" if cli else "")


_ASL_LABELLING = ParamSpec("fsl_asl_labelling", "Labelling", "choice", "pcasl",
                           choices=_fsl_choices("asl", "LABELLINGS", ("pcasl", "pasl")))
_ASL_DELAYS = ParamSpec("fsl_asl_delays", "PLDs (pCASL) / TIs (pASL) in s, comma-separated", "str", "1.8")
_ASL_BOLUS = ParamSpec("fsl_asl_bolus", "Labelling duration (s; one, or one per delay)", "str", "1.8")
_ASL_IAF = ParamSpec("fsl_asl_iaf", "Volumes", "choice", "tc",
                     choices=_fsl_choices("asl", "ASL_FORMATS", ("tc", "ct", "diff")))
_ASL_IBF = ParamSpec("fsl_asl_ibf", "Order (rpt: all delays repeated; tis: repeats of each delay together)",
                     "choice", "rpt", choices=_fsl_choices("asl", "BLOCK_FORMATS", ("rpt", "tis")))
_ASL_RPTS = ParamSpec("fsl_asl_rpts", "Repeats per delay when they differ (with order tis)", "str", "")
_ASL_T1 = ParamSpec("fsl_asl_t1", "Tissue T1 (s)", "float", 1.3, min=0.1, max=5.0)
_ASL_T1B = ParamSpec("fsl_asl_t1b", "Blood T1 (s)", "float", 1.65, min=0.1, max=5.0)
_ASL_BAT = ParamSpec("fsl_asl_bat", "Arrival time prior (s; 0 = 1.3 pCASL / 0.7 pASL)", "float", 0.0,
                     min=0.0, max=5.0)
_ASL_ALPHA = ParamSpec("fsl_asl_alpha", "Labelling efficiency (0 = 0.85 pCASL / 0.98 pASL)", "float", 0.0,
                       min=0.0, max=1.0)
_ASL_TR = ParamSpec("fsl_asl_tr", "Calibration TR (s)", "float", 3.2, min=0.1, max=100.0)
_ASL_CGAIN = ParamSpec("fsl_asl_cgain", "ASL / calibration gain ratio", "float", 1.0, min=0.0, max=1000.0)
_ASL_TISSREF = ParamSpec("fsl_asl_tissref", "Reference tissue", "choice", "csf",
                         choices=_fsl_choices("asl", "TISSUE_REFS", ("csf", "wm", "gm")))
_ASL_PVGM = ParamSpec("fsl_asl_pvgm_layer", "GM partial-volume layer (ASL space, optional)", "layer", "")
_ASL_PVWM = ParamSpec("fsl_asl_pvwm_layer", "WM partial-volume layer (ASL space, optional)", "layer", "")

_ASL_TOOLS: tuple[GuiToolSpec, ...] = (
    _asl("fsl_asl_oxford", "BASIL perfusion: CBF, arrival time, aCBV (oxford_asl)", (
        _ASL_LABELLING, _ASL_DELAYS, _ASL_BOLUS, _ASL_IAF, _ASL_IBF, _ASL_RPTS,
        ParamSpec("fsl_asl_slicedt", "Time between slices (s; 2D readout)", "float", 0.0, min=0.0, max=1.0),
        ParamSpec("fsl_asl_sliceband", "Slices per band (multiband; 0 = none)", "int", 0, min=0, max=256),
        ParamSpec("fsl_mask_layer", "Brain mask layer (optional; else automatic)", "layer", ""),
        ParamSpec("fsl_asl_calib_layer", "M0 calibration layer (optional)", "layer", ""),
        ParamSpec("fsl_asl_cmethod", "Calibration", "choice", "auto", choices=("auto", "voxel", "single", "both")),
        _ASL_TR, _ASL_CGAIN, _ASL_TISSREF,
        ParamSpec("fsl_asl_m0", "M0 value (without a calibration layer; 0 = uncalibrated)", "float", 0.0,
                  min=0.0, max=1e12),
        _ASL_ALPHA,
        ParamSpec("fsl_asl_struct_layer", "Structural layer (whole head, optional)", "layer", ""),
        ParamSpec("fsl_asl_fslanat", "fsl_anat folder (optional; MNI space, region analysis)", "str", ""),
        ParamSpec("fsl_asl_wp", "White-paper quantification (Alsop 2015)", "bool", False),
        ParamSpec("fsl_asl_spatial", "Adaptive spatial prior on CBF", "bool", True),
        ParamSpec("fsl_asl_mc", "Motion correction (MCFLIRT)", "bool", False),
        ParamSpec("fsl_asl_pvcorr", "Partial-volume correction (GM / WM CBF)", "bool", False),
        _ASL_PVGM, _ASL_PVWM,
        ParamSpec("fsl_asl_artsupp", "Vascular crushing used (no arterial component)", "bool", False),
        ParamSpec("fsl_asl_fixbolus", "Fix the labelling duration (always for pCASL)", "bool", False),
        ParamSpec("fsl_asl_infert1", "Include T1 uncertainty", "bool", False),
        _ASL_BAT, _ASL_T1, _ASL_T1B,
        ParamSpec("fsl_asl_region_analysis", "Region analysis (needs the fsl_anat folder)", "bool", False),
        ParamSpec("fsl_asl_cblip_layer", "Reversed phase-encode calibration layer (optional, TOPUP)", "layer", ""),
        ParamSpec("fsl_asl_echospacing", "Effective echo spacing (s, with the reversed calibration)", "float", 0.0,
                  min=0.0, max=1.0),
        ParamSpec("fsl_asl_pedir", "Phase-encode direction", "choice", "",
                  choices=("", *_fsl_choices("asl", "PE_DIRECTIONS", ("x", "y", "z", "-x", "-y", "-z")))),
        ParamSpec("fsl_asl_extra", "Extra oxford_asl options", "str", ""),
    ), cli="asl"),
    _asl("fsl_asl_basil", "BASIL fit (label-control differenced data)", (
        ParamSpec("fsl_mask_layer", "Brain mask layer", "layer", ""),
        _ASL_LABELLING, _ASL_DELAYS, _ASL_BOLUS,
        ParamSpec("fsl_asl_repeats", "Repeats per delay", "int", 1, min=1, max=10000),
        ParamSpec("fsl_asl_ibf", "Order (tis: repeats of each delay together; rpt: reordered first)", "choice",
                  "tis", choices=_fsl_choices("asl", "BLOCK_FORMATS", ("rpt", "tis"))),
        _ASL_BAT, _ASL_T1, _ASL_T1B,
        ParamSpec("fsl_asl_spatial", "Adaptive spatial prior", "bool", True),
        ParamSpec("fsl_asl_inferart", "Arterial (macrovascular) component", "bool", False),
        ParamSpec("fsl_asl_infertau", "Infer the labelling duration", "bool", False),
        ParamSpec("fsl_asl_infert1", "Include T1 uncertainty", "bool", False),
        _ASL_PVGM, _ASL_PVWM,
    ), cli="basil"),
    _asl("fsl_asl_file", "asl_file: label-control subtraction / averaging", (
        ParamSpec("fsl_asl_ntis", "Number of delays in the data", "int", 1, min=1, max=1000),
        ParamSpec("fsl_asl_operation", "Operation", "choice", "diff",
                  choices=_fsl_choices("asl", "ASL_FILE_OPERATIONS", ("diff", "split-pairs", "mean"))),
        _ASL_IAF, _ASL_IBF,
        ParamSpec("fsl_asl_obf", "Output order (tis = grouped by delay, as BASIL reads it)", "choice", "same",
                  choices=("same", "tis", "rpt")),
        _ASL_RPTS, ParamSpec("fsl_mask_layer", "Mask layer (optional)", "layer", ""),
    ), cli="asl-file"),
    _asl("fsl_asl_calib", "asl_calib: M0 from a reference region (active layer = calibration)", (
        ParamSpec("fsl_asl_perfusion_layer", "Perfusion layer to calibrate (optional)", "layer", ""),
        ParamSpec("fsl_asl_refmask_layer", "Reference-region mask layer", "layer", ""),
        ParamSpec("fsl_asl_struct_layer", "Brain-extracted structural (instead of a mask)", "layer", ""),
        ParamSpec("fsl_asl_asl2struct", "ASL → structural matrix (with the structural)", "str", ""),
        _ASL_TISSREF,
        ParamSpec("fsl_asl_calib_mode", "Mode", "choice", "longtr",
                  choices=_fsl_choices("asl", "CALIB_MODES", ("longtr", "satrecov"))),
        _ASL_TR, _ASL_CGAIN, ParamSpec("fsl_asl_te", "Echo time (ms)", "float", 0.0, min=0.0, max=1000.0),
        _ASL_ALPHA, ParamSpec("fsl_mask_layer", "Brain mask layer (optional)", "layer", ""),
    ), cli="asl-calib"),
)

_TOOLS = _TOOLS + _ASL_TOOLS

# ANTsPy / ANTsPyNet tools (their own module, placed in the browser by their inline meta).
from nvitk.gui.tools.ants_registry import ANTS_TOOLS as _ANTS_TOOLS  # noqa: E402

_TOOLS = _TOOLS + _ANTS_TOOLS




def visible_tool_ids() -> set[str]:
    """The gated tools that can run here (FreeSurfer found, its programs, FastSurfer + lapy)."""
    try:
        from nvitk.gui.tools.freesurfer_tools import available_tool_ids

        return available_tool_ids()
    except Exception:  # noqa: BLE001
        return set()


def categories() -> list[str]:
    """Display order of tool categories; *FreeSurfer* only when an installation is found."""
    shown = visible_tool_ids()
    return [c for c in _CATEGORY_ORDER if c != "FreeSurfer" or any(t.startswith("freesurfer_") for t in shown)]


def tools_for_category(category: str) -> list[GuiToolSpec]:
    """The registered tool specs of *category* (gated tools only when they can run here)."""
    tools = [t for t in _TOOLS if t.category == category]
    if any(t.id in _GATED_TOOL_IDS for t in tools):
        shown = visible_tool_ids()
        tools = [t for t in tools if t.id not in _GATED_TOOL_IDS or t.id in shown]
    return tools


def all_tools() -> tuple[GuiToolSpec, ...]:
    """Every registered GUI tool, including the pipeline-backed ones."""
    return _TOOLS


def tool_by_id(tool_id: str) -> GuiToolSpec | None:
    """Look up a registered :class:`GuiToolSpec` by its id, or ``None`` if unregistered."""
    for t in _TOOLS:
        if t.id == tool_id:
            return t
    return None


def operations_for_category(category: str) -> list[str]:
    """Display labels of every tool in *category*, for populating the operation dropdown."""
    return [t.label for t in tools_for_category(category)]


def tool_id_from_label(category: str, label: str) -> str | None:
    """Resolve a category/label combination back to its tool id, or ``None`` if unmatched."""
    for t in tools_for_category(category):
        if t.label == label:
            return t.id
    return None


def default_category() -> str:
    """The category selected by default when the Tools panel first loads."""
    return _CATEGORY_ORDER[0]


def default_operation(category: str) -> str:
    """The operation label selected by default for *category* (its first tool, or ``""`` if empty)."""
    ops = operations_for_category(category)
    return ops[0] if ops else ""


def params_for_tool(tool_id: str) -> tuple[ParamSpec, ...]:
    """Parameter specs registered for *tool_id*, empty if the tool is unknown or has none."""
    t = tool_by_id(tool_id)
    return t.params if t else ()


def operation_help_text(tool_id: str | None) -> str:
    """Brief description for the selected tool (Tools panel)."""
    from nvitk.gui.tools.descriptions import tool_description_text

    if not tool_id:
        return tool_description_text("", fallback_label="Select a category and operation.")
    spec = tool_by_id(tool_id)
    fallback = spec.label if spec else ""
    if spec and spec.description.strip():
        return spec.description.strip()
    return tool_description_text(tool_id, fallback_label=fallback)


# GUI SGE capability gate (layer-output tools only; v1 blocklist).
SGE_BLOCKLIST: frozenset[str] = frozenset({
    "centerline_detect_junctions",
    "centerline_cut_junctions",
    "centerline_to_polyline",
    "polyline_to_centerline",
    "vmtk_centerline_network",
    "centerline_center",
    "vmtk_vessel_enhancement",
    "measure_generate_suv",
    "measure_centerline_arc_length",
    "measure_morphometrics",
    "measure_loc_hemodynamics",
    "volume_mm3",
    "volume_cc",
    "mean_intensity",
    "integrated_intensity",
    "label_stats",
    "intensity_similarity",
    "dice",
    "volsim",
    "mcc",
    "jaccard",
    "voxel_metrics",
    "surface_metrics",
    "neurovasq_locs",
    "viz_flowshow",
    "viz_flow_traces",
    "viz_pet_hotspots",
    "viz_vessel_hemo",
    "viz_pitc",
    "viz_pwv",
    "viz_tof_morphometrics",
    "seg_eicab",
    "seg_eicab_postprocess",
    "orient_volume",
    "reorient_volume",
    "seg_mouse_brain",
    "seg_brain_extraction",
    "seg_mra_vessel",
    "seg_dkt",
    "mri_super_resolution",
    "seg_split_lr_cc",
    "seg_split_lr_midline",
    "seg_adjust_masks",
    "lab_mouse_tof_cow",
    "measure_voxelwise",
    "viz_voxelwise_3d",
    "viz_brain_vascular_map",
    "reg_flirt_rigid",
    "reg_flirt_apply",
    "siphon_correct",
    "pet_ureter_seg",
})

# The FreeSurfer topology tools run on this machine's FreeSurfer / FastSurfer (no cluster staging yet).
SGE_BLOCKLIST = SGE_BLOCKLIST | _GATED_TOOL_IDS

SGE_BLOCKLIST_PREFIXES: tuple[str, ...] = ("neurovasq_stage",)


def is_sge_capable(tool_id: str | None) -> bool:
    """Return True when *tool_id* can run through :func:`run_gui_tool_headless`."""
    if not tool_id:
        return False
    tid = str(tool_id).strip()
    # Registration, FreeSurfer, the networks and the other tools that work through the viewer:
    # run against a viewer rebuilt on the node (nvitk.gui.sge.recorded).
    from nvitk.gui.sge.recorded import is_recorded_tool

    if is_recorded_tool(tid):
        return tool_by_id(tid) is not None
    # FastSurfer / FSL: several inputs and outputs, staged their own way (nvitk.gui.sge.external).
    if tid.startswith(("fastsurfer_", "fsl_")):
        from nvitk.gui.sge.external import external_sge_capable

        return tool_by_id(tid) is not None and external_sge_capable(tid)
    if tid in SGE_BLOCKLIST:
        return False
    if any(tid.startswith(p) for p in SGE_BLOCKLIST_PREFIXES):
        return False
    spec = tool_by_id(tid)
    if spec is None:
        return False
    if spec.run_mode != "layer":
        return False
    return True


def sge_block_reason(tool_id: str | None) -> str:
    """Human-readable reason *tool_id* can't run via remote SGE, or ``""`` if it can."""
    if is_sge_capable(tool_id):
        return ""
    if not tool_id:
        return "No tool selected."
    spec = tool_by_id(str(tool_id))
    if spec is None:
        return f"Unknown tool {tool_id!r}."
    if str(tool_id).startswith(("fastsurfer_", "fsl_")):
        return f"{spec.label} works on this computer only (it reads local folders or installs software)."
    if spec.run_mode != "layer":
        return f"{spec.label} uses run mode {spec.run_mode!r} (not supported on SGE yet)."
    if str(tool_id) in SGE_BLOCKLIST:
        return f"{spec.label} requires Napari or a dedicated cluster CLI."
    return f"{spec.label} is not supported for remote SGE in this version."
