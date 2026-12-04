"""Run GUI catalog tools on Napari image layers."""

from __future__ import annotations

import csv
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from nvitk.core.array import as_backend_array, to_numpy
from nvitk.core.backend import get_global_backend, using, setup
from nvitk.gui.core.backend import (
    gpu_enabled,
    layer_data_for_tool,
    napari_array,
    napari_label_array,
    run_with_backend,
)
from nvitk.gui.core.log_panel import gui_log, run_subprocess_logged
from nvitk.gui.core.spatial import (
    align_mask_to_reference_layer,
    layer_to_image,
    nvitk_metadata_from_layer,
)
from nvitk.gui.tools.registry import tool_by_id
from nvitk.types import Image

setup(globals())

_MEASURE_NOTIFY = frozenset({
    "volume_mm3",
    "volume_cc",
    "masked_stats",
    "integrated_intensity",
    "suv_stats",
    "intensity_similarity",
    "dice",
    "jaccard",
    "volsim",
    "mcc",
    "voxel_metrics",
    "surface_metrics",
})

#: Tools that compare the active mask against another *mask*. They are the ones
#: that have to pair label id with label id: the rest compare a mask against an
#: image, where restricting the reference makes no sense.
_MASK_COMPARISON = frozenset({
    "dice",
    "jaccard",
    "volsim",
    "mcc",
    "voxel_metrics",
    "surface_metrics",
})

#: Which metrics each comparison tool reports.
_COMPARISON_METRICS: dict[str, tuple[str, ...]] = {
    "dice": ("dice",),
    "jaccard": ("jaccard",),
    "volsim": ("volsim",),
    "mcc": ("mcc",),
}


def _reference_and_mask_images(
    viewer: Any,
    mask_layer: Any,
    reference_layer_name: str,
    mask_data = None,
) -> tuple[Image, Image]:
    """Reference grid + mask (affine-resampled when Napari shows them aligned)."""
    ref_layer = _resolve_layer(viewer, reference_layer_name)
    ref_img, mask_img, resampled = align_mask_to_reference_layer(
        mask_layer, ref_layer, mask_data, order=0
    )
    if resampled:
        gui_log(
            f"Resampled mask '{getattr(mask_layer, 'name', 'layer')}' onto reference "
            f"'{ref_layer.name}' grid {tuple(ref_img.data.shape)}."
        )
    return ref_img, mask_img


def _resolve_layer(viewer: Any, name: str) -> Any:
    """Look up the layer named *name* in *viewer*; raises ``ValueError`` if blank or not found."""
    name = str(name or "").strip()
    if not name:
        raise ValueError("Select a reference layer.")
    for lyr in viewer.layers:
        if lyr.name == name:
            return lyr
    raise ValueError(f"Layer not found: {name}")


def _napari_data_to_world(layer: Any) -> np.ndarray | None:
    """*layer*'s full data->world matrix as Napari composes it (scale, translate, affine...),
    or ``None`` for a layer without Napari transforms (the headless stand-ins)."""
    import numpy as numpy_host  # module ``np`` may be a CuPy proxy via ``setup(globals())``

    transform = getattr(layer, "_data_to_world", None)
    matrix = getattr(transform, "affine_matrix", None)
    return None if matrix is None else numpy_host.asarray(matrix, dtype=float)


def _layer_param(params: dict[str, Any], key: str) -> str:
    """Layer dropdown value; treats ``(none)`` and empty as unset."""
    raw = str(params.get(key) or "").strip()
    if raw in ("", "(none)"):
        return ""
    return raw


def _format_metrics(metrics: dict[str, Any]) -> str:
    """Render a ``{name: value}`` metrics dict as ``"name: value"`` lines for a notification."""
    lines = [f"{k}: {v}" for k, v in metrics.items()]
    return "\n".join(lines)


def _suv_stats_kwargs(params: dict[str, Any]) -> dict[str, Any]:
    """Shared SUV conversion options for stats and volume tools."""
    return {
        "kinds": (str(params.get("suv_kind") or "bw"),),
        "philips": bool(params.get("philips_factor", True)),
        "revert_scaling": bool(params.get("revert_scaling", False)),
    }


def _layer_source_path(layer: Any) -> Path | None:
    """*layer*'s original source file path (from nvitk metadata), or ``None`` if unrecorded or the
    file no longer exists."""
    meta = nvitk_metadata_from_layer(layer)
    src = meta.get("source")
    if not src:
        return None
    path = Path(str(src))
    return path if path.is_file() else None


#: Temp dirs written by :func:`_ensure_nifti_path`, removed by the tool run that made them.
_TEMP_INPUT_DIRS: list[Path] = []


def _ensure_nifti_path(layer: Any, *, prefix: str) -> Path:
    """On-disk NIfTI of *layer* as it is now, for tools that read files (registration).

    Always the layer's current data, written the way saving the layer would (the
    file's axis order and affine). Its ``source`` file cannot stand in for it: a crop
    or a tool output inherits its source's metadata, so a cropped layer used to be
    registered as the whole image it came from. An untouched layer writes the very
    grid of its file, so a transform estimated on it still applies to that file.
    Uncompressed (it is read once), and removed by :func:`_remove_temp_inputs`.
    """
    from nvitk.gui.io.export import layer_to_image as export_image
    from nvitk.io import imsave

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"nvitk_{prefix}_"))
    _TEMP_INPUT_DIRS.append(tmp_dir)
    path = tmp_dir / "volume.nii"
    imsave(path, export_image(layer))
    return path


def _remove_temp_inputs(since: int) -> None:
    """Delete the :func:`_ensure_nifti_path` temp dirs created after the first *since*."""
    while len(_TEMP_INPUT_DIRS) > since:
        shutil.rmtree(_TEMP_INPUT_DIRS.pop(), ignore_errors=True)


def _export_layer_nifti(layer: Any, *, prefix: str, filename: str = "volume.nii.gz") -> Path:
    """Always write *layer*'s current data + affine to a temp NIfTI (no source short-circuit)."""
    from nvitk.io import imsave

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"nvitk_{prefix}_"))
    path = tmp_dir / filename
    imsave(path, layer_to_image(layer))
    return path


def _bridge_same_label_components(seg: Any, *, max_gap: int = 24) -> Any:
    """Connect nearby disconnected CCs that share the same label id (MST tubes)."""
    import numpy as numpy
    from nvitk.morphology.mst_bridge import bridge_binary_components_mst
    from scipy import ndimage as ndi

    # Force host arrays: scipy.ndimage / MST bridge are CPU-only.
    # Use stock NumPy: module ``np`` may be a CuPy proxy via ``setup(globals())``.
    out = numpy.asarray(to_numpy(seg), dtype=numpy.int32).copy()
    labels = [int(x) for x in numpy.unique(out) if int(x) != 0]
    for lab in labels:
        mask = out == lab
        n_cc = int(ndi.label(mask)[1])
        if n_cc <= 1:
            continue
        bridged = bridge_binary_components_mst(mask, max_gap=max_gap, tube_radius=1)
        out[numpy.asarray(to_numpy(bridged), dtype=bool)] = lab
    return out


def _run_pipeline_cli(spec: Any, params: dict[str, Any]) -> None:
    """Run a registered pipeline's CLI command as a subprocess (streaming output to the log panel),
    building argv from ``params["pipeline_argv"]`` if given, else a raw ``extra_args`` string."""
    cmd = str(spec.cli_command or "").strip()
    if not cmd:
        notify("Pipeline command not configured.", error=True)
        return
    exe = cmd.split()[0]
    if shutil.which(exe) is None:
        notify(
            f"Command {exe!r} not found on PATH. "
            f"Install the pipeline extra or run: {cmd} --help",
            error=True,
        )
        return
    wd = str(params.get("working_dir") or ".").strip() or "."
    argv = params.get("pipeline_argv")
    if not argv:
        extra = str(params.get("extra_args") or "--help").strip()
        argv = [exe, *shlex.split(extra)]
    notify(f"Running pipeline in {wd}")
    code = run_subprocess_logged(list(argv), cwd=wd)
    if code == 0:
        notify(f"Pipeline finished: {cmd}")
    else:
        notify(f"Pipeline exited with code {code}", error=True)


def _unique_labels(data: np.ndarray) -> list[int]:
    """Sorted distinct non-zero integer values in *data* (backend array, so CuPy inputs stay on-device)."""
    flat = as_backend_array(data).ravel()
    if flat.size == 0:
        return []
    # Unique on the backend; the short list of ids comes to the host for the Python loop.
    labels = to_numpy(np.unique(flat))
    return [int(x) for x in labels if int(x) != 0]


def _n_labels(data: Any) -> int:
    """How many distinct non-zero labels *data* holds (counted on the backend)."""
    arr = as_backend_array(data)
    return int(np.unique(arr[arr > 0]).size)


def _label_ids_array(label_ids: list[int]) -> np.ndarray:
    """Backend array of label ids for :func:`np.isin`.

    On the active backend, not the host: CuPy's ``isin`` rejects a plain list
    *and* a NumPy array for ``test_elements``, so a host array here fails on the
    GPU exactly where a list would.
    """
    return as_backend_array(label_ids)


def _multilabel_input_and_labels(
    layer: Any,
    *,
    target_mode: str,
    label_ids: list[int] | None,
    what: str = "this tool",
) -> tuple[Any, list[int]]:
    """
    The selected labels as a **multilabel** array plus their ids, for label-preserving tools.

    Deliberately bypasses :func:`prepare_layer_data`, which reduces a selection to its binary union
    and so destroys exactly the information a per-label tool needs.

    Reads through :func:`~nvitk.gui.labels.visibility.label_source_data` rather than ``layer.data``:
    the live label-visibility filter zeroes unselected labels *in the layer's own array* for Image
    masks, so a tool reading ``layer.data`` would silently operate on whatever the user last chose
    to look at.
    """
    from nvitk.gui.labels.visibility import label_source_data

    src = as_backend_array(label_source_data(layer))
    all_labels = _unique_labels(src)
    if not all_labels:
        raise ValueError("No non-zero labels in the active layer.")

    mode = target_mode.strip().lower()
    if mode == "label":
        if not label_ids:
            raise ValueError(f"Select at least one label for {what}.")
        labels = [int(x) for x in label_ids]
        # On the backend throughout: CuPy's isin / where reject a host array.
        work = np.where(np.isin(src, _label_ids_array(labels)), src, 0)
        return work, labels

    return src, all_labels


def _skeletonize_input_and_labels(
    layer: Any,
    *,
    target_mode: str,
    label_ids: list[int] | None,
) -> tuple[Any, list[int]]:
    """Multilabel mask + label ids for skeletonize (preserve per-vessel ids in output)."""
    return _multilabel_input_and_labels(
        layer, target_mode=target_mode, label_ids=label_ids, what="skeletonize"
    )


def multilabel_selection(
    layer: Any, *, spec: Any, target_mode: str, label_ids: list[int] | None
) -> list[int]:
    """
    Label ids a per-label run should iterate, or ``[]`` when the ordinary binary path applies.

    Per-label routing is only *different* from the ordinary path when there is more than one label
    in play, with a single label the two agree exactly, and taking the plain path there keeps the
    long-standing behaviour of every binary tool byte-identical.

    Shared with :mod:`nvitk.gui.sge.submit`, which stages the same decision for the cluster.
    """
    if spec is None or not getattr(spec, "multilabel", False):
        return []
    mode = str(target_mode).strip().lower()
    if mode == "label":
        ids = [int(x) for x in (label_ids or [])]
    elif mode == "all_labels":
        from nvitk.gui.labels.visibility import layer_label_ids

        # Through the layer's cache: this is a full np.unique over the mask
        # (~75 ms on a 151 MB label map) and it runs on every multi-label tool.
        ids = [int(x) for x in (label_ids or [])] or layer_label_ids(layer)
    else:
        return []
    return ids if len(ids) > 1 else []


def _run_multilabel(
    tool_id: str,
    layer: Any,
    viewer: Any,
    *,
    label_ids: list[int],
    params: dict[str, Any],
) -> np.ndarray:
    """
    Run *tool_id* once per label and recombine, keeping the original ids.

    The per-label run is a plain single-label invocation of the same dispatcher, so the operation a
    label sees here is *exactly* the one it would see if it were the only label selected: there is
    no second implementation of any tool to keep in step with the first.

    Ordering: earlier ids in *label_ids* win where two results overlap, matching
    :func:`~nvitk.segmentation.labels.apply_per_label`'s ``overlap="first"``. Inputs are disjoint by
    construction; outputs need not be: a dilation of two adjacent labels overlaps by design.
    """
    from nvitk.gui.labels.visibility import label_source_data

    # All on the backend: out / claimed are backend arrays, so each per-label result is too.
    source = as_backend_array(label_source_data(layer))
    out = np.zeros(source.shape, dtype=_multilabel_dtype(source, label_ids))
    claimed = np.zeros(source.shape, dtype=bool)

    for label in label_ids:
        result = run_gui_tool(
            tool_id, layer, viewer, target_mode="label", label_ids=[int(label)], params=params
        )
        if result is None:
            continue
        kept = as_backend_array(result) != 0
        if kept.shape != source.shape:
            raise ValueError(
                f"{tool_id} returned shape {tuple(kept.shape)} for label {label}, but the layer is "
                f"{tuple(source.shape)}. Per-label runs need a shape-preserving tool."
            )
        kept &= ~claimed
        out[kept] = int(label)
        claimed |= kept

    gui_log(
        f"{tool_id}: ran per label over {len(label_ids)} label(s) "
        f"({', '.join(str(i) for i in label_ids)}); output keeps the input's ids."
    )
    return out


def _multilabel_dtype(source: np.ndarray, label_ids: list[int]) -> Any:
    """Integer dtype for a recombined per-label output: the input's own, else the smallest that fits."""
    import numpy as numpy_host  # module ``np`` may be a CuPy proxy via ``setup(globals())``

    if numpy_host.issubdtype(source.dtype, numpy_host.integer):
        return source.dtype
    top = max((abs(int(v)) for v in label_ids), default=0)
    if top <= 255:
        return numpy_host.uint8
    return numpy_host.uint16 if top <= 65535 else numpy_host.int32


def prepare_layer_data(
    data: np.ndarray,
    *,
    target_mode: str,
    label_ids: list[int] | None,
) -> tuple[np.ndarray, str]:
    """Reduce layer *data* to the array a tool should operate on given *target_mode*
    (``"raw"``, ``"binary_mask"``, ``"label"``, or ``"all_labels"``), returning ``(array, mode_tag)``;
    raises ``ValueError`` for missing label ids or an unknown mode."""
    mode = target_mode.strip().lower()
    arr = as_backend_array(data)

    if mode == "raw":
        return arr, "raw"

    if mode == "binary_mask":
        if arr.dtype == bool:
            return arr.astype(np.uint8), "binary_mask"
        return (arr != 0).astype(np.uint8), "binary_mask"

    if mode == "label":
        if not label_ids:
            raise ValueError("Label mode requires one or more label ids.")
        # ``np.isin`` builds a sorted lookup over the whole volume; for the
        # single-label case that every per-label sweep takes, an equality test
        # is the same answer for a fraction of the work.
        if len(label_ids) == 1:
            mask = arr == int(label_ids[0])
        else:
            mask = np.isin(arr, _label_ids_array(label_ids))
        if not mask.any():
            raise ValueError(f"No voxels found for label id(s): {label_ids}")
        return mask.astype(np.uint8), f"label_{'_'.join(str(i) for i in label_ids)}"

    if mode == "all_labels":
        labels = _unique_labels(arr)
        if not labels:
            raise ValueError("No non-zero labels found in the active layer.")
        return (arr != 0).astype(np.uint8), "all_labels"

    raise ValueError(f"Unknown target mode: {target_mode}")


def coerce_tool_output(out: Any) -> np.ndarray:
    """Napari-safe NumPy output (never implicit CuPy -> NumPy conversion)."""
    return napari_array(out)


def coerce_label_output(out: Any) -> np.ndarray:
    """Napari-safe output for a **label map**: keeps the integer dtype the ids live in."""
    return napari_label_array(out)


def _order_param(params: dict[str, Any], default: int = 1) -> int:
    """The ``order`` (interpolation) parameter; an explicit 0 (nearest) is kept, not defaulted."""
    order = params.get("order")
    return default if order is None or order == "" else int(order)


def _geometric_output(out: Any, label_map: bool) -> np.ndarray:
    """Napari-safe output of a geometric tool: integer ids kept for a label map."""
    data = getattr(out, "data", out)
    return coerce_label_output(data) if label_map else coerce_tool_output(data)


def _morph_common(img: Image, op: str, params: dict[str, Any]) -> np.ndarray:
    """Apply the base morphology op named *op* (dilate/erode/open/close/fill_holes) to *img* with GUI
    parameters (footprint, iterations, mode, connectivity)."""
    from nvitk.morphology.binary import close, dilate, erode, fill_holes, open as morph_open

    fn = {
        "dilate": dilate,
        "erode": erode,
        "open": morph_open,
        "close": close,
        "fill_holes": fill_holes,
    }[op]
    kw = {
        "footprint": int(params.get("footprint") or 1) or None,
        "iterations": int(params.get("iterations") or 1),
        "mode": str(params.get("mode") or "binary"),
        "connectivity": int(params.get("connectivity") or 2),
    }
    if op == "fill_holes":
        # nvitk.morphology.binary.fill_holes does not accept connectivity; it uses scipy.ndimage.binary_fill_holes.
        kw = {"mode": kw["mode"]}
    with run_with_backend():
        return coerce_tool_output(fn(img, **kw))


def run_gui_tool(
    tool_id: str,
    layer: Any,
    viewer: Any,
    *,
    target_mode: str,
    label_ids: list[int] | None,
    params = None,
) -> np.ndarray | None:
    """Central GUI tool dispatcher: resolve *tool_id* in the registry and route to its implementation
    (pipeline CLI subprocess, a dedicated viz/measure handler, or a generic array-in/array-out tool
    call on *layer*'s prepared data). Returns the new layer data, or ``None`` for tools that manage
    their own output (pipelines, viewer overlays, notifications).

    Runs with every layer in its real placement: with resampling off on the main canvas the
    layers are drawn on their own voxel grids, and tools read and write real geometry
    (:func:`nvitk.gui.viz.main_canvas.world_geometry`)."""
    from nvitk.gui.viz.main_canvas import world_geometry

    with world_geometry(viewer):
        return _run_gui_tool(tool_id, layer, viewer, target_mode=target_mode, label_ids=label_ids,
                             params=params)


def _run_gui_tool(
    tool_id: str,
    layer: Any,
    viewer: Any,
    *,
    target_mode: str,
    label_ids: list[int] | None,
    params = None,
) -> np.ndarray | None:
    """:func:`run_gui_tool`'s body (layers already in their real placement)."""
    from nvitk.gui.tools.registry import TOOL_ID_ALIASES

    params = dict(params or {})
    alias = TOOL_ID_ALIASES.get(tool_id)
    if alias is not None:
        # A tool since folded into another: its id *is* some of the new one's options
        # (the old "keep outside" is the mode), so those win over anything passed.
        tool_id, implied = alias
        params = {**params, **implied}
        if not _layer_param(params, "mask_layer"):
            params["mask_layer"] = params.get("reference_layer", "")
    spec = tool_by_id(tool_id)
    if spec is None:
        raise ValueError(f"Unknown tool id: {tool_id}")

    if spec.run_mode == "pipeline":
        _run_pipeline_cli(spec, params)
        return None

    if tool_id == "centerline_detect_junctions":
        _run_centerline_detect_junctions(viewer, layer, label_ids, params)
        return None

    if tool_id == "centerline_to_polyline":
        _run_centerline_to_polyline(viewer, layer, label_ids, params)
        return None

    if tool_id == "polyline_to_centerline":
        _run_polyline_to_centerline(viewer, layer, params)
        return None

    if tool_id == "viz_cross_sections_generic":
        _run_cross_sections_generic(viewer, layer, params)
        return None

    if tool_id == "viz_vessel_cross_sections":
        _run_viz_vessel_cross_sections(viewer, layer, params)
        return None

    if tool_id == "measure_voxelwise":
        _run_measure_voxelwise(viewer)
        return None

    if tool_id == "viz_voxelwise_3d":
        _run_viz_voxelwise_3d(viewer)
        return None

    if tool_id == "viz_brain_vascular_map":
        _run_viz_brain_vascular_map(viewer, layer)
        return None

    if tool_id == "viz_ortho_views":
        _run_viz_ortho_views(viewer, layer)
        return None

    from nvitk.gui.tools.interpolation_tools import INTERPOLATION_TOOL_IDS

    if tool_id in INTERPOLATION_TOOL_IDS:
        from nvitk.gui.tools.interpolation_tools import run_interpolation_tool

        run_interpolation_tool(tool_id, viewer, layer, params, label_ids=label_ids)
        return None

    if tool_id.startswith("fastsurfer_"):
        from nvitk.gui.tools.fastsurfer_tools import run_fastsurfer_tool

        run_fastsurfer_tool(tool_id, viewer, layer, params)
        return None

    if tool_id.startswith("freesurfer_"):
        from nvitk.gui.tools.freesurfer_tools import run_freesurfer_tool

        run_freesurfer_tool(tool_id, viewer, layer, params)
        return None

    if tool_id.startswith("fsl_"):
        from nvitk.gui.tools.fsl_tools import run_fsl_tool

        run_fsl_tool(tool_id, viewer, layer, params)
        return None

    from nvitk.gui.tools.reconstruction_tools import RECONSTRUCTION_TOOL_IDS

    if tool_id in RECONSTRUCTION_TOOL_IDS:
        from nvitk.gui.tools.reconstruction_tools import run_reconstruction_tool

        run_reconstruction_tool(tool_id, viewer, layer, params)
        return None

    # 3D+t and k-space tools manage their own output layers (a 3D result of a
    # 3D+t layer, a k-space view with its complex data kept beside it).
    _time_freq = {
        "time_extract_frame": "run_extract_frame",
        "time_projection": "run_temporal_projection",
        "time_curve": "run_time_curve",
        "time_stack_layers": "run_stack_layers",
        "kspace_fft": "run_kspace",
        "kspace_ifft": "run_inverse_kspace",
        "kspace_filter": "run_kspace_filter",
    }
    if tool_id in _time_freq:
        from nvitk.gui.viz import time_frequency

        getattr(time_frequency, _time_freq[tool_id])(viewer, layer, params)
        return None

    if tool_id == "viz_vessel_cpr":
        _run_viz_vessel_cpr(viewer, layer, label_ids, params)
        return None

    if tool_id == "lab_mouse_tof_cow":
        from nvitk.gui.lab.mouse_tof_cow import start_mouse_tof_cow

        start_mouse_tof_cow(viewer, layer)
        return None

    if tool_id == "measure_morphometrics":
        _run_measure_morphometrics(viewer, layer, params)
        return None

    if tool_id == "viz_flowshow":
        _run_viz_flowshow_napari(viewer, layer, params, label_ids=label_ids)
        return None

    if tool_id == "viz_flow_traces":
        _run_viz_flow_traces(viewer, layer, params, label_ids=label_ids)
        return None

    if tool_id == "vmtk_vessel_enhancement":
        _run_vmtk_vessel_enhancement(viewer, layer, params)
        return None

    if tool_id == "vmtk_centerline_network":
        _run_vmtk_centerline_network(viewer, layer, label_ids, params)
        return None

    if tool_id == "centerline_center":
        _run_centerline_center(viewer, layer, label_ids, params)
        return None

    if tool_id in {"viz_vessel_hemo", "viz_pitc", "viz_pwv"}:
        _run_viz_vessel_hemo(viewer, layer, params)
        return None

    if tool_id == "viz_tof_morphometrics":
        _run_viz_tof_morphometrics(viewer, layer, params)
        return None

    if tool_id == "measure_generate_suv":
        from nvitk.measure.suv import suv_image

        pet = layer_to_image(layer)
        if pet.ndim != 3:
            raise ValueError("Generate SUV requires a 3D PET image layer.")
        suv_out = suv_image(
            pet,
            kind=str(params.get("suv_kind") or "bw"),
            philips=bool(params.get("philips_factor", True)),
            revert_scaling=bool(params.get("revert_scaling", False)),
        )
        notify(
            f"SUV ({params.get('suv_kind') or 'bw'}) volume ready "
            f"(shape {tuple(suv_out.data.shape)})."
        )
        return to_numpy(suv_out.data)

    if tool_id == "neurovasq_locs":
        _run_neurovasq_locs(viewer, layer, params)
        return None

    if tool_id.startswith("neurovasq_stage"):
        _run_neurovasq_stage(tool_id, params)
        return None

    if tool_id == "measure_centerline_arc_length":
        _run_measure_centerline_arc_length(viewer, layer, label_ids, params)
        return None

    if tool_id == "measure_loc_hemodynamics":
        _run_measure_loc_hemodynamics(viewer, layer, params)
        return None

    if tool_id == "export_view_png":
        from nvitk.gui.viz.view_capture import export_view_png

        out = str(params.get("output_path") or "view.png").strip()
        if not out:
            raise ValueError("Set an output PNG path.")
        export_view_png(
            viewer,
            out,
            canvas_only=bool(params.get("canvas_only", True)),
        )
        notify(f"Saved 3D view → {out}")
        return None

    if tool_id == "export_view_gif":
        from nvitk.gui.viz.view_capture import export_view_gif

        out = str(params.get("output_path") or "view.gif").strip()
        if not out:
            raise ValueError("Set an output GIF path.")
        t_axis = int(params.get("time_axis", -1))
        n = export_view_gif(
            viewer,
            out,
            fps=float(params.get("gif_fps") or 8.0),
            time_axis=t_axis if t_axis >= 0 else None,
            canvas_only=bool(params.get("canvas_only", True)),
            layer=layer,
        )
        notify(f"Saved {n}-frame GIF → {out}")
        return None

    if tool_id == "orient_volume":
        from nvitk.gui.core.spatial import orientation_text
        from nvitk.gui.core.orientation import apply_target_orientation
        from nvitk.io._common import orientation_codes_from_affine

        raw = layer_data_for_tool(layer.data)
        src = layer_to_image(layer, raw)
        if src.affine is None:
            raise ValueError("Active layer has no affine; orientation requires spatial metadata.")
        if src.ndim != 3:
            raise ValueError("View / reorient orientation requires a 3D layer.")
        current = orientation_codes_from_affine(src.affine) or "unknown"
        target = str(params.get("target_orientation") or "RAS").upper()
        mode = str(params.get("orient_mode") or "view").lower()
        if mode == "view":
            detail = orientation_text(layer, viewer)
            notify(
                f"Current orientation: {current}\n"
                f"Target (reorient): {target}\n\n{detail}"
            )
            return None
        if current == target:
            notify(f"Layer is already {target}.")
            return None
        previous, _ = apply_target_orientation(viewer, layer, target)
        notify(f"Reoriented {previous} → {target}.")
        return None

    if tool_id == "reorient_volume":
        from nvitk.gui.core.orientation import configure_viewer_for_layer
        from nvitk.io._common import orientation_codes_from_affine
        from nvitk.transform.reorient import reorient_volume

        raw = layer_data_for_tool(layer.data)
        src = layer_to_image(layer, raw)
        if src.ndim != 3:
            raise ValueError("Reorient requires a 3D layer.")

        mode = str(params.get("reorient_mode") or "mouse").strip().lower()
        ref_img = None
        ref_name = str(params.get("reference_layer") or "").strip()
        if mode in ("reference", "ref") or ref_name:
            if not ref_name or ref_name.lower() in ("(none)", "none", ""):
                if mode in ("reference", "ref"):
                    raise ValueError("Reference mode requires a reference layer.")
            else:
                ref_layer = _resolve_layer(viewer, ref_name)
                ref_img = layer_to_image(ref_layer)

        flip_axes = (
            bool(params.get("flip_x")),
            bool(params.get("flip_y")),
            bool(params.get("flip_z")),
        )
        with using(get_global_backend()):
            out = reorient_volume(
                src,
                mode=mode,
                reference=ref_img,
                target_orientation=str(params.get("target_orientation") or "LAS"),
                permute_order=str(params.get("permute_order") or "0,1,2"),
                flip_axes=flip_axes,
                reset_affine=bool(params.get("reset_affine")),
            )

        arr = to_numpy(out.data)
        new_aff = out.affine
        if new_aff is None:
            raise ValueError("Reorient produced no affine.")
        # The affine only feeds host consumers (nibabel axis codes, the napari
        # layer affine and its metadata): keep it on the host.
        new_aff = to_numpy(new_aff).astype(float)
        codes = orientation_codes_from_affine(new_aff) or (
            out.orientation or str(params.get("target_orientation") or "")
        )

        name = f"{layer.name}_reorient"
        meta = dict(getattr(layer, "metadata", None) or {})
        nv = dict(nvitk_metadata_from_layer(layer))
        nv["affine"] = new_aff
        nv["orientation"] = codes
        with using("cpu"):
            for i, key in enumerate(("x_res", "y_res", "z_res")):
                nv[key] = float(np.linalg.norm(new_aff[:3, i]))
        nv["spacing"] = (nv["x_res"], nv["y_res"], nv["z_res"])
        nv["shape"] = tuple(int(s) for s in arr.shape)
        meta["nvitk_metadata"] = nv
        meta["orientation"] = codes
        if out.axes:
            meta["axes"] = out.axes

        new_layer = viewer.add_image(arr, name=name, affine=new_aff, metadata=meta)
        if out.axes and len(out.axes) == int(arr.ndim):
            try:
                new_layer.axis_labels = tuple(out.axes)
            except Exception:
                pass
        configure_viewer_for_layer(viewer, new_layer, configure_dims=True)
        try:
            viewer.reset_view()
        except Exception:
            pass
        notify(
            f"Reoriented → {name} ({codes}, shape={tuple(arr.shape)}, "
            f"spacing={[round(nv[k], 4) for k in ('x_res', 'y_res', 'z_res')]})"
        )
        return None

    bk = get_global_backend()
    data = layer_data_for_tool(layer.data)

    if tool_id == "seg_mask_image":
        # Manages its own output: the result is the *image*'s layer, whichever of the
        # image and the mask was the active one.
        _run_mask_image(viewer, layer, params, label_ids=label_ids, backend=bk)
        return None
    if not gpu_enabled():
        data = as_backend_array(to_numpy(data))

    if tool_id == "skeletonize":
        from nvitk.morphology.centerline import skeletonize_labeled

        work, labels = _skeletonize_input_and_labels(
            layer, target_mode=target_mode, label_ids=label_ids
        )
        if not gpu_enabled():
            work = as_backend_array(to_numpy(work))
        with using(bk):
            # ``skeletonize_labeled`` already paints the ids back, so this is a label map and must
            # keep its integer dtype rather than being cast to float like an intensity result.
            return coerce_label_output(
                skeletonize_labeled(
                    work, labels=labels, min_points=1,
                    method=_skeleton_method(params), spacing=_layer_spacing(layer),
                )
            )

    # Per-label routing
    # A multi-label selection on a per-label tool runs the tool once on each label and recombines,
    # so the output carries the same parcellation the input did. Placed here so it is decided before
    # ``prepare_layer_data`` collapses the selection into its binary union.
    per_label = multilabel_selection(
        layer, spec=spec, target_mode=target_mode, label_ids=label_ids
    )
    if per_label:
        return _run_multilabel(tool_id, layer, viewer, label_ids=per_label, params=params)

    if tool_id in _MASK_COMPARISON:
        # Handled whole: this path needs both label maps intact.
        #
        # "All labels" deliberately does *not* seed the list from the active
        # layer. A structure the reference has and the prediction missed
        # entirely would then never appear in the report: the one result you
        # most need to see. _run_mask_comparison takes the union of both maps.
        ids = list(label_ids or []) if target_mode == "label" else []
        _run_mask_comparison(tool_id, layer, viewer, data, ids, params=params)
        return None

    if tool_id in _MEASURE_NOTIFY:
        per_label_ids = label_ids
        if target_mode == "all_labels":
            per_label_ids = label_ids or _unique_labels(data)
            if not per_label_ids:
                raise ValueError("No non-zero labels in the active layer.")
            _run_measure_per_label(
                tool_id, layer, viewer, data, per_label_ids, params=params
            )
            return None
        if target_mode == "label" and label_ids and len(label_ids) > 1:
            _run_measure_per_label(
                tool_id, layer, viewer, data, label_ids, params=params
            )
            return None

    proc_data, _tag = prepare_layer_data(data, target_mode=target_mode, label_ids=label_ids)
    if not gpu_enabled():
        proc_data = as_backend_array(to_numpy(proc_data))
    img = layer_to_image(layer, proc_data)

    # A geometric transform moves a label map's ids (only the selected ones when labels
    # are picked), not the binary union the label target modes reduce it to.
    geo_labels = False
    if spec.geometric:
        from nvitk.gui.labels.visibility import is_label_like_layer

        geo_labels = is_label_like_layer(layer)
        if geo_labels:
            ids_data = as_backend_array(data)
            if target_mode == "label" and label_ids:
                ids_data = np.where(np.isin(ids_data, _label_ids_array(label_ids)), ids_data, 0)
            img = layer_to_image(layer, ids_data)

    if spec.needs_3d and img.ndim != 3:
        raise ValueError(f"{spec.label} requires a 3D layer.")

    if tool_id == "bilateral":
        from nvitk.restoration import bilateral

        kw = {
            "do_3d": bool(params.get("do_3d")),
            "axis": int(params.get("axis") or 0),
            "backend": bk,
        }
        ss = float(params.get("sigma_spatial") or 0)
        sc = float(params.get("sigma_color") or 0)
        if ss > 0:
            kw["sigma_spatial"] = ss
        if sc > 0:
            kw["sigma_color"] = sc
        with using(bk):
            return coerce_tool_output(bilateral(img, **kw))

    if tool_id == "n4_bias":
        from nvitk.restoration import n4_bias_field_correction

        mask_img = None
        ref_name = str(params.get("reference_layer") or "").strip()
        if ref_name and ref_name not in ("", "(none)"):
            mask_layer = _resolve_layer(viewer, ref_name)
            _, mask_img, _ = align_mask_to_reference_layer(mask_layer, layer, order=0)
        shrink = int(params.get("shrink_factor") or 4)
        spline = float(params.get("spline_param") or 0.0)
        with using("numpy"):
            out = n4_bias_field_correction(
                img,
                mask=mask_img,
                shrink_factor=shrink,
                spline_param=spline if spline > 0 else None,
                rescale_intensities=bool(params.get("rescale_intensities")),
            )
            return coerce_tool_output(out)

    if tool_id == "mri_super_resolution":
        from nvitk.restoration import mri_super_resolution

        text = str(params.get("expansion_factor") or "1,1,2").replace(";", ",")
        parts = [p.strip() for p in text.split(",") if p.strip()]
        if len(parts) == 1:
            v = int(round(float(parts[0])))
            expansion = (v, v, v)
        elif len(parts) == 3:
            expansion = tuple(int(round(float(p))) for p in parts)
        else:
            raise ValueError("expansion_factor must be one value or three comma-separated integers")
        with using("numpy"):
            out = mri_super_resolution(
                img,
                expansion_factor=expansion,
                feature=str(params.get("sr_feature") or "vgg"),
            )
            return coerce_tool_output(out)

    if tool_id == "sliding_threshold":
        from nvitk.filters.sliding_threshold import (
            binary_mask_sliding_threshold_2d,
            binary_mask_sliding_threshold_3d,
        )

        arr = layer_data_for_tool(img.data)
        step = float(params.get("step") or 0.001)
        up = float(params.get("up_thresh") or 0.8)
        smf = int(params.get("smf") or 10)
        shift_hm = bool(params.get("shift_hm", True))
        with run_with_backend():
            if arr.ndim == 2:
                out = binary_mask_sliding_threshold_2d(
                    arr,
                    step=step,
                    up_thresh=up,
                    smf=smf,
                    shift_hm_flag=shift_hm,
                )
            elif arr.ndim == 3:
                out, _ = binary_mask_sliding_threshold_3d(
                    arr,
                    step=step,
                    up_thresh=up,
                    smf=smf,
                    shift_hm_flag=shift_hm,
                )
            else:
                raise ValueError(f"Sliding threshold expects 2D or 3D data, got {arr.ndim}D")
            return coerce_tool_output(out)

    if tool_id == "hessian_filter":
        from nvitk.filters.hessian import hessian_filter, parse_sigmas

        with using("numpy"):
            out = hessian_filter(
                img,
                sigmas=parse_sigmas(str(params.get("hessian_sigmas") or "")),
                black_ridges=bool(params.get("black_ridges", False)),
                alpha=float(params.get("hessian_alpha") or 0.5),
                beta=float(params.get("hessian_beta") or 0.5),
                gamma=float(params.get("hessian_gamma") or 15.0),
            )
            return coerce_tool_output(out.data if hasattr(out, "data") else out)

    if tool_id.startswith("sk_"):
        return _run_skimage_filter(tool_id, img, params)

    if tool_id == "jerman_filter":
        from nvitk.filters.jerman import jerman_filter, parse_sigmas

        with using("numpy"):
            out = jerman_filter(
                img,
                sigmas=parse_sigmas(str(params.get("jerman_sigmas") or "")),
                tau=float(params.get("jerman_tau") or 0.5),
                black_ridges=bool(params.get("black_ridges", False)),
            )
            return coerce_tool_output(out.data if hasattr(out, "data") else out)

    if tool_id == "snakes_filter":
        from nvitk.gui.labels.visibility import is_label_like_layer, label_source_data
        from nvitk.filters.snakes import snakes_filter

        mask_name = _layer_param(params, "reference_layer")
        if not mask_name:
            raise ValueError("Select an init contour mask layer in the reference dropdown.")
        mask_layer = _resolve_layer(viewer, mask_name)
        mask_src = label_source_data(mask_layer) if is_label_like_layer(mask_layer) else None
        _, mask_img, resampled = align_mask_to_reference_layer(
            mask_layer, layer, mask_src, order=0
        )
        if resampled:
            gui_log(
                f"Resampled init mask '{mask_layer.name}' onto image '{layer.name}' "
                f"grid {tuple(img.data.shape)}."
            )
        with using("numpy"):
            def _f(key: str, default: float) -> float:
                """Read ``params[key]`` as a float, falling back to *default* when unset."""
                v = params.get(key)
                return float(default if v is None else v)

            def _i(key: str, default: int) -> int:
                """Read ``params[key]`` as an int, falling back to *default* when unset."""
                v = params.get(key)
                return int(default if v is None else v)

            out = snakes_filter(
                img,
                mask_img,
                alpha=_f("snakes_alpha", 0.01),
                beta=_f("snakes_beta", 0.1),
                w_line=_f("snakes_w_line", 0.0),
                w_edge=_f("snakes_w_edge", 1.0),
                gamma=_f("snakes_gamma", 0.01),
                max_num_iter=_i("snakes_max_iter", 2500),
                gaussian_sigma=_f("snakes_sigma", 1.0),
                n_points=_i("snakes_n_points", 400),
                axis=_i("snakes_axis", 0),
            )
            return coerce_tool_output(out.data if hasattr(out, "data") else out)

    if tool_id in ("dilate", "erode", "open", "close", "fill_holes"):
        return _morph_common(img, tool_id, params)

    if tool_id == "label_cc":
        from nvitk.morphology.components import label_connected

        with using(bk):
            labeled, _n = label_connected(
                img, connectivity=int(params.get("connectivity") or 1)
            )
            return coerce_tool_output(labeled)

    if tool_id == "remove_small_components":
        from nvitk.morphology.components import remove_small_components

        with using(bk):
            return coerce_tool_output(
                remove_small_components(
                    img,
                    min_size=int(params.get("min_size") or 64),
                    connectivity=int(params.get("connectivity") or 1),
                )
            )

    if tool_id == "volume_projection":
        from nvitk.gui.core.orientation import _axes_string_from_layer
        from nvitk.transform.projection import project_volume

        axis = int(params.get("projection_axis", -1))
        if axis < 0:
            axes_str = _axes_string_from_layer(layer)
            if axes_str and "Z" in axes_str.upper():
                axis = axes_str.upper().index("Z")
            else:
                axis = min(2, int(img.ndim) - 1)
        method = str(params.get("projection_method") or "max")
        if int(img.ndim) < 3:
            raise ValueError("Volume projection requires at least 3 dimensions.")
        if axis < 0 or axis >= int(img.ndim):
            raise ValueError(f"Projection axis {axis} is invalid for ndim={img.ndim}.")
        with using(bk):
            out_img = project_volume(img, axis=axis, method=method)
        notify(
            f"Projection ({method}) along axis {axis}: "
            f"{tuple(img.data.shape)} → {tuple(out_img.data.shape)}"
        )
        return coerce_tool_output(out_img.data)

    if tool_id == "isotropy":
        from nvitk.transform.isotropy import isotropy

        axis = int(params.get("axis", -1))
        factor = float(params.get("factor") or 0)
        kw = {"order": 0 if geo_labels else _order_param(params)}
        if axis >= 0:
            kw["axis"] = axis
        if factor > 0:
            kw["factor"] = factor
        with using(bk):
            return _geometric_output(isotropy(img, **kw), geo_labels)

    if tool_id == "rotate_volume":
        from nvitk.transform.rotate import rotate_volume

        with using(bk):
            out = rotate_volume(
                img,
                float(params.get("angle_degrees") if params.get("angle_degrees") is not None else 90.0),
                axis=int(params.get("axis") if params.get("axis") is not None else 2),
                order=0 if geo_labels else _order_param(params),
                reshape=bool(params.get("reshape")),
            )
            return _geometric_output(out, geo_labels)

    if tool_id == "swap_axes":
        from nvitk.transform.swap_axes import swap_axes

        a0 = int(params.get("swap_axis0") if params.get("swap_axis0") is not None else 0)
        a1 = int(params.get("swap_axis1") if params.get("swap_axis1") is not None else 1)
        with using(bk):
            out = swap_axes(img, a0, a1)
            return _geometric_output(out, geo_labels)

    if tool_id == "resample_to":
        from nvitk.transform.resampling import resample_to

        ref_layer = _resolve_layer(viewer, str(params.get("reference_layer") or ""))
        target = layer_to_image(ref_layer)
        # Map both grids with the data->world transform Napari draws them with (affine
        # *and* scale/translate), so the result matches what the viewer shows aligned.
        # Headless stand-in layers have no such transform and keep their file affine.
        # The output layer is placed on the reference by the Tools panel
        # (``output_on_reference_grid``).
        for image, source_layer in ((img, layer), (target, ref_layer)):
            world = _napari_data_to_world(source_layer)
            if world is not None and world.shape == (4, 4):
                image.metadata["affine"] = world
        with using(bk):
            out = resample_to(img, target, order=0 if geo_labels else _order_param(params))
            return _geometric_output(out, geo_labels)

    if tool_id == "oblique_slice":
        from nvitk.transform.oblique import oblique_slice

        arr = as_backend_array(img.data)
        if not geo_labels:
            arr = arr.astype(np.float64)
        cx, cy, cz = [s / 2.0 for s in arr.shape]
        center = (cx, cy, cz)
        u = (0.0, 1.0, 0.0)
        v = (0.0, 0.0, 1.0)
        with using(bk):
            slc = oblique_slice(
                arr,
                center_xyz=center,
                u_xyz=u,
                v_xyz=v,
                radius_vox=float(params.get("radius_vox") or 40),
                res=int(params.get("res") or 256),
                order=0 if geo_labels else _order_param(params),
            )
            return _geometric_output(slc, geo_labels)

    if tool_id == "volume_mm3":
        from nvitk.measure.volume import volume_mm3

        vol = volume_mm3(img)
        notify(f"Volume: {vol:.3f} mm³")
        return None

    if tool_id == "volume_cc":
        from nvitk.measure.volume import volume_cc

        vol = volume_cc(img)
        notify(f"Volume: {vol:.6f} cc ({vol * 1000:.3f} mm³)")
        return None

    if tool_id == "masked_stats":
        from nvitk.measure.intensity import masked_stats

        ref_name = str(params.get("reference_layer") or "").strip()
        intensity, mask_img = _reference_and_mask_images(
            viewer, layer, ref_name, proc_data
        )
        stats = masked_stats(intensity, mask_img)
        _notify_results(
            viewer,
            _tool_label(tool_id),
            {k: round(float(v), 6) for k, v in stats.items()},
            subtitle=f"{getattr(layer, 'name', 'active')} over {ref_name or 'itself'}",
        )
        return None

    if tool_id == "integrated_intensity":
        from nvitk.measure.radiomics import integrated_intensity

        ref_name = str(params.get("reference_layer") or "").strip()
        intensity, mask_img = _reference_and_mask_images(
            viewer, layer, ref_name, proc_data
        )
        val = integrated_intensity(intensity, mask_img)
        notify(f"Integrated intensity: {val:.6g}")
        return None

    if tool_id == "suv_stats":
        from nvitk.measure.suv import suv_stats

        ref_name = str(params.get("reference_layer") or "").strip()
        if ref_name:
            pet, mask_img = _reference_and_mask_images(viewer, layer, ref_name, proc_data)
        else:
            pet = img
            mask_img = img
        stats = suv_stats(pet, mask_img, **_suv_stats_kwargs(params))
        _notify_results(
            viewer,
            _tool_label(tool_id),
            {k: round(float(v), 6) for k, v in stats.items()},
            subtitle=f"{getattr(layer, 'name', 'active')} over {ref_name or 'itself'}",
        )
        return None

    if tool_id == "intensity_similarity":
        _run_intensity_similarity(viewer, layer, params)
        return None

    if tool_id == "measure_mask_hemodynamics":
        mask_vol = data if target_mode in ("label", "all_labels", "raw") else proc_data
        lids = params.get("selected_label_ids") or label_ids
        if target_mode == "all_labels" and not lids:
            lids = _unique_labels(mask_vol)
        _run_measure_mask_hemodynamics(viewer, layer, mask_vol, params, label_ids=lids)
        return None

    if tool_id == "viz_pet_hotspots":
        # prepare_layer_data already merged selected labels into a binary ROI mask.
        hotspot_label_ids = (
            None if target_mode in ("label", "binary_mask", "all_labels") else label_ids
        )
        _run_viz_pet_hotspots(
            viewer, layer, proc_data, params, label_ids=hotspot_label_ids
        )
        return None

    if tool_id == "centerline_cut_junctions":
        return _run_centerline_cut_junctions(viewer, layer, label_ids, params)

    if tool_id == "siphon_correct":
        from nvitk.morphology.centerline_siphon import correct_siphon_centerlines

        tof_layer = _resolve_layer(viewer, str(params.get("reference_layer") or ""))
        tof_img = layer_to_image(tof_layer)
        ids = params.get("selected_label_ids") or parse_label_ids(
            str(params.get("correction_ids") or "1,2")
        )
        if not ids:
            ids = [1, 2]
        out_dir = str(params.get("output_dir") or "").strip() or None
        notify("Running ICA siphon correction (minimum cut, CPU)…")
        result = correct_siphon_centerlines(
            tof_img,
            img,
            correction_ids=ids,
            out_dir=out_dir,
            save_qc=bool(out_dir),
            pretess=bool(params.get("siphon_pretess", True)),
            resegment=str(params.get("siphon_resegment") or "none"),
            max_cut_mm3=float(params.get("siphon_max_cut_mm3") or 20.0),
        )
        _add_siphon_layers(viewer, layer, result, ids)
        _notify_results(
            viewer, _tool_label(tool_id), _siphon_rows(result, ids),
            subtitle=getattr(layer, "name", ""), row_header="label",
            note=f"Outputs: {out_dir}" if out_dir else "",
        )
        return None

    if tool_id == "mask_genus":
        from nvitk.morphology.centerline_siphon import compute_mask_genus

        report = compute_mask_genus(proc_data)
        _notify_results(
            viewer,
            _tool_label(tool_id),
            {
                "beta0": int(report.beta0),
                "beta1": int(report.beta1),
                "beta1_raw": int(report.beta1_raw),
                "max_cycle_len": int(report.max_cycle_len),
            },
            subtitle=getattr(layer, "name", ""),
        )
        return None

    if tool_id == "seg_get_label":
        from nvitk.segmentation.labels import get_label

        lid = int(params.get("label_id") or 1)
        return coerce_tool_output(get_label(img, lid))

    if tool_id == "seg_combine_labels":
        from nvitk.segmentation.labels import combine_labels

        ids = parse_label_ids(str(params.get("label_ids") or ""))
        new_id = int(params.get("new_id") or 1)
        return coerce_tool_output(combine_labels(img, ids, new_id=new_id))

    if tool_id == "seg_remove_labels":
        from nvitk.segmentation.labels import remove_labels

        ids = parse_label_ids(str(params.get("label_ids") or ""))
        return coerce_tool_output(remove_labels(img, ids))

    if tool_id == "seg_pet_ureter":
        return _run_seg_pet_ureter(viewer, layer, params)

    if tool_id == "seg_convex_hull_slice":
        from nvitk.segmentation.hull_edt import convex_hull_slicewise

        out = convex_hull_slicewise(img, axis=int(params.get("hull_axis") or 2))
        return coerce_tool_output(out.data if hasattr(out, "data") else out)

    if tool_id == "seg_convex_hull_3d":
        from nvitk.segmentation.hull_edt import convex_hull_3d

        out = convex_hull_3d(img)
        return coerce_tool_output(out.data if hasattr(out, "data") else out)

    if tool_id == "seg_distance_transform":
        from nvitk.gui.core.spatial import layer_spacing
        from nvitk.segmentation.hull_edt import distance_transform

        sp = layer_spacing(layer) if bool(params.get("edt_use_spacing", True)) else None
        spacing = None
        if sp is not None and len(sp) >= 3:
            spacing = (float(sp[0]), float(sp[1]), float(sp[2]))
        rad = float(params.get("radius_mm") or 0.0)
        out = distance_transform(
            img,
            spacing=spacing,
            radius_mm=rad if rad > 0 else None,
        )
        return coerce_tool_output(out.data if hasattr(out, "data") else out)

    if tool_id == "seg_mask_union":
        return _run_mask_binary_op(viewer, layer, proc_data, params, "mask_union")

    if tool_id == "seg_mask_intersection":
        return _run_mask_binary_op(viewer, layer, proc_data, params, "mask_intersection")

    if tool_id == "seg_mask_subtract":
        return _run_mask_binary_op(viewer, layer, proc_data, params, "mask_subtract")

    if tool_id == "seg_mask_xor":
        return _run_mask_binary_op(viewer, layer, proc_data, params, "mask_xor")

    if tool_id == "seg_mask_complement":
        from nvitk.segmentation.mask_ops import mask_complement

        a_img = layer_to_image(layer, proc_data)
        ref_name = str(params.get("reference_layer") or "").strip()
        if ref_name:
            ref_layer = _resolve_layer(viewer, ref_name)
            _, within_img, _ = align_mask_to_reference_layer(
                ref_layer, layer, proc_data, order=0
            )
            out = mask_complement(a_img, within_img)
        else:
            out = mask_complement(a_img)
        return coerce_tool_output(out.data if hasattr(out, "data") else out)

    if tool_id == "seg_biggest_cc":
        from nvitk.segmentation.labels import biggest_cc

        n_keep = max(1, int(params.get("n_largest") or 1))
        return coerce_tool_output(biggest_cc(img, n=n_keep))

    if tool_id == "morph_biggest_cc":
        from nvitk.morphology import make_ball_footprint
        from nvitk.segmentation.labels import biggest_cc

        conn = int(params.get("connectivity") or 1)
        n_keep = max(1, int(params.get("n_largest") or 1))
        rank = min(3, int(proc_data.ndim))
        # Base-tool structuring element (equals generate_binary_structure at r=1).
        structure = make_ball_footprint(rank, connectivity=conn)
        return coerce_tool_output(biggest_cc(img, structure=structure, n=n_keep))

    if tool_id == "seg_split_lr_cc":
        from nvitk.segmentation.hemisphere import split_lr_by_cc

        left, right = split_lr_by_cc(img)
        notify("Split L/R: added left and right layers (see new images).")
        viewer.add_image(coerce_tool_output(left), **_layer_kwargs_from(layer, "split_L"))
        viewer.add_image(coerce_tool_output(right), **_layer_kwargs_from(layer, "split_R"))
        return None

    if tool_id == "seg_split_lr_midline":
        from nvitk.segmentation.hemisphere import split_lr_by_midline

        px = int(params.get("plane_x") or 0)
        left, right = split_lr_by_midline(img, plane_x=px if px > 0 else None)
        viewer.add_image(coerce_tool_output(left), **_layer_kwargs_from(layer, "midline_L"))
        viewer.add_image(coerce_tool_output(right), **_layer_kwargs_from(layer, "midline_R"))
        notify("Midline L/R split added as new layers.")
        return None

    if tool_id == "seg_region_grow":
        from nvitk.segmentation.region_growing import (
            forbidden_from_label_mask,
            forbidden_other_labels,
            merge_forbidden,
            region_grow_binary_mask,
        )

        intensity_layer = _resolve_layer(viewer, str(params.get("reference_layer") or ""))
        ref = layer_to_image(intensity_layer)
        _, mask_img, mask_resampled = align_mask_to_reference_layer(
            layer, intensity_layer, proc_data, order=0
        )
        if mask_resampled:
            gui_log(
                f"Resampled mask '{layer.name}' onto intensity '{intensity_layer.name}' "
                f"grid {tuple(ref.data.shape)}."
            )
        mask = as_backend_array(mask_img.data).astype(bool).copy()
        intensity = as_backend_array(ref.data).astype(np.float64)
        seed_ids = list(params.get("selected_label_ids") or label_ids or [])
        if bool(params.get("seed_from_label")) and seed_ids:
            from nvitk.gui.tools.presets import label_centroid_voxel

            sz, sy, sx = label_centroid_voxel(mask, int(seed_ids[0]))
        else:
            sz = int(params.get("seed_z") or 0)
            sy = int(params.get("seed_y") or 0)
            sx = int(params.get("seed_x") or 0)
        mask[sz, sy, sx] = True
        thresh = float(params.get("threshold") or 0.0)
        mask_rad = int(
            params.get("mask_barrier_dilation_vox")
            or params.get("barrier_radius_vox")
            or 0
        )
        cl_rad = int(params.get("centerline_barrier_dilation_vox") or 0)
        forbidden = None
        exclude = [int(x) for x in seed_ids]

        def _layer_name(raw: str) -> str:
            """Normalize a layer-dropdown value, treating ``"(none)"`` and blank as unset."""
            name = str(raw or "").strip()
            return "" if name in ("", "(none)") else name

        bar_name = _layer_name(params.get("barrier_layer"))
        if bar_name:
            bar_layer = _resolve_layer(viewer, bar_name)
            _, bar_img, _ = align_mask_to_reference_layer(
                bar_layer, intensity_layer, order=0
            )
            bar_vol = as_backend_array(bar_img.data)
            if int(np.unique(bar_vol).size) > 2:
                forb = forbidden_other_labels(bar_vol, exclude, radius_vox=mask_rad)
            else:
                forb = forbidden_from_label_mask(
                    bar_vol, radius_vox=mask_rad, exclude_label_ids=exclude
                )
            forbidden = merge_forbidden(forbidden, forb)

        cl_bar_name = _layer_name(params.get("centerline_barrier_layer"))
        if cl_bar_name:
            cl_layer = _resolve_layer(viewer, cl_bar_name)
            _, cl_img, _ = align_mask_to_reference_layer(
                cl_layer, intensity_layer, order=0
            )
            cl_vol = as_backend_array(cl_img.data)
            if int(np.unique(cl_vol).size) > 2:
                cl_forb = forbidden_other_labels(cl_vol, exclude, radius_vox=cl_rad)
            else:
                cl_forb = forbidden_from_label_mask(
                    cl_vol, radius_vox=cl_rad, exclude_label_ids=exclude
                )
            forbidden = merge_forbidden(forbidden, cl_forb)

        if bool(params.get("barrier_other_labels")):
            _, label_img, _ = align_mask_to_reference_layer(
                layer, intensity_layer, data, order=0
            )
            label_vol = as_backend_array(label_img.data)
            if not exclude:
                growing = as_backend_array(mask).astype(bool)
                for lid in to_numpy(np.unique(label_vol)):
                    lid = int(lid)
                    if lid != 0 and np.any(label_vol[growing] == lid):
                        exclude.append(lid)
            if not exclude:
                raise ValueError(
                    "Barrier other labels: select label id(s) or seed a labeled region."
                )
            other_forb = forbidden_other_labels(label_vol, exclude, radius_vox=mask_rad)
            forbidden = merge_forbidden(forbidden, other_forb)
        region_grow_binary_mask(
            mask,
            intensity,
            intensity_frac=thresh,
            abs_floor=None,
            forbidden=forbidden,
            polarity="hyperintense",
        )
        return mask.astype(np.uint8)

    if tool_id == "seg_blood_flood":
        from nvitk.segmentation.blood_flood import blood_flood, blood_flood_from_scratch

        mode = str(params.get("blood_flood_mode") or "expand").strip().lower()
        sigmas_raw = str(params.get("frangi_sigmas") or "").strip()
        if sigmas_raw:
            frangi_sigmas = tuple(
                float(x) for x in sigmas_raw.replace(";", ",").split(",") if x.strip()
            )
        else:
            frangi_sigmas = None
        thin_pct = float(
            params.get("thin_vesselness_percentile")
            if params.get("thin_vesselness_percentile") is not None
            else 55.0
        )
        thin = None if thin_pct < 0 else thin_pct
        common_kw = {
            "frangi_sigmas": frangi_sigmas,
            "hyst_low_factor": float(params.get("hyst_low_factor") or 3.0),
            "hyst_high_factor": float(params.get("hyst_high_factor") or 0.5),
            "thicken_iter": int(params.get("thicken_iter") or 0),
            "thin_vesselness_percentile": thin,
            "connectivity": int(params.get("connectivity") or 3),
        }

        barrier_arr = None
        bar_name = _layer_param(params, "barrier_layer")

        if mode in ("from_scratch", "scratch", "de_novo", "segment"):
            # Active layer = intensity; optional mask_layer = ROI / brain mask.
            intensity = img
            roi_mask = None
            mask_name = _layer_param(params, "mask_layer")
            if mask_name:
                roi_layer = _resolve_layer(viewer, mask_name)
                _, roi_img, _ = align_mask_to_reference_layer(roi_layer, layer, order=0)
                roi_mask = to_numpy(roi_img.data)
            if bar_name:
                bar_layer = _resolve_layer(viewer, bar_name)
                _, bar_img, _ = align_mask_to_reference_layer(bar_layer, layer, order=0)
                barrier_arr = to_numpy(bar_img.data)
            with using(bk):
                result = blood_flood_from_scratch(
                    to_numpy(intensity.data),
                    mask=roi_mask,
                    barrier=barrier_arr,
                    min_cc_voxels=int(params.get("min_cc_voxels") or 5),
                    **common_kw,
                )
                gui_log(
                    f"Blood flood (from_scratch): vesselness={result.vesselness_mode}, "
                    f"tree_voxels={int(np.count_nonzero(as_backend_array(result.tree)))}, "
                    f"components={result.info.get('n_components')}, "
                    f"labeled={int(np.count_nonzero(as_backend_array(result.labels)))}"
                )
                return coerce_tool_output(result.labels)

        # expand: active = markers; reference_layer = intensity (required).
        # Keep distinct seed label ids (do not binarize) so watershed returns
        # a multilabel segmentation; non-selected labels act as hard barriers.
        intensity_name = _layer_param(params, "reference_layer")
        if not intensity_name:
            raise ValueError(
                "expand mode requires an intensity image layer "
                "(CD/TOF) in the reference layer dropdown."
            )
        intensity_layer = _resolve_layer(viewer, intensity_name)
        ref = layer_to_image(intensity_layer)

        from nvitk.gui.labels.visibility import label_source_data, unique_layer_labels

        # Markers on the backend, like the selected ids: np.isin / np.where under CuPy
        # reject a host array (the "Unsupported type <class 'numpy.ndarray'>" failure).
        src_markers = as_backend_array(label_source_data(layer))
        sel_ids = [int(x) for x in (label_ids or [])]
        if not sel_ids:
            sel_ids = unique_layer_labels(src_markers)
        if not sel_ids:
            raise ValueError("expand mode needs seed label(s) on the active layer.")
        sel_arr = as_backend_array(sel_ids).astype(src_markers.dtype)
        markers_ml = np.where(
            np.isin(src_markers, sel_arr), src_markers, 0
        ).astype(np.int32, copy=False)
        other_labels = (src_markers != 0) & ~np.isin(src_markers, sel_arr)

        _, markers_img, markers_resampled = align_mask_to_reference_layer(
            layer, intensity_layer, markers_ml, order=0
        )
        if markers_resampled:
            gui_log(
                f"Resampled markers '{layer.name}' onto intensity '{intensity_layer.name}' "
                f"grid {tuple(ref.data.shape)}."
            )
        markers_np = to_numpy(markers_img.data).astype(np.int32, copy=False)

        if bar_name:
            bar_layer = _resolve_layer(viewer, bar_name)
            _, bar_img, _ = align_mask_to_reference_layer(bar_layer, intensity_layer, order=0)
            barrier_arr = to_numpy(bar_img.data).astype(bool, copy=False)
        if np.any(other_labels):
            _, other_img, _ = align_mask_to_reference_layer(
                layer, intensity_layer, other_labels.astype(np.uint8), order=0
            )
            other_np = to_numpy(other_img.data).astype(bool, copy=False)
            barrier_arr = other_np if barrier_arr is None else (barrier_arr | other_np)

        with using(bk):
            result = blood_flood(
                to_numpy(ref.data),
                markers_np,
                barrier=barrier_arr,
                **common_kw,
            )
            out_labels = as_backend_array(result.labels)
            n_lab = int(np.unique(out_labels).size) - (1 if bool(np.any(out_labels == 0)) else 0)
            gui_log(
                f"Blood flood (expand): vesselness={result.vesselness_mode}, "
                f"seeds={sel_ids}, tree_voxels={int(np.count_nonzero(as_backend_array(result.tree)))}, "
                f"output_labels={n_lab}, labeled={int(np.count_nonzero(out_labels))}"
            )
            return coerce_tool_output(result.labels)

    if tool_id == "seg_mouse_brain":
        from nvitk.segmentation.mouse_brain import mouse_brain_segmentation

        mask_img = None
        ref_name = str(params.get("reference_layer") or "").strip()
        if ref_name and ref_name not in ("", "(none)"):
            mask_layer = _resolve_layer(viewer, ref_name)
            _, mask_img, _ = align_mask_to_reference_layer(mask_layer, layer, order=0)
        gui_log(
            "Mouse brain: running ANTsPyNet "
            f"(mode={params.get('mouse_brain_mode')!r}, "
            f"modality={params.get('mouse_modality')!r}, "
            f"parc={params.get('which_parcellation')!r}, "
            f"n4={bool(params.get('do_n4', True))})"
        )
        with using("numpy"):
            out = mouse_brain_segmentation(
                img,
                mode=str(params.get("mouse_brain_mode") or "extraction"),
                modality=str(params.get("mouse_modality") or "t2"),
                which_parcellation=str(params.get("which_parcellation") or "nick"),
                mask=mask_img,
                do_n4=bool(params.get("do_n4", True)),
                binarize=bool(params.get("binarize", True)),
                return_isotropic_output=bool(params.get("return_isotropic_output", False)),
                fix_spacing=bool(params.get("fix_spacing", True)),
                verbose=True,
            )
            gui_log(
                f"Mouse brain: finished → shape={getattr(out, 'shape', None)} "
                f"dtype={getattr(out, 'dtype', None)}"
            )
            return coerce_tool_output(out)

    if tool_id.startswith(("antsxnet_", "ants_")):
        from nvitk.gui.tools.ants_registry import ANTS_TOOL_IDS, run_ants_tool

        if tool_id in ANTS_TOOL_IDS:
            with using("numpy"):
                return run_ants_tool(tool_id, img, viewer, params)

    if tool_id == "seg_brain_extraction":
        from nvitk.segmentation.brain_extraction import brain_extraction

        modality = str(params.get("brain_modality") or "t1").lower()
        image2_name = str(params.get("image2_layer") or "").strip()
        ants_in: Any = img
        if image2_name and image2_name not in ("", "(none)"):
            layer2 = _resolve_layer(viewer, image2_name)
            img2 = layer_to_image(layer2)
            ants_in = [img, img2]
        with using("numpy"):
            out = brain_extraction(ants_in, modality=modality)
            return coerce_tool_output(out)

    if tool_id == "seg_mra_vessel":
        from nvitk.segmentation.mra_vessel import mra_vessel_segmentation

        mask_img = None
        mask_name = _layer_param(params, "mask_layer")
        if not mask_name:
            # Back-compat if an older panel still sends reference_layer.
            mask_name = _layer_param(params, "reference_layer")
        if mask_name:
            mask_layer = _resolve_layer(viewer, mask_name)
            _, mask_img, _ = align_mask_to_reference_layer(mask_layer, layer, order=0)
        with using("numpy"):
            out = mra_vessel_segmentation(
                img,
                mask=mask_img,
                prediction_batch_size=int(params.get("prediction_batch_size") or 2),
                patch_stride_length=int(params.get("patch_stride_length") or 32),
            )
            return coerce_tool_output(out)

    if tool_id == "seg_dkt":
        from nvitk.segmentation.dkt import desikan_killiany_tourville_labeling

        with using("numpy"):
            out = desikan_killiany_tourville_labeling(
                img,
                do_preprocessing=bool(params.get("dkt_preprocessing", True)),
                do_lobar_parcellation=bool(params.get("dkt_lobar", False)),
                do_denoising=bool(params.get("dkt_denoising", True)),
                version=int(params.get("dkt_version") or 0),
            )
            return coerce_tool_output(out)

    if tool_id == "seg_adjust_masks":
        from nvitk.segmentation.labels import adjust_masks

        ref_layer = _resolve_layer(viewer, str(params.get("reference_layer") or ""))
        mask2 = layer_to_image(ref_layer)
        m1, m2 = adjust_masks(img, mask2)
        viewer.add_image(coerce_tool_output(m1), **_layer_kwargs_from(layer, "adjusted"))
        viewer.add_image(coerce_tool_output(m2), **_layer_kwargs_from(ref_layer, "adjusted"))
        notify("Adjusted masks: overlapping slices kept on both layers.")
        return None

    if tool_id == "seg_totalsegmentator":
        return _run_totalsegmentator(img, viewer, layer, params)

    if tool_id == "seg_topbrain":
        return _run_topbrain(img, params)

    if tool_id == "seg_eicab":
        notify(
            "eICAB is cluster-oriented. Use: nvitk-eicab --help "
            "or run the NeuroVasQ / PESA-HEALTH pipeline stages with eICAB enabled."
        )
        return None

    if tool_id == "seg_eicab_postprocess":
        _run_eicab_postprocess(viewer, layer, params)
        return None

    if tool_id.startswith("reg_"):
        return _run_registration_tool(tool_id, viewer, layer, params)

    raise NotImplementedError(f"Tool '{tool_id}' is not implemented in the GUI runner.")


# registration


def _transform_list(params: dict[str, Any]) -> list[Path]:
    """The ``transform_paths`` field as existing files, in the order given."""
    raw = str(params.get("transform_paths") or "").strip()
    if not raw:
        raise ValueError("Set the transform path(s) (comma-separated).")
    paths = [Path(p.strip()) for p in raw.split(",") if p.strip()]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Transform not found: {path}")
    return paths


def _output_path(params: dict[str, Any], prefix: str) -> Path:
    """``out_path``, or a fresh temp file when it is left empty."""
    out_s = str(params.get("out_path") or "").strip()
    if out_s:
        return Path(out_s)
    return Path(tempfile.mkdtemp(prefix=f"nvitk_{prefix}_")) / "resampled.nii.gz"


def _output_dir(params: dict[str, Any], prefix: str) -> Path:
    """``output_dir``, or a fresh temp directory when it is left empty."""
    out = Path(str(params.get("output_dir") or "").strip() or tempfile.mkdtemp(prefix=f"nvitk_{prefix}_"))
    out.mkdir(parents=True, exist_ok=True)
    return out


def _optional_layer_nifti(viewer: Any, params: dict[str, Any], key: str, prefix: str) -> Path | None:
    """A layer picked in an optional dropdown, written to a temp NIfTI (``None`` if unset)."""
    name = _layer_param(params, key)
    if not name:
        return None
    return _export_layer_nifti(_resolve_layer(viewer, name), prefix=prefix)


def _add_volume_file(viewer: Any, path: Path, name: str, *, labels: bool = False) -> Any:
    """Open a registration output with nvitk's own reader and add it as a layer.

    Going through the reader, rather than borrowing the reference layer's placement,
    is what keeps a sagittal- or coronal-stored reference right: the file carries
    its own affine, and the reader shows it world-ordered like any opened file.
    """
    import numpy as numpy_host  # module ``np`` may be a CuPy proxy via ``setup(globals())``

    from nvitk.gui.io.napari_io import _prepare_layer_tuple
    from nvitk.io import imread

    img = imread(path, backend="numpy")
    img = img[0] if isinstance(img, list) else img
    data, meta, _ = _prepare_layer_tuple(img, Path(path))
    kwargs: dict[str, Any] = {"name": name, "metadata": meta["metadata"]}
    for key in ("affine", "scale", "axis_labels"):
        if key in meta:
            kwargs[key] = meta[key]
    if labels:
        labels_arr = numpy_host.rint(to_numpy(data)).astype(numpy_host.int32)
        return viewer.add_labels(labels_arr, opacity=0.7, **kwargs)
    return viewer.add_image(coerce_tool_output(data), **kwargs)


def _label_on_moving_grid(layer: Any, moving_path: Path, *, prefix: str) -> Path:
    """*layer* (a label map in the moving image's space) as a temp NIfTI on that image's grid.

    A registration transform is defined on the moving image's own grid (an FSL ``.mat``
    on its voxel grid), so a label map stored on another grid is first resampled onto
    it, nearest neighbour; one already on that grid is written unchanged.
    """
    import nibabel as nib
    import numpy as numpy_host  # module ``np`` may be a CuPy proxy via ``setup(globals())``

    from nvitk.io import imread, imsave
    from nvitk.transform.resampling import resample_to

    label_img = layer_to_image(layer)
    world = _napari_data_to_world(layer)
    if world is not None and world.shape == (4, 4):
        label_img.metadata["affine"] = world
    header = nib.load(str(moving_path))
    label_aff = label_img.affine
    same_grid = (
        tuple(int(v) for v in label_img.shape[:3]) == tuple(int(v) for v in header.shape[:3])
        and label_aff is not None
        and numpy_host.allclose(to_numpy(label_aff), header.affine, atol=1e-3)
    )
    if not same_grid:
        notify(
            f"“{layer.name}” is not on the moving image's grid: resampling it onto that grid "
            "(nearest neighbour) before warping."
        )
        moving = imread(moving_path, backend="numpy")
        moving = moving[0] if isinstance(moving, list) else moving
        with using("numpy"):
            label_img = resample_to(label_img, moving, order=0)
    path = Path(tempfile.mkdtemp(prefix=f"nvitk_{prefix}_")) / "volume.nii.gz"
    imsave(path, label_img)
    return path


def _also_warp(
    viewer: Any,
    params: dict[str, Any],
    ref_layer: Any,
    apply: Any,
    *,
    tag: str,
    moving_path: Path,
) -> list[str]:
    """Map the label layer (``reg_label_layer``) and every layer named in ``reg_also_warp``
    with *apply*; returns the new layer names.

    *apply(src_path, out_path, mode)* reslices one file into the reference space;
    *mode* is ``"nearest"`` for the label layer (nearest neighbour, on the moving
    image's grid *moving_path*), ``"label"`` for the masks in 'Also warp' (the
    tool's label interpolator) and ``"intensity"`` otherwise.
    """
    from nvitk.gui.labels.visibility import is_label_like_layer

    added: list[str] = []
    label_name = _layer_param(params, "reg_label_layer")
    if label_name:
        try:
            label_layer = _resolve_layer(viewer, label_name)
        except ValueError as exc:
            notify(str(exc), error=True)
        else:
            src = _label_on_moving_grid(label_layer, moving_path, prefix=f"{tag}_label")
            out = src.parent / "warped.nii.gz"
            apply(src, out, "nearest")
            new_name = f"{label_layer.name}_{tag}_warped"
            _add_volume_file(viewer, out, new_name, labels=True)
            added.append(new_name)

    raw = str(params.get("reg_also_warp") or "").strip()
    for name in [n.strip() for n in raw.split(",") if n.strip()]:
        if name == label_name:
            continue  # already warped as the label layer
        try:
            other = _resolve_layer(viewer, name)
        except ValueError as exc:
            notify(str(exc), error=True)
            continue
        is_label = type(other).__name__ == "Labels" or is_label_like_layer(other)
        src = _export_layer_nifti(other, prefix=f"{tag}_also")
        out = src.parent / "warped.nii.gz"
        apply(src, out, "label" if is_label else "intensity")
        new_name = f"{other.name}_{tag}_warped"
        _add_volume_file(viewer, out, new_name, labels=is_label)
        added.append(new_name)
    return added


#: ANTs interpolator per :func:`_also_warp` mode.
_ANTS_WARP_INTERPOLATORS: dict[str, str] = {
    "intensity": "linear",
    "label": "genericLabel",
    "nearest": "nearestNeighbor",
}


def _run_registration_tool(tool_id: str, viewer: Any, layer: Any, params: dict[str, Any]) -> None:
    """FLIRT / ANTsPy / FireANTs registration and transform application."""
    since = len(_TEMP_INPUT_DIRS)
    try:
        _run_registration(tool_id, viewer, layer, params)
    finally:
        _remove_temp_inputs(since)


def _run_registration(tool_id: str, viewer: Any, layer: Any, params: dict[str, Any]) -> None:
    """Body of :func:`_run_registration_tool` (the inputs it exports are removed afterwards)."""
    ref_layer = _resolve_layer(viewer, str(params.get("reference_layer") or ""))

    if tool_id == "reg_flirt_rigid":
        from nvitk.registration.fsl.flirt import flirt_apply_rigid, flirt_register_rigid

        moving_path = _ensure_nifti_path(layer, prefix="flirt_moving")
        fixed_path = _ensure_nifti_path(ref_layer, prefix="flirt_fixed")
        out_dir = _output_dir(params, "flirt_reg")
        dof = int(params.get("dof") or 6)
        cost = str(params.get("cost") or "corratio").strip() or "corratio"
        searchr = float(params.get("flirt_searchr") or 0.0)
        legacy_x = float(params.get("searchr_x") or 0.0)
        interp = str(params.get("flirt_interp") or "trilinear")
        notify(f"FLIRT ({dof} DOF, {cost}): moving→fixed, output {out_dir}")
        res = flirt_register_rigid(
            moving_path,
            fixed_path,
            out_dir,
            dof=dof,
            cost=cost,
            warped_name=str(params.get("warped_name") or "moving_warped.nii.gz").strip(),
            matrix_name=str(params.get("matrix_name") or "affine.mat").strip(),
            searchr=searchr if searchr > 0 else None,
            searchr_x=legacy_x if legacy_x > 0 else None,
            no_search=bool(params.get("flirt_no_search")),
            interp=interp,
            bins=int(params.get("flirt_bins") or 0) or None,
        )
        notify(f"FLIRT matrix: {res.matrix_path}")
        if res.warped_path is not None:
            _add_volume_file(viewer, res.warped_path, f"{layer.name}_flirt_warped")

        def _apply(src: Path, out: Path, mode: str) -> None:
            flirt_apply_rigid(
                src, fixed_path, res.matrix_path, out,
                interp=interp if mode == "intensity" else "nearestneighbour",
            )

        _also_warp(viewer, params, ref_layer, _apply, tag="flirt", moving_path=moving_path)
        return None

    if tool_id == "reg_flirt_apply":
        from nvitk.registration.fsl.flirt import flirt_apply_rigid

        mat_path = Path(str(params.get("mat_path") or "").strip())
        if not mat_path.is_file():
            raise ValueError("Set a valid FLIRT matrix path (.mat).")
        out_path = _output_path(params, "flirt_apply")
        in_path = _ensure_nifti_path(layer, prefix="flirt_in")
        ref_path = _ensure_nifti_path(ref_layer, prefix="flirt_ref")
        interp = str(params.get("interp") or "trilinear").strip() or "trilinear"
        notify(f"FLIRT apply ({interp}): {in_path.name} → {out_path}")
        written = flirt_apply_rigid(in_path, ref_path, mat_path, out_path, interp=interp)
        _add_volume_file(viewer, written, f"{layer.name}_flirt_applied", labels=interp == "nearestneighbour" and type(layer).__name__ == "Labels")
        return None

    if tool_id == "reg_ants_register":
        from nvitk.registration.ants import ants_apply, ants_register

        moving_path = _ensure_nifti_path(layer, prefix="ants_moving")
        fixed_path = _ensure_nifti_path(ref_layer, prefix="ants_fixed")
        out_dir = _output_dir(params, "ants_reg")
        tot = str(params.get("type_of_transform") or "SyN").strip() or "SyN"
        seed = int(params.get("ants_random_seed") or 0)
        options = {
            "aff_metric": params.get("ants_aff_metric") or None,
            "syn_metric": params.get("ants_syn_metric") or None,
            "aff_iterations": params.get("ants_aff_iterations") or None,
            "reg_iterations": params.get("ants_reg_iterations") or None,
            "aff_sampling": params.get("ants_aff_sampling") or None,
            "syn_sampling": params.get("ants_syn_sampling") or None,
            "grad_step": params.get("ants_grad_step") or None,
            "flow_sigma": params.get("ants_flow_sigma"),
            "total_sigma": params.get("ants_total_sigma"),
            "random_seed": seed if seed > 0 else None,
        }
        notify(f"ANTsPy register ({tot}): moving→fixed, output {out_dir}")
        res = ants_register(
            fixed_path=fixed_path,
            moving_path=moving_path,
            out_dir=out_dir,
            type_of_transform=tot,
            write_composite_transform=bool(params.get("write_composite_transform")),
            verbose=bool(params.get("verbose")),
            initial_transform=str(params.get("ants_initial_transform") or "").strip() or None,
            fixed_mask_path=_optional_layer_nifti(viewer, params, "ants_fixed_mask", "ants_fmask"),
            moving_mask_path=_optional_layer_nifti(viewer, params, "ants_moving_mask", "ants_mmask"),
            **options,
        )
        _add_volume_file(viewer, res.warped_moving_path, f"{layer.name}_ants_warped")
        fwd = ", ".join(str(p) for p in res.fwd_transforms)
        notify(f"ANTs ({tot}) done. Forward transforms: {fwd}")
        gui_log(f"ANTs inverse transforms: {', '.join(str(p) for p in res.inv_transforms)}")

        def _apply(src: Path, out: Path, mode: str) -> None:
            ants_apply(
                fixed_path=fixed_path,
                moving_path=src,
                out_path=out,
                transforms=list(res.fwd_transforms),
                interpolator=_ANTS_WARP_INTERPOLATORS[mode],
            )

        _also_warp(viewer, params, ref_layer, _apply, tag="ants", moving_path=moving_path)
        return None

    if tool_id == "reg_ants_apply":
        from nvitk.registration.ants import ants_apply

        fixed_path = _ensure_nifti_path(ref_layer, prefix="ants_fixed")
        moving_path = _ensure_nifti_path(layer, prefix="ants_moving")
        transform_paths = _transform_list(params)
        flags_raw = str(params.get("ants_invert") or "").strip()
        invert = None
        if flags_raw:
            invert = [v.strip().lower() in ("1", "true", "yes", "y") for v in flags_raw.split(",")]
            if len(invert) != len(transform_paths):
                raise ValueError(
                    f"Give one invert flag per transform ({len(transform_paths)} transforms, "
                    f"{len(invert)} flags)."
                )
        out_path = _output_path(params, "ants_apply")
        interpolator = str(params.get("interpolator") or "linear").strip() or "linear"
        notify(f"ANTs apply ({interpolator}): {moving_path.name} → {out_path}")
        ants_apply(
            fixed_path=fixed_path,
            moving_path=moving_path,
            out_path=out_path,
            transforms=transform_paths,
            interpolator=interpolator,
            whichtoinvert=invert,
            verbose=bool(params.get("verbose")),
        )
        _add_volume_file(
            viewer, out_path, f"{layer.name}_ants_applied",
            labels=interpolator in ("genericLabel", "nearestNeighbor", "multiLabel"),
        )
        return None

    if tool_id == "reg_fireants_register":
        from nvitk.registration.fireants import fireants_apply, fireants_register

        moving_path = _ensure_nifti_path(layer, prefix="fireants_moving")
        fixed_path = _ensure_nifti_path(ref_layer, prefix="fireants_fixed")
        out_dir = _output_dir(params, "fireants_reg")
        transform = str(params.get("fireants_transform") or "rigid+affine+syn")
        device = str(params.get("device") or "cuda:0").strip() or "cuda:0"
        lr = float(params.get("fireants_lr") or 0.0)
        notify(f"FireANTs ({transform}) on {device}: moving→fixed, output {out_dir}")
        res = fireants_register(
            fixed_path=fixed_path,
            moving_path=moving_path,
            out_dir=out_dir,
            transform=transform,
            loss=str(params.get("fireants_loss") or "cc"),
            scales=str(params.get("fireants_scales") or "4,2,1"),
            iterations=str(params.get("fireants_iterations") or "200,100,50"),
            deformable_iterations=str(params.get("fireants_def_iterations") or "").strip() or None,
            learning_rate=lr if lr > 0 else None,
            cc_kernel_size=int(params.get("fireants_cc_kernel") or 5),
            smooth_warp_sigma=float(params.get("fireants_smooth_warp") if params.get("fireants_smooth_warp") is not None else 0.5),
            smooth_grad_sigma=float(params.get("fireants_smooth_grad") if params.get("fireants_smooth_grad") is not None else 1.0),
            device=device,
            verbose=bool(params.get("verbose")),
        )
        _add_volume_file(viewer, res.warped_moving_path, f"{layer.name}_fireants_warped")
        notify(
            f"FireANTs {'+'.join(res.stages)} done. Transforms: "
            + ", ".join(str(p) for p in res.transforms)
        )

        def _apply(src: Path, out: Path, mode: str) -> None:
            fireants_apply(
                fixed_path=fixed_path,
                moving_path=src,
                out_path=out,
                transforms=list(res.transforms),
                interpolator=_ANTS_WARP_INTERPOLATORS[mode],
            )

        _also_warp(viewer, params, ref_layer, _apply, tag="fireants", moving_path=moving_path)
        return None

    if tool_id == "reg_fireants_apply":
        from nvitk.registration.fireants import fireants_apply

        fixed_path = _ensure_nifti_path(ref_layer, prefix="fireants_fixed")
        moving_path = _ensure_nifti_path(layer, prefix="fireants_moving")
        transform_paths = _transform_list(params)
        out_path = _output_path(params, "fireants_apply")
        interpolator = str(params.get("interpolator") or "linear").strip() or "linear"
        notify(f"FireANTs apply ({interpolator}): {moving_path.name} → {out_path}")
        written = fireants_apply(
            fixed_path=fixed_path,
            moving_path=moving_path,
            out_path=out_path,
            transforms=transform_paths,
            interpolator=interpolator,
        )
        _add_volume_file(
            viewer, written, f"{layer.name}_fireants_applied",
            labels=interpolator in ("genericLabel", "nearestNeighbor", "multiLabel"),
        )
        return None

    raise NotImplementedError(f"Registration tool '{tool_id}' is not implemented.")


def _image_to_mock_layer(img: Image, name: str) -> Any:
    """Minimal Napari-like layer for headless :func:`run_gui_tool`."""
    from types import SimpleNamespace

    data = to_numpy(img.data)
    meta = dict(img.metadata or {})
    scale = meta.get("spacing")
    if scale is not None:
        scale = tuple(float(x) for x in scale[: max(3, data.ndim)])
    else:
        scale = tuple(1.0 for _ in range(min(3, data.ndim)))
    aff = meta.get("affine")
    return SimpleNamespace(
        name=name,
        data=data,
        metadata=meta,
        scale=scale,
        affine=aff,
    )


def _build_headless_viewer(primary_layer: Any, aux_layers: list[Any]) -> Any:
    """Build a minimal object mimicking a Napari viewer's ``.layers`` API (iteration + active-layer
    selection), for running GUI tools outside Napari on a cluster worker."""
    from types import SimpleNamespace

    layers_list = [primary_layer, *aux_layers]

    class _Layers:
        """Minimal stand-in for Napari's ``LayerList``: iterable with an active-selection namespace."""

        def __init__(self, items: list[Any]) -> None:
            """Store *items* and select the first one (if any) as active."""
            self._items = items
            self.selection = SimpleNamespace(active=items[0] if items else None)

        def __iter__(self):
            """Iterate over the mock layers."""
            return iter(self._items)

    return SimpleNamespace(layers=_Layers(layers_list))


def run_gui_tool_headless(
    tool_id: str,
    *,
    primary: Image,
    aux: dict[str, Image],
    target_mode: str,
    label_ids: list[int] | None,
    params = None,
) -> np.ndarray | None:
    """Run a layer tool without Napari (cluster worker entry point)."""
    primary_name = str(getattr(primary, "name", None) or "input")
    primary_layer = _image_to_mock_layer(primary, primary_name)
    aux_layers = [_image_to_mock_layer(img, name) for name, img in (aux or {}).items()]
    viewer = _build_headless_viewer(primary_layer, aux_layers)
    with using("numpy"):
        result = run_gui_tool(
            tool_id,
            primary_layer,
            viewer,
            target_mode=target_mode,
            label_ids=label_ids,
            params=dict(params or {}),
        )
    if result is None:
        return None
    return to_numpy(result)


def _layer_spacing(layer: Any) -> tuple[float, float, float]:
    """*layer*'s (x, y, z) voxel spacing, or ``(1.0, 1.0, 1.0)`` if unavailable."""
    from nvitk.gui.core.spatial import layer_spacing

    sp = layer_spacing(layer)
    if sp is not None and len(sp) >= 3:
        return (float(sp[0]), float(sp[1]), float(sp[2]))
    return (1.0, 1.0, 1.0)


def _skeleton_method(params: dict[str, Any]) -> str:
    """The tool's skeletonization method (``vmtk`` / ``native`` / ``raycast``; GUI default VMTK)."""
    from nvitk.morphology.skeleton_methods import DEFAULT_GUI_METHOD, normalize_skeleton_method

    return normalize_skeleton_method(params.get("skeleton_method"), default=DEFAULT_GUI_METHOD)


def _phase_arrays_from_layers_or_disk(
    viewer: Any,
    params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Load AP/RL/FH phase volumes and voxel spacing, from the three named layers if all are set, else
    by discovering and reading them from ``nifti_root/subject``; raises ``ValueError`` if neither
    source is fully specified."""
    ap_name = str(params.get("ap_layer") or "").strip()
    rl_name = str(params.get("rl_layer") or "").strip()
    fh_name = str(params.get("fh_layer") or "").strip()
    if ap_name and rl_name and fh_name:
        from nvitk.gui.core.spatial import layer_source_order

        # In the file's axis order (time last), which velocity_mm_s_from_phases
        # expects: a 3D+t layer is shown time-first, its .data is TXYZ.
        def _phase(name: str):
            layer_ = _resolve_layer(viewer, name)
            return as_backend_array(layer_source_order(layer_)).astype(np.float64)

        ap, rl, fh = _phase(ap_name), _phase(rl_name), _phase(fh_name)
        return ap, rl, fh, _layer_spacing(_resolve_layer(viewer, ap_name))

    subject = str(params.get("subject") or "").strip()
    nifti_root = str(params.get("nifti_root") or "").strip()
    if not subject or not nifti_root:
        raise ValueError("Provide AP/RL/FH layers or subject + nifti_root.")
    from nvitk.io.conversors.phase2volume import discover_phase_inputs
    from nvitk.io.imageio import imread

    root = Path(nifti_root)
    inputs = discover_phase_inputs(root / subject)
    ap_img = imread(inputs.ap_phase_path)
    rl_img = imread(inputs.rl_phase_path)
    fh_img = imread(inputs.fh_phase_path)
    ap = as_backend_array(ap_img.data).astype(np.float64)
    rl = as_backend_array(rl_img.data).astype(np.float64)
    fh = as_backend_array(fh_img.data).astype(np.float64)
    sp = ap_img.spacing
    if sp is not None and len(sp) >= 3:
        voxel_spacing = (float(sp[0]), float(sp[1]), float(sp[2]))
    else:
        voxel_spacing = (1.0, 1.0, 1.0)
    return ap, rl, fh, voxel_spacing


def _load_contrast_volumes(nifti_root: Path, subject: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load *subject*'s 4D-flow contrast volumes from disk: ``(magnitude, complex_difference,
    velocity_magnitude)``, falling back to derived values (CD as magnitude, ``abs(CD)`` as velocity)
    when the dedicated Angiography/VelocityMagnitude files aren't present."""
    from nvitk.io.imageio import imread

    sub = nifti_root / subject / "4DFlow"
    cd_p = sub / "ComplexDifference_3D.nii.gz"
    if not cd_p.is_file():
        cd_p = sub / "ComplexDifference_3D.nii"
    cd = as_backend_array(imread(cd_p).data).astype(np.float64)
    mag = cd
    angio = sub / "Angiography_3D.nii.gz"
    if angio.is_file():
        mag = as_backend_array(imread(angio).data).astype(np.float64)
    vel = np.abs(cd)
    vmag = sub / "VelocityMagnitude_3D.nii.gz"
    if vmag.is_file():
        vel = as_backend_array(imread(vmag).data).astype(np.float64)
    return mag, cd, vel


def _run_mask_binary_op(
    viewer: Any,
    layer: Any,
    mask_data: Any,
    params: dict[str, Any],
    op_name: str,
) -> np.ndarray:
    """Apply a binary mask op (``and``/``or``/``subtract``/etc., named by *op_name*) between *layer*'s
    label-derived mask and *mask_data*'s mask (both converted from label ids if needed)."""
    from nvitk.segmentation import mask_ops

    def _as_bool_mask_from_labels(data: np.ndarray, ids: list[int] | None) -> np.ndarray:
        """Coerce label/mask *data* to a boolean array, restricted to *ids* if given (else non-zero)."""
        arr = as_backend_array(data)
        if not ids:
            return (arr != 0)
        return np.isin(arr, _label_ids_array(ids))

    ref_name = str(params.get("reference_layer") or "").strip()
    if not ref_name:
        raise ValueError("Select the second mask layer (reference).")
    ref_layer = _resolve_layer(viewer, ref_name)

    # A: active layer selected labels (preferred) or fallback to precomputed mask_data.
    a_ids = list(params.get("selected_label_ids") or [])
    if not a_ids:
        # label_ids already passed in by run_gui_tool via prepare_layer_data; keep compatibility.
        a_img = layer_to_image(layer, mask_data)
    else:
        a_img_raw = layer_to_image(layer)
        a_mask = _as_bool_mask_from_labels(to_numpy(a_img_raw.data), a_ids).astype(np.uint8)
        a_img = a_img_raw.with_data(as_backend_array(a_mask))

    # B: reference layer label selection (optional).
    ref_ids = parse_label_ids(str(params.get("reference_label_ids") or ""))
    b_mask_data = to_numpy(layer_to_image(ref_layer).data)
    b_mask = _as_bool_mask_from_labels(b_mask_data, ref_ids).astype(np.uint8)
    b_img_raw = layer_to_image(ref_layer).with_data(as_backend_array(b_mask))

    _, b_img, resampled = align_mask_to_reference_layer(ref_layer, layer, b_img_raw.data, order=0)
    if resampled:
        gui_log(f"Resampled '{ref_layer.name}' onto active layer grid.")
    fn = getattr(mask_ops, op_name)
    out = fn(a_img, b_img)
    data = out.data if hasattr(out, "data") else out
    return coerce_tool_output(data)


def _run_seg_pet_ureter(viewer: Any, layer: Any, params: dict[str, Any]) -> np.ndarray:
    """Run MCP-path PET ureter segmentation from the PET/organ/body layers named in *params*, using
    the kidney/bladder label ids to seed the search."""
    from nvitk.measure.suv import suv_image
    from nvitk.segmentation.labels import get_label
    from nvitk.segmentation.pet.ureter_segmentation import segment_ureter

    pet_name = str(params.get("reference_layer") or "").strip()
    if not pet_name:
        raise ValueError("Select PET image layer.")
    pet_layer = _resolve_layer(viewer, pet_name)
    pet_img = layer_to_image(pet_layer)

    organ_name = str(params.get("organ_layer") or "").strip()
    organ_layer = _resolve_layer(viewer, organ_name) if organ_name else layer

    body_name = str(params.get("body_layer") or "").strip()
    if not body_name:
        raise ValueError("Select body mask layer.")
    body_layer = _resolve_layer(viewer, body_name)

    _, organ_img, _ = align_mask_to_reference_layer(organ_layer, pet_layer, order=0)
    _, body_img, _ = align_mask_to_reference_layer(body_layer, pet_layer, order=0)

    kr_id = int(params.get("kidney_r_id") or 2)
    kl_id = int(params.get("kidney_l_id") or 3)
    bl_id = int(params.get("bladder_id") or 21)

    kidney_r = get_label(organ_img, kr_id, missing="empty")
    kidney_l = get_label(organ_img, kl_id, missing="empty")
    bladder = get_label(organ_img, bl_id, missing="empty")

    suv = suv_image(
        pet_img,
        kind=str(params.get("suv_kind") or "bw"),
        philips=bool(params.get("philips_factor", True)),
        revert_scaling=bool(params.get("revert_scaling", False)),
    )
    notify("Running PET ureter segmentation (MCP paths)…")
    mask_ureter, _paths, _paths_sp = segment_ureter(
        suv,
        kidney_r,
        kidney_l,
        bladder,
        body_img,
        radius_mm=float(params.get("radius_mm") or 6.0),
        w_pet=float(params.get("w_pet") or 5.0),
    )
    notify("Ureter segmentation finished.")
    return coerce_tool_output(mask_ureter.data)


def _run_centerline_detect_junctions(
    viewer: Any,
    layer: Any,
    label_ids: list[int] | None,
    params: dict[str, Any],
) -> None:
    """Detect skeleton junctions in *layer*'s centerline mask and add them as a Points overlay,
    notifying with the count found."""
    from nvitk.gui.viz.centerline import (
        JUNCTION_POINTS_LAYER,
        add_junction_points_layer,
        detect_junctions_from_layer,
    )

    lid = label_ids[0] if label_ids else None
    junctions = detect_junctions_from_layer(
        layer,
        label_id=lid,
        min_degree=int(params.get("min_junction_degree") or 3),
        reskeletonize=bool(params.get("reskeletonize", False)),
        method=_skeleton_method(params),
        spacing=_layer_spacing(layer),
    )
    add_junction_points_layer(
        viewer,
        junctions,
        reference_layer=layer,
        source_layer_name=str(getattr(layer, "name", "")),
        min_degree=int(params.get("min_junction_degree") or 3),
    )
    if junctions.shape[0] == 0:
        notify("No skeleton junctions found (try lowering min degree).", error=True)
        return
    notify(f"Marked {junctions.shape[0]} junction(s) on '{JUNCTION_POINTS_LAYER}'.")




def _polyline_centerline_on(viewer: Any, params: dict[str, Any], grid_layer: Any, *,
                            label_volume: Any = None) -> Any:
    """The centerline image, on *grid_layer*'s grid, of the polyline layer picked as
    ``centerline_layer`` (:func:`~nvitk.gui.viz.centerline_centering.is_polyline_layer`); ``None``
    when none is picked or it is a centerline image (the caller aligns that one)."""
    from nvitk.gui.viz.centerline_centering import is_polyline_layer, polylines_to_centerline_image

    name = _layer_param(params, "centerline_layer")
    if not name or not is_polyline_layer(_resolve_layer(viewer, name)):
        return None
    image, _counts = polylines_to_centerline_image(grid_layer, _resolve_layer(viewer, name), label_volume=label_volume)
    return image


def _run_polyline_to_centerline(viewer: Any, layer: Any, params: dict[str, Any]) -> None:
    """Draw a polyline layer back into a centerline (Labels) image on the active layer's grid."""
    from nvitk.gui.core.spatial import layer_spatial_kwargs

    src_name = _layer_param(params, "polyline_layer")
    if not src_name:
        raise ValueError("Pick the polyline layer (Shapes paths, mesh-panel polylines or ordered Points).")
    src = _resolve_layer(viewer, src_name)
    if src is layer:
        raise ValueError("Make the image or label map whose grid the centerline goes on the active layer.")
    from nvitk.gui.viz.centerline_centering import polylines_to_centerline_image

    image, counts = polylines_to_centerline_image(layer, src, label_id=int(params.get("label_id") or 0))
    if not image.any():
        raise ValueError(f"The polylines of '{src.name}' fall outside '{layer.name}'.")
    out = viewer.add_labels(image, name=f"{src.name} centerline", **layer_spatial_kwargs(layer))
    try:  # keep the source's label names when the grid layer has them
        from nvitk.gui.labels.catalog import LABEL_NAMES_KEY

        names = (getattr(layer, "metadata", {}) or {}).get(LABEL_NAMES_KEY)
        if names:
            out.metadata = {**dict(out.metadata or {}), LABEL_NAMES_KEY: dict(names)}
    except Exception:  # noqa: BLE001 (names are cosmetic)
        pass
    notify(f"Centerline image of {sum(counts.values())} path(s) on '{layer.name}': "
           + ", ".join(f"label {k}: {v}" for k, v in sorted(counts.items())))


def _run_centerline_to_polyline(
    viewer: Any,
    layer: Any,
    label_ids: list[int] | None,
    params: dict[str, Any],
) -> None:
    """Extract polyline (main + branch) representations from *layer*'s 3D centerline mask for the
    given/all label ids and add them as a Shapes overlay, notifying with a summary count."""
    from nvitk.gui.viz.centerline import (
        DEFAULT_POLYLINE_LAYER,
        add_centerline_polylines_shapes,
        centerline_mask_to_polylines,
    )

    arr = to_numpy(layer.data)
    if arr.ndim != 3:
        raise ValueError("To polyline expects a 3D centerline mask layer.")
    if not bool((arr > 0).any()):
        raise ValueError("Centerline layer has no foreground voxels.")

    labs = [int(x) for x in (label_ids or []) if int(x) != 0]
    if not labs:
        labs = sorted(int(v) for v in to_numpy(np.unique(as_backend_array(arr))) if int(v) != 0)
    if not labs:
        raise ValueError("No non-zero labels in the centerline mask.")

    raw_min = params.get("min_branch_points", 0)
    try:
        min_bp = int(raw_min) if raw_min is not None else 0
    except (TypeError, ValueError):
        min_bp = 0
    # 0 / negative -> keep all edges (None semantics).
    min_branch_points = None if min_bp <= 0 else min_bp

    from nvitk.gui.viz.centerline import mask_is_thin

    mode = str(params.get("skeletonize_mode") or "auto").strip().lower()
    thin = mask_is_thin(arr)
    if mode == "always":
        reskel = True
    elif mode == "never":
        reskel = False
    else:
        # The graph builder wants a 1-voxel skeleton. Handing it a thicker mask
        # makes every voxel look like a junction and the paths come back
        # fragmented, so thin it unless it already is thin.
        reskel = not thin

    smooth_window = int(params.get("smooth_window") or 5)
    polylines = centerline_mask_to_polylines(
        arr,
        labels=labs,
        min_branch_points=min_branch_points,
        reskeletonize=reskel,
        smooth=smooth_window > 1,
        smooth_window=smooth_window,
        prune_spur_points=int(params.get("prune_spur_points") or 0),
        bridge_max_gap=int(params.get("bridge_max_gap") or 0),
        method=_skeleton_method(params),
        spacing=_layer_spacing(layer),
    )
    if not polylines:
        hint = (
            " The mask is thicker than one voxel — set “Skeletonize input” to "
            "“always”."
            if not thin and not reskel
            else " Try raising “Bridge gaps” or lowering “Min branch points”."
        )
        notify(f"No centerline polylines extracted (empty or too short).{hint}", error=True)
        return

    src = str(getattr(layer, "name", "centerline") or "centerline")
    layer_name = f"{src} polylines"
    shapes = add_centerline_polylines_shapes(
        viewer,
        polylines,
        reference_layer=layer,
        layer_name=layer_name or DEFAULT_POLYLINE_LAYER,
        edge_width=float(params.get("edge_width") or 0.35),
    )
    n_labels = len({int(p["label"]) for p in polylines})
    n_main = sum(1 for p in polylines if p.get("role") == "main")
    n_branch = len(polylines) - n_main
    thinned = " (input thinned first)" if reskel else ""
    notify(
        f"To polyline: {len(polylines)} path(s) from {n_labels} label(s) "
        f"({n_main} main, {n_branch} branch){thinned} → "
        f"'{getattr(shapes, 'name', layer_name)}'."
    )


def _resolve_centerline_mask_layer(viewer: Any) -> Any:
    """3D centerline mask recorded when junctions were detected."""
    from nvitk.gui.viz.centerline import JUNCTION_META_KEY, JUNCTION_POINTS_LAYER

    for lyr in viewer.layers:
        if lyr.name != JUNCTION_POINTS_LAYER:
            continue
        meta = getattr(lyr, "metadata", None) or {}
        jmeta = meta.get(JUNCTION_META_KEY) if isinstance(meta, dict) else None
        if isinstance(jmeta, dict):
            src_name = str(jmeta.get("source_layer") or "").strip()
            if src_name:
                for ref in viewer.layers:
                    if ref.name == src_name:
                        return ref
    raise ValueError(
        f"No '{JUNCTION_POINTS_LAYER}' layer with source metadata. "
        "Run Detect skeleton junctions on the centerline mask first."
    )


def _run_centerline_cut_junctions(
    viewer: Any,
    layer: Any,
    label_ids: list[int] | None,
    params: dict[str, Any],
) -> np.ndarray:
    """Split the selected label at previously detected skeleton junctions, returning the updated
    label volume with new label ids for each severed branch."""
    from nvitk.gui.viz.centerline import (
        centerline_polyline_for_label,
        read_junction_coords,
        split_label_at_junctions,
    )

    arr = to_numpy(layer.data)
    if arr.ndim != 3:
        raise ValueError("Junction cut requires a 3D labels/image layer.")

    if not label_ids:
        raise ValueError("Select one label id to split at junctions.")
    src_lid = int(label_ids[0])
    junctions = read_junction_coords(viewer)
    centerline_layer = _resolve_centerline_mask_layer(viewer)
    poly = centerline_polyline_for_label(
        centerline_layer,
        src_lid,
        reskeletonize=bool(params.get("reskeletonize", False)),
        method=_skeleton_method(params),
        spacing=_layer_spacing(centerline_layer),
    )
    start_raw = int(params.get("new_label_start") or 0)
    new_start = None if start_raw <= 0 else start_raw
    vol, new_ids = split_label_at_junctions(
        arr,
        src_lid,
        poly,
        junctions,
        new_label_start=new_start,
    )
    notify(
        f"Split label {src_lid} at {junctions.shape[0]} junction(s) → new labels {new_ids}."
    )
    return vol


def _run_neurovasq_locs(viewer: Any, layer: Any, params: dict[str, Any]) -> None:
    """Load LOC points into the viewer, either from an existing CSV or by first running NeuroVasQ stage-5
    LOC generation as a subprocess and loading its output."""
    from nvitk.gui.viz.loc_points import add_locs_layer, load_locs_csv
    from nvitk.pipes.neurovasq import config as qcfg

    mode = str(params.get("loc_mode") or "load_csv").strip()
    if mode == "generate":
        subject = str(params.get("subject") or "").strip()
        nifti_root = str(params.get("nifti_root") or "").strip()
        output_root = str(params.get("output_root") or "").strip()
        if not subject or not nifti_root or not output_root:
            raise ValueError("Generate mode requires subject, nifti_root, and output_root.")
        argv = [
            sys.executable,
            "-m",
            "nvitk.pipes.neurovasq.stage5_loc_generation",
            "--subject",
            subject,
            "--nifti-root",
            nifti_root,
            "--output-root",
            output_root,
            "--loc-arterial-strategy",
            str(params.get("loc_arterial_strategy") or "neurovasq"),
            "--cross-section-radius-vox",
            str(float(params.get("cross_section_radius_vox") or 10.0)),
        ]
        notify(f"Running stage5 LOC generation: {' '.join(argv)}")
        code = run_subprocess_logged(argv)
        if code != 0:
            notify(f"Stage5 failed (code {code})", error=True)
            return
        csv_path = (
            Path(output_root) / subject / qcfg.QVT_SUBDIR / qcfg.STAGE5_LOC_DIR / "locs.csv"
        )
    else:
        csv_path = Path(str(params.get("locs_csv") or "").strip())
    rows = load_locs_csv(csv_path)
    ref = layer
    add_locs_layer(viewer, rows, reference_layer=ref)
    notify(
        f"Loaded {len(rows)} LOCs from {csv_path} "
        "(adjust size/symbol/color in the LOCs layer panel)."
    )


def _run_neurovasq_stage(tool_id: str, params: dict[str, Any]) -> None:
    """Run a single NeuroVasQ pipeline stage (identified by *tool_id*) as a subprocess, notifying on
    success/failure."""
    from nvitk.gui.pipeline.neurovasq_stages import build_neurovasq_stage_argv

    argv = build_neurovasq_stage_argv(tool_id, params)
    notify(f"Running: {' '.join(argv)}")
    code = run_subprocess_logged(argv)
    if code == 0:
        notify(f"Stage finished: {tool_id}")
    else:
        notify(f"Stage failed (exit {code}): {tool_id}", error=True)


def _run_measure_centerline_arc_length(
    viewer: Any,
    layer: Any,
    label_ids: list[int] | None,
    params: dict[str, Any],
) -> None:
    """Compute and notify per-branch/per-label centerline arc lengths (voxel and mm units) for *layer*'s
    3D centerline mask, either for the selected labels or every connected-component branch (label 0)."""
    from nvitk.gui.viz.centerline import centerline_polyline_for_label
    from nvitk.morphology.polyline_graph import extract_polylines_from_centerline
    from nvitk.pipes.neurovasq.util.loc.loc_selection import polyline_cumulative_arc_length

    arr = to_numpy(layer.data)
    if arr.ndim != 3:
        raise ValueError("Centerline arc length requires a 3D layer.")

    scale = getattr(layer, "scale", None)
    if scale is not None and len(scale) >= 3:
        sx, sy, sz = float(scale[2]), float(scale[1]), float(scale[0])
    else:
        sx = sy = sz = 1.0

    reskel = bool(params.get("reskeletonize", False))
    method, spacing = _skeleton_method(params), _layer_spacing(layer)
    lid_raw = int(params.get("label_id") or 0)
    targets = [int(x) for x in (label_ids or [])]
    if lid_raw > 0:
        targets = [lid_raw]
    elif not targets:
        targets = [0]

    rows: dict[str, dict[str, float]] = {}
    if targets == [0]:
        polys = extract_polylines_from_centerline(
            arr,
            mode="junction_split",
            reskeletonize=reskel,
            per_connected_component=True,
            method=method,
            spacing=spacing,
        )
        for i, poly in enumerate(polys):
            cum = polyline_cumulative_arc_length(poly)
            vox_len = float(cum[-1]) if cum.size else 0.0
            seg = np.diff(poly.astype(np.float64), axis=0)
            mm_len = float(
                np.sum(np.linalg.norm(seg * np.array([sx, sy, sz], dtype=np.float64), axis=1))
            ) if seg.shape[0] else 0.0
            rows[f"branch[{i}]"] = {
                "voxels": round(vox_len, 6),
                "mm": round(mm_len, 6),
                "points": int(poly.shape[0]),
            }
    else:
        for lid in targets:
            try:
                poly = centerline_polyline_for_label(
                    layer, lid, reskeletonize=reskel, method=method, spacing=spacing
                )
            except ValueError:
                polys = extract_polylines_from_centerline(
                    arr,
                    label_id=lid,
                    mode="junction_split",
                    reskeletonize=reskel,
                    method=method,
                    spacing=spacing,
                )
                if not polys:
                    rows[_label_display(viewer, layer, lid)] = {
                        "voxels": 0.0, "mm": 0.0, "points": 0,
                    }
                    continue
                poly = max(polys, key=lambda p: p.shape[0])
            cum = polyline_cumulative_arc_length(poly)
            vox_len = float(cum[-1]) if cum.size else 0.0
            seg = np.diff(poly.astype(np.float64), axis=0)
            mm_len = float(
                np.sum(np.linalg.norm(seg * np.array([sx, sy, sz], dtype=np.float64), axis=1))
            ) if seg.shape[0] else 0.0
            rows[_label_display(viewer, layer, lid)] = {
                "voxels": round(vox_len, 6),
                "mm": round(mm_len, 6),
                "points": int(poly.shape[0]),
            }

    arc_labels = {} if targets == [0] else {_label_display(viewer, layer, lid): int(lid) for lid in targets}
    _notify_results(
        viewer,
        _tool_label("measure_centerline_arc_length"),
        rows,
        subtitle=getattr(layer, "name", ""),
        row_header="Branch" if targets == [0] else "Label",
        label_layer=layer,
        row_labels={k: v for k, v in arc_labels.items() if k in rows},
    )


def _run_measure_loc_hemodynamics(viewer: Any, layer: Any, params: dict[str, Any]) -> None:
    """Compute per-LOC hemodynamic indices (PI/RI/flow) from AP/RL/FH phase volumes and a LOC CSV,
    writing ``loc_measurements.csv`` next to the input and notifying with a summary."""
    from nvitk.gui.viz.loc_points import load_locs_csv
    from nvitk.measure.hemodynamics import velocity_mm_s_from_phases
    from nvitk.pipes.neurovasq import config as qcfg
    from nvitk.pipes.neurovasq.util.loc.loc_measure import run_loc_measurements

    csv_s = str(params.get("locs_csv") or "").strip()
    subject = str(params.get("subject") or "").strip()
    output_root = str(params.get("output_root") or "").strip()
    if not csv_s and subject and output_root:
        csv_path = (
            Path(output_root) / subject / qcfg.QVT_SUBDIR / qcfg.STAGE5_LOC_DIR / "locs.csv"
        )
    else:
        csv_path = Path(csv_s)
    loc_rows = load_locs_csv(csv_path)

    ap, rl, fh, voxel_spacing = _phase_arrays_from_layers_or_disk(viewer, params)
    vx, vy, vz = velocity_mm_s_from_phases(ap, rl, fh)

    nifti_root = str(params.get("nifti_root") or "").strip()
    volume_seg = None
    measure_resegment = bool(params.get("measure_resegment", False))
    if not measure_resegment and subject and nifti_root:
        seg_p = (
            Path(output_root or ".")
            / subject
            / qcfg.QVT_SUBDIR
            / qcfg.STAGE4_SEG_DIR
            / "seg_4dflow.nii.gz"
        )
        if seg_p.is_file():
            from nvitk.io.imageio import imread

            volume_seg = as_backend_array(imread(seg_p).data).astype(np.int32)

    if subject and nifti_root:
        mag, cd, vel_mag = _load_contrast_volumes(Path(nifti_root), subject)
    else:
        ref_name = str(params.get("reference_layer") or "").strip()
        if ref_name:
            ref_data = as_backend_array(_resolve_layer(viewer, ref_name).data).astype(np.float64)
            mag = cd = vel_mag = ref_data
        else:
            vel_mag = np.sqrt(vx[..., 0] ** 2 + vy[..., 0] ** 2 + vz[..., 0] ** 2)
            mag = cd = vel_mag

    rows_out = run_loc_measurements(
        loc_rows,
        mag=mag,
        cd=cd,
        vel_mag=vel_mag,
        vx=vx,
        vy=vy,
        vz=vz,
        voxel_spacing=voxel_spacing,
        cross_section_radius_vox=float(params.get("cross_section_radius_vox") or 10.0),
        measure_resegment=measure_resegment,
        cs_supersampling=bool(params.get("cs_supersampling", True)),
        volume_seg=volume_seg,
    )
    out_csv = csv_path.parent / "loc_measurements.csv"
    if rows_out:
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
    lines = [
        f"{r['vessel_name']}: PI={r['loc_pi']:.3f} RI={r['loc_ri']:.3f} flow={r['loc_mean_flow_ml_s']:.2f} ml/s"
        for r in rows_out[:12]
    ]
    if len(rows_out) > 12:
        lines.append(f"... ({len(rows_out)} vessels total)")
    notify(f"Wrote {out_csv}\n" + "\n".join(lines))


def _run_measure_mask_hemodynamics(
    viewer: Any,
    layer: Any,
    mask_data: np.ndarray,
    params: dict[str, Any],
    *,
    label_ids: list[int] | None,
) -> None:
    """Compute PI/RI (and flow, per *method*) hemodynamic indices for each selected label id from the
    active mask and AP/RL/FH phase volumes, notifying with the per-label results."""
    from nvitk.measure.mask_hemodynamics import measure_mask_hemodynamics

    lids = list(label_ids or []) or [int(params.get("label_id") or 1)]
    ap_name = str(params.get("ap_layer") or "").strip()
    if ap_name:
        ap_layer = _resolve_layer(viewer, ap_name)
        _, mask_img, resampled = align_mask_to_reference_layer(
            layer, ap_layer, mask_data, order=0
        )
        if resampled:
            gui_log(
                f"Resampled mask '{layer.name}' onto phase grid '{ap_layer.name}' "
                f"{tuple(mask_img.data.shape)}."
            )
        mask_data = mask_img.data
    ap, rl, fh, voxel_spacing = _phase_arrays_from_layers_or_disk(viewer, params)
    ref_name = str(params.get("reference_layer") or "").strip()
    mag = cd = vel_mag = None
    if ref_name:
        ref_layer = _resolve_layer(viewer, ref_name)
        if ap_name:
            _, ref_on_ap, _ = align_mask_to_reference_layer(ref_layer, ap_layer, order=1)
            mag = cd = vel_mag = as_backend_array(ref_on_ap.data).astype(np.float64)
        else:
            mag = cd = vel_mag = as_backend_array(ref_layer.data).astype(np.float64)
    method = str(params.get("hemo_method") or "both")
    rows: dict[str, dict[str, Any]] = {}
    hemo_labels: dict[str, int] = {}
    for lid in lids:
        results = measure_mask_hemodynamics(
            mask_data,
            ap,
            rl,
            fh,
            mag=mag,
            cd=cd,
            vel_mag=vel_mag,
            label_id=int(lid),
            method=method,
            voxel_spacing=voxel_spacing,
            radius_vox=float(params.get("cross_section_radius_vox") or 10.0),
            measure_resegment=bool(params.get("measure_resegment", False)),
            volume_seg=mask_data if not bool(params.get("measure_resegment", False)) else None,
        )
        for res in results:
            # One row per (label, method): a label measured both ways yields two
            # results, and collapsing them would hide which method produced what.
            key = f"{_label_display(viewer, layer, int(lid))} [{res.method}]"
            hemo_labels[key] = int(lid)
            row: dict[str, Any] = {"PI": round(float(res.pi), 6), "RI": round(float(res.ri), 6)}
            if res.mean_flow_ml_s is not None:
                row["flow_ml_s"] = round(float(res.mean_flow_ml_s), 6)
            row["note"] = str(res.note)
            rows[key] = row
    _notify_results(
        viewer,
        _tool_label("measure_mask_hemodynamics"),
        rows,
        subtitle=getattr(layer, "name", ""),
        row_header="Label [method]",
        label_layer=layer,
        row_labels=hemo_labels,
    )


def _prepare_vessel_hemo_for_viz(
    viewer: Any,
    layer: Any,
    params: dict[str, Any],
):
    """Gather everything needed to visualize per-vessel hemodynamics (velocity field, resampled
    segmentation, magnitude/CD reference, temporal resolution) from the AP/RL/FH/reference layers
    named in *params*, ready to hand off to :func:`~nvitk.pipes.neurovasq.util.hemodynamics.vessel_hemodynamics.compute_vessel_hemodynamics`."""
    from nvitk.measure.hemodynamics import velocity_mm_s_from_phases
    from nvitk.pipes.neurovasq.stage6_measure import _cardiac_frame_duration_s
    from nvitk.pipes.neurovasq.util.hemodynamics.vessel_hemodynamics import compute_vessel_hemodynamics

    ap_name = _layer_param(params, "ap_layer")
    rl_name = _layer_param(params, "rl_layer")
    fh_name = _layer_param(params, "fh_layer")
    ref_name = _layer_param(params, "reference_layer")
    if not ap_name or not rl_name or not fh_name:
        raise ValueError("Select AP, RL, and FH phase layers.")
    if not ref_name:
        raise ValueError("Select an angio / complex-difference reference layer.")

    ap_layer = _resolve_layer(viewer, ap_name)
    segmentation = to_numpy(layer_to_image(layer).data)
    if segmentation.ndim != 3:
        raise ValueError("Active layer must be a 3D stage-4 multilabel segmentation.")

    _, seg_img, resampled = align_mask_to_reference_layer(
        layer, ap_layer, segmentation, order=0
    )
    if resampled:
        gui_log(
            f"Resampled segmentation '{getattr(layer, 'name', 'layer')}' onto "
            f"phase grid '{ap_layer.name}' {tuple(seg_img.data.shape)}."
        )
    segmentation = to_numpy(seg_img.data).astype(np.int32, copy=False)

    ap, rl, fh, voxel_spacing = _phase_arrays_from_layers_or_disk(viewer, params)
    vx, vy, vz = velocity_mm_s_from_phases(ap, rl, fh)

    reference_layer = _resolve_layer(viewer, ref_name)
    _, ref_on_ap, _ = align_mask_to_reference_layer(reference_layer, ap_layer, order=1)
    mag = cd = vel_mag = as_backend_array(ref_on_ap.data).astype(np.float64)

    from nvitk.gui.core.spatial import layer_source_order

    ap_data = layer_source_order(ap_layer)  # file order: time is the last axis
    n_t = int(ap_data.shape[3]) if getattr(ap_data, "ndim", 0) >= 4 else None
    temporal_resolution = None
    tr_source = "none"
    # Prefer an explicit frame duration (e.g. stage-6 measure_meta) when provided.
    tr_override = params.get("temporal_resolution_s")
    if tr_override is not None and str(tr_override).strip() != "":
        try:
            temporal_resolution = float(tr_override)
            tr_source = "params"
            gui_log(
                f"Cardiac frame duration {temporal_resolution * 1e3:.3f} ms "
                f"(source=params, n_t={n_t})"
            )
        except (TypeError, ValueError):
            temporal_resolution = None
    json_path = str(params.get("heart_rate_json") or "").strip()
    if temporal_resolution is None and json_path:
        from pathlib import Path
        import json as _json

        path = Path(json_path).expanduser()
        if not path.is_file():
            raise ValueError(f"Cardiac metadata JSON not found: {path}")
        try:
            data_js = _json.loads(path.read_text(encoding="utf-8"))
        except (OSError, _json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read cardiac metadata JSON {path}: {exc}") from exc
        if not isinstance(data_js, dict):
            raise ValueError(f"Cardiac metadata JSON must be an object: {path}")
        temporal_resolution, tr_source = _cardiac_frame_duration_s(
            data_js, n_timepoints=n_t
        )
        if temporal_resolution is not None:
            gui_log(
                f"Cardiac frame duration {temporal_resolution * 1e3:.3f} ms "
                f"(source={tr_source} via {path.name}, n_t={n_t})"
            )
        else:
            gui_log(
                f"No usable HeartRate/NominalInterval/FrameTime in {path.name}; "
                "falling back to phase-layer metadata."
            )
    if temporal_resolution is None:
        meta = dict(getattr(ap_layer, "metadata", None) or {})
        temporal_resolution, tr_source = _cardiac_frame_duration_s(meta, n_timepoints=n_t)
        if temporal_resolution is not None:
            gui_log(
                f"Cardiac frame duration {temporal_resolution * 1e3:.3f} ms "
                f"(source={tr_source} from AP layer metadata, n_t={n_t})"
            )

    prefer_polylines = params.get("prefer_polylines")
    if prefer_polylines is not None and not isinstance(prefer_polylines, dict):
        prefer_polylines = None
    waveform_centerlines = params.get("waveform_centerlines")
    if waveform_centerlines is not None and not isinstance(waveform_centerlines, dict):
        waveform_centerlines = None

    hemo = compute_vessel_hemodynamics(
        waveform_centerlines,
        volume_seg=segmentation,
        prefer_polylines=prefer_polylines,
        cd=cd,
        mag=mag,
        vel_mag=vel_mag,
        vx=vx,
        vy=vy,
        vz=vz,
        voxel_spacing=voxel_spacing,
        temporal_resolution_s=temporal_resolution,
        stride=int(params.get("stride") or 1),
        radius_vox=float(params.get("cross_section_radius_vox") or 10.0),
        quality_thresh=float(params.get("quality_thresh") or 2.5),
        quality_metric=str(params.get("quality_metric") or "stdv_from_mean"),
        measure_resegment=bool(params.get("measure_resegment", False)),
        label_constrain=bool(params.get("label_constrain", True)),
        thr_algorithm=str(params.get("thr_algorithm") or "lsthr"),
        cross_section_res=int(params.get("cross_section_res") or 0),
        plane_interp_order=int(params.get("cross_section_plane_interp") or 1),
        cs_supersampling=bool(params.get("cs_supersampling", True)),
        collect_plot_data=True,
    )
    root_region = str(params.get("root_region") or "All").strip()
    regions = list(hemo.geometry_by_region.values())
    if root_region and root_region != "All":
        regions = [r for r in regions if r.region_id == root_region]
    if not regions:
        raise ValueError(f"No hemodynamics geometry available for root region {root_region!r}.")
    return hemo, regions, reference_layer


def _totalseg_model_dir() -> Path | None:
    """Weights directory from ``pipelines.totalsegmentator.default_sge_model_root``.

    Inside the cluster container the weights are bind-mounted and there is no
    internet to fall back on, so leaving ``TOTALSEG_HOME_DIR`` unset makes the job
    fail on the node with what looks like a download error.
    """
    # Inside the cluster container the submit script has already exported
    # TOTALSEG_HOME_DIR pointing at the bind mount. Overriding it with the host
    # path from the config is exactly what broke the first cluster run.
    if os.environ.get("TOTALSEG_HOME_DIR", "").strip():
        return None
    try:
        from nvitk.segmentation.total_segmentator.config import MODELS_DIR

        return Path(MODELS_DIR) if MODELS_DIR else None
    except Exception:
        return None


def _run_totalsegmentator(
    img: Image,
    viewer: Any,
    layer: Any,
    params: dict[str, Any],
) -> np.ndarray:
    """Run TotalSegmentator on *img* and return the multilabel mask.

    Returns the array rather than adding a layer, which is what lets the same code
    serve the local run and the headless SGE worker: the worker's contract is one
    array in, one array out. Always ``--ml``: a single multilabel mask is what the
    label picker, the SGE retrieval and the Labels layer all expect.
    """
    import numpy as numpy_host

    from nvitk.io import imread, imsave
    from nvitk.segmentation.total_segmentator import run_totalsegmentator

    task = str(params.get("task") or "total")
    roi = params.get("roi_subset")

    # The run directory holds the exported input, the mask and statistics.json.
    # With ``--ml`` TotalSegmentator treats ``-o`` as the multilabel NIfTI *file*,
    # not a directory, so the mask needs its own path inside the run directory.
    run_dir = Path(
        str(params.get("output_dir") or "").strip()
        or tempfile.mkdtemp(prefix="nvitk_ts_")
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    inp = run_dir / "input.nii.gz"
    imsave(inp, img)
    seg_path = run_dir / f"{task}_segmentation.nii.gz"

    device = "gpu" if gpu_enabled() else "cpu"
    model_dir = _totalseg_model_dir()
    notify(f"Running TotalSegmentator ({task}, {device}) → {seg_path}")
    if roi:
        gui_log(f"ROI subset ({len(roi)}): {', '.join(roi[:8])}{'…' if len(roi) > 8 else ''}")
    proc = run_totalsegmentator(
        inp,
        seg_path,
        task,
        device=device,
        roi_subset=roi,
        multilabel=True,
        model_dir=model_dir,
        capture_output=True,
        check=False,
    )
    if proc.stdout:
        for line in str(proc.stdout).splitlines():
            gui_log(line)
    if proc.stderr:
        for line in str(proc.stderr).splitlines():
            gui_log(line, error=True)
    if proc.returncode != 0:
        raise RuntimeError(f"TotalSegmentator failed (code {proc.returncode}).")
    if not seg_path.is_file():
        raise RuntimeError(
            f"TotalSegmentator finished (code 0) but wrote no mask at {seg_path}."
        )

    seg_arr = to_numpy(imread(seg_path).data)
    if not numpy_host.issubdtype(seg_arr.dtype, numpy_host.integer):
        seg_arr = numpy_host.rint(seg_arr)
    seg_arr = seg_arr.astype(numpy_host.int32, copy=False)
    n_labels = int(numpy_host.count_nonzero(numpy_host.unique(seg_arr)))
    notify(f"TotalSegmentator finished: {n_labels} label(s) from {seg_path}.")
    return seg_arr


def _run_skimage_filter(tool_id: str, img: Image, params: dict[str, Any]) -> np.ndarray:
    """Run one of the ``skimage.filters`` wrappers and hand back its array.

    scikit-image is host-only, so every branch runs under ``using("numpy")``:
    the same contract the Hessian, Jerman and snakes filters follow.
    """
    from nvitk.filters import skimage_filters as skfilters
    from nvitk.filters.hessian import parse_sigmas

    def f(key: str, default: float) -> float:
        """A float parameter with its default."""
        value = params.get(key)
        return float(default if value is None else value)

    def i(key: str, default: int) -> int:
        """An int parameter with its default."""
        value = params.get(key)
        return int(default if value is None else value)

    method = str(params.get("sk_method") or "")
    axis = i("sk_axis", 0)
    # Masks and band indices are label maps; everything else is intensity.
    labelled = tool_id in (
        "sk_threshold_global", "sk_threshold_multiotsu",
        "sk_threshold_local", "sk_threshold_hysteresis",
    )

    with using("numpy"):
        if tool_id == "sk_ridge":
            out = skfilters.ridge_filter(
                img,
                method=method or "frangi",
                sigmas=parse_sigmas(
                    str(params.get("hessian_sigmas") or ""),
                    default=skfilters.RIDGE_SIGMAS_DEFAULT,
                ),
                black_ridges=bool(params.get("black_ridges", False)),
            )
        elif tool_id == "sk_edge":
            out = skfilters.edge_filter(
                img, method=method or "sobel",
                direction=str(params.get("sk_direction") or "magnitude"), axis=axis,
            )
        elif tool_id == "sk_laplace":
            out = skfilters.laplace_filter(img, ksize=i("sk_radius", 3))
        elif tool_id == "sk_blur":
            out = skfilters.blur_filter(
                img, method=method or "gaussian",
                sigma=f("sk_sigma", 1.0), sigma_high=f("sk_sigma_high", 2.0),
            )
        elif tool_id == "sk_median":
            out = skfilters.median_filter(img, radius=i("sk_radius", 1))
        elif tool_id == "sk_unsharp":
            out = skfilters.unsharp_filter(
                img, radius=f("sk_radius_f", 1.0), amount=f("sk_amount", 1.0)
            )
        elif tool_id == "sk_butterworth":
            out = skfilters.butterworth_filter(
                img, cutoff=f("sk_cutoff", 0.1), order=i("sk_order", 2),
                high_pass=bool(params.get("sk_highpass", True)),
            )
        elif tool_id == "sk_gabor":
            out = skfilters.gabor_filter(
                img, frequency=f("sk_frequency", 0.2), theta=f("sk_theta", 0.0), axis=axis
            )
        elif tool_id == "sk_threshold_global":
            out = skfilters.global_threshold(img, method=method or "otsu")
        elif tool_id == "sk_threshold_multiotsu":
            out = skfilters.multiotsu_threshold(img, classes=i("sk_classes", 3))
        elif tool_id == "sk_threshold_local":
            out = skfilters.local_threshold(
                img, method=method or "local", block_size=i("sk_block", 35),
                offset=f("sk_offset", 0.0), axis=axis,
            )
        elif tool_id == "sk_threshold_hysteresis":
            out = skfilters.hysteresis_threshold(
                img, low=f("sk_low", 0.0), high=f("sk_high", 0.0)
            )
        elif tool_id == "sk_rank":
            out = skfilters.rank_filter(
                img, method=method or "mean", radius=i("sk_radius", 2), axis=axis
            )
        else:
            raise ValueError(f"Unknown scikit-image filter tool {tool_id!r}.")

    data = out.data if hasattr(out, "data") else out
    return coerce_label_output(data) if labelled else coerce_tool_output(data)


def _label_schema_for(layer: Any, params: dict[str, Any]) -> str:
    """The label vocabulary to name ids with: the picker's, or a guess from *layer*.

    The picker sits on "generic" until someone chooses or guesses, and generic
    names nothing, so fall back to the same guess its own button makes, rather
    than reporting every vessel as a bare number.
    """
    key = str(params.get("label_schema") or "").strip()
    if key and key != "generic":
        return key
    try:
        from nvitk.gui.labels.catalog import layer_schema_key

        return str(layer_schema_key(layer) or "")
    except Exception:  # noqa: BLE001
        return ""


def _topbrain_channels(model: str, paths: Any) -> int:
    """Input channels *model* was trained on, or 1 when its dataset.json is unreadable."""
    from nvitk.pipes.topbrain.stage4_infer import model_input_channels
    from nvitk.pipes.topbrain.util.models import resolve_model

    try:
        trained = resolve_model(paths.results_root, model)
        return max(int(model_input_channels(trained, paths.nnunet_results)), 1)
    except Exception:
        # A model that cannot be resolved here fails in run_infer with a better
        # message than anything this function could raise.
        return 1


def _topbrain_ct_windows(channels: int) -> tuple[tuple[float, float], ...]:
    """The HU window per input channel, refusing to invent one it was not given."""
    from nvitk.pipes.topbrain import config as cfg

    windows = tuple(cfg.DEFAULT_CT_WINDOWS)
    if len(windows) < int(channels):
        raise ValueError(
            f"This model wants {channels} input channels but only "
            f"{len(windows)} CT window(s) are configured "
            f"(topbrain config DEFAULT_CT_WINDOWS). Guessing the rest would feed "
            f"the model an intensity range it was never trained on."
        )
    return windows[: int(channels)]


def _stage_topbrain_channels(
    img: Image, stage_dir: Path, *, channels: int, modality: str | None
) -> Path:
    """Write one harmonised channel per input the model wants; returns the directory.

    Each channel is the same volume under a different intensity window, which is
    what stage 0 produced for training. Only CT is built this way: an MR model
    with several channels would be some other recipe, and windowing TOF by
    Hounsfield units is meaningless.
    """
    from nvitk.normalization import window_ct
    from nvitk.pipes.topbrain.stage4_infer import detect_modality

    resolved = str(modality or "auto").strip().lower()
    if resolved == "auto":
        resolved = str(detect_modality(img) or "ct").lower()
    if resolved not in ("ct", "cta"):
        raise ValueError(
            f"This model expects {channels} input channels, which are CT intensity "
            f"windows, but the input was resolved as {resolved!r}. Pick the matching "
            f"single-channel model, or set Modality to CT if this really is a CTA."
        )

    from nvitk.io import imsave

    windows = _topbrain_ct_windows(channels)
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    for index, window in enumerate(windows):
        imsave(
            stage_dir / f"case_{index:04d}.nii.gz",
            window_ct(img, window=window).astype(np.float32),
        )
    return stage_dir


def _run_topbrain(img: Image, params: dict[str, Any]) -> np.ndarray:
    """Segment *img* with a trained ToPBrain nnU-Net and return the multilabel mask.

    Returns the array rather than adding a layer, which is what lets the same code
    serve the local run and the headless SGE worker: the worker's contract is one
    array in, one array out, the same shape TotalSegmentator's branch has.

    Roots come from :func:`layout_auto`, which prefers the cluster ones when they
    are reachable. That matters on a workstation: the cluster storage is commonly
    NFS-mounted at the same absolute paths and holds the models a job trained,
    while the local roots are a separate working copy holding none of them.
    """
    import numpy as numpy_host

    from nvitk.gui.tools.topbrain_models import (
        host_layout,
        modality_argument,
        model_listing,
        selector_from_choice,
    )
    from nvitk.io import imread, imsave
    from nvitk.pipes.topbrain.stage4_infer import run_infer

    model = selector_from_choice(params.get("topbrain_model"))
    if not model:
        raise ValueError("Pick a ToPBrain model.")
    modality = modality_argument(params.get("topbrain_modality"))

    run_dir = Path(
        str(params.get("output_dir") or "").strip()
        or tempfile.mkdtemp(prefix="nvitk_topbrain_")
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = run_dir / "prediction"

    paths, origin = host_layout()
    channels = _topbrain_channels(model, paths)
    if channels > 1:
        # A multi-channel model is fed several intensity windows of the same
        # volume. Staging builds channel 0 only, so the channels are written here
        # and the prepared directory handed over already harmonised.
        stage_dir = _stage_topbrain_channels(
            img, run_dir / "input", channels=channels, modality=modality
        )
        infer_inputs: list[Path] = [stage_dir]
        infer_modality = None
    else:
        # stage_inputs takes files and directories interchangeably and does the
        # <case>_0000 renaming itself, so one plain volume is all it needs.
        case = run_dir / "case.nii.gz"
        imsave(case, img)
        infer_inputs = [case]
        infer_modality = modality
    device = "cuda" if gpu_enabled() else "cpu"
    postprocess = bool(params.get("topbrain_postprocess", True))
    folds = [f.strip() for f in str(params.get("topbrain_folds") or "").split(",") if f.strip()]
    gaps = float(params.get("topbrain_repair_gaps_mm") or 0.0)

    gui_log(model_listing())
    if channels > 1:
        gui_log(
            f"{model}: {channels} input channels, windowed at "
            + ", ".join(
                f"[{lo:g}, {hi:g}] HU"
                for lo, hi in _topbrain_ct_windows(channels)
            )
        )
    notify(
        f"Running ToPBrain ({model}, {device}, {origin} roots, "
        f"modality {params.get('topbrain_modality') or 'auto'}) → {out_dir}"
    )
    produced = run_infer(
        # "none" is what turns island removal off; the directory is still written,
        # so the read-back below does not have to care which way this went.
        "none" if not postprocess else None,
        inputs=infer_inputs,
        model=model,
        modality=infer_modality,
        output=out_dir,
        nnunet_raw=paths.nnunet_raw,
        nnunet_preprocessed=paths.nnunet_preprocessed,
        nnunet_results=paths.nnunet_results,
        results_root=paths.results_root,
        folds=folds,
        min_volume_mm3=(
            float(params.get("topbrain_min_volume_mm3") or 0.0) if postprocess else None
        ),
        largest_only=bool(params.get("topbrain_largest_only", False)) and postprocess,
        repair_gaps_mm=(gaps if postprocess and gaps > 0 else None),
        device=device,
        workers=1,
    )

    masks = sorted(out_dir.glob("*.nii.gz")) or sorted(Path(produced).glob("*.nii.gz"))
    if not masks:
        raise RuntimeError(
            f"ToPBrain finished but wrote no mask in {out_dir} or {produced}."
        )
    seg_arr = to_numpy(imread(masks[0]).data)
    if not numpy_host.issubdtype(seg_arr.dtype, numpy_host.integer):
        seg_arr = numpy_host.rint(seg_arr)
    seg_arr = seg_arr.astype(numpy_host.int32, copy=False)
    n_labels = int(numpy_host.count_nonzero(numpy_host.unique(seg_arr)))
    notify(f"ToPBrain finished: {n_labels} label(s) from {masks[0]}.")
    return seg_arr


#: Ceiling on an upsampled CPR grid. A x4 zoom is 64x the memory, and the three
#: volumes are held at once, so an unguarded factor turns a routine run into an
#: out-of-memory kill.
_CPR_MAX_UPSAMPLED_VOXELS = 600_000_000


def _run_viz_vessel_cpr(
    viewer: Any,
    layer: Any,
    label_ids: list[int] | None,
    params: dict[str, Any],
) -> None:
    """Flatten the selected vessels of the active lumen mask.

    The active layer is the lumen: that is the one geometry the reformation cannot
    do without, so it is the one the tool insists on. The image, a wall mask and
    ready-made centerlines are optional and are resampled onto the lumen's grid.
    """
    from nvitk.gui.labels.visibility import is_label_like_layer
    from nvitk.gui.viz.vessel_cpr_panel import install_vessel_cpr

    if int(getattr(layer.data, "ndim", 0)) != 3:
        raise ValueError(
            "Vessel CPR needs a 3D lumen mask as the active layer "
            f"(‘{getattr(layer, 'name', '?')}’ is "
            f"{int(getattr(layer.data, 'ndim', 0))}D)."
        )
    if not is_label_like_layer(layer):
        raise ValueError(
            f"The active layer ‘{getattr(layer, 'name', '?')}’ is not a label layer. "
            "Select the lumen mask, then pick the image under “Intensity image”."
        )

    lumen = coerce_label_output(layer_to_image(layer))
    present = _unique_labels(lumen.data)
    labels = [int(x) for x in (label_ids or [])] or list(present)
    if not labels:
        raise ValueError(f"‘{getattr(layer, 'name', '?')}’ has no non-zero labels to flatten.")
    missing = [lab for lab in labels if lab not in present]
    if missing:
        raise ValueError(
            "Selected label(s) "
            f"{', '.join(str(m) for m in missing)} are not in "
            f"‘{getattr(layer, 'name', '?')}’."
        )

    def _aligned(key: str, *, order: int, what: str):
        """Resample the layer named by *key* onto the lumen grid, or ``None`` if unset."""
        name = _layer_param(params, key)
        if not name:
            return None, None
        other = _resolve_layer(viewer, name)
        try:
            _ref, on_grid, _ = align_mask_to_reference_layer(other, layer, order=order)
        except ValueError as exc:
            raise ValueError(f"{what} ‘{name}’ cannot be aligned to the lumen: {exc}") from exc
        return other, on_grid

    image_layer, image_img = _aligned("image_layer", order=1, what="Image")
    image = None if image_img is None else image_img.data

    _wall_layer, wall_img = _aligned("wall_layer", order=0, what="Wall mask")
    wall = None
    if wall_img is not None:
        wall = coerce_label_output(wall_img).data
        # The wall is drawn per label alongside its lumen, so a wall that does not
        # carry the selected ids cannot be matched up with them.
        absent = [lab for lab in labels if lab not in _unique_labels(wall)]
        if absent:
            raise ValueError(
                "Wall mask "
                f"‘{_layer_param(params, 'wall_layer')}’ is missing label(s) "
                f"{', '.join(str(a) for a in absent)}; it must carry at least the "
                "labels selected on the lumen."
            )

    centerlines = _polyline_centerline_on(viewer, params, layer)  # Shapes / mesh polylines / Points
    if centerlines is None:
        _cl_layer, cl_img = _aligned("centerline_layer", order=0, what="Centerline layer")
        centerlines = None if cl_img is None else coerce_label_output(cl_img).data

    lumen_data = lumen.data
    spacing = None
    factor = float(params.get("upsample") or 1.0)
    if factor > 1.0:
        from nvitk.gui.core.spatial import layer_spacing
        from nvitk.viz.vessel_cpr import upsample_plan, upsample_volume

        base = tuple((layer_spacing(layer) or (1.0, 1.0, 1.0))[:3])
        new_shape, spacing = upsample_plan(lumen_data.shape, base, factor=factor)
        n_vox = int(new_shape[0]) * int(new_shape[1]) * int(new_shape[2])
        if n_vox > _CPR_MAX_UPSAMPLED_VOXELS:
            raise ValueError(
                f"Upsampling ×{factor:g} would make a "
                f"{new_shape[0]}×{new_shape[1]}×{new_shape[2]} grid "
                f"({n_vox / 1e6:.0f}M voxels, over the "
                f"{_CPR_MAX_UPSAMPLED_VOXELS / 1e6:.0f}M limit). "
                "Crop the volume or use a smaller factor."
            )
        # Labels nearest, intensity linear: interpolating ids invents labels.
        lumen_data = upsample_volume(lumen_data, new_shape, order=0)
        if image is not None:
            image = upsample_volume(image, new_shape, order=1)
        if wall is not None:
            wall = upsample_volume(wall, new_shape, order=0)
        if centerlines is not None:
            centerlines = upsample_volume(centerlines, new_shape, order=0)

    # Teardown of a previous run lives in this dict, so it has to outlast the call;
    # a viewer built outside the app (a test, a script) may not carry one yet.
    app_state = getattr(viewer, "_nvitk_app_state", None)
    if not isinstance(app_state, dict):
        app_state = {}
        viewer._nvitk_app_state = app_state

    panel = install_vessel_cpr(
        viewer,
        app_state,
        lumen_layer=layer,
        lumen_mask=lumen_data,
        image=image,
        image_layer=image_layer,
        spacing=spacing,
        wall_mask=wall,
        labels=labels,
        centerline_mask=centerlines,
        step_mm=float(params.get("step_mm") or 0.5),
        join_gap_vox=int(params.get("join_gap_vox", 8) or 0),
        schema_key=_label_schema_for(layer, params),
        skeleton_method=_skeleton_method(params),
    )
    failed = panel.failure_reasons()
    if failed:
        notify(
            "Vessel CPR: no centerline for "
            + "; ".join(f"label {lab} — {why}" for lab, why in failed.items()),
            error=True,
        )
        return
    notify(
        "Vessel CPR opened. Click a column of the flat image to inspect that station; "
        "drag the orange control points (select mode) to retouch the centerline, or "
        "brush the mask and the view re-renders."
    )


def _run_viz_ortho_views(viewer: Any, layer: Any) -> None:
    """Open (or re-focus) the orthogonal-views dock on *layer*."""
    from nvitk.gui.viz.ortho_panel import open_ortho_views

    open_ortho_views(viewer, layer)
    notify(
        "Orthogonal views opened. Scroll or click a panel to move the crosshair; "
        "tick “Show the three slices as planes in 3D” to see them on the canvas."
    )


def _run_viz_voxelwise_3d(viewer: Any) -> None:
    """Open the 3-D voxelwise window.

    Reachable on its own: viewing a finished result should not require opening the analysis dialog
    that would have run it.
    """
    from nvitk.gui.viz.voxelwise_3d_panel import start_voxelwise_3d

    start_voxelwise_3d(viewer)
    notify("Voxelwise 3-D window open. Choose a results folder to draw it.")


def _run_viz_brain_vascular_map(viewer: Any, layer: Any) -> None:
    """Open the brain-vascular map dock with the active layer as the vessel mask."""
    from nvitk.gui.viz.brain_vasc_panel import start_brain_vascular_map

    start_brain_vascular_map(viewer, layer)
    notify("Brain-vascular map open: choose the parcellation (and registration), then Build map.")


def _run_measure_voxelwise(viewer: Any) -> None:
    """Open the voxelwise configure/run/load window.

    Takes no layer: the analysis reads a whole cohort from a directory, and the design matrix comes
    from the database, so there is nothing about the active layer that would inform it.
    """
    from nvitk.gui.viz.voxelwise_panel import start_voxelwise

    start_voxelwise(viewer)
    notify(
        "Voxelwise analysis window open. Configure a run, or load an existing results folder."
    )


def _run_viz_vessel_hemo(viewer: Any, layer: Any, params: dict[str, Any]) -> None:
    """Run PITC + PWV together and open the shared diagnostics dock."""
    from nvitk.gui.viz.hemo_geometry import add_hemo_geometry_layers
    from nvitk.gui.viz.hemo_plot_panel import show_hemodynamics_plot

    hemo, regions, reference_layer = _prepare_vessel_hemo_for_viz(viewer, layer, params)
    add_hemo_geometry_layers(
        viewer,
        regions,
        reference_layer=reference_layer,
        mode="hemo",
        face_key="quality",
        point_size=float(params.get("station_point_size") or 2.5),
    )
    selected_ids = {region.region_id for region in regions}
    show_hemodynamics_plot(
        viewer,
        {key: value for key, value in hemo.region_plot_data.items() if key in selected_ids},
        mode="hemo",
        initial_plot="pitc",
    )
    lines = ["PITC / PWV geometry: init = min-Z endpoint of each root polyline."]
    for region in regions:
        bj = region.pwv_bjornfoot_m_s if region.pwv_bjornfoot_m_s != "" else "n/a"
        fi = region.pwv_fielding_m_s if region.pwv_fielding_m_s != "" else "n/a"
        init_xyz = ", ".join(f"{v:.1f}" for v in to_numpy(region.root_init_xyz))
        lines.append(
            f"{region.region_id}: PITC slope={region.pitc_slope:.4g} r2={region.pitc_r2:.3f} "
            f"n={region.pitc_n} | Bjornfoot={bj} Fielding={fi} "
            f"(n_pwv={region.pwv_n_stations}) | init=({init_xyz})"
        )
    notify("\n".join(lines))


# Backwards-compatible aliases (QC loader / older call sites).
_run_viz_pitc = _run_viz_vessel_hemo
_run_viz_pwv = _run_viz_vessel_hemo


def _run_viz_tof_morphometrics(viewer: Any, layer: Any, params: dict[str, Any]) -> None:
    """Load stage-7 morphometrics centerline VTPs for debugging."""
    from nvitk.gui.viz.morpho_viz import install_morphometrics_viz

    stage7 = str(params.get("stage7_dir") or "").strip()
    if not stage7:
        raise ValueError(
            "Set stage7_dir to the subject stage-7 folder "
            "(…/<subject>/neurovasq/stage7_morphometrics)."
        )
    stage7_path = Path(stage7)
    if not stage7_path.is_dir():
        raise FileNotFoundError(f"stage7_dir not found: {stage7_path}")

    ref_name = str(params.get("reference_layer") or "").strip()
    ref_layer = _resolve_layer(viewer, ref_name) if ref_name else layer
    info = install_morphometrics_viz(
        viewer,
        stage7_path,
        reference_layer=ref_layer,
        color_by=str(params.get("color_by") or "radius"),
        point_size=float(params.get("point_size") or 2.0),
        edge_width=float(params.get("edge_width") or 0.35),
    )
    from nvitk.gui.viz.morpho_results import default_key_of, show_morphometrics_results

    labels = ref_layer if type(ref_layer).__name__ == "Labels" else None
    counts = show_morphometrics_results(
        viewer, stage7_path, label_layer=labels, surface_layer=info.get("surface_layer"),
        lesion_layer=info.get("lesion_layer"), key_of=default_key_of(ref_layer),
    )
    notify(
        f"TOF morphometrics: loaded {info['n_paths']} centerline path(s) "
        f"(color_by={info['color_by']}), {counts.get('vessels', 0)} vessel(s) and "
        f"{counts.get('lesions', 0)} lesion(s) in the results window, from {stage7_path}."
    )


def _run_measure_morphometrics(viewer: Any, layer: Any, params: dict[str, Any]) -> None:
    """Run morphometrics on the selected multilabel Labels / Image layer.

    Shows the centerlines, surfaces and lesions, and the results as the other measurements do:
    the vessel table (every compact-table column plus the earlier path / volumetry / tortuosity
    measures), lesions (severity, confidence), segments and the subject summary, with *Colour
    labels by* colouring the measured labels and the vessel surfaces (nvitk.gui.viz.morpho_results).
    Empty ``output_dir``: write to a temp folder (not kept as a user result).
    """
    from nvitk.gui.core.spatial import layer_spatial_kwargs
    from nvitk.gui.viz.morpho_results import default_key_of, show_morphometrics_results
    from nvitk.gui.viz.morpho_viz import DEFAULT_MORPHO_POINT_SIZE, install_morphometrics_viz
    from nvitk.io import imsave
    from nvitk.measure.morphometrics import run_morphometrics_case
    from nvitk.measure.morphometrics_config import (
        DEFAULT_PROFILE,
        ENLARGEMENT_RADIUS_SOURCE_LABELS,
        LESION_DETECTION_METHODS,
        morphometrics_config,
    )
    from nvitk.measure.morpho.anatomy_axes import SPECIES_AUTO
    from nvitk.measure.morpho.topology_io import TOPOLOGY_NONE
    from nvitk.morphology.skeleton_methods import normalize_skeleton_method

    if layer is None:
        raise ValueError("Select a multilabel segmentation layer first.")

    out_s = str(params.get("output_dir") or "").strip()
    persist = bool(out_s)
    if persist:
        out_dir = Path(out_s).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(tempfile.mkdtemp(prefix="nvitk_morphometrics_"))

    # Always export the *current* Labels data with the layer affine (never reuse a
    # stale intensity source path that would scramble spacing / orientation).
    import numpy as numpy

    seg = numpy.asarray(to_numpy(layer.data), dtype=numpy.int32)
    # Off by default: the eicab_cw profile (cow_morpho parity) measures the mask as segmented.
    bridge_gap = int(params.get("bridge_gaps_vox") or 0)
    bridged = (
        numpy.asarray(_bridge_same_label_components(seg, max_gap=bridge_gap), dtype=numpy.int32)
        if bridge_gap > 0 else seg
    )
    n_bridged = int(numpy.count_nonzero(bridged != seg))
    if n_bridged:
        notify(f"Bridged {n_bridged} voxel(s) to reconnect same-label vessel fragments.")

    seg_path = Path(tempfile.mkdtemp(prefix="nvitk_morphometrics_seg_")) / "seg.nii.gz"
    imsave(seg_path, layer_to_image(layer, data=bridged))

    topology = str(params.get("topology") or TOPOLOGY_NONE).strip() or TOPOLOGY_NONE
    species = str(params.get("species") or SPECIES_AUTO).strip() or SPECIES_AUTO
    n_workers = int(params.get("n_workers") or 1)
    skip_existing = bool(params.get("skip_existing")) and persist
    already_smoothed = not bool(params.get("taubin"))
    config = morphometrics_config(str(params.get("profile") or "") or DEFAULT_PROFILE, n_workers=n_workers)
    if bool(params.get("siphon_legacy")):
        config = config.with_params(SIPHON_LEGACY_MASK=True)
    enl_label = str(params.get("enlargement_radius") or "").strip()
    enl_source = next((k for k, v in ENLARGEMENT_RADIUS_SOURCE_LABELS.items() if v == enl_label), None)
    if enl_source is not None:
        config = config.with_params(ENLARGEMENT_RADIUS_SOURCE=enl_source)
    if bool(params.get("smooth_cross_section")):
        config = config.with_params(ENLARGEMENT_SMOOTH_CROSS_SECTION=True)
    detection = str(params.get("lesion_detection") or "").strip().lower()
    if detection in LESION_DETECTION_METHODS:
        config = config.with_params(LESION_DETECTION_METHOD=detection)
    case_id = re.sub(r"[^\w.-]+", "_", str(params.get("case_id") or "").strip() or str(layer.name)).strip("_")

    if persist:
        notify(f"Morphometrics running (topology={topology!r}, species={species!r}) → {out_dir} …")
    else:
        notify(
            f"Morphometrics running (topology={topology!r}, species={species!r}); "
            "no output directory — results displayed in GUI only…"
        )
    excel = run_morphometrics_case(
        seg_path,
        out_dir,
        config=config,
        case_id=case_id or None,
        centerline_backend=normalize_skeleton_method(params.get("centerline_backend"), default="vmtk"),
        mapping_json=topology,
        case_out_dir_override=out_dir,
        n_workers=n_workers,
        input_already_smoothed=already_smoothed,
        skip_if_excel_exists=skip_existing,
        species=species,
        verbose=bool(params.get("verbose")),
    )

    # Show the (bridged) vessel mask used for computation as a Labels layer.
    spatial = layer_spatial_kwargs(layer)
    mask_name = f"{getattr(layer, 'name', 'seg')}_morpho_input"
    mask_layer = None
    # The source's own label colours and names, so the result rows, their swatches and the
    # surfaces read the same as the layer the user picked.
    from nvitk.gui.labels.catalog import LABEL_NAMES_KEY, layer_schema_key, remember_layer_schema

    same_look: dict[str, Any] = {}
    if type(layer).__name__ == "Labels":
        same_look = {"colormap": layer.colormap}
        names = (getattr(layer, "metadata", {}) or {}).get(LABEL_NAMES_KEY)
        if names:
            same_look["metadata"] = {LABEL_NAMES_KEY: dict(names)}
    try:
        try:
            mask_layer = viewer.add_labels(
                bridged.astype(numpy.int32, copy=False), name=mask_name, opacity=0.45, **same_look, **spatial,
            )
        except Exception:  # noqa: BLE001 (a colormap Napari will not copy: its default colours)
            mask_layer = viewer.add_labels(
                bridged.astype(numpy.int32, copy=False), name=mask_name, opacity=0.45, **spatial,
            )
        try:
            mask_layer._nvitk_label_like = True
        except Exception:
            pass
        remember_layer_schema(mask_layer, layer_schema_key(layer))
    except Exception as mask_exc:  # noqa: BLE001
        notify(f"Could not add morpho input mask layer: {mask_exc}", error=True)

    label_layer = mask_layer if mask_layer is not None else layer
    info: dict[str, Any] = {}
    try:
        info = install_morphometrics_viz(
            viewer,
            out_dir,
            reference_layer=layer,
            color_by="radius",
            point_size=DEFAULT_MORPHO_POINT_SIZE,
            show_surfaces=True,
            show_lesions=bool(params.get("show_lesions", True)),
            label_layer=label_layer if type(label_layer).__name__ == "Labels" else None,
        )
    except Exception as viz_exc:  # noqa: BLE001
        notify(f"Morphometrics viz skipped: {viz_exc}", error=True)
    n_paths = int(info.get("n_paths") or 0)
    n_surf = int(info.get("n_surfaces") or 0)
    counts: dict[str, int] = {}
    try:
        counts = show_morphometrics_results(
            viewer, out_dir, label_layer=label_layer, surface_layer=info.get("surface_layer"),
            lesion_layer=info.get("lesion_layer"), key_of=default_key_of(layer),
            subtitle=f"{layer.name}" + (f" → {out_dir}" if persist else ""),
        )
    except Exception as res_exc:  # noqa: BLE001
        notify(f"Morphometrics tables not shown: {res_exc}", error=True)

    shown = (f"{counts.get('vessels', 0)} vessel(s), {counts.get('segments', 0)} segment(s), "
             f"{counts.get('lesions', 0)} lesion(s) in the results window; {n_paths} path(s), "
             f"{n_surf} vessel surface(s) shown")
    if persist:
        notify(f"Morphometrics done: {excel} ({shown}).")
    else:
        notify(f"Morphometrics done ({shown}; nothing saved — set Output directory to persist).")


def _run_intensity_similarity(
    viewer: Any,
    primary_layer: Any,
    params: dict[str, Any],
) -> None:
    """Pearson/Spearman/MAE/RMSE between two intensity images (no mask)."""
    from nvitk.measure.compare import correlation_stats

    ref_name = str(params.get("reference_layer") or "").strip()
    if not ref_name:
        raise ValueError("Select a second image layer to compare.")
    other_layer = _resolve_layer(viewer, ref_name)
    if other_layer is primary_layer:
        raise ValueError("Choose a different layer than the active image.")

    primary_img, other_on_primary, resampled = align_mask_to_reference_layer(
        other_layer, primary_layer, order=1
    )
    if resampled:
        gui_log(
            f"Resampled '{getattr(other_layer, 'name', 'layer')}' onto "
            f"'{getattr(primary_layer, 'name', 'layer')}' for comparison."
        )

    a = layer_data_for_tool(primary_img.data)
    b = layer_data_for_tool(other_on_primary.data)
    if tuple(a.shape) != tuple(b.shape):
        raise ValueError(
            f"Shape mismatch after alignment: {tuple(a.shape)} vs {tuple(b.shape)}"
        )

    stats = correlation_stats(a, b)
    display = {
        k: round(float(v), 6) if k != "n_samples" else int(v)
        for k, v in stats.items()
    }
    _notify_results(
        viewer,
        _tool_label("intensity_similarity"),
        display,
        subtitle=f"{getattr(primary_layer, 'name', 'active')} vs {getattr(other_layer, 'name', 'reference')}",
    )


def _run_viz_pet_hotspots(
    viewer: Any,
    layer: Any,
    mask_data: np.ndarray,
    params: dict[str, Any],
    *,
    label_ids: list[int] | None,
) -> None:
    """Find SUV hotspots in the selected ROI of the reference PET layer and add them as a color-coded
    Points overlay."""
    from nvitk.gui.viz.layers import add_hotspot_points_layer, hotspot_points_from_volumes
    from nvitk.viz.pet_hotspots import HotspotMode

    ref_name = str(params.get("reference_layer") or "").strip()
    ref_layer = _resolve_layer(viewer, ref_name)
    ref_img, mask_img = _reference_and_mask_images(viewer, layer, ref_name, mask_data)
    mode = str(params.get("hotspot") or "top_percent")
    coords, _vals, features = hotspot_points_from_volumes(
        to_numpy(ref_img.data),
        to_numpy(mask_img.data),
        label_ids=label_ids,
        hotspot=mode,
        top_percent=float(params.get("top_percent") or 0.1),
        max_points=int(params.get("max_points") or 20000),
    )
    if coords.shape[0] == 0:
        notify("No hotspots found in the selected ROI.", error=True)
        return
    add_hotspot_points_layer(
        viewer,
        coords,
        features,
        reference_layer=ref_layer,
        point_size=float(params.get("point_size") or 6.0),
        colormap=str(params.get("cmap") or params.get("colormap") or "viridis"),
    )
    notify(
        f"Added {coords.shape[0]} SUV hotspot point(s) in Napari "
        f"(colormap={params.get('cmap') or 'viridis'}; adjust size/symbol in the layer panel)."
    )


def _run_cross_sections_generic(viewer: Any, layer: Any, params: dict[str, Any]) -> None:
    """Cross-sections for any segmentation, without the 4D-flow apparatus.

    The active layer is the mask. Everything the 4D-flow tool insists on: a
    complex-difference volume, the AP/RL/FH phase triple, and a neurovasq stage
    directory to read named branches and venous vocabulary out of: is either
    optional here or absent, because none of it exists for a segmentation that
    did not come from that pipeline. What remains is the part that was always
    generic: skeletonise, pick a point, cut the perpendicular plane, measure it.
    """
    from nvitk.gui.labels.visibility import is_label_like_layer
    from nvitk.gui.viz.vessel_cross_sections import install_vessel_cross_sections

    if int(getattr(layer.data, "ndim", 0)) != 3:
        raise ValueError(
            "Cross-sections need a 3D segmentation mask as the active layer "
            f"(‘{getattr(layer, 'name', '?')}’ is "
            f"{int(getattr(layer.data, 'ndim', 0))}D)."
        )
    if not is_label_like_layer(layer):
        raise ValueError(
            f"The active layer ‘{getattr(layer, 'name', '?')}’ is not a label layer. "
            "Select the segmentation mask, then pick the image under “Intensity image”."
        )

    seg_img = coerce_label_output(layer_to_image(layer))
    seg_arr = to_numpy(seg_img.data).astype(np.int32, copy=False)

    # The image is optional: without one the mask is its own backdrop, which is
    # enough to see the lumen and measure it.
    intensity_layer = layer
    image_name = _layer_param(params, "image_layer")
    if image_name:
        intensity_layer = _resolve_layer(viewer, image_name)
        if int(getattr(intensity_layer.data, "ndim", 0)) != 3:
            raise ValueError(f"‘{image_name}’ is not a 3D image.")
        _ref, seg_on_image, _ = align_mask_to_reference_layer(layer, intensity_layer, order=0)
        seg_arr = to_numpy(coerce_label_output(seg_on_image).data).astype(np.int32, copy=False)

    # Centerlines: supplied, or skeletonised from the mask by the engine's own
    # generic path.
    cl_name = _layer_param(params, "centerline_layer")
    # A polyline centerline is drawn on the intensity grid, labelled from the mask under it.
    centerline_arr = _polyline_centerline_on(viewer, params, intensity_layer, label_volume=seg_arr)
    if centerline_arr is not None:
        centerline_arr = to_numpy(centerline_arr).astype(np.int32, copy=False)
    elif cl_name:
        cl_layer = _resolve_layer(viewer, cl_name)
        _ref, cl_img, _ = align_mask_to_reference_layer(cl_layer, intensity_layer, order=0)
        centerline_arr = to_numpy(coerce_label_output(cl_img).data).astype(np.int32, copy=False)
    else:
        from nvitk.morphology.centerline import compute_centerlines

        with using("cpu"):
            centerline_arr = np.zeros(seg_arr.shape, dtype=np.int32)
            found = compute_centerlines(
                seg_arr, min_points=5, method=_skeleton_method(params), spacing=_layer_spacing(layer)
            )
            for label, points in (found or {}).items():
                idx = np.rint(to_numpy(points)).astype(int)
                for axis in range(3):
                    idx[:, axis] = np.clip(idx[:, axis], 0, centerline_arr.shape[axis] - 1)
                centerline_arr[idx[:, 0], idx[:, 1], idx[:, 2]] = int(label)
        if not centerline_arr.any():
            raise ValueError(
                "No centerline could be skeletonised from this mask. Supply one "
                "under “Centerlines”, or check the mask has a vessel in it."
            )

    app_state = getattr(viewer, "_nvitk_app_state", None)
    if not isinstance(app_state, dict):
        app_state = {}
        viewer._nvitk_app_state = app_state

    install_vessel_cross_sections(
        viewer,
        app_state,
        intensity_layer=intensity_layer,
        centerline_mask=centerline_arr,
        segmentation=seg_arr,
        params=params,
        schema_key=_label_schema_for(layer, params),
    )
    notify(
        "Cross-sections ready. Click a centerline in the 3D view to measure that "
        "station. No velocity volumes were given, so flow waveforms are not shown."
    )


def _run_viz_vessel_cross_sections(
    viewer: Any,
    centerline_layer: Any,
    params: dict[str, Any],
) -> None:
    """Set up the interactive vessel cross-section tool: resolve/align the CD, segmentation, and phase
    layers, load named arterial/venous branch geometry from nearby pipeline output if available, and
    install the pick-and-inspect session via
    :func:`~nvitk.gui.viz.vessel_cross_sections.install_vessel_cross_sections`."""
    from nvitk.gui.viz.vessel_cross_sections import install_vessel_cross_sections
    from nvitk.pipes.neurovasq.util.centerline.centerline_io import (
        CENTERLINE_SEG_BRANCHES_JSON,
        load_arterial_branches,
        load_centerline_meta,
        load_venous_centerlines,
    )
    from nvitk.pipes.neurovasq import config as qvt_cfg

    cd_name = _layer_param(params, "cd_layer")
    if not cd_name:
        raise ValueError(
            "Select a complex difference image layer in the tool parameters "
            "(Complex difference layer dropdown)."
        )
    intensity_layer = _resolve_layer(viewer, cd_name)
    if to_numpy(intensity_layer.data).ndim != 3:
        raise ValueError("Complex difference layer must be 3D.")

    cl_data = to_numpy(centerline_layer.data)
    if cl_data.ndim != 3:
        raise ValueError(
            "Select the centerline mask as the active layer in the layer list "
            "(3D multilabel skeleton mask), then run the tool."
        )
    cl_layer = centerline_layer
    _, cl_img, cl_rs = align_mask_to_reference_layer(
        cl_layer, intensity_layer, to_numpy(cl_layer.data), order=0
    )
    if cl_rs:
        gui_log(
            f"Resampled centerline '{cl_layer.name}' onto '{intensity_layer.name}'."
        )
    centerline_mask = to_numpy(cl_img.data)

    seg_arr = None
    seg_name = _layer_param(params, "segmentation_layer")
    if seg_name:
        seg_layer = _resolve_layer(viewer, seg_name)
        _, seg_img, seg_rs = align_mask_to_reference_layer(
            seg_layer, intensity_layer, to_numpy(seg_layer.data), order=0
        )
        if seg_rs:
            gui_log(
                f"Resampled segmentation '{seg_layer.name}' onto '{intensity_layer.name}'."
            )
        seg_arr = to_numpy(seg_img.data).astype(np.int32, copy=False)

    if not bool(params.get("measure_resegment", False)) and seg_arr is None:
        raise ValueError(
            "Disable re-segmentation only when a segmentation layer is provided."
        )

    ap_name = _layer_param(params, "ap_layer")
    rl_name = _layer_param(params, "rl_layer")
    fh_name = _layer_param(params, "fh_layer")
    vx = vy = vz = None
    if ap_name and rl_name and fh_name:
        from nvitk.measure.hemodynamics import velocity_mm_s_from_phases

        ap, rl, fh, _ = _phase_arrays_from_layers_or_disk(viewer, params)
        vx, vy, vz = velocity_mm_s_from_phases(ap, rl, fh)
    elif ap_name or rl_name or fh_name:
        raise ValueError("Select AP, RL, and FH phase layers together for flow waveforms.")

    # Prefer stage-4 named branches (same geometry as stage 6) when the
    # centerline mask lives next to centerlines_seg_branches.json.
    # Venous polylines come from stage-3 (not present in seg_4dflow).
    arterial_br = None
    venous_cls = None
    venous_labels = None
    cl_src = _layer_source_path(cl_layer)
    stage_dirs: list[Path] = []
    if cl_src is not None:
        stage_dirs.append(cl_src.parent)
    # Also try seg layer path / common QC layout.
    if seg_name:
        try:
            seg_src = _layer_source_path(_resolve_layer(viewer, seg_name))
            if seg_src is not None and seg_src.parent not in stage_dirs:
                stage_dirs.append(seg_src.parent)
        except Exception:
            pass
    for stage_dir in stage_dirs:
        if (stage_dir / CENTERLINE_SEG_BRANCHES_JSON).is_file():
            try:
                arterial_br = load_arterial_branches(
                    stage_dir, min_points=3, from_segmentation=True
                )
                gui_log(
                    f"Vessel XS: using stage-4/6 named branches from {stage_dir} "
                    f"({sum(len(v) for v in arterial_br.values())} polylines)."
                )
                break
            except Exception as exc:
                gui_log(f"Vessel XS: could not load branches from {stage_dir}: {exc}")
    for stage_dir in stage_dirs:
        candidates = [
            stage_dir,
            stage_dir.parent / qvt_cfg.STAGE3_CENTERLINE_DIR,
        ]
        for s3 in candidates:
            try:
                if not (s3 / "centerline_meta.json").is_file():
                    continue
                meta3 = load_centerline_meta(s3)
                venous_cls = load_venous_centerlines(s3, min_points=3, meta=meta3)
                venous_labels = {
                    str(k): int(v)
                    for k, v in (meta3.get("venous_label_by_name") or {}).items()
                }
                if venous_cls:
                    gui_log(
                        f"Vessel XS: including {len(venous_cls)} venous "
                        f"centerlines from {s3}."
                    )
                break
            except Exception as exc:
                gui_log(f"Vessel XS: could not load venous from {s3}: {exc}")
        if venous_cls:
            break

    app_state = getattr(viewer, "_nvitk_app_state", None)
    if not isinstance(app_state, dict):
        app_state = {}

    install_vessel_cross_sections(
        viewer,
        app_state,
        intensity_layer=intensity_layer,
        centerline_mask=centerline_mask,
        segmentation=seg_arr,
        params=params,
        vx=vx,
        vy=vy,
        vz=vz,
        arterial_branches=arterial_br,
        venous_centerlines=venous_cls,
        venous_label_by_name=venous_labels,
    )
    if arterial_br:
        branch_note = " (stage-4/6 named branches"
        if venous_cls:
            branch_note += f" + {len(venous_cls)} venous"
        branch_note += ")"
    else:
        branch_note = " (re-extracted from mask"
        if venous_cls:
            branch_note += f" + {len(venous_cls)} venous"
        branch_note += ")"
    notify(
        f"Vessel cross-sections active (centerline: {cl_layer.name}, CD: {intensity_layer.name})"
        f"{branch_note}.\n"
        "Uncheck 'Pick cross-section on click' in the dock (or hide 'Vessel centerlines (xs)') "
        "to freely rotate/pan the 3D view. Left-click near a centerline to inspect. "
        "Normal arrow follows centerline order."
    )


def _run_viz_flowshow_napari(
    viewer: Any,
    mask_layer: Any,
    params: dict[str, Any],
    *,
    label_ids: list[int] | None,
) -> None:
    """Add an animated, dims-synced flow-vector overlay for the mask/label ids over all cardiac phases,
    computed from the AP/RL/FH phase layers."""
    from nvitk.gui.viz.layers import add_animated_flow_vectors_layer, flow_vectors_all_times

    ap_name = str(params.get("ap_layer") or "").strip()
    rl_name = str(params.get("rl_layer") or "").strip()
    fh_name = str(params.get("fh_layer") or "").strip()
    if not ap_name or not rl_name or not fh_name:
        raise ValueError("Select AP, RL, and FH phase layers.")

    ap_layer = _resolve_layer(viewer, ap_name)
    rl_layer = _resolve_layer(viewer, rl_name)
    fh_layer = _resolve_layer(viewer, fh_name)
    ref_name = str(params.get("reference_layer") or "").strip()
    if ref_name:
        ref_layer = _resolve_layer(viewer, ref_name)
        # Align 3D mask to spatial grid of reference (supports 4D phase volumes).
        _, mask_on_ref, _ = align_mask_to_reference_layer(
            mask_layer, ref_layer, to_numpy(mask_layer.data), order=0
        )
        mask_arr = to_numpy(mask_on_ref.data)
        spatial_ref = ref_layer if int(getattr(ref_layer.data, "ndim", 0)) <= 3 else ap_layer
    else:
        ref_layer = ap_layer
        _, mask_on_ref, _ = align_mask_to_reference_layer(
            mask_layer, ap_layer, to_numpy(mask_layer.data), order=0
        )
        mask_arr = to_numpy(mask_on_ref.data)
        spatial_ref = ap_layer

    max_arrow_voxels = float(params.get("length_scale") or 5.0)
    cache = flow_vectors_all_times(
        ap_layer.data,
        rl_layer.data,
        fh_layer.data,
        mask_arr,
        phase_layer=ap_layer,
        label_ids=label_ids,
        max_points=int(params.get("max_points") or 4000),
        max_arrow_voxels=max_arrow_voxels,
    )
    if cache.positions.shape[0] == 0:
        notify("No voxels in mask for flow vectors.", error=True)
        return

    t0 = int(params.get("time_index") or 0)
    sync_dims = bool(params.get("sync_dims", True))
    colormap = str(params.get("cmap") or params.get("colormap") or "turbo")

    add_animated_flow_vectors_layer(
        viewer,
        cache,
        phase_layer=ap_layer,
        spatial_reference_layer=spatial_ref,
        initial_time=t0,
        sync_dims=sync_dims,
        colormap=colormap,
    )
    lo, hi = float(np.min(cache.magnitudes)), float(np.max(cache.magnitudes))
    notify(
        f"Added {cache.positions.shape[0]} flow vector(s) × {cache.n_time} phases "
        f"(speed {lo:.2f}–{hi:.2f} mm/s; arrow length capped). "
        "Scrub or play cardiac phase with Napari's dims slider."
    )


def _run_vmtk_vessel_enhancement(viewer: Any, layer: Any, params: dict[str, Any]) -> None:
    """VMTK multiscale vessel enhancement (Frangi / Sato / VED) of the active 3D image."""
    from nvitk.gui.core.spatial import layer_spatial_kwargs
    from nvitk.vmtk.image import vessel_enhancement

    data = to_numpy(layer.data)
    if data.ndim != 3:
        raise ValueError("VMTK vessel enhancement needs a 3D intensity image as the active layer.")
    method = str(params.get("vmtk_method") or "frangi")
    notify(f"VMTK {method} vessel enhancement of '{layer.name}'…")
    out = vessel_enhancement(
        data.astype("float32"),
        spacing=_layer_spacing(layer),
        method=method,
        sigma_min=float(params.get("sigma_min") or 0.5),
        sigma_max=float(params.get("sigma_max") or 3.0),
        sigma_steps=int(params.get("sigma_steps") or 5),
        bright_vessels=bool(params.get("bright_vessels", True)),
        iterations=int(params.get("ved_iterations") or 1),
    )
    viewer.add_image(out, name=f"{layer.name}_vmtk_{method}", **layer_spatial_kwargs(layer))
    notify(f"Added '{layer.name}_vmtk_{method}' (range {float(out.min()):.3g}…{float(out.max()):.3g}).")


def _run_vmtk_centerline_network(
    viewer: Any,
    layer: Any,
    label_ids: list[int] | None,
    params: dict[str, Any],
) -> None:
    """Sub-voxel centerline network of the selected labels (VMTK by default), drawn as paths with
    inscribed-radius points and a per-label summary.

    By default the labels form one network, so the bifurcations between vessels (which sit on
    label boundaries) are traced too; each branch and point is then tagged with the label it runs
    through. *network_scope* "each label" builds one network per label instead.
    """
    import numpy as numpy_host  # module ``np`` may be a CuPy proxy via ``setup(globals())``

    from nvitk.gui.core.spatial import layer_spatial_kwargs
    from nvitk.gui.viz.centerline import add_centerline_polylines_shapes
    from nvitk.morphology.skeleton_methods import centerline_network, normalize_vmtk_coverage

    arr = numpy_host.asarray(to_numpy(layer.data))
    if arr.ndim != 3:
        raise ValueError("Centerline network needs a 3D labels layer.")
    labels = [int(x) for x in (label_ids or [])] or _unique_labels(arr)
    if not labels:
        raise ValueError("The layer has no non-zero labels.")
    method = _skeleton_method(params)
    coverage = normalize_vmtk_coverage(params.get("vmtk_coverage"))
    together = not str(params.get("network_scope") or "").strip().lower().startswith("each")
    spacing = _layer_spacing(layer)
    sp = numpy_host.asarray(spacing, dtype=float)
    hi = numpy_host.asarray(arr.shape) - 1
    groups = [labels] if together else [[lid] for lid in labels]
    what = f"{method}" + (f", {coverage} coverage" if method == "vmtk" else "")
    notify(f"Centerline network ({what}) of {len(labels)} label(s)"
           + (" as one network…" if together and len(labels) > 1 else "…"))

    def point_labels(points: Any) -> Any:
        idx = numpy_host.clip(numpy_host.round(points).astype(int), 0, hi)
        return arr[tuple(idx.T)]

    polylines: list[dict[str, Any]] = []
    pts_all, radius_all, label_all, branch_all, source_all = [], [], [], [], []
    length_by_label: dict[int, float] = {lid: 0.0 for lid in labels}
    branches_by_label: dict[int, int] = {lid: 0 for lid in labels}
    radii_by_label: dict[int, list[Any]] = {lid: [] for lid in labels}
    n_junctions, source_count = 0, {}
    for group in groups:
        mask = numpy_host.isin(arr, numpy_host.asarray(group))
        net = centerline_network(mask, method=method, spacing=spacing, vmtk_coverage=coverage)
        n_junctions += int(len(net.junctions))
        for bi, (branch, radius) in enumerate(zip(net.branches, net.radii)):
            branch = numpy_host.asarray(branch, dtype=float)
            radius = numpy_host.asarray(radius, dtype=float)
            if len(branch) < 2:
                continue
            labs = point_labels(branch)
            inside = labs[numpy_host.isin(labs, numpy_host.asarray(group))]
            # VMTK appends the seed points on the wall, where the voxel may be background.
            owner = int(numpy_host.bincount(inside).argmax()) if len(inside) else int(group[0])
            source = net.sources[bi] if bi < len(net.sources) else ""
            source_count[source or method] = source_count.get(source or method, 0) + 1
            gid = len(polylines)
            polylines.append({"label": owner, "branch_index": gid, "role": "main" if gid == 0 else f"branch{gid}",
                              "points": branch.astype(numpy_host.float32)})
            branches_by_label[owner] = branches_by_label.get(owner, 0) + 1
            seg = numpy_host.linalg.norm(numpy_host.diff(branch * sp, axis=0), axis=1)
            seg_labs = point_labels(0.5 * (branch[1:] + branch[:-1]))
            for lid in numpy_host.unique(seg_labs):
                if int(lid) in length_by_label:
                    length_by_label[int(lid)] += float(seg[seg_labs == lid].sum())
            for lid in numpy_host.unique(labs):
                if int(lid) in radii_by_label:
                    radii_by_label[int(lid)].append(radius[labs == lid])
            pts_all.append(branch.astype(numpy_host.float32))
            radius_all.append(radius.astype(numpy_host.float32))
            label_all.append(labs.astype(numpy_host.int32))
            branch_all.append(numpy_host.full(len(branch), gid, dtype=numpy_host.int32))
            source_all.append(numpy_host.full(len(branch), source or method, dtype=object))
    rows: dict[str, dict[str, Any]] = {}
    for lid in labels:
        rr = numpy_host.concatenate(radii_by_label[lid]) if radii_by_label[lid] else numpy_host.array([numpy_host.nan])
        rows[_label_display(viewer, layer, lid)] = {
            "branches": branches_by_label.get(lid, 0),
            "length (mm)": round(length_by_label.get(lid, 0.0), 2),
            "median Ø (mm)": round(float(2.0 * numpy_host.nanmedian(rr)), 3) if numpy_host.isfinite(rr).any() else float("nan"),
        }
    add_centerline_polylines_shapes(
        viewer, polylines, reference_layer=layer,
        layer_name=f"{layer.name} centerlines ({method})",
        edge_width=float(params.get("edge_width") or 0.35),
    )
    if pts_all:
        viewer.add_points(
            numpy_host.vstack(pts_all), name=f"{layer.name} centerline radius ({method})",
            features={
                "radius_mm": numpy_host.concatenate(radius_all),
                "label": numpy_host.concatenate(label_all),
                "branch": numpy_host.concatenate(branch_all),
                "source": numpy_host.concatenate(source_all),
            },
            face_color="radius_mm", face_colormap="turbo", size=float(params.get("point_size") or 0.6),
            **layer_spatial_kwargs(layer),
        )
    total = sum(length_by_label.values())
    sources = ", ".join(f"{k} {v}" for k, v in source_count.items())
    per_label = "; ".join(f"{k}: {v['branches']} br, {v['length (mm)']} mm, Ø {v['median Ø (mm)']} mm"
                          for k, v in rows.items())
    notify(f"Centerline network ({what}) — {len(polylines)} branches ({sources}), {n_junctions} junctions, "
           f"{total:.1f} mm. {per_label}")


def _run_centerline_center(
    viewer: Any,
    layer: Any,
    label_ids: list[int] | None,
    params: dict[str, Any],
) -> None:
    """Centre a centerline layer (or the mask's own skeleton) on the lumen of the active vessel
    mask; adds the centred paths and radius-coloured points."""
    import numpy as numpy_host  # module ``np`` may be a CuPy proxy via ``setup(globals())``

    from nvitk.gui.core.spatial import layer_spatial_kwargs
    from nvitk.gui.viz.centerline_centering import (
        center_lines,
        layer_polylines_world,
        summary,
        world_to_data,
    )
    from nvitk.morphology.centering import mask_surface

    arr = numpy_host.asarray(to_numpy(layer.data))
    if arr.ndim != 3:
        raise ValueError("Select the 3D vessel mask (labels) as the active layer.")
    labels = [int(x) for x in (label_ids or [])]
    mask = numpy_host.isin(arr, numpy_host.asarray(labels)) if labels else arr > 0
    if not mask.any():
        raise ValueError("The vessel mask is empty (for the selected labels).")
    sp = numpy_host.asarray(_layer_spacing(layer), dtype=float)
    step = float(params.get("center_step_mm") or 0.0) or 0.5 * float(sp.min())

    src_name = _layer_param(params, "centerline_layer")
    if src_name:
        src = _resolve_layer(viewer, src_name)
        if src is layer:
            raise ValueError("Pick the centerline layer, not the vessel mask itself.")
        lines_vox = [world_to_data(layer, p) for p in layer_polylines_world(src)]
        src_desc = f"'{src.name}'"
    else:
        from nvitk.core.backend import using
        from nvitk.morphology.centerline import skeletonize_binary
        from nvitk.morphology.polyline_graph import branch_polylines_from_skeleton

        with using("cpu"):
            skel = numpy_host.asarray(to_numpy(skeletonize_binary(mask))).astype(bool)
            lines_vox = [numpy_host.asarray(to_numpy(c), dtype=float)
                         for c in branch_polylines_from_skeleton(numpy_host.argwhere(skel).astype(numpy_host.float32),
                                                                 min_points=3)]
        src_desc = f"the skeleton of '{layer.name}'"
    lines_vox = [p for p in lines_vox if len(p) >= 2]
    if not lines_vox:
        raise ValueError(f"No centerline found in {src_desc}.")
    notify(f"Centring {len(lines_vox)} centerline(s) from {src_desc} on '{layer.name}'…")
    centred = center_lines(
        [p * sp for p in lines_vox], mask_surface(mask, sp),
        iterations=int(params.get("center_iterations") or 5),
        smooth_mm=float(params.get("center_smooth_mm") if params.get("center_smooth_mm") is not None else 0.3),
        step_mm=step,
    )
    paths = [c.points / sp for c in centred]
    base = src_name or layer.name
    viewer.add_shapes(
        [p.astype(numpy_host.float32) for p in paths], shape_type="path", name=f"{base} centred",
        edge_width=float(params.get("edge_width") or 0.35), edge_color="#ffd34d", opacity=0.95,
        metadata={"nvitk_centred_centerline": True, "source_layer": str(base)},
        **layer_spatial_kwargs(layer),
    )
    viewer.add_points(
        numpy_host.vstack(paths).astype(numpy_host.float32), name=f"{base} centred radius",
        features={
            "radius_mm": numpy_host.concatenate([c.radius for c in centred]),
            "shift_mm": numpy_host.concatenate([c.shift for c in centred]),
            "branch": numpy_host.concatenate([numpy_host.full(len(c.points), i) for i, c in enumerate(centred)]),
        },
        face_color="radius_mm", face_colormap="turbo", size=float(params.get("point_size") or 0.6),
        **layer_spatial_kwargs(layer),
    )
    notify(f"Centred {src_desc} on '{layer.name}': {summary(centred)}.")


def _run_viz_flow_traces(
    viewer: Any,
    mask_layer: Any,
    params: dict[str, Any],
    *,
    label_ids: list[int] | None,
) -> None:
    """Add an animated, dims-synced VMTK streamline/pathline overlay for the mask/label ids,
    tracing every cardiac phase up front so scrubbing is instant; or (display ``particles`` /
    ``both``) the pathlines replayed as particles looping through the cardiac cycle."""
    from nvitk.gui.viz.flow_traces import (
        add_animated_flow_particles,
        add_animated_flow_traces_layer,
        build_flow_trace_cache,
        precompute_flow_trace_frames,
    )

    mask_data = to_numpy(mask_layer.data)
    if mask_data.ndim != 3:
        raise ValueError(
            "Active layer must be a 3D vessel segmentation mask. "
            "Select the segmentation labels layer, then run the tool."
        )
    if not bool((mask_data > 0).any()):
        raise ValueError("Active segmentation mask has no foreground labels.")

    ap_name = str(params.get("ap_layer") or "").strip()
    rl_name = str(params.get("rl_layer") or "").strip()
    fh_name = str(params.get("fh_layer") or "").strip()
    if not ap_name or not rl_name or not fh_name:
        raise ValueError("Select AP, RL, and FH phase layers.")

    ap_layer = _resolve_layer(viewer, ap_name)
    rl_layer = _resolve_layer(viewer, rl_name)
    fh_layer = _resolve_layer(viewer, fh_name)
    ref_name = str(params.get("reference_layer") or "").strip()
    if ref_name:
        ref_layer = _resolve_layer(viewer, ref_name)
        _, mask_on_ref, _ = align_mask_to_reference_layer(
            mask_layer, ref_layer, to_numpy(mask_layer.data), order=0
        )
        mask_arr = to_numpy(mask_on_ref.data)
        spatial_ref = ref_layer if int(getattr(ref_layer.data, "ndim", 0)) <= 3 else ap_layer
    else:
        _, mask_on_ref, _ = align_mask_to_reference_layer(
            mask_layer, ap_layer, to_numpy(mask_layer.data), order=0
        )
        mask_arr = to_numpy(mask_on_ref.data)
        spatial_ref = ap_layer

    if not bool((mask_arr > 0).any()):
        notify("No voxels in mask for flow traces.", error=True)
        return

    display = str(params.get("trace_display") or "lines").strip().lower()
    if display not in ("lines", "particles", "both"):
        display = "lines"
    trace_mode = str(params.get("trace_mode") or "streamlines")
    if display != "lines" and trace_mode != "pathlines":
        # Particles move through the cycle: they need the time-resolved pathlines.
        trace_mode = "pathlines"
        notify("Particle display traces pathlines (time-resolved); 'Trace mode' set to pathlines.")
    notify(f"Tracing (VMTK) {_n_labels(mask_arr)} label(s) across cardiac phases…")
    cache = build_flow_trace_cache(
        ap_layer.data,
        rl_layer.data,
        fh_layer.data,
        mask_arr,
        phase_layer=ap_layer,
        label_ids=label_ids,
        trace_mode=trace_mode,
        n_seeds=int(params.get("n_seeds") or 64),
        max_length=float(params.get("max_length") or 35.0),
        stream_seed=int(params.get("stream_seed") or 42),
        integration_direction=str(params.get("integration_direction") or "forward"),
        seed_mode=str(params.get("seed_mode") or "planar"),
        seed_plane_axis=int(params.get("seed_plane_axis") or 2),
        seed_plane_side=str(params.get("seed_plane_side") or "min"),
        dt_seconds=float(params.get("dt_seconds") or 1.0),
        min_speed=float(params.get("min_speed") if params.get("min_speed") is not None else 1.0),
        resample_paths=bool(params.get("resample_paths", False)),
        resample_spacing_vox=float(params.get("resample_spacing_vox") or 0.5),
        edge_width=float(params.get("edge_width") or 0.25),
        opacity=float(params.get("opacity") or 0.55),
        colormap=str(params.get("cmap") or "turbo"),
        color_metric=str(params.get("color_metric") or "speed"),
        per_vertex_color=bool(params.get("per_vertex_color", True)),
    )
    precompute_flow_trace_frames(cache)

    if display in ("particles", "both"):
        if display == "both":
            add_animated_flow_traces_layer(
                viewer,
                cache,
                phase_layer=ap_layer,
                spatial_reference_layer=spatial_ref,
                initial_time=int(params.get("time_index") or 0),
                sync_dims=bool(params.get("sync_dims", True)),
            )
        particles = add_animated_flow_particles(
            viewer,
            cache,
            phase_layer=ap_layer,
            spatial_reference_layer=spatial_ref,
            initial_time=int(params.get("time_index") or 0),
            size=float(params.get("particle_size") or 1.0),
            trail_dots=int(params.get("particle_trail") or 0),
            cycle_seconds=float(params.get("particle_cycle_seconds") or 4.0),
            autoplay=bool(params.get("particle_autoplay", True)),
            sync_dims=bool(params.get("sync_dims", True)),
        )
        tracks = particles.tracks
        notify(
            f"Added layer {str(getattr(particles.layer, 'name', 'Flow particles'))!r}: "
            f"{tracks.n_tracks} VMTK pathlines ({cache.params.n_seeds} seeds × {cache.n_time} release "
            f"phases) replayed as particles, one cycle ({tracks.period:.3g} s) every "
            f"{particles.cycle_seconds:.3g} s on screen. Play / pause, speed, size and trail are in the "
            f"'Flow particles' panel. Active mask: {mask_layer.name}."
        )
        return

    playback = add_animated_flow_traces_layer(
        viewer,
        cache,
        phase_layer=ap_layer,
        spatial_reference_layer=spatial_ref,
        initial_time=int(params.get("time_index") or 0),
        sync_dims=bool(params.get("sync_dims", True)),
    )
    layer_name = str(getattr(playback.layer, "name", "Flow traces"))
    notify(
        f"Added layer {layer_name!r}: VMTK {cache.params.trace_mode} "
        f"({cache.params.n_seeds} seeds × {cache.n_time} phases). "
        f"Color: {cache.color_metric} / {cache.colormap!r}"
        + (
            f" ({cache.speed_lo:.2f}–{cache.speed_hi:.2f} mm/s for speed)"
            if cache.color_metric == "speed"
            else ""
        )
        + f". Active mask: {mask_layer.name}. Scrub cardiac phase with Napari's dims slider."
    )


def _layer_kwargs_from(layer: Any, name: str) -> dict[str, Any]:
    """Build ``add_*`` kwargs (name suffixed with *name*, plus spatial metadata) derived from *layer*."""
    from nvitk.gui.core.spatial import layer_spatial_kwargs

    return {"name": f"{layer.name}_{name}", **layer_spatial_kwargs(layer)}


def _run_mask_image(
    viewer: Any, active: Any, params: dict[str, Any], *, label_ids: list[int] | None, backend: str
) -> Any:
    """Keep or remove an image's voxels by a mask's labels (tool ``seg_mask_image``).

    The image and the mask are the two layer parameters, either left on “none”
    for the active layer. The labels: the ids typed, else (with the mask active)
    the picker's, else the ones the mask shows (its live filter), else every one.
    The result is a new image layer placed like the image (or replaces its data),
    optionally cropped to the kept region. Returns the layer written.
    """
    from nvitk.gui.core.spatial import _time_axis_index, layer_spacing, layer_spatial_kwargs
    from nvitk.gui.labels.visibility import (
        copy_layer_metadata_for_output,
        is_label_like_layer,
        label_source_data,
        stored_visible_ids,
    )
    from nvitk.segmentation.mask_ops import (
        FILL_MIN,
        FILL_NAN,
        apply_mask_to_image,
        mask_region,
        region_bounds,
    )

    # ── which layer is which ──
    image_name = _layer_param(params, "image_layer")
    mask_name = _layer_param(params, "mask_layer")
    image_layer = _resolve_layer(viewer, image_name) if image_name else None
    mask_layer = _resolve_layer(viewer, mask_name) if mask_name else None
    if image_layer is None and mask_layer is None:
        raise ValueError(
            "Pick the mask (with the image active) or the image (with the mask active)."
        )
    image_layer = active if image_layer is None else image_layer
    mask_layer = active if mask_layer is None else mask_layer
    if image_layer is mask_layer:
        raise ValueError("The image and the mask must be two different layers.")
    if type(image_layer).__name__ not in ("Image", "Labels") or getattr(image_layer, "rgb", False):
        raise ValueError(f"“{image_layer.name}” is not an image volume.")

    # ── which labels make the region ──
    typed = parse_label_ids(str(params.get("mask_label_ids") or ""))
    if typed:
        ids: list[int] | None = typed
    elif mask_layer is active and label_ids:
        ids = list(label_ids)
    else:
        shown = stored_visible_ids(mask_layer)
        ids = sorted(int(i) for i in shown) if shown is not None else None
    if ids is not None and not ids:
        raise ValueError(f"No label of “{mask_layer.name}” is selected or shown.")

    # ── the mask on the image's grid ──
    image_data = layer_data_for_tool(image_layer.data)
    mask_src = label_source_data(mask_layer) if is_label_like_layer(mask_layer) else None
    mask_full = mask_src if mask_src is not None else layer_data_for_tool(mask_layer.data)
    if tuple(getattr(mask_full, "shape", ())) == tuple(image_data.shape) and len(image_data.shape) == 4:
        # A 3D+t segmentation of a 3D+t image: frame by frame, as it is.
        mask_data, resampled = mask_full, False
    else:
        _, mask_img, resampled = align_mask_to_reference_layer(mask_layer, image_layer, mask_src, order=0)
        mask_data = mask_img.data
    if resampled:
        gui_log(f"Resampled mask “{mask_layer.name}” onto “{image_layer.name}”'s grid.")

    keep = str(params.get("mask_mode") or "keep inside the labels").lower().startswith("keep")
    fill_with = str(params.get("fill_with") or "image minimum").lower()
    fill: float | str = (
        FILL_MIN if fill_with.startswith("image") else FILL_NAN if fill_with == "nan"
        else float(params.get("fill_value") or 0.0)
    )
    spacing = layer_spacing(image_layer)
    time_axis = _time_axis_index(image_layer) if len(image_data.shape) == 4 else None
    margin = float(params.get("margin_mm") or 0.0)

    with using(backend):
        out = apply_mask_to_image(
            as_backend_array(image_data), as_backend_array(mask_data),
            mode="keep_inside" if keep else "keep_outside",
            fill_value=fill, label_ids=ids, margin_mm=margin, spacing=spacing,
            time_axis=time_axis,
        )
        region = mask_region(as_backend_array(mask_data), label_ids=ids, margin_mm=margin, spacing=spacing)
        n_region = int(np.count_nonzero(region))
        bounds = region_bounds(region) if (keep and bool(params.get("crop"))) else None
    # Napari holds layers on the host.
    out = to_numpy(out)

    # ── crop to the kept region (spatial axes; time kept whole) ──
    spatial_kwargs = dict(layer_spatial_kwargs(image_layer))
    out_metadata = copy_layer_metadata_for_output(dict(image_layer.metadata or {}))
    if bounds is not None:
        from nvitk.gui.core.spatial import crop_placement

        lo_sp, hi_sp = bounds
        nd = out.ndim
        spatial_dims = [d for d in range(nd) if d != time_axis][-len(lo_sp):]
        index = [slice(None)] * nd
        lo = [0] * nd
        for k, d in enumerate(spatial_dims):
            index[d] = slice(lo_sp[k], hi_sp[k])
            lo[d] = lo_sp[k]
        out = out[tuple(index)].copy()  # host array: a contiguous copy of the crop
        # The crop moves the origin: the affine (and the file's affine) shift by it,
        # so it shows (and is saved), where it came from.
        spatial_kwargs, cropped_meta = crop_placement(image_layer, lo)
        out_metadata = copy_layer_metadata_for_output(cropped_meta)
    elif keep is False and bool(params.get("crop")):
        gui_log("Crop applies when keeping the region; the whole image is kept here.")

    # ── output ──
    what = (", ".join(str(i) for i in ids)) if ids else "all"
    action = "kept" if keep else "removed"
    filled = {FILL_MIN: "the image minimum", FILL_NAN: "NaN"}[fill] if isinstance(fill, str) else f"{fill:g}"
    display = {
        "colormap": getattr(image_layer, "colormap", None),
        "contrast_limits": tuple(float(v) for v in getattr(image_layer, "contrast_limits", ()) or ()) or None,
        "blending": getattr(image_layer, "blending", "translucent"),
    }
    if bool(params.get("replace")):
        image_layer.data = out
        if bounds is not None:
            image_layer.affine = spatial_kwargs["affine"]
            image_layer.metadata = out_metadata
        target = image_layer
    else:
        suffix = f"in_{mask_layer.name}" if keep else f"without_{mask_layer.name}"
        kwargs = {k: v for k, v in display.items() if v is not None}
        if type(image_layer).__name__ == "Labels":
            target = viewer.add_labels(
                out, name=f"{image_layer.name}_{suffix}", metadata=out_metadata, **spatial_kwargs,
            )
        else:
            target = viewer.add_image(
                out, name=f"{image_layer.name}_{suffix}", metadata=out_metadata, **spatial_kwargs, **kwargs,
            )
    notify(
        f"“{image_layer.name}”: voxels in label(s) {what} of “{mask_layer.name}” {action} "
        f"({n_region:,} voxels in the region"
        + (f", margin {margin:+g} mm" if margin else "")
        + f"); the others set to {filled}"
        + (f"; cropped to {tuple(int(v) for v in out.shape)}" if bounds is not None else "")
        + "."
    )
    return target


def _label_display(viewer: Any, layer: Any, label_id: int) -> str:
    """``"3: Left ICA"`` when the label has a name (given by hand, or the schema's), ``"3"`` when not."""
    try:
        from nvitk.gui.labels.catalog import label_name

        name = label_name(layer, int(label_id))
        if name:
            return f"{int(label_id)} — {name}"
    except Exception:  # noqa: BLE001 (an unnamed label is still a usable row)
        pass
    return str(int(label_id))


def _run_mask_comparison(
    tool_id: str,
    layer: Any,
    viewer: Any,
    data: Any,
    label_ids: list[int] | None,
    *,
    params: dict[str, Any],
) -> None:
    """Compare the active mask against a reference mask, label by label.

    Both maps are carried through whole and reduced per label here, rather than
    the active one being reduced up front: comparing one label of the prediction
    against *every* label of the reference is what made a perfect segmentation
    score 0.87, and binarising both sides is what made a segmentation with every
    label wrong score 1.0.
    """
    from nvitk.measure.surface import surface_metrics
    from nvitk.measure.voxel import label_ids_present, multilabel_metrics, voxel_metrics

    ref_name = str(params.get("reference_layer") or "").strip()
    ref_img, mask_img = _reference_and_mask_images(viewer, layer, ref_name, data)
    ref_label_name = getattr(_resolve_layer(viewer, ref_name), "name", ref_name)

    ids = [int(i) for i in (label_ids or [])] or label_ids_present(ref_img, mask_img)
    metrics = _COMPARISON_METRICS.get(tool_id)

    def _row(label: int | None) -> dict[str, float]:
        """One metric row, for a single label or for the whole foreground."""
        if tool_id == "surface_metrics":
            return {
                k: round(float(v), 6)
                for k, v in surface_metrics(ref_img, mask_img, label=label).items()
            }
        return {
            k: round(float(v), 6)
            for k, v in voxel_metrics(ref_img, mask_img, metrics=metrics, label=label).items()
        }

    subtitle = f"{getattr(layer, 'name', 'active')} vs {ref_label_name}"
    if len(ids) <= 1:
        # One label (or a plain binary mask): the flat table is the whole story.
        only = ids[0] if ids else None
        payload = _row(only)
        note = "" if only is None else f"Label {_label_display(viewer, layer, only)}"
        _notify_results(viewer, _tool_label(tool_id), payload, subtitle=subtitle, note=note)
        return

    rows: dict[str, dict[str, float]] = {}
    row_labels: dict[str, int] = {}
    for lid in ids:
        key = _label_display(viewer, layer, lid)
        rows[key] = _row(lid)
        row_labels[key] = int(lid)
    columns = list(next(iter(rows.values())).keys())
    # Ratios only. The mean of a confusion count across labels ("average TP")
    # is not a quantity anyone reports, and printing 105.333333 under a column
    # of integers just makes the table harder to read.
    from nvitk.gui.viz.results_window import COUNT_METRICS

    per_label_rows = list(rows.values())
    rows["macro average"] = {
        c: ("" if c in COUNT_METRICS
            else round(sum(r[c] for r in per_label_rows) / len(per_label_rows), 6))
        for c in columns
    }
    rows["foreground (any label)"] = _row(None)
    note = (
        "Each label is scored against the same label id in the reference. "
        "'foreground' ignores label identity — it only asks whether the right "
        "voxels were segmented at all, so it reads high even when every label is wrong."
    )
    _notify_results(
        viewer,
        _tool_label(tool_id),
        rows,
        subtitle=subtitle,
        row_header="Label",
        note=note,
        label_layer=layer,
        row_labels=row_labels,
    )


def _tool_label(tool_id: str) -> str:
    """The registry's human label for *tool_id*, falling back to the id."""
    try:
        spec = tool_by_id(tool_id)
        return str(getattr(spec, "label", "") or tool_id)
    except Exception:  # noqa: BLE001
        return tool_id


def _notify_results(
    viewer: Any,
    title: str,
    payload: Any,
    *,
    subtitle: str = "",
    row_header: str = "",
    note: str = "",
    label_layer: Any = None,
    row_labels: dict[str, int] | None = None,
) -> None:
    """Show *payload* in the results window and log the same thing as text.

    Both, deliberately: the window is where you read a table, the log is where
    you find what a run produced an hour later. A per-label table names the layer
    measured and each row's label id (*label_layer*, *row_labels*), so the window
    can colour those labels by a measured column.
    """
    from nvitk.gui.viz.results_window import show_results

    try:
        text = show_results(
            viewer, title, payload, subtitle=subtitle, row_header=row_header, note=note,
            label_layer=label_layer if row_labels else None, row_labels=row_labels,
        )
    except Exception:  # noqa: BLE001 (a window failure must not lose the numbers)
        text = _format_metrics(payload) if isinstance(payload, dict) else str(payload)
    notify(text)


def _run_eicab_postprocess(viewer: Any, layer: Any, params: dict[str, Any]) -> None:
    """Stage 1's eICAB post-process on *layer* (a label map) against the reference TOF layer: the CW
    pp layer, and with the distal growth also the WB pp layer (A2 / M2 split off), as in stage 1."""
    import json

    import numpy as numpy_host  # module ``np`` may be a CuPy proxy via ``setup(globals())``

    from nvitk.gui.core.spatial import layer_spatial_kwargs
    from nvitk.pipes.neurovasq.util.eicab.eicab_postprocess import postprocess_eicab_variants

    tof_layer = _resolve_layer(viewer, str(params.get("reference_layer") or ""))
    tof_img = layer_to_image(tof_layer)
    lab_img = layer_to_image(layer)
    labels = numpy_host.rint(to_numpy(lab_img.data)).astype(numpy_host.int32)
    intensity = to_numpy(tof_img.data).astype(numpy_host.float64, copy=False)
    if labels.shape != intensity.shape:
        raise ValueError(f"Label layer {labels.shape} and TOF layer {intensity.shape} are not on one grid.")
    ids = lambda key, default: parse_label_ids(str(params.get(key) or default)) or parse_label_ids(default)  # noqa: E731
    notify("Running the eICAB post-process…")
    masks, summary = postprocess_eicab_variants(
        intensity, labels, affine=lab_img.affine if lab_img.affine is not None else tof_img.affine,
        remove_ids=(17, 18) if bool(params.get("eicab_pp_remove_acha", True)) else (),
        resegment=bool(params.get("eicab_pp_resegment", True)), extend=bool(params.get("eicab_pp_extend", True)),
        loop_fill=bool(params.get("eicab_pp_loop_fill", True)),
        distal=bool(params.get("eicab_pp_distal", True)),
        aca_guard=bool(params.get("eicab_pp_aca_guard", True)), siphon=bool(params.get("eicab_pp_siphon", True)),
        distal_ids=ids("eicab_pp_distal_ids", "5,6,7,8,13,14,15,16"),
        ica_ids=ids("eicab_pp_icas", "1,2"),
    )
    masks = {k: to_numpy(v).astype(numpy_host.int32) for k, v in masks.items()}
    kw = layer_spatial_kwargs(layer)
    base = getattr(layer, "name", "labels")
    for kind in ("cw", "wb"):
        if kind not in masks:
            continue
        pp_layer = viewer.add_labels(masks[kind], name=f"{base} {kind.upper()}_pp", opacity=0.7,
                                     visible=kind == ("wb" if "wb" in masks else "cw"), **kw)
        try:  # name the post-process's own labels (A2 / M2) like the eICAB ones
            from nvitk.gui.labels.catalog import LABEL_NAMES_KEY
            from nvitk.pipes.neurovasq.labels import EICAB_ID_TO_NAME

            meta = dict(pp_layer.metadata or {})
            meta[LABEL_NAMES_KEY] = {int(k): v for k, v in EICAB_ID_TO_NAME.items() if int(k) > 0}
            pp_layer.metadata = meta
        except Exception:  # noqa: BLE001 (names are cosmetic)
            pass
    ext = (summary.get("extension") or {}).get("labels", {})
    dist = ((summary.get("wb") or {}).get("distal_growth") or {}).get("labels", {})
    sip = (summary.get("cw") or {}).get("siphon_correction") or {}
    rows: dict[str, dict[str, Any]] = {}
    present = {int(v) for v in numpy_host.unique(labels) if v > 0}
    for m in masks.values():
        present |= {int(v) for v in numpy_host.unique(m) if v > 0}
    for lid in sorted(present):
        n0 = int((labels == lid).sum())
        row: dict[str, Any] = {"voxels before": n0}
        for kind, m in masks.items():
            n1 = int((m == lid).sum())
            row[f"{kind.upper()}_pp voxels"] = n1
            row[f"{kind.upper()}_pp change %"] = round(100.0 * (n1 - n0) / n0, 1) if n0 else None
        e = ext.get(str(lid))
        if e:
            row.update({"extension mm": e.get("length_mm"), "extension stop": e.get("stop"),
                        "reached floor": e.get("reached_floor")})
        dg = dist.get(str(lid))
        if dg:
            row["distal growth mm³"] = dg.get("volume_added_mm3", 0)
        sp_ = sip.get(str(lid))
        if sp_:
            row.update({"β₁ before siphon": sp_["genus_before"]["beta1"], "β₁ after": sp_["genus_after"]["beta1"],
                        "siphon cuts": sp_.get("loops_cut"), "cut mm³": sp_.get("cut_mm3")})
        rows[f"label {lid}"] = row
    out_dir = str(params.get("output_dir") or "").strip()
    note = ""
    if out_dir:
        from nvitk.io import imsave

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for kind, m in masks.items():
            imsave(out / f"eicab_{kind.upper()}_pp.nii.gz", m, metadata=dict(lab_img.metadata or {}))
        (out / "eicab_postprocess.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        note = f"Written to {out}"
    _notify_results(viewer, _tool_label("seg_eicab_postprocess"), rows, subtitle=getattr(layer, "name", ""),
                    row_header="label", note=note)


def _add_siphon_layers(viewer: Any, layer: Any, result: dict[str, Any], ids: list[int]) -> None:
    """The siphon correction's outputs as layers on *layer*'s grid: the corrected label map, every
    voxel the correction removed (pretess and cuts) and the corrected centerlines."""
    import numpy as numpy_host  # module ``np`` may be a CuPy proxy via ``setup(globals())``

    from nvitk.gui.core.spatial import layer_spatial_kwargs

    kw = layer_spatial_kwargs(layer)
    base = getattr(layer, "name", "vessels")
    corrected = to_numpy(result["vessel_mask_corrected"]).astype(numpy_host.int32)
    viewer.add_labels(corrected, name=f"{base} siphon-corrected", opacity=0.7, **kw)
    removed = to_numpy(result.get("cleared_bridge_region_mask"))
    if removed.size and removed.any():
        viewer.add_labels(removed.astype(numpy_host.int32), name=f"{base} siphon removed voxels", opacity=0.9, **kw)
    paths = [to_numpy(result["centerlines"][lid]).astype(numpy_host.float32)
             for lid in ids if lid in result.get("centerlines", {})]
    paths = [p for p in paths if len(p) >= 2]
    if paths:
        viewer.add_shapes(paths, shape_type="path", name=f"{base} siphon centerlines", edge_width=0.4,
                          edge_color="#ffd34d", opacity=0.95, **kw)


def _siphon_rows(result: dict[str, Any], ids: list[int]) -> dict[str, dict[str, Any]]:
    """One results-window row per corrected label."""
    rows: dict[str, dict[str, Any]] = {}
    for lid in ids:
        d = (result.get("details") or {}).get(lid)
        if not d:
            continue
        rep = d.get("repair") or {}
        g0, g1 = d.get("genus_before") or {}, d.get("genus_after") or {}
        rows[f"label {lid}"] = {
            "β₁ before": g0.get("beta1"), "β₁ after": g1.get("beta1"),
            "loops cut": rep.get("n_cut_loops"), "loops left": rep.get("unresolved"),
            "pretess voxels": (d.get("pretess") or {}).get("n_removed"),
            "cut mm³": d.get("cut_mm3"), "removed mm³": d.get("removed_mm3"),
            "volume change %": d.get("volume_change_vs_input_pct"),
            "centerline mm": (d.get("centerline") or {}).get("length_mm"),
        }
    summary = result.get("summary") or {}
    if summary.get("asymmetry_change_pct") is not None:
        rows["|ΔL − ΔR| volume %"] = {"volume change %": summary["asymmetry_change_pct"]}
    return rows


def _run_measure_per_label(
    tool_id: str,
    layer: Any,
    viewer: Any,
    data: np.ndarray,
    label_ids: list[int],
    *,
    params: dict[str, Any],
) -> None:
    """Run a measure tool once per label id and log each result."""
    if not gpu_enabled():
        data = as_backend_array(to_numpy(data))
    rows: dict[str, dict[str, float]] = {}
    row_labels: dict[str, int] = {}
    for lid in label_ids:
        proc, _ = prepare_layer_data(data, target_mode="label", label_ids=[lid])
        img = layer_to_image(layer, proc)
        key = _label_display(viewer, layer, lid)
        rows[key] = _measure_row(tool_id, img, layer, viewer, params)
        row_labels[key] = int(lid)
    _notify_results(
        viewer,
        _tool_label(tool_id),
        rows,
        subtitle=getattr(layer, "name", ""),
        row_header="Label",
        label_layer=layer,
        row_labels=row_labels,
    )


def _measure_row(
    tool_id: str,
    img: Image,
    layer: Any,
    viewer: Any,
    params: dict[str, Any],
) -> dict[str, float]:
    """Run the measurement tool named *tool_id* on *img* and return its metrics.

    A mapping rather than a preformatted line, so a per-label sweep can be laid
    out as one table with aligned columns instead of a stack of sentences.
    """
    if tool_id == "volume_mm3":
        from nvitk.measure.volume import volume_mm3

        return {"volume_mm3": round(float(volume_mm3(img)), 6)}
    if tool_id == "volume_cc":
        from nvitk.measure.volume import volume_cc

        v = float(volume_cc(img))
        return {"volume_cc": round(v, 6), "volume_mm3": round(v * 1000.0, 6)}
    if tool_id == "masked_stats":
        from nvitk.measure.intensity import masked_stats

        ref_name = str(params.get("reference_layer") or "").strip()
        intensity, mask_img = _reference_and_mask_images(
            viewer, layer, ref_name, img.data
        )
        stats = masked_stats(intensity, mask_img)
        return {k: round(float(v), 6) for k, v in stats.items()}
    if tool_id == "integrated_intensity":
        from nvitk.measure.radiomics import integrated_intensity

        ref_name = str(params.get("reference_layer") or "").strip()
        intensity, mask_img = _reference_and_mask_images(
            viewer, layer, ref_name, img.data
        )
        return {
            "integrated_intensity": round(float(integrated_intensity(intensity, mask_img)), 6)
        }
    if tool_id == "suv_stats":
        from nvitk.measure.suv import suv_stats

        ref_name = str(params.get("reference_layer") or "").strip()
        kw = _suv_stats_kwargs(params)
        if ref_name:
            pet, mask_img = _reference_and_mask_images(viewer, layer, ref_name, img.data)
            stats = suv_stats(pet, mask_img, **kw)
        else:
            stats = suv_stats(img, img, **kw)
        return {k: round(float(v), 6) for k, v in stats.items()}
    # Mask-vs-mask comparisons never reach here: they go through
    # _run_mask_comparison, which reduces *both* label maps to the same label
    # instead of scoring one label of the prediction against the whole reference.
    raise ValueError(f"Per-label measure not supported for {tool_id}")


def parse_label_ids(text: str) -> list[int]:
    """Parse a comma/semicolon/whitespace-separated label-id string into a list of ints."""
    if not text or not str(text).strip():
        return []
    parts = re.split(r"[,;\s]+", str(text).strip())
    return [int(p) for p in parts if p]


def log_tool_failure(exc: BaseException) -> None:
    """Log exception message and full traceback to the GUI log panel."""
    import traceback

    gui_log(f"Tool failed: {exc}", error=True)
    gui_log(traceback.format_exc(), error=True)


def notify(message: str, *, error: bool = False) -> None:
    """Log *message* to the GUI log panel and show it as a Napari notification (error or info),
    silently ignoring failures if Napari's notification API is unavailable."""
    gui_log(message, error=error)
    from nvitk.gui.core.main_thread import call_on_main, on_main_thread

    if not on_main_thread():
        # Napari's notifications build widgets: from a background tool, show it on the GUI thread.
        call_on_main(_show_notification, message, error)
        return
    _show_notification(message, error)


def _show_notification(message: str, error: bool) -> None:
    try:
        if error:
            from napari.utils.notifications import show_error

            show_error(message)
        else:
            from napari.utils.notifications import show_info

            show_info(message.splitlines()[0] if "\n" in message else message)
    except Exception:
        pass
