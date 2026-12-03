"""Napari 4D-flow particle traces (VMTK streamlines / pathlines), phase-synced Vectors lines,
or the particles themselves moving through the cardiac cycle.

Tracing is :func:`nvitk.vmtk.flow.trace_flow` (VMTK's temporal stream tracer, physical units):
streamlines of the frozen phase under the dims slider, or pathlines released at that phase and
advected periodically through the cardiac cycle. Every phase's traces are cached, so scrubbing and
playback only re-draw.

The particle display replays the pathlines of every release phase together: each phase releases one
cohort at the seeds, and a particle sits wherever its pathline is ``(t - release) mod cycle``
seconds after release, so the stream loops seamlessly over the periodic cycle (the hemodynamics
animation's look: spheres coloured by speed with fading trails).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

import numpy as np

from nvitk.core.array import as_backend_array, to_numpy
from nvitk.gui.core.spatial import layer_affine, layer_spacing
from nvitk.gui.viz.layers import (
    _install_phase_dims,
    _move_time_axis_last,
    _repair_time_dim_range,
    _time_axis_index_from_layer,
    _time_index_from_viewer,
)
from nvitk.measure.hemodynamics import velocity_mm_s_from_phases
from nvitk.vmtk.flow import (
    COLOR_METRICS,
    INTEGRATION_DIRECTIONS,
    SEED_MODES,
    TRACE_MODES,
    ColorMetric,
    FlowTrace,
    FlowTraceParams,
    trace_flow,
    vertex_scalars,
)

FLOW_TRACES_LAYER = "Flow traces (VMTK)"

COLORMAP_CHOICES = ("turbo", "viridis", "plasma", "inferno", "magma", "cividis", "coolwarm", "hsv")


def _unique_layer_name(viewer: Any, base: str = FLOW_TRACES_LAYER) -> str:
    """Return *base* or ``base (N)`` so each tool run gets a distinct layer name."""
    existing = {str(getattr(lyr, "name", "")) for lyr in viewer.layers}
    if base not in existing:
        return base
    n = 2
    while f"{base} ({n})" in existing:
        n += 1
    return f"{base} ({n})"


@dataclass
class FlowTraceCache:
    """Velocity field, trace settings and the per-phase trace cache."""

    velocity: np.ndarray
    mask: np.ndarray
    spacing: tuple[float, float, float]
    params: FlowTraceParams
    n_time: int
    edge_width: float
    opacity: float
    colormap: str
    color_metric: ColorMetric
    per_vertex_color: bool
    speed_lo: float
    speed_hi: float
    _frames: dict[int, tuple[list[np.ndarray], list]] = field(default_factory=dict, repr=False)
    _traces: dict[int, list[FlowTrace]] = field(default_factory=dict, repr=False)


def _global_speed_limits(velocity: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """2nd/98th percentile speed within *mask* across the whole field (fixed speed colouring)."""
    mag = np.linalg.norm(velocity.astype(np.float64), axis=-1)
    roi = mask > 0
    vals = mag[roi] if (mag.ndim == 4 and roi.any()) else mag.ravel()
    if vals.size == 0:
        return (0.0, 1.0)
    lo, hi = float(np.percentile(vals, 2.0)), float(np.percentile(vals, 98.0))
    return (lo, hi if hi > lo else lo + 1.0)


def _scalar_to_rgba(values: np.ndarray, lo: float, hi: float, cmap_name: str) -> np.ndarray:
    """Map scalars to RGBA through a Matplotlib colormap."""
    import matplotlib
    import matplotlib.colors as mcolors

    cmap = matplotlib.colormaps[str(cmap_name or "turbo")]
    return np.asarray(cmap(mcolors.Normalize(vmin=float(lo), vmax=float(hi))(values)), dtype=np.float32)


def _scalar_limits(cache: FlowTraceCache, scalars: list[np.ndarray]) -> tuple[float, float]:
    metric = str(cache.color_metric)
    if metric == "fixed":
        return (0.0, 1.0)
    if metric == "speed":
        return (cache.speed_lo, cache.speed_hi)
    flat = np.concatenate([s for s in scalars if s.size]) if scalars else np.array([])
    if flat.size == 0:
        return (0.0, 1.0)
    lo, hi = float(np.percentile(flat, 2.0)), float(np.percentile(flat, 98.0))
    return (lo, hi if hi > lo else lo + 1.0)


def _paths_and_colors(traces: list[FlowTrace], cache: FlowTraceCache) -> tuple[list[np.ndarray], list]:
    """Display paths (per segment when colouring per vertex) and their RGBA colours."""
    if not traces:
        return [], []
    scalars = vertex_scalars(traces, cache.color_metric, spacing=cache.spacing)
    lo, hi = _scalar_limits(cache, scalars)
    fixed = np.array([0.2, 0.75, 1.0, 1.0], dtype=np.float32)
    paths: list[np.ndarray] = []
    colors: list = []
    for tr, sc in zip(traces, scalars):
        pts = np.asarray(tr.points, dtype=np.float32)
        if len(pts) < 2:
            continue
        if cache.per_vertex_color:
            seg_vals = 0.5 * (sc[:-1] + sc[1:])
            rgba = [fixed] * (len(pts) - 1) if cache.color_metric == "fixed" else list(
                _scalar_to_rgba(seg_vals, lo, hi, cache.colormap))
            for i in range(len(pts) - 1):
                paths.append(pts[i:i + 2])
                colors.append(rgba[i])
        else:
            paths.append(pts)
            colors.append(fixed if cache.color_metric == "fixed"
                          else _scalar_to_rgba(np.array([float(np.mean(sc))]), lo, hi, cache.colormap)[0])
    return paths, colors


def _paths_to_vector_data(paths: list[np.ndarray]) -> np.ndarray:
    """Voxel-space polylines -> Napari vectors ``(N, 2, 3)`` (tail, direction)."""
    tails, dirs = [], []
    for pts in paths:
        p = np.asarray(pts, dtype=np.float64)
        for i in range(len(p) - 1):
            tails.append(p[i])
            dirs.append(p[i + 1] - p[i])
    if not tails:
        return np.zeros((0, 2, 3), dtype=np.float32)
    return np.stack([np.asarray(tails, dtype=np.float32), np.asarray(dirs, dtype=np.float32)], axis=1)


def _vector_colors(paths: list[np.ndarray], colors: list) -> list:
    """One colour per vector segment."""
    out = []
    for p, c in zip(paths, colors):
        out.extend([c] * max(0, len(p) - 1))
    return out


def build_flow_trace_cache(
    ap: np.ndarray,
    rl: np.ndarray,
    fh: np.ndarray,
    mask: np.ndarray,
    *,
    phase_layer: Any = None,
    label_ids: list[int] | None = None,
    trace_mode: str = "streamlines",
    n_seeds: int = 64,
    max_length: float = 35.0,
    stream_seed: int | None = 42,
    integration_direction: str = "forward",
    seed_mode: str = "planar",
    seed_plane_axis: int = 2,
    seed_plane_side: str = "min",
    dt_seconds: float = 1.0,
    min_speed: float = 1.0,
    resample_paths: bool = False,
    resample_spacing_vox: float = 0.5,
    edge_width: float = 0.25,
    opacity: float = 0.55,
    colormap: str = "turbo",
    color_metric: str = "speed",
    per_vertex_color: bool = True,
) -> FlowTraceCache:
    """Velocity (mm/s) from the three phase layers and the trace settings."""
    time_axis = _time_axis_index_from_layer(phase_layer) if phase_layer is not None else -1
    ap_np, rl_np, fh_np = _move_time_axis_last(ap, rl, fh, time_axis=time_axis)
    vx, vy, vz = velocity_mm_s_from_phases(
        as_backend_array(ap_np).astype(np.float64),
        as_backend_array(rl_np).astype(np.float64),
        as_backend_array(fh_np).astype(np.float64),
    )
    velocity = np.stack([to_numpy(v).astype(np.float32) for v in (vx, vy, vz)], axis=-1)
    mask_np = to_numpy(mask)
    if mask_np.ndim != 3 or tuple(mask_np.shape) != tuple(velocity.shape[:3]):
        raise ValueError(
            f"Mask shape {tuple(mask_np.shape)} does not match the phase grid {tuple(velocity.shape[:3])}; "
            "align the mask to the phase grid first."
        )
    sp = layer_spacing(phase_layer) if phase_layer is not None else None
    spacing = tuple(float(s) for s in (sp[:3] if sp is not None and len(sp) >= 3 else (1.0, 1.0, 1.0)))
    mode = "pathlines" if str(trace_mode).strip().lower() == "pathlines" else "streamlines"
    direction = str(integration_direction or "forward").strip().lower()
    metric = str(color_metric or "speed").strip().lower()
    params = FlowTraceParams(
        n_seeds=int(n_seeds),
        max_length=float(max_length),
        stream_seed=int(stream_seed) if stream_seed is not None else None,
        label_ids=tuple(int(x) for x in label_ids) if label_ids else None,
        trace_mode=mode,  # type: ignore[arg-type]
        integration_direction=direction if direction in INTEGRATION_DIRECTIONS else "forward",  # type: ignore[arg-type]
        seed_mode="planar" if str(seed_mode).strip().lower() == "planar" else "volume",
        seed_plane_axis=int(seed_plane_axis),
        seed_plane_side="max" if str(seed_plane_side).strip().lower() == "max" else "min",
        dt_seconds=float(dt_seconds),
        min_speed=float(min_speed),
        resample_paths=bool(resample_paths),
        resample_spacing_vox=float(resample_spacing_vox),
    )
    lo, hi = _global_speed_limits(velocity, mask_np)
    return FlowTraceCache(
        velocity=velocity, mask=mask_np, spacing=spacing, params=params, n_time=int(velocity.shape[3]),
        edge_width=float(edge_width), opacity=float(opacity), colormap=str(colormap or "turbo"),
        color_metric=metric if metric in COLOR_METRICS else "speed",  # type: ignore[arg-type]
        per_vertex_color=bool(per_vertex_color), speed_lo=lo, speed_hi=hi,
    )


def flow_traces_at(cache: FlowTraceCache, time_index: int) -> list[FlowTrace]:
    """The raw VMTK traces of one cardiac phase (cached)."""
    t = int(np.clip(time_index, 0, max(0, cache.n_time - 1)))
    if t not in cache._traces:
        cache._traces[t] = trace_flow(cache.velocity, cache.mask, cache.params, spacing=cache.spacing, time_start=t)
    return cache._traces[t]


def flow_trace_frame(cache: FlowTraceCache, time_index: int) -> tuple[list[np.ndarray], list]:
    """Display paths and RGBA colours for one cardiac phase (cached)."""
    t = int(np.clip(time_index, 0, max(0, cache.n_time - 1)))
    if t not in cache._frames:
        cache._frames[t] = _paths_and_colors(flow_traces_at(cache, t), cache)
    return cache._frames[t]


def precompute_flow_trace_frames(cache: FlowTraceCache) -> None:
    """Trace every cardiac phase up front (makes scrubbing instant)."""
    for t in range(int(cache.n_time)):
        flow_trace_frame(cache, t)


@dataclass
class FlowTracePlayback:
    """Dims-synced flow trace Vectors layer."""

    cache: FlowTraceCache
    phase_layer: Any
    layer: Any
    dims_callback: Callable[[Any], None]


def stop_flow_trace_playback(viewer: Any) -> None:
    """Disconnect the dims hook of the previous flow-trace overlay."""
    state = getattr(viewer, "_nvitk_flow_trace_state", None)
    if state is None:
        return
    try:
        viewer.dims.events.current_step.disconnect(state.dims_callback)
    except Exception:
        pass
    setattr(viewer, "_nvitk_flow_trace_state", None)


def add_animated_flow_traces_layer(
    viewer: Any,
    cache: FlowTraceCache,
    *,
    phase_layer: Any,
    spatial_reference_layer: Any = None,
    name: str = FLOW_TRACES_LAYER,
    initial_time: int = 0,
    sync_dims: bool = True,
) -> FlowTracePlayback:
    """Add the traces as a Vectors layer that follows the dims slider / play bar."""
    stop_flow_trace_playback(viewer)
    spatial_ref = spatial_reference_layer or phase_layer
    t0 = int(np.clip(initial_time, 0, max(0, cache.n_time - 1)))
    paths, colors = flow_trace_frame(cache, t0)
    kwargs: dict[str, Any] = {
        "name": _unique_layer_name(viewer) if name == FLOW_TRACES_LAYER else name,
        "vector_style": "line",
        "length": 1.0,
        "edge_width": cache.edge_width,
        "opacity": cache.opacity,
    }
    aff = layer_affine(spatial_ref)
    if aff is not None:
        kwargs["affine"] = aff
    if paths:
        kwargs["edge_color"] = _vector_colors(paths, colors)
    layer = viewer.add_vectors(_paths_to_vector_data(paths), **kwargs)
    _install_phase_dims(viewer, phase_layer)
    try:
        layer.editable = False
        layer.metadata = {
            "nvitk_flow_traces": {
                "engine": "vmtk",
                "trace_mode": str(cache.params.trace_mode),
                "color_metric": str(cache.color_metric),
                "colormap": str(cache.colormap),
                "speed_lo_mm_s": float(cache.speed_lo),
                "speed_hi_mm_s": float(cache.speed_hi),
            }
        }
    except Exception:
        pass
    try:
        viewer.layers.selection.active = phase_layer
    except Exception:
        pass

    def _on_dims(_event: Any = None) -> None:
        """Show the traces of the viewer's current cardiac phase."""
        if not getattr(layer, "visible", True):
            return
        _repair_time_dim_range(viewer, phase_layer)
        t = _time_index_from_viewer(viewer, phase_layer, cache.n_time)
        p, c = flow_trace_frame(cache, t)
        layer.data = _paths_to_vector_data(p)
        if p:
            layer.edge_color = _vector_colors(p, c)

    if sync_dims:
        viewer.dims.events.current_step.connect(_on_dims)
    playback = FlowTracePlayback(cache=cache, phase_layer=phase_layer, layer=layer, dims_callback=_on_dims)
    setattr(viewer, "_nvitk_flow_trace_state", playback)
    return playback


# Particles: the pathlines replayed as moving points

DISPLAY_MODES: tuple[str, ...] = ("lines", "particles", "both")
FLOW_PARTICLES_LAYER = "Flow particles (VMTK)"
PARTICLE_DOCK_OBJECT_NAME = "nvitk_flow_particles_dock"
#: Trail dots sit this fraction of the cardiac cycle apart.
TRAIL_SPACING_CYCLE = 1.0 / 60.0
#: Playback timer interval (ms), about 30 frames per second.
_TICK_MS = 33


@dataclass
class ParticleTracks:
    """Every release phase's pathlines, flattened for vectorised position look-ups.

    Track ``k`` was released ``release[k]`` seconds into the cycle; its samples
    ``start[k]..stop[k]`` (inclusive) lie ``age_first[k]..age_last[k]`` seconds after that release.
    ``keys`` is ``k * stride + age`` and therefore sorted, so a single ``searchsorted`` finds the
    segment of every particle at once.
    """

    keys: np.ndarray
    points: np.ndarray
    scalars: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    release: np.ndarray
    age_first: np.ndarray
    age_last: np.ndarray
    stride: float
    period: float
    dt: float
    n_time: int
    lo: float
    hi: float
    colormap: str
    color_metric: str

    @property
    def n_tracks(self) -> int:
        return int(len(self.start))


def build_particle_tracks(cache: FlowTraceCache) -> ParticleTracks:
    """Flatten the pathlines released at every cardiac phase (traced on demand, cached).

    One cohort of particles leaves the seeds at each phase; replayed together they form a
    continuous, looping stream through the periodic cycle.
    """
    dt = max(float(cache.params.dt_seconds), 1e-6)
    n_time = int(cache.n_time)
    pts_l, sc_l, age_l, rel_l, start_l, stop_l = [], [], [], [], [], []
    n = 0
    all_scalars: list[np.ndarray] = []
    for r in range(n_time):
        traces = flow_traces_at(cache, r)
        scalars = vertex_scalars(traces, cache.color_metric, spacing=cache.spacing)
        all_scalars.extend(scalars)
        for tr, sc in zip(traces, scalars):
            age = float(tr.release_offset) + np.asarray(tr.time, dtype=np.float64)
            # strictly increasing ages (searchsorted needs them sorted)
            keep = np.concatenate([[True], age[1:] > np.maximum.accumulate(age)[:-1] + 1e-9])
            if int(keep.sum()) < 2:
                continue
            pts_l.append(np.asarray(tr.points, dtype=np.float32)[keep])
            sc_l.append(np.asarray(sc, dtype=np.float64)[keep])
            age_l.append(age[keep])
            rel_l.append(r * dt)
            start_l.append(n)
            n += int(keep.sum())
            stop_l.append(n - 1)
    lo, hi = _scalar_limits(cache, all_scalars)
    period = n_time * dt
    if not pts_l:
        empty = np.zeros(0)
        return ParticleTracks(
            keys=empty, points=np.zeros((0, 3), np.float32), scalars=empty, start=empty.astype(np.int64),
            stop=empty.astype(np.int64), release=empty, age_first=empty, age_last=empty, stride=1.0,
            period=period, dt=dt, n_time=n_time, lo=lo, hi=hi, colormap=cache.colormap,
            color_metric=str(cache.color_metric),
        )
    age_first = np.array([a[0] for a in age_l])
    age_last = np.array([a[-1] for a in age_l])
    stride = float(np.max(age_last)) + 1.0
    keys = np.concatenate([k * stride + a for k, a in enumerate(age_l)])
    return ParticleTracks(
        keys=keys, points=np.concatenate(pts_l), scalars=np.concatenate(sc_l),
        start=np.asarray(start_l, np.int64), stop=np.asarray(stop_l, np.int64), release=np.asarray(rel_l),
        age_first=age_first, age_last=age_last, stride=stride, period=period, dt=dt, n_time=n_time,
        lo=lo, hi=hi, colormap=cache.colormap, color_metric=str(cache.color_metric),
    )


def particle_positions(
    tracks: ParticleTracks, t_cycle: float, *, trail_dots: int = 0, trail_spacing: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Particles alive at *t_cycle* seconds into the cycle: voxel positions ``(N, 3)``, colouring
    scalar ``(N,)`` and trail level ``(N,)`` (0 = the particle, ``j`` = ``j`` dots behind).

    A track released at ``r`` is ``(t - r) mod period`` seconds old, plus whole periods while its
    pathline lasts longer than a cycle.
    """
    if tracks.n_tracks == 0:
        return np.zeros((0, 3), np.float32), np.zeros(0), np.zeros(0, np.int64)
    period = float(tracks.period)
    spacing = float(trail_spacing) if trail_spacing is not None else TRAIL_SPACING_CYCLE * period
    n_wrap = int(np.ceil(float(np.max(tracks.age_last)) / period)) + 1
    levels = np.arange(max(0, int(trail_dots)) + 1)
    base = np.mod(float(t_cycle) - tracks.release, period)
    ages = (base[None, None, :] + period * np.arange(n_wrap)[:, None, None]
            - spacing * levels[None, :, None])
    valid = (ages >= tracks.age_first[None, None, :]) & (ages <= tracks.age_last[None, None, :])
    _w, j, k = np.nonzero(valid)
    if len(k) == 0:
        return np.zeros((0, 3), np.float32), np.zeros(0), np.zeros(0, np.int64)
    a = ages[valid]
    q = k * tracks.stride + a
    i = np.searchsorted(tracks.keys, q, side="right") - 1
    i = np.clip(i, tracks.start[k], tracks.stop[k] - 1)
    k0, k1 = tracks.keys[i], tracks.keys[i + 1]
    f = np.clip((q - k0) / np.maximum(k1 - k0, 1e-12), 0.0, 1.0)
    pos = tracks.points[i] * (1.0 - f)[:, None] + tracks.points[i + 1] * f[:, None]
    sc = tracks.scalars[i] * (1.0 - f) + tracks.scalars[i + 1] * f
    order = np.argsort(-j, kind="stable")  # trail first, particles drawn on top
    return pos[order].astype(np.float32), sc[order], j[order]


def particle_style(
    tracks: ParticleTracks, scalars: np.ndarray, levels: np.ndarray, *, size: float, trail_dots: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-point sizes and RGBA: trail dots shrink and fade behind each particle."""
    n_lv = max(1, int(trail_dots))
    frac = np.asarray(levels, dtype=np.float64) / n_lv
    sizes = float(size) * (1.0 - 0.55 * frac)
    if tracks.color_metric == "fixed" or len(scalars) == 0:
        rgba = np.tile(np.array([0.2, 0.75, 1.0, 1.0], np.float32), (len(scalars), 1))
    else:
        rgba = _scalar_to_rgba(np.asarray(scalars), tracks.lo, tracks.hi, tracks.colormap)
    rgba = np.array(rgba, dtype=np.float32, copy=True)
    rgba[:, 3] = (1.0 - 0.8 * frac).astype(np.float32)
    return sizes.astype(np.float32), rgba


def _push_particles(layer: Any, pos: np.ndarray, sizes: np.ndarray, rgba: np.ndarray) -> None:
    """Replace a Points layer's points, sizes and colours with one redraw."""
    with layer.events.blocker_all():
        layer.data = pos
        if len(pos):
            layer.size = sizes
            layer.face_color = rgba
    layer.refresh()


def add_flow_particles_layer(
    viewer: Any,
    tracks: ParticleTracks,
    *,
    spatial_reference_layer: Any,
    name: str = FLOW_PARTICLES_LAYER,
    t_cycle: float = 0.0,
    size: float = 1.0,
    trail_dots: int = 4,
) -> Any:
    """A Points layer (spherical shading) showing the particles at *t_cycle*."""
    from nvitk.gui.core.spatial import layer_spatial_kwargs

    pos, sc, lv = particle_positions(tracks, t_cycle, trail_dots=trail_dots)
    sizes, rgba = particle_style(tracks, sc, lv, size=size, trail_dots=trail_dots)
    kwargs: dict[str, Any] = {
        "name": _unique_layer_name(viewer, name),
        "ndim": 3,
        "border_width": 0.0,
        "shading": "spherical",
    }
    kwargs.update(layer_spatial_kwargs(spatial_reference_layer, ndim=3))
    if len(pos):
        kwargs["size"] = sizes
        kwargs["face_color"] = rgba
    layer = viewer.add_points(pos, **kwargs)
    try:
        layer.editable = False
        layer.metadata = {
            "nvitk_flow_particles": {
                "engine": "vmtk",
                "n_tracks": int(tracks.n_tracks),
                "period_s": float(tracks.period),
                "color_metric": str(tracks.color_metric),
                "colormap": str(tracks.colormap),
                "color_lo": float(tracks.lo),
                "color_hi": float(tracks.hi),
            }
        }
    except Exception:
        pass
    return layer


@lru_cache(maxsize=1)
def _qt_playback_classes():
    """The Qt playback controller and its panel (built lazily: Qt is optional for the model)."""
    from qtpy.QtCore import QElapsedTimer, QObject, Qt, QTimer, Signal
    from qtpy.QtWidgets import (
        QCheckBox,
        QDoubleSpinBox,
        QFormLayout,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QSlider,
        QSpinBox,
        QVBoxLayout,
        QWidget,
    )

    class FlowParticlePlayback(QObject):
        """Loops the particles through the cardiac cycle on a timer, optionally moving the
        viewer's cardiac-phase slider along (and following it while paused)."""

        time_changed = Signal(float)
        playing_changed = Signal(bool)

        def __init__(self, viewer: Any, tracks: ParticleTracks, layer: Any, phase_layer: Any, *,
                     t_cycle: float = 0.0, cycle_seconds: float = 4.0, size: float = 1.0,
                     trail_dots: int = 4, sync_dims: bool = True, parent: Any = None) -> None:
            super().__init__(parent)
            self.viewer = viewer
            self.tracks = tracks
            self.layer = layer
            self.phase_layer = phase_layer
            self.t = float(t_cycle) % max(tracks.period, 1e-9)
            self.cycle_seconds = max(float(cycle_seconds), 0.05)
            self.size = float(size)
            self.trail_dots = int(trail_dots)
            self.sync_dims = bool(sync_dims)
            self._driving = False
            self._stopped = False
            self._timer = QTimer(self)
            self._timer.setInterval(_TICK_MS)
            self._timer.timeout.connect(self._tick)
            self._clock = QElapsedTimer()
            viewer.dims.events.current_step.connect(self._on_dims)
            viewer.layers.events.removed.connect(self._on_layer_removed)

        # state

        def playing(self) -> bool:
            return (not self._stopped) and self._timer.isActive()

        def phase(self) -> float:
            """Fractional cardiac phase of the current time."""
            return self.t / self.tracks.dt

        def set_playing(self, on: bool) -> None:
            if self._stopped:
                return
            if on and not self._timer.isActive():
                self._clock.start()
                self._timer.start()
            elif not on and self._timer.isActive():
                self._timer.stop()
            self.playing_changed.emit(bool(on))

        def set_time(self, t_cycle: float) -> None:
            self.t = float(t_cycle) % max(self.tracks.period, 1e-9)
            self.render()

        def set_size(self, size: float) -> None:
            self.size = float(size)
            self.render()

        def set_trail(self, dots: int) -> None:
            self.trail_dots = int(dots)
            self.render()

        def set_cycle_seconds(self, seconds: float) -> None:
            self.cycle_seconds = max(float(seconds), 0.05)

        def set_sync_dims(self, on: bool) -> None:
            self.sync_dims = bool(on)
            if on:
                self._follow_dims_to_time()

        def stop(self) -> None:
            """Stop for good: timer off, viewer hooks disconnected."""
            if self._stopped:
                return
            self._stopped = True
            try:
                self._timer.stop()
            except RuntimeError:
                pass
            for emitter, cb in ((self.viewer.dims.events.current_step, self._on_dims),
                                (self.viewer.layers.events.removed, self._on_layer_removed)):
                try:
                    emitter.disconnect(cb)
                except Exception:
                    pass
            self.playing_changed.emit(False)

        # drawing

        def render(self) -> None:
            if self._stopped or not getattr(self.layer, "visible", True):
                self.time_changed.emit(self.t)
                return
            pos, sc, lv = particle_positions(self.tracks, self.t, trail_dots=self.trail_dots)
            sizes, rgba = particle_style(self.tracks, sc, lv, size=self.size, trail_dots=self.trail_dots)
            _push_particles(self.layer, pos, sizes, rgba)
            self.time_changed.emit(self.t)
            if self.sync_dims:
                self._follow_dims_to_time()

        def _tick(self) -> None:
            if self._stopped:
                return
            elapsed = self._clock.restart() / 1000.0
            self.t = (self.t + elapsed * self.tracks.period / self.cycle_seconds) % self.tracks.period
            self.render()

        # the viewer's cardiac-phase slider

        def _time_axis(self) -> int | None:
            if self.phase_layer is None or int(getattr(self.phase_layer.data, "ndim", 0)) <= 3:
                return None
            ax = int(_time_axis_index_from_layer(self.phase_layer))
            return ax if ax < len(self.viewer.dims.current_step) else None

        def _follow_dims_to_time(self) -> None:
            """Move the cardiac-phase slider to the phase the particles are in."""
            ax = self._time_axis()
            if ax is None:
                return
            phase = int(np.floor(self.phase() + 1e-9)) % self.tracks.n_time
            if int(self.viewer.dims.current_step[ax]) == phase:
                return
            self._driving = True
            try:
                _repair_time_dim_range(self.viewer, self.phase_layer)
                self.viewer.dims.set_current_step(ax, phase)
            finally:
                self._driving = False

        def _on_dims(self, _event: Any = None) -> None:
            """While paused, scrubbing the cardiac-phase slider moves the particles to that phase."""
            try:
                if self._driving or self._stopped or self._timer.isActive() or not self.sync_dims:
                    return
            except RuntimeError:  # the Qt side is gone (viewer closing)
                return
            ax = self._time_axis()
            if ax is None:
                return
            phase = _time_index_from_viewer(self.viewer, self.phase_layer, self.tracks.n_time)
            if int(np.floor(self.phase() + 1e-9)) != phase:
                self.t = phase * self.tracks.dt
                self.render()

        def _on_layer_removed(self, event: Any = None) -> None:
            if getattr(event, "value", None) is self.layer:
                self.stop()

    class FlowParticlePanel(QWidget):
        """Play / pause, cycle position, speed, size and trail of a particle playback."""

        def __init__(self, playback: FlowParticlePlayback, parent: Any = None) -> None:
            super().__init__(parent)
            self.playback = playback
            playback.setParent(self)
            tr = playback.tracks
            root = QVBoxLayout(self)
            root.setContentsMargins(6, 6, 6, 6)
            row = QHBoxLayout()
            self.play_button = QPushButton("▶ Play")
            self.play_button.setCheckable(True)
            self.play_button.toggled.connect(self._on_play_toggled)
            row.addWidget(self.play_button)
            self.slider = QSlider(Qt.Horizontal)
            self.slider.setRange(0, 1000)
            self.slider.valueChanged.connect(self._on_slider)
            row.addWidget(self.slider, 1)
            root.addLayout(row)
            self.time_label = QLabel()
            root.addWidget(self.time_label)
            form = QFormLayout()
            self.cycle_spin = QDoubleSpinBox()
            self.cycle_spin.setRange(0.25, 120.0)
            self.cycle_spin.setSingleStep(0.5)
            self.cycle_spin.setSuffix(" s")
            self.cycle_spin.setValue(playback.cycle_seconds)
            self.cycle_spin.setToolTip("Screen time one cardiac cycle takes to play (slow motion).")
            self.cycle_spin.valueChanged.connect(playback.set_cycle_seconds)
            form.addRow("One cycle plays in", self.cycle_spin)
            self.size_spin = QDoubleSpinBox()
            self.size_spin.setRange(0.05, 20.0)
            self.size_spin.setSingleStep(0.1)
            self.size_spin.setDecimals(2)
            self.size_spin.setValue(playback.size)
            self.size_spin.setToolTip("Particle diameter in world units (mm for scanner-placed layers).")
            self.size_spin.valueChanged.connect(playback.set_size)
            form.addRow("Particle size", self.size_spin)
            self.trail_spin = QSpinBox()
            self.trail_spin.setRange(0, 30)
            self.trail_spin.setValue(playback.trail_dots)
            self.trail_spin.setToolTip("Fading dots behind each particle, 1/60 of a cycle apart.")
            self.trail_spin.valueChanged.connect(playback.set_trail)
            form.addRow("Trail (dots)", self.trail_spin)
            self.sync_box = QCheckBox("Move the cardiac-phase slider along")
            self.sync_box.setChecked(playback.sync_dims)
            self.sync_box.toggled.connect(playback.set_sync_dims)
            form.addRow(self.sync_box)
            root.addLayout(form)
            metric = tr.color_metric if tr.color_metric != "fixed" else "fixed colour"
            unit = {"speed": " mm/s", "integration_time": " s", "arc_length": " mm"}.get(tr.color_metric, "")
            colour = (f"{metric} ({tr.lo:.3g}–{tr.hi:.3g}{unit}, {tr.colormap})"
                      if tr.color_metric != "fixed" else metric)
            info = QLabel(
                f"{tr.n_tracks} pathlines from {tr.n_time} release phases; "
                f"cycle {tr.period:.3g} s. Colour: {colour}."
            )
            info.setWordWrap(True)
            root.addWidget(info)
            root.addStretch(1)
            playback.time_changed.connect(self._on_time_changed)
            playback.playing_changed.connect(self._on_playing_changed)
            self._on_time_changed(playback.t)

        def _on_play_toggled(self, on: bool) -> None:
            self.playback.set_playing(bool(on))

        def _on_playing_changed(self, on: bool) -> None:
            self.play_button.blockSignals(True)
            self.play_button.setChecked(bool(on))
            self.play_button.setText("⏸ Pause" if on else "▶ Play")
            self.play_button.blockSignals(False)

        def _on_slider(self, value: int) -> None:
            if self.playback.playing():
                self.playback.set_playing(False)
            self.playback.set_time(value / 1000.0 * self.playback.tracks.period)

        def _on_time_changed(self, t: float) -> None:
            tr = self.playback.tracks
            self.slider.blockSignals(True)
            self.slider.setValue(int(round(t / max(tr.period, 1e-9) * 1000.0)) % 1001)
            self.slider.blockSignals(False)
            self.time_label.setText(
                f"t = {t:.3f} s of {tr.period:.3g} s · phase {self.playback.phase():.2f} / {tr.n_time}"
            )

    return FlowParticlePlayback, FlowParticlePanel


def stop_flow_particle_playback(viewer: Any) -> None:
    """Stop the previous particle playback (its layer stays, frozen)."""
    state = getattr(viewer, "_nvitk_flow_particle_state", None)
    if state is None:
        return
    try:
        state.stop()
    except Exception:
        pass
    setattr(viewer, "_nvitk_flow_particle_state", None)


def add_animated_flow_particles(
    viewer: Any,
    cache: FlowTraceCache,
    *,
    phase_layer: Any,
    spatial_reference_layer: Any = None,
    initial_time: int = 0,
    size: float = 1.0,
    trail_dots: int = 4,
    cycle_seconds: float = 4.0,
    autoplay: bool = True,
    sync_dims: bool = True,
    show_controls: bool = True,
) -> Any:
    """Particles advected along the pathlines of every release phase, as a looping animation.

    Adds a Points layer and a "Flow particles" dock (play / pause, cycle position, speed, size,
    trail). Returns the playback controller.
    """
    stop_flow_particle_playback(viewer)
    tracks = build_particle_tracks(cache)
    t0 = float(np.clip(initial_time, 0, max(0, cache.n_time - 1))) * tracks.dt
    layer = add_flow_particles_layer(
        viewer, tracks, spatial_reference_layer=spatial_reference_layer or phase_layer,
        t_cycle=t0, size=size, trail_dots=trail_dots,
    )
    _install_phase_dims(viewer, phase_layer)
    try:
        viewer.layers.selection.active = phase_layer
    except Exception:
        pass
    playback_cls, panel_cls = _qt_playback_classes()
    playback = playback_cls(
        viewer, tracks, layer, phase_layer, t_cycle=t0, cycle_seconds=cycle_seconds, size=size,
        trail_dots=trail_dots, sync_dims=sync_dims,
    )
    panel = panel_cls(playback)
    playback.panel = panel
    if show_controls:
        try:
            from nvitk.gui.viz.left_dock import attach_left_inspection_dock

            dock = attach_left_inspection_dock(
                viewer, panel, object_name=PARTICLE_DOCK_OBJECT_NAME, title="Flow particles",
                minimum_width=260, frame=False,
            )
            playback.dock = dock
        except Exception:
            playback.dock = None
    setattr(viewer, "_nvitk_flow_particle_state", playback)
    playback.render()
    if autoplay:
        playback.set_playing(True)
    return playback


__all__ = [
    "COLORMAP_CHOICES",
    "COLOR_METRICS",
    "DISPLAY_MODES",
    "FLOW_PARTICLES_LAYER",
    "FLOW_TRACES_LAYER",
    "PARTICLE_DOCK_OBJECT_NAME",
    "ParticleTracks",
    "SEED_MODES",
    "TRACE_MODES",
    "FlowTraceCache",
    "FlowTracePlayback",
    "add_animated_flow_particles",
    "add_animated_flow_traces_layer",
    "add_flow_particles_layer",
    "build_particle_tracks",
    "build_flow_trace_cache",
    "flow_trace_frame",
    "flow_traces_at",
    "particle_positions",
    "particle_style",
    "precompute_flow_trace_frames",
    "stop_flow_particle_playback",
    "stop_flow_trace_playback",
]
