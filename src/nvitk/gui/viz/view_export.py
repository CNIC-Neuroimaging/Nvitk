"""Right-click export of one view: a PNG of what the pane shows, a GIF of what it can play.

Every view of the central viewport gets the same menu: the three slice views
(:class:`~nvitk.gui.viz.ortho.slice_view.SliceView`) and Napari's main canvas.

* **PNG** - exactly the pane's picture, pixel for pixel: a slice view's canvas pixmap (the
  slice as scaled and zoomed on screen, with its crosshair and overlays), or the main canvas
  rendered at its on-screen size (``viewer.screenshot(canvas_only=True)``).
* **GIF** - when the pane can play: the time points of a 3D+t layer (a slice view steps the
  orthogonal-views time slider, the main canvas Napari's time slider) and, for the main canvas
  in 3D, one turn of the camera around the screen's vertical axis. The view is put back as it
  was afterwards.

The menu opens on a right *click* only: press and release within :data:`CLICK_SLOP_PX` and no
drawing tool on. A right-drag keeps doing what it did (erasing labels, zooming the 3D camera,
moving the crosshair), and while a labeling tool is on a right click stays an eraser dab.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from qtpy.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from qtpy.QtGui import QImage
from qtpy.QtWidgets import QApplication, QFileDialog, QMenu, QWidget

#: A right press and release closer than this (Manhattan, canvas pixels) is a click.
CLICK_SLOP_PX = 4.0
#: One camera turn for the 3D rotation GIF: frames and playback rate (72 x 5 degrees, ~5 s).
ROTATION_FRAMES = 72
ROTATION_FPS = 15.0
#: Playback rate of a main-canvas time GIF (a slice view uses its own cine rate).
TIME_FPS = 8.0
#: Layer modes in which a right click does nothing of its own (the menu may open).
_NAVIGATION_MODES = {"pan_zoom", "transform", "select"}

#: Folder of the last export, offered again by the next dialog.
_last_dir: str | None = None


# files

def safe_name(text: str) -> str:
    """*text* as a file-name fragment (letters, digits, ``._-``)."""
    out = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "")).strip("._")
    return out or "view"


def _ask_path(parent: QWidget | None, caption: str, default_name: str, suffix: str) -> Path | None:
    """A save dialog for one *suffix* (``".png"`` / ``".gif"``); ``None`` when cancelled."""
    global _last_dir
    folder = Path(_last_dir) if _last_dir and Path(_last_dir).is_dir() else Path.cwd()
    kind = suffix.lstrip(".").upper()
    path, _ = QFileDialog.getSaveFileName(
        parent, caption, str(folder / default_name), f"{kind} image (*{suffix})"
    )
    if not path:
        return None
    out = Path(path)
    if out.suffix.lower() != suffix:
        out = out.with_name(out.name + suffix)
    _last_dir = str(out.parent)
    return out


def qimage_to_array(image: QImage) -> np.ndarray:
    """An ``(h, w, 4)`` RGBA ``uint8`` copy of *image*."""
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = image.width(), image.height()
    ptr = image.constBits()
    ptr.setsize(image.sizeInBytes())
    rows = np.frombuffer(ptr, dtype=np.uint8).reshape(h, image.bytesPerLine())
    return rows[:, : 4 * w].reshape(h, w, 4).copy()


def save_png(image: np.ndarray, path: str | Path) -> Path:
    """Write an RGB(A) ``uint8`` array as a PNG (an opaque RGBA one as RGB)."""
    from PIL import Image

    arr = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    if arr.ndim == 3 and arr.shape[2] == 4 and bool((arr[..., 3] == 255).all()):
        arr = np.ascontiguousarray(arr[..., :3])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return path


def save_gif(frames: Sequence[np.ndarray], path: str | Path, *, fps: float) -> int:
    """Write *frames* (RGB(A) ``uint8``, all one size) as a looping GIF; returns the count.

    Pillow folds identical consecutive frames into one longer frame, so the file can hold
    fewer frames than were captured when the picture did not change.
    """
    from PIL import Image

    if not frames:
        raise ValueError("No frames to write.")
    arrays = [np.asarray(f, dtype=np.uint8)[..., :3] for f in frames]
    # A pane can change size by a pixel while frames are captured (a label relayout): every
    # frame is cut or padded (black) to the first one's size.
    h, w = arrays[0].shape[:2]
    images = []
    for arr in arrays:
        if arr.shape[:2] != (h, w):
            fit = np.zeros((h, w, 3), np.uint8)
            fit[: min(h, arr.shape[0]), : min(w, arr.shape[1])] = arr[:h, :w]
            arr = fit
        images.append(Image.fromarray(np.ascontiguousarray(arr)))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=max(1, int(round(1000.0 / max(float(fps), 0.1)))),
        loop=0,
    )
    return len(images)


def _process_events() -> None:
    app = QApplication.instance()
    if app is not None:
        app.processEvents()


def _notify(text: str, *, error: bool = False) -> None:
    try:
        from nvitk.gui.tools.runner import notify

        notify(text, error=error)
    except Exception:  # noqa: BLE001 (no notification area: the log only)
        print(text)


def _run_export(parent: QWidget | None, job: Callable[[], str]) -> None:
    """Run one export with a busy cursor; say what was written, or why not."""
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        message = job()
    except Exception as exc:  # noqa: BLE001 (shown, not raised into Qt)
        QApplication.restoreOverrideCursor()
        _notify(f"View export failed: {exc}", error=True)
        return
    QApplication.restoreOverrideCursor()
    if message:
        _notify(message)


# slice views

def slice_view_image(view: Any) -> np.ndarray:
    """The slice view's canvas exactly as on screen (``(h, w, 4)`` RGBA), at the screen's
    device pixels, inside the canvas's frame and without the brush outline that follows the
    cursor.

    Grabbed from the widget rather than taken from its pixmap: on a scaled screen (a
    fractional device-pixel ratio) Qt draws the canvas-sized pixmap enlarged, and the
    enlarged picture is what is on screen.
    """
    hover = getattr(view, "_hover", None)
    if hover is not None:
        view._hover = None
        view._repaint()
    try:
        canvas = view._canvas
        pixmap = canvas.pixmap()
        if pixmap is None or pixmap.isNull():
            raise ValueError("This view shows no slice.")
        return qimage_to_array(canvas.grab(canvas.contentsRect()).toImage())
    finally:
        if hover is not None:
            view._hover = hover
            view._repaint()


def _plane_name(view: Any) -> str:
    title = str(getattr(getattr(view, "_view", None), "title", "") or "")
    return safe_name(title.split(" ")[0].lower()) if title.strip() else "view"


def slice_default_name(panel: Any, index: int, *, time: int | None = None, gif: bool = False) -> str:
    """``<layer>_<plane>_s<slice>[_t<frame>]`` (``.png``), or ``<layer>_<plane>_s<slice>_t<a>-<b>.gif``."""
    view = panel.slice_views()[index]
    layer = panel.bound_layer()
    parts = [safe_name(getattr(layer, "name", "") or "view"), _plane_name(view)]
    axis_view = getattr(view, "_view", None)
    try:
        position = panel.position()
        count = int(panel._data.shape[axis_view.axis])
        parts.append(f"s{int(position[axis_view.axis]) + 1:0{len(str(count))}d}")
    except Exception:  # noqa: BLE001 (no slice index: the name goes without it)
        pass
    n_time = panel.time_count()
    width = len(str(n_time))
    if gif:
        parts.append(f"t1-{n_time}")
        return "_".join(parts) + ".gif"
    if time is not None and n_time > 1:
        parts.append(f"t{int(time) + 1:0{width}d}")
    return "_".join(parts) + ".png"


def export_slice_png(panel: Any, index: int, path: str | Path) -> Path:
    """Save slice view *index* of the orthogonal-views *panel* as on screen."""
    return save_png(slice_view_image(panel.slice_views()[index]), path)


def export_slice_gif(panel: Any, index: int, path: str | Path, *, fps: float | None = None) -> int:
    """One frame of slice view *index* per time point of the panel's 3D+t layers, in order.

    The cine pauses meanwhile; the time point shown before comes back afterwards.
    """
    n_time = panel.time_count()
    if n_time <= 1:
        raise ValueError("This view has no time points to play.")
    view = panel.slice_views()[index]
    start = panel.time_point()
    frames: list[np.ndarray] = []
    with panel.cine_paused():
        try:
            for t in range(n_time):
                panel.show_time_point(t)
                _process_events()
                frames.append(slice_view_image(view))
        finally:
            panel.show_time_point(start)
            _process_events()
    rate = float(fps) if fps else float(panel.play_fps())
    return save_gif(frames, path, fps=rate)


def slice_view_menu(panel: Any, index: int) -> QMenu:
    """The export menu of slice view *index* (built, not shown)."""
    view = panel.slice_views()[index]
    menu = QMenu(view)
    plane = _plane_name(view).capitalize()
    n_time = panel.time_count()
    if n_time > 1:
        t = panel.time_point()
        png = menu.addAction(f"Save {plane} frame {t + 1} / {n_time} as PNG…")
        png.triggered.connect(lambda _c=False: _slice_png_dialog(panel, index, time=t))
        gif = menu.addAction(f"Save {plane} time series as GIF ({n_time} frames)…")
        gif.triggered.connect(lambda _c=False: _slice_gif_dialog(panel, index))
    else:
        png = menu.addAction(f"Save {plane} view as PNG…")
        png.triggered.connect(lambda _c=False: _slice_png_dialog(panel, index, time=None))
    has_image = view._canvas.pixmap() is not None and not view._canvas.pixmap().isNull() and view._rgb is not None
    for action in menu.actions():
        action.setEnabled(bool(has_image))
    return menu


def _slice_png_dialog(panel: Any, index: int, *, time: int | None) -> None:
    view = panel.slice_views()[index]
    path = _ask_path(view, "Save view as PNG", slice_default_name(panel, index, time=time), ".png")
    if path is None:
        return
    _run_export(view, lambda: f"Saved view → {export_slice_png(panel, index, path)}")


def _slice_gif_dialog(panel: Any, index: int) -> None:
    view = panel.slice_views()[index]
    path = _ask_path(view, "Save time series as GIF", slice_default_name(panel, index, gif=True), ".gif")
    if path is None:
        return
    _run_export(view, lambda: f"Saved {export_slice_gif(panel, index, path)}-frame GIF → {path}")


def show_slice_view_menu(panel: Any, index: int, global_pos: QPoint) -> QMenu | None:
    """Pop the export menu of slice view *index* up at *global_pos* (not while drawing)."""
    if panel.drawing_tool_active():
        return None
    menu = slice_view_menu(panel, index)
    menu.popup(global_pos)
    return menu


# the main canvas

def drawing_tool_active(viewer: Any) -> bool:
    """True while a right click on the main canvas belongs to a tool: a Labeling tab tool or
    box, the right-drag eraser in progress, or the active layer in a drawing mode."""
    labeling = getattr(viewer, "_nvitk_labeling_panel", None)
    if labeling is not None:
        try:
            if getattr(labeling, "_erase_restore", None) is not None:
                return True
            if labeling.target() is not None and labeling.extra_tool() is not None:
                return True
            if labeling.box_armed():
                return True
        except Exception:  # noqa: BLE001
            pass
    active = viewer.layers.selection.active
    mode = getattr(active, "mode", None)
    if mode is None:
        return False
    return str(getattr(mode, "value", mode)) not in _NAVIGATION_MODES


def _canvas_layer(viewer: Any) -> Any | None:
    """The layer a main-canvas export is named after: the active one, else the top visible one."""
    active = viewer.layers.selection.active
    if active is not None:
        return active
    for layer in reversed(list(viewer.layers)):
        if bool(getattr(layer, "visible", True)):
            return layer
    return None


def canvas_time_spec(viewer: Any) -> Any | None:
    """How the main canvas plays in time (:class:`~nvitk.gui.viz.view_capture.GifAnimationSpec`),
    or ``None`` when nothing shown is time-varying."""
    from nvitk.gui.viz.view_capture import resolve_gif_animation

    if not viewer.layers:
        return None
    try:
        spec = resolve_gif_animation(viewer, _canvas_layer(viewer))
    except Exception:  # noqa: BLE001 (no time axis)
        return None
    if spec.n_frames <= 1 or spec.dims_slot in tuple(viewer.dims.displayed):
        return None
    return spec


def _canvas_view_name(viewer: Any) -> str:
    return "3d" if int(viewer.dims.ndisplay) == 3 else "2d"


def canvas_default_name(viewer: Any, *, kind: str) -> str:
    """``<layer>_3d[_t<frame>].png``, ``<layer>_3d_t1-<n>.gif`` or ``<layer>_3d_rotation.gif``."""
    layer = _canvas_layer(viewer)
    parts = [safe_name(getattr(layer, "name", "") or "view"), _canvas_view_name(viewer)]
    spec = canvas_time_spec(viewer)
    if kind == "png":
        if spec is not None:
            t = int(viewer.dims.current_step[spec.dims_slot])
            parts.append(f"t{t + 1:0{len(str(spec.n_frames))}d}")
        elif int(viewer.dims.ndisplay) == 2 and viewer.dims.not_displayed:
            slot = viewer.dims.not_displayed[-1]
            parts.append(f"s{int(viewer.dims.current_step[slot]) + 1}")
        return "_".join(parts) + ".png"
    if kind == "time":
        parts.append(f"t1-{spec.n_frames if spec is not None else 1}")
    else:
        parts.append("rotation")
    return "_".join(parts) + ".gif"


def canvas_image(viewer: Any) -> np.ndarray:
    """The main canvas as on screen (``(h, w, 4)`` RGBA), at the canvas's own size."""
    if not viewer.layers:
        raise ValueError("No layers in the viewer.")
    _process_events()
    shot = viewer.screenshot(canvas_only=True, flash=False)
    if shot is None:
        raise RuntimeError("The canvas returned no image.")
    return np.asarray(shot)


def export_canvas_png(viewer: Any, path: str | Path) -> Path:
    """Save the main canvas as shown (2D or 3D, the camera and sliders as they are)."""
    return save_png(canvas_image(viewer), path)


def export_canvas_time_gif(viewer: Any, path: str | Path, *, fps: float = TIME_FPS) -> int:
    """One canvas frame per time point, in order, without changing the display mode; the
    time point and camera come back afterwards."""
    from nvitk.gui.viz.view_capture import (
        _capture_viewer_state,
        _paused_flow_dims_sync,
        _restore_viewer_state,
        _set_gif_frame,
    )

    spec = canvas_time_spec(viewer)
    if spec is None:
        raise ValueError("Nothing on the canvas plays in time.")
    state = _capture_viewer_state(viewer)
    frames: list[np.ndarray] = []
    panel = getattr(viewer, "_nvitk_ortho_panel", None)
    pause = panel.cine_paused() if panel is not None and hasattr(panel, "cine_paused") else _null_context()
    with pause:
        try:
            with _paused_flow_dims_sync(viewer):
                for t in range(spec.n_frames):
                    _set_gif_frame(viewer, spec, t)
                    frames.append(canvas_image(viewer))
        finally:
            _restore_viewer_state(viewer, state)
    return save_gif(frames, path, fps=fps)


def _rotate(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """*vector* turned by *angle* (radians) about the unit *axis* (Rodrigues)."""
    c, s = np.cos(angle), np.sin(angle)
    return vector * c + np.cross(axis, vector) * s + axis * float(np.dot(axis, vector)) * (1.0 - c)


def rotation_view_directions(view: Sequence[float], up: Sequence[float], n_frames: int) -> list[np.ndarray]:
    """*n_frames* view directions turning once around *up*, starting at *view*."""
    v = np.asarray(view, dtype=float)
    u = np.asarray(up, dtype=float)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    return [_rotate(v, u, 2.0 * np.pi * k / int(n_frames)) for k in range(int(n_frames))]


def export_canvas_rotation_gif(
    viewer: Any,
    path: str | Path,
    *,
    n_frames: int = ROTATION_FRAMES,
    fps: float = ROTATION_FPS,
) -> int:
    """One turn of the 3D camera around the screen's vertical axis, from the current view;
    the camera comes back afterwards."""
    if int(viewer.dims.ndisplay) != 3:
        raise ValueError("The canvas is not in 3D.")
    camera = viewer.camera
    angles = tuple(float(a) for a in camera.angles)
    up = np.asarray(camera.up_direction, dtype=float)
    frames: list[np.ndarray] = []
    try:
        # A quarter turn from Napari's default view is an Euler-angle gimbal lock: SciPy warns,
        # the rotation it returns is still the right one.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Gimbal lock detected")
            for direction in rotation_view_directions(camera.view_direction, up, n_frames):
                camera.set_view_direction(tuple(direction), tuple(up))
                frames.append(canvas_image(viewer))
    finally:
        camera.angles = angles
        _process_events()
    return save_gif(frames, path, fps=fps)


class _null_context:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> None:
        return None


def canvas_menu(viewer: Any, parent: QWidget | None = None) -> QMenu:
    """The main canvas's export menu (built, not shown)."""
    menu = QMenu(parent)
    view = "3D" if int(viewer.dims.ndisplay) == 3 else "2D"
    spec = canvas_time_spec(viewer)
    if spec is not None:
        t = int(viewer.dims.current_step[spec.dims_slot])
        png = menu.addAction(f"Save {view} view frame {t + 1} / {spec.n_frames} as PNG…")
    else:
        png = menu.addAction(f"Save {view} view as PNG…")
    png.triggered.connect(lambda _c=False: _canvas_dialog(viewer, parent, "png"))
    if spec is not None:
        gif = menu.addAction(f"Save time series as GIF ({spec.n_frames} frames)…")
        gif.triggered.connect(lambda _c=False: _canvas_dialog(viewer, parent, "time"))
    if view == "3D":
        rot = menu.addAction(f"Save 360° rotation as GIF ({ROTATION_FRAMES} frames)…")
        rot.triggered.connect(lambda _c=False: _canvas_dialog(viewer, parent, "rotation"))
    if not viewer.layers:
        for action in menu.actions():
            action.setEnabled(False)
    return menu


def _canvas_dialog(viewer: Any, parent: QWidget | None, kind: str) -> None:
    suffix = ".png" if kind == "png" else ".gif"
    caption = {"png": "Save view as PNG", "time": "Save time series as GIF", "rotation": "Save rotation as GIF"}[kind]
    path = _ask_path(parent, caption, canvas_default_name(viewer, kind=kind), suffix)
    if path is None:
        return
    if kind == "png":
        _run_export(parent, lambda: f"Saved view → {export_canvas_png(viewer, path)}")
    elif kind == "time":
        _run_export(parent, lambda: f"Saved {export_canvas_time_gif(viewer, path)}-frame GIF → {path}")
    else:
        _run_export(parent, lambda: f"Saved {export_canvas_rotation_gif(viewer, path)}-frame GIF → {path}")


class CanvasMenuFilter(QObject):
    """Watches the main canvas for a right click (never consumes an event: Napari and the
    Labeling tab see every press, move and release as before) and pops the export menu up."""

    def __init__(self, viewer: Any, canvas: QWidget) -> None:
        super().__init__(canvas)
        self._viewer = viewer
        self._canvas = canvas
        #: Where the right button went down, while it may still be a click.
        self._origin: tuple[float, float] | None = None
        #: Whether a tool owned the press (the click then stays the tool's).
        self._tool_press = False
        self.menu: QMenu | None = None
        self._pending: QPoint | None = None

    @staticmethod
    def _xy(event: Any) -> tuple[float, float]:
        pos = event.position() if hasattr(event, "position") else event.pos()
        return float(pos.x()), float(pos.y())

    def eventFilter(self, obj: Any, event: Any) -> bool:  # noqa: N802 (Qt)
        if obj is not self._canvas:
            return False
        kind = event.type()
        if kind == QEvent.Type.ContextMenu:
            return True  # the menu comes on release, once it is known not to be a drag
        if kind == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.RightButton:
                self._origin = self._xy(event)
                self._tool_press = drawing_tool_active(self._viewer)
            else:
                self._origin = None
            return False
        if kind == QEvent.Type.MouseMove and self._origin is not None:
            x, y = self._xy(event)
            if abs(x - self._origin[0]) + abs(y - self._origin[1]) >= CLICK_SLOP_PX:
                self._origin = None  # a right-drag: erase / zoom, as before
            return False
        if kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.RightButton:
            origin, self._origin = self._origin, None
            if origin is None or self._tool_press or drawing_tool_active(self._viewer):
                return False
            x, y = self._xy(event)
            if abs(x - origin[0]) + abs(y - origin[1]) >= CLICK_SLOP_PX:
                return False
            # After Napari has handled the release (the camera forgets its drag first).
            self._pending = self._canvas.mapToGlobal(QPoint(int(x), int(y)))
            QTimer.singleShot(0, self._show_pending)
        return False

    def _show_pending(self) -> None:
        pos, self._pending = self._pending, None
        if pos is not None:
            self.show_menu(pos)

    def show_menu(self, global_pos: QPoint) -> QMenu:
        """Pop the export menu up at *global_pos*."""
        self.menu = canvas_menu(self._viewer, self._canvas)
        self.menu.popup(global_pos)
        return self.menu


def install_canvas_menu(viewer: Any) -> CanvasMenuFilter | None:
    """Give Napari's main canvas the right-click export menu (idempotent)."""
    existing = getattr(viewer, "_nvitk_canvas_menu", None)
    if existing is not None:
        return existing
    try:
        canvas = viewer.window._qt_viewer.canvas.native
    except Exception:  # noqa: BLE001 (no Qt canvas: nothing to hook)
        return None
    watcher = CanvasMenuFilter(viewer, canvas)
    canvas.installEventFilter(watcher)
    viewer._nvitk_canvas_menu = watcher
    return watcher


__all__ = [
    "CLICK_SLOP_PX",
    "CanvasMenuFilter",
    "canvas_default_name",
    "canvas_image",
    "canvas_menu",
    "canvas_time_spec",
    "drawing_tool_active",
    "export_canvas_png",
    "export_canvas_rotation_gif",
    "export_canvas_time_gif",
    "export_slice_gif",
    "export_slice_png",
    "install_canvas_menu",
    "rotation_view_directions",
    "save_gif",
    "save_png",
    "show_slice_view_menu",
    "slice_default_name",
    "slice_view_image",
    "slice_view_menu",
]
