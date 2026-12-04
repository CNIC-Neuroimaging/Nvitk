"""Matplotlib dock for oblique cross-section inspection."""

from __future__ import annotations

from typing import Any

import numpy as np

from qtpy.QtCore import QTimer, Signal
from qtpy.QtWidgets import QCheckBox, QLabel, QVBoxLayout, QWidget

from nvitk.gui.viz.left_dock import attach_left_inspection_dock

LAYER_NAME = "Cross-section (2D dock)"
DOCK_OBJECT_NAME = "nvitk_vessel_cross_section_dock"


def _finite_or_none(value: Any) -> float | None:
    """*value* as a float, or ``None`` when it is missing / NaN / infinite."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


class CrossSectionPanel(QWidget):
    """Dock widget showing intensity + mask overlay and optional flow waveforms.

    Two display toggles drive 3D overlays owned by the cross-section session:
    ``flow_direction_toggled`` (oriented flow direction along every vessel) and
    ``plane_vectors_toggled`` (through-plane velocity arrows on the picked plane, animated
    over the cardiac cycle; ``phase_tick`` advances them when no 4D layer drives the time).
    """

    flow_direction_toggled = Signal(bool)
    plane_vectors_toggled = Signal(bool)
    phase_tick = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the pick / display toggles and the slice/waveform Matplotlib canvases."""
        super().__init__(parent)
        self._phase_line = None
        self._title = QLabel("Click a centerline in 3D to view cross-section")
        self._title.setWordWrap(True)
        layout = QVBoxLayout()
        self._pick_toggle = QCheckBox("Pick cross-section on click")
        self._pick_toggle.setChecked(True)
        self._pick_toggle.setToolTip(
            "Uncheck to freely rotate / pan / zoom the 3D view without triggering "
            "a cross-section pick on left-click."
        )
        layout.addWidget(self._pick_toggle)
        self._direction_toggle = QCheckBox("Show flow direction (all vessels)")
        self._direction_toggle.setToolTip(
            "Arrows along every vessel of the mask pointing the way positive flow is counted: "
            "the oriented tangent the measurement uses (neurovasq conventions: ICA/VA from their "
            "inlet, branches away from their parent, sinuses towards / away from the "
            "confluence). Grey arrows: no convention for that label, centerline order."
        )
        self._direction_toggle.toggled.connect(self.flow_direction_toggled.emit)
        layout.addWidget(self._direction_toggle)
        self._plane_toggle = QCheckBox("Flow vectors on the 3D plane (animated)")
        self._plane_toggle.setToolTip(
            "Replace the picked plane by the through-plane velocity measured in the lumen, "
            "one arrow per plane sample, through the cardiac cycle. Red = along the flow "
            "direction, blue = reversed. Follows the time slider when a 4D phase layer is "
            "loaded, else plays on its own."
        )
        self._plane_toggle.toggled.connect(self.plane_vectors_toggled.emit)
        layout.addWidget(self._plane_toggle)
        self._timer = QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self.phase_tick.emit)
        layout.addWidget(self._title)
        self._slice_canvas = None
        self._slice_fig = None
        self._slice_ax = None
        self._wave_canvas = None
        self._wave_fig = None
        self._wave_ax = None
        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure

            self._slice_fig = Figure(figsize=(3.2, 3.0), dpi=96)
            self._slice_ax = self._slice_fig.add_subplot(111)
            self._slice_canvas = FigureCanvasQTAgg(self._slice_fig)
            layout.addWidget(self._slice_canvas, stretch=2)

            self._wave_fig = Figure(figsize=(3.2, 2.0), dpi=96)
            self._wave_ax = self._wave_fig.add_subplot(111)
            self._wave_canvas = FigureCanvasQTAgg(self._wave_fig)
            layout.addWidget(self._wave_canvas, stretch=1)
        except Exception as exc:
            err = QLabel(f"Matplotlib unavailable: {exc}")
            err.setWordWrap(True)
            layout.addWidget(err)
        self.setLayout(layout)

    def is_picking_enabled(self) -> bool:
        """True when left-click should trigger a cross-section pick."""
        return bool(self._pick_toggle.isChecked())

    def set_picking_enabled(self, enabled: bool) -> None:
        """Check/uncheck the pick-toggle checkbox."""
        self._pick_toggle.setChecked(bool(enabled))

    def is_flow_direction_shown(self) -> bool:
        """True when the all-vessel flow-direction overlay is requested."""
        return bool(self._direction_toggle.isChecked())

    def is_plane_vectors_shown(self) -> bool:
        """True when the picked plane should show animated flow vectors."""
        return bool(self._plane_toggle.isChecked())

    def set_flow_available(self, available: bool) -> None:
        """Enable the plane-vector toggle only when velocity volumes were given."""
        self._plane_toggle.setEnabled(bool(available))
        if not available:
            self._plane_toggle.setToolTip("Needs the AP / RL / FH phase layers.")

    def start_phase_clock(self) -> None:
        """Tick ``phase_tick`` periodically (self-driven cardiac playback)."""
        if not self._timer.isActive():
            self._timer.start()

    def stop_phase_clock(self) -> None:
        """Stop the self-driven cardiac playback."""
        self._timer.stop()

    def set_phase_marker(self, phase: int | None) -> None:
        """Mark cardiac *phase* on the waveform axes (``None`` removes the marker)."""
        if self._wave_ax is None or self._wave_canvas is None:
            return
        if self._phase_line is not None:
            try:
                self._phase_line.remove()
            except Exception:  # noqa: BLE001 (axes may have been cleared)
                pass
            self._phase_line = None
        if phase is not None and self._wave_ax.lines:
            self._phase_line = self._wave_ax.axvline(
                float(phase), color="#7a7a7a", lw=1.0, ls="--", zorder=0
            )
        self._wave_canvas.draw_idle()

    def clear(self, message: str = "") -> None:
        """Clear both the slice and waveform canvases, optionally updating the title to *message*."""
        if message:
            self._title.setText(message)
        if self._slice_ax is not None and self._slice_canvas is not None:
            self._slice_ax.clear()
            self._slice_ax.set_axis_off()
            self._slice_canvas.draw_idle()
        if self._wave_ax is not None and self._wave_canvas is not None:
            self._wave_ax.clear()
            self._phase_line = None
            self._wave_ax.set_axis_off()
            self._wave_canvas.draw_idle()

    def show_slice(
        self,
        intensity: np.ndarray,
        mask: np.ndarray | None,
        *,
        title: str,
        waveforms: list[dict[str, Any]] | None = None,
    ) -> None:
        """Render *intensity* as grayscale, overlay *mask* in translucent red if given, and draw any
        *waveforms* underneath."""
        self._title.setText(title)
        if self._slice_ax is None or self._slice_canvas is None:
            return
        self._slice_ax.clear()
        sl = np.asarray(intensity, dtype=np.float64)
        vmin = float(np.min(sl))
        vmax = float(np.max(sl))
        if vmax <= vmin:
            vmax = vmin + 1.0
        self._slice_ax.imshow(
            sl,
            cmap="gray",
            origin="lower",
            interpolation="nearest",
            vmin=vmin,
            vmax=vmax,
        )
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            if np.any(m):
                rgba = np.zeros((*m.shape, 4), dtype=np.float32)
                rgba[m, 0] = 1.0
                rgba[m, 3] = 0.35
                self._slice_ax.imshow(rgba, origin="lower", interpolation="nearest")
        self._slice_ax.set_axis_off()
        self._slice_fig.tight_layout(pad=0.2)
        self._slice_canvas.draw_idle()
        self._draw_waveforms(waveforms)

    def _draw_waveforms(self, waveforms: list[dict[str, Any]] | None) -> None:
        """Plot each flow waveform in *waveforms* on the waveform axes, color-coding by offset from
        the selected cross-section (blue = selected, red = upstream, green = downstream).

        Flows are **signed** (positive = the vessel's flow direction, the oriented tangent drawn in
        3D), so a reversal dips below the zero line. Each curve's cardiac time-averaged flow
        (``mean_flow_ml_min``) is appended to its legend entry, and the selected station's value is
        called out above the curves: mL/min is the reporting unit, while the curves stay in the
        ml/s the pipeline computes.
        """
        if self._wave_ax is None or self._wave_canvas is None:
            return
        self._wave_ax.clear()
        self._phase_line = None
        if not waveforms:
            self._wave_ax.set_axis_off()
            self._wave_canvas.draw_idle()
            return
        phases = None
        selected_mean_ml_min: float | None = None
        for item in waveforms:
            flow = np.asarray(item.get("flow_ml_s", []), dtype=np.float64).reshape(-1)
            if flow.size == 0:
                continue
            if phases is None:
                phases = np.arange(flow.size, dtype=np.float64)
            offset = int(item.get("offset", 0))
            index = int(item.get("index", 0))
            mean_ml_min = _finite_or_none(item.get("mean_flow_ml_min"))
            # Rounded to whole mL/min in the legend; the selected station gets a
            # finer readout in the title above the axes.
            flow_txt = f" — {mean_ml_min:.0f} mL/min" if mean_ml_min is not None else ""
            if offset == 0:
                color = "#1f3b73"
                label = f"sel idx {index}{flow_txt}"
                lw = 2.2
                selected_mean_ml_min = mean_ml_min
            elif offset < 0:
                color = "#d62728"
                label = f"{offset:+d} idx {index}{flow_txt}"
                lw = 1.4
            else:
                color = "#2ca02c"
                label = f"{offset:+d} idx {index}{flow_txt}"
                lw = 1.4
            self._wave_ax.plot(phases, flow, color=color, lw=lw, label=label)
        if phases is not None:
            self._wave_ax.axhline(0.0, color="#555555", lw=0.8, ls=":", zorder=0)
        # Time-averaged signed Q at the picked station: the headline number, kept out
        # of the legend stack so it survives a narrow dock.
        self._wave_ax.set_title(
            f"Q̄ = {selected_mean_ml_min:.1f} mL/min"
            if selected_mean_ml_min is not None
            else "Q̄ unavailable",
            loc="left",
            fontsize=9,
            color="#1f3b73",
            fontweight="bold",
        )
        self._wave_ax.set_xlabel("cardiac phase")
        self._wave_ax.set_ylabel("Q (ml/s)")
        self._wave_ax.legend(loc="upper right", fontsize=6.5, framealpha=0.9)
        self._wave_ax.grid(True, alpha=0.25)
        self._wave_fig.tight_layout(pad=0.3)
        self._wave_canvas.draw_idle()


def attach_cross_section_dock(viewer: Any, panel: CrossSectionPanel) -> Any:
    """Attach *panel* on Napari's left edge."""
    return attach_left_inspection_dock(
        viewer,
        panel,
        object_name=DOCK_OBJECT_NAME,
        title="Vessel cross-section",
        minimum_width=280,
    )


__all__ = [
    "CrossSectionPanel",
    "DOCK_OBJECT_NAME",
    "attach_cross_section_dock",
]
