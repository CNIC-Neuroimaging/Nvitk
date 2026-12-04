"""Right-tab launcher for the floating Statmodels window."""

from __future__ import annotations

from typing import Any

from qtpy.QtWidgets import QComboBox, QLabel, QPushButton, QVBoxLayout, QWidget

from .constants import PIPELINE_KIND_ITEMS, PIPELINE_KIND_NEUROVASQ
from .sessions import StatmodelsShell


class StatmodelsPanel(QWidget):
    """Right-tab launcher for the floating Statmodels window."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the pipeline-kind selector and the button that opens the floating explorer window."""
        super().__init__(parent)
        self._shell: StatmodelsShell | None = None

        self._pipeline_kind = QComboBox()
        self._fill_kinds()
        try:
            from nvitk.gui.core.dataset_root import dataset_bus

            dataset_bus().changed.connect(lambda _root: self._fill_kinds())
        except Exception:  # noqa: BLE001
            pass

        self._btn = QPushButton("Open Statmodels window")
        self._btn.clicked.connect(self._open_window)

        hint = QLabel(
            "Explore mixed-effects models and mediation over 4D-flow, ASL, T1, FLAIR WMH or TOF "
            "morphometrics — several measurements at once — plus clinical / cognitive covariates "
            "from the dataset catalog. Each tab is an independent session with its own dataframe "
            "and model; right-click a session's tab to pull its dataframe into the current one. "
            "Models are saved under dataset.statmodels_root."
        )
        hint.setWordWrap(True)

        lay = QVBoxLayout()
        lay.addWidget(QLabel("Pipeline kind"))
        lay.addWidget(self._pipeline_kind)
        lay.addWidget(self._btn)
        lay.addWidget(hint)
        lay.addStretch(1)
        self.setLayout(lay)

    def _fill_kinds(self) -> None:
        """The modalities the working dataset has image measurements of (the known kinds when it
        cannot be read)."""
        current = str(self._pipeline_kind.currentData() or "")
        found: list[tuple[str, str, int]] = []
        try:
            from nvitk.db.repo import get_repo
            from nvitk.stats._statmodels_frames import available_pipeline_kinds

            found = available_pipeline_kinds(get_repo())
        except Exception:  # noqa: BLE001
            found = []
        labels = {key: label for label, key in PIPELINE_KIND_ITEMS}
        self._pipeline_kind.clear()
        if not found:
            for label, key in PIPELINE_KIND_ITEMS:
                self._pipeline_kind.addItem(label, key)
        for kind, modality, n_vars in found:
            self._pipeline_kind.addItem(f"{labels.get(kind, modality)} · {n_vars} variables", kind)
        idx = self._pipeline_kind.findData(current) if current else -1
        self._pipeline_kind.setCurrentIndex(max(0, idx))

    def _open_window(self) -> None:
        """Open (creating once, then reusing) the floating :class:`StatmodelsShell`, pointing the
        current session at the chosen pipeline kind."""
        kind = str(self._pipeline_kind.currentData() or PIPELINE_KIND_NEUROVASQ)
        if self._shell is None:
            self._shell = StatmodelsShell(initial_pipeline_kind=kind)
        else:
            self._shell.set_pipeline_kind(kind)
        self._shell.show_maximized_floating()

    def open_with_frame(self, frame: Any, *, title: str = "") -> Any:
        """Open the Statmodels window on a new session whose analysis frame is *frame*.

        Used by the Analysis module to model the table it shows (see
        :func:`~nvitk.gui.panels.statmodels.relayout.adopt_frame`). Returns the session.
        """
        from .relayout import adopt_frame

        kind = str(self._pipeline_kind.currentData() or PIPELINE_KIND_NEUROVASQ)
        if self._shell is None:
            self._shell = StatmodelsShell(initial_pipeline_kind=kind)
        session = self._shell.new_session(title=title or "From Analysis", pipeline_kind=kind)
        adopt_frame(session, frame, label=title or "Analysis table")
        self._shell.show_maximized_floating()
        return session


__all__ = ["StatmodelsPanel"]
