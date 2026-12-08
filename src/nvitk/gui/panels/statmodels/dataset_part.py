"""The Dataset part of the Statmodels window: the analysis dataset's setup and its tables.

Everything that builds or edits the analysis dataset lives here, not in the image GUI:

* **Setup** (:class:`~nvitk.gui.panels.dataset_setup.DatasetSetupPanel`): create or switch the
  dataset, import subjects and measurements, take XNAT subjects from the imaging index, publish
  pipeline results, delete measurements.
* **Tables & plots** (:class:`~nvitk.gui.analysis.workbench.AnalysisWorkbench`): any dataset table
  or file, filtered, edited, plotted, and sent to a new Statmodels session.

It is a dock of the :class:`~nvitk.gui.panels.statmodels.sessions.StatmodelsShell`, shown with its
*Dataset* button.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QDockWidget, QScrollArea, QTabWidget, QWidget


class _SessionOpener(QWidget):
    """What the workbench calls to model a table: a new session of the shell on that frame."""

    def __init__(self, shell: Any) -> None:
        super().__init__()
        self._shell = shell
        self.setVisible(False)

    def open_with_frame(self, frame: Any, *, title: str = "") -> Any:
        from .relayout import adopt_frame

        session = self._shell.new_session(title=title or "From table")
        adopt_frame(session, frame, label=title or "table")
        return session


def _scrollable(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.NoFrame)
    area.setWidget(widget)
    return area


def dataset_dock(shell: Any) -> QDockWidget:
    """The Dataset dock of *shell* (setup and tables)."""
    from nvitk.gui.analysis.workbench import AnalysisWorkbench
    from nvitk.gui.panels.dataset_setup import DatasetSetupPanel

    tabs = QTabWidget()
    tabs.setDocumentMode(True)
    tabs.addTab(_scrollable(DatasetSetupPanel()), "Setup")
    tabs.addTab(AnalysisWorkbench(None, _SessionOpener(shell)), "Tables && plots")
    dock = QDockWidget("Dataset", shell)
    dock.setObjectName("statmodels:dataset")
    dock.setWidget(tabs)
    dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
    return dock


__all__ = ["dataset_dock"]
