"""
The Statmodels explorer window: one session.

Description
-----------
One of these is one workbench: one dataframe, one model, one plot. Several of them live side by
side as the tabs of :mod:`nvitk.gui.panels.statmodels.sessions`'s shell, which is what ``embedded``
builds for; a session hands its frame to a neighbouring tab through
:meth:`StatmodelsWindow.import_session`. Nothing here is shared between sessions: every piece of
state below is an instance attribute, which is what makes a second tab a second workbench rather
than a second view.

A floating, maximizable window laid out in three draggable rows:

* **top**: what data to load (measurements) and what to do with it (MixedLM formula, or mediation)
* **middle**: the plot and the model report, which get most of the height
* **bottom**: clinical / cognitive covariate pickers and the analysis dataframe

The frame flows one way: measurements -> ``_analysis_df`` (raw, never mutated) -> region combinations ->
derived columns (after melt/wide when those are active, so names like ``pi`` match the table) ->
filter rules -> ``_working_df`` (what gets fitted). Both derivation and filtering are recomputed from
the raw frame every time, so toggling one never compounds on the other's output, and a reload keeps
the whole set applied.
"""

from __future__ import annotations

# Dependencies
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from qtpy.QtCore import QEvent, QObject, Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QDockWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from nvitk.core.logger import Logger
from nvitk.gui.viz.left_dock import install_expand_button
from nvitk.gui.tools.runner import notify
from nvitk.pipes.neurovasq.common.db_publish import NEUROVASQ_PIPELINE_ID
from nvitk.stats.mixedlm import formula_columns as _formula_columns
from nvitk.stats.interactive import forest_plot, matrix_plot, network_plot
from nvitk.stats.interactive_adapters import (
    mmrm_geometry,
    nonlinear_geometry,
    r_model_geometry,
    render,
    statsmodels_geometry,
)
from nvitk.stats.r_gam import (
    GAM_FAMILIES,
    GAM_METHODS,
    fit_mrf,
    gam_backend_status,
    mrf_field_frame,
    plot_mrf_field,
    plot_mrf_graph,
)
from nvitk.stats.pairwise import (
    ADJUST_HOLM as PAIRWISE_HOLM,
    ADJUST_NONE as PAIRWISE_RAW,
    BASIS_INTERACTION as PAIRWISE_INTERACTION,
    BASIS_INTERACTION_ALL as PAIRWISE_INTERACTION_ALL,
    INTERACTION_BASES as PAIRWISE_INTERACTION_BASES,
    BASIS_WITHIN as PAIRWISE_WITHIN,
    MODE_ALL as PAIRWISE_ALL,
    MODE_SIGNIFICANT as PAIRWISE_SIGNIFICANT,
    annotate_axes as annotate_significance_axes,
    annotate_corner as annotate_significance_corner,
    annotate_plotly as annotate_significance_plotly,
    contrast_note,
    eligible as eligible_contrasts,
    pairwise_contrasts,
)
from nvitk.stats.qc_filters import (
    KEEP_COLUMN,
    QC_FILTER_BY_KEY,
    SUBJECT_AWARE_KEYS,
    flow_qc_keep,
    preset_rules,
)
from nvitk.stats.summaries import OVERALL_LABEL, summarize_by_group, summary_provenance
from nvitk.stats.region_algebra import RegionCombination, apply_region_combinations
from nvitk.stats.sem import (
    SEM_ESTIMATORS,
    SemSpec,
    fit_sem,
    path_effects,
    plot_sem_network,
    plot_sem_paths,
    resolve_network_syntax,
    sem_backend_status,
    sem_paths_frame,
)
from nvitk.stats.vessel_network import (
    VESSEL_NODES,
    canonical_node,
    network_frame,
    sem_model_syntax,
)
from nvitk.stats import (
    GLM_FAMILIES,
    NONLINEAR_MODELS,
    MeasurementSpec,
    COVARIANCE_STRUCTURES,
    DF_METHODS,
    fit_glm,
    fit_lme4,
    fit_mmrm,
    fit_nonlinear,
    LMROB_ESTIMATORS,
    LMROB_PSI,
    LMROB_SETTINGS,
    fit_lmrob,
    fit_ols,
    fit_or_load_mixedlm,
    mixedlm_info_dict,
    model_info_dict,
    mixedlm_to_lme4_formula,
    mmrm_backend_status,
    robust_backend_status,
    parse_mmrm_covariance,
    mmrm_emmeans,
    lmrob_weights_frame,
    plot_lme4_params,
    plot_lmrob_params,
    plot_mmrm_emmeans,
    plot_mmrm_params,
    plot_lmrob_weights,
    plot_mmrm_correlation,
    mmrm_correlation_matrix,
    plot_mixedlm_params,
    plot_nonlinear_fit,
    r_backend_status,
    validate_mmrm_data,
    render_mixedlm_info,
    subject_attribute_entries,
    subject_image_annotation_entries,
)
from nvitk.db.importers import read_tabular_source, tabular_sheet_names
from nvitk.stats.frame_ops import (
    COLUMN_TYPES,
    IDENTIFIER_RE,
    DerivedColumn,
    FilterRule,
    apply_column_renames,
    apply_column_types,
    apply_derived_columns,
    apply_reference_levels,
    apply_filter_rules,
    default_derived_name,
    derived_column_references,
    ensure_unique_columns,
    filtered_columns,
    rename_derived_references,
)
from nvitk.stats.mediation import (
    MediationSpec,
    plot_indirect_bootstrap,
    plot_indirect_by_level,
    plot_mediation_forest,
    plot_partial_paths_mediation,
    render_mediation_info,
)

from nvitk.gui.core.flow_layout import FlowRow
from nvitk.gui.core.geometry import cap_minimum_size, fit_to_screen
from nvitk.stats.brain_map import BRAIN_ATLASES, BRAIN_SURFACES, BRAIN_VIEWS
from nvitk.stats.voxelwise_map import (
    VIEW_KINDS as VOXELWISE_VIEW_KINDS,
    VOXELWISE_COLORMAPS,
    cut_axes_for,
    display_modes_for,
    supports_cut_coords,
    supports_opacity,
)

from .constants import (
    ANALYSIS_ASSOC_PANEL,
    ANALYSIS_BAYES,
    MAX_CATEGORICAL_LEVELS,
    ANALYSIS_FORMULA_KINDS,
    ANALYSIS_PANEL_KINDS,
    ANALYSIS_GLM,
    ANALYSIS_HINTS,
    ANALYSIS_ITEMS,
    ANALYSIS_LME4,
    ANALYSIS_LMROB,
    ANALYSIS_MRF,
    ANALYSIS_SEM,
    ANALYSIS_MEDIATION,
    ANALYSIS_MMRM,
    ANALYSIS_MIXEDLM,
    ANALYSIS_NONLINEAR,
    ANALYSIS_OLS,
    ANALYSIS_R_KINDS,
    CONFIG_VERSION,
    LME4_FAMILY_ITEMS,
    ROBUST_COV_ITEMS,
    DEFAULT_FORMULA,
    DEFAULT_GROUPS,
    DEFAULT_MODEL_NAME,
    DEFAULT_RE,
    DEFAULT_VC,
    PIPELINE_KIND_NEUROVASQ,
)
from .column_plot_dialog import ColumnPlotDialog
from .subject_plot_dialog import SubjectPlotDialog
from .combinations_dialog import RegionCombinationsDialog
from .db_publish import resolve_publish_target
from .derived import CovarianceTermDialog, DerivedColumnsDialog, SplineTermDialog
from .publish_dialog import PublishDerivedDialog
from .export import build_provenance_frame, export_analysis_frame, export_group_summary
from .frame_table import AnalysisFrameView, ColumnFilterDialog, FilterChipBar
from .helpers import (
    checked_variable_ids,
    grouping_columns,
    VISIT_ALL,
    checked_variable_series,
    checked_variable_visits,
    dropped_rows_note,
    filter_list_widget,
    open_repo,
    parse_vc_formula,
    populate_checklist,
    resolve_outcome_column,
    set_checked_variable_ids,
    set_variable_visits,
    statmodels_root,
)
from .measurements import FrameLoadWorker, MeasurementForm, MeasurementsWidget
from .mediation_panel import MediationFormPanel, MediationWorker
from .plot_view import PlotPanel
from .report import ModelReportPanel
from nvitk.gui.core.design import SPACE, SPACE_TIGHT
from .theme import apply_dark_theme, muted_label_style, theme_toggle_button

log = Logger()

# Mediation figures the plot pane can draw, keyed by the engines that can produce them.
def _scrollable(widget: QWidget) -> QScrollArea:
    """
    Wrap *widget* in a vertical scroll area so it stops dictating the window's proportions.

    A control column's ``minimumSizeHint`` is the sum of everything in it, and a
    :class:`QStackedWidget` reports the *largest* of its pages, so the tall mediation form was
    forcing ~485 px of minimum height on the controls row even while the shorter MixedLM form was
    showing. A splitter cannot shrink a child below its minimum, so the figure could never get the
    space it was allotted. Scrolling makes the minimum small and the requested sizes achievable.
    """
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    area.setWidget(widget)
    # Enough to show a couple of rows; the splitter is free to give it more.
    area.setMinimumHeight(90)
    return area


_MMRM_PLOTS: tuple[tuple[str, str], ...] = (
    ("Least-squares means", "emmeans"),
    ("Correlation between levels", "correlation"),
)

#: The Bayesian model's figures ("" is the default: the posterior prediction against x).
_BAYES_PLOTS: tuple[tuple[str, str], ...] = (
    ("Posterior prediction vs x", ""),
    ("Posterior forest (credible intervals)", "forest"),
    ("Trace plots (convergence)", "trace"),
    ("Posterior densities", "density"),
    ("Group effects (caterpillar)", "caterpillar"),
    ("Posterior predictive check", "ppc"),
)

_SEM_PLOTS: tuple[tuple[str, str], ...] = (
    ("Path coefficients", "paths"),
    ("Network diagram", "network"),
    ("Factor loadings", "loadings"),
    ("Modification indices", "modindices"),
)

#: Sub-views of the vascular map: what colour encodes. Kept separate from the estimate/p-value
#: split because "which vessel carries the most flow" and "where is the evidence" are different
#: questions and a single control conflating them would make the figure ambiguous to read.
#: Colormaps offered for the vascular map. Diverging ones are listed first because the default
#: view is an effect, where a meaningful midpoint matters more than perceptual uniformity.
_VASCULAR_COLORMAPS: tuple[tuple[str, str], ...] = (
    ("auto (diverging for effects)", ""),
    ("RdBu (diverging)", "RdBu_r"),
    ("coolwarm (diverging)", "coolwarm"),
    ("PuOr (diverging)", "PuOr_r"),
    ("viridis", "viridis"),
    ("magma", "magma"),
    ("cividis", "cividis"),
    ("plasma", "plasma"),
)

_VASCULAR_PLOTS: tuple[tuple[str, str], ...] = (
    # First, because it is the only coefficient view that gives *every* vessel a value: treatment
    # coding leaves the reference territory without a term, and a map with one artery missing reads
    # as a measurement failure rather than as a contrast baseline.
    ("Marginal mean per vessel", "emmeans"),
    ("Model estimate (grey = n.s.)", "estimate"),
    ("Model estimate (all vessels)", "estimate_all"),
    ("p-value (significant only)", "pvalue"),
    ("p-value (all vessels)", "pvalue_all"),
    ("Observed mean per vessel", "means"),
)

#: Sub-views of the brain map. Deliberately the same keys as :data:`_VASCULAR_PLOTS` so the two
#: displays are interchangeable from the window's point of view: switching Display from one to the
#: other keeps the view you were looking at instead of resetting the picker.
_BRAIN_PLOTS: tuple[tuple[str, str], ...] = (
    ("Marginal mean per parcel", "emmeans"),
    ("Model estimate (grey = n.s.)", "estimate"),
    ("Model estimate (all parcels)", "estimate_all"),
    ("p-value (significant only)", "pvalue"),
    ("p-value (all parcels)", "pvalue_all"),
    ("Observed mean per parcel", "means"),
)


#: Display keys that draw a *map of anatomy* rather than a family of curves. They share every
#: control the plot pane gates on (the figure picker, the group checklist, the colormap), so the
#: gating asks "is this a map" once instead of naming each one at every branch.
_MAP_DISPLAYS: frozenset[str] = frozenset({"vascular", "brain", "voxelwise"})

#: The one map that is *not* a view of the current fit. It reads a results folder written by
#: ``nvitk-voxelwise``, so it must bypass every gate that requires a fitted model, and it must
#: never be offered the fit's own contrast list, which describes a different model entirely.
_DISPLAY_VOXELWISE = "voxelwise"

_MRF_PLOTS: tuple[tuple[str, str], ...] = (
    ("Smoothed field", "field"),
    ("Adjacency graph", "graph"),
)

_LMROB_PLOTS: tuple[tuple[str, str], ...] = (
    ("Robust fit", "fit"),
    ("Robustness weights", "weights"),
)

_MEDIATION_PLOTS: tuple[tuple[str, str], ...] = (
    ("Path forest", "forest"),
    ("Indirect bootstrap", "bootstrap"),
    ("Indirect by level", "by_level"),
    ("Partial paths", "partial"),
)


class _SuspendedWindows(QObject):
    """The separate windows a session took off screen, and which are still owed a comeback.

    Hiding a window and closing one leave a widget in identical state (hidden, with an explicit
    show/hide flag), so a session returning to the screen cannot tell "I took this down" from
    "this was shut while I was away", and would put the second one back up. Watching for the close
    event is the only thing that separates them, which is why this is an event filter and not a
    list.
    """

    def __init__(self, parent: QObject | None = None) -> None:
        """Start empty; a session owns exactly one of these for its whole life."""
        super().__init__(parent)
        self._windows: list[QWidget] = []

    def hide_all(self, windows: Sequence[QWidget]) -> None:
        """Take *windows* off screen and note that each is owed a comeback."""
        for window in windows:
            if not any(window is held for held in self._windows):
                window.installEventFilter(self)
                self._windows.append(window)
            window.hide()

    def take(self) -> list[QWidget]:
        """Hand back the windows still owed a comeback, and stop tracking them."""
        windows, self._windows = self._windows, []
        for window in windows:
            try:
                window.removeEventFilter(self)
            except RuntimeError:
                pass
        return windows

    def eventFilter(self, obj: Any, event: Any) -> bool:
        """Drop a window from the set the moment anything closes it, and never eat the event."""
        if event.type() == QEvent.Close:
            self._windows = [held for held in self._windows if held is not obj]
            obj.removeEventFilter(self)
        return False


def _style_splitter(split: QSplitter) -> None:
    """Make a splitter's handle wide enough to grab, and stop panes collapsing to nothing."""
    split.setHandleWidth(SPACE)
    split.setChildrenCollapsible(False)


class StatmodelsWindow(QMainWindow):
    """Floating / maximizable MixedLM and mediation explorer."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        initial_pipeline_kind: str = PIPELINE_KIND_NEUROVASQ,
        embedded: bool = False,
    ) -> None:
        """
        Build the three-row layout and wire every signal handler.

        ``embedded`` builds the same window as one page of
        :class:`~nvitk.gui.panels.statmodels.sessions.StatmodelsShell`'s tab bar rather than as a
        window of its own. Both the ``Qt.Window`` flag and the screen-fitted size belong to the
        shell in that case: the flag would tear the page back out of its tab, and the size would
        put a 1700×1000 floor under a widget that has to fit whatever the shell gives it.
        """
        super().__init__(parent)
        self._embedded = bool(embedded)
        # The name the shell shows on this session's tab. Only used for provenance: the window
        # is perfectly usable standalone, where nothing ever sets it.
        self._session_name = ""
        self.setWindowTitle("nvitk Statmodels")
        if not self._embedded:
            self.setWindowFlags(self.windowFlags() | Qt.Window)
            # Preferred size, clamped to whatever screen this opens on: 1700×1000 runs
            # off a laptop display, taking the plot pane's right edge with it.
            fit_to_screen(self, 1700, 1000)
        apply_dark_theme(self)

        self._repo = open_repo()

        # analysis state
        self._analysis_df: pd.DataFrame | None = None   # as loaded, never mutated
        self._working_df: pd.DataFrame | None = None    # + derived columns, - filtered rows
        self._load_meta: dict[str, Any] | None = None
        self._derived: list[DerivedColumn] = []
        self._combinations: list[RegionCombination] = []
        self._filter_report: list[dict[str, Any]] = []
        # Set when the frame came from a saved training dataset: the recipe below (combinations,
        # derived columns, filters, reshape) is already baked into those rows, so re-applying it
        # would append a second copy of every ``mode="row"`` combination. Cleared by Reload data.
        self._prebuilt_frame: bool = False
        # {domain: {variable_id: [visit, ...]}}; one scan of each measurement table, kept for the
        # life of the panel because the covariate lists are rebuilt on every reload.
        self._visit_catalog: dict[str, dict[str, list[str]]] = {}
        # Wide = one row per subject, one column per vessel. Applied *after* derived columns and
        # filters, so a vessel-wise QC filter still gets to act on the rows it was written for.
        self._wide_mode: bool = False
        self._wide_coverage: pd.DataFrame | None = None
        self._wide_complete: int = 0
        # Measurement families melted back to long after the wide pivot (may be several at once).
        self._melt_families: list[str] = []
        # Visit families spread down the rows (one row per subject × visit), after the derived
        # columns so longitudinal summaries (AUC, slope...) are computed on the wide visit columns
        # and repeat on every visit row. The time column comes from *_melt_visit_time*.
        self._melt_visits: list[str] = []
        self._melt_visit_time: str = ""
        # Columns hidden from the working frame. Held as names rather than by dropping them from
        # ``_analysis_df``, so a reload or a restore brings them back without re-querying.
        self._dropped_columns: set[str] = set()
        # Per-column dtype overrides. A column's type decides whether a model term is a slope or a
        # set of contrasts, so it is part of the frame recipe rather than a display preference.
        self._column_types: dict[str, str] = {}
        # Treatment reference per factor. Both patsy and R contrast against a factor's first level,
        # so this is applied by reordering categories rather than by rewriting the formula.
        self._reference_levels: dict[str, str] = {}
        # Column renames, ``{name in the data: name in the frame}``. Applied to the loaded frame and
        # again after a reshape, since a column a melt creates (``pwv``) can be renamed too.
        self._column_renames: dict[str, str] = {}

        # result state
        self._last_result = None
        self._last_model_df: pd.DataFrame | None = None
        self._last_fit_meta: dict[str, Any] | None = None
        self._last_outcome: str | None = None
        self._mediation_bundle: dict[str, Any] | None = None
        # Association panel result ({"spec", "results", "note"}) and the run in flight.
        self._panel_bundle: dict[str, Any] | None = None
        self._panel_job: dict[str, Any] | None = None
        # External tables joined onto the frame by key (frame recipe), and their read cache.
        self._joined_tables: list[Any] = []
        self._join_cache: dict[Any, pd.DataFrame] = {}
        self._join_notes: list[str] = []
        # Group selection restored from a config, applied once the levels are known after a fit.
        self._pending_plot_groups: list[str] | None = None
        # Probing R shells out to Rscript; do it once, lazily.
        self._r_status = None
        self._mmrm_status = None
        self._robust_status = None

        # Separate windows (floated docks, modeless plot dialogs) taken off screen while
        # another session has the shell. See :meth:`suspend_detached_windows`.
        self._detached_hidden = _SuspendedWindows(self)

        # workers
        self._load_worker: FrameLoadWorker | None = None
        self._mediation_worker: MediationWorker | None = None

        # Napari-style shell
        # The figure is the work; everything else is a tool around it. So the
        # plot is the central widget and every control group is a dock the user
        # can tab, move, float or close, instead of three fixed splitter rows
        # that all competed with the figure for the same pixels.
        self.setDockOptions(
            QMainWindow.AnimatedDocks
            | QMainWindow.AllowTabbedDocks
            | QMainWindow.AllowNestedDocks
        )
        # Let the bottom dock (the dataframe) run the full width of the window.
        self.setCorner(Qt.BottomLeftCorner, Qt.BottomDockWidgetArea)
        self.setCorner(Qt.BottomRightCorner, Qt.BottomDockWidgetArea)

        self._plot = PlotPanel()
        self._plot.set_options_widget(self._build_plot_options())
        # Every figure, whichever plotter drew it, is shown in the session's style.
        self._plot.style_hook = self._apply_plot_style
        self._plot.set_map_options_widget(self._build_map_options())
        self._mediation_plot = self._plot.kind_combo()
        # Scrolled like the docks: the plot's own control boxes (groups list, axis
        # limits, options) add up to a ~430 px floor, and as the central widget that
        # floor became the window's. Scrolling keeps the window resizable to any
        # screen; the figure still fills the pane whenever it fits.
        self.setCentralWidget(_scrollable(self._plot))

        self._report = ModelReportPanel()

        self._docks: dict[str, QDockWidget] = {}
        data_dock = self._add_dock(
            "data", "Data", self._build_data_panel(initial_pipeline_kind), Qt.LeftDockWidgetArea
        )
        model_dock = self._add_dock(
            "model", "Model", _scrollable(self._build_model_panel()), Qt.LeftDockWidgetArea
        )
        covariates_dock = self._add_dock(
            "covariates", "Covariates", self._build_covariates_panel(), Qt.LeftDockWidgetArea
        )
        # One column, three tabs: the left dock is a workflow, not three things
        # to look at simultaneously.
        self.tabifyDockWidget(data_dock, model_dock)
        self.tabifyDockWidget(model_dock, covariates_dock)
        data_dock.raise_()
        # Tabs above the panel they switch, so the column reads top-down.
        self.setTabPosition(Qt.LeftDockWidgetArea, QTabWidget.North)
        for dock in (data_dock, model_dock, covariates_dock):
            self._hide_title_bar_while_tabbed(dock)

        self._add_dock("results", "Results", self._report, Qt.RightDockWidgetArea)
        self._add_dock(
            "frame", "Analysis dataframe", self._build_frame_box(), Qt.BottomDockWidgetArea
        )
        # The same pop-out / fullscreen controls the Napari panels carry. Only the
        # untabbed docks get them: a tabbed one has no title bar to put them in (
        # that is what _hide_title_bar_while_tabbed takes away), and its tab
        # already names it. A table is the panel most often wanted full-screen,
        # which is why this matters here more than anywhere else in the window.
        for key, title in (("frame", "Analysis dataframe"), ("results", "Results")):
            install_expand_button(self._docks[key], title)

        self.resizeDocks(
            [self._docks["data"], self._docks["results"]], [380, 400], Qt.Horizontal
        )
        self.resizeDocks([self._docks["frame"]], [260], Qt.Vertical)


        status = self.statusBar()
        self._status = QLabel(f"Dataset: {self._repo.root}  |  neurovasq pipeline: {NEUROVASQ_PIPELINE_ID}")
        self._status.setWordWrap(False)
        status.addWidget(self._status, 1)

        # Collapse the docks when iterating on a plot, so the figure gets the
        # window without closing panels one at a time. The results stay up: the
        # plot is read against them.
        self._btn_focus = QPushButton("Focus plot")
        self._btn_focus.setCheckable(True)
        self._btn_focus.setToolTip(
            "Give the plot the window, keeping the results beside it. "
            "Click again to bring the other panels back."
        )
        self._btn_focus.toggled.connect(self._on_focus_plot)
        status.addPermanentWidget(self._btn_focus)

        # This window is often the only one on screen (maximized, or opened
        # standalone from the CLI), so it carries its own theme switch rather than
        # sending you back to the Napari dock for it. No viewer is passed: the
        # switch finds one if this process has one, and does without if it does not.
        self._btn_theme = theme_toggle_button(parent=self)
        status.addPermanentWidget(self._btn_theme)

        # The workflow rail and the Explore dock (relayout.py), then the View menu, which lists
        # every dock, Explore included.
        from .relayout import install_relayout

        install_relayout(self)
        self._build_menus()

        # Snapshot the pristine arrangement for View -> Reset panel layout.
        self._default_dock_state = self.saveState()

        self._connect_signals()
        self._refresh_covariate_lists()
        self._measurements.set_specs([self._data_form.spec()])
        self._sync_analysis_type()

    # Construction
    def _add_dock(self, key: str, title: str, widget: QWidget, area: Any) -> QDockWidget:
        """Wrap *widget* in a named dock, add it to *area*, and register it under *key*."""
        dock = QDockWidget(title, self)
        # restoreState matches docks by object name; without one the saved
        # layout silently fails to come back.
        dock.setObjectName(f"statmodels_dock_{key}")
        # Scrolled, for the same reason the Napari dock tabs are: a dock passes its
        # content's minimum size up to the window, and one tall panel then stops the
        # window being resized down or made fullscreen.
        dock.setWidget(_scrollable(widget))
        dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        dock.setFeatures(
            QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )
        self.addDockWidget(area, dock)
        self._docks[key] = dock
        return dock

    def _hide_title_bar_while_tabbed(self, dock: QDockWidget) -> None:
        """Drop a tabified dock's title bar, since its tab already names it.

        The title bar comes back the moment the dock is floated, where it is the
        only handle to drag it by. Docked, the tab serves that purpose.
        """
        empty = QWidget(dock)
        empty.setFixedHeight(0)

        def _sync(floating: bool) -> None:
            """Show the real title bar only while the dock is floating."""
            dock.setTitleBarWidget(None if floating else empty)

        dock.topLevelChanged.connect(_sync)
        _sync(dock.isFloating())

    def _build_menus(self) -> None:
        """A View menu that can bring a closed panel back, and reset the arrangement."""
        view = self.menuBar().addMenu("&View")
        for key, dock in self._docks.items():
            action = dock.toggleViewAction()
            action.setText(dock.windowTitle())
            view.addAction(action)
        view.addSeparator()
        reset = view.addAction("Reset panel layout")
        reset.setToolTip("Return every panel to its default position and size.")
        reset.triggered.connect(self._reset_dock_layout)

    def _encoded_dock_state(self) -> str:
        """The current dock arrangement as base64, for the JSON config."""
        try:
            return bytes(self.saveState().toBase64()).decode("ascii")
        except Exception:
            return ""

    def _restore_encoded_dock_state(self, encoded: Any) -> None:
        """Restore a dock arrangement previously written by :meth:`_encoded_dock_state`."""
        if not isinstance(encoded, str) or not encoded:
            return
        try:
            from qtpy.QtCore import QByteArray

            self.restoreState(QByteArray.fromBase64(encoded.encode("ascii")))
        except Exception:
            # A layout from another Qt build is not worth failing a config load over.
            pass

    def dock_sizes(self) -> dict[str, list[Any]]:
        """``{dock key: [area, size]}`` for every docked, visible panel.

        The width for a panel on the left or right, the height for one on the top or bottom:
        the one dimension a dock area lets the user drag. Saved beside the ``saveState`` blob
        because that blob cannot be relied on for sizes: restored into a window that is not yet
        laid out at its final size, Qt clamps the dock extents to the provisional one, and the
        panels come back narrow however wide they were left.
        """
        areas = {
            Qt.LeftDockWidgetArea: "left", Qt.RightDockWidgetArea: "right",
            Qt.TopDockWidgetArea: "top", Qt.BottomDockWidgetArea: "bottom",
        }
        out: dict[str, list[Any]] = {}
        for key, dock in self._docks.items():
            # The panel on screen: a tab hidden behind another reports itself visible
            # but was never laid out, and its provisional extent would shrink the whole group.
            if dock.isFloating() or not dock.isVisible() or dock.visibleRegion().isEmpty():
                continue
            area = areas.get(self.dockWidgetArea(dock))
            if area is None:
                continue
            size = dock.width() if area in ("left", "right") else dock.height()
            out[key] = [area, int(size)]
        return out

    def apply_dock_sizes(self, sizes: Any) -> None:
        """Re-apply :meth:`dock_sizes` output (ignores panels that moved or vanished)."""
        if not isinstance(sizes, dict):
            return
        areas = {
            "left": Qt.LeftDockWidgetArea, "right": Qt.RightDockWidgetArea,
            "top": Qt.TopDockWidgetArea, "bottom": Qt.BottomDockWidgetArea,
        }
        horizontal: tuple[list, list] = ([], [])
        vertical: tuple[list, list] = ([], [])
        covered: set[int] = set()
        for key, entry in sizes.items():
            dock = self._docks.get(str(key))
            try:
                area, size = str(entry[0]), int(entry[1])
            except (TypeError, ValueError, IndexError):
                continue
            if dock is None or dock.isFloating() or size <= 0 or id(dock) in covered:
                continue
            if self.dockWidgetArea(dock) != areas.get(area):
                continue  # rearranged since: the stored extent no longer applies
            # One extent per tab group: its members share one rectangle.
            covered.add(id(dock))
            covered.update(id(d) for d in self.tabifiedDockWidgets(dock))
            target = horizontal if area in ("left", "right") else vertical
            target[0].append(dock)
            target[1].append(size)
        if horizontal[0]:
            self.resizeDocks(horizontal[0], horizontal[1], Qt.Horizontal)
        if vertical[0]:
            self.resizeDocks(vertical[0], vertical[1], Qt.Vertical)

    def _reset_dock_layout(self) -> None:
        """Put every dock back where it started."""
        if self._default_dock_state is not None:
            self.restoreState(self._default_dock_state)
        for dock in self._docks.values():
            dock.show()
        self._docks["data"].raise_()

    def _build_covariates_panel(self) -> QWidget:
        """The two covariate lists stacked in one dock, since they are used together."""
        split = QSplitter(Qt.Vertical)
        _style_splitter(split)
        split.addWidget(self._build_covariate_box("Clinical", "clinical"))
        split.addWidget(self._build_covariate_box("Cognitive", "cognitive"))
        split.setSizes([300, 300])
        return split

    def _build_data_panel(self, initial_pipeline_kind: str) -> QWidget:
        """
        The primary measurement selector above the measurement list.

        Stacked rather than side by side: this is a dock column now, so height is
        the cheap axis and width is the scarce one. Side by side was the right
        answer when it was a full-width row competing with the figure for height.
        """
        split = QSplitter(Qt.Vertical)
        _style_splitter(split)

        box = QGroupBox("Data selection")
        box_lay = QVBoxLayout(box)
        box_lay.setContentsMargins(0, 0, 0, 0)
        box_lay.setSpacing(SPACE_TIGHT)
        self._data_form = MeasurementForm(self._repo)
        self._data_form.apply_spec(MeasurementSpec(pipeline_kind=initial_pipeline_kind))
        box_lay.addWidget(self._data_form)
        self._btn_reload = QPushButton("Reload data")
        box_lay.addWidget(self._btn_reload)
        box_lay.addStretch(1)
        split.addWidget(_scrollable(box))

        self._measurements = MeasurementsWidget(self._repo)
        split.addWidget(self._measurements)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        split.setSizes([420, 320])
        return split

    def _build_model_panel(self) -> QWidget:
        """Top-right: the analysis-type switch over the MixedLM / mediation forms."""
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)

        type_row = QHBoxLayout()
        type_row.addWidget(QLabel("Analysis type"))
        self._analysis_type = QComboBox()
        for label, key in ANALYSIS_ITEMS:
            self._analysis_type.addItem(label, key)
        type_row.addWidget(self._analysis_type, stretch=1)
        lay.addLayout(type_row)

        self._analysis_hint = QLabel("")
        self._analysis_hint.setWordWrap(True)
        self._analysis_hint.setStyleSheet(muted_label_style())
        lay.addWidget(self._analysis_hint)

        self._model_stack = QStackedWidget()
        self._model_stack.addWidget(self._build_formula_box())      # MixedLM / OLS / GLM
        self._model_stack.addWidget(self._build_nonlinear_box())
        self._mediation_form = MediationFormPanel()
        self._model_stack.addWidget(self._mediation_form)
        from .association_panel import PanelFormPanel

        self._panel_form = PanelFormPanel()
        self._model_stack.addWidget(self._panel_form)
        lay.addWidget(self._model_stack, stretch=1)
        lay.addWidget(self._build_model_actions())
        return panel

    def _build_nonlinear_box(self) -> QWidget:
        """Non-linear curve fit: one predictor, one response, an explicit parametric shape."""
        box = QGroupBox("Non-linear curve fit")
        box_lay = QVBoxLayout(box)

        form = QFormLayout()
        self._nl_model = QComboBox()
        for key, spec in NONLINEAR_MODELS.items():
            self._nl_model.addItem(f"{spec.label} — {spec.expression}", key)
        self._nl_model.currentIndexChanged.connect(self._on_nonlinear_model_changed)
        self._nl_x = QComboBox()
        self._nl_y = QComboBox()
        self._nl_p0 = QLineEdit()
        self._nl_p0.setPlaceholderText("(optional) starting values, comma separated")
        form.addRow("Curve", self._nl_model)
        form.addRow("x (predictor)", self._nl_x)
        form.addRow("y (response)", self._nl_y)
        form.addRow("Start values", self._nl_p0)
        box_lay.addLayout(form)

        self._nl_hint = QLabel("")
        self._nl_hint.setWordWrap(True)
        self._nl_hint.setStyleSheet(muted_label_style())
        box_lay.addWidget(self._nl_hint)

        row = QHBoxLayout()
        self._btn_nl_fit = QPushButton("Fit curve")
        self._btn_nl_fit.clicked.connect(self._on_fit)
        row.addWidget(self._btn_nl_fit)
        row.addStretch(1)
        box_lay.addLayout(row)
        box_lay.addStretch(1)
        self._on_nonlinear_model_changed()
        return box

    def _on_nonlinear_model_changed(self) -> None:
        """Describe the selected curve and the parameters it will estimate."""
        spec = NONLINEAR_MODELS.get(str(self._nl_model.currentData() or ""))
        if spec is None:
            self._nl_hint.setText("")
            return
        self._nl_hint.setText(
            f"{spec.description}  Parameters: {', '.join(spec.params)}. "
            "Leave the start values blank to let them be estimated from the data."
        )
        self._nl_p0.setPlaceholderText(
            f"(optional) {len(spec.params)} values: {', '.join(spec.params)}"
        )

    def _build_formula_box(self) -> QWidget:
        """The MixedLM formulation fields, action buttons and plot options."""
        box = QGroupBox("Model formulation")
        box_lay = QVBoxLayout(box)

        form = QFormLayout()
        self._formula = QPlainTextEdit(DEFAULT_FORMULA)
        self._formula.setToolTip(
            "Patsy formula. The left-hand side should be a column of the analysis frame — add a "
            "derived column (e.g. log_pi) rather than writing log(pi) here, so the transformed "
            "outcome can also be plotted and filtered."
        )
        self._groups = QLineEdit(DEFAULT_GROUPS)
        self._re_formula = QLineEdit(DEFAULT_RE)
        self._vc_formula = QLineEdit(DEFAULT_VC)
        self._model_name = QLineEdit(DEFAULT_MODEL_NAME)

        # GLM-only: the link is where a GLM's non-linearity lives.
        self._glm_family = QComboBox()
        for key, spec in GLM_FAMILIES.items():
            self._glm_family.addItem(spec.label, key)
        self._glm_family.currentIndexChanged.connect(self._on_glm_family_changed)
        self._glm_link = QComboBox()
        self._glm_family_label = QLabel("Family")
        self._glm_link_label = QLabel("Link")

        # OLS-only.
        self._robust = QComboBox()
        for label, key in ROBUST_COV_ITEMS:
            self._robust.addItem(label, key)
        self._robust_label = QLabel("Std. errors")
        self._robust.setToolTip(
            "Robust standard errors change the inference, not the coefficients. Cluster-robust "
            "allows rows sharing a value of the chosen column (a subject's two sides, say) to be "
            "correlated."
        )
        self._cluster_col = QComboBox()
        self._cluster_col.setToolTip("Rows with the same value form one cluster.")
        self._robust_row = QWidget()
        robust_lay = QHBoxLayout(self._robust_row)
        robust_lay.setContentsMargins(0, 0, 0, 0)
        robust_lay.addWidget(self._robust, stretch=1)
        robust_lay.addWidget(self._cluster_col, stretch=1)
        self._robust.currentIndexChanged.connect(self._sync_cluster_combo)
        self._standardize = QCheckBox("Standardize — z-score continuous variables (β per SD)")
        self._standardize.setToolTip(
            "Z-score every continuous column of the formula on the complete-case rows the model is "
            "fitted on; binary columns stay 0/1. OLS coefficients become SD of outcome per SD of "
            "predictor; with a logistic GLM the outcome is left alone and coefficients are log-odds "
            "per SD. The plot then shows the scaled values."
        )
        self._standardize_label = QLabel("Scale")

        self._groups_label = QLabel("groups")
        self._re_label = QLabel("re_formula")
        self._vc_label = QLabel("vc_formula")

        # R / lme4 only.
        self._lme4_family = QComboBox()
        for label, key in LME4_FAMILY_ITEMS:
            self._lme4_family.addItem(label, key)
        self._lme4_family_label = QLabel("Family")
        # The odds / rate-ratio forest depends on the family: refresh the figure list with it.
        self._glm_family.currentIndexChanged.connect(lambda *_: self._sync_analysis_type())
        self._lme4_family.currentIndexChanged.connect(lambda *_: self._sync_analysis_type())
        self._lme4_reml = QCheckBox("REML")
        self._lme4_reml.setChecked(True)
        self._lme4_reml.setToolTip(
            "Restricted maximum likelihood — leave on for variance estimates. Turn it off to "
            "compare models differing in their fixed effects by likelihood, where REML fits are "
            "not comparable.\n\n"
            "Note: pymer4 0.9 does not expose this — lmerTest's default (REML on) is always used. "
            "Use the statsmodels MixedLM engine if you need ML estimation."
        )
        self._lme4_reml_label = QLabel("Estimation")

        # R / mmrm only. The covariance structure is written into the formula the way it is in R,
        # ``+ us(territory | subject_uid)``, so there are no separate controls for it. Only the
        # arguments that are not part of the formula get their own widgets.
        self._mmrm_method = QComboBox()
        for key, spec in DF_METHODS.items():
            self._mmrm_method.addItem(spec.label, key)
        self._mmrm_method.setToolTip(
            "\n".join(f"{s.label}: {s.description}" for s in DF_METHODS.values())
        )
        self._mmrm_method_label = QLabel("Denominator df")

        # R / robustbase only. lmrob takes a plain formula: the estimator and the loss function are
        # what shape the fit, so they are the only extra controls.
        self._lmrob_method = QComboBox()
        for key, spec in LMROB_ESTIMATORS.items():
            self._lmrob_method.addItem(spec.label, key)
        self._lmrob_method.setToolTip(
            "\n\n".join(f"{s.label}: {s.description}" for s in LMROB_ESTIMATORS.values())
        )
        self._lmrob_method_label = QLabel("Estimator")
        self._lmrob_psi = QComboBox()
        for key, description in LMROB_PSI.items():
            self._lmrob_psi.addItem(description, key)
        self._lmrob_psi.setToolTip(
            "How fast a residual's influence is cut off as it grows. Redescending functions give "
            "extreme observations zero weight; Huber only bounds their influence."
        )
        self._lmrob_psi_label = QLabel("Loss (psi)")
        self._lmrob_setting = QComboBox()
        for key, description in LMROB_SETTINGS.items():
            self._lmrob_setting.addItem(description, key)
        self._lmrob_setting.setToolTip(
            "A published control preset. Choosing one overrides the estimator and loss above."
        )
        self._lmrob_setting_label = QLabel("Preset")

        from nvitk.gui.core.widgets import resizable  # drag the handle under it to resize

        form.addRow("Formula", resizable(self._formula, height=80, pref_key="statmodels.formula"))
        form.addRow(self._groups_label, self._groups)
        form.addRow(self._re_label, self._re_formula)
        form.addRow(self._vc_label, self._vc_formula)
        form.addRow(self._glm_family_label, self._glm_family)
        form.addRow(self._glm_link_label, self._glm_link)
        form.addRow(self._lme4_family_label, self._lme4_family)
        form.addRow(self._lme4_reml_label, self._lme4_reml)
        form.addRow(self._mmrm_method_label, self._mmrm_method)
        # Bayesian hierarchical model only: how long to sample, and how wide the priors are.
        from qtpy.QtWidgets import QSpinBox

        self._bayes_chains = QSpinBox()
        self._bayes_chains.setRange(1, 16)
        self._bayes_chains.setValue(4)
        self._bayes_chains.setToolTip("Independent chains: their agreement (R-hat) is the convergence check; keep 4.")
        self._bayes_draws = QSpinBox()
        self._bayes_draws.setRange(100, 50000)
        self._bayes_draws.setSingleStep(500)
        self._bayes_draws.setValue(1000)
        self._bayes_draws.setToolTip("Draws kept per chain after warm-up (posterior sample size = chains × draws).")
        self._bayes_warmup = QSpinBox()
        self._bayes_warmup.setRange(50, 50000)
        self._bayes_warmup.setSingleStep(500)
        self._bayes_warmup.setValue(1000)
        self._bayes_warmup.setToolTip("Iterations discarded at the start of each chain while it finds the posterior.")
        sampling = QWidget()
        sampling_lay = QHBoxLayout(sampling)
        sampling_lay.setContentsMargins(0, 0, 0, 0)
        for text, widget in (("chains", self._bayes_chains), ("draws", self._bayes_draws), ("warm-up", self._bayes_warmup)):
            sampling_lay.addWidget(QLabel(text))
            sampling_lay.addWidget(widget)
        sampling_lay.addStretch(1)
        self._bayes_sampling = sampling
        self._bayes_sampling_label = QLabel("Sampling")
        form.addRow(self._bayes_sampling_label, sampling)
        self._bayes_prior = QDoubleSpinBox()
        self._bayes_prior.setRange(0.1, 50.0)
        self._bayes_prior.setSingleStep(0.5)
        self._bayes_prior.setValue(2.5)
        self._bayes_prior.setToolTip(
            "Width of the coefficients' priors, in SD(outcome) per SD(predictor): 2.5 lets an effect move the "
            "outcome by a few standard deviations (weakly informative, rstanarm's default); larger is vaguer.")
        self._bayes_seed = QSpinBox()
        self._bayes_seed.setRange(0, 2_000_000_000)
        self._bayes_seed.setValue(1234)
        self._bayes_seed.setToolTip("Random seed: the same seed reproduces the same draws.")
        priors = QWidget()
        priors_lay = QHBoxLayout(priors)
        priors_lay.setContentsMargins(0, 0, 0, 0)
        priors_lay.addWidget(QLabel("prior scale"))
        priors_lay.addWidget(self._bayes_prior)
        priors_lay.addWidget(QLabel("seed"))
        priors_lay.addWidget(self._bayes_seed)
        priors_lay.addStretch(1)
        self._bayes_priors = priors
        self._bayes_priors_label = QLabel("Priors")
        form.addRow(self._bayes_priors_label, priors)
        # SEM and MRF only.
        self._sem_backend = QComboBox()
        self._sem_backend.addItem("auto — semopy if present, else lavaan", "")
        self._sem_backend.addItem("semopy (Python)", "semopy")
        self._sem_backend.addItem("lavaan (R)", "lavaan")
        self._sem_backend_label = QLabel("SEM backend")
        self._sem_standardize = QCheckBox("Standardize variables")
        self._sem_standardize.setChecked(True)
        self._sem_standardize.setToolTip(
            "Flows in mL/min and ages in years differ by two orders of magnitude, which makes the "
            "raw path coefficients incomparable and the optimiser badly conditioned. Standardizing "
            "puts every path on the same SD-per-SD scale."
        )
        self._sem_standardize_label = QLabel("Scaling")

        self._sem_estimator = QComboBox()
        for key, description in SEM_ESTIMATORS.items():
            self._sem_estimator.addItem(f"{key} — {description.split('—')[-1].strip()}", key)
        self._sem_estimator.setToolTip(
            "How the model is estimated.\n\n"
            + "\n".join(f"{k}: {v}" for k, v in SEM_ESTIMATORS.items())
            + "\n\nMLR is the safe choice when the residuals are skewed — the estimates are the "
            "same as ML, only the standard errors change. semopy accepts ML, GLS and WLS; it has "
            "no MLR and falls back to ML."
        )
        self._sem_estimator_label = QLabel("Estimator")

        self._sem_missing = QComboBox()
        self._sem_missing.addItem("listwise — drop incomplete rows", "listwise")
        self._sem_missing.addItem("FIML — use every observed value", "fiml")
        self._sem_missing.setToolTip(
            "What to do with missing values.\n\n"
            "Listwise deletion keeps only subjects measured on *every* modelled variable, so the "
            "sparsest term decides the sample size — a model with one 40%-covered vessel is fitted "
            "on 40% of the cohort.\n"
            "FIML uses each subject's observed values instead and is the better default whenever "
            "the missingness is unrelated to what is missing."
        )
        self._sem_missing_label = QLabel("Missing data")

        self._sem_group = QComboBox()
        self._sem_group.setToolTip(
            "Fit the same model separately in each level of this column, so the paths themselves "
            "are free to differ between groups.\n\n"
            "Different from adding the column as a covariate, which only shifts the means and "
            "assumes every path is shared. lavaan only — semopy has no multi-group support."
        )
        self._sem_group_label = QLabel("Multi-group")

        self._mrf_family = QComboBox()
        for key, description in GAM_FAMILIES.items():
            self._mrf_family.addItem(description, key)
        self._mrf_family_label = QLabel("Family")
        self._mrf_method = QComboBox()
        for key, description in GAM_METHODS.items():
            self._mrf_method.addItem(description, key)
        self._mrf_method_label = QLabel("Smoothing")

        form.addRow(self._sem_backend_label, self._sem_backend)
        form.addRow(self._sem_estimator_label, self._sem_estimator)
        form.addRow(self._sem_missing_label, self._sem_missing)
        form.addRow(self._sem_group_label, self._sem_group)
        form.addRow(self._sem_standardize_label, self._sem_standardize)
        form.addRow(self._mrf_family_label, self._mrf_family)
        form.addRow(self._mrf_method_label, self._mrf_method)
        form.addRow(self._lmrob_method_label, self._lmrob_method)
        form.addRow(self._lmrob_psi_label, self._lmrob_psi)
        form.addRow(self._lmrob_setting_label, self._lmrob_setting)
        form.addRow(self._robust_label, self._robust_row)
        form.addRow(self._standardize_label, self._standardize)
        box_lay.addLayout(form)

        term_row = QHBoxLayout()
        self._btn_network_syntax = QPushButton("Insert network syntax")
        self._btn_network_syntax.setToolTip(
            "Write the vascular path model into the formula box — one equation per junction, built "
            "from the vessels actually present, with the current covariates added to each."
        )
        self._btn_network_syntax.clicked.connect(self._on_insert_network_syntax)
        term_row.addWidget(self._btn_network_syntax)
        self._btn_lme4_convert = QPushButton("Convert MixedLM → lme4")
        self._btn_lme4_convert.setToolTip(
            "Rewrite the current groups / re_formula / vc_formula as one lme4 formula, so an "
            "existing MixedLM specification can be moved across without retyping it."
        )
        self._btn_lme4_convert.clicked.connect(self._on_convert_to_lme4)
        term_row.addWidget(self._btn_lme4_convert)
        self._btn_insert_covariance = QPushButton("Insert covariance term…")
        self._btn_insert_covariance.setToolTip(
            "Build an mmrm covariance term — us(territory | subject_uid) and the other eight "
            "structures — and insert it into the formula at the cursor."
        )
        self._btn_insert_covariance.clicked.connect(self._on_insert_covariance_term)
        term_row.addWidget(self._btn_insert_covariance)
        self._btn_insert_term = QPushButton("Insert curved term…")
        self._btn_insert_term.setToolTip(
            "Add a spline or polynomial term to the formula, for a predictor whose effect is not a "
            "straight line. The model stays linear in its parameters, so the coefficient table and "
            "the marginal-means plot work exactly as before."
        )
        self._btn_insert_term.clicked.connect(self._on_insert_term)
        term_row.addWidget(self._btn_insert_term)
        term_row.addStretch(1)
        box_lay.addLayout(term_row)

        # Only the run action lives on this page. Save, load and redraw act on the panel rather
        # than on a formula, and they sit below the stack so every analysis type has them; see
        # :meth:`_build_model_actions`.
        btn_row = QHBoxLayout()
        self._btn_fit = QPushButton("Fit model")
        btn_row.addWidget(self._btn_fit)
        btn_row.addStretch(1)
        box_lay.addLayout(btn_row)

        box_lay.addStretch(1)
        return box

    def _build_model_actions(self) -> QWidget:
        """
        Save / load / redraw, below the formulation stack so they belong to the panel.

        These used to live inside the MixedLM formulation page, which meant selecting Mediation or
        Non-linear (both of which are whole pages of their own, with their own run buttons)
        switched the stack and took Save model and Load model away with it. A mediation result was
        saveable only by switching the analysis type back first, and there was nothing to say so.
        """
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(SPACE_TIGHT)

        # The save name belongs here rather than on the formulation page for the same reason the
        # buttons do: without it, every mediation went to <root>/model/ and overwrote the last one,
        # because the field that names the folder was on a page the mediation user never sees.
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Model name (save)"))
        self._model_name.setToolTip(
            "Folder under the configured model directory that Save model writes into."
        )
        name_row.addWidget(self._model_name, stretch=1)
        lay.addLayout(name_row)

        row = FlowRow()
        flow = row.flow()
        self._btn_save = QPushButton("Save model")
        self._btn_save.setToolTip(
            "Write the configuration, the result, the report and the exact rows it was trained on "
            "into the model folder.\n\n"
            "Works for a mediation run too: its path table, per-level table and bootstrap draws "
            "are written, so reopening it does not mean re-running the bootstrap."
        )
        self._btn_load = QPushButton("Load model…")
        self._btn_load.setToolTip(
            "Restore a saved result's settings, its report and its frame — a fitted model or a "
            "mediation bundle, whichever the folder was last saved with."
        )
        self._btn_load_data = QPushButton("Load dataset…")
        self._btn_load_data.setToolTip(
            "Load only the frame of a saved model, without touching the current settings."
        )
        self._btn_plot = QPushButton("Refresh plot")
        self._btn_plot.setToolTip("Redraw the current figure with the options above it.")
        for btn in (self._btn_save, self._btn_load, self._btn_load_data, self._btn_plot):
            flow.addWidget(btn)
        lay.addWidget(row)
        return panel

    def _build_plot_options(self) -> QWidget:
        """Plot display / QC gate / mode / x / points, laid out for the plot pane's own top row."""
        # Flow, not horizontal: this row grew to a dozen-plus controls, and a QHBoxLayout's minimum
        # width is their sum, which Qt enforces as the *window's* minimum, locking it wider than
        # the screen. Wrapping keeps the minimum at the widest single control.
        widget = FlowRow()
        lay = widget.flow()

        # Show the rows the analysis dataframe's filters removed, in grey, so a filter's effect is
        # visible on the plot. A plain toggle rather than a metric picker: the filters already live
        # on the frame, and asking the plot to re-derive a second, different exclusion was confusing
        # and let the two disagree.
        self._show_filtered = QCheckBox("Show filtered")
        self._show_filtered.setToolTip(
            "Draw the observations removed by the active dataframe filters in grey instead of "
            "hiding them, so you can see whether a filter took out a coherent cluster or scattered "
            "noise.\nDisabled when no filter is active — there is nothing to show."
        )
        self._show_filtered.stateChanged.connect(lambda *_: self._on_plot())

        # Matplotlib by default; the interactive backend is opt-in per plot.
        from nvitk.gui.core.widgets import IconButton

        self._interactive_plot = IconButton("target", checkable=True)
        self._interactive_plot.setToolTip(
            "Render with Plotly instead of Matplotlib: hover a point for its subject and values, "
            "drag to zoom, click a legend entry to hide a series.\n"
            "Matplotlib is the default — it is what the axis-limit sliders act on and what exports "
            "as a publication figure."
        )
        self._interactive_plot.toggled.connect(
            lambda *_: (self._sync_analysis_type(), self._on_plot())
        )

        self._plot_display = QComboBox()
        self._plot_display.addItem("Overview", "overview")
        self._plot_display.addItem("Grouped", "grouped")
        self._plot_display.addItem("Vascular map", "vascular")
        self._plot_display.addItem("Brain map", "brain")
        self._plot_display.addItem("Voxelwise", _DISPLAY_VOXELWISE)
        self._display_tooltip = (
            "Overview draws every group on one pair of axes.\n"
            "Grouped splits them into a grid of anatomical panels — carotids / anterior / "
            "posterior / venous for vessels, lobes for cortical parcels — each autoscaled to its "
            "own range, so a venous measurement no longer flattens an arterial one.\n"
            "Vascular map draws each vessel's estimate on a schematic of the circle of Willis and "
            "the dural sinuses, so a pattern across the anatomy — both carotids together, the "
            "posterior circulation alone — is visible instead of being spread down a forest plot.\n"
            "Brain map does the same for the parenchymal measurements — ASL perfusion, T1 "
            "volumetry — on the cortical surface, since those are parcellated by Desikan rather "
            "than by vessel. Grey means measured but not significant; an unpainted parcel means "
            "the model has no estimate for it, which is not the same thing.\n"
            "Voxelwise loads a finished FSL randomise results folder and draws its corrected "
            "p-maps. Alone among the displays it is not a view of the fit above — it has its own "
            "cohort, design and permutations, written by `nvitk-voxelwise run`. The colours are "
            "1 - p, so 0.95 means p < 0.05.\n"
            "The other displays are a view of the same fit: the population estimate is identical "
            "in every panel."
        )
        self._plot_display.setToolTip(self._display_tooltip)

        self._plot_mode = QComboBox()
        self._plot_mode.addItem("auto", "auto")
        self._plot_mode.addItem("continuous (scatter + regression)", "continuous")
        self._plot_mode.addItem("categorical (marginal means)", "categorical")
        self._plot_x = QComboBox()
        self._plot_x.setMinimumWidth(140)
        # Which factor the curves are coloured by. For lme4 this used to be the random grouping
        # factor and nothing else, which draws 510 subject curves for a model whose interesting
        # structure is a 17-level fixed effect.
        self._plot_group = QComboBox()
        self._plot_group.setMinimumWidth(120)
        self._plot_group.setToolTip(
            "Categorical column the plot splits and colours by — one curve, or one set of marginal "
            "means, per level.\n\n"
            "Independent of the model: this only decides how the figure is drawn, not what was "
            "fitted. Defaults to the model's own grouping factor. Point it at a different column "
            "to colour by sex, by a binned covariate, or by a territory column that a region "
            "combination has just added a level to."
        )
        self._plot_group_label = QLabel("colour by")

        # Vascular-map-only controls
        self._vasc_cmap = QComboBox()
        for label, key in _VASCULAR_COLORMAPS:
            self._vasc_cmap.addItem(label, key)
        self._vasc_cmap.setToolTip(
            "Colormap for the vascular map.\n\n"
            "Diverging maps (RdBu, coolwarm) centre on zero and are the right choice for an effect "
            "— the midpoint is 'no change'. Sequential maps (viridis, magma) have no meaningful "
            "midpoint and suit a magnitude such as a mean or a p-value."
        )
        self._vasc_cmap.currentIndexChanged.connect(lambda *_: self._on_plot())
        self._vasc_cmap_label = QLabel("cmap")

        self._vasc_contrast = QComboBox()
        self._vasc_contrast.setMinimumWidth(120)
        self._vasc_contrast.setToolTip(
            "Which side of an interaction to draw.\n\n"
            "With a term like 'territory * sex' the model estimates a different vessel profile per "
            "group. The main effect is the profile at the interacting factor's reference level; "
            "picking a contrast adds the interaction, giving that group's own profile.\n"
            "The p-value shown then belongs to the interaction — it tests whether the vessel's "
            "effect differs between groups."
        )
        self._vasc_contrast.currentIndexChanged.connect(lambda *_: self._on_plot())
        self._vasc_contrast_label = QLabel("contrast")

        # Voxelwise-only controls
        # A results folder, not a fit: this display is load-only by design. Running an analysis
        # belongs to `nvitk-voxelwise run` and the napari tool, both of which write a folder this
        # picker then reads: one implementation, three ways in.
        self._vox_dir = QLineEdit()
        self._vox_dir.setMinimumWidth(220)
        self._vox_dir.setPlaceholderText("randomise results folder…")
        self._vox_dir.setToolTip(
            "Folder written by `nvitk-voxelwise run` — the one holding manifest.json and the "
            "<root>_tfce_corrp_tstat*.nii.gz maps, not its parent."
        )
        self._vox_dir.editingFinished.connect(
            lambda: (self._sync_map_contrasts(self._map_display()), self._on_plot())
        )
        self._vox_dir_label = QLabel("results")
        self._vox_browse = QPushButton("Browse…")
        self._vox_browse.clicked.connect(self._pick_voxelwise_dir)

        # The threshold is a *window* on 1 - p, not a single cut. 0.95 - 1.000 is the conventional
        # p < 0.05; narrowing the top to 0.99 isolates the marginal shell from the voxels that pass
        # overwhelmingly, which no single threshold can express.
        self._vox_pmin = QDoubleSpinBox()
        self._vox_pmin.setRange(0.0, 1.0)
        self._vox_pmin.setDecimals(3)
        self._vox_pmin.setSingleStep(0.005)
        self._vox_pmin.setValue(0.950)
        self._vox_pmin.setMaximumWidth(90)
        self._vox_pmin.setToolTip(
            "Lower edge of the 1 - p window. 0.950 is p < 0.05, 0.990 is p < 0.01.\n"
            "Voxels below it are zeroed rather than dimmed: 1 - p = 0.6 is no evidence, and a "
            "faint colour would say otherwise."
        )
        self._vox_pmin.valueChanged.connect(lambda *_: self._on_plot())
        self._vox_pmin_label = QLabel("1-p ≥")

        self._vox_pmax = QDoubleSpinBox()
        self._vox_pmax.setRange(0.0, 1.0)
        self._vox_pmax.setDecimals(3)
        self._vox_pmax.setSingleStep(0.005)
        self._vox_pmax.setValue(1.000)
        self._vox_pmax.setMaximumWidth(90)
        self._vox_pmax.setToolTip(
            "Upper edge of the 1 - p window. Leave at 1.000 for a plain threshold.\n"
            "Below 1.000 this hides the *most* significant voxels as well as the least, so the "
            "figure is a window and not a threshold — the caption says so."
        )
        self._vox_pmax.valueChanged.connect(lambda *_: self._on_plot())
        self._vox_pmax_label = QLabel("≤")

        self._vox_cmap = QComboBox()
        for label, key in VOXELWISE_COLORMAPS:
            self._vox_cmap.addItem(label, key)
        self._vox_cmap.setToolTip(
            "Colormap for the map.\n\n"
            "Sequential only: 1 - p is one-sided and has no meaningful midpoint, so a diverging "
            "map would invite centring a quantity that cannot be centred."
        )
        self._vox_cmap.currentIndexChanged.connect(lambda *_: self._on_plot())
        self._vox_cmap_label = QLabel("cmap")

        self._vox_display_mode = QComboBox()
        self._vox_display_mode.setMinimumWidth(90)
        self._vox_display_mode.setToolTip(
            "Which projection or slice layout to draw.\n\n"
            "The glass brain and the slice view accept different sets — 'lyrz' is a four-panel "
            "projection only the glass brain has, 'mosaic' only the slice view — so this list "
            "changes with the figure picker."
        )
        self._vox_display_mode.currentIndexChanged.connect(
            lambda *_: (self._sync_analysis_type(), self._on_plot())
        )
        self._vox_display_mode_label = QLabel("mode")

        self._vox_cut_auto = QCheckBox("auto cuts")
        # Off by default: the sliders are the point of the slice view, and hiding them behind a
        # checkbox that starts checked means nobody finds them.
        self._vox_cut_auto.setChecked(False)
        self._vox_cut_auto.setToolTip(
            "Let nilearn pick the cut coordinates — it centres them on the map's own maxima.\n"
            "Turn off to drive them by hand with the sliders."
        )
        self._vox_cut_auto.stateChanged.connect(
            lambda *_: (self._sync_analysis_type(), self._on_plot())
        )

        # Sliders are in millimetres, and their range comes from the loaded map's own affine;
        # see _sync_voxelwise_cut_ranges. A slider clamped to a hardcoded MNI box silently refuses
        # to reach half of a 4 mm or cropped grid.
        self._vox_cuts: dict[str, QSlider] = {}
        self._vox_cut_labels: dict[str, QLabel] = {}
        for axis in ("x", "y", "z"):
            slider = QSlider(Qt.Horizontal)
            slider.setMinimumWidth(90)
            slider.setMaximumWidth(140)
            slider.setRange(-100, 100)
            slider.setValue(0)
            slider.setToolTip(f"{axis.upper()} cut coordinate in mm (MNI).")
            slider.valueChanged.connect(lambda *_: self._on_plot())
            self._vox_cuts[axis] = slider
            self._vox_cut_labels[axis] = QLabel(f"{axis} 0")

        self._vox_ncuts = QSpinBox()
        self._vox_ncuts.setRange(1, 12)
        self._vox_ncuts.setValue(6)
        self._vox_ncuts.setMaximumWidth(60)
        self._vox_ncuts.setToolTip(
            "Number of cuts for a montage. A single-axis mode ('z') and 'mosaic' take a count "
            "instead of coordinates, which is how you get a strip of slices through the volume."
        )
        self._vox_ncuts.valueChanged.connect(lambda *_: self._on_plot())
        self._vox_ncuts_label = QLabel("n cuts")

        self._vox_kind = QComboBox()
        self._vox_kind.setMinimumWidth(150)
        self._vox_kind.setToolTip(
            "Which map to draw. TFCE-corrected is the default and the one to report; the "
            "unpermuted t-statistic is there to check the direction and size of an effect the "
            "corrected map only says exists."
        )
        self._vox_kind.currentIndexChanged.connect(lambda *_: self._on_voxelwise_kind_changed())
        self._vox_kind_label = QLabel("map")

        # Brain-map-only controls
        self._brain_atlas = QComboBox()
        # "auto" first and default: the right atlas is the one the measurement was made under, and
        # the measurement form already knows it. Making the user restate it invites a mismatch that
        # draws a blank brain and looks like a modelling failure.
        self._brain_atlas.addItem("auto (from the measurement)", "")
        for label, key in BRAIN_ATLASES:
            self._brain_atlas.addItem(label, key)
        self._brain_atlas.setToolTip(
            "Parcellation the values are painted on.\n\n"
            "Desikan is what the ASL cortical tables and the T1 volumetry are reported against. "
            "The vascular atlas is the arterial-territory / watershed parcellation ASL uses by "
            "default — coarser, and the one that makes a perfusion result comparable to a 4D-flow "
            "one.\n"
            "Pick the atlas the measurement was actually made under: a value has no meaning on a "
            "parcellation it was not averaged over."
        )
        self._brain_atlas.currentIndexChanged.connect(
            lambda *_: (self._sync_map_contrasts(self._map_display()), self._on_plot())
        )
        self._brain_atlas_label = QLabel("atlas")

        self._brain_hemi = QComboBox()
        for label, key in (("both hemispheres", "both"), ("left", "left"), ("right", "right")):
            self._brain_hemi.addItem(label, key)
        self._brain_hemi.currentIndexChanged.connect(lambda *_: self._on_plot())
        self._brain_hemi_label = QLabel("hemi")

        self._brain_views = QComboBox()
        for label, key in BRAIN_VIEWS:
            self._brain_views.addItem(label, key)
        self._brain_views.setToolTip(
            "Which surface views to draw.\n\n"
            "Lateral alone hides the medial wall, which is where the cingulate, the precuneus and "
            "the medial orbitofrontal cortex live — a third of the Desikan parcels."
        )
        self._brain_views.currentIndexChanged.connect(lambda *_: self._on_plot())
        self._brain_views_label = QLabel("views")

        self._brain_surface = QComboBox()
        for label, key in BRAIN_SURFACES:
            self._brain_surface.addItem(label, key)
        self._brain_surface.setToolTip(
            "Which fsaverage surface the parcels are painted on.\n\n"
            "Inflated exposes the parcels buried in sulci — about two thirds of the cortex — which "
            "a folded pial surface simply does not show.\n"
            "Pial is the real geometry and reads as a brain.\n"
            "Flat puts the whole cortex in one panel per hemisphere: no view to choose, no hidden "
            "parcels, and by far the fastest to draw."
        )
        # Also re-syncs visibility: a flat map has no view angle, so the views picker goes away.
        self._brain_surface.currentIndexChanged.connect(
            lambda *_: (self._sync_analysis_type(), self._on_plot())
        )
        self._brain_surface_label = QLabel("surface")

        self._brain_shading = QCheckBox("Shading")
        self._brain_shading.setChecked(True)
        self._brain_shading.setToolTip(
            "Shade the unpainted surface with its own curvature, so gyri and sulci are visible "
            "under the parcels.\nOff gives a flat silhouette — cleaner for a figure, and it makes "
            "the parcel boundaries the only structure on the page."
        )
        self._brain_shading.stateChanged.connect(
            lambda *_: (self._sync_analysis_type(), self._on_plot())
        )

        self._brain_threshold = QDoubleSpinBox()
        self._brain_threshold.setRange(0.0, 1e9)
        self._brain_threshold.setDecimals(3)
        self._brain_threshold.setSingleStep(0.1)
        self._brain_threshold.setSpecialValueText("off")
        self._brain_threshold.setValue(0.0)
        self._brain_threshold.setMaximumWidth(90)
        self._brain_threshold.setToolTip(
            "Leave parcels whose |value| is below this unpainted, the way a stat map is "
            "thresholded.\n\n"
            "Different from the significance mask: this is about effect *size*, not evidence. A "
            "parcel hidden here is counted in the caption so it is never read as one the model has "
            "no estimate for.\n0 turns it off."
        )
        self._brain_threshold.valueChanged.connect(lambda *_: self._on_plot())
        self._brain_threshold_label = QLabel("|min|")

        self._brain_blend = QCheckBox("Blend")
        self._brain_blend.setChecked(True)
        self._brain_blend.setToolTip(
            "Shade the *painted* parcels with the surface curvature too, not just the bare "
            "surface.\n\n"
            "The sulcal pattern shows through the colours, which keeps the folding legible where a "
            "parcel covers a whole gyrus. It darkens the colours unevenly, so a value read off the "
            "colourbar is no longer exact — a reading aid, not a setting to publish at.\n"
            "Needs Shading on: there is nothing to blend without a curvature map."
        )
        self._brain_blend.stateChanged.connect(lambda *_: self._on_plot())

        self._brain_opacity = QDoubleSpinBox()
        self._brain_opacity.setRange(0.05, 1.0)
        self._brain_opacity.setSingleStep(0.05)
        self._brain_opacity.setDecimals(2)
        self._brain_opacity.setValue(1.0)
        self._brain_opacity.setMaximumWidth(80)
        self._brain_opacity.setToolTip(
            "Opacity of the painted parcels.\n\n"
            "Below 1 the surface shows through — the other way to keep the folding visible under a "
            "dense parcellation. Like Blend it shifts the rendered colour away from the colourbar, "
            "so treat it as a reading aid."
        )
        self._brain_opacity.valueChanged.connect(lambda *_: self._on_plot())
        self._brain_opacity_label = QLabel("opacity")

        self._include_points = QCheckBox("Points")
        self._include_points.setChecked(True)
        self._include_points.setToolTip(
            "Overlay the observed data, in a lighter tone of each group's colour.\n"
            "Continuous plots show individual observations; categorical plots show the mean of "
            "each cell — unadjusted, so the gap to the model curve is the covariate adjustment."
        )
        self._show_ci = QCheckBox("95% CI")
        self._show_ci.setToolTip(
            "Show the confidence interval of the model predictions: whiskers on each marginal "
            "mean, or a band around the fixed-effect line.\n"
            "Per-group lines in continuous mode get no band — their random-effect deviation has no "
            "standard error in the fit, so any interval drawn there would be too narrow."
        )

        # Pairwise significance between the levels on the categorical axis, as brackets over the
        # plot. A separate mode rather than two checkboxes: "all" and "significant only" are the
        # same annotation at two thresholds, and thirteen vessels are seventy-eight comparisons,
        # which of them get drawn is the whole decision.
        self._show_signif = QCheckBox("Signif.")
        self._show_signif.setToolTip(
            "Draw significance brackets between the levels on the categorical axis.\n\n"
            "Every level-versus-level comparison, not contrasts against the reference level: "
            "“is LICA different from RICA” is the question a grouped plot is read for, and the "
            "coefficient table does not answer it.\n"
            "p-values are Holm-adjusted across the comparisons computed, so the correction "
            "follows the levels actually shown — and within each series rather than across "
            "them, since a curve's brackets are a family of their own. Pooling seventeen "
            "territories into one family of 102 tests is what turns a real effect into NS.\n"
            "Needs a categorical x axis — a continuous plot has no levels to span."
        )
        self._signif_mode = QComboBox()
        self._signif_mode.addItem("all", PAIRWISE_ALL)
        self._signif_mode.addItem("significant only", PAIRWISE_SIGNIFICANT)
        self._signif_mode.setToolTip(
            "all — every comparison, including 'NS' and the 'NA' of one that has no p-value.\n"
            "significant only — just those with an adjusted p below 0.05.\n\n"
            "Either way at most a dozen brackets are drawn, most significant first; the rest are "
            "reported in the status line rather than stacked over the data."
        )
        self._signif_mode.setVisible(False)

        # What a bracket is testing, which is a different axis from how many are drawn. The two
        # are different questions and a model with an interaction answers them
        # differently, which is the whole reason the choice exists.
        self._signif_basis = QComboBox()
        self._signif_basis.addItem("within series", PAIRWISE_WITHIN)
        self._signif_basis.addItem("interaction (table rows)", PAIRWISE_INTERACTION)
        self._signif_basis.addItem("interaction (all pairs)", PAIRWISE_INTERACTION_ALL)
        self._signif_basis.setToolTip(
            "within series — the simple effect inside each curve: “does g1 differ from g0 in "
            "RICA”, over every pair.\n\n"
            "interaction (table rows) — the difference-in-differences against the reference "
            "series: “does the g0→g1 change in RICA differ from the reference territory's”. "
            "That is what the coefficient table's plaque[g1]:territory[RICA] row reports, and "
            "this draws one bracket per such row and no more.\n\n"
            "interaction (all pairs) — the same quantity over every pair. A g1–g2 bracket is "
            "then the difference of two interaction coefficients: a real contrast, but one no "
            "table row carries, so it cannot be checked against the table.\n\n"
            "Both interaction bases leave the reference series blank — it is the baseline the "
            "others are measured from."
        )
        self._signif_basis.setVisible(False)

        self._signif_adjust = QComboBox()
        self._signif_adjust.addItem("Holm", PAIRWISE_HOLM)
        self._signif_adjust.addItem("raw p", PAIRWISE_RAW)
        self._signif_adjust.setToolTip(
            "Holm — corrected for multiplicity within each series. The responsible default: six "
            "comparisons per territory means a raw p of 0.0145 becomes 0.087.\n\n"
            "raw p — no correction, which is what a coefficient *table* reports: a regression "
            "table corrects nothing. Pick this to make the figure and the table agree.\n"
            "An uncorrected bracket is a real result about one comparison. It only misleads if "
            "read as though every comparison on the figure had been tested at that level."
        )
        self._signif_adjust.setVisible(False)
        # Not ``widget``: that name holds this row's FlowRow, and rebinding it here returned the
        # combo instead, letting the row be garbage-collected out from under its own layout.
        for dependent in (self._signif_mode, self._signif_basis, self._signif_adjust):
            self._show_signif.toggled.connect(dependent.setVisible)

        self._plot_display_label = QLabel("Display")
        # The plot toolbar: what is drawn (display, x, colour) in line; everything else in
        # pop-overs grouped by what it changes, as in the rest of nvitk.
        from nvitk.gui.core.widgets import hint_label, popover_button

        self._plot_display_label = hint_label("Display")
        lay.addWidget(self._plot_display_label)
        lay.addWidget(self._plot_display)
        lay.addWidget(hint_label("x"))
        lay.addWidget(self._plot_x)
        self._plot_group_label = hint_label("colour by")
        lay.addWidget(self._plot_group_label)
        lay.addWidget(self._plot_group)
        lay.addWidget(popover_button("plot_scatter", "Data: what the curves are drawn from, raw points, filtered rows",
                                     self._build_data_popover(), title="Data & points"))
        lay.addWidget(popover_button("chart", "Statistics: confidence bands, significance brackets, forest plots",
                                     self._build_stats_popover(), title="Statistics"))
        lay.addWidget(popover_button("droplet", "Style: palette, text, sizes, grid, legend, export resolution",
                                     self._build_style_popover(), title="Plot style"))
        lay.addWidget(self._interactive_plot)
        return widget

    def _popover_page(self) -> tuple[QWidget, QFormLayout]:
        """A pop-over's content, parented to the window until the pop-over takes it (a parentless
        widget with children crashes PyQt at exit)."""
        page = QWidget(self)
        page.hide()
        form = QFormLayout(page)
        form.setContentsMargins(8, 6, 8, 6)
        form.setVerticalSpacing(4)
        return page, form

    def _build_data_popover(self) -> QWidget:
        page, form = self._popover_page()
        form.addRow("Mode", self._plot_mode)
        form.addRow("", self._include_points)
        form.addRow("", self._show_filtered)
        return page

    def _build_stats_popover(self) -> QWidget:
        page, form = self._popover_page()
        form.addRow("", self._show_ci)
        form.addRow("", self._show_signif)
        # Unlabelled: the three follow the Signif. toggle (and the bracket mode), and a label row
        # would stay behind when its control hides.
        form.addRow("", self._signif_mode)
        form.addRow("", self._signif_basis)
        form.addRow("", self._signif_adjust)
        # Forest plots (the Figure picker's Forest entries): every model's coefficients.
        self._forest_sort = QComboBox()
        for label, key in (("model order", "model"), ("by estimate", "effect"), ("by |estimate|", "abs"),
                           ("by p-value", "p")):
            self._forest_sort.addItem(label, key)
        self._forest_sort.setToolTip("Order of the forest plot's rows")
        self._forest_intercept = QCheckBox("Intercept")
        self._forest_intercept.setToolTip("Include the intercept (usually on another scale than the effects)")
        self._forest_values = QCheckBox("Estimates and p beside the rows")
        self._forest_values.setChecked(True)
        for widget in (self._forest_sort,):
            widget.currentIndexChanged.connect(lambda *_: self._on_plot())
        for widget in (self._forest_intercept, self._forest_values):
            widget.toggled.connect(lambda *_: self._on_plot())
        forest_head = QLabel("Forest plots")
        forest_head.setStyleSheet("font-weight: bold;")
        form.addRow(forest_head)
        form.addRow("Sort", self._forest_sort)
        form.addRow("", self._forest_intercept)
        form.addRow("", self._forest_values)
        return page

    def _build_style_popover(self) -> QWidget:
        from .plot_style import PlotStyle, StyleForm

        self._plot_style = PlotStyle()
        self._style_form = StyleForm(self._plot_style, self)
        self._style_form.hide()
        self._style_form.changed.connect(self._on_style_changed)
        return self._style_form

    def _apply_plot_style(self, fig: Any) -> None:
        from .plot_style import apply_dark, apply_style

        style = getattr(self, "_plot_style", None)
        if style is None:
            return
        try:
            apply_style(fig, style)
            if style.background == "dark" and hasattr(fig, "savefig"):
                apply_dark(fig)
        except Exception as exc:  # noqa: BLE001 (a figure the styler does not understand: as drawn)
            log.debug("Plot style not applied: %s", exc)

    def _on_style_changed(self, style: Any) -> None:
        """A new look: redraw the figure under it (every plotter, then the style on top)."""
        self._plot_style = style
        self._on_plot()

    def _build_map_options(self) -> QWidget:
        """
        Second options row: the controls that belong to the anatomical maps.

        Split off the general row because there are now a dozen of them, and mixing the two meant
        the map controls reflowed into whatever gap the general ones left: different position every
        time the analysis type changed. Its own row keeps them together and hides them as a group.
        """
        widget = FlowRow()
        lay = widget.flow()
        lay.addWidget(self._vasc_cmap_label)
        lay.addWidget(self._vasc_cmap)
        lay.addWidget(self._vasc_contrast_label)
        lay.addWidget(self._vasc_contrast)
        lay.addWidget(self._brain_atlas_label)
        lay.addWidget(self._brain_atlas)
        lay.addWidget(self._brain_hemi_label)
        lay.addWidget(self._brain_hemi)
        lay.addWidget(self._brain_views_label)
        lay.addWidget(self._brain_views)
        lay.addWidget(self._brain_surface_label)
        lay.addWidget(self._brain_surface)
        lay.addWidget(self._brain_threshold_label)
        lay.addWidget(self._brain_threshold)
        lay.addWidget(self._brain_opacity_label)
        lay.addWidget(self._brain_opacity)
        lay.addWidget(self._brain_shading)
        lay.addWidget(self._brain_blend)
        lay.addWidget(self._vox_dir_label)
        lay.addWidget(self._vox_dir)
        lay.addWidget(self._vox_browse)
        lay.addWidget(self._vox_kind_label)
        lay.addWidget(self._vox_kind)
        lay.addWidget(self._vox_cmap_label)
        lay.addWidget(self._vox_cmap)
        lay.addWidget(self._vox_pmin_label)
        lay.addWidget(self._vox_pmin)
        lay.addWidget(self._vox_pmax_label)
        lay.addWidget(self._vox_pmax)
        lay.addWidget(self._vox_display_mode_label)
        lay.addWidget(self._vox_display_mode)
        lay.addWidget(self._vox_cut_auto)
        for axis in ("x", "y", "z"):
            lay.addWidget(self._vox_cut_labels[axis])
            lay.addWidget(self._vox_cuts[axis])
        lay.addWidget(self._vox_ncuts_label)
        lay.addWidget(self._vox_ncuts)
        return widget

    def _build_covariate_box(self, title: str, domain: str) -> QWidget:
        """Bottom row: a searchable, checkable covariate list."""
        box = QGroupBox(title)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(SPACE_TIGHT)
        search = QLineEdit()
        search.setPlaceholderText("Search…")
        lay.addWidget(search)
        widget = QListWidget()
        widget.setMinimumHeight(90)
        # Covariate names are long and descriptive; elide them to the pane width
        # rather than making the user scroll sideways to read a checkbox row.
        widget.setTextElideMode(Qt.ElideRight)
        widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        widget.setWordWrap(False)
        lay.addWidget(widget, stretch=1)
        search.textChanged.connect(lambda text, w=widget: filter_list_widget(w, text))
        if domain == "clinical":
            self._clinical_list = widget
        else:
            self._cognitive_list = widget
        return box

    def _build_frame_box(self) -> QWidget:
        """Bottom row: filter chips over the analysis dataframe, plus the derived-columns entry."""
        # No group box: the dock's own title bar already names this panel.
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(SPACE_TIGHT)

        self._chips = FilterChipBar()
        lay.addWidget(self._chips)

        self._frame_view = AnalysisFrameView()
        lay.addWidget(self._frame_view, stretch=1)

        row = FlowRow()
        row_flow = row.flow()
        self._btn_derived = QPushButton("Derived columns…")
        self._btn_derived.setToolTip(
            "Add transformed measurements (log, z-score, ratios, grouped bins) as real columns, "
            "usable as the model outcome, as predictors, as plot axes and as filter targets."
        )
        row_flow.addWidget(self._btn_derived)
        self._btn_combinations = QPushButton("Region combinations…")
        self._btn_combinations.setToolTip(
            "Combine a measurement across regions — TCBF = RICA + LICA + BASI, or a mass-balance "
            "residual. Derived columns work within a row; these work across a subject's rows."
        )
        self._btn_combinations.clicked.connect(lambda: self._on_edit_combinations())
        row_flow.addWidget(self._btn_combinations)
        self._btn_reshape = QPushButton("Reshape → wide")
        self._btn_reshape.setToolTip(
            "Switch between one row per subject × region (long) and one row per subject with a "
            "column per vessel (wide). Path models need the wide shape — an equation like "
            "'lmca ~ lica' compares two columns of the same row. Every other engine wants long."
        )
        self._btn_reshape.clicked.connect(self._on_reshape_frame)
        row_flow.addWidget(self._btn_reshape)
        self._btn_melt = QPushButton("Melt by…")
        self._btn_melt.setToolTip(
            "Melt one or more measurements' per-region columns of a wide frame back into a "
            "'territory' column, keeping every other column repeated down the rows.\n\n"
            "Select several families when they share regions (e.g. pi and flow_mean on the same "
            "vessels). This is what lets a region be a model *term* in a cross-modality frame."
        )
        self._btn_melt.clicked.connect(self._on_melt_frame)
        self._btn_melt.setEnabled(False)
        row_flow.addWidget(self._btn_melt)
        self._btn_melt_visits = QPushButton("Melt visits…")
        self._btn_melt_visits.setToolTip(
            "Spread variables loaded at every visit (covariate visit picker → 'all visits') down "
            "the rows: one row per subject × visit, with 'visit' and 'visit_time' columns — for "
            "trajectory models such as plaque ~ visit_time + (visit_time | subject_uid).\n\n"
            "Derived 'Across visits' columns (AUC, slope…) are computed first and repeat on every row."
        )
        self._btn_melt_visits.clicked.connect(self._on_melt_visits)
        self._btn_melt_visits.setEnabled(False)
        row_flow.addWidget(self._btn_melt_visits)
        self._btn_join = QPushButton("Join table…")
        self._btn_join.setToolTip(
            "Attach columns from a parquet / csv / xlsx outside the dataset (a reader's annotations, "
            "a corrected biomarker, a protocol flag) to every row with the same key, subject_uid by "
            "default. Re-read on every reload and saved with the model. With nothing loaded yet, "
            "the table itself becomes the analysis frame."
        )
        from qtpy.QtWidgets import QMenu

        self._join_menu = QMenu(self._btn_join)
        self._join_menu.aboutToShow.connect(self._rebuild_join_menu)
        self._btn_join.setMenu(self._join_menu)
        row_flow.addWidget(self._btn_join)
        self._btn_export = QPushButton("Export table…")
        self._btn_export.setToolTip(
            "Save exactly what this table shows — measurements joined, derived columns computed, "
            "filters applied. An .xlsx export adds a provenance sheet recording how the frame was "
            "built, so the numbers stay traceable."
        )
        row_flow.addWidget(self._btn_export)
        self._derived_label = QLabel("")
        self._derived_label.setStyleSheet(muted_label_style())
        row_flow.addWidget(self._derived_label)
        lay.addWidget(row)
        return box

    def _connect_signals(self) -> None:
        """Wire every widget signal to its handler."""
        self._data_form.changed.connect(self._on_primary_measurement_changed)
        self._measurements.changed.connect(self._on_measurements_changed)
        self._btn_reload.clicked.connect(self._on_reload)

        self._analysis_type.currentIndexChanged.connect(self._sync_analysis_type)
        self._formula.textChanged.connect(self._on_formula_changed)
        self._btn_fit.clicked.connect(self._on_fit)
        self._btn_save.clicked.connect(self._on_save)
        self._btn_load.clicked.connect(self._on_load)
        self._btn_load_data.clicked.connect(self._on_load_dataset)
        self._btn_plot.clicked.connect(self._on_plot)
        self._plot.exportRequested.connect(self._on_export_plot)
        self._plot_display.currentIndexChanged.connect(lambda *_: self._sync_analysis_type())
        self._plot_display.currentIndexChanged.connect(lambda *_: self._on_plot())
        self._plot_mode.currentIndexChanged.connect(lambda *_: self._on_plot())
        self._plot_x.currentIndexChanged.connect(lambda *_: self._on_plot())
        self._plot_group.currentIndexChanged.connect(self._on_plot_group_changed)
        self._include_points.stateChanged.connect(lambda *_: self._on_plot())
        self._show_ci.stateChanged.connect(lambda *_: self._on_plot())
        self._show_signif.stateChanged.connect(lambda *_: self._on_plot())
        self._signif_mode.currentIndexChanged.connect(lambda *_: self._on_plot())
        self._signif_basis.currentIndexChanged.connect(lambda *_: self._on_plot())
        self._signif_adjust.currentIndexChanged.connect(lambda *_: self._on_plot())
        self._plot.optionsChanged.connect(self._on_plot)
        self._mediation_plot.currentIndexChanged.connect(lambda *_: self._sync_display_enabled())
        # Re-gate the option row too, not just the plot: the voxelwise controls differ per figure
        # (a glass brain has no cut sliders, a surface has no projection mode). Without this a
        # figure whose draw fails leaves the previous figure's controls on screen, so the setting
        # that would fix it is unreachable.
        self._mediation_plot.currentIndexChanged.connect(lambda *_: self._sync_analysis_type())
        self._mediation_plot.currentIndexChanged.connect(lambda *_: self._on_plot())

        self._chips.rulesChanged.connect(lambda: self._recompute_frame())
        self._frame_view.filtersRequested.connect(self._on_edit_column_filter)
        self._frame_view.clearFiltersRequested.connect(self._on_clear_column_filter)
        self._frame_view.transformRequested.connect(self._on_quick_transform)
        self._frame_view.binsRequested.connect(self._on_bin_column)
        self._frame_view.publishRequested.connect(self._on_publish_column)
        self._frame_view.columnPlotRequested.connect(self._on_column_plot)
        self._frame_view.subjectPlotRequested.connect(self._on_subject_plot)
        self._frame_view.qcFilterRequested.connect(self._on_qc_filter)
        self._frame_view.summaryRequested.connect(self._on_export_summary)
        self._frame_view.dropRequested.connect(self._on_drop_column)
        self._frame_view.restoreRequested.connect(self._on_restore_columns)
        self._frame_view.typeChangeRequested.connect(self._on_change_column_type)
        self._frame_view.renameRequested.connect(self._on_rename_column)
        self._frame_view.renameFamilyRequested.connect(self._on_rename_family)
        self._frame_view.referenceRequested.connect(self._on_set_reference_level)
        self._frame_view.plotXRequested.connect(self._on_set_plot_x)
        self._frame_view.fileDropped.connect(self._on_import_frame_file)
        self._btn_derived.clicked.connect(lambda *_: self._on_edit_derived())
        self._btn_export.clicked.connect(self._on_export_frame)

        self._mediation_form.runRequested.connect(self._on_run_mediation)
        self._mediation_form.cancelRequested.connect(self._on_cancel_mediation)
        self._panel_form.runRequested.connect(self._on_run_panel)
        self._panel_form.cancelRequested.connect(self._on_cancel_panel)
        self._report.panelCellActivated.connect(self._on_open_panel_cell)

    def show_maximized_floating(self) -> None:
        """Show, maximize, raise, and focus this window, or its tab, when embedded."""
        if self._embedded:
            # There is no window here to maximize: the shell owns the frame, and maximizing a
            # tab page would detach it. Raising the shell is the equivalent gesture.
            shell = self.window()
            self.show()
            shell.raise_()
            shell.activateWindow()
            return
        self.show()
        self.showMaximized()
        self.raise_()
        self.activateWindow()

    def plot_panel(self) -> Any:
        """The plot panel itself, not the scroll area it is wrapped in."""
        return self._plot

    #: Panels that stay up in focus mode. The plot is read against its numbers:
    #: hiding the results to make room for the figure takes away half of what the
    #: figure is being looked at for.
    FOCUS_KEEPS: tuple[str, ...] = ("results",)

    def _sync_explore(self) -> None:
        """Hand the working frame to the Explore dock (see :mod:`.relayout`)."""
        from .relayout import sync_explore

        sync_explore(self)

    def _on_focus_plot(self, focused: bool) -> None:
        """Hide the panels around the plot, keeping the ones it is read against."""
        if focused:
            # Remember the whole arrangement, not just which docks were open:
            # restoring by state also brings back tab order and sizes.
            self._focus_restore_state = self.saveState()
            for key, dock in self._docks.items():
                if key in self.FOCUS_KEEPS:
                    dock.show()
                    dock.raise_()
                else:
                    dock.hide()
            self._btn_focus.setText("Show panels")
        else:
            state = getattr(self, "_focus_restore_state", None)
            if state is not None:
                self.restoreState(state)
            else:
                for dock in self._docks.values():
                    dock.show()
            self._btn_focus.setText("Focus plot")

    def closeEvent(self, event: Any) -> None:
        """Stop and join any running worker before the window (and its signal targets) go away."""
        if self._mediation_worker is not None and self._mediation_worker.isRunning():
            self._mediation_worker.cancel()
            self._mediation_worker.wait(5000)
        if self._load_worker is not None and self._load_worker.isRunning():
            self._load_worker.wait(5000)
        super().closeEvent(event)

    def set_pipeline_kind(self, kind: str) -> None:
        """Point the primary measurement at *kind*, keeping the rest of its settings."""
        spec = self._data_form.spec()
        if spec.pipeline_kind != kind:
            self._data_form.apply_spec(MeasurementSpec(pipeline_kind=kind))

    # Sessions
    #: The half of :meth:`_config_dict` that describes the *frame* (the query behind it and every
    #: transformation applied to it), rather than what gets fitted to it. Copying exactly these
    #: keys into another session reproduces its table there without disturbing the destination's
    #: formula, engine, plot settings or panel layout. Keep it in step with :meth:`_config_dict`:
    #: a new frame-recipe key that is not listed here silently stops travelling between sessions.
    DATA_CONFIG_KEYS: tuple[str, ...] = (
        "version",
        "measurements",
        "join",
        "grain",
        "attach_qc",
        "clinical",
        "cognitive",
        "visit_overrides",
        "visit_series",
        "combinations",
        "derived",
        "filters",
        "column_types",
        "reference_levels",
        "dropped_columns",
        "joined_tables",
        "wide",
        "melt_families",
        "melt_visits",
        "melt_visit_time",
    )

    #: What :meth:`import_session` takes from the session it is pointed at.
    IMPORT_RECIPE = "recipe"
    IMPORT_RESULT = "result"
    IMPORT_CLONE = "clone"

    def set_session_name(self, name: str) -> None:
        """Record the tab name the shell shows for this session, and title the window with it."""
        self._session_name = str(name or "").strip()
        self.setWindowTitle(
            f"nvitk Statmodels — {self._session_name}" if self._session_name else "nvitk Statmodels"
        )

    def session_name(self) -> str:
        """The tab name, or a placeholder when this window is not running inside a shell."""
        return self._session_name or "this session"

    def detached_windows(self) -> list[QWidget]:
        """Every separate window this session currently has open on screen.

        A floated dock and the modeless column / subject plot dialogs are *windows* parented to
        this page, not widgets inside it, so Qt leaves them up when the shell switches to another
        tab, where they sit over the new session looking like they belong to it.

        Visible ones only: this page also parents some fifty never-shown popup frames belonging to
        its combo boxes, and "is a window" alone does not tell those apart. The search is the whole
        subtree rather than the direct children it would find today's two cases in: a dialog
        parented one level deeper is an ordinary thing to write, and one that silently stopped
        being hidden would be a strange bug to go looking for.
        """
        return [
            child
            for child in self.findChildren(QWidget)
            if child.isWindow() and child.isVisible()
        ]

    def suspend_detached_windows(self) -> None:
        """Take this session's separate windows off screen while another session has the shell."""
        # Added to, not replaced: the shell suspends every session when it is itself hidden, and
        # a session already off screen must not have its set of what to bring back cleared by a
        # scan that correctly finds nothing left to hide.
        self._detached_hidden.hide_all(self.detached_windows())

    def restore_detached_windows(self) -> None:
        """Put back exactly what :meth:`suspend_detached_windows` took down.

        Works from what was recorded rather than re-scanning, so coming back costs the number of
        windows involved (usually none) instead of another walk of the widget tree. Anything
        closed in the meantime has already dropped out of that set, and a plot dialog deletes
        itself when it closes, which is the ``RuntimeError``.
        """
        for window in self._detached_hidden.take():
            try:
                window.show()
            except RuntimeError:
                pass

    def analysis_frame(self) -> pd.DataFrame | None:
        """The frame as loaded, before derivation, filtering or reshape."""
        return self._analysis_df

    def working_frame(self) -> pd.DataFrame | None:
        """The frame that gets fitted: derived, filtered and reshaped."""
        return self._working_df

    def has_frame(self) -> bool:
        """Whether this session holds any data at all."""
        return self._analysis_df is not None and not self._analysis_df.empty

    def is_fitted(self) -> bool:
        """Whether a model result or a mediation bundle is currently held."""
        return (
            self._last_result is not None
            or self._mediation_bundle is not None
            or self._panel_bundle is not None
        )

    def data_config(self) -> dict[str, Any]:
        """The frame half of :meth:`_config_dict`: the keys named in :data:`DATA_CONFIG_KEYS`."""
        cfg = self._config_dict()
        return {key: cfg[key] for key in self.DATA_CONFIG_KEYS if key in cfg}

    def suggested_title(self) -> str:
        """A short name for this session: its model name, falling back to the pipeline kind."""
        name = self._model_name.text().strip()
        if name and name != DEFAULT_MODEL_NAME:
            return name
        try:
            return str(self._data_form.spec().pipeline_kind)
        except Exception:
            return ""

    def session_summary(self) -> str:
        """A few lines describing what this session holds, for its tab's tooltip."""
        base = self._analysis_df
        lines: list[str] = []
        if base is None:
            lines.append("No data yet — press Reload data, or drop a spreadsheet on the table.")
        else:
            working = self._working_df
            rows = 0 if working is None else len(working)
            cols = 0 if working is None else len(working.columns)
            loaded = f" of {len(base)} loaded" if rows != len(base) else ""
            lines.append(f"{rows} rows{loaded} × {cols} columns")

        recipe: list[str] = []
        if self._combinations:
            recipe.append(f"{len(self._combinations)} combination(s)")
        if self._derived:
            recipe.append(f"{len(self._derived)} derived")
        rules = self._chips.rules()
        if rules:
            recipe.append(f"{len(rules)} filter(s)")
        if self._wide_mode:
            recipe.append("wide")
        if self._melt_families:
            recipe.append("melted: " + ", ".join(self._melt_families))
        if self._melt_visits:
            recipe.append("visits melted: " + ", ".join(self._melt_visits))
        if self._dropped_columns:
            recipe.append(f"{len(self._dropped_columns)} dropped")
        if recipe:
            lines.append(" · ".join(recipe))

        lines.append(
            f"{self._analysis_type.currentText()}"
            + (" — fitted" if self.is_fitted() else " — not fitted")
        )
        return "\n".join(lines)

    def import_session(self, source: "StatmodelsWindow", *, mode: str = IMPORT_RECIPE) -> str:
        """
        Take *source*'s dataframe into this session, returning a line describing what arrived.

        Three readings of "the same data", because they are different things to want:

        ``IMPORT_RECIPE``
            The frame *and* the transformations that built it (region combinations, derived
            columns, casts and reference levels, filters, the melt/wide reshape), plus the
            measurement and covariate picks behind it, so pressing Reload data here re-runs the
            same query. The table matches *source*'s exactly and every step stays editable, which
            is what makes this the one to reach for when fitting a second model to one frame.
        ``IMPORT_RESULT``
            The finished table only, adopted as this session's *raw* data: the same rows and
            columns, with the recipe spent rather than carried. That matters because a row-producing
            combination re-run over its own output appends a second copy of every synthetic row,
            and a melt finds nothing left to melt. Take this when the other session's output is
            the starting material for a new set of transformations.
        ``IMPORT_CLONE``
            The whole session (frame recipe, formula, engine settings, plot options and panel
            layout) as a duplicate to diverge from.

        The fit itself never crosses over, in any mode. A result belongs to the frame it was
        fitted to, and one left sitting under a frame it did not come from reads as live when it
        is not; press Fit to reproduce it.

        Raises
        ------
        ValueError
            When *source* has nothing this mode can take.
        """
        if source is self:
            raise ValueError("a session cannot import from itself")

        base = source.analysis_frame()
        working = source.working_frame()
        if mode == self.IMPORT_RESULT:
            if working is None or working.empty:
                raise ValueError(f"{source.session_name()} has no rows to take — load data there first")
        elif mode == self.IMPORT_RECIPE and (base is None or base.empty):
            raise ValueError(f"{source.session_name()} has no data loaded yet")

        # Before the frame moves underneath it, for the same reason a load starts from nothing:
        # a stale fit shown under new data is worse than no fit, because it does not say so.
        self._reset_fit_state()
        self._report.clear()

        if mode == self.IMPORT_CLONE:
            self._apply_config(source._config_dict())
        elif mode == self.IMPORT_RECIPE:
            self._apply_data_config(source.data_config())
        else:
            # Everything that would *re-run* is dropped, since it is already in these rows. Casts
            # and reference levels are the exception: they describe the columns that arrived
            # rather than a step still owed, and re-applying them is idempotent.
            self._apply_data_config(
                {
                    **source.data_config(),
                    "combinations": [],
                    "derived": [],
                    "filters": [],
                    "dropped_columns": [],
                    "wide": False,
                    "melt_families": [],
                }
            )

        frame = working if mode == self.IMPORT_RESULT else base
        if frame is not None:
            self._analysis_df = frame.copy()
            # A finished table arrives raw, exactly like a dropped spreadsheet: its recipe is
            # spent, so derived columns and filters added *here* are meant to run on it.
            self._prebuilt_frame = (
                False if mode == self.IMPORT_RESULT else source._prebuilt_frame
            )
            if mode == self.IMPORT_RESULT:
                self._load_meta = {
                    "source": "imported-session",
                    "session": source.session_name(),
                    "n_rows": int(len(frame)),
                    "covariates": [],
                    "warnings": [
                        f"Adopted {source.session_name()}'s finished table as raw data — its "
                        "combinations, derived columns, filters and reshape are not carried over."
                    ],
                }
                self._btn_reload.setText("Reload data")
                self._btn_reload.setToolTip(
                    "Discard the imported table and re-run this session's dataset query."
                )
            else:
                meta = dict(source._load_meta or {})
                meta["source"] = "imported-session"
                meta["session"] = source.session_name()
                self._load_meta = meta
                # Restoring the measurement picks above flagged the frame as stale, which it is
                # not: the selection and the rows both came from *source*, so pressing Reload
                # would rebuild the table that is already showing.
                self._btn_reload.setText("Reload data")
                self._btn_reload.setToolTip("")
            self._measurements.set_diagnostics(self._load_meta)

        self._recompute_frame(announce=False)

        result = self._working_df
        rows = 0 if result is None else len(result)
        cols = 0 if result is None else len(result.columns)
        what = {
            self.IMPORT_RECIPE: "dataframe and transformations",
            self.IMPORT_RESULT: "finished dataframe",
            self.IMPORT_CLONE: "whole session",
        }.get(mode, "dataframe")
        line = f"Imported {source.session_name()}'s {what}: {rows} rows × {cols} columns."
        self._status.setText(line)
        notify(line)
        return line

    # Covariates and measurements
    def _refresh_covariate_lists(self) -> None:
        """Re-read the catalog and rebuild the clinical/cognitive checklists, preserving checks.

        Call this on Reload so newly imported variables (e.g. ``sex`` from ``import_sex.py``) appear
        and so a stale in-memory catalog cannot keep offering the sparse ``subjects.sex`` column.
        """
        try:
            self._repo.catalog.refresh()
        except Exception as exc:
            log.debug("Catalog refresh failed: %s", exc)
        clinical_checked = checked_variable_ids(self._clinical_list)
        cognitive_checked = checked_variable_ids(self._cognitive_list)
        # Rebuilding the rows destroys the combos, so the visit picks have to be carried across
        # exactly as the check states are.
        clinical_visits = {
            **checked_variable_visits(self._clinical_list),
            **{v: VISIT_ALL for v in checked_variable_series(self._clinical_list)},
        }
        cognitive_visits = {
            **checked_variable_visits(self._cognitive_list),
            **{v: VISIT_ALL for v in checked_variable_series(self._cognitive_list)},
        }
        populate_checklist(
            self._clinical_list,
            [
                *subject_attribute_entries(self._repo),
                # Manual anatomy annotations (cow_config / venous_config): image variables, but one
                # value per subject, so they belong with the covariates rather than the measurements.
                *subject_image_annotation_entries(self._repo),
                *self._repo.catalog.variable_entries(domain="clinical"),
            ],
            visits=self._domain_visits("clinical"),
        )
        populate_checklist(
            self._cognitive_list,
            self._repo.catalog.variable_entries(domain="cognitive"),
            visits=self._domain_visits("cognitive"),
        )
        set_checked_variable_ids(self._clinical_list, clinical_checked)
        set_checked_variable_ids(self._cognitive_list, cognitive_checked)
        set_variable_visits(self._clinical_list, clinical_visits)
        set_variable_visits(self._cognitive_list, cognitive_visits)

    def _domain_visits(self, domain: str) -> dict[str, list[str]]:
        """
        Visits available per variable in *domain*, cached for the life of the panel.

        One scan of the measurement table answers it for every variable at once, and the answer only
        changes when the dataset is re-imported, so it is read once rather than per covariate. The
        cache is cleared by :meth:`_refresh_covariate_lists`' catalog refresh path below.
        """
        cached = self._visit_catalog.get(domain)
        if cached is not None:
            return cached
        try:
            visits = self._repo.variable_visits(domain=domain)
        except Exception as exc:
            log.debug("Could not read %s visits: %s", domain, exc)
            visits = {}
        self._visit_catalog[domain] = visits
        return visits

    def _clinical_vars(self) -> list[str]:
        """Checked clinical covariate variable ids."""
        return checked_variable_ids(self._clinical_list)

    def _cognitive_vars(self) -> list[str]:
        """Checked cognitive covariate variable ids."""
        return checked_variable_ids(self._cognitive_list)

    def _visit_overrides(self) -> dict[str, str]:
        """
        ``{variable_id: visit_id}`` for every checked covariate pinned to a specific visit.

        Only deliberate picks appear: a variable left on "latest", or recorded at a single visit,
        contributes nothing and keeps the collapse policy's own behaviour.
        """
        return {
            **checked_variable_visits(self._clinical_list),
            **checked_variable_visits(self._cognitive_list),
        }

    def _visit_series(self) -> list[str]:
        """Checked covariates set to "all visits": loaded as ``<variable>_v<visit>`` families."""
        return [
            *checked_variable_series(self._clinical_list),
            *checked_variable_series(self._cognitive_list),
        ]

    def _on_primary_measurement_changed(self) -> None:
        """Mirror the inline Data-selection form into measurement 0."""
        self._measurements.set_primary(self._data_form.spec())

    def _primary_column(self) -> str:
        """Output column of the primary measurement."""
        specs = self._measurements.specs()
        return specs[0].column() if specs else "flow_mean"

    def _on_measurements_changed(self) -> None:
        """Flag that the loaded frame no longer matches the selection."""
        if self._analysis_df is not None:
            self._btn_reload.setText("Reload data  •")
            self._btn_reload.setToolTip(
                "The measurement selection changed — reload to rebuild the analysis frame."
            )

    # Loading, deriving, filtering
    def _on_reload(self) -> None:
        """Rebuild the analysis frame from the current measurements, off the UI thread."""
        if self._load_worker is not None and self._load_worker.isRunning():
            notify("A reload is already running.", error=True)
            return
        self._refresh_covariate_lists()
        # A query result is built from the recipe, so whatever a saved dataset pinned is over.
        self._prebuilt_frame = False
        specs = self._measurements.specs()
        self._btn_reload.setEnabled(False)
        self._status.setText(f"Loading {len(specs)} measurement(s)…")

        worker = FrameLoadWorker(
            self._repo,
            measurements=specs,
            clinical_vars=self._clinical_vars(),
            cognitive_vars=self._cognitive_vars(),
            join=self._measurements.join(),
            grain=self._measurements.grain(),
            attach_qc=self._measurements.attach_qc(),
            visit_overrides=self._visit_overrides(),
            visit_series=self._visit_series(),
        )
        worker.finished_ok.connect(self._on_frame_loaded)
        worker.failed.connect(self._on_frame_load_failed)
        worker.progress.connect(self._status.setText)
        worker.finished.connect(lambda: self._btn_reload.setEnabled(True))
        self._load_worker = worker
        worker.start()

    def _on_frame_loaded(self, payload: tuple[pd.DataFrame, dict[str, Any]]) -> None:
        """Adopt a freshly loaded frame and re-apply derived columns and filters to it."""
        frame, meta = payload
        self._analysis_df = frame
        self._prebuilt_frame = False
        self._load_meta = meta
        self._btn_reload.setText("Reload data")
        self._btn_reload.setToolTip("")
        self._measurements.set_diagnostics(meta)
        self._recompute_frame(announce=False)

        working = self._working_df
        n_working = 0 if working is None else len(working)
        self._status.setText(
            f"Loaded n={len(frame)} rows"
            + (f" (filtered to {n_working})" if n_working != len(frame) else "")
            + f"  |  measurements={', '.join(self._measurements.columns())}"
            + f"  |  dataset={self._repo.root}"
        )
        if frame.empty:
            QMessageBox.warning(
                self,
                "Empty analysis frame",
                "\n\n".join(meta.get("warnings") or ["The selected measurements produced no rows."]),
            )
        notify(f"Reloaded analysis frame ({len(frame)} rows).")

    def _on_frame_load_failed(self, message: str) -> None:
        """Report a failed reload."""
        QMessageBox.critical(self, "Reload failed", message)
        self._status.setText(f"Reload failed: {message}")
        notify(f"Statmodels reload failed: {message}", error=True)

    def _on_import_frame_file(self, path: str) -> None:
        """
        Adopt a dropped spreadsheet as the analysis frame.

        The imported table replaces what the dataset query produced, so the panel stops being a view
        of the repo and becomes a view of that file. This way a collaborator's Excel can
        be modelled, plotted and filtered with the same machinery without being imported into the
        dataset first. Derived columns and filters are kept and re-applied, since they are the
        user's working definitions rather than a property of the source; any that name a column the
        file does not have report themselves in the chip bar as usual.

        Pressing Reload data goes back to the dataset query.
        """
        source = Path(path)
        try:
            sheets = tabular_sheet_names(source)
        except Exception as exc:
            log.debug("Could not inspect %s: %s", source, exc, exc_info=True)
            sheets = []

        sheet: str | int = 0
        if len(sheets) > 1:
            choice, ok = QInputDialog.getItem(
                self, "Choose a sheet", f"{source.name} has {len(sheets)} sheets:", sheets, 0, False
            )
            if not ok:
                return
            sheet = choice

        try:
            frame = read_tabular_source(source, sheet_name=sheet)
        except Exception as exc:
            log.debug("Import of %s failed", source, exc_info=True)
            notify(f"Could not read {source.name}: {exc}", error=True)
            QMessageBox.critical(self, "Import failed", f"{source}\n\n{exc}")
            return

        if frame is None or frame.empty:
            notify(f"{source.name} has no rows.", error=True)
            return

        # Duplicate column names break patsy and the R engines alike, and an exported spreadsheet
        # routinely has two columns called 'mean'. Same rule the dataset path applies.
        frame = ensure_unique_columns(frame, context=source.name)

        self._analysis_df = frame
        # Unlike a saved training dataset, an imported spreadsheet is raw: derived columns and
        # filters are meant to run on it, so it is not marked prebuilt.
        self._prebuilt_frame = False
        self._load_meta = {
            "source": "imported-file",
            "path": str(source),
            "sheet": sheet if isinstance(sheet, str) else "",
            "n_rows": int(len(frame)),
            "covariates": [],
            "warnings": [],
        }
        # A dropped file has no measurement specs behind it, so the diagnostics pane would keep
        # describing the last dataset query. Reset it to the import instead.
        self._measurements.set_diagnostics(self._load_meta)
        self._btn_reload.setText("Reload data")
        self._btn_reload.setToolTip("Discard the imported file and re-run the dataset query.")
        self._recompute_frame(announce=False)

        where = f" [{sheet}]" if isinstance(sheet, str) else ""
        working = self._working_df
        n_working = 0 if working is None else len(working)
        notify(f"Imported {len(frame)} rows × {len(frame.columns)} columns from {source.name}{where}")
        self._status.setText(
            f"Imported {source.name}{where}: n={len(frame)} rows"
            + (f" (filtered to {n_working})" if n_working != len(frame) else "")
            + f"  |  {len(frame.columns)} columns  |  press Reload data to return to the dataset"
        )

    def _combinations_applicable(self, frame: pd.DataFrame | None) -> bool:
        """
        Whether *frame* carries the region and value columns every configured combination needs.

        A combination sums one measurement across rows of a region column, so it can only be
        evaluated in the shape that has both. A subject-grain frame has neither, the regions are
        columns (``att_mean__LICA``) and there is no ``att_mean``, and only gets them from the
        melt. All-or-nothing on purpose: splitting the set across the two shapes would evaluate
        some combinations before the filters and some after, so the same definition would mean
        different things depending on where its columns happened to live.
        """
        if frame is None or frame.empty or not self._combinations:
            return False
        return all(
            combo.region_column in frame.columns
            and combo.value_column in frame.columns
            and combo.subject_column in frame.columns
            for combo in self._combinations
        )

    def _adopt_prebuilt_frame(self, frame: pd.DataFrame) -> None:
        """
        Show a saved *training* frame: one whose recipe has already been applied to it.

        Only reached for a model saved before the analysis frame was stored alongside it; a current
        save restores the recipe's input instead and replays everything, which is what keeps a
        loaded model's filters and reshape editable. Pressing Reload data returns to the dataset
        query in either case.
        """
        # The structural half of the recipe (region combinations, derived columns, melt/wide) is
        # already in these rows and is not re-run: a ``mode="row"`` combination would append a
        # second copy of every synthetic row, and a melt finds no ``flow_mean__LICA`` columns left
        # to melt. Row filters *are* re-run, so editing one still does something; an IQR rule is
        # the exception, because its fences are recomputed from whatever survived last time and
        # would creep tighter on every pass.
        rules = self._chips.rules()
        replayable = [r for r in rules if r.kind != "iqr"]
        working, report = apply_filter_rules(frame, replayable)
        by_rule = {id(entry["rule"]): entry for entry in report}
        report = [
            by_rule.get(
                id(rule),
                {
                    "rule": rule,
                    "n_before": len(frame),
                    "n_after": len(frame),
                    "removed": 0,
                    "skipped": True,
                    "reason": "already applied to the saved frame",
                },
            )
            for rule in rules
        ]

        self._working_df = working
        self._filter_report = report
        self._chips.set_rules(rules, report)
        self._chips.set_counts(len(working), len(frame))
        self._derived_label.setText(
            f"{len(self._derived)} derived column(s) — already in the loaded dataset"
            if self._derived else ""
        )
        self._sync_filter_toggle()
        self._sync_reshape_buttons(working)
        self._frame_view.set_dropped(set())
        self._frame_view.set_column_types(self._column_types)
        self._frame_view.set_references(self._reference_levels)
        self._frame_view.set_frame(
            working,
            filtered_columns=filtered_columns(rules),
            derived_columns={d.name for d in self._derived},
        )
        self._sync_column_combos(working)
        self._sync_nonlinear_columns(working)
        self._sync_explore()
        self._mediation_form.set_columns(working)
        self._sync_model_columns(working)

    def _with_joins(self, base: pd.DataFrame | None) -> pd.DataFrame | None:
        """*base* with the joined external tables attached (recipe step before the renames)."""
        if base is None or not self._joined_tables or self._prebuilt_frame:
            self._join_notes = []
            return base
        from nvitk.stats.frame_ops import join_external_tables

        joined, notes = join_external_tables(base, self._joined_tables, cache=self._join_cache)
        self._join_notes = notes
        return joined

    def _base_frame(self) -> pd.DataFrame | None:
        """``_analysis_df`` with joins and column renames applied: the input of every later stage."""
        try:
            base = self._with_joins(self._analysis_df)
        except Exception as exc:  # noqa: BLE001 (reported by _recompute_frame)
            log.debug("Join failed: %s", exc)
            base = self._analysis_df
        if base is None or not self._column_renames:
            return base
        renamed, _ = apply_column_renames(base, self._column_renames)
        return renamed

    def _recompute_frame(self, *, announce: bool = True) -> None:
        """
        Rebuild the working frame from ``_analysis_df``, then filters, then optional melt/wide.

        Both stages always start from the untouched ``_analysis_df``, so removing a filter or editing
        a derived column can never compound on a previously filtered frame. When melt or wide reshape
        is active, derived columns run after that reshape so their sources match the table (``pi``
        rather than ``pi__LICA``); otherwise they run before filters so rules can target them.
        """
        base = self._analysis_df
        if base is None:
            self._frame_view.set_frame(None)
            self._chips.set_rules(self._chips.rules(), [])
            return

        if self._prebuilt_frame:
            self._adopt_prebuilt_frame(base)
            return
        join_errors: list[str] = []
        try:
            base = self._with_joins(base)
        except Exception as exc:  # noqa: BLE001 (a bad join must not lose the frame)
            join_errors.append(f"Join: {exc}")
            notify(f"Joined table not applied: {exc}", error=True)
        for note in self._join_notes:
            log.info("Join: %s", note)
        base, rename_errors = apply_column_renames(base, self._column_renames)
        rename_errors = [*join_errors, *rename_errors]

        # Region algebra before derived columns: a derived column may well be built from a
        # combination (``log(TCBF)``), and the reverse never happens; a combination reads one
        # measurement across rows, which a within-row transform cannot produce.
        #
        # *Which shape* it runs in is not a free choice. A combination needs the long region
        # column, and a subject-grain load has none: every region is already its own column, and
        # the column only comes back from the melt. That is also the shape the combinations dialog
        # read its regions from, so running here against the un-melted frame just failed with
        # "column 'territory' is not in the frame" and produced neither a row nor a column while
        # reporting success. When the base cannot carry them, the whole set is deferred until
        # after the reshape.
        post_derive = self._reshape_active()
        post_combine = bool(self._combinations) and not self._combinations_applicable(base)
        derived_errors: list[str] = list(rename_errors)
        if post_combine:
            combined = base
        else:
            combined, combo_errors, _reports = apply_region_combinations(base, self._combinations)
            derived_errors.extend(combo_errors)

        if post_derive:
            staged = combined
        else:
            staged, derr = apply_derived_columns(combined, self._derived)
            derived_errors.extend(derr)
            derived_frame = staged

        staged, type_notes = apply_column_types(staged, self._column_types)
        # References after casts: casting to Factor is what makes a column eligible for one, and a
        # cast rebuilds the categories, discarding any order set before it.
        staged, ref_notes = apply_reference_levels(staged, self._reference_levels)
        if type_notes or ref_notes:
            log.info("Column types: %s", " ".join([*type_notes, *ref_notes]))

        rules = self._chips.rules()
        working, report = apply_filter_rules(staged, rules)

        # Reshape after the long-shape filters: derived columns and most rules are written against
        # long rows, so pivoting first would put their targets out of reach.
        long_rows = len(working)
        reshaped = False
        if self._wide_mode:
            working = self._to_wide(working)
            reshaped = True
        # Melt independently of the reshape button: the frame can already be wide because the
        # measurements were loaded on the subject grain, in which case the button was never pressed
        # and _wide_mode is False. The frame's own columns decide, not how it got that way.
        if self._melt_families:
            working, melt_errors = self._melt_stage(working)
            derived_errors.extend(melt_errors)
            reshaped = True
        if reshaped:
            # Second rename pass, for the columns only the reshape produced.
            working, late_renames = apply_column_renames(working, self._column_renames)
            derived_errors.extend(e for e in late_renames if e not in derived_errors)

        if post_combine:
            # The reshape has just produced the region column, so the combinations can run at last.
            # Before the derived columns below, for the same reason as above.
            working, late_combo, _ = apply_region_combinations(working, self._combinations)
            derived_errors.extend(late_combo)

        if post_derive:
            working, derr = apply_derived_columns(working, self._derived_after_reshape())
            derived_errors.extend(derr)
            # The unfiltered frame in the shape the table shows: the chip bar's "n of N" needs the
            # denominator, so this pass repeats the reshape and any deferred combinations without
            # the filters rather than reusing ``working``.
            reference = self._apply_reshape(combined)
            if post_combine:
                reference, _, _ = apply_region_combinations(reference, self._combinations)
            derived_frame, _ = apply_derived_columns(reference, self._derived_after_reshape())

        # Visits down the rows last: the cross-visit derived columns above needed the wide
        # <variable>_v<visit> columns this removes.
        if self._melt_visits:
            working = self._melt_visits_working(working)
            reshaped = True

        # Reported once, after every stage has had its say: a combination deferred past the reshape
        # has no error to show until here.
        if derived_errors:
            self._derived_label.setText("⚠ " + "; ".join(derived_errors))
        else:
            self._derived_label.setText(
                f"{len(self._derived)} derived column(s)" if self._derived else ""
            )

        if reshaped:
            # A rule can name a column that only exists *after* the reshape: an IQR fence on
            # 'flow_mean__TCBF', say. Those were skipped above with "column not in frame", so they
            # get a second pass here, in the shape they were written for. Rules already applied are
            # not re-run: apply_filter_rules skips what it cannot find, and a rule's column exists
            # in exactly one of the two shapes.
            deferred = [
                entry["rule"] for entry in report
                if entry.get("skipped") and entry.get("reason") == "column not in frame"
            ]
            if deferred:
                working, late = apply_filter_rules(working, deferred)
                by_rule = {id(entry["rule"]): entry for entry in late}
                report = [by_rule.get(id(entry["rule"]), entry) for entry in report]

            # Casts and reference levels get the same second pass, and for the same reason: a melt
            # *creates* the 'territory' column, so a reference set on it could not have been applied
            # on the first pass; it was dropped as "not a level of this column", and the model then
            # used whichever level sorted first. Re-applying is idempotent for columns already done.
            working, late_types = apply_column_types(working, self._column_types)
            working, late_refs = apply_reference_levels(working, self._reference_levels)
            if late_types or late_refs:
                log.info("Post-reshape recode: %s", " ".join([*late_types, *late_refs]))

        # Dropped columns go last of all, so a rule or a derived column defined on one still
        # evaluated above: dropping hides a column from the model, it does not undo the frame.
        drop = [c for c in self._dropped_columns if c in working.columns]
        if drop:
            working = working.drop(columns=drop)
        self._working_df = working
        self._filter_report = report

        self._chips.set_rules(rules, report)
        self._chips.set_counts(long_rows, len(derived_frame))
        self._sync_filter_toggle()
        self._sync_reshape_buttons(working)
        self._frame_view.set_dropped(self._dropped_columns)
        self._frame_view.set_column_types(self._column_types)
        self._frame_view.set_references(self._reference_levels)
        self._frame_view.set_frame(
            working,
            filtered_columns=filtered_columns(rules),
            derived_columns={d.name for d in self._derived},
        )
        self._sync_column_combos(working)
        self._sync_nonlinear_columns(working)
        self._sync_explore()
        self._mediation_form.set_columns(working)
        self._sync_model_columns(working)

        if announce:
            shape = f", reshaped to {len(working)} subject rows" if self._wide_mode else ""
            notify(f"Filters applied: {long_rows} of {len(derived_frame)} rows{shape}.")

    def _sync_column_combos(self, df: pd.DataFrame | None) -> None:
        """
        Repopulate the plot-x combo from *df*'s columns.

        Kept explicit rather than folded into the table refresh: when it rode along with the old
        table population it silently stopped updating whenever the table was drawn from a different
        frame.
        """
        previous = self._plot_x.currentText()
        self._plot_x.blockSignals(True)
        self._plot_x.clear()
        if df is not None and not df.empty:
            for col in df.columns:
                self._plot_x.addItem(str(col))
            for candidate in (previous, "tacsctot_group", "age_c", "group_key", "territory"):
                idx = self._plot_x.findText(candidate)
                if idx >= 0:
                    self._plot_x.setCurrentIndex(idx)
                    break
        self._plot_x.blockSignals(False)
        self._sync_group_combo(df)

    def _sync_group_combo(self, df: pd.DataFrame | None) -> None:
        """
        Repopulate the colour-by combo: random grouping factors, then categorical fixed effects.

        A column is offered when it has at least two levels and few enough to draw: a 510-level
        subject factor is still listed (it is the model's own grouping) but never preselected.
        """
        previous = self._plot_group.currentText()
        meta = self._last_fit_meta or {}
        factors = [str(g) for g in (meta.get("grouping_factors") or [])]
        groups_field = self._groups.text().strip()
        if groups_field and groups_field not in factors:
            factors.append(groups_field)

        # Not "skip every float": one missing value upcasts an integer-coded ``sex`` to float64,
        # and skipping it there is what left the colour-by unable to offer it.
        candidates = grouping_columns(df, cap=MAX_CATEGORICAL_LEVELS, extra=factors)

        ordered = [c for c in candidates if c not in factors] + [c for c in factors if c in candidates]
        self._plot_group.blockSignals(True)
        self._plot_group.clear()
        for name in ordered:
            self._plot_group.addItem(name)
        # Prefer what the user already had, then a vessel-like factor, then anything small.
        for candidate in (previous, self._region_column_name(), "territory", "group_key"):
            idx = self._plot_group.findText(candidate)
            if idx >= 0:
                self._plot_group.setCurrentIndex(idx)
                break
        self._plot_group.blockSignals(False)

    # filter actions
    def _on_edit_column_filter(self, column: str) -> None:
        """Open the per-column filter dialog and merge its rules into the active set."""
        working = self._working_df
        base = self._analysis_df
        if base is None or working is None or column not in working.columns:
            return
        # Offer the levels of the *unfiltered* frame, so a level filtered out earlier can be
        # re-included without clearing everything first.
        derived_frame, _ = self._frame_with_derived_columns()
        series = derived_frame[column] if column in derived_frame.columns else working[column]

        existing = [r for r in self._chips.rules() if r.column == column]
        dialog = ColumnFilterDialog(
            self,
            column=column,
            series=series,
            scope_columns=[c for c in derived_frame.columns if not pd.api.types.is_float_dtype(derived_frame[c])],
            existing=existing,
        )
        if not dialog.exec():
            return
        others = [r for r in self._chips.rules() if r.column != column]
        self._chips.set_rules([*others, *dialog.rules()], [])
        self._recompute_frame()

    def _on_clear_column_filter(self, column: str) -> None:
        """Drop every rule anchored to *column*."""
        remaining = [r for r in self._chips.rules() if r.column != column]
        if len(remaining) != len(self._chips.rules()):
            self._chips.set_rules(remaining, [])
            self._recompute_frame()

    # derived columns
    def _on_quick_transform(self, column: str, transform: str) -> None:
        """Add a canned transform of *column* straight from the header menu."""
        if self._analysis_df is None:
            return
        name = default_derived_name(column, transform)
        if any(d.name == name for d in self._derived):
            notify(f"{name} already exists.", error=True)
            return
        self._derived.append(
            DerivedColumn(name=name, kind="transform", source=column, transform=transform)
        )
        self._recompute_frame(announce=False)
        notify(f"Added derived column {name}.")


    def _on_edit_combinations(self) -> None:
        """Open the region-combinations editor and re-apply the result."""
        if self._analysis_df is None:
            notify("Reload data before adding region combinations.", error=True)
            return

        # Region combinations aggregate one measurement *across rows of a region column*, so they
        # need a frame that has one. A subject-grain load has none (every region is already its
        # own column), and offering those columns as if they were regions is what made the dialog
        # list 'flow_mean__LICA' while the table showed melted rows. Prefer the working frame when
        # it carries a usable region column, and fall back to the base otherwise.
        base = self._analysis_df
        working = self._working_df
        frame = base
        for candidate in (working, base):
            if candidate is None or candidate.empty:
                continue
            column = next(
                (c for c in ("territory", "group_key", "region_id") if c in candidate.columns), ""
            )
            if column and candidate[column].nunique() > 1:
                frame, region_column = candidate, column
                break
        else:
            region_column = "territory" if "territory" in base.columns else "group_key"

        if region_column not in frame.columns or frame[region_column].nunique() <= 1:
            notify(
                "This frame has no region column to combine across — it is one row per subject. "
                "Melt a measurement back to long first, or load on the territory grain.",
                error=True,
            )
            return

        dialog = RegionCombinationsDialog(
            self,
            frame=frame,
            combinations=self._combinations,
            region_column=region_column,
        )
        if dialog.exec():
            self._combinations = dialog.combinations()
            self._recompute_frame(announce=False)
            if self._combinations:
                notify(f"{len(self._combinations)} region combination(s) applied.")

    def _on_edit_derived(self, *, bin_column: str | None = None) -> None:
        """Open the derived-columns editor, optionally on the bins page for *bin_column*."""
        if self._analysis_df is None:
            notify("Reload data before adding derived columns.", error=True)
            return
        editor_frame = self._editor_frame_for_derived()
        if editor_frame is None:
            notify("Reload data before adding derived columns.", error=True)
            return
        dialog = DerivedColumnsDialog(
            self, frame=editor_frame, columns=self._derived, bin_column=bin_column
        )
        if dialog.exec():
            self._derived = dialog.columns()
            self._recompute_frame(announce=False)

    def _on_bin_column(self, column: str) -> None:
        """Open the derived-columns editor to cut *column* into labelled groups."""
        self._on_edit_derived(bin_column=column)



    def _hover_columns(self, df: pd.DataFrame) -> list[str]:
        """Identifier and QC columns worth attaching to every point's hover box."""
        from nvitk.pipes.neurovasq.stage9_autoqc import QC_LABELS

        base = [c for c in ("subject_uid", "territory", "group_key", "visit_id") if c in df.columns]
        qc = [str(c) for c in df.columns if str(c) in QC_LABELS]
        return base + qc



    @staticmethod
    def _panel_note(fig: Any) -> str:
        """
        How many anatomical panels a grouped figure ended up with.

        The two backends record it differently: Matplotlib figures carry ``linked_axes``, Plotly
        subplot figures carry a summary in ``layout.meta``. Reading only one gave "0 panels" on the
        other.
        """
        meta = getattr(getattr(fig, "layout", None), "meta", None) or {}
        summary = meta.get("panels") if isinstance(meta, dict) else ""
        if summary:
            return str(summary)
        return f"{len(getattr(fig, 'linked_axes', []) or [])} anatomical panels."

    def _excluded_points(self, x: str, y: str, group: str) -> pd.DataFrame | None:
        """
        The observations the active filters removed, in the columns the plot uses.

        These are **not** in the model frame (the fit ran on the filtered data), so there is nothing
        inside it to grey out. They have to come from the unfiltered analysis frame and be drawn as
        a separate series, which is what makes it visible whether a filter took out a coherent
        cluster or scattered noise.

        ``None`` when nothing was filtered, or when the plot's columns are not all present in the
        analysis frame (a fit can rename them), since guessing a mapping would mislabel points.
        """
        base, working = self._analysis_df, self._working_df
        if base is None or working is None or len(working) >= len(base):
            return None
        derived, _ = self._frame_with_derived_columns()
        wanted = [c for c in (x, y, group) if c]
        if any(c not in derived.columns for c in wanted):
            return None
        dropped = derived.loc[~derived.index.isin(set(working.index))]
        return dropped if not dropped.empty else None

    def _sync_filter_toggle(self) -> None:
        """Enable the grey-out toggle only when a filter has removed something."""
        base, working = self._analysis_df, self._working_df
        removed = len(base) - len(working) if base is not None and working is not None else 0
        self._show_filtered.setEnabled(removed > 0)
        self._show_filtered.setText(
            f"Show filtered ({removed})" if removed > 0 else "Show filtered"
        )

    def _plot_group_column(self, fallback: str = "") -> str:
        """
        The column the plot should split and colour by.

        The "colour by" picker wins whenever it names a column the fitted frame has. It
        used to be consulted by the lme4 path alone, so every other engine drew by the model's own
        grouping field regardless of what the picker said, and after a region combination that
        field is ``group_key``, which is precisely the question the picker exists to change.

        Falls back to *fallback*, then to the model's grouping field, then to the frame's region
        column, so an engine that has no grouping of its own still gets one.
        """
        frame = self._last_model_df if self._last_model_df is not None else self._working_df
        columns = set(frame.columns) if frame is not None else set()
        chosen = self._plot_group.currentText().strip()
        if chosen and (not columns or chosen in columns):
            return chosen
        for candidate in (str(fallback or ""), self._groups.text().strip(), self._region_column_name()):
            if candidate and (not columns or candidate in columns):
                return candidate
        return str(fallback or "")

    def _region_column_name(self) -> str:
        """Whichever column carries the vessel identity in this frame."""
        frame = self._analysis_df
        if frame is None:
            return "territory"
        return next(
            (c for c in ("territory", "group_key", "region_id") if c in frame.columns), "territory"
        )

    def _to_wide(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Pivot a long frame to one row per subject and one column per vessel.

        The cell value is the primary measurement; subject-level covariates ride along, so
        ``age_c`` and ``sex`` stay available to every structural equation. Per-vessel coverage is
        recorded in ``self._wide_coverage``, with a dozen vessels in one model, listwise deletion
        is decided by whichever vessel is measured least often, and that is the number worth
        knowing before blaming the model.

        Returns the frame unchanged, with a warning, when it cannot be pivoted: a failed reshape
        should not empty the table the user is looking at.
        """
        if df is None or df.empty:
            return df

        measurements = self._measurements.columns()
        value_column = next((c for c in measurements if c in df.columns), "")
        region_column = self._region_column_name()
        if not value_column or region_column not in df.columns or "subject_uid" not in df.columns:
            notify(
                "Cannot reshape: this needs 'subject_uid', a region column and a measurement.",
                error=True,
            )
            return df

        try:
            wide = network_frame(
                df,
                value_column=value_column,
                region_column=region_column,
                subject_column="subject_uid",
            )
        except ValueError as exc:
            notify(f"Cannot reshape: {exc}", error=True)
            return df

        vessels = list(wide.attrs.get("vessels", []))
        n_subjects = len(wide)
        present = wide.loc[:, vessels].notna() if vessels else pd.DataFrame(index=wide.index)
        self._wide_coverage = pd.DataFrame({
            "vessel": vessels,
            "n_measured": [int(present[v].sum()) for v in vessels],
            "pct": [100.0 * float(present[v].mean()) for v in vessels],
        }).sort_values("n_measured") if vessels else None
        self._wide_complete = int(present.all(axis=1).sum()) if vessels else 0

        wide = wide.reset_index()
        wide.attrs["vessels"] = vessels
        wide.attrs["value_column"] = value_column
        log.info(
            "Wide frame: %d subject(s) × %d vessel(s); %d complete across every vessel.",
            n_subjects, len(vessels), self._wide_complete,
        )
        return wide

    def _sync_reshape_buttons(self, df: pd.DataFrame | None) -> None:
        """
        Enable the reshape controls from the *frame's* shape, not from which button was last pressed.

        A frame loaded on the subject grain is already wide without the reshape button having been
        touched, so gating on ``_wide_mode`` left Melt disabled on exactly the frames it exists for.
        """
        from nvitk.stats._statmodels_frames import subject_measurement_families

        families = subject_measurement_families(df) if df is not None and not df.empty else {}
        # A single-region measurement has no '__' columns and nothing to melt; a family needs at
        # least one region column to spread down the rows.
        self._btn_melt.setEnabled(bool(families) or bool(self._melt_families))
        self._btn_melt.setText(self._melt_button_text())
        from nvitk.stats.visit_series import visit_families

        has_visits = bool(visit_families(df)) if df is not None and not df.empty else False
        self._btn_melt_visits.setEnabled(has_visits or bool(self._melt_visits))
        self._btn_melt_visits.setText(
            f"Melt visits: {', '.join(self._melt_visits)}"[:40] if self._melt_visits else "Melt visits…"
        )

        already_wide = bool(families) or (
            df is not None and "territory" not in df.columns and not self._melt_families
        )
        if already_wide and not self._wide_mode:
            self._btn_reshape.setEnabled(False)
            self._btn_reshape.setToolTip(
                "This frame is already one row per subject — it was loaded on the subject grain. "
                "Change the grain in the Measurements panel to load it long, or use 'Melt by…' to "
                "spread one measurement's regions back down the rows."
            )
        else:
            self._btn_reshape.setEnabled(True)
            self._btn_reshape.setToolTip(
                "Switch between one row per subject × region (long) and one row per subject with a "
                "column per vessel (wide). Path models need the wide shape — an equation like "
                "'lmca ~ lica' compares two columns of the same row. Every other engine wants long."
            )

    def _melt_button_text(self) -> str:
        if not self._melt_families:
            return "Melt by…"
        if len(self._melt_families) == 1:
            return f"Melt: {self._melt_families[0]}"
        joined = ", ".join(self._melt_families)
        if len(joined) > 36:
            return f"Melt: {self._melt_families[0]} +{len(self._melt_families) - 1}"
        return f"Melt: {joined}"

    def _reshape_active(self) -> bool:
        """Whether the table's column layout differs from the joined analysis frame."""
        return bool(self._wide_mode or self._melt_families)

    def _apply_reshape(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply wide pivot and/or melt without filter rules.

        Derived columns are left out except those the melt itself needs (see
        :meth:`_split_derived`); the rest are evaluated on the result by the caller.
        """
        working = df
        if self._wide_mode:
            working = self._to_wide(working)
        if self._melt_families:
            working, _ = self._melt_stage(working)
        if self._reshape_active():
            working, _ = apply_column_renames(working, self._column_renames)
        return working

    def _split_derived(self) -> tuple[list[DerivedColumn], list[DerivedColumn]]:
        """
        Split the derived columns into ``(feeds the melt, evaluated after the reshape)``.

        Derived columns normally run after a reshape, so that ``log(pi)`` can read the melted
        ``pi``. A derived column *named* like a family member (``pwv__RICA``) is the opposite case:
        it is an input of the melt, and evaluating it afterwards left the melt with no ``pwv__``
        column at all. Those, and any earlier derived column they read, run just before the melt.
        """
        if not self._melt_families or not self._derived:
            return [], list(self._derived)
        prefixes = tuple(f"{family}__" for family in self._melt_families)
        names = {d.name for d in self._derived}
        feed = {d.name for d in self._derived if d.name.startswith(prefixes)}
        frontier = set(feed)
        while frontier:
            reads: set[str] = set()
            for spec in self._derived:
                if spec.name in frontier:
                    reads |= derived_column_references(spec) & names
            frontier = reads - feed
            feed |= frontier
        before = [d for d in self._derived if d.name in feed]
        after = [d for d in self._derived if d.name not in feed]
        return before, after

    def _derived_after_reshape(self) -> list[DerivedColumn]:
        """The derived columns evaluated on the reshaped frame (all but the melt's inputs)."""
        return self._split_derived()[1]

    def _melt_stage(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Evaluate the melt's derived inputs on *df*, then melt. Returns ``(frame, errors)``."""
        before, _after = self._split_derived()
        errors: list[str] = []
        if before:
            df, errors = apply_derived_columns(df, before)
        return self._melt_working(df), errors

    def _combined_base_frame(self) -> pd.DataFrame | None:
        """
        The **unfiltered** frame in the shape the table shows, with region combinations applied.

        The one place that knows *where* a combination belongs, mirroring :meth:`_recompute_frame`:
        before the reshape when the base already carries the region column, after it when only the
        melt produces one. Every editor and preview that needs "the frame without the filters" goes
        through here, otherwise a subject-grain load hands them a frame missing exactly the rows
        and columns the user just created, which is how the filter dialog came to offer a level
        list without the synthetic territory in it.
        """
        base = self._base_frame()
        if base is None:
            return None
        if self._combinations_applicable(base):
            combined, _, _ = apply_region_combinations(base, self._combinations)
            return self._apply_reshape(combined)
        reshaped = self._apply_reshape(base)
        if self._combinations:
            reshaped, _, _ = apply_region_combinations(reshaped, self._combinations)
        return reshaped

    def _editor_frame_for_derived(self) -> pd.DataFrame | None:
        """Column layout shown in the derived-columns editor (matches the table after melt/wide)."""
        return self._combined_base_frame()

    def _frame_with_derived_columns(self) -> tuple[pd.DataFrame, list[str]]:
        """The unfiltered table-shaped frame with the derived columns evaluated onto it."""
        combined = self._combined_base_frame()
        if combined is None:
            return pd.DataFrame(), []
        derived = self._derived_after_reshape() if self._reshape_active() else self._derived
        return apply_derived_columns(combined, derived)

    def _melt_working(self, df: pd.DataFrame) -> pd.DataFrame:
        """Melt ``self._melt_families``' per-region columns back to long, or return *df* unchanged."""
        from nvitk.stats._statmodels_frames import melt_subject_families

        if df is None or df.empty or not self._melt_families:
            return df
        try:
            return melt_subject_families(df, self._melt_families)
        except ValueError as exc:
            notify(f"Cannot melt: {exc}", error=True)
            self._melt_families = []
            return df

    def _on_melt_frame(self) -> None:
        """Choose one or more measurement families to melt back into a territory column."""
        from nvitk.stats._statmodels_frames import subject_measurement_families

        # Offer the families of the *un-melted* frame: once one is melted its columns are gone, so
        # asking the current frame would hide the option that is already active. This deliberately
        # does not consult _wide_mode: a frame loaded on the subject grain is already wide.
        probe = list(self._melt_families)
        self._melt_families = []
        self._recompute_frame(announce=False)
        # Explicit None test: a DataFrame in a boolean context raises rather than being falsy.
        probe_df = self._working_df
        families = (
            subject_measurement_families(probe_df) if probe_df is not None else {}
        )

        if not families:
            self._melt_families = probe
            self._recompute_frame(announce=False)
            notify(
                "Nothing to melt: no column is named '<measurement>__<region>'. That naming comes "
                "from a subject-grain load or the reshape button, and only a measurement with more "
                "than one region produces it.",
                error=True,
            )
            return

        dialog = MeltFamiliesDialog(self, families=families, selected=probe)
        if not dialog.exec():
            self._melt_families = probe
            self._recompute_frame(announce=False)
            return

        self._melt_families = dialog.selected_families()
        self._recompute_frame(announce=False)
        frame = self._working_df

        if not self._melt_families:
            self._btn_melt.setText("Melt by…")
            self._status.setText("Analysis dataframe: wide, not melted.")
            notify("Kept wide.")
            return

        self._btn_melt.setText(self._melt_button_text())
        levels = frame["territory"].nunique() if frame is not None and "territory" in frame else 0
        melted_label = ", ".join(self._melt_families)
        self._status.setText(
            f"Melted {melted_label} into {len(frame)} row(s) over {levels} territory level(s). "
            f"'territory' is a model term again; every other column repeats down the rows."
        )
        notify(f"Melted {melted_label} — {levels} territory levels.")

    def _melt_visits_working(self, df: pd.DataFrame) -> pd.DataFrame:
        """Spread ``self._melt_visits`` down the rows, or return *df* unchanged."""
        from nvitk.stats.visit_series import melt_visit_families

        if df is None or df.empty or not self._melt_visits:
            return df
        try:
            return melt_visit_families(df, self._melt_visits, time_family=self._melt_visit_time)
        except ValueError as exc:
            notify(f"Cannot melt visits: {exc}", error=True)
            self._melt_visits = []
            return df

    def _on_melt_visits(self) -> None:
        """Choose visit families to spread into one row per subject × visit."""
        from nvitk.stats.visit_series import visit_families

        # Families of the un-melted frame: once melted, their columns are gone.
        probe, probe_time = list(self._melt_visits), self._melt_visit_time
        self._melt_visits = []
        self._recompute_frame(announce=False)
        frame = self._working_df
        families = visit_families(frame) if frame is not None else {}
        if not families:
            self._melt_visits = probe
            self._recompute_frame(announce=False)
            notify(
                "No variable is loaded at every visit. In Covariates, set a variable's visit picker "
                "to 'all visits' and reload: it arrives as variable_v1, variable_v2, … columns.",
                error=True,
            )
            return
        dialog = MeltVisitsDialog(self, families=families, selected=probe, time_family=probe_time)
        if not dialog.exec():
            self._melt_visits, self._melt_visit_time = probe, probe_time
            self._recompute_frame(announce=False)
            return
        self._melt_visits, self._melt_visit_time = dialog.selected()
        self._recompute_frame(announce=False)
        frame = self._working_df
        if not self._melt_visits:
            self._status.setText("Visits kept as columns (one row per subject).")
            return
        unit = (frame.attrs.get("visit_time_unit") if frame is not None else None) or "visit number"
        self._status.setText(
            f"Melted {', '.join(self._melt_visits)} into {len(frame)} row(s): one per subject × visit, "
            f"'visit' and 'visit_time' ({unit}) added. Try e.g. "
            f"{self._melt_visits[0]} ~ visit_time + (visit_time | subject_uid)."
        )
        notify(f"Melted visits — {len(frame)} rows.")

    def _coverage_note(self) -> str:
        """One line naming the vessels that decide listwise deletion, or ``""``."""
        coverage = self._wide_coverage
        if coverage is None or coverage.empty:
            return ""
        sparse = coverage.head(3)
        return "  |  sparsest: " + ", ".join(
            f"{r.vessel} {r.pct:.0f}%" for r in sparse.itertuples()
        )

    def _on_reshape_frame(self) -> None:
        """Toggle the analysis dataframe between long and wide (one column per vessel)."""
        if self._analysis_df is None:
            notify("Load the data first.", error=True)
            return

        self._wide_mode = not self._wide_mode
        self._recompute_frame(announce=False)

        if not self._wide_mode:
            self._wide_coverage = None
            self._melt_families = []
            self._btn_melt.setText("Melt by…")
            self._btn_reshape.setText("Reshape → wide")
            self._status.setText("Analysis dataframe: long (one row per subject × region).")
            notify("Reshaped to long.")
            return

        self._btn_reshape.setText("Reshape → long")
        frame = self._working_df
        vessels = list(frame.attrs.get("vessels", [])) if frame is not None else []
        if not vessels:
            # The pivot bailed out and returned the long frame: reset the button to match.
            self._wide_mode = False
            self._btn_reshape.setText("Reshape → wide")
            return

        complete = self._wide_complete
        self._status.setText(
            f"Analysis dataframe: wide — {len(frame)} subject(s) × {len(vessels)} vessel column(s) "
            f"of {frame.attrs.get('value_column')}; {complete} complete across every vessel."
            + self._coverage_note()
        )
        if complete == 0:
            notify(
                "Reshaped to wide, but no subject has every vessel measured — a path model over "
                "all of them would have nothing to fit. Narrow the model to the well-covered "
                "vessels.",
                error=True,
            )
        else:
            notify(f"Reshaped to wide: {len(vessels)} vessel columns, {complete} complete rows.")

    def _structural_columns(self) -> set[str]:
        """
        Columns the frame is built on, which dropping would break rather than simplify.

        The subject key, the region key and the primary measurement are what every later stage
        addresses: filters join on them, the reshape pivots on them, and the measurement is the
        cell value. Removing one does not give a smaller frame, it gives a frame nothing can be
        rebuilt from.
        """
        structural = {"subject_uid", self._region_column_name()}
        measurements = self._measurements.columns()
        if measurements:
            structural.add(measurements[0])
        return structural

    def _on_drop_column(self, column: str) -> None:
        """Hide a column from the working frame, leaving the dataset untouched."""
        if not column:
            return
        if column in self._structural_columns():
            notify(
                f"“{column}” is a key the frame is built on (subject, region or the primary "
                f"measurement) — dropping it would leave nothing to rebuild from.",
                error=True,
            )
            return

        self._dropped_columns.add(column)
        used_by = [d.name for d in self._derived if column in getattr(d, "expression", "")]
        self._recompute_frame(announce=False)
        note = f" It is still read by {', '.join(used_by)}." if used_by else ""
        self._status.setText(
            f"Dropped “{column}” — {len(self._dropped_columns)} column(s) hidden. "
            f"The dataset is unchanged; restore from any column's right-click menu.{note}"
        )
        notify(f"Dropped {column}.{note}")

    def _on_rename_column(self, column: str) -> None:
        """Ask for a new name for one column and apply it."""
        if not column or self._rename_refused(column):
            return
        new, ok = QInputDialog.getText(
            self, "Rename column", f"New name for “{column}”:", text=column
        )
        new = str(new or "").strip()
        if ok and new and new != column:
            self._rename_columns({column: new})

    def _on_rename_family(self, family: str) -> None:
        """Rename a measurement family: every ``<family>__<region>`` column at once."""
        frame = self._working_df
        if not family or frame is None:
            return
        prefix = f"{family}__"
        members = [str(c) for c in frame.columns if str(c).startswith(prefix)]
        if not members:
            return
        new, ok = QInputDialog.getText(
            self,
            "Rename measurement",
            f"New name for “{family}” (its {len(members)} region column(s) keep their region "
            f"suffix):",
            text=family,
        )
        new = str(new or "").strip()
        if not ok or not new or new == family:
            return
        if "__" in new:
            notify("A measurement name cannot contain '__': that separates it from the region.",
                   error=True)
            return
        mapping = {c: f"{new}{c[len(family):]}" for c in members}
        if self._rename_columns(mapping) and family in self._melt_families:
            # The melt is keyed on the family prefix, which has just changed.
            self._melt_families = [new if f == family else f for f in self._melt_families]
            self._btn_melt.setText(self._melt_button_text())
            self._recompute_frame(announce=False)

    def _rename_refused(self, column: str) -> bool:
        """Refuse, with a message, to rename a column the frame is built on."""
        protected = self._structural_columns() | {"group_key", "territory", "region_id"}
        if column in protected:
            notify(
                f"“{column}” is a key the frame is built on (subject, region or the primary "
                f"measurement); renaming it would break the reshape and the filters. Add a derived "
                f"column under the new name instead.",
                error=True,
            )
            return True
        return False

    def _rename_columns(self, mapping: dict[str, str]) -> bool:
        """
        Rename columns ``{old: new}`` everywhere the frame recipe names them.

        A derived column is renamed in its own definition; any other column gets an entry in
        ``_column_renames``. Either way the column types, reference levels, dropped set, filter
        rules, region combinations and the derived columns that read it follow the new name, so
        the recipe keeps meaning the same thing. Model formulas are the user's text and are left
        alone; the status line says when one still names an old column.
        """
        from dataclasses import replace

        mapping = {str(o): str(n).strip() for o, n in mapping.items() if str(n).strip() != str(o)}
        if not mapping:
            return False
        bad = [n for n in mapping.values() if not IDENTIFIER_RE.match(n)]
        if bad:
            notify(
                f"Not a valid column name: {', '.join(bad)} (letters, digits and '_', not starting "
                f"with a digit).",
                error=True,
            )
            return False
        existing: set[str] = set()
        for frame in (self._working_df, self._combined_base_frame()):
            if frame is not None:
                existing |= set(map(str, frame.columns))
        existing |= {d.name for d in self._derived}
        clash = [n for n in mapping.values() if n in existing and n not in mapping]
        if clash or len(set(mapping.values())) < len(mapping):
            notify(f"Column already exists: {', '.join(clash) or 'duplicate new names'}.", error=True)
            return False

        derived_names = {d.name for d in self._derived}
        for old, new in mapping.items():
            if old not in derived_names:
                # Chain onto an earlier rename (a → b, then b → c is a → c), dropping a rename back.
                source = next((k for k, v in self._column_renames.items() if v == old), old)
                self._column_renames.pop(source, None)
                if source != new:
                    self._column_renames[source] = new
            self._derived = [rename_derived_references(d, old, new) for d in self._derived]
            for table in (self._column_types, self._reference_levels):
                if old in table:
                    table[new] = table.pop(old)
            if old in self._dropped_columns:
                self._dropped_columns.discard(old)
                self._dropped_columns.add(new)
            self._combinations = [
                replace(c, value_column=new) if c.value_column == old else c
                for c in self._combinations
            ]

        rules = []
        for rule in self._chips.rules():
            changes: dict[str, Any] = {}
            if rule.column in mapping:
                changes["column"] = mapping[rule.column]
            if rule.by in mapping:
                changes["by"] = mapping[rule.by]
            rules.append(replace(rule, **changes) if changes else rule)
        self._chips.set_rules(rules, [])

        self._recompute_frame(announce=False)
        formulas = " ".join(
            w.text() if hasattr(w, "text") else w.toPlainText()
            for w in (self._formula, self._groups, self._re_formula, self._vc_formula)
        )
        stale = [o for o in mapping if re.search(rf"(?<![A-Za-z0-9_]){re.escape(o)}(?![A-Za-z0-9_])", formulas)]
        note = f"  The model formula still names {', '.join(stale)}." if stale else ""
        shown = ", ".join(f"{o} → {n}" for o, n in list(mapping.items())[:3])
        more = f" (+{len(mapping) - 3})" if len(mapping) > 3 else ""
        self._status.setText(f"Renamed {shown}{more}. The dataset is unchanged.{note}")
        notify(f"Renamed {shown}{more}.{note}")
        return True

    def _on_change_column_type(self, column: str, kind: str) -> None:
        """Recast one column, or clear its override with ``auto``."""
        if not column:
            return
        if kind == "auto":
            self._column_types.pop(column, None)
        else:
            self._column_types[column] = kind

        self._recompute_frame(announce=False)
        frame = self._working_df
        dtype = frame[column].dtype if frame is not None and column in frame.columns else "?"
        label = COLUMN_TYPES.get(kind, (kind, ""))[0]

        # A cast that silently drops values is the one worth naming: it shrinks every model built
        # on the column, and the row count alone will not say why.
        note = ""
        if frame is not None and column in frame.columns:
            base = self._analysis_df
            if base is not None and column in base.columns:
                lost = int(base[column].notna().sum()) - int(frame[column].notna().sum())
                if lost > 0:
                    note = f"  |  {lost} value(s) did not convert and are now missing"
        self._status.setText(f"{column} → {label} (dtype {dtype}){note}")
        notify(f"{column} is now {label}.{note}")

    def _on_set_reference_level(self, column: str, level: str) -> None:
        """Make *level* the treatment reference for *column*, or clear the override."""
        if not column:
            return
        # The region is carried twice ('territory' and 'group_key' hold the same labels), and a
        # formula may name either. Setting the reference on only the clicked one left the model
        # using the untouched copy, where R falls back to the alphabetically first level.
        from nvitk.stats._statmodels_frames import region_alias_columns

        targets = region_alias_columns(self._analysis_df, column)
        if not level:
            for target in targets:
                self._reference_levels.pop(target, None)
        else:
            for target in targets:
                self._reference_levels[target] = level

        self._recompute_frame(announce=False)
        frame = self._working_df
        if not level:
            self._status.setText(f"{column}: reference cleared — the frame's own order decides.")
            notify(f"{column}: default reference.")
            return

        # Confirm against the rebuilt frame rather than the request: an unusable level is dropped
        # by apply_reference_levels with a note, and the status must not claim it was applied.
        applied = (
            frame is not None
            and column in frame.columns
            and list(getattr(frame[column].dtype, "categories", [])[:1]) == [level]
        )
        if applied:
            also = [t for t in targets if t != column]
            mirror = f" (also applied to {', '.join(also)})" if also else ""
            self._status.setText(
                f"{column}: reference is now {level!r}{mirror} — every other level is contrasted "
                f"against it, and {level!r} itself drops out of the coefficient table."
            )
            notify(f"{column} reference: {level}.")
        else:
            self._reference_levels.pop(column, None)
            notify(f"Could not set {level!r} as the reference for {column}.", error=True)

    def _on_restore_columns(self) -> None:
        """Put every dropped column back."""
        if not self._dropped_columns:
            return
        restored = sorted(self._dropped_columns)
        self._dropped_columns.clear()
        self._recompute_frame(announce=False)
        self._status.setText(f"Restored {len(restored)} column(s): {', '.join(restored)}.")
        notify(f"Restored {len(restored)} column(s).")

    def _on_export_summary(self, column: str, by: str) -> None:
        """
        Export per-group descriptive statistics for one measurement.

        Summarises the **working** frame (derived columns computed, filters applied), so the table
        describes the rows a model would be fitted on rather than the raw load. The export carries a
        provenance sheet and the underlying values, because a sheet of means with no record of which
        column, which grouping and which confidence level is unreadable a month later.
        """
        frame = self._working_df
        if frame is None or frame.empty:
            notify("Reload the data before exporting a summary.", error=True)
            return

        try:
            summary = summarize_by_group(frame, column, by=by or "")
        except ValueError as exc:
            notify(str(exc), error=True)
            self._status.setText(str(exc))
            return

        stem = f"{column}_by_{by}" if by else f"{column}_summary"
        suggested = statmodels_root(self._repo) / f"{stem}.xlsx"
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export summary of {column}", str(suggested),
            "Excel (*.xlsx);;CSV (*.csv);;TSV (*.tsv);;All (*)",
        )
        if not path:
            return
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(".xlsx")

        keep = [
            c for c in dict.fromkeys([by, column, "subject_uid", "territory"])
            if c and c in frame.columns
        ]
        try:
            written = export_group_summary(
                target,
                summary,
                provenance=summary_provenance(
                    summary, dataset=str(statmodels_root(self._repo)), n_rows_source=len(frame)
                ),
                values=frame.loc[:, keep] if keep else None,
            )
        except Exception as exc:
            log.debug("Summary export failed: %s", exc, exc_info=True)
            notify(f"Export failed: {exc}", error=True)
            self._status.setText(f"Export failed: {exc}")
            return

        n_groups = int((summary["group"] != OVERALL_LABEL).sum())
        notify(f"Summary of {column} \u2192 {written.name}")
        self._status.setText(
            f"Exported {column} summarised by {by or 'the whole cohort'} \u2014 {n_groups} group(s) "
            f"over {len(frame)} row(s) \u2192 {written}"
        )

    def _on_qc_filter(self, column: str, key: str) -> None:
        """
        Apply a ready-made quality-control filter to the analysis dataframe.

        These *drop* rows, so they change the fit: unlike the plot's QC gate, which only greys
        observations out. Existing rules on the same columns are replaced rather than stacked, so
        re-picking a preset re-applies it instead of intersecting two copies of itself.
        """
        if self._analysis_df is None or self._analysis_df.empty:
            notify("Reload the data before applying a QC filter.", error=True)
            return

        decision: dict[str, object] = {}
        try:
            preset = QC_FILTER_BY_KEY[key]
            missing = [c for c in preset.requires if c not in self._analysis_df.columns]
            if missing:
                # Read from the dataset only. Scoring here would give this session's filter a
                # different answer from the published metrics and from every other session; the QC
                # has to mean the same thing wherever it is read.
                raise ValueError(
                    f"{preset.label!r} needs {', '.join(missing)}, which this dataset does not "
                    f"carry. Run 'nvitk-neurovasq-autoqc' to publish the QC metrics, then reload."
                )
            if key in SUBJECT_AWARE_KEYS:
                # The flow presets are not a column threshold: exempt vessels are kept whatever
                # their (absent) score, and a failing carotid or basilar takes its whole subject.
                # The decision is materialised as a column so the chip stays removable.
                keep, decision = flow_qc_keep(
                    self._analysis_df, metric=SUBJECT_AWARE_KEYS[key],
                    region_column=self._region_column_name(),
                )
                self._analysis_df = self._analysis_df.assign(
                    **{KEEP_COLUMN: keep.astype(float)}
                )
            rules = preset_rules(key, self._analysis_df)
        except (KeyError, ValueError) as exc:
            notify(str(exc), error=True)
            self._status.setText(str(exc))
            return

        before = len(self._working_df) if self._working_df is not None else 0
        touched = {r.column for r in rules}
        kept = [r for r in self._chips.rules() if r.column not in touched]
        self._chips.set_rules([*kept, *rules], report=[])
        self._recompute_frame(announce=False)
        after = len(self._working_df) if self._working_df is not None else 0

        removed = max(before - after, 0)
        notify(f"{preset.label}: {removed} row(s) removed.")
        if decision:
            note_parts = [
                f"{decision['n_failing']} vessel(s) failed",
                f"{decision['n_exempt_kept']} exempt row(s) kept (communicating / venous)",
            ]
            if decision["subjects_dropped"]:
                note_parts.append(
                    f"{decision['subjects_dropped']} subject(s) dropped entirely because "
                    f"{', '.join(decision['critical_failures'])} failed"
                )
            log.info("QC filter: %s.", "; ".join(note_parts))
        note = (
            f"{preset.label} — {removed} of {before} row(s) removed, {after} remain. "
            f"This filters the model, not just the plot; remove the chip to undo."
        )
        if decision and decision.get("subjects_dropped"):
            note += (
                f"  {decision['subjects_dropped']} subject(s) removed entirely — "
                f"{', '.join(decision['critical_failures'])} implausible, which makes that "
                f"subject's other flows unreliable too."
            )
        if decision:
            note += f"  {decision['n_exempt_kept']} communicating/venous row(s) kept."
        self._status.setText(note)

    def _on_column_plot(self, column: str, kind: str) -> None:
        """
        Open the distribution viewer for one column.

        Draws from the **unfiltered** frame with the filtered-out rows marked, so the plot shows
        what the filters removed rather than hiding it, which is the only way to tell a filter that
        took out a coherent cluster from one that took out scattered noise.
        """
        base = self._analysis_df if self._analysis_df is not None else self._working_df
        if base is None or base.empty:
            notify("Reload the data before plotting a column.", error=True)
            return

        frame, excluded = self._frame_with_exclusions()
        if column not in frame.columns:
            notify(f"“{column}” is not in the analysis dataframe.", error=True)
            return
        dialog = ColumnPlotDialog(
            self, frame=frame, column=column, kind=kind, excluded_mask=excluded,
            default_directory=statmodels_root(self._repo),
        )
        dialog.show()

    def _on_subject_plot(self, subject: str) -> None:
        """
        Open the anatomical viewer for one subject.

        Drawn from the **working** frame, unlike the column viewer: this window is about what a
        subject's anatomy looks like, and painting a vessel the filters have already rejected would
        show a value the analysis is not using.
        """
        frame = self._working_df if self._working_df is not None else self._analysis_df
        if frame is None or frame.empty:
            notify("Reload the data before opening a subject.", error=True)
            return
        if "subject_uid" not in frame.columns:
            notify("The analysis dataframe has no subject_uid column.", error=True)
            return

        dialog = SubjectPlotDialog(
            self,
            frame=frame,
            subject=str(subject),
            region_column=self._region_column_name(),
            atlas=self._brain_atlas_key(),
            default_directory=statmodels_root(self._repo),
        )
        dialog.show()

    def _frame_with_exclusions(self) -> tuple[pd.DataFrame, Any]:
        """
        The derived frame plus a boolean mask of the rows the active filters removed.

        The mask is built by comparing the filtered frame's index against the unfiltered one, so it
        follows whatever rules are active without this needing to re-implement them.
        """
        derived, _ = self._frame_with_derived_columns()
        working = self._working_df
        if working is None or len(working) >= len(derived):
            return derived, None
        kept = set(working.index)
        return derived, ~derived.index.isin(kept) if kept else None

    def _on_publish_column(self, column: str) -> None:
        """
        Write a derived column into the dataset as a variable.

        The target table follows the column's *source*: a transform of an image measurement becomes
        an image measurement keyed on subject × region, a transform of a clinical variable becomes a
        clinical one keyed on subject. The dialog states which and why, and nothing is written until
        it is confirmed: this is the one action here that changes a shared dataset.
        """
        frame = self._working_df
        spec = next((d for d in self._derived if d.name == column), None)
        if frame is None or frame.empty:
            notify("Reload the data before publishing a column.", error=True)
            return
        if spec is None:
            notify(f"“{column}” is not a derived column.", error=True)
            return

        target = resolve_publish_target(
            column,
            derived=self._derived,
            measurement_columns={s.column(): s for s in self._measurements.specs()},
            clinical_columns=checked_variable_ids(self._clinical_list),
            cognitive_columns=checked_variable_ids(self._cognitive_list),
            frame_columns=list(frame.columns),
        )
        definition = (
            f"{spec.kind}: {spec.expression}" if spec.kind == "expression"
            else f"{spec.kind}({spec.source}"
            + (f", {spec.transform}" if spec.transform else "")
            + ")"
        )
        region_columns = [c for c in ("territory", "group_key", "region_id") if c in frame.columns]

        dialog = PublishDerivedDialog(
            self,
            repo=self._repo,
            frame=frame,
            column=column,
            target=target,
            definition=definition,
            region_columns=region_columns or ["territory"],
        )
        if not dialog.exec():
            return
        summary = dialog.summary()
        request = dialog.request()
        notify(
            f"Published {request.variable_id} → {summary.get('table')} "
            f"({summary.get('n_rows', 0)} rows)."
        )
        self._status.setText(
            f"Published “{column}” as {request.variable_id} in {summary.get('table')} — "
            f"{summary.get('n_rows', 0)} rows over {summary.get('n_subjects', 0)} subjects. "
            f"Reload to see it in the covariate lists."
        )

    def _on_export_frame(self) -> None:
        """Save the active (derived + filtered) frame to a spreadsheet."""
        frame = self._working_df
        if frame is None or frame.empty:
            notify("Nothing to export — reload the data first.", error=True)
            return

        suggested = statmodels_root(self._repo) / f"{self._model_name.text().strip() or 'analysis'}.xlsx"
        path, selected = QFileDialog.getSaveFileName(
            self,
            "Export analysis dataframe",
            str(suggested),
            "Excel workbook (*.xlsx);;CSV (*.csv);;Tab-separated (*.tsv)",
        )
        if not path:
            return
        # A user who typed a bare name gets the extension of the filter they picked.
        out = Path(path)
        if not out.suffix:
            out = out.with_suffix({"CSV (*.csv)": ".csv", "Tab-separated (*.tsv)": ".tsv"}.get(selected, ".xlsx"))

        provenance = build_provenance_frame(
            frame=frame,
            source_rows=len(self._analysis_df) if self._analysis_df is not None else len(frame),
            measurements=self._measurements.specs(),
            join=self._measurements.join(),
            covariates=(self._load_meta or {}).get("covariates", []),
            visit_provenance=(self._load_meta or {}).get("visit_provenance", {}),
            derived=self._derived,
            filters=self._chips.rules(),
            filter_report=self._filter_report,
            dataset=str(self._repo.root),
        )
        try:
            written = export_analysis_frame(out, frame, provenance=provenance)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            notify(f"Export failed: {exc}", error=True)
            return
        self._status.setText(f"Exported {len(frame)} rows → {written}")
        notify(f"Exported analysis dataframe → {written}")

    def _on_set_plot_x(self, column: str) -> None:
        """Use *column* as the plot's x axis."""
        idx = self._plot_x.findText(column)
        if idx >= 0:
            self._plot_x.setCurrentIndex(idx)

    # Analysis type
    def _analysis_kind(self) -> str:
        """The selected analysis type."""
        return str(self._analysis_type.currentData() or ANALYSIS_MIXEDLM)

    def _on_glm_family_changed(self) -> None:
        """Offer only the links the selected GLM family supports, and describe it."""
        spec = GLM_FAMILIES.get(str(self._glm_family.currentData() or "gaussian"))
        if spec is None:
            return
        current = str(self._glm_link.currentData() or "")
        self._glm_link.blockSignals(True)
        self._glm_link.clear()
        for link in spec.links:
            self._glm_link.addItem(link, link)
        idx = self._glm_link.findData(current if current in spec.links else spec.default_link)
        self._glm_link.setCurrentIndex(max(idx, 0))
        self._glm_link.blockSignals(False)
        self._glm_family.setToolTip(spec.description)
        if self._analysis_kind() == ANALYSIS_GLM:
            self._analysis_hint.setText(spec.description)

    def _r_backend_status(self):
        """Probe the R backend once per window: the Rscript call takes a moment."""
        if self._r_status is None:
            self._r_status = r_backend_status()
            log.info("R/lme4 backend: %s", self._r_status.summary())
        return self._r_status

    def _on_formula_changed(self) -> None:
        """Keep the MMRM covariance controls in step with an inline term as it is typed."""
        if self._analysis_kind() == ANALYSIS_MMRM:
            self._sync_mmrm_hint()

    def _mmrm_backend_status(self):
        """Probe the mmrm backend once per window."""
        if self._mmrm_status is None:
            self._mmrm_status = mmrm_backend_status()
            log.info("R/mmrm backend: %s", self._mmrm_status.summary())
        return self._mmrm_status

    def _robust_backend_status(self):
        """Probe the robustbase backend once per window."""
        if self._robust_status is None:
            self._robust_status = robust_backend_status()
            log.info("R/robustbase backend: %s", self._robust_status.summary())
        return self._robust_status

    def _suggested_mmrm_term(self) -> str:
        """A covariance term that would suit the loaded frame, offered when the formula lacks one."""
        df = self._working_df
        columns = set(df.columns) if df is not None else set()
        visit = next((c for c in ("territory", "group_key") if c in columns), "territory")
        subject = next((c for c in ("subject_uid", "patient_id") if c in columns), "subject_uid")
        return f"us({visit} | {subject})"

    def _sync_mmrm_hint(self) -> None:
        """
        Describe the covariance term written in the formula, and pre-flight it against the frame.

        The term is part of the formula, so it is read from there rather than assembled from
        controls, but it still drives the checks that R's own error messages do not make obvious:
        which columns it needs, whether any subject × level cell is duplicated, and whether the
        structure has more parameters than the data can support.
        """
        formula = self._formula.toPlainText().strip()
        _fixed, term = parse_mmrm_covariance(formula)

        if term is None:
            self._analysis_hint.setText(
                "Write the covariance structure into the formula, as in R — for example:\n"
                f"    … + {self._suggested_mmrm_term()}\n"
                "Structures: "
                + ", ".join(f"{k} ({v.label.lower()})" for k, v in COVARIANCE_STRUCTURES.items())
            )
            return

        spec = COVARIANCE_STRUCTURES.get(term.structure)
        lines = [f"{term.text} — {spec.label}: {spec.description}" if spec else term.text]

        df = self._working_df
        if df is not None:
            missing = [c for c in term.columns() if c not in df.columns]
            if missing:
                lines.append(f"⚠ Not a column of the analysis dataframe: {', '.join(missing)}.")
            else:
                lines.extend(
                    f"⚠ {p}"
                    for p in validate_mmrm_data(
                        df, visit=term.visit, subject=term.subject, structure=term.structure
                    )
                )
        self._analysis_hint.setText("\n".join(lines))

    def _on_convert_to_lme4(self) -> None:
        """Rewrite the MixedLM fields as a single lme4 formula, in place."""
        try:
            converted = mixedlm_to_lme4_formula(
                self._formula.toPlainText().strip(),
                groups=self._groups.text().strip() or "group_key",
                re_formula=self._re_formula.text().strip() or "1",
                vc_formula=parse_vc_formula(self._vc_formula.text()),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Cannot convert", str(exc))
            return
        self._formula.setPlainText(converted)
        notify("Converted the MixedLM specification to an lme4 formula.")

    def _on_insert_term(self) -> None:
        """Insert a spline / polynomial term into the formula at the cursor."""
        df = self._working_df
        if df is None or df.empty:
            notify("Reload data before building a term.", error=True)
            return
        numeric = [str(c) for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not numeric:
            notify("No numeric column to build a term from.", error=True)
            return
        dialog = SplineTermDialog(self, columns=numeric)
        if not dialog.exec():
            return
        cursor = self._formula.textCursor()
        cursor.insertText(dialog.term())

    def _on_insert_covariance_term(self) -> None:
        """Insert an mmrm covariance term into the formula at the cursor."""
        df = self._working_df
        if df is None or df.empty:
            notify("Reload data before building a covariance term.", error=True)
            return
        # A covariance term indexes levels, so float columns are never candidates.
        candidates = [str(c) for c in df.columns if not pd.api.types.is_float_dtype(df[c])]
        if len(candidates) < 2:
            notify("Need at least two non-numeric columns to build a covariance term.", error=True)
            return

        _fixed, existing = parse_mmrm_covariance(self._formula.toPlainText())
        dialog = CovarianceTermDialog(
            self,
            columns=candidates,
            visit=existing.visit if existing else "",
            subject=existing.subject if existing else "",
        )
        if not dialog.exec():
            return
        if existing is not None:
            # Replacing beats appending: two covariance terms is not a valid mmrm formula, and the
            # parser would silently take the first.
            self._formula.setPlainText(
                self._formula.toPlainText().replace(existing.text, dialog.term(), 1)
            )
            return
        cursor = self._formula.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(f" + {dialog.term()}")

    def _sync_analysis_type(self) -> None:
        """Swap the formulation panel and hide the controls the selected engine does not use."""
        kind = self._analysis_kind()
        page = {ANALYSIS_NONLINEAR: 1, ANALYSIS_MEDIATION: 2, ANALYSIS_ASSOC_PANEL: 3}.get(kind, 0)
        self._model_stack.setCurrentIndex(page)
        self._analysis_hint.setText(ANALYSIS_HINTS.get(kind, ""))

        # A random structure only exists for MixedLM; a family/link only for GLM; robust standard
        # errors only for OLS. Showing them all at once invites fitting something you did not mean.
        is_mixed = kind == ANALYSIS_MIXEDLM
        for widget in (self._groups, self._groups_label, self._re_formula, self._re_label,
                       self._vc_formula, self._vc_label):
            widget.setVisible(is_mixed)
        is_glm = kind == ANALYSIS_GLM
        for widget in (self._glm_family, self._glm_family_label, self._glm_link, self._glm_link_label):
            widget.setVisible(is_glm)
        is_ols = kind == ANALYSIS_OLS
        for widget in (self._robust_row, self._robust_label, self._standardize, self._standardize_label):
            widget.setVisible(is_ols or is_glm)
        self._sync_cluster_combo()
        is_lme4 = kind == ANALYSIS_LME4
        for widget in (self._lme4_family, self._lme4_family_label,
                       self._lme4_reml, self._lme4_reml_label, self._btn_lme4_convert):
            widget.setVisible(is_lme4)
        is_bayes = kind == ANALYSIS_BAYES
        for widget in (self._bayes_sampling, self._bayes_sampling_label, self._bayes_priors, self._bayes_priors_label):
            widget.setVisible(is_bayes)
        # Same formula syntax as lme4: the MixedLM -> lme4 conversion serves it too.
        self._btn_lme4_convert.setVisible(is_lme4 or is_bayes)
        is_mmrm = kind == ANALYSIS_MMRM
        for widget in (self._mmrm_method, self._mmrm_method_label):
            widget.setVisible(is_mmrm)
        is_sem = kind == ANALYSIS_SEM
        for widget in (self._sem_backend, self._sem_backend_label,
                       self._sem_estimator, self._sem_estimator_label,
                       self._sem_missing, self._sem_missing_label,
                       self._sem_group, self._sem_group_label,
                       self._sem_standardize, self._sem_standardize_label):
            widget.setVisible(is_sem)
        if is_sem:
            self._sync_sem_groups()
        is_mrf = kind == ANALYSIS_MRF
        for widget in (self._mrf_family, self._mrf_family_label,
                       self._mrf_method, self._mrf_method_label):
            widget.setVisible(is_mrf)
        is_lmrob = kind == ANALYSIS_LMROB
        for widget in (self._lmrob_method, self._lmrob_method_label,
                       self._lmrob_psi, self._lmrob_psi_label,
                       self._lmrob_setting, self._lmrob_setting_label):
            widget.setVisible(is_lmrob)
        if is_lmrob:
            # A preset fixes both the estimation chain and the loss, so leaving them editable would
            # show a choice that has no effect.
            preset = bool(self._lmrob_setting.currentData())
            self._lmrob_method.setEnabled(not preset)
            self._lmrob_psi.setEnabled(not preset)
        self._btn_insert_covariance.setVisible(is_mmrm)
        # The network-syntax builder writes the whole path model, which only SEM consumes.
        self._btn_network_syntax.setVisible(is_sem)
        # The curved-term builder emits patsy syntax (bs(...), I(x ** 2)); the R engines parse their
        # formulas in R, where those are wrong. Offer it only where it applies.
        self._btn_insert_term.setVisible(kind not in ANALYSIS_R_KINDS)
        # An MMRM's covariance is estimated by REML in the same sense, so the toggle applies here too.
        for widget in (self._lme4_reml, self._lme4_reml_label):
            widget.setVisible(is_lme4 or is_mmrm)

        if is_lme4 or is_mmrm or is_lmrob or is_sem or is_mrf:
            status = (
                self._r_backend_status() if is_lme4
                else self._mmrm_backend_status() if is_mmrm
                else self._robust_backend_status() if is_lmrob
                else sem_backend_status() if is_sem
                else gam_backend_status()
            )
            if not status.available:
                self._analysis_hint.setText(f"⚠ {status.reason}\n{status.install_hint()}")
            else:
                self._analysis_hint.setText(f"{ANALYSIS_HINTS[kind]}\nUsing {status.summary()}.")
        if is_mmrm:
            self._sync_mmrm_hint()

        # The figure picker serves mediation and MMRM, which each produce several plots; the group
        # checklist only applies to the grouped model plots.
        display = self._map_display()
        # Every model has figures to pick now: its own, and the forest plots of its coefficients.
        self._plot.set_kind_row_visible(True)
        # The checklist drives the anatomical maps too, so it stays visible there whatever
        # engine produced the fit.
        # Not beside a forest plot or the sampler's diagnostics, where there are no groups to hide.
        from nvitk.stats.forest import FOREST_KINDS

        figure_key = str(self._mediation_plot.currentData() or "")
        own_figure = figure_key in FOREST_KINDS or (kind == ANALYSIS_BAYES and figure_key != "")
        self._plot.set_groups_visible((kind in ANALYSIS_FORMULA_KINDS or bool(display)) and not (own_figure and not display))
        # Panelling needs a family of curves over anatomical levels to split up.
        for widget in (self._plot_display, self._plot_display_label):
            widget.setVisible(kind in ANALYSIS_PANEL_KINDS)
        # The contrast picker applies to all three maps; atlas / hemisphere / views only to the
        # cortical one, which is the only display with a choice of geometry.
        # The whole second row belongs to the maps, so it appears and disappears with them.
        self._plot.set_map_options_visible(bool(display))
        # Atlas, effect-size threshold and the curvature pair are the brain map's alone: a
        # voxelwise result has no parcellation, and plot_img_on_surf has no shading control.
        for widget in (self._brain_atlas, self._brain_atlas_label,
                       self._brain_threshold, self._brain_threshold_label,
                       self._brain_shading, self._brain_blend):
            widget.setVisible(display == "brain")
        # Geometry and opacity mean the same thing on either surface, so the voxelwise display
        # shares these rather than growing a duplicate set that could drift out of step.
        surface_display = display in {"brain", _DISPLAY_VOXELWISE}
        vox_view = self._voxelwise_view() if display == _DISPLAY_VOXELWISE else ""
        on_surface = display == "brain" or vox_view == "surface"
        for widget in (self._brain_hemi, self._brain_hemi_label,
                       self._brain_surface, self._brain_surface_label):
            widget.setVisible(surface_display and on_surface)
        opacity_ok = display == "brain" or (
            display == _DISPLAY_VOXELWISE and supports_opacity(vox_view)
        )
        for widget in (self._brain_opacity, self._brain_opacity_label):
            widget.setVisible(surface_display and opacity_ok)

        for widget in (self._vox_dir, self._vox_dir_label, self._vox_browse,
                       self._vox_kind, self._vox_kind_label,
                       self._vox_cmap, self._vox_cmap_label,
                       self._vox_pmin, self._vox_pmin_label,
                       self._vox_pmax, self._vox_pmax_label):
            widget.setVisible(display == _DISPLAY_VOXELWISE)
        self._sync_voxelwise_cut_controls(vox_view)
        # The colormap belongs to the two fit-derived maps. A 1-p map is one-sided and always drawn
        # on a sequential scale, so offering a diverging colormap would invite centring a quantity
        # that has no midpoint.
        for widget in (self._vasc_cmap, self._vasc_cmap_label):
            widget.setVisible(bool(display) and display != _DISPLAY_VOXELWISE)
        self._brain_blend.setEnabled(self._brain_shading.isChecked())
        # No view angle to pick when a flat map shows the whole cortex at once, nor in 3-D where
        # the view is whatever you rotate the brain to.
        # No view angle to pick when a flat map shows the whole cortex at once, nor in 3-D where
        # the view is whatever you rotate the brain to.
        fixed_view = (
            str(self._brain_surface.currentData() or "") == "flat"
            or self._interactive_plot.isChecked()
        )
        for widget in (self._brain_views, self._brain_views_label):
            widget.setVisible(surface_display and on_surface and not fixed_view)
        self._sync_map_contrasts(display)
        self._sync_display_enabled()
        # A map display is checked first because it *replaces* the engine's own figure set: left
        # after the engine branches, an MMRM or lmrob fit kept offering only its own plots and the
        # map's estimate/p-value views were unreachable.
        if display == _DISPLAY_VOXELWISE:
            self._set_plot_kinds(VOXELWISE_VIEW_KINDS)
        elif display == "vascular":
            self._set_plot_kinds(self._vascular_plot_kinds())
        elif display == "brain":
            self._set_plot_kinds(self._brain_plot_kinds())
        elif is_mmrm:
            self._set_plot_kinds(self._with_forest(_MMRM_PLOTS))
        elif is_lmrob:
            self._set_plot_kinds(self._with_forest(_LMROB_PLOTS))
        elif is_sem:
            self._set_plot_kinds(self._with_forest(_SEM_PLOTS))
        elif is_mrf:
            self._set_plot_kinds(self._with_forest(_MRF_PLOTS))
        elif kind == ANALYSIS_BAYES:
            self._set_plot_kinds(self._with_forest(_BAYES_PLOTS))
        elif kind in ANALYSIS_FORMULA_KINDS or kind == ANALYSIS_NONLINEAR:
            self._set_plot_kinds(self._with_forest((("Model fit", ""),)))
        elif kind == ANALYSIS_MEDIATION and self._mediation_bundle is None:
            self._set_plot_kinds((("Run a mediation first", ""),))
        elif kind == ANALYSIS_ASSOC_PANEL:
            from nvitk.stats.association_panel import PANEL_FIGURES

            self._set_plot_kinds(
                [(label, key) for key, label in PANEL_FIGURES.items()]
                if self._panel_bundle is not None else (("Run a panel first", ""),)
            )

        if kind == ANALYSIS_ASSOC_PANEL:
            self._panel_form.set_columns(self._working_df)
            if self._panel_bundle is None:
                self._report.set_message("Write the domains and outcomes and press Run panel.")
                self._plot.clear()
                self._plot.set_levels("", [])
            else:
                self._show_panel_report()
        elif kind == ANALYSIS_MEDIATION:
            self._mediation_form.set_columns(self._working_df)
            if self._mediation_bundle is None:
                self._report.set_message("Configure the mediation and press Run.")
                self._plot.clear()
                self._plot.set_levels("", [])
        else:
            if kind == ANALYSIS_NONLINEAR:
                self._sync_nonlinear_columns(self._working_df)
            if self._last_result is None:
                self._report.set_message("Fit a model to see its summary here.")
                self._plot.clear()

    def _sync_nonlinear_columns(self, df: pd.DataFrame | None) -> None:
        """Offer the frame's numeric columns as the curve's x and y."""
        numeric = (
            [str(c) for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            if df is not None and not df.empty
            else []
        )
        for combo, preferred in ((self._nl_x, ("age_c", "age_at_mri")), (self._nl_y, tuple(self._measurements.columns()))):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            for name in numeric:
                combo.addItem(name)
            idx = combo.findText(current)
            if idx < 0:
                for candidate in preferred:
                    idx = combo.findText(candidate)
                    if idx >= 0:
                        break
            combo.setCurrentIndex(max(idx, 0))
            combo.blockSignals(False)

    # MixedLM
    def _on_fit(self) -> None:
        """Fit the selected model on the working frame, then show its report and plot."""
        kind = self._analysis_kind()
        try:
            if self._working_df is None:
                raise ValueError("Reload the data before fitting.")
            if kind == ANALYSIS_NONLINEAR:
                result, model_df, meta, outcome, groups = self._fit_nonlinear()
            else:
                result, model_df, meta, outcome, groups = self._fit_formula_model(kind)
        except Exception as exc:
            QMessageBox.critical(self, "Fit failed", str(exc))
            notify(f"Statmodels fit failed: {exc}", error=True)
            return

        self._last_result = result
        self._last_model_df = model_df
        self._last_fit_meta = meta
        self._last_outcome = outcome
        self._mediation_bundle = None

        info = model_info_dict(
            result, outcome_name=outcome or self._primary_column(), group_name=groups, meta=meta
        )
        if kind == ANALYSIS_LMROB:
            # The weights need the fitted frame to name each row's subject and territory, which the
            # info builder never sees: it only gets the fit.
            try:
                info["robust_weights"] = lmrob_weights_frame(result, model_df)
            except Exception as exc:
                log.debug("Could not read the robustness weights: %s", exc, exc_info=True)
        note = dropped_rows_note(meta)
        raw = render_mixedlm_info(info)
        self._report.set_mixedlm(info, raw_text=f"{note}\n\n{raw}" if note else raw, note=note)

        label = dict(ANALYSIS_ITEMS).get(kind, kind)
        detail = ""
        if kind == ANALYSIS_MIXEDLM:
            detail = f"  |  groups={groups}  |  re={self._re_formula.text().strip()!r}"
        elif kind == ANALYSIS_GLM:
            detail = f"  |  {meta.get('family_label')} / {meta.get('link_label')} link"
        if kind in (ANALYSIS_OLS, ANALYSIS_GLM):
            if meta.get("robust") == "cluster":
                detail += f"  |  SE clustered by {meta.get('cluster')}"
            elif meta.get("robust"):
                detail += f"  |  {meta['robust']} standard errors"
            if meta.get("standardized"):
                detail += "  |  standardized"
        elif kind == ANALYSIS_SEM:
            detail = f"  |  wide frame on {meta.get('value_column')}" + self._coverage_note()
            if meta.get("resolved_names"):
                detail += f"  |  resolved {meta['resolved_names']}"
        self._status.setText(
            f"Fitted {label}: n={meta.get('n_rows')}"
            + (f" (dropped {meta.get('n_rows_dropped')} incomplete)" if meta.get("n_rows_dropped") else "")
            + detail
            + f"  |  dataset={self._repo.root}"
        )
        self._sync_plot_levels(model_df, groups)
        # The contrast list is a property of *this* fit, without a refresh here a new model keeps
        # the previous one's interaction terms, or shows none because the previous one had none.
        self._sync_map_contrasts(self._map_display())
        self._on_plot()
        notify(f"{label} fit complete.")

    def _run_in_thread(self, fn: Any, label: str) -> Any:
        """Run *fn* on a worker thread while the window keeps repainting (a long sampler must not
        freeze it); returns its value or raises its error. Fitting is disabled meanwhile."""
        import threading

        from qtpy.QtCore import QEventLoop, QTimer

        box: dict[str, Any] = {}

        def work() -> None:
            try:
                box["value"] = fn()
            except BaseException as exc:  # noqa: BLE001 (re-raised on the GUI thread)
                box["error"] = exc

        thread = threading.Thread(target=work, name="nvitk-statmodels-fit", daemon=True)
        loop = QEventLoop()
        timer = QTimer()
        timer.setInterval(50)
        timer.timeout.connect(lambda: loop.quit() if not thread.is_alive() else None)
        self._btn_fit.setEnabled(False)
        try:
            self.statusBar().showMessage(label)
        except Exception:  # noqa: BLE001
            pass
        thread.start()
        timer.start()
        if thread.is_alive():
            loop.exec() if hasattr(loop, "exec") else loop.exec_()
        timer.stop()
        thread.join()
        self._btn_fit.setEnabled(True)
        try:
            self.statusBar().clearMessage()
        except Exception:  # noqa: BLE001
            pass
        if "error" in box:
            raise box["error"]
        return box["value"]

    def _fit_formula_model(self, kind: str):
        """Fit MixedLM / OLS / GLM from the shared formulation panel."""
        formula = self._formula.toPlainText().strip()
        groups = self._groups.text().strip() or "group_key"

        # A path model's left-hand sides are vessels, not the outcome column, so the usual
        # LHS-to-measurement resolution would rename the very column the model reads.
        if kind == ANALYSIS_SEM:
            wide = self._working_df
            if wide is None or wide.empty:
                raise ValueError("Load the data before fitting a path model.")
            # Published labels come in several spellings for one artery; map them onto the
            # columns the reshape produced so a hand-typed model still fits.
            syntax, renames = resolve_network_syntax(formula, wide.columns)
            spec = SemSpec(
                syntax=syntax,
                backend=str(self._sem_backend.currentData() or ""),
                estimator=str(self._sem_estimator.currentData() or "ML"),
                listwise=str(self._sem_missing.currentData() or "listwise") == "listwise",
                group=str(self._sem_group.currentData() or ""),
                standardize=self._sem_standardize.isChecked(),
            )
            # A *long* frame is only a problem for a model whose terms are vessels: those need one
            # column each, and a long frame has one row each. A CFA over subject-level indicators is
            # perfectly fittable on whatever grain the frame happens to be, so the refusal is
            # conditioned on the syntax rather than applied to every SEM.
            long_frame = "territory" in wide.columns or (
                "group_key" in wide.columns and wide["group_key"].nunique() > 1
            )
            missing = [v for v in spec.observed() if v not in wide.columns]
            if long_frame and missing:
                raise ValueError(
                    f"A path model needs one column per vessel, and this frame is long (one row "
                    f"per subject × region) — {', '.join(missing[:6])} "
                    f"{'is' if len(missing) == 1 else 'are'} not a column. Press 'Reshape → wide' "
                    f"on the analysis dataframe, or load the measurements on the subject grain."
                )
            result, model_df, meta = fit_sem(data=wide, spec=spec)
            if renames:
                meta["resolved_names"] = ", ".join(f"{k}→{v}" for k, v in sorted(renames.items()))
            meta["value_column"] = wide.attrs.get("value_column", "")
            return result, model_df, meta, meta["value_column"], groups

        df, outcome = resolve_outcome_column(
            self._working_df.copy(), formula, self._measurements.columns()
        )
        if kind == ANALYSIS_MRF:
            result, model_df, meta = fit_mrf(
                data=df,
                formula=formula if "s(" in formula else "",
                outcome=outcome or formula.split("~")[0].strip(),
                region_column=groups,
                covariates=[
                    c for c in _formula_columns(df.columns, formula.split("~", 1)[-1])
                    if c != groups
                ],
                family=str(self._mrf_family.currentData() or "gaussian"),
                method=str(self._mrf_method.currentData() or "REML"),
            )
            return result, model_df, meta, outcome, meta["region_column"]
        if kind == ANALYSIS_MMRM:
            # The covariance term comes from the formula; only the arguments that are not part of it
            # are passed separately.
            result, model_df, meta = fit_mmrm(
                data=df,
                formula=formula,
                method=str(self._mmrm_method.currentData() or "Satterthwaite"),
                reml=self._lme4_reml.isChecked(),
            )
            # The repeated dimension is what the plot splits by.
            return result, model_df, meta, outcome, meta["visit"]
        if kind == ANALYSIS_BAYES:
            from nvitk.stats.bayes_hier import fit_bayes_hier

            settings = dict(chains=int(self._bayes_chains.value()), draws=int(self._bayes_draws.value()),
                            warmup=int(self._bayes_warmup.value()), prior_scale=float(self._bayes_prior.value()),
                            seed=int(self._bayes_seed.value()))
            result, model_df, meta = self._run_in_thread(
                lambda: fit_bayes_hier(df, formula, **settings),
                f"Sampling the posterior ({settings['chains']} chains × {settings['warmup'] + settings['draws']} iterations)…",
            )
            factors = meta.get("grouping_factors") or []
            return result, model_df, meta, outcome, (factors[0] if factors else groups)
        if kind == ANALYSIS_LME4:
            result, model_df, meta = fit_lme4(
                data=df,
                formula=formula,
                family=str(self._lme4_family.currentData() or "gaussian"),
                reml=self._lme4_reml.isChecked(),
            )
            # lme4 names its grouping factors in the formula; use the first for the plot's groups.
            factors = meta.get("grouping_factors") or []
            return result, model_df, meta, outcome, (factors[0] if factors else groups)
        if kind == ANALYSIS_LMROB:
            result, model_df, meta = fit_lmrob(
                data=df,
                formula=formula,
                method=str(self._lmrob_method.currentData() or "MM"),
                psi=str(self._lmrob_psi.currentData() or "bisquare"),
                setting=str(self._lmrob_setting.currentData() or ""),
            )
        elif kind == ANALYSIS_OLS:
            result, model_df, meta = fit_ols(
                data=df, formula=formula, robust=self._robust.currentData() or None,
                cluster=self._cluster_col.currentText() or None,
                standardize=self._standardize.isChecked(),
            )
        elif kind == ANALYSIS_GLM:
            result, model_df, meta = fit_glm(
                data=df,
                formula=formula,
                family=str(self._glm_family.currentData() or "gaussian"),
                link=str(self._glm_link.currentData() or "") or None,
                robust=self._robust.currentData() or None,
                cluster=self._cluster_col.currentText() or None,
                standardize=self._standardize.isChecked(),
            )
        else:
            result, model_df, meta = fit_or_load_mixedlm(
                data=df,
                formula=formula,
                groups=groups,
                re_formula=self._re_formula.text().strip() or "0",
                vc_formula=parse_vc_formula(self._vc_formula.text()),
                overwrite=True,
                dropna_columns=None,
            )
        # OLS and GLM have no grouping of their own, but the plot still splits by ``groups`` when the
        # formula contains that factor, so it is returned for every engine.
        return result, model_df, meta, outcome, groups

    def _fit_nonlinear(self):
        """Fit the selected parametric curve of y against x."""
        p0_text = self._nl_p0.text().strip()
        p0 = None
        if p0_text:
            try:
                p0 = [float(t) for t in p0_text.replace(";", ",").split(",") if t.strip()]
            except ValueError as exc:
                raise ValueError(f"Start values must be numbers: {exc}") from exc
        result, model_df, meta = fit_nonlinear(
            data=self._working_df,
            x=self._nl_x.currentText(),
            y=self._nl_y.currentText(),
            model=str(self._nl_model.currentData() or "exp_decay"),
            p0=p0,
        )
        return result, model_df, meta, result["y"], ""

    def _on_plot_group_changed(self) -> None:
        """
        Rebuild the Groups checklist for the newly chosen colour-by column, then redraw.

        Without the rebuild the checklist keeps the previous column's levels, and since the plot
        paths filter by what is ticked there, switching to a column whose levels share no names
        with the old one silently selects nothing: an empty figure, or "No groups selected".
        """
        frame = self._last_model_df if self._last_model_df is not None else self._working_df
        column = self._plot_group_column()
        if frame is not None and column:
            # Every level of the new column starts ticked: a level list the user has never seen
            # cannot carry their intent, and showing all of it is the safer default.
            self._pending_plot_groups = None
            self._sync_plot_levels(frame, column)
            self._plot.set_checked_levels(None)
        self._on_plot()

    def _sync_plot_levels(self, df: pd.DataFrame, column: str) -> None:
        """Rebuild the plot's group checklist from *column*'s levels in *df*."""
        if column in df.columns:
            levels = sorted(str(v) for v in df[column].dropna().unique())
        else:
            levels = []
        self._plot.set_levels(column, levels)
        # A restored config named its groups before any fit told us what the levels are. An *empty*
        # list is not a selection of nothing: it is a config saved before its checklist had been
        # built, and honouring it literally leaves every level unticked, which the engines report
        # as "No groups selected" on a model that was just loaded successfully.
        if self._pending_plot_groups:
            self._plot.set_checked_levels(self._pending_plot_groups)
        self._pending_plot_groups = None

    def _covariate_reference_values(
        self, df: pd.DataFrame, formula: str, exclude: set[str]
    ) -> dict[str, Any]:
        """
        Reference value for every formula term the EMM grid does not already vary.

        The grid patsy evaluates only carries the x axis and the facet column. Any *other* term in
        the formula (a second measurement, a covariate, another categorical factor) is simply
        absent, and patsy raises ``NameError`` for it, which used to leave the plot showing raw
        points and no model curves at all.

        Numeric terms are pinned at their mean, categorical ones at their most frequent level. The
        marginal means are then read "at average age, for the modal group", which is the usual EMM
        convention.
        """
        from nvitk.stats import formula_columns

        refs: dict[str, Any] = {}
        for name in formula_columns(df.columns, formula):
            if name in exclude or name not in df.columns:
                continue
            series = df[name]
            if pd.api.types.is_numeric_dtype(series):
                values = pd.to_numeric(series, errors="coerce")
                if values.notna().any():
                    refs[name] = float(values.mean())
            else:
                modes = series.dropna().mode()
                if not modes.empty:
                    refs[name] = modes.iloc[0]
        return refs

    def _on_plot(self) -> None:
        """Redraw the current analysis's plot with the active display options."""
        kind = self._analysis_kind()
        if kind == ANALYSIS_MEDIATION:
            self._plot_mediation()
            return
        if kind == ANALYSIS_ASSOC_PANEL:
            self._plot_panel()
            return
        # Ahead of the fit guard: this display reads a results folder, not the fit, and gating it
        # on a fitted model would make a finished analysis unviewable until an unrelated one had
        # been run in the pane above.
        if self._map_display() == _DISPLAY_VOXELWISE:
            self._plot_voxelwise()
            return
        if self._last_result is None or self._last_model_df is None:
            return
        # Before the per-engine branches: the anatomical maps read the fitted parameter table, which
        # every engine produces, so an engine's own plotter must not shadow them.
        display = self._map_display()
        if display == "vascular":
            self._plot_vascular()
            return
        if display == "brain":
            self._plot_brain()
            return
        from nvitk.stats.forest import FOREST_KINDS

        figure_key = str(self._mediation_plot.currentData() or "")
        if figure_key in FOREST_KINDS:
            self._plot_forest(figure_key)
            return
        if kind == ANALYSIS_BAYES:
            self._plot_bayes(figure_key)
            return
        if kind == ANALYSIS_NONLINEAR:
            self._plot_nonlinear()
            return
        if kind == ANALYSIS_LME4:
            self._plot_lme4()
            return
        if kind == ANALYSIS_MMRM:
            self._plot_mmrm()
            return
        if kind == ANALYSIS_LMROB:
            self._plot_lmrob()
            return
        if kind == ANALYSIS_SEM:
            self._plot_sem()
            return
        if kind == ANALYSIS_MRF:
            self._plot_mrf()
            return

        try:
            import matplotlib.pyplot as plt

            df = self._last_model_df
            y = self._last_outcome if (self._last_outcome and self._last_outcome in df.columns) else None
            if y is None:
                for candidate in [*self._measurements.columns(), "flow", "flow_mean", "pi", "mean_cbf"]:
                    if candidate in df.columns:
                        y = candidate
                        break
            x = self._plot_x.currentText().strip()
            if not x or x not in df.columns:
                for candidate in ("tacsctot_group", "age_c", "group_key"):
                    if candidate in df.columns:
                        x = candidate
                        break
            group = self._plot_group_column(self._groups.text().strip() or "group_key")
            if not x or y is None or y not in df.columns or group not in df.columns:
                raise ValueError(
                    f"Cannot plot: need x/y/group columns (have {list(df.columns)})"
                )

            selected = self._plot.checked_levels()
            all_levels = sorted(str(v) for v in df[group].dropna().unique())
            subset = bool(selected) and len(selected) < len(all_levels)
            if not selected:
                raise ValueError("No groups selected — tick at least one in the Groups list.")

            formula = self._formula.toPlainText().strip()
            # Only x and the outcome are excluded: the grouping column has to be pinned too, or the
            # continuous CI band cannot build its design matrix when the formula contains it. The
            # plotter drops any reference that collides with the axis or the facet it is varying.
            refs = self._covariate_reference_values(df, formula, exclude={x, y})

            display = str(self._plot_display.currentData() or "overview")
            display_note = ""
            dropped = (
                self._excluded_points(x, y, group)
                if self._show_filtered.isChecked() and self._show_filtered.isEnabled() else None
            )
            geometry_error = ""

            with plt.style.context("default"):
                if self._interactive_plot.isChecked():
                    geometry = statsmodels_geometry(
                        self._last_result, df, x=x, y=y, group=group,
                        mode=str(self._plot_mode.currentData() or "auto"),
                        group_order=selected, covariate_refs=refs,
                        errorbar=self._show_ci.isChecked(),
                    )
                    if not self._include_points.isChecked():
                        geometry.points = None
                    elif dropped is not None:
                        # Append them so one mask can mark which of the plotted rows were filtered.
                        geometry.points = pd.concat(
                            [geometry.points, dropped.loc[:, geometry.points.columns]],
                            ignore_index=True,
                        )
                    excluded = (
                        np.r_[np.zeros(len(df), bool), np.ones(len(dropped), bool)]
                        if dropped is not None and self._include_points.isChecked() else None
                    )
                    render_kwargs = dict(
                        x=x, y=y, group=group, hover_columns=self._hover_columns(df),
                        excluded_mask=excluded,
                        show_excluded=True,
                        errorbar=self._show_ci.isChecked(),
                        title=f"{y} ~ {x} | {group}", x_label=x, y_label=y,
                    )
                    try:
                        fig = render(geometry, display=display, **render_kwargs)
                    except ValueError as exc:
                        if display != "grouped":
                            raise
                        display_note = f"\u26a0 Grouped display unavailable \u2014 {exc}"
                        fig = render(geometry, display="overview", **render_kwargs)
                    geometry_error = geometry.error
                else:
                    plot_kwargs = dict(
                        result=self._last_result, df_fit=df, x=x, y=y, group=group,
                        mode=str(self._plot_mode.currentData() or "auto"),
                        include_points=self._include_points.isChecked(),
                        errorbar=self._show_ci.isChecked(),
                        group_order=selected, restrict_to_orders=subset,
                        covariate_refs=refs, excluded_points=dropped,
                        title=f"MixedLM: {y} ~ {x} | {group}",
                    )
                    try:
                        fig = plot_mixedlm_params(display=display, **plot_kwargs)
                    except ValueError as exc:
                        if display != "grouped":
                            raise
                        display_note = f"\u26a0 Grouped display unavailable \u2014 {exc}"
                        fig = plot_mixedlm_params(display="overview", **plot_kwargs)
                    geometry_error = getattr(fig, "emm_error", "") or getattr(fig, "ci_error", "")
            if fig is None:
                fig = plt.gcf()
            # Before the canvas is drawn: brackets change the y limit, and annotating a shown
            # figure would need a second render to appear.
            signif_note = self._annotate_significance(
                fig,
                covariate_refs=refs,
                **self._significance_factor(
                    df, x, group, str(self._plot_mode.currentData() or "auto")
                ),
            )
            self._plot.show_figure(fig)

            notes = []
            if display_note:
                notes.append(display_note)
            elif display == "grouped":
                notes.append(self._panel_note(fig))
            if subset:
                notes.append(f"Showing {len(selected)} of {len(all_levels)} {group} levels.")
            if dropped is not None:
                notes.append(f"{len(dropped)} filtered observation(s) shown in grey.")
            if geometry_error:
                notes.append(f"\u26a0 {geometry_error}")
            if signif_note:
                notes.append(signif_note)
            self._plot.set_status("  ".join(notes))
        except Exception as exc:
            log.debug("Plot failed: %s", exc)
            self._plot.show_error(f"Plot unavailable: {exc}")

    def _annotate_significance(
        self,
        fig: Any,
        *,
        factor: str,
        levels: Sequence[str] | None = None,
        covariate_refs: Mapping[str, Any] | None = None,
        by: str = "",
        by_levels: Sequence[str] | None = None,
    ) -> str:
        """
        Put pairwise significance on every panel of *fig*, and describe what went on it.

        Returns ``""`` when the toggle is off, so a caller can append this to its status note
        unconditionally. A failure is reported rather than raised: a model whose contrasts cannot
        be computed should still show its plot, with a line saying why the brackets are missing.

        Brackets when the levels are on a categorical axis, a corner listing when they are not:
        a continuous plot has ticks that mean x values, and a bracket across them would claim a
        range of x it does not mean.

        ``by`` compares *factor*'s levels within each level of the colouring column instead of
        averaging over it, and paints each series' brackets in that series' colour. That is the
        right question whenever the two interact: a plot of ``plaque * territory`` draws one
        territory per line, and what a bracket over a line can claim is the plaque effect *in
        that territory*, not one averaged across all of them.
        """
        if not self._show_signif.isChecked():
            return ""
        if self._last_result is None or self._last_model_df is None or not factor:
            return ""

        mode = str(self._signif_mode.currentData() or PAIRWISE_ALL)
        basis = str(self._signif_basis.currentData() or PAIRWISE_WITHIN)
        adjust = str(self._signif_adjust.currentData() or PAIRWISE_HOLM)
        try:
            contrasts = pairwise_contrasts(
                self._last_result,
                self._last_model_df,
                factor=factor,
                levels=levels,
                covariate_refs=covariate_refs,
                by=by,
                by_levels=by_levels,
                basis=basis,
                adjust=adjust,
            )
        except Exception as exc:
            log.debug("Pairwise contrasts failed for %r", factor, exc_info=True)
            return f"\u26a0 Significance unavailable \u2014 {exc}"

        if hasattr(fig, "add_shape"):
            # Plotly. Its categorical axis is positioned by category index, so the same layout
            # serves it; the order has to be supplied because there are no tick labels to read.
            order = [
                str(v) for v in pd.unique(self._last_model_df[factor].dropna().astype(str))
            ]
            if levels:
                order = [level for level in order if str(level) in {str(v) for v in levels}]
            drawn, _ = annotate_significance_plotly(fig, contrasts, order, mode=mode)
        else:
            # ``linked_axes`` is every panel of a grouped display; a single-axes figure has one.
            axes = list(getattr(fig, "linked_axes", None) or getattr(fig, "axes", []) or [])
            drawn = 0
            for ax in axes:
                added, _ = annotate_significance_axes(ax, contrasts, mode=mode)
                drawn += added
            if not drawn and axes:
                # No level pair sits on a categorical axis: list them rather than draw nothing.
                drawn, _ = annotate_significance_corner(axes[0], contrasts, mode=mode)

        # Counted against everything the mode asked for, not per panel: a comparison whose two
        # levels landed in different panels of a grouped display has nowhere to be drawn, and
        # saying so is the difference between a capped figure and a misleading one.
        wanted = len(eligible_contrasts(contrasts, mode))
        note = contrast_note(drawn, max(0, wanted - drawn), mode)
        if drawn and adjust == PAIRWISE_RAW:
            # Said plainly, because an uncorrected figure and a corrected one look identical.
            note = note.replace("Holm-adjusted", "uncorrected (raw p, as the coefficient table)")
        # The colouring column had no fixed effect to split the comparison by: a random-effects
        # grouping factor, or not in the formula. The brackets that did get drawn are
        # correct; what they are not is per-series, and the reader has to be told which.
        if basis in PAIRWISE_INTERACTION_BASES and drawn:
            baseline = str(contrasts.attrs.get("reference") or "")
            scope = (
                "one per coefficient-table row"
                if basis == PAIRWISE_INTERACTION else "every level pair, beyond the table's rows"
            )
            note += (
                f"  Interaction contrasts against {baseline or 'the reference series'} "
                f"({scope}), which therefore carries none of its own."
            )
        skipped = str(contrasts.attrs.get("dropped_by") or "")
        if skipped and drawn:
            note += (
                f"  Pooled across {skipped}: it has no fixed-effect term in this model, so there "
                "is no per-series comparison to make."
            )
        return note

    def _significance_factor(
        self, df: pd.DataFrame, x: str, group: str, mode: str
    ) -> dict[str, Any]:
        """
        What the brackets should compare on this plot, as kwargs for :meth:`_annotate_significance`.

        The categorical axis when there is one: that is what a bracket can span. The colouring
        column then becomes ``by``, because each of its levels is a separate curve and a bracket
        drawn over one of them is claiming the effect *within* it. Averaging over the series
        instead would put one set of brackets over three curves that disagree.

        With no categorical axis there is nothing to span, so the colouring column's own levels
        are compared and listed in a corner instead.
        """
        categorical = mode == "categorical" or (
            mode == "auto" and x in df.columns and not pd.api.types.is_numeric_dtype(df[x])
        )
        selected = self._plot.checked_levels() or None
        if categorical and x in df.columns:
            separate = bool(group) and group in df.columns and group != x
            return {
                "factor": x,
                "levels": None,
                "by": group if separate else "",
                "by_levels": selected if separate else None,
            }
        if group and group in df.columns:
            return {"factor": group, "levels": selected, "by": "", "by_levels": None}
        return {"factor": "", "levels": None, "by": "", "by_levels": None}

    def _mmrm_plot_mode(self, visit: str) -> str:
        """
        Resolve the plot-mode picker to ``"continuous"`` or ``"categorical"`` for an MMRM figure.

        MMRM is the one engine whose default figure is a marginal-means table rather than a curve,
        so ``auto`` has to look at the x column the way the other engines do: a numeric x that is
        not the repeated factor itself is a curve, everything else is a set of levels. An explicit
        pick wins, except that a non-numeric x cannot be drawn as a curve at all.
        """
        wanted = str(self._plot_mode.currentData() or "auto")
        if wanted == "categorical":
            return "categorical"

        df = self._last_model_df
        x = self._plot_x.currentText().strip()
        if df is None or not x or x not in df.columns:
            return "categorical"
        # The repeated factor is the axis least-squares means are *for*; a curve along it would
        # interpolate between visits that have no in-between.
        if visit and x == visit:
            return "categorical"
        # Both "auto" and an explicit "continuous" land here: a curve needs a real number line, so
        # a categorical or string x falls back to marginal means either way.
        numeric = pd.api.types.is_numeric_dtype(df[x]) and not isinstance(
            df[x].dtype, pd.CategoricalDtype
        )
        return "continuous" if numeric else "categorical"

    def _plot_mmrm(self) -> None:
        """
        Least-squares means by the repeated dimension, or the estimated correlation matrix.

        The correlation heatmap is the one worth looking at for an unstructured fit: it shows
        whether the equal-correlation assumption a random-intercept model makes is anywhere near
        the truth.
        """
        try:
            import matplotlib.pyplot as plt

            meta = self._last_fit_meta or {}
            visit = meta.get("visit", "")
            kind = str(self._mediation_plot.currentData() or "emmeans")

            # The Groups checklist filters both figures: which levels appear on the axis, and which
            # rows/columns of the correlation matrix are shown.
            selected = self._plot.checked_levels()
            all_levels = list(self._plot._group_boxes)
            subset = bool(selected) and len(selected) < len(all_levels)
            if not selected and all_levels:
                raise ValueError("No groups selected — tick at least one in the Groups list.")

            display = str(self._plot_display.currentData() or "overview")
            # What the significance brackets span, set by whichever branch draws. The correlation
            # heatmap leaves it empty: a matrix has no categorical axis of levels to compare.
            signif_x = ""
            with plt.style.context("default"):
                if kind == "correlation":
                    # A correlation matrix is one object, not a family of curves; there is nothing
                    # to split into panels.
                    correlation = mmrm_correlation_matrix(self._last_result)
                    if selected:
                        keep = [str(v) for v in selected if str(v) in correlation.index]
                        if keep:
                            correlation = correlation.loc[keep, keep]
                    title = (
                        f"MMRM {meta.get('structure_label', '')}: correlation between "
                        f"{visit} levels"
                    )
                    fig = (
                        matrix_plot(correlation, title=title, value_label="correlation")
                        if self._interactive_plot.isChecked()
                        else plot_mmrm_correlation(
                            self._last_result, levels=selected or None, title=title
                        )
                    )
                    note = ""
                elif self._mmrm_plot_mode(visit) == "continuous":
                    # A continuous x has no least-squares means worth the name: emmeans holds every
                    # other predictor at one point, so it answers with a single estimate at the
                    # covariate's own mean; one dot per level stacked in a column, which is the
                    # figure this branch exists to avoid. Predict the curve instead, exactly as the
                    # lme4 and lmrob engines do.
                    df = self._last_model_df
                    x = self._plot_x.currentText().strip()
                    if not x or df is None or x not in df.columns:
                        raise ValueError("Choose a plot x column that is in the analysis frame.")
                    y = self._last_outcome or self._primary_column()
                    # The repeated factor is the natural default, but a synthetic territory added
                    # by a region combination is exactly the case where it is not what you want.
                    group_col = self._plot_group_column(visit)
                    if group_col not in df.columns:
                        group_col = ""
                    fixed_formula = meta.get("fixed_formula", "")
                    title = f"MMRM: {y} ~ {x}" + (f" | {group_col}" if group_col else "")
                    note = (
                        f"Marginal fixed-effects curves, {meta.get('structure_label', '')} "
                        "covariance. Switch the plot mode to categorical for least-squares means."
                    )
                    dropped = (
                        self._excluded_points(x, y, group_col)
                        if self._show_filtered.isChecked() and self._show_filtered.isEnabled()
                        else None
                    )

                    if self._interactive_plot.isChecked():
                        from nvitk.stats.r_mmrm import _mmrm_band, mmrm_predict

                        geometry = r_model_geometry(
                            self._last_result, df, x=x, y=y, group=group_col,
                            mode="continuous", group_order=selected or None,
                            predict_fn=mmrm_predict, band_fn=_mmrm_band,
                            fixed_formula=fixed_formula,
                            errorbar=self._show_ci.isChecked(),
                        )
                        if not self._include_points.isChecked():
                            geometry.points = None
                        elif dropped is not None:
                            geometry.points = pd.concat(
                                [geometry.points, dropped.loc[:, geometry.points.columns]],
                                ignore_index=True,
                            )
                        excluded = (
                            np.r_[np.zeros(len(df), bool), np.ones(len(dropped), bool)]
                            if dropped is not None and self._include_points.isChecked() else None
                        )
                        render_kwargs = dict(
                            x=x, y=y, group=group_col, hover_columns=self._hover_columns(df),
                            excluded_mask=excluded, show_excluded=True,
                            errorbar=self._show_ci.isChecked(),
                            title=title, x_label=x, y_label=y,
                        )
                        draw = lambda mode: render(geometry, display=mode, **render_kwargs)
                    else:
                        plot_kwargs = dict(
                            fit=self._last_result, df_fit=df, x=x, y=y, group=group_col,
                            mode="continuous",
                            include_points=self._include_points.isChecked(),
                            errorbar=self._show_ci.isChecked(),
                            fixed_formula=fixed_formula,
                            group_order=selected or None, restrict_to_orders=subset,
                            title=title,
                        )
                        geometry = None
                        draw = lambda mode: plot_mmrm_params(display=mode, **plot_kwargs)

                    try:
                        fig = draw(display)
                    except ValueError as exc:
                        if display != "grouped":
                            raise
                        note = f"\u26a0 Grouped display unavailable \u2014 {exc}"
                        fig = draw("overview")
                    else:
                        if display == "grouped":
                            note += f"  {self._panel_note(fig)}"
                    band_error = (
                        geometry.error if geometry is not None else getattr(fig, "ci_error", "")
                    )
                    if band_error:
                        note += f"  \u26a0 {band_error}"
                    if dropped is not None:
                        note += f"  {len(dropped)} filtered observation(s) shown in grey."
                else:
                    x = self._plot_x.currentText().strip() or visit
                    hue = visit if x != visit else None
                    signif_x = x
                    specs = f"~ {x}" + (f" | {hue}" if hue else "")
                    frame = mmrm_emmeans(self._last_result, specs)
                    # Marginal means are estimated over every level; hiding one only removes it from
                    # the display, exactly as for the other engines.
                    if selected and visit in frame.columns:
                        frame = frame.loc[frame[visit].astype(str).isin(set(selected))]
                    note = f"Least-squares means from emmeans, at {meta.get('method')} df."
                    title = f"MMRM least-squares means: {self._last_outcome or ''} by {x}"
                    y_label = self._last_outcome or "Estimated marginal mean"

                    if self._interactive_plot.isChecked():
                        geometry = mmrm_geometry(frame, x=x, hue=hue or "")
                        kwargs = dict(
                            x=x, y=self._last_outcome or "estimate", group=hue or x,
                            errorbar=self._show_ci.isChecked(),
                            title=title, y_label=y_label,
                        )
                    else:
                        kwargs = dict(
                            x=x, hue=hue, errorbar=self._show_ci.isChecked(),
                            title=title, y_label=y_label,
                        )

                    def draw(display_mode: str):
                        """One MMRM figure on whichever backend is selected."""
                        if self._interactive_plot.isChecked():
                            return render(geometry, display=display_mode, **kwargs)
                        return plot_mmrm_emmeans(frame, display=display_mode, **kwargs)

                    try:
                        fig = draw(display)
                    except ValueError as exc:
                        if display != "grouped":
                            raise
                        note = f"\u26a0 Grouped display unavailable \u2014 {exc}"
                        fig = draw("overview")
                    else:
                        if display == "grouped":
                            note += f"  {self._panel_note(fig)}"
            # Not the visit: the visit is what the *series* are, and the categorical axis is
            # whatever was put on x; the plaque grouping in a `plaque * territory` fit. Brackets
            # span the axis and are computed within each series, so each territory's line carries
            # its own plaque comparisons. When x *is* the visit there is no second factor and
            # this collapses to plain visit-versus-visit.
            signif_kwargs = (
                {"factor": visit, "levels": selected or None, "by": "", "by_levels": None}
                if not signif_x or signif_x == visit
                else {
                    "factor": signif_x, "levels": None,
                    "by": visit, "by_levels": selected or None,
                }
            )
            signif_note = self._annotate_significance(fig, **signif_kwargs)
            self._plot.show_figure(fig)
            if subset:
                note = (note + "  " if note else "") + (
                    f"Showing {len(selected)} of {len(all_levels)} {visit} levels."
                )
            if signif_note:
                note = (note + "  " if note else "") + signif_note
            self._plot.set_status(note)
        except Exception as exc:
            log.debug("MMRM plot failed: %s", exc)
            self._plot.show_error(f"Plot unavailable: {exc}")

    def _plot_lme4(self) -> None:
        """Population and per-group curves predicted through pymer4."""
        try:
            import matplotlib.pyplot as plt

            df = self._last_model_df
            factors = (self._last_fit_meta or {}).get("grouping_factors") or []
            group_col = self._plot_group_column(factors[0] if factors else "")
            y = self._last_outcome or self._primary_column()
            x = self._plot_x.currentText().strip()
            if not x or x not in df.columns:
                x = next((c for c in ("age_c", "tacsctot_group") if c in df.columns), "")
            if not x:
                raise ValueError("Choose a plot x column.")

            selected = self._plot.checked_levels()
            all_levels = (
                sorted(str(v) for v in df[group_col].dropna().unique()) if group_col in df.columns else []
            )
            subset = bool(selected) and len(selected) < len(all_levels)
            display = str(self._plot_display.currentData() or "overview")
            display_note = ""
            fixed_formula = (self._last_fit_meta or {}).get("fixed_formula", "")
            dropped = (
                self._excluded_points(x, y, group_col)
                if self._show_filtered.isChecked() and self._show_filtered.isEnabled() else None
            )

            with plt.style.context("default"):
                if self._interactive_plot.isChecked():
                    from nvitk.stats.r_mixedlm import _emmeans_band, lme4_predict

                    geometry = r_model_geometry(
                        self._last_result, df, x=x, y=y, group=group_col,
                        mode=str(self._plot_mode.currentData() or "auto"),
                        group_order=selected or None,
                        predict_fn=lme4_predict, band_fn=_emmeans_band,
                        fixed_formula=fixed_formula,
                        errorbar=self._show_ci.isChecked(),
                    )
                    if not self._include_points.isChecked():
                        geometry.points = None
                    elif dropped is not None:
                        geometry.points = pd.concat(
                            [geometry.points, dropped.loc[:, geometry.points.columns]],
                            ignore_index=True,
                        )
                    excluded = (
                        np.r_[np.zeros(len(df), bool), np.ones(len(dropped), bool)]
                        if dropped is not None and self._include_points.isChecked() else None
                    )
                    render_kwargs = dict(
                        x=x, y=y, group=group_col, hover_columns=self._hover_columns(df),
                        excluded_mask=excluded, show_excluded=True,
                        errorbar=self._show_ci.isChecked(),
                        title=f"lme4: {y} ~ {x} | {group_col}", x_label=x, y_label=y,
                    )
                    try:
                        fig = render(geometry, display=display, **render_kwargs)
                    except ValueError as exc:
                        if display != "grouped":
                            raise
                        display_note = f"\u26a0 Grouped display unavailable \u2014 {exc}"
                        fig = render(geometry, display="overview", **render_kwargs)
                    ci_error = geometry.error
                else:
                    kwargs = dict(
                        model=self._last_result, df_fit=df, x=x, y=y, group=group_col,
                        mode=str(self._plot_mode.currentData() or "auto"),
                        include_points=self._include_points.isChecked(),
                        errorbar=self._show_ci.isChecked(),
                        # Whether the grouping factor has per-level marginal means depends on it
                        # being in the fixed part, which only the formula knows.
                        fixed_formula=fixed_formula,
                        group_order=selected or None, restrict_to_orders=subset,
                        excluded_points=dropped,
                        title=f"lme4: {y} ~ {x} | {group_col}",
                    )
                    try:
                        fig = plot_lme4_params(display=display, **kwargs)
                    except ValueError as exc:
                        if display != "grouped":
                            raise
                        display_note = f"\u26a0 Grouped display unavailable \u2014 {exc}"
                        fig = plot_lme4_params(display="overview", **kwargs)
                    ci_error = getattr(fig, "ci_error", "")
            signif_note = self._annotate_significance(
                fig,
                **self._significance_factor(
                    df, x, group_col, str(self._plot_mode.currentData() or "auto")
                ),
            )
            self._plot.show_figure(fig)
            notes = []
            if display_note:
                notes.append(display_note)
            elif display == "grouped":
                notes.append(self._panel_note(fig))
            if subset:
                notes.append(f"Showing {len(selected)} of {len(all_levels)} {group_col} levels.")
            if dropped is not None:
                notes.append(f"{len(dropped)} filtered observation(s) shown in grey.")
            # Coloured lines that coincide are not a drawing problem: this colour-by column has no
            # term in the fit. Say so, or the legend reads as one curve per level regardless.
            group_error = getattr(fig, "group_error", "")
            if group_error:
                notes.append(f"⚠ {group_error}")
            if self._show_ci.isChecked() and ci_error:
                notes.append(f"⚠ {ci_error}")
            if signif_note:
                notes.append(signif_note)
            self._plot.set_status("  ".join(notes))
        except Exception as exc:
            log.debug("lme4 plot failed: %s", exc)
            self._plot.show_error(f"Plot unavailable: {exc}")

    def _plot_lmrob(self) -> None:
        """
        Robust fit curves, or the robustness weights.

        The weights figure is the one specific to this engine: it shows which observations the
        estimator discounted, which is a QC shortlist rather than a result.
        """
        try:
            import matplotlib.pyplot as plt

            df = self._last_model_df
            group = self._groups.text().strip() or "group_key"
            kind = str(self._mediation_plot.currentData() or "fit")

            if kind == "weights":
                weights = lmrob_weights_frame(self._last_result, df)
                label = next(
                    (c for c in ("territory", "group_key", "subject_uid") if c in weights.columns), ""
                )
                with plt.style.context("default"):
                    fig = plot_lmrob_weights(
                        weights,
                        label_column=label,
                        title=f"Robustness weights — {self._last_outcome or ''}",
                    )
                self._plot.show_figure(fig)
                rejected = int(weights["rejected"].sum())
                self._plot.set_status(
                    f"{int((weights['weight'] < 0.5).sum())} of {len(weights)} observations carry a "
                    f"weight below 0.5 ({rejected} rejected outright). Low-weight rows are "
                    f"candidates for QC, not findings."
                )
                return

            group = self._plot_group_column(group)
            y = self._last_outcome or self._primary_column()
            x = self._plot_x.currentText().strip()
            if not x or x not in df.columns:
                x = next((c for c in ("age_c", "tacsctot_group") if c in df.columns), "")
            if not x:
                raise ValueError("Choose a plot x column.")

            selected = self._plot.checked_levels()
            all_levels = (
                sorted(str(v) for v in df[group].dropna().unique()) if group in df.columns else []
            )
            subset = bool(selected) and len(selected) < len(all_levels)
            display = str(self._plot_display.currentData() or "overview")
            display_note = ""
            kwargs = dict(
                fit=self._last_result,
                df_fit=df,
                x=x,
                y=y,
                group=group if group in df.columns else "",
                mode=str(self._plot_mode.currentData() or "auto"),
                include_points=self._include_points.isChecked(),
                errorbar=self._show_ci.isChecked(),
                fixed_formula=(self._last_fit_meta or {}).get("formula", ""),
                group_order=selected or None,
                restrict_to_orders=subset,
                title=f"lmrob: {y} ~ {x}",
            )
            with plt.style.context("default"):
                if self._interactive_plot.isChecked():
                    from nvitk.stats.r_robust import _lmrob_band, lmrob_predict

                    geometry = r_model_geometry(
                        self._last_result, df, x=x, y=y,
                        group=group if group in df.columns else "",
                        mode=str(self._plot_mode.currentData() or "auto"),
                        group_order=selected or None,
                        predict_fn=lmrob_predict, band_fn=_lmrob_band,
                        fixed_formula=(self._last_fit_meta or {}).get("formula", ""),
                        errorbar=self._show_ci.isChecked(),
                    )
                    if not self._include_points.isChecked():
                        geometry.points = None
                    render_kwargs = dict(
                        x=x, y=y, group=group if group in df.columns else "",
                        hover_columns=self._hover_columns(df),
                        errorbar=self._show_ci.isChecked(),
                        title=f"lmrob: {y} ~ {x}", x_label=x, y_label=y,
                    )
                    draw = lambda mode: render(geometry, display=mode, **render_kwargs)
                else:
                    draw = lambda mode: plot_lmrob_params(display=mode, **kwargs)
                try:
                    fig = draw(display)
                except ValueError as exc:
                    if display != "grouped":
                        raise
                    display_note = f"\u26a0 Grouped display unavailable \u2014 {exc}"
                    fig = draw("overview")
            signif_note = self._annotate_significance(
                fig,
                **self._significance_factor(
                    df, x, group, str(self._plot_mode.currentData() or "auto")
                ),
            )
            self._plot.show_figure(fig)

            notes = []
            if display_note:
                notes.append(display_note)
            elif display == "grouped":
                notes.append(self._panel_note(fig))
            if subset:
                notes.append(f"Showing {len(selected)} of {len(all_levels)} {group} levels.")
            if self._show_ci.isChecked() and getattr(fig, "ci_error", ""):
                notes.append(f"⚠ {fig.ci_error}")
            if signif_note:
                notes.append(signif_note)
            self._plot.set_status("  ".join(notes))
        except Exception as exc:
            log.debug("lmrob plot failed: %s", exc)
            self._plot.show_error(f"Plot unavailable: {exc}")


    def _on_insert_network_syntax(self) -> None:
        """Write the vascular path model into the formula box, built from the vessels present."""
        df = self._working_df
        if df is None or df.empty:
            notify("Reload the data before building the network syntax.", error=True)
            return
        column = "territory" if "territory" in df.columns else "group_key"
        if column not in df.columns:
            notify("No territory column to build a network from.", error=True)
            return

        nodes = sorted({n for n in (canonical_node(v) for v in df[column].dropna().unique()) if n})
        covariates = [c for c in ("age_c", "sex") if c in df.columns]
        try:
            syntax = sem_model_syntax(nodes=nodes, covariates=covariates)
        except ValueError as exc:
            notify(str(exc), error=True)
            return
        self._formula.setPlainText(syntax)
        measurement = (self._measurements.columns() or ["the primary measurement"])[0]
        self._status.setText(
            f"Network syntax for {len(nodes)} vessel(s). Fitting pivots the frame to one row per "
            f"subject with {measurement} spread across the vessel columns."
        )

    def _sync_sem_groups(self) -> None:
        """
        Offer the frame's low-cardinality factors as a multi-group split.

        Continuous columns and identifiers are excluded: a multi-group fit estimates the *whole
        model* once per level, so grouping on ``subject_uid`` asks for one SEM per subject, each on
        a single row.
        """
        previous = str(self._sem_group.currentData() or "")
        self._sem_group.blockSignals(True)
        self._sem_group.clear()
        self._sem_group.addItem("(none — one model for everyone)", "")

        df = self._working_df
        # Two levels is the minimum for a comparison; the cap keeps a per-subject split out of a
        # menu it would otherwise dominate.
        for name in grouping_columns(df, cap=6):
            levels = int(df[name].nunique(dropna=True))
            self._sem_group.addItem(f"{name} ({levels} groups)", str(name))

        index = self._sem_group.findData(previous)
        self._sem_group.setCurrentIndex(index if index >= 0 else 0)
        self._sem_group.blockSignals(False)

    def _plot_sem(self) -> None:
        """Path coefficients, the fitted diagram, the measurement model, or the misfit diagnostics."""
        try:
            import matplotlib.pyplot as plt

            from nvitk.stats.sem import (
                plot_sem_modification_indices,
                plot_sem_network,
                sem_modification_indices,
            )

            meta = self._last_fit_meta or {}
            kind = str(self._mediation_plot.currentData() or "paths")
            # ``latent`` is what lets a semopy fit report its loadings at all: that backend writes a
            # measurement line as an ordinary regression and only the spec knows which names are
            # factors.
            paths = sem_paths_frame(
                self._last_result,
                backend=meta.get("backend", ""),
                latent=meta.get("latent", ()),
            )
            regressions = paths.loc[paths["op"] == "~"] if "op" in paths.columns else paths
            loadings = paths.loc[paths["op"] == "=~"] if "op" in paths.columns else paths.iloc[0:0]

            with plt.style.context("default"):
                if kind == "modindices":
                    indices = sem_modification_indices(
                        self._last_result, backend=meta.get("backend", "")
                    )
                    fig = plot_sem_modification_indices(indices)
                    note = (
                        "Parameters the model fixes at zero, ranked by the χ² drop freeing each "
                        "would give. Read them as hypotheses about *where* the model misfits — a "
                        "model rebuilt by chasing this list is fitted to its own residuals and its "
                        "p-values no longer mean anything."
                    )
                elif kind == "loadings":
                    fig = forest_plot(
                        loadings, label="parameter", title="Factor loadings",
                        x_label="Loading",
                    )
                    note = (
                        f"How strongly each indicator loads on its factor "
                        f"({len(meta.get('latent', ())) or 'no'} latent variable(s)). A factor "
                        f"whose loadings are all small is one its indicators do not actually "
                        f"share, whatever the global fit indices say."
                    )
                elif kind == "network":
                    # The matplotlib plotter is used when the model has latents: it draws them as
                    # ellipses and orients each loading factor -> indicator, which the vessel-only
                    # interactive diagram has no notion of.
                    if len(loadings):
                        fig = plot_sem_network(paths, title="Fitted structural model")
                        note = (
                            "Rounded blue nodes are latent variables, boxes are measured ones. "
                            "Edge width is the coefficient's magnitude, colour its sign, dashed "
                            "means the interval covers zero."
                        )
                    else:
                        fig = network_plot(
                            regressions, node_labels=VESSEL_NODES,
                            title="Fitted vascular network",
                        )
                        note = (
                            "Edge width is the coefficient's magnitude, colour its sign, dotted "
                            "means the interval covers zero. Hover an edge for the exact value."
                        )
                else:
                    # A pure CFA has no structural paths; leading with an empty forest would read as
                    # a failed fit rather than as a model that estimates loadings only.
                    table = regressions if len(regressions) else loadings
                    fig = forest_plot(
                        table, label="parameter",
                        title="Path coefficients" if len(regressions) else "Factor loadings",
                        x_label="Path coefficient" if len(regressions) else "Loading",
                    )
                    note = (
                        "Standardized paths, strongest first. Blue = interval excludes zero."
                        if meta.get("standardized")
                        else "Unstandardized paths — magnitudes are not comparable between edges."
                    )
                    if not len(regressions):
                        note = "This model estimates a measurement model only. " + note
            self._plot.show_figure(fig)
            self._plot.set_status(note)
        except Exception as exc:
            log.debug("SEM plot failed: %s", exc, exc_info=True)
            self._plot.show_error(f"Plot unavailable: {exc}")

    def _map_display(self) -> str:
        """
        Which anatomical map is selected: ``"vascular"``, ``"brain"``, or ``""`` for neither.

        Every place that used to compare the Display combo against the literal ``"vascular"`` asks
        this instead, so adding a third map is one entry in :data:`_MAP_DISPLAYS` rather than a
        hunt through the gating.
        """
        key = str(self._plot_display.currentData() or "")
        return key if key in _MAP_DISPLAYS else ""

    def _sync_map_contrasts(self, display: str) -> None:
        """
        Populate the contrast picker from the fit's interaction terms, or hide it.

        Discovery is anatomy-specific: an interaction term only counts if one of its factors names
        a level *this map can draw*. So the vascular map asks the vessel table and the brain map
        asks the atlas: using the vessel resolver for a cortical model finds no interaction at all
        and silently hides the picker, which is what made the brain map's contrast views
        unreachable.
        """
        contrasts: list[str] = []
        if display == _DISPLAY_VOXELWISE:
            self._sync_voxelwise_contrasts()
            return
        if display and self._last_result is not None:
            groups = self._plot_group.currentText().strip() or self._region_column_name()
            try:
                if display == "brain":
                    from nvitk.stats.brain_map import brain_interaction_contrasts

                    contrasts = brain_interaction_contrasts(
                        self._last_result, group_column=groups, data=self._last_model_df,
                        atlas=self._brain_atlas_key(),
                    )
                else:
                    from nvitk.stats.vascular_map import interaction_contrasts

                    contrasts = interaction_contrasts(
                        self._last_result, group_column=groups, data=self._last_model_df
                    )
            except Exception as exc:
                log.debug("Contrast discovery failed: %s", exc, exc_info=True)

        # Hidden rather than disabled when the model has no interaction: an empty picker invites
        # the reader to look for a setting that does not apply to this fit.
        show = bool(display) and bool(contrasts)
        for widget in (self._vasc_contrast, self._vasc_contrast_label):
            widget.setVisible(show)
        if not show:
            return

        previous = str(self._vasc_contrast.currentData() or "")
        self._vasc_contrast.blockSignals(True)
        self._vasc_contrast.clear()
        self._vasc_contrast.addItem("main effect (reference level)", "")
        for contrast in contrasts:
            self._vasc_contrast.addItem(contrast, contrast)
        index = self._vasc_contrast.findData(previous)
        self._vasc_contrast.setCurrentIndex(index if index >= 0 else 0)
        self._vasc_contrast.blockSignals(False)

    def _vascular_plot_kinds(self) -> tuple[tuple[str, str], ...]:
        """
        Views the vascular map can offer for the current fit.

        A model whose vessel information lives in a random term, ``(1 + age_c | territory)``, has
        nothing about individual vessels in its fixed effects, so the coefficient view would fall
        back to observed means without saying why. When per-group terms exist they are offered
        first, one entry each, because they are what that model estimated per vessel.
        """
        from nvitk.stats.vascular_map import group_coefficient_terms

        groups = self._groups.text().strip() or self._region_column_name()
        terms = (
            group_coefficient_terms(self._last_result, group_column=groups)
            if self._last_result is not None else []
        )
        if not terms:
            return _VASCULAR_PLOTS

        offered: list[tuple[str, str]] = []
        for term in terms:
            pretty = "intercept" if term.strip("()").lower() == "intercept" else f"{term} slope"
            offered.append((f"Per-vessel {pretty}", f"group:{term}"))
        # The fixed-effect views stay available: a model can have both a territory term and a
        # random slope over it, and they answer different questions.
        return (*offered, *_VASCULAR_PLOTS)

    def _brain_plot_kinds(self) -> tuple[tuple[str, str], ...]:
        """
        Views the brain map can offer for the current fit.

        Same rule as :meth:`_vascular_plot_kinds`: a model whose parcel information lives in a
        random term has nothing about individual parcels in its fixed effects, so those terms are
        offered first rather than letting the coefficient view fall back to observed means without
        saying why.
        """
        from nvitk.stats.brain_map import brain_group_coefficient_terms

        groups = self._groups.text().strip() or self._region_column_name()
        terms = (
            brain_group_coefficient_terms(self._last_result, group_column=groups)
            if self._last_result is not None else []
        )
        if not terms:
            return _BRAIN_PLOTS
        offered = [
            (
                "Per-parcel "
                + ("intercept" if term.strip("()").lower() == "intercept" else f"{term} slope"),
                f"group:{term}",
            )
            for term in terms
        ]
        return (*offered, *_BRAIN_PLOTS)

    def _brain_atlas_key(self) -> str:
        """
        The atlas to draw on: the picker's choice, or the one the plotted measurement was made
        under.

        A measurement loaded under the vascular parcellation carries no Desikan parcels at all, so
        silently defaulting to Desikan there draws nothing and makes a configuration mismatch look
        like a modelling failure.
        """
        chosen = str(self._brain_atlas.currentData() or "")
        if chosen:
            return chosen

        specs = list(self._measurements.specs())
        outcome = self._last_outcome or self._primary_column()
        spec = next((s for s in specs if s.column() == outcome), specs[0] if specs else None)
        atlas = str(getattr(spec, "atlas", "") or "")
        return "vascular" if atlas.startswith("vascular") else "desikan"

    def _voxelwise_view(self) -> str:
        """Which voxelwise rendering the figure picker currently names."""
        keys = {key for _label, key in VOXELWISE_VIEW_KINDS}
        view = str(self._mediation_plot.currentData() or "")
        return view if view in keys else "surface"

    def _sync_voxelwise_cut_controls(self, view: str) -> None:
        """Show the projection and cut controls that *view* can use.

        nilearn's registries differ by builder and each ``display_mode`` consumes a different
        number of coordinates, so offering all of them everywhere means half the settings fail at
        draw time. This repopulates the mode list for the view and shows exactly the sliders the
        chosen mode reads.
        """
        voxelwise = self._map_display() == _DISPLAY_VOXELWISE
        modes = display_modes_for(view) if voxelwise else ()

        for widget in (self._vox_display_mode, self._vox_display_mode_label):
            widget.setVisible(bool(modes))
        if modes:
            current = str(self._vox_display_mode.currentData() or "")
            if [self._vox_display_mode.itemData(i) for i in range(self._vox_display_mode.count())] \
                    != list(modes):
                self._vox_display_mode.blockSignals(True)
                self._vox_display_mode.clear()
                for mode in modes:
                    self._vox_display_mode.addItem(mode, mode)
                index = self._vox_display_mode.findData(current)
                self._vox_display_mode.setCurrentIndex(index if index >= 0 else 0)
                self._vox_display_mode.blockSignals(False)

        mode = str(self._vox_display_mode.currentData() or "ortho") if modes else ""
        axes = cut_axes_for(mode) if modes else ()
        auto = self._vox_cut_auto.isChecked()
        # A single-axis mode and 'mosaic' take a *count* rather than coordinates: that is how
        # nilearn spells a montage.
        montage = bool(modes) and (mode == "mosaic" or len(axes) == 1)
        # A glass brain projects *through* the volume rather than cutting it, and nilearn's
        # plot_glass_brain takes no cut coordinates at all. Showing sliders there would be a
        # control that moves nothing.
        cuttable = bool(modes) and supports_cut_coords(view)

        self._vox_cut_auto.setVisible(cuttable)
        for axis in ("x", "y", "z"):
            show = cuttable and not auto and axis in axes and not montage
            self._vox_cuts[axis].setVisible(show)
            self._vox_cut_labels[axis].setVisible(show)
        for widget in (self._vox_ncuts, self._vox_ncuts_label):
            widget.setVisible(cuttable and montage and not auto)

        # These visibility changes land *after* the row was measured in _sync_analysis_type, and a
        # flow layout wraps on the widgets it can see. Re-measure, or a row that just gained the
        # cut sliders keeps its old height and clips them.
        self._plot.set_map_options_visible(bool(self._map_display()))

    def _sync_voxelwise_cut_ranges(self, image: Any) -> None:
        """Clamp the cut sliders to *image*'s own world bounding box.

        Read from the map's affine rather than assumed to be MNI152's box: a 4 mm grid, a cropped
        field of view or a non-MNI template all have different extents, and a slider clamped to the
        wrong range refuses to reach part of the brain with no indication why.
        """
        from nvitk.stats.voxelwise_map import world_bounds

        try:
            bounds = world_bounds(image)
        except Exception as exc:  # noqa: BLE001
            log.debug("Could not derive world bounds: %s", exc)
            return
        for axis, (lo, hi) in bounds.items():
            slider = self._vox_cuts[axis]
            was = slider.value()
            slider.blockSignals(True)
            slider.setRange(int(np.floor(lo)), int(np.ceil(hi)))
            slider.setValue(int(np.clip(was, np.floor(lo), np.ceil(hi))))
            slider.blockSignals(False)
            self._vox_cut_labels[axis].setText(f"{axis} {slider.value()}")

    def _voxelwise_cut_coords(self, mode: str) -> Any:
        """The ``cut_coords`` argument for *mode*, or ``None`` to let nilearn choose."""
        if self._vox_cut_auto.isChecked():
            return None
        axes = cut_axes_for(mode)
        if mode == "mosaic" or len(axes) == 1:
            return int(self._vox_ncuts.value())
        if not axes:
            return None
        return tuple(int(self._vox_cuts[axis].value()) for axis in axes)

    def _pick_voxelwise_dir(self) -> None:
        """Choose a randomise results folder, then reload its contrasts and redraw."""
        chosen = QFileDialog.getExistingDirectory(
            self, "Select a voxelwise results folder", self._vox_dir.text()
        )
        if not chosen:
            return
        self._vox_dir.setText(chosen)
        self._sync_map_contrasts(self._map_display())
        self._on_plot()

    def _load_voxelwise_result(self) -> Any:
        """The result at the current folder, or ``None`` when there is nothing loadable there."""
        directory = self._vox_dir.text().strip()
        if not directory:
            return None
        try:
            from nvitk.measure.voxelwise import load_voxelwise_result

            return load_voxelwise_result(directory)
        except Exception as exc:
            log.debug("Voxelwise result load failed: %s", exc, exc_info=True)
            return None

    def _sync_voxelwise_contrasts(self) -> None:
        """Fill the contrast and map pickers from the loaded folder's manifest.

        The fit in the pane above has its own contrasts and they are not these. Reusing the shared
        picker without repopulating it would silently offer a term from one model as a contrast of
        another.
        """
        result = self._load_voxelwise_result()
        kinds = sorted(result.maps) if result is not None else []

        if kinds:
            from nvitk.measure.voxelwise import STAT_KINDS

            previous = str(self._vox_kind.currentData() or "") or (
                result.primary_kind() if result is not None else ""
            )
            self._vox_kind.blockSignals(True)
            self._vox_kind.clear()
            for kind in kinds:
                self._vox_kind.addItem(STAT_KINDS.get(kind, kind), kind)
            index = self._vox_kind.findData(previous)
            self._vox_kind.setCurrentIndex(index if index >= 0 else 0)
            self._vox_kind.blockSignals(False)
        self._sync_voxelwise_contrast_names(result)

    def _sync_voxelwise_contrast_names(self, result: Any) -> None:
        """List the names the selected map kind is addressed by.

        After the kind, not before: ``randomise`` numbers t-contrasts and F-tests separately, so an
        F map offered the t-contrast names would draw ``fstat1`` under the label of contrast one.
        """
        kind = str(self._vox_kind.currentData() or "") or (
            result.primary_kind() if result is not None else ""
        )
        names = list(result.names_for(kind)) if result is not None else []
        for widget in (self._vasc_contrast, self._vasc_contrast_label):
            widget.setVisible(bool(names))
        if names:
            previous = str(self._vasc_contrast.currentData() or "")
            self._vasc_contrast.blockSignals(True)
            self._vasc_contrast.clear()
            for name in names:
                self._vasc_contrast.addItem(name, name)
            index = self._vasc_contrast.findData(previous)
            self._vasc_contrast.setCurrentIndex(index if index >= 0 else 0)
            self._vasc_contrast.blockSignals(False)

    def _on_voxelwise_kind_changed(self) -> None:
        """A new map kind may be numbered by F-tests rather than contrasts: re-list, then redraw."""
        if self._map_display() == _DISPLAY_VOXELWISE:
            self._sync_voxelwise_contrast_names(self._load_voxelwise_result())
        self._on_plot()

    def _plot_voxelwise(self) -> None:
        """Draw one contrast of a loaded randomise result.

        Load-only: the pane never runs an analysis. Rendering goes through
        :mod:`nvitk.stats.voxelwise_map`, the same module the napari tool calls, so the two viewers
        cannot disagree about the threshold or about what the colour means.
        """
        try:
            import matplotlib.pyplot as plt

            from nvitk.stats.voxelwise_map import load_map, plot_voxelwise_result

            result = self._load_voxelwise_result()
            if result is None:
                self._plot.show_error(
                    "Choose a voxelwise results folder — the one holding manifest.json and the "
                    "<root>_tfce_corrp_tstat*.nii.gz maps, written by `nvitk-voxelwise run`. "
                    "This display loads a finished analysis; it does not run one."
                )
                return

            kind = str(self._vox_kind.currentData() or "") or result.primary_kind()
            names = result.names_for(kind)
            contrast = str(self._vasc_contrast.currentData() or "")
            if contrast not in names:
                if not names:
                    self._plot.show_error(f"{result.out_root.name} has no contrasts to draw.")
                    return
                contrast = names[0]

            view = self._voxelwise_view()
            mode = str(self._vox_display_mode.currentData() or "ortho")

            # The sliders are in millimetres on this map's grid, so their range has to follow the
            # map that is about to be drawn, not the one that happened to be loaded first.
            self._sync_voxelwise_cut_ranges(load_map(result.map_path(kind, contrast)))
            for axis, slider in self._vox_cuts.items():
                self._vox_cut_labels[axis].setText(f"{axis} {slider.value()}")

            lo = float(self._vox_pmin.value())
            hi = float(self._vox_pmax.value())
            if hi <= lo:
                self._plot.show_error(
                    f"The 1 - p window is empty: {lo:g} is not below {hi:g}. Raise the upper edge "
                    "or lower the lower one."
                )
                return

            with plt.style.context("default"):
                fig, caption = plot_voxelwise_result(
                    result,
                    contrast=contrast,
                    kind=kind,
                    view=view,
                    lo=lo,
                    hi=hi,
                    cmap=str(self._vox_cmap.currentData() or "hot"),
                    views=str(self._brain_views.currentData() or "lateral,medial").split(","),
                    hemispheres=(
                        ["left", "right"]
                        if str(self._brain_hemi.currentData() or "both") == "both"
                        else [str(self._brain_hemi.currentData())]
                    ),
                    surface=str(self._brain_surface.currentData() or "pial"),
                    display_mode=mode,
                    cut_coords=self._voxelwise_cut_coords(mode),
                    opacity=float(self._brain_opacity.value()),
                    # The pane's own Interactive checkbox, as every other display uses it. Only the
                    # surface view has a 3-D form; the projections are static either way.
                    interactive=self._interactive_plot.isChecked(),
                )
            self._plot.show_figure(fig)
            self._plot.set_status(caption)
        except Exception as exc:
            log.debug("Voxelwise map failed: %s", exc, exc_info=True)
            self._plot.show_error(f"Voxelwise map unavailable: {exc}")

    def _plot_brain(self) -> None:
        """Draw the fit's per-parcel numbers on the cortical surface."""
        try:
            import matplotlib.pyplot as plt

            from nvitk.stats.brain_map import (
                parcel_resolver,
                parcel_values_from_result,
                plot_brain_map,
                regions_without_geometry,
            )

            df = self._last_model_df
            groups = (
                self._plot_group.currentText().strip()
                or self._groups.text().strip()
                or self._region_column_name()
            )
            if df is None or groups not in df.columns:
                self._plot.show_error(
                    f"The brain map needs a per-parcel term: {groups!r} is not in the model frame. "
                    f"Group the measurement by region and put it in the formula."
                )
                return

            atlas = self._brain_atlas_key()
            # Say *why* a map would be blank before drawing one. A FLAIR frame parcellates into
            # white-matter zones, not cortical parcels, so none of its levels resolve: reporting
            # that is far more useful than an empty brain the reader has to diagnose.
            levels = [str(v) for v in pd.unique(df[groups].astype(str))]
            undrawable = regions_without_geometry(levels, atlas=atlas)
            if len(undrawable) == len(levels):
                self._plot.show_error(
                    f"None of the {len(levels)} level(s) of {groups!r} are parcels of the "
                    f"{atlas!r} atlas — e.g. {', '.join(undrawable[:4])}. This measurement is not "
                    f"parcellated by it; FLAIR white-matter zones, whole-head scalars and 4D-flow "
                    f"vessels have no cortical geometry. Use the vascular map for vessels, or "
                    f"group the measurement by a region the atlas carries."
                )
                return

            view = str(self._mediation_plot.currentData() or "estimate")
            contrast = str(self._vasc_contrast.currentData() or "")
            if view in {"means", "emmeans"} or view.startswith("group:"):
                contrast = ""
            if view.startswith("group:"):
                source = view
            elif view == "means":
                source = "mean"
            elif view == "emmeans":
                source = "emmeans"
            else:
                source = "coefficient"

            outcome = self._last_outcome or self._primary_column()
            try:
                values, pvalues, note = parcel_values_from_result(
                    self._last_result, group_column=groups, source=source, data=df,
                    outcome=outcome, contrast=contrast, atlas=atlas,
                )
            except ValueError:
                if source == "coefficient":
                    values, pvalues, note = parcel_values_from_result(
                        self._last_result, group_column=groups, source="mean", data=df,
                        outcome=outcome, atlas=atlas,
                    )
                else:
                    raise

            # The Groups checklist drives this map the way it drives every other plot. Both sides go
            # through the atlas resolver, so an aggregate level such as a lobe keeps every parcel it
            # stands for instead of hiding all of them.
            resolve, _ = parcel_resolver(atlas)
            checked = self._plot.checked_levels()
            hide: list[int] = []
            if checked:
                keep = {index for level in checked for index in resolve(level)}
                hide = [index for index in values if index not in keep]

            mode = "pvalue" if view.startswith("pvalue") else "estimate"
            mask = bool(pvalues) and view in {"estimate", "pvalue"}
            with plt.style.context("default"):
                fig = plot_brain_map(
                    values,
                    pvalues=pvalues,
                    mode=mode,
                    mask_nonsignificant=mask,
                    hide=hide,
                    cmap=str(self._vasc_cmap.currentData() or "") or None,
                    atlas=atlas,
                    hemisphere=str(self._brain_hemi.currentData() or "both"),
                    views=str(self._brain_views.currentData() or "lateral,medial"),
                    surface=str(self._brain_surface.currentData() or "pial"),
                    # The pane's existing Interactive toggle: a Plotly figure goes to the web view
                    # and a Matplotlib one to the canvas, decided by the figure's own type.
                    interactive=self._interactive_plot.isChecked(),
                    shading=self._brain_shading.isChecked(),
                    blend=self._brain_blend.isChecked(),
                    opacity=float(self._brain_opacity.value()),
                    threshold=(self._brain_threshold.value() or None),
                    title=f"{outcome} — {note}",
                    label="p" if mode == "pvalue" else outcome,
                )
            self._plot.show_figure(fig)

            if self._interactive_plot.isChecked():
                self._plot.set_status(
                    f"{len(values) - len(hide)} parcel(s) on a rotatable 3-D surface — drag to "
                    f"turn it, scroll to zoom. Same values and colour scale as the static view; "
                    f"grey is non-significant and unpainted is no estimate."
                )
                return

            skipped = len(undrawable)
            self._plot.set_status(
                f"{len(values) - len(hide)} parcel(s) drawn from {note} on the {atlas} atlas"
                + (f", {len(hide)} hidden by the group checklist" if hide else "")
                + (f", {skipped} level(s) with no geometry in this atlas" if skipped else "")
                + ". "
                + (
                    "Colour is −log₁₀(p): brighter means stronger evidence, and nothing about "
                    "direction or size."
                    if mode == "pvalue"
                    else (
                        "Grey parcels did not reach significance; an unpainted parcel means the "
                        "model has no estimate for it."
                        if mask
                        else "Significance is not shown — every parcel with an estimate is "
                             "coloured. An unpainted parcel has no estimate."
                    )
                )
            )
        except Exception as exc:
            log.debug("Brain map failed: %s", exc, exc_info=True)
            self._plot.show_error(f"Brain map unavailable: {exc}")

    def _plot_vascular(self) -> None:
        """Draw the fit's per-vessel numbers on the cerebral circulation schematic."""
        try:
            import matplotlib.pyplot as plt

            from nvitk.stats.vascular_map import (
                plot_vascular_map,
                unmapped_vessel_labels,
                vascular_values_from_result,
            )

            df = self._last_model_df
            groups = (
                self._plot_group.currentText().strip()
                or self._groups.text().strip()
                or self._region_column_name()
            )
            if df is None or groups not in df.columns:
                self._plot.show_error(
                    f"The vascular map needs a per-vessel term: {groups!r} is not in the model "
                    f"frame. Group the measurement vessel-wise and put it in the formula."
                )
                return

            # Say why before drawing a partial figure. ASL perfusion territories are the case that
            # matters: ``left_mca_8`` shares its name with the MCA, so it *looks* drawable, and
            # painting perfusion along an artery is a category error rather than a missing value.
            levels = [str(v) for v in pd.unique(df[groups].astype(str))]
            unmapped = unmapped_vessel_labels(levels)
            if len(unmapped) == len(levels):
                from nvitk.stats.vascular_map import is_perfusion_territory

                perfusion = [u for u in unmapped if is_perfusion_territory(u)]
                if perfusion:
                    self._plot.show_error(
                        f"These are ASL perfusion territories, not vessels — e.g. "
                        f"{', '.join(perfusion[:4])}. They measure the parenchyma an artery "
                        f"supplies (mL/100 g/min), so they do not belong on a schematic of the "
                        f"arteries themselves (mL/min).\n"
                        f"Switch Display to “Brain map” with the vascular atlas, which is that "
                        f"territory parcellation."
                    )
                else:
                    self._plot.show_error(
                        f"None of the {len(levels)} level(s) of {groups!r} are vessels this "
                        f"schematic draws — e.g. {', '.join(unmapped[:4])}. Cortical parcels and "
                        f"whole-head scalars belong on the brain map instead."
                    )
                return

            view = str(self._mediation_plot.currentData() or "estimate")
            # A contrast only applies to a coefficient view; an observed mean has no interaction.
            contrast = str(self._vasc_contrast.currentData() or "")
            if view in {"means", "emmeans"} or view.startswith("group:"):
                contrast = ""
            if view.startswith("group:"):
                source = view
            elif view == "means":
                source = "mean"
            elif view == "emmeans":
                source = "emmeans"
            else:
                source = "coefficient"
            try:
                values, pvalues, note = vascular_values_from_result(
                    self._last_result, group_column=groups, source=source,
                    data=df, outcome=self._last_outcome or self._primary_column(),
                    contrast=contrast,
                )
            except ValueError:
                if source == "coefficient":
                    values, pvalues, note = vascular_values_from_result(
                        self._last_result, group_column=groups, source="mean",
                        data=df, outcome=self._last_outcome or self._primary_column(),
                    )
                else:
                    raise

            # The Groups checklist drives the map the same way it drives every other plot. Its
            # entries are published labels and the map is keyed by drawn node, so both sides go
            # through ``nodes_for_label``, which, unlike ``canonical_node``, expands a
            # hemisphere-melted level such as 'ICA' to *both* carotids. Using the narrower resolver
            # here meant a hemisphere-grouped fit had its values mirrored correctly and then hid
            # every mirrored vessel, leaving only the three midline ones on the figure.
            from nvitk.stats.vascular_map import nodes_for_label

            checked = self._plot.checked_levels()
            hide: list[str] = []
            if checked:
                keep = {node for level in checked for node in nodes_for_label(level)}
                hide = [node for node in values if node not in keep]

            mode = "pvalue" if view.startswith("pvalue") else "estimate"
            # "all vessels" and the observed means both drop the mask: the first by request, the
            # second because a mean has no p-value and greying every vessel would say the opposite
            # of what is true.
            # The two "_all" views are the unmasked halves of their pairs; the observed mean has
            # no p-values at all, so masking it would grey every vessel and say the opposite of
            # what is true.
            mask = bool(pvalues) and view in {"estimate", "pvalue"}
            outcome = self._last_outcome or self._primary_column()
            with plt.style.context("default"):
                fig = plot_vascular_map(
                    values,
                    pvalues=pvalues,
                    mode=mode,
                    mask_nonsignificant=mask,
                    hide=hide,
                    cmap=str(self._vasc_cmap.currentData() or "") or None,
                    title=f"{outcome} — {note}",
                    label="p" if mode == "pvalue" else outcome,
                )
            self._plot.show_figure(fig)
            self._plot.set_status(
                f"{len(values) - len(hide)} vessel(s) drawn from {note}"
                + (f", {len(hide)} hidden by the group checklist" if hide else "")
                + ". "
                + (
                    "Colour is −log₁₀(p): brighter means stronger evidence, and nothing about "
                    "direction or size."
                    if mode == "pvalue"
                    else (
                        "Grey vessels did not reach significance; a dashed outline means the "
                        "model has no estimate for that vessel."
                        if mask
                        else "Significance is not shown — every vessel with an estimate is "
                             "coloured. A dashed outline means the model has no estimate."
                    )
                )
            )
        except Exception as exc:
            log.debug("Vascular map failed: %s", exc, exc_info=True)
            self._plot.show_error(f"Vascular map unavailable: {exc}")

    def _plot_mrf(self) -> None:
        """The smoothed field over the vessels, or the adjacency graph it was smoothed on."""
        try:
            import matplotlib.pyplot as plt

            meta = self._last_fit_meta or {}
            kind = str(self._mediation_plot.currentData() or "field")
            field = mrf_field_frame(self._last_result, self._last_model_df, meta)
            with plt.style.context("default"):
                if kind == "graph":
                    fig = plot_mrf_graph(
                        field, meta.get("neighbours", {}), node_labels=VESSEL_NODES
                    )
                    note = (
                        "Node colour is the fitted effect. A sharp jump between two adjacent "
                        "vessels is where the data overruled the smoothing penalty."
                    )
                else:
                    labelled = field.assign(
                        vessel=[VESSEL_NODES.get(str(v), str(v)) for v in field["level"]]
                    )
                    fig = forest_plot(
                        labelled, label="vessel", estimate="effect",
                        title="Smoothed field over the vessel graph",
                        x_label="Deviation from the overall level",
                    )
                    note = (
                        f"Each vessel's departure from the overall level, shrunk toward its "
                        f"neighbours. {len(meta.get('levels', []))} vessels, "
                        f"{len(meta.get('isolated') or [])} isolated."
                    )
            self._plot.show_figure(fig)
            self._plot.set_status(note)
        except Exception as exc:
            log.debug("MRF plot failed: %s", exc, exc_info=True)
            self._plot.show_error(f"Plot unavailable: {exc}")

    def _plot_nonlinear(self) -> None:
        """Scatter plus the fitted curve, coloured by the grouping column when it is present."""
        try:
            import matplotlib.pyplot as plt

            result = self._last_result
            data = self._working_df
            group = self._plot_group_column(self._groups.text().strip())
            if data is None or group not in (data.columns if data is not None else []):
                group = None
            display = str(self._plot_display.currentData() or "overview")
            display_note = ""
            args = (result, data if data is not None else self._last_model_df)
            kwargs = dict(
                errorbar=self._show_ci.isChecked(),
                include_points=self._include_points.isChecked(),
                group=group,
            )
            with plt.style.context("default"):
                if self._interactive_plot.isChecked():
                    geometry = nonlinear_geometry(
                        result, args[1], group=group or "",
                        errorbar=self._show_ci.isChecked(),
                    )
                    if not self._include_points.isChecked():
                        geometry.points = None
                    render_kwargs = dict(
                        x=result["x"], y=result["y"], group=group or "",
                        hover_columns=self._hover_columns(args[1]),
                        errorbar=self._show_ci.isChecked(),
                        title=f"{result['y']} ~ f({result['x']})",
                    )
                    draw = lambda mode: render(geometry, display=mode, **render_kwargs)
                else:
                    draw = lambda mode: plot_nonlinear_fit(*args, display=mode, **kwargs)
                try:
                    fig = draw(display)
                except ValueError as exc:
                    if display != "grouped":
                        raise
                    display_note = f"\u26a0 Grouped display unavailable \u2014 {exc}"
                    fig = draw("overview")
            self._plot.show_figure(fig)
            notes = []
            if display_note:
                notes.append(display_note)
            elif display == "grouped":
                notes.append(self._panel_note(fig))
            if group:
                notes.append(
                    "One curve is fitted over all rows; the grouping column only colours the points."
                )
            self._plot.set_status("  ".join(notes))
        except Exception as exc:
            log.debug("Non-linear plot failed: %s", exc)
            self._plot.show_error(f"Plot unavailable: {exc}")

    # Mediation
    def _on_run_mediation(self, spec: MediationSpec) -> None:
        """Start a mediation run on the working frame."""
        if self._working_df is None or self._working_df.empty:
            self._mediation_form.set_error("Reload the data before running a mediation.")
            return
        problem = spec.validate(self._working_df)
        if problem:
            self._mediation_form.set_error(problem)
            return
        if self._mediation_worker is not None and self._mediation_worker.isRunning():
            self._mediation_form.set_error("A mediation run is already in progress.")
            return

        self._mediation_form.set_error("")
        self._mediation_form.set_running(True)
        self._report.set_message("Running mediation…")
        self._status.setText(f"Running {spec.engine} mediation ({spec.n_boot} draws)…")

        worker = MediationWorker(self._working_df, spec)
        worker.progress.connect(self._mediation_form.set_progress)
        worker.finished_ok.connect(self._on_mediation_done)
        worker.failed.connect(self._on_mediation_failed)
        worker.finished.connect(lambda: self._mediation_form.set_running(False))
        self._mediation_worker = worker
        worker.start()

    def _on_cancel_mediation(self) -> None:
        """Ask the running mediation to stop."""
        if self._mediation_worker is not None and self._mediation_worker.isRunning():
            self._mediation_worker.cancel()
            self._status.setText("Cancelling mediation — finishing the current draw…")

    def _on_mediation_done(self, bundle: dict[str, Any]) -> None:
        """Show the mediation report and its default plot."""
        self._mediation_bundle = bundle
        # A mediation run replaces whatever model was fitted before it: leaving the old metadata
        # in place makes a save record the wrong engine, and the load that follows looks for a
        # model object that this folder never had.
        self._last_result = None
        self._last_model_df = self._working_df
        self._last_fit_meta = {"engine": ANALYSIS_MEDIATION}
        self._last_outcome = bundle["spec"].y or None
        self._report.set_mediation(bundle, raw_text=render_mediation_info(bundle))
        self._sync_mediation_plot_choices(bundle)
        self._plot_mediation()
        spec: MediationSpec = bundle["spec"]
        self._status.setText(
            f"Mediation complete ({spec.engine})  |  {spec.x} → {spec.m} → {spec.y}"
            + (f"  |  {bundle['note']}" if bundle.get("note") else "")
        )
        notify("Mediation analysis complete.")

    def _on_mediation_failed(self, message: str) -> None:
        """Report a failed mediation run."""
        self._mediation_form.set_error(message)
        self._report.set_message(f"Mediation failed: {message}")
        self._status.setText(f"Mediation failed: {message}")
        notify(f"Mediation failed: {message}", error=True)

    # Standardize / cluster controls
    def _sync_cluster_combo(self) -> None:
        """The cluster column is only meaningful (and only shown) for cluster-robust errors."""
        if not hasattr(self, "_analysis_type"):
            return
        self._cluster_col.setVisible(
            str(self._robust.currentData() or "") == "cluster"
            and self._analysis_kind() in (ANALYSIS_OLS, ANALYSIS_GLM)
        )

    def _sync_model_columns(self, df: pd.DataFrame | None) -> None:
        """Offer the working frame's columns to the cluster picker and the panel form."""
        current = self._cluster_col.currentText()
        self._cluster_col.blockSignals(True)
        self._cluster_col.clear()
        for name in ([] if df is None else [str(c) for c in df.columns]):
            self._cluster_col.addItem(name)
        idx = self._cluster_col.findText(current or "subject_uid")
        if idx < 0 and current:
            self._cluster_col.addItem(current)
            idx = self._cluster_col.findText(current)
        if idx >= 0:
            self._cluster_col.setCurrentIndex(idx)
        self._cluster_col.blockSignals(False)
        self._panel_form.set_columns(df)

    # Joined external tables
    def _rebuild_join_menu(self) -> None:
        """Add / remove entries for the Join table… button."""
        menu = self._join_menu
        menu.clear()
        menu.addAction("Add table…", self._on_add_join)
        if self._joined_tables:
            menu.addSeparator()
            for i, spec in enumerate(self._joined_tables):
                action = menu.addAction(f"Remove {spec.label}")
                action.setData(i)
                action.triggered.connect(self._on_remove_join_action)

    def _sync_join_button(self) -> None:
        n = len(self._joined_tables)
        self._btn_join.setText(f"Join table… ({n})" if n else "Join table…")

    def _on_add_join(self) -> None:
        """Pick a table and join it; with no frame loaded, the table becomes the frame."""
        from .join_table import JoinTableDialog

        base = self._base_frame() if self._analysis_df is not None else None
        dialog = JoinTableDialog(base, start_dir=str(self._repo.root), parent=self)
        if dialog.exec() != QDialog.Accepted:
            return
        spec = dialog.spec()
        if self._analysis_df is None or self._analysis_df.empty:
            from nvitk.stats.frame_ops import join_external_tables

            try:
                frame, notes = join_external_tables(None, [spec])
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "Join failed", str(exc))
                return
            self._analysis_df = frame
            self._prebuilt_frame = False
            self._load_meta = {"source": "table", "path": spec.path, "n_rows": int(len(frame)),
                               "covariates": [], "warnings": []}
            self._recompute_frame(announce=False)
            notify(f"Loaded {spec.label} as the analysis frame: {len(frame)} rows.")
            self._status.setText(f"Analysis frame from {spec.path}: {len(frame)} rows")
            return
        self._joined_tables.append(spec)
        self._recompute_frame(announce=False)
        self._sync_join_button()
        notify("; ".join(self._join_notes) or f"Joined {spec.label}.")

    def _on_remove_join_action(self) -> None:
        action = self.sender()
        index = action.data() if action is not None else None
        if isinstance(index, int) and 0 <= index < len(self._joined_tables):
            removed = self._joined_tables.pop(index)
            self._recompute_frame(announce=False)
            self._sync_join_button()
            notify(f"Removed joined table {removed.label}.")

    # Association panel
    def _panel_spec_dict(self) -> dict[str, Any]:
        """The panel form as a dict for the config (empty when its text does not parse)."""
        try:
            return self._panel_form.spec().to_dict()
        except Exception:  # noqa: BLE001
            return {}

    def _on_run_panel(self, spec: Any) -> None:
        """Run the panel on a worker thread; a timer relays progress and the result."""
        import threading

        from nvitk.stats.association_panel import run_panel

        df = self._working_df
        problem = spec.validate(df)
        if problem:
            self._panel_form.set_error(problem)
            return
        if self._panel_job is not None:
            self._panel_form.set_error("A panel is already running.")
            return
        job: dict[str, Any] = {"done": 0, "total": spec.n_cells, "cancel": False, "spec": spec}

        def work() -> None:
            try:
                job["results"] = run_panel(
                    df, spec,
                    progress=lambda d, t: job.update(done=d, total=t),
                    cancel=lambda: bool(job["cancel"]),
                )
            except BaseException as exc:  # noqa: BLE001 (relayed to the GUI thread)
                job["error"] = exc

        from qtpy.QtCore import QTimer

        timer = QTimer(self)
        timer.setInterval(100)
        timer.timeout.connect(self._poll_panel)
        job["timer"] = timer
        job["thread"] = threading.Thread(target=work, name="nvitk-statmodels-panel", daemon=True)
        self._panel_job = job
        self._panel_form.set_error("")
        self._panel_form.set_running(True)
        self._report.set_message(f"Running {spec.n_cells} models…")
        self._status.setText(f"Running association panel: {spec.n_cells} cells…")
        job["thread"].start()
        timer.start()

    def _poll_panel(self) -> None:
        job = self._panel_job
        if job is None:
            return
        self._panel_form.set_progress(int(job["done"]), int(job["total"]))
        if job["thread"].is_alive():
            return
        job["timer"].stop()
        job["timer"].deleteLater()
        self._panel_job = None
        self._panel_form.set_running(False)
        if "error" in job:
            message = str(job["error"])
            self._panel_form.set_error(message)
            self._report.set_message(f"Panel stopped: {message}")
            self._status.setText(f"Panel stopped: {message}")
            notify(f"Association panel: {message}", error=not isinstance(job["error"], InterruptedError))
            return
        results = job["results"]
        spec = job["spec"]
        skipped = int((results["reason"].astype(str) != "").sum())
        note = f"{skipped} cell(s) could not be estimated (see All cells → reason)." if skipped else ""
        self._on_panel_done({"spec": spec, "results": results, "note": note})

    def _on_cancel_panel(self) -> None:
        if self._panel_job is not None:
            self._panel_job["cancel"] = True
            self._status.setText("Cancelling the panel after the current cell…")

    def _on_panel_done(self, bundle: dict[str, Any]) -> None:
        self._panel_bundle = bundle
        self._sync_analysis_type()
        self._show_panel_report()
        self._plot_panel()
        spec = bundle["spec"]
        results = bundle["results"]
        hits = int((results["q"] < spec.alpha).sum())
        self._status.setText(
            f"Association panel: {int(results['p'].notna().sum())} of {len(results)} cells estimated, "
            f"{hits} FDR hit(s)" + (f"  |  {bundle['note']}" if bundle.get("note") else "")
        )
        notify(f"Association panel complete: {hits} FDR hit(s).")

    def _show_panel_report(self) -> None:
        from nvitk.stats.association_panel import render_panel_info

        bundle = self._panel_bundle
        if bundle is not None:
            self._report.set_panel(bundle, raw_text=render_panel_info(bundle))

    def _plot_panel(self) -> None:
        """Draw the selected panel figure."""
        bundle = self._panel_bundle
        if bundle is None:
            return
        from nvitk.stats.association_panel import panel_domain_bars, panel_forest, panel_heatmap

        spec, results = bundle["spec"], bundle["results"]
        key = str(self._mediation_plot.currentData() or "heatmap")
        try:
            import matplotlib.pyplot as plt

            with plt.style.context("default"):
                if key == "forest":
                    fig = panel_forest(results, spec)
                elif key == "domains":
                    fig = panel_domain_bars(results, spec)
                else:
                    fig = panel_heatmap(
                        results, spec, orientation="landscape" if key == "heatmap_wide" else "portrait",
                        title=spec.name or None,
                    )
            self._plot.show_figure(fig)
            self._plot.set_status(str(bundle.get("note") or ""))
        except Exception as exc:
            log.debug("Panel plot failed: %s", exc, exc_info=True)
            self._plot.show_error(f"Plot unavailable: {exc}")

    def _on_open_panel_cell(self, row: Any) -> None:
        """Turn a panel cell into the single model it is, fitted and editable."""
        bundle = self._panel_bundle
        if bundle is None or not isinstance(row, Mapping) or not row.get("formula"):
            return
        spec = bundle["spec"]
        logit = str(row.get("engine")) == "logit"
        self._analysis_type.setCurrentIndex(
            self._analysis_type.findData(ANALYSIS_GLM if logit else ANALYSIS_OLS)
        )
        if logit:
            self._glm_family.setCurrentIndex(self._glm_family.findData("binomial"))
            self._on_glm_family_changed()
            self._glm_link.setCurrentIndex(max(self._glm_link.findData("logit"), 0))
        self._formula.setPlainText(str(row["formula"]))
        self._standardize.setChecked(bool(spec.standardize))
        ridx = self._robust.findData(spec.robust) if spec.robust else 0
        self._robust.setCurrentIndex(ridx if ridx >= 0 else 0)
        if spec.robust == "cluster" and spec.cluster:
            self._cluster_col.setCurrentIndex(max(self._cluster_col.findText(spec.cluster), 0))
        self._sync_analysis_type()
        # A rule's row requirement (only the 4D-flow cohort for a 4D-flow marker) becomes a filter
        # chip, so the single model sees the cell's rows; it stays visible and removable.
        requirements = spec.requirements_for(str(row.get("x")), str(row.get("y")))
        if requirements:
            from nvitk.stats.frame_ops import FilterRule

            rules = list(self._chips.rules())
            added = [
                FilterRule(column=col, kind="compare", op=">", value="0")
                for col in requirements
                if not any(r.column == col and r.kind == "compare" and r.op == ">" and r.value == "0" and r.enabled
                           for r in rules)
            ]
            if added:
                self._chips.set_rules([*rules, *added])
                self._recompute_frame(announce=False)
                notify("Added filter(s) " + ", ".join(r.label() for r in added) + " to match the panel cell.")
        self._on_fit()

    #: Saved files of a panel run: the result table and the spec/note.
    def _save_panel_bundle(self, out_dir: Path) -> list[str]:
        from nvitk.stats.association_panel import render_panel_info

        bundle = self._panel_bundle
        if bundle is None:
            return []
        written = [self._write_frame(bundle["results"], out_dir, "panel_results")]
        bundle["results"].to_csv(out_dir / "panel_results.csv", index=False)
        written.append("panel_results.csv")
        (out_dir / "panel.txt").write_text(render_panel_info(bundle), encoding="utf-8")
        written.append("panel.txt")
        payload = {"spec": bundle["spec"].to_dict(), "note": str(bundle.get("note") or "")}
        (out_dir / "panel.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        written.append("panel.json")
        return written

    def _load_panel_bundle(self, model_dir: Path) -> bool:
        from nvitk.stats.association_panel import PanelSpec

        payload = json.loads((model_dir / "panel.json").read_text(encoding="utf-8"))
        results = self._read_saved_frame(model_dir, "panel_results")
        if results is None:
            raise ValueError("panel.json is present but panel_results is missing.")
        for col in ("reason", "covariates", "formula", "term", "domain", "outgroup"):
            if col in results:
                results[col] = results[col].fillna("").astype(str)
        spec = PanelSpec.from_dict(payload.get("spec") or {})
        self._panel_form.apply_spec(spec)
        self._last_result = None
        self._last_fit_meta = {"engine": ANALYSIS_ASSOC_PANEL, "loaded": True}
        self._analysis_type.setCurrentIndex(self._analysis_type.findData(ANALYSIS_ASSOC_PANEL))
        self._on_panel_done({"spec": spec, "results": results, "note": str(payload.get("note") or "")})
        return True

    def _with_forest(self, choices: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
        """*choices* followed by the forest plots of the model's coefficients (the ratio view only
        for a log or logit link, where exp(coefficient) is an odds or rate ratio)."""
        from nvitk.stats.forest import FOREST_KINDS

        out = list(choices)
        keys = {key for _label, key in out}
        kind = self._analysis_kind()
        ratio = (
            (kind == ANALYSIS_GLM and str(self._glm_family.currentData() or "gaussian") != "gaussian")
            or (kind == ANALYSIS_LME4 and str(self._lme4_family.currentData() or "gaussian") != "gaussian")
        )
        for key, label in FOREST_KINDS.items():
            if key in keys or (key == "forest_ratio" and not ratio):
                continue
            out.append((label, key))
        return out

    def _set_plot_kinds(self, choices: Sequence[tuple[str, str]]) -> None:
        """Repopulate the figure picker, preserving the current pick when it survives."""
        current = str(self._mediation_plot.currentData() or "")
        self._mediation_plot.blockSignals(True)
        self._mediation_plot.clear()
        for label, key in choices:
            self._mediation_plot.addItem(label, key)
        idx = self._mediation_plot.findData(current)
        self._mediation_plot.setCurrentIndex(idx if idx >= 0 else 0)
        self._mediation_plot.blockSignals(False)

    def _sync_mediation_plot_choices(self, bundle: dict[str, Any]) -> None:
        """Offer only the figures this engine's result can produce."""
        available = {"forest", "partial"}
        if isinstance(bundle.get("raw"), dict) and "dist" in bundle["raw"]:
            available.add("bootstrap")
        summary = bundle.get("summary")
        if isinstance(summary, pd.DataFrame) and not summary.empty:
            available.add("by_level")

        current = str(self._mediation_plot.currentData() or "forest")
        self._mediation_plot.blockSignals(True)
        self._mediation_plot.clear()
        for label, key in _MEDIATION_PLOTS:
            if key in available:
                self._mediation_plot.addItem(label, key)
        idx = self._mediation_plot.findData(current)
        self._mediation_plot.setCurrentIndex(idx if idx >= 0 else 0)
        self._mediation_plot.blockSignals(False)

    def _plot_forest(self, key: str) -> None:
        """A forest plot of the fitted model's coefficients (any engine): see :mod:`nvitk.stats.forest`."""
        from nvitk.stats.forest import forest_figure

        try:
            meta = self._last_fit_meta or {}
            info = model_info_dict(self._last_result, outcome_name=self._last_outcome or "",
                                   group_name=self._groups.text().strip(), meta=meta)
            table = info.get("fixed_effects")
            bayes = str(meta.get("engine") or "") == ANALYSIS_BAYES
            fig = forest_figure(
                table, key, result=self._last_result, data=self._last_model_df, outcome=self._last_outcome,
                formula=str(meta.get("fixed_formula") or meta.get("formula") or self._formula.toPlainText()),
                include_intercept=self._forest_intercept.isChecked(),
                sort=str(self._forest_sort.currentData() or "model"),
                show_values=self._forest_values.isChecked(),
                interval_label="95% CrI" if bayes else "95% CI",
            )
            self._plot.show_figure(fig)
            self._plot.set_status(str(getattr(fig, "forest_note", "") or ""))
        except Exception as exc:  # noqa: BLE001
            log.debug("Forest plot failed: %s", exc, exc_info=True)
            self._plot.show_error(f"Forest plot unavailable: {exc}")

    def _plot_bayes(self, key: str) -> None:
        """The Bayesian model's own figures (trace, densities, caterpillar, PPC, prediction)."""
        from nvitk.stats import bayes_hier as bh

        result = self._last_result
        try:
            if key == "trace":
                fig = bh.plot_trace(result, include_intercept=self._forest_intercept.isChecked())
            elif key == "density":
                fig = bh.plot_posterior_densities(result, include_intercept=self._forest_intercept.isChecked())
            elif key == "caterpillar":
                # The term whose grouping is the colour-by column, else the first one.
                wanted = self._plot_group_column("")
                index = next((i for i, t in enumerate(result.terms) if t.group == wanted), 0)
                fig = bh.plot_caterpillar(result, index)
            elif key == "ppc":
                fig = bh.plot_ppc(result)
            else:
                df = self._last_model_df
                x = self._plot_x.currentText().strip()
                if not x or x not in df.columns:
                    x = next((c for c in df.columns if c not in (result.outcome, "_fitted")
                              and pd.api.types.is_numeric_dtype(df[c])), "")
                group = self._plot_group_column("")
                fig = bh.plot_marginal_effect(result, df, x, group=group if group in df.columns else None,
                                              include_points=self._include_points.isChecked())
            self._plot.show_figure(fig)
            self._plot.set_status("")
        except Exception as exc:  # noqa: BLE001
            log.debug("Bayesian plot failed: %s", exc, exc_info=True)
            self._plot.show_error(f"Plot unavailable: {exc}")

    def _plot_mediation(self) -> None:
        """Draw the selected mediation figure."""
        bundle = self._mediation_bundle
        if bundle is None:
            return
        spec: MediationSpec = bundle["spec"]
        kind = str(self._mediation_plot.currentData() or "forest")
        try:
            import matplotlib.pyplot as plt

            with plt.style.context("default"):
                if kind == "bootstrap":
                    raw = bundle["raw"]
                    summary = raw["bootstrap"]["indirect"]
                    fig = plot_indirect_bootstrap(
                        raw["dist"]["indirect"],
                        ci_low=summary["ci_low"],
                        ci_high=summary["ci_high"],
                    )
                elif kind == "by_level":
                    summary = bundle["summary"]
                    if self._interactive_plot.isChecked():
                        fig = forest_plot(
                            summary.rename(columns={
                                "indirect": "coef", "indirect_lo": "ci_low",
                                "indirect_hi": "ci_high",
                            }),
                            label="level", title="Indirect effect by level",
                            x_label="Indirect effect (a·b)",
                        )
                    else:
                        fig = plot_indirect_by_level(summary)
                elif kind == "partial":
                    fig = plot_partial_paths_mediation(
                        self._working_df,
                        x=spec.x,
                        m=spec.m,
                        y=spec.y,
                        covars=spec.covariates,
                    )
                else:
                    title = f"Mediation: {spec.x} → {spec.m} → {spec.y}"
                    fig = (
                        forest_plot(
                            bundle["paths"].rename(columns={"pval": "p_value"}),
                            label="path", title=title, x_label="Effect",
                        )
                        if self._interactive_plot.isChecked()
                        else plot_mediation_forest(bundle["paths"], title=title)
                    )
            self._plot.show_figure(fig)
            self._plot.set_status(str(bundle.get("note") or ""))
        except Exception as exc:
            log.debug("Mediation plot failed: %s", exc)
            self._plot.show_error(f"Plot unavailable: {exc}")

    # Config persistence
    def _config_dict(self) -> dict[str, Any]:
        """Serialize every panel setting to a plain dict (saved alongside a fitted model)."""
        return {
            "version": CONFIG_VERSION,
            "measurements": [spec.to_dict() for spec in self._measurements.specs()],
            "join": self._measurements.join(),
            "grain": self._measurements.grain(),
            "attach_qc": self._measurements.attach_qc(),
            "clinical": self._clinical_vars(),
            "cognitive": self._cognitive_vars(),
            # Which visit a covariate came from is part of the frame recipe, not a preference: the
            # same formula fitted on plaque at visit 3 and at visit 4 is two different models.
            "visit_overrides": self._visit_overrides(),
            # Variables loaded at every visit (visit families): part of the frame recipe too.
            "visit_series": self._visit_series(),
            "filters": [rule.to_dict() for rule in self._chips.rules()],
            "derived": [column.to_dict() for column in self._derived],
            "combinations": [c.to_dict() for c in self._combinations],
            # Part of the frame recipe, not a view preference: a model fitted on a wide frame with
            # columns dropped cannot be reproduced from a long frame that still has them.
            "dropped_columns": sorted(self._dropped_columns),
            # Before every other step: joined columns feed renames, derived columns and filters.
            "joined_tables": [spec.to_dict() for spec in self._joined_tables],
            "column_types": dict(self._column_types),
            "column_renames": dict(self._column_renames),
            "reference_levels": dict(self._reference_levels),
            "wide": self._wide_mode,
            "melt_families": list(self._melt_families),
            "melt_visits": list(self._melt_visits),
            "melt_visit_time": self._melt_visit_time,
            "analysis_type": self._analysis_kind(),
            "mm_formula": self._formula.toPlainText().strip(),
            "groups": self._groups.text().strip(),
            "re_formula": self._re_formula.text().strip(),
            "vc_formula": self._vc_formula.text().strip(),
            "model_name": self._model_name.text().strip(),
            "glm_family": str(self._glm_family.currentData() or "gaussian"),
            "glm_link": str(self._glm_link.currentData() or ""),
            "robust": self._robust.currentData(),
            "cluster": self._cluster_col.currentText(),
            "standardize": self._standardize.isChecked(),
            "panel": self._panel_spec_dict(),
            "lme4_family": str(self._lme4_family.currentData() or "gaussian"),
            "lme4_reml": self._lme4_reml.isChecked(),
            "mmrm": {"method": str(self._mmrm_method.currentData() or "Satterthwaite")},
            "bayes": {"chains": int(self._bayes_chains.value()), "draws": int(self._bayes_draws.value()),
                      "warmup": int(self._bayes_warmup.value()), "prior_scale": float(self._bayes_prior.value()),
                      "seed": int(self._bayes_seed.value())},
            "sem": {
                "backend": str(self._sem_backend.currentData() or ""),
                "estimator": str(self._sem_estimator.currentData() or "ML"),
                "missing": str(self._sem_missing.currentData() or "listwise"),
                "group": str(self._sem_group.currentData() or ""),
                "standardize": self._sem_standardize.isChecked(),
            },
            "nonlinear": {
                "model": str(self._nl_model.currentData() or ""),
                "x": self._nl_x.currentText(),
                "y": self._nl_y.currentText(),
                "p0": self._nl_p0.text().strip(),
            },
            "mediation": self._mediation_form.spec().to_dict(),
            "pipeline_id": NEUROVASQ_PIPELINE_ID,
            "plot_display": str(self._plot_display.currentData() or "overview"),
            "brain_atlas": str(self._brain_atlas.currentData() or ""),
            "brain_hemisphere": str(self._brain_hemi.currentData() or "both"),
            "brain_views": str(self._brain_views.currentData() or "lateral,medial"),
            "brain_surface": str(self._brain_surface.currentData() or "pial"),
            "brain_shading": self._brain_shading.isChecked(),
            "brain_blend": self._brain_blend.isChecked(),
            "brain_opacity": float(self._brain_opacity.value()),
            "brain_threshold": float(self._brain_threshold.value()),
            # The results folder is the whole state of the voxelwise display, and it is the one
            # thing worth reopening a saved config for.
            "voxelwise_dir": self._vox_dir.text().strip(),
            "voxelwise_pmin": float(self._vox_pmin.value()),
            "voxelwise_pmax": float(self._vox_pmax.value()),
            "voxelwise_kind": str(self._vox_kind.currentData() or ""),
            "voxelwise_cmap": str(self._vox_cmap.currentData() or "hot"),
            "voxelwise_display_mode": str(self._vox_display_mode.currentData() or ""),
            "voxelwise_cut_auto": self._vox_cut_auto.isChecked(),
            "voxelwise_ncuts": int(self._vox_ncuts.value()),
            "voxelwise_cuts": {a: int(sl.value()) for a, sl in self._vox_cuts.items()},
            "plot_mode": str(self._plot_mode.currentData() or "auto"),
            "plot_x": self._plot_x.currentText().strip(),
            "plot_style": self._plot_style.to_dict(),
            "forest": {"intercept": self._forest_intercept.isChecked(), "values": self._forest_values.isChecked(),
                       "sort": str(self._forest_sort.currentData() or "model")},
            "include_points": self._include_points.isChecked(),
            "show_ci": self._show_ci.isChecked(),
            "show_significance": self._show_signif.isChecked(),
            "significance_mode": str(self._signif_mode.currentData() or PAIRWISE_ALL),
            "significance_basis": str(self._signif_basis.currentData() or PAIRWISE_WITHIN),
            "significance_adjust": str(self._signif_adjust.currentData() or PAIRWISE_HOLM),
            "show_legend": self._plot.show_legend(),
            "plot_groups": self._plot.checked_levels(),
            "layout_state": self._encoded_dock_state(),
        }

    def _apply_data_config(self, cfg: dict[str, Any], *, allow_expressions: bool = True) -> None:
        """
        Restore the half of a config that describes *the frame*: the query behind it, and every
        transformation applied to what that query returned.

        Split out of :meth:`_apply_config` because a session's dataframe is worth transplanting on
        its own; see :meth:`import_session`. Everything the model, the plot and the panel layout
        need stays in :meth:`_apply_config`, so taking a frame from a neighbouring tab cannot
        silently replace the formula being worked on here.

        The key set this reads is :data:`DATA_CONFIG_KEYS`; a dict holding only those keys is a
        valid argument, and :func:`_migrate_config` is idempotent, so calling this from
        :meth:`_apply_config` does not migrate twice.
        """
        cfg = _migrate_config(cfg)

        specs = [MeasurementSpec.from_dict(entry) for entry in cfg.get("measurements") or []]
        if specs:
            self._measurements.set_specs(specs)
            self._data_form.apply_spec(specs[0])
        if cfg.get("join"):
            self._measurements.set_join(str(cfg["join"]))
        if cfg.get("grain"):
            self._measurements.set_grain(str(cfg["grain"]))
        self._measurements.set_attach_qc(bool(cfg.get("attach_qc", False)))

        clinical = cfg.get("clinical")
        if isinstance(clinical, str):
            clinical = [c.strip() for c in clinical.split(",") if c.strip()]
        if isinstance(clinical, list):
            set_checked_variable_ids(self._clinical_list, clinical)
        if isinstance(cfg.get("cognitive"), list):
            set_checked_variable_ids(self._cognitive_list, cfg["cognitive"])
        overrides = {
            str(k): str(v) for k, v in (cfg.get("visit_overrides") or {}).items() if str(v).strip()
        }
        overrides.update({str(v): VISIT_ALL for v in (cfg.get("visit_series") or []) if str(v).strip()})
        # Applied to both lists: a variable id belongs to exactly one of them, and the setter
        # ignores ids it does not hold.
        set_variable_visits(self._clinical_list, overrides)
        set_variable_visits(self._cognitive_list, overrides)

        self._chips.set_rules([FilterRule.from_dict(r) for r in cfg.get("filters") or []], [])
        self._combinations = [
            RegionCombination.from_dict(c) for c in cfg.get("combinations") or []
        ]
        derived = [DerivedColumn.from_dict(d) for d in cfg.get("derived") or []]
        if not allow_expressions:
            dropped = [d.name for d in derived if d.kind == "expression"]
            derived = [d for d in derived if d.kind != "expression"]
            if dropped:
                notify(f"Skipped untrusted expression column(s): {', '.join(dropped)}", error=True)
        self._derived = derived
        self._dropped_columns = {str(c) for c in cfg.get("dropped_columns") or []}
        from nvitk.stats.frame_ops import JoinSpec

        self._joined_tables = [JoinSpec.from_dict(d) for d in cfg.get("joined_tables") or [] if d]
        self._column_types = {
            str(k): str(v) for k, v in (cfg.get("column_types") or {}).items()
        }
        self._reference_levels = {
            str(k): str(v) for k, v in (cfg.get("reference_levels") or {}).items()
        }
        self._column_renames = {
            str(k): str(v) for k, v in (cfg.get("column_renames") or {}).items()
        }
        self._wide_mode = bool(cfg.get("wide", False))
        raw_families = cfg.get("melt_families")
        if raw_families is not None:
            self._melt_families = [str(f).strip() for f in raw_families if str(f).strip()]
        else:
            legacy = str(cfg.get("melt_family") or "").strip()
            self._melt_families = [legacy] if legacy else []
        self._melt_visits = [str(f).strip() for f in (cfg.get("melt_visits") or []) if str(f).strip()]
        self._melt_visit_time = str(cfg.get("melt_visit_time") or "")
        self._btn_reshape.setText("Reshape → long" if self._wide_mode else "Reshape → wide")
        self._btn_melt.setEnabled(self._wide_mode)
        self._btn_melt.setText(self._melt_button_text())

    def _apply_config(self, cfg: dict[str, Any], *, allow_expressions: bool = True) -> None:
        """
        Restore the panel from a saved config, migrating older schema versions first.

        Parameters
        ----------
        allow_expressions : bool
            When ``False``, expression-kind derived columns are dropped instead of restored.
            Expressions are evaluated code, and a config file can come from anywhere the user
            browsed to: :meth:`_on_load` decides whether the source is trusted.
        """
        cfg = _migrate_config(cfg)
        self._apply_data_config(cfg, allow_expressions=allow_expressions)

        for key, widget in (
            ("mm_formula", self._formula),
            ("groups", self._groups),
            ("re_formula", self._re_formula),
            ("vc_formula", self._vc_formula),
            ("model_name", self._model_name),
        ):
            if key in cfg:
                if isinstance(widget, QPlainTextEdit):
                    widget.setPlainText(str(cfg[key]))
                else:
                    widget.setText(str(cfg[key]))

        family = str(cfg.get("glm_family") or "")
        if family:
            fidx = self._glm_family.findData(family)
            if fidx >= 0:
                self._glm_family.setCurrentIndex(fidx)
                self._on_glm_family_changed()
        link = str(cfg.get("glm_link") or "")
        if link:
            lidx = self._glm_link.findData(link)
            if lidx >= 0:
                self._glm_link.setCurrentIndex(lidx)
        ridx = self._robust.findData(cfg.get("robust"))
        if ridx >= 0:
            self._robust.setCurrentIndex(ridx)
        cluster = str(cfg.get("cluster") or "")
        if cluster:
            if self._cluster_col.findText(cluster) < 0:
                self._cluster_col.addItem(cluster)
            self._cluster_col.setCurrentIndex(self._cluster_col.findText(cluster))
        self._standardize.setChecked(bool(cfg.get("standardize", False)))
        if isinstance(cfg.get("panel"), dict) and cfg["panel"]:
            from nvitk.stats.association_panel import PanelSpec

            try:
                self._panel_form.apply_spec(PanelSpec.from_dict(cfg["panel"]))
            except Exception as exc:  # noqa: BLE001
                log.debug("Panel spec not restored: %s", exc)
        lidx = self._lme4_family.findData(str(cfg.get("lme4_family") or ""))
        if lidx >= 0:
            self._lme4_family.setCurrentIndex(lidx)
        if "lme4_reml" in cfg:
            self._lme4_reml.setChecked(bool(cfg["lme4_reml"]))
        bayes_cfg = cfg.get("bayes")
        if isinstance(bayes_cfg, dict):
            for key, widget in (("chains", self._bayes_chains), ("draws", self._bayes_draws),
                                ("warmup", self._bayes_warmup), ("seed", self._bayes_seed)):
                if key in bayes_cfg:
                    widget.setValue(int(bayes_cfg[key]))
            if "prior_scale" in bayes_cfg:
                self._bayes_prior.setValue(float(bayes_cfg["prior_scale"]))
        mmrm_cfg = cfg.get("mmrm")
        if isinstance(mmrm_cfg, dict):
            midx = self._mmrm_method.findData(str(mmrm_cfg.get("method") or ""))
            if midx >= 0:
                self._mmrm_method.setCurrentIndex(midx)

        sem_cfg = cfg.get("sem")
        if isinstance(sem_cfg, dict):
            # The group list is rebuilt from whatever frame is loaded, so a saved choice only
            # restores when that column is still there, which is the correct behaviour, not a
            # silent fallback to a different grouping.
            self._sync_sem_groups()
            for key, combo in (
                ("backend", self._sem_backend),
                ("estimator", self._sem_estimator),
                ("missing", self._sem_missing),
                ("group", self._sem_group),
            ):
                if key in sem_cfg:
                    index = combo.findData(str(sem_cfg[key] or ""))
                    if index >= 0:
                        combo.setCurrentIndex(index)
            if "standardize" in sem_cfg:
                self._sem_standardize.setChecked(bool(sem_cfg["standardize"]))

        nonlinear = cfg.get("nonlinear")
        if isinstance(nonlinear, dict):
            midx = self._nl_model.findData(str(nonlinear.get("model") or ""))
            if midx >= 0:
                self._nl_model.setCurrentIndex(midx)
            for combo, key in ((self._nl_x, "x"), (self._nl_y, "y")):
                pos = combo.findText(str(nonlinear.get(key) or ""))
                if pos >= 0:
                    combo.setCurrentIndex(pos)
            self._nl_p0.setText(str(nonlinear.get("p0") or ""))

        analysis = str(cfg.get("analysis_type") or ANALYSIS_MIXEDLM)
        aidx = self._analysis_type.findData(analysis)
        if aidx >= 0:
            self._analysis_type.setCurrentIndex(aidx)
        if isinstance(cfg.get("mediation"), dict):
            self._mediation_form.apply_spec(MediationSpec.from_dict(cfg["mediation"]))

        plot_display = str(cfg.get("plot_display") or "")
        if plot_display:
            didx = self._plot_display.findData(plot_display)
            if didx >= 0:
                self._plot_display.setCurrentIndex(didx)
        # "" is a real choice for the atlas (auto), so an absent key and an empty one differ.
        for key, combo in (
            ("brain_atlas", self._brain_atlas),
            ("brain_hemisphere", self._brain_hemi),
            ("brain_views", self._brain_views),
            ("brain_surface", self._brain_surface),
        ):
            if key in cfg:
                index = combo.findData(str(cfg[key] or ""))
                if index >= 0:
                    combo.setCurrentIndex(index)
        if "voxelwise_dir" in cfg:
            self._vox_dir.setText(str(cfg["voxelwise_dir"] or ""))
            # Repopulate before the alpha/kind restore below: both pick by data, and the kind combo
            # is empty until a folder has been read.
            self._sync_voxelwise_contrasts()
        if "voxelwise_pmin" in cfg:
            self._vox_pmin.setValue(float(cfg["voxelwise_pmin"]))
        if "voxelwise_pmax" in cfg:
            self._vox_pmax.setValue(float(cfg["voxelwise_pmax"]))
        if "voxelwise_cut_auto" in cfg:
            self._vox_cut_auto.setChecked(bool(cfg["voxelwise_cut_auto"]))
        if "voxelwise_ncuts" in cfg:
            self._vox_ncuts.setValue(int(cfg["voxelwise_ncuts"]))
        for axis, value in dict(cfg.get("voxelwise_cuts") or {}).items():
            if axis in self._vox_cuts:
                self._vox_cuts[axis].setValue(int(value))
        for key, combo in (
            ("voxelwise_kind", self._vox_kind),
            ("voxelwise_cmap", self._vox_cmap),
            ("voxelwise_display_mode", self._vox_display_mode),
        ):
            if cfg.get(key):
                index = combo.findData(str(cfg[key]))
                if index >= 0:
                    combo.setCurrentIndex(index)
        if "brain_shading" in cfg:
            self._brain_shading.setChecked(bool(cfg["brain_shading"]))
        if "brain_blend" in cfg:
            self._brain_blend.setChecked(bool(cfg["brain_blend"]))
        if "brain_opacity" in cfg:
            self._brain_opacity.setValue(float(cfg["brain_opacity"] or 1.0))
        if "brain_threshold" in cfg:
            self._brain_threshold.setValue(float(cfg["brain_threshold"] or 0.0))
        plot_mode = str(cfg.get("plot_mode") or "")
        if plot_mode:
            midx = self._plot_mode.findData(plot_mode)
            if midx >= 0:
                self._plot_mode.setCurrentIndex(midx)
        if cfg.get("plot_x"):
            self._plot_x.setCurrentText(str(cfg["plot_x"]))
        if isinstance(cfg.get("plot_style"), dict):
            from .plot_style import PlotStyle

            self._plot_style = PlotStyle.from_dict(cfg["plot_style"])
            self._style_form.set_style(self._plot_style)
        forest_cfg = cfg.get("forest")
        if isinstance(forest_cfg, dict):
            self._forest_intercept.setChecked(bool(forest_cfg.get("intercept", False)))
            self._forest_values.setChecked(bool(forest_cfg.get("values", True)))
            fidx = self._forest_sort.findData(str(forest_cfg.get("sort") or "model"))
            if fidx >= 0:
                self._forest_sort.setCurrentIndex(fidx)
        if "include_points" in cfg:
            self._include_points.setChecked(bool(cfg["include_points"]))
        if "show_ci" in cfg:
            self._show_ci.setChecked(bool(cfg["show_ci"]))
        if "show_significance" in cfg:
            self._show_signif.setChecked(bool(cfg["show_significance"]))
        signif_mode = self._signif_mode.findData(str(cfg.get("significance_mode") or ""))
        if signif_mode >= 0:
            self._signif_mode.setCurrentIndex(signif_mode)
        signif_basis = self._signif_basis.findData(str(cfg.get("significance_basis") or ""))
        if signif_basis >= 0:
            self._signif_basis.setCurrentIndex(signif_basis)
        signif_adjust = self._signif_adjust.findData(str(cfg.get("significance_adjust") or ""))
        if signif_adjust >= 0:
            self._signif_adjust.setCurrentIndex(signif_adjust)
        if "show_legend" in cfg:
            self._plot.set_show_legend(bool(cfg["show_legend"]))
        self._pending_plot_groups = cfg.get("plot_groups")

        # ``splitters`` is the pre-dock schema; those sizes no longer map onto
        # anything, so a config written by an older build just keeps the default
        # arrangement rather than failing to load.
        self._restore_encoded_dock_state(cfg.get("layout_state"))

    def _on_save(self) -> None:
        """
        Save the fitted model, its configuration and its report under ``<statmodels_root>/<name>/``.

        The engines serialize very differently (a statsmodels result pickles, an lme4 or MMRM fit
        lives in R, a non-linear fit is a dict holding a closure), so the model artifact is written
        best-effort and *last*. The configuration, the report and the coefficient table are written
        regardless: losing the record of a fit because its object would not pickle is the worse
        outcome, and that is exactly what used to happen.
        """
        saving_panel = self._analysis_kind() == ANALYSIS_ASSOC_PANEL and self._panel_bundle is not None
        if self._last_result is None and self._mediation_bundle is None and not saving_panel:
            notify("Fit a model, run a mediation or a panel before saving.", error=True)
            return

        name = self._model_name.text().strip() or "model"
        out_dir = statmodels_root(self._repo) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        problems: list[str] = []

        def attempt(label: str, action) -> None:
            """Run one save step, recording success or the reason it failed."""
            try:
                action()
            except Exception as exc:
                problems.append(f"{label}: {exc}")
                log.debug("Save step %r failed", label, exc_info=True)
            else:
                written.append(label)

        attempt("config.json", lambda: (out_dir / "config.json").write_text(
            json.dumps(self._config_dict(), indent=2), encoding="utf-8"))

        # The rows the model saw, so the saved model reproduces without the dataset being
        # reachable or unchanged. config.json describes how to rebuild the frame; this *is* the
        # frame, combinations, derived columns and filters already applied.
        if self._training_frame() is not None:
            try:
                written.extend(self._save_training_dataset(out_dir))
            except Exception as exc:
                problems.append(f"training dataset: {exc}")
                log.debug("Could not write the training dataset", exc_info=True)

        # The figure as it currently looks, so the saved model carries the picture that was being
        # looked at when it was saved. Skipped rather than reported when nothing is displayed:
        # a config-only save is a legitimate thing to do.
        if self._plot.has_figure():
            attempt("plot.png", lambda: self._plot.save_figure(out_dir / "plot.png"))

        if saving_panel:
            try:
                written.extend(self._save_panel_bundle(out_dir))
            except Exception as exc:
                problems.append(f"panel result: {exc}")
                log.debug("Could not write the panel bundle", exc_info=True)
        elif self._last_result is not None:
            info = model_info_dict(
                self._last_result,
                outcome_name=self._last_outcome or self._primary_column(),
                group_name=self._groups.text().strip() or "group_key",
                meta=self._last_fit_meta or {},
            )
            attempt("info.txt", lambda: (out_dir / "info.txt").write_text(
                render_mixedlm_info(info), encoding="utf-8"))
            # Engine-independent and the thing most likely to be wanted later.
            attempt("coefficients.csv", lambda: info["fixed_effects"].to_csv(
                out_dir / "coefficients.csv", index=False))
            random_effects = info.get("random_effects")
            if isinstance(random_effects, pd.DataFrame) and not random_effects.empty:
                attempt("random_effects.csv", lambda: random_effects.to_csv(
                    out_dir / "random_effects.csv", index=False))
            group_effects = info.get("group_effects")
            if isinstance(group_effects, pd.DataFrame) and not group_effects.empty:
                attempt("group_coefficients.csv", lambda: group_effects.to_csv(
                    out_dir / "group_coefficients.csv", index=False))
            try:
                written.append(self._save_model_artifact(out_dir))
            except Exception as exc:
                problems.append(f"model object: {exc}")
                log.debug("Could not serialize the model object", exc_info=True)

        if self._mediation_bundle is not None and not saving_panel:
            try:
                written.extend(self._save_mediation_bundle(out_dir))
            except Exception as exc:
                problems.append(f"mediation result: {exc}")
                log.debug("Could not write the mediation bundle", exc_info=True)

        # Last, and for either kind of result: which engine produced this folder, and what it
        # resolved the controls to. The loader reads it before deciding what to look for.
        attempt("fit_meta.json", lambda: self._save_fit_state(out_dir))

        written = [w for w in written if w]
        if problems:
            for problem in problems:
                log.warning("Save: %s", problem)
            notify(f"Saved {len(written)} file(s) to {out_dir}; {len(problems)} step(s) failed.",
                   error=True)
            self._status.setText(
                f"Saved {', '.join(written)} → {out_dir}   |   not saved: "
                + "; ".join(problems)
            )
            return
        notify(f"Saved → {out_dir}")
        self._status.setText(f"Saved {', '.join(written)} → {out_dir}")

    def _sync_display_enabled(self) -> None:
        """
        Grey the Display picker out for figures that are not a family of curves.

        MMRM offers both least-squares means, which panel, and a correlation heatmap, which is a
        single matrix with nothing to split, so the picker follows the figure choice there.
        """
        applicable = True
        if self._analysis_kind() == ANALYSIS_MMRM:
            applicable = str(self._mediation_plot.currentData() or "emmeans") != "correlation"
        self._plot_display.setEnabled(applicable)
        self._plot_display.setToolTip(
            self._display_tooltip
            if applicable
            else "The correlation heatmap is a single matrix — there is nothing to split into panels."
        )

    def _on_export_plot(self) -> None:
        """Prompt for a location and write the displayed figure there as a PNG."""
        if not self._plot.has_figure():
            notify("There is no plot to export — fit a model first.", error=True)
            return

        name = self._model_name.text().strip() or "model"
        suggested = statmodels_root(self._repo) / name / f"{name}_plot.png"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export plot", str(suggested), "PNG image (*.png);;SVG vector (*.svg);;PDF (*.pdf);;All (*)"
        )
        if not path:
            return
        # A user who typed a bare name still means a PNG; savefig would otherwise infer the format
        # from an extension that is not there and fail.
        target = Path(path)
        if target.suffix.lower() not in (".png", ".svg", ".pdf"):
            target = target.with_suffix(".png")

        try:
            written = self._plot.save_figure(target, dpi=int(self._plot_style.export_dpi or 200))
        except Exception as exc:
            log.debug("Plot export failed: %s", exc, exc_info=True)
            notify(f"Export failed: {exc}", error=True)
            return
        notify(f"Plot exported → {written}")
        self._status.setText(f"Plot exported → {written}")

    def _training_frame(self) -> pd.DataFrame | None:
        """
        The rows a save should carry: what the model was fitted on, else what the table shows.

        ``_last_model_df`` is the frame the engine received, after its own dropna, so it is the
        literal training set. Before a fit there is none, and the working frame is the best
        available answer to "the dataset this configuration produces".
        """
        for frame in (self._last_model_df, self._working_df):
            if frame is not None and not frame.empty:
                return frame
        return None

    @staticmethod
    def _write_frame(frame: pd.DataFrame, out_dir: Path, stem: str) -> str:
        """
        Write *frame* as ``<stem>.parquet``, falling back to CSV without a parquet engine.

        Parquet rather than CSV by preference: an analysis frame carries ordered categoricals, and
        their **order** is what decides the reference level of every factor contrast. A CSV round
        trip loses that, so the reloaded frame would fit a different parameterization of the same
        model. Returns the file name written.
        """
        try:
            frame.to_parquet(out_dir / f"{stem}.parquet", index=False)
            return f"{stem}.parquet"
        except Exception as exc:
            log.warning(
                "No parquet engine (%s) — writing %s.csv instead. Factor level order, and so each "
                "factor's reference level, is not preserved by CSV.", exc, stem,
            )
            frame.to_csv(out_dir / f"{stem}.csv", index=False)
            return f"{stem}.csv"

    def _save_training_dataset(self, out_dir: Path) -> list[str]:
        """
        Write both frames a saved model needs, with a provenance sidecar.

        Two of them, because they answer different questions:

        ``analysis_frame``  the loaded frame *before* derived columns, region combinations, filters
                            and reshape: the recipe's **input**. Reloading this and replaying
                            ``config.json`` reproduces the model frame exactly, which is what makes
                            a loaded model's filters, melts and combinations live rather than
                            frozen: they have something to act on.
        ``dataset``         the rows the fit saw, recipe already applied: the **record**,
                            and what to hand a collaborator.

        Saving only the second is what left a loaded model unable to re-filter or re-melt: every
        transform had already happened to it, so re-running the recipe either did nothing or
        double-applied.

        Returns the file names written.
        """
        frame = self._training_frame()
        if frame is None:
            raise ValueError("there are no rows to save")

        written = [self._write_frame(frame, out_dir, "dataset")]
        if self._analysis_df is not None and not self._analysis_df.empty:
            written.append(self._write_frame(self._analysis_df, out_dir, "analysis_frame"))

        provenance = build_provenance_frame(
            frame=frame,
            source_rows=len(self._analysis_df) if self._analysis_df is not None else len(frame),
            measurements=self._measurements.specs(),
            join=self._measurements.join(),
            covariates=(self._load_meta or {}).get("covariates", []),
            visit_provenance=(self._load_meta or {}).get("visit_provenance", {}),
            derived=self._derived,
            filters=self._chips.rules(),
            filter_report=self._filter_report,
            dataset=str(self._repo.root),
        )
        provenance.to_csv(out_dir / "dataset.provenance.csv", index=False)
        log.info(
            "Saved training dataset: %d rows x %d columns (source frame %d rows)",
            len(frame), len(frame.columns),
            0 if self._analysis_df is None else len(self._analysis_df),
        )
        return written

    @staticmethod
    def _read_saved_frame(model_dir: Path, stem: str) -> pd.DataFrame | None:
        """Read ``<stem>.parquet`` or ``<stem>.csv`` from *model_dir*, or ``None`` if neither is there."""
        for suffix in (".parquet", ".csv"):
            path = model_dir / f"{stem}{suffix}"
            if path.is_file():
                frame = pd.read_parquet(path) if suffix == ".parquet" else pd.read_csv(path)
                if frame.empty:
                    raise ValueError(f"{path.name} has no rows.")
                return frame
        return None

    def _load_training_dataset(self, model_dir: Path, *, announce: bool = True) -> bool:
        """
        Restore a saved model's frame, preferring the one the recipe can be replayed on.

        ``analysis_frame`` is the recipe's input, so adopting it lets the loaded filters, melt,
        region combinations and derived columns run exactly as they did, which is what makes them
        editable afterwards instead of frozen. ``dataset`` is the post-recipe training set; it is
        used only when no analysis frame was saved (a model written before this was), and then the
        frame has to be shown as-is, because re-running a melt on already-melted rows finds no
        ``flow_mean__LICA`` columns to melt and a ``mode="row"`` combination would append a second
        copy of every synthetic row.

        Returns whether a frame was found.
        """
        source = self._read_saved_frame(model_dir, "analysis_frame")
        prebuilt = source is None
        if prebuilt:
            source = self._read_saved_frame(model_dir, "dataset")
        if source is None:
            return False

        self._analysis_df = source
        self._prebuilt_frame = prebuilt
        self._load_meta = {
            "source": "saved-dataset" if prebuilt else "saved-analysis-frame",
            "path": str(model_dir),
            "n_rows": int(len(source)),
            "covariates": [],
            "warnings": (
                ["Only the post-filter training rows were saved with this model, so the frame is "
                 "shown as saved. Re-save it to make its filters and reshape live again."]
                if prebuilt else []
            ),
        }
        self._measurements.set_diagnostics(self._load_meta)
        self._btn_reload.setToolTip("Discard the saved dataset and re-run the dataset query.")
        self._recompute_frame(announce=False)
        if announce:
            shown = self._working_df
            notify(
                f"Loaded saved frame: {len(source)} rows"
                + (f" → {len(shown)} after the saved recipe" if shown is not None and not prebuilt
                   else "")
            )
        return True

    def _on_load_dataset(self) -> None:
        """Prompt for a saved model folder (or a dataset file in one) and load its training rows."""
        start = str(statmodels_root(self._repo))
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load a saved training dataset",
            start,
            "Saved dataset (dataset.parquet dataset.csv);;All (*)",
        )
        if not path:
            return
        chosen = Path(path)
        model_dir = chosen.parent if chosen.is_file() else chosen
        try:
            if not self._load_training_dataset(model_dir):
                notify(f"No dataset.parquet or dataset.csv in {model_dir}.", error=True)
                return
        except Exception as exc:
            log.debug("Dataset load failed", exc_info=True)
            notify(f"Load failed: {exc}", error=True)
            QMessageBox.critical(self, "Load failed", str(exc))
            return
        frame = self._working_df
        self._status.setText(
            f"Loaded training dataset from {model_dir}: n={0 if frame is None else len(frame)} rows"
            "  |  shown as saved; press Reload data to rebuild from the dataset."
        )

    @staticmethod
    def _json_safe(value: Any) -> Any:
        """*value* reduced to something ``json.dump`` accepts, or ``None`` when it cannot be."""
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        if isinstance(value, Mapping):
            return {str(k): StatmodelsWindow._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [StatmodelsWindow._json_safe(v) for v in value]
        return None

    def _save_fit_state(self, out_dir: Path) -> str:
        """
        Write the fit's own metadata to ``fit_meta.json``.

        Not the same thing as ``config.json``: that records the controls the user set, this records
        what the fit *resolved* them to; the engine, the fixed part with the covariance term
        stripped, the repeated and subject columns, the grouping factors. Every engine's plot path
        reads those, so without them a reloaded model can be drawn only after a refit.
        """
        engine = str((self._last_fit_meta or {}).get("engine") or "")
        if self._analysis_kind() == ANALYSIS_ASSOC_PANEL and self._panel_bundle is not None:
            engine = ANALYSIS_ASSOC_PANEL
        if not engine:
            engine = (
                ANALYSIS_MEDIATION if self._mediation_bundle is not None
                else self._analysis_kind()
            )
        payload = {
            "engine": engine,
            "outcome": self._last_outcome or "",
            "groups": self._groups.text().strip(),
            "meta": self._json_safe(self._last_fit_meta or {}),
        }
        (out_dir / "fit_meta.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return "fit_meta.json"

    def _reset_fit_state(self) -> None:
        """
        Forget the current fit entirely.

        Loading a model must start from nothing: leaving the previous result in place is how an
        lmrob object survived into a freshly loaded MMRM and the plot asked emmeans to handle a
        class it has never heard of. A stale model is worse than no model: no model says so.
        """
        self._last_result = None
        self._last_model_df = None
        self._last_fit_meta = None
        self._last_outcome = None
        self._mediation_bundle = None
        self._panel_bundle = None

    #: Engines whose fitted object *is* the R object, so ``model.rds`` restores it directly. An
    #: lme4 fit is a pymer4 wrapper around one and does not come back from the raw object, and a
    #: statsmodels result has ``model.pkl`` instead.
    _RDS_RESTORABLE = (ANALYSIS_MMRM, ANALYSIS_LMROB)

    def _restore_fit(self, model_dir: Path, meta: dict[str, Any]) -> bool:
        """
        Put the saved model object back in place, if this engine's can be.

        Returns whether ``_last_result`` now holds a usable fit.
        """
        engine = str(meta.get("engine") or "")
        pkl = model_dir / "model.pkl"
        rds = model_dir / "model.rds"

        if pkl.is_file():
            from statsmodels.regression.mixed_linear_model import MixedLMResults

            self._last_result = MixedLMResults.load(str(pkl))
            return True

        if rds.is_file() and engine in self._RDS_RESTORABLE:
            from rpy2.robjects import r as R_

            # ``readRDS`` returns the object but attaches nothing, so every S3 method the fit needs
            # (predict, summary, the emmeans extension) is unregistered until its package is
            # loaded. Done once here rather than at each call site.
            package = {ANALYSIS_MMRM: "mmrm", ANALYSIS_LMROB: "robustbase"}[engine]
            try:
                R_["loadNamespace"](package)
            except Exception as exc:
                log.debug("Could not load the R namespace %r: %s", package, exc)
            self._last_result = R_["readRDS"](str(rds))
            return True
        return False

    #: Bundle keys written to ``mediation.json``. ``dist`` and the frames go to their own files,
    #: ``spec`` comes back from ``config.json``, and the rest is plain numbers.
    _MEDIATION_JSON_SKIP = frozenset({"spec", "paths", "summary", "by_level"})

    def _save_mediation_bundle(self, out_dir: Path) -> list[str]:
        """
        Write a mediation result so it can be reopened rather than re-bootstrapped.

        Four files, because the bundle is four different kinds of thing: a tidy path table, an
        optional per-level table, the bootstrap draw distribution, and a handful of scalars. A
        5000-draw mixedlm bootstrap is minutes of compute, so the draws are worth keeping: the
        distribution figure cannot be redrawn from the summary alone.

        Returns the file names written.
        """
        bundle = self._mediation_bundle
        if bundle is None:
            return []
        written: list[str] = []

        (out_dir / "mediation.txt").write_text(render_mediation_info(bundle), encoding="utf-8")
        written.append("mediation.txt")

        # Through _write_frame, so the tables come back with their dtypes intact. A CSV round trip
        # turns the ``level`` column of a pooled result from None into NaN and (worse) reads a
        # per-level result's numeric-looking labels back as floats, so "3" becomes 3.0 and stops
        # matching the frame it came from.
        paths = bundle.get("paths")
        if isinstance(paths, pd.DataFrame) and not paths.empty:
            written.append(self._write_frame(paths, out_dir, "mediation_paths"))

        summary = bundle.get("summary")
        if isinstance(summary, pd.DataFrame) and not summary.empty:
            written.append(self._write_frame(summary, out_dir, "mediation_by_level"))

        raw = bundle.get("raw")
        if isinstance(raw, dict) and isinstance(raw.get("dist"), Mapping):
            draws = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in raw["dist"].items()})
            if not draws.empty:
                written.append(self._write_frame(draws, out_dir, "mediation_draws"))

        payload = {
            "engine": str(bundle.get("engine") or ""),
            "note": str(bundle.get("note") or ""),
            "spec": bundle["spec"].to_dict(),
            # Everything the engine reported except the frames and the draws, which have their own
            # files. ``point_estimate`` and ``bootstrap`` live here: the numbers the report reads.
            "raw": {
                k: self._json_safe(v)
                for k, v in (raw or {}).items()
                if k != "dist" and isinstance(raw, dict)
            },
        }
        (out_dir / "mediation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        written.append("mediation.json")
        return written

    def _load_mediation_bundle(self, model_dir: Path) -> bool:
        """
        Rebuild a saved mediation result and show it. Returns whether one was found.

        Reassembled from the four saved files into the same shape
        :func:`~nvitk.stats.mediation.run_mediation` returns, so the report and every figure read it
        without knowing it came off disk.
        """
        meta_path = model_dir / "mediation.json"
        if not meta_path.is_file():
            return False
        payload = json.loads(meta_path.read_text(encoding="utf-8"))

        paths = self._read_saved_frame(model_dir, "mediation_paths")
        if paths is None:
            raise ValueError("mediation.json is present but its path table is missing.")
        summary = self._read_saved_frame(model_dir, "mediation_by_level")
        draws = self._read_saved_frame(model_dir, "mediation_draws")

        raw = dict(payload.get("raw") or {})
        if draws is not None and not draws.empty:
            # Back to the arrays the distribution plot indexes by name.
            raw["dist"] = {str(c): draws[c].to_numpy(dtype=float) for c in draws.columns}

        bundle: dict[str, Any] = {
            "spec": MediationSpec.from_dict(payload.get("spec") or {}),
            "engine": str(payload.get("engine") or ""),
            "paths": paths,
            "summary": summary,
            "by_level": summary,
            "note": str(payload.get("note") or ""),
            "raw": raw,
        }
        self._mediation_bundle = bundle
        self._last_result = None
        self._last_fit_meta = {"engine": ANALYSIS_MEDIATION, "loaded": True}
        self._mediation_form.apply_spec(bundle["spec"])
        self._report.set_mediation(bundle, raw_text=render_mediation_info(bundle))
        self._sync_mediation_plot_choices(bundle)
        self._plot_mediation()
        return True

    def _save_model_artifact(self, out_dir: Path) -> str:
        """
        Serialize the fitted model object itself, however this engine allows.

        statsmodels results pickle. An lme4 or MMRM fit is an R object, so it goes to ``.rds``:
        readable back in R with ``readRDS``, which is more useful than a Python pickle would be. A
        non-linear fit holds a closure, so its parameters are written instead of the object.

        Returns the file name written, and raises if the engine offers no route at all.
        """
        result = self._last_result
        engine = str((self._last_fit_meta or {}).get("engine") or "")

        if hasattr(result, "save"):  # statsmodels: MixedLM / OLS / GLM
            result.save(str(out_dir / "model.pkl"))
            return "model.pkl"

        if engine == ANALYSIS_NONLINEAR and isinstance(result, dict):
            # ``predict`` is a closure and ``spec`` holds the model function; neither pickles, and
            # neither is needed to reconstruct the fit from its parameters.
            result["params"].to_csv(out_dir / "nonlinear_parameters.csv", index=False)
            return "nonlinear_parameters.csv"

        r_object = getattr(result, "r_model", None) or (
            result if engine in {ANALYSIS_MMRM, ANALYSIS_LMROB} else None
        )
        if r_object is not None:
            from rpy2.robjects import r as R_

            R_["saveRDS"](r_object, str(out_dir / "model.rds"))
            return "model.rds"

        raise TypeError(
            f"a {type(result).__name__} cannot be serialized by this engine — "
            "the configuration and report were still written, so the fit is reproducible."
        )

    def _on_load(self) -> None:
        """Prompt for a saved model directory and restore its config, model and summary."""
        start = str(statmodels_root(self._repo))
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Statmodels config or pickle",
            start,
            "Config/Model (config.json model.pkl mediation.json panel.json);;All (*)",
        )
        if not path:
            return
        p = Path(path)
        model_dir = (
            p.parent
            if p.name in {"config.json", "model.pkl", "info.txt", "mediation.json", "panel.json"}
            else p
        )
        cfg_path = model_dir / "config.json"

        try:
            # Before anything else: a load starts from no fit at all, so a failure part-way through
            # leaves the panel empty rather than showing the *previous* model's object under the
            # new model's settings.
            self._reset_fit_state()
            if cfg_path.is_file():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                self._apply_config(
                    cfg, allow_expressions=self._trusts_expressions(model_dir, cfg)
                )

            fit_meta: dict[str, Any] = {}
            meta_path = model_dir / "fit_meta.json"
            if meta_path.is_file():
                saved = json.loads(meta_path.read_text(encoding="utf-8"))
                fit_meta = dict(saved.get("meta") or {})
                # The top-level field is the authoritative record of what this folder describes (
                # it is the one written with the mediation fallback applied), so it wins over the
                # copy inside the engine's own metadata when the two disagree.
                fit_meta["engine"] = (
                    str(saved.get("engine") or "") or str(fit_meta.get("engine") or "")
                )
                self._last_outcome = str(saved.get("outcome") or "") or None
            else:
                # Written before fit_meta.json existed: the engine picker is the only record of
                # which engine produced the files in this folder.
                fit_meta = {"engine": self._analysis_kind()}
            fit_meta["loaded"] = True
            self._last_fit_meta = fit_meta

            # The frame comes back with the settings that produced it. Without this the panel would
            # show a saved model's report over whatever frame happened to be loaded.
            dataset_loaded = False
            try:
                dataset_loaded = self._load_training_dataset(model_dir, announce=False)
            except Exception as exc:
                log.debug("Training dataset not restored", exc_info=True)
                notify(f"Model loaded, but its dataset could not be read: {exc}", error=True)
            if dataset_loaded:
                # The plot paths read the frame the fit saw, not the one the table shows: a fit
                # drops incomplete rows, and a curve drawn over the wider frame would not line up.
                self._last_model_df = self._read_saved_frame(model_dir, "dataset")

            # A mediation result is a bundle of tables rather than a fitted object, so it restores
            # from its own files, and completely, draws included, which is what makes reopening it
            # cheaper than re-running a bootstrap that took minutes.
            #
            # Which of the two to restore is decided by the engine the *last* save recorded, not by
            # which files happen to be present: saving a model and then a mediation under the same
            # name leaves both sets behind, and the folder's own record is the only thing that says
            # which one it currently describes.
            engine = str(fit_meta.get("engine") or "")
            has_mediation = (model_dir / "mediation.json").is_file()
            mediation = False
            if has_mediation and (engine == ANALYSIS_MEDIATION or not engine):
                try:
                    mediation = self._load_mediation_bundle(model_dir)
                except Exception as exc:
                    log.debug("Mediation bundle not restored", exc_info=True)
                    notify(f"Mediation result could not be read: {exc}", error=True)

            panel = False
            if engine == ANALYSIS_ASSOC_PANEL and (model_dir / "panel.json").is_file():
                try:
                    panel = self._load_panel_bundle(model_dir)
                except Exception as exc:
                    log.debug("Panel bundle not restored", exc_info=True)
                    notify(f"Panel result could not be read: {exc}", error=True)
            mediation = mediation or panel

            restored = mediation
            if not mediation:
                try:
                    restored = self._restore_fit(model_dir, fit_meta)
                except Exception as exc:
                    log.debug("Model object not restored", exc_info=True)
                    notify(
                        f"Model settings loaded, but its object could not be read: {exc}",
                        error=True,
                    )
                self._show_loaded_report(model_dir, fit_meta, restored=restored)
                if restored and self._last_model_df is not None:
                    self._sync_plot_levels(
                        self._last_model_df, self._plot_group_column(fit_meta.get("groups"))
                    )
                    self._sync_map_contrasts(self._map_display())
                    self._on_plot()

            notify(f"Loaded model from {model_dir}")
            rows = 0 if self._analysis_df is None else len(self._analysis_df)
            self._status.setText(
                f"Loaded {model_dir}"
                + (f"  |  frame restored ({rows} rows)" if dataset_loaded else "")
                + (
                    "  |  panel result restored — its figures are live."
                    if panel
                    else "  |  mediation result restored — its figures are live."
                    if mediation
                    else "  |  model object restored — plots are live."
                    if restored
                    else "  |  this engine's object is not restorable; press Fit to reproduce it."
                )
            )
        except Exception as exc:
            self._reset_fit_state()
            notify(f"Load failed: {exc}", error=True)
            QMessageBox.critical(self, "Load failed", str(exc))

    def _show_loaded_report(
        self, model_dir: Path, meta: dict[str, Any], *, restored: bool
    ) -> None:
        """
        Put the saved model's summary in the Results pane.

        A restored statsmodels result can be re-summarized from the object itself, which keeps the
        interactive report (sortable coefficients, the random-effects tables). Everything else falls
        back to the ``info.txt`` written at save time: the same text, just not navigable.
        """
        engine = str(meta.get("engine") or "")
        if restored and engine == ANALYSIS_MIXEDLM and self._last_result is not None:
            try:
                info = mixedlm_info_dict(
                    self._last_result, group_name=self._groups.text().strip() or "group_key"
                )
                self._report.set_mixedlm(info, raw_text=render_mixedlm_info(info))
                return
            except Exception as exc:
                log.debug("Could not re-summarize the loaded model: %s", exc, exc_info=True)

        info_txt = model_dir / "info.txt"
        if not info_txt.is_file():
            self._report.set_message(
                f"Loaded {model_dir.name}. No saved report was found in this folder."
            )
            return
        text = info_txt.read_text(encoding="utf-8")
        if not restored:
            text += (
                "\n\nThis engine's model object could not be restored — the settings and the "
                "frame have been loaded, so press Fit to reproduce it."
            )
        self._report.set_message(text)

    def _trusts_expressions(self, model_dir: Path, cfg: dict[str, Any]) -> bool:
        """
        Decide whether to evaluate expression-kind derived columns from a loaded config.

        Expressions are code. A config saved by this tool under the configured model directory
        (``dataset.statmodels_root``) is the user's own work; one browsed to from anywhere else might
        not be, so ask before evaluating it. The boundary follows :func:`statmodels_root`, so
        pointing that setting elsewhere moves the trusted location with it.
        """
        expressions = [
            d for d in (cfg.get("derived") or []) if str(d.get("kind")) == "expression"
        ]
        if not expressions:
            return True
        try:
            model_dir.resolve().relative_to(statmodels_root(self._repo).resolve())
            return True
        except ValueError:
            pass
        listing = "\n".join(f"  {d.get('name')} = {d.get('expression')}" for d in expressions)
        answer = QMessageBox.question(
            self,
            "Evaluate derived expressions?",
            f"This config comes from outside the configured model directory and defines "
            f"{len(expressions)} derived column(s) as expressions, which will be evaluated:\n\n"
            f"{listing}\n\nEvaluate them?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes


class MeltVisitsDialog(QDialog):
    """Pick visit families to spread down the rows, and the time axis for ``visit_time``."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        families: dict[str, dict[str, str]],
        selected: Sequence[str],
        time_family: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Melt visits")
        self.resize(520, 420)
        lay = QVBoxLayout(self)
        hint = QLabel(
            "One row per subject × visit. Each selected variable becomes one column (its value at "
            "that visit); 'visit' holds the visit and 'visit_time' when it happened. Every other "
            "column — covariates, Across-visits summaries — repeats down the rows."
        )
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self._list = QListWidget()
        picked = set(selected)
        for name, visits in families.items():
            item = QListWidgetItem(f"{name}  (visits {', '.join(visits)})")
            item.setData(Qt.UserRole, name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if name in picked else Qt.Unchecked)
            self._list.addItem(item)
        lay.addWidget(self._list, stretch=1)
        row = QHBoxLayout()
        row.addWidget(QLabel("visit_time from"))
        self._time = QComboBox()
        self._time.addItem("visit number", "")
        for name in families:
            self._time.addItem(f"{name} (date → years since first visit / numeric)", name)
        idx = self._time.findData(time_family)
        if idx < 0 and not time_family:
            idx = next((i for i in range(self._time.count())
                        if "date" in str(self._time.itemData(i) or "").lower()), 0)
        self._time.setCurrentIndex(max(idx, 0))
        row.addWidget(self._time, stretch=1)
        lay.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def selected(self) -> tuple[list[str], str]:
        """``(families to melt, time family)``: the time family is never melted as a value."""
        time_family = str(self._time.currentData() or "")
        names = [
            str(self._list.item(i).data(Qt.UserRole))
            for i in range(self._list.count())
            if self._list.item(i).checkState() == Qt.Checked
        ]
        return [n for n in names if n != time_family], time_family


class MeltFamiliesDialog(QDialog):
    """Pick one or more ``measurement__region`` families to spread down the rows."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        families: dict[str, list[str]],
        selected: Sequence[str],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Melt by region")
        self.resize(500, 380)

        lay = QVBoxLayout(self)
        hint = QLabel(
            "Select one or more measurements to melt into long rows (subject × region). "
            "When region labels match, values share a row; when they differ, rows are combined "
            "and a family is left empty on regions it does not have."
        )
        hint.setWordWrap(True)
        lay.addWidget(hint)

        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.MultiSelection)
        picked = set(selected)
        for name, regions in sorted(families.items()):
            preview = ", ".join(regions[:4])
            if len(regions) > 4:
                preview += "…"
            item = QListWidgetItem(
                f"{name}  ({len(regions)} regions: {preview})"
            )
            item.setData(Qt.UserRole, name)
            self._list.addItem(item)
            if name in picked:
                item.setSelected(True)
        lay.addWidget(self._list, stretch=1)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def selected_families(self) -> list[str]:
        out: list[str] = []
        for row in range(self._list.count()):
            item = self._list.item(row)
            if item is not None and item.isSelected():
                out.append(str(item.data(Qt.UserRole)))
        return out


# Config migration
def _migrate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Upgrade a saved config to :data:`CONFIG_VERSION`.

    v1 held a single measurement as flat ``pipeline_kind`` / ``pipeline`` / ``feature`` /
    ``grouping`` / ``atlas`` keys and expressed its only filter as ``iqr_enabled`` / ``iqr_k`` /
    ``iqr_scope``. Both become their v2 equivalents; every other key already carries over, and each
    read is ``cfg.get``-guarded so a newer file degrades to best-effort rather than failing.
    """
    version = int(cfg.get("version") or 1)
    if version >= CONFIG_VERSION:
        if version > CONFIG_VERSION:
            log.warning(
                "Statmodels config version %d is newer than this build (%d); applying best-effort.",
                version,
                CONFIG_VERSION,
            )
        return cfg

    out = dict(cfg)
    out["version"] = CONFIG_VERSION

    if not out.get("measurements"):
        spec = MeasurementSpec(
            pipeline_kind=str(cfg.get("pipeline_kind") or PIPELINE_KIND_NEUROVASQ),
            pipeline=str(cfg.get("pipeline") or "latest"),
            feature=str(cfg.get("feature") or "flow_mean"),
            grouping=str(cfg.get("grouping") or "vessel"),
            atlas=(str(cfg["atlas"]) if cfg.get("atlas") else None),
        )
        out["measurements"] = [spec.to_dict()]
        primary_column = spec.column()
    else:
        primary_column = MeasurementSpec.from_dict(out["measurements"][0]).column()

    if not out.get("filters") and cfg.get("iqr_enabled"):
        scope = str(cfg.get("iqr_scope") or "group")
        out["filters"] = [
            FilterRule(
                column=primary_column,
                kind="iqr",
                k=float(cfg.get("iqr_k", 1.5)),
                by="group_key" if scope == "group" else None,
            ).to_dict()
        ]
    out.setdefault("join", "inner")
    out.setdefault("derived", [])
    out.setdefault("analysis_type", ANALYSIS_MIXEDLM)
    return out


__all__ = ["StatmodelsWindow"]
