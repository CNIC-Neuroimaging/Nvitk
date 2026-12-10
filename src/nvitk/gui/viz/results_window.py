"""A window for measurement results that are text rather than a layer.

Measurements used to arrive as a Napari toast plus a line in the log panel. That
is fine for ``volume = 12.4 mm³`` and poor for anything with structure: a toast
shows only the first line, and a per-label metrics table in the log is a wall of
``name: value`` that cannot be sorted, aligned or copied as a unit.

This window takes the same payload the log line is built from and renders it as
a table: one window per viewer, reused across runs, with a history of previous
results so a second measurement does not destroy the one you were reading. The
log line is still written; this is an addition, not a replacement.

Two payload shapes are supported, both flowing through :func:`show_results`:

``{"dice": 0.91, "jaccard": 0.84}``
    a flat metric table, rendered as two columns.
``{1: {"dice": 0.91}, 2: {"dice": 0.88}}`` with ``row_header="Label"``
    a matrix, rendered with one row per key and one column per metric.

A result may come with an ``on_select`` callback: selecting a row calls it with
that row's key (a branch, a frame...) so the viewer can show what the row is
about, and ``None`` when that should go (*Clear highlight*, another result, the
window closing).

A per-label result may also name the label layer it measured and which label
each row is (``label_layer``, ``row_labels``). The window then offers *Colour
labels by*: pick a measured column and a colormap, and the layer's labels take
the colour of their value (the range automatic or typed, a legend beside it;
labels without a value turn grey), as the Meshlab panel colours a surface by a
field. *Original colours* puts the label colours back as they were. Each label
row carries a swatch of its label's colour. An ``on_colour`` callback colours
more than the label layer (the surfaces of those labels, say) with the same
values: it is called with ``(column, label id -> value, colormap, (lo, hi))``, and
with ``(None, {}, colormap, None)`` when the labels take their own colours back.

A result may also tint its rows (``row_colours``: row key -> colour, e.g. a lesion's confidence
class) and bring its own controls (``controls``: a factory returning a widget shown above the
table while that result is on screen, e.g. a filter of what the viewer shows).

Every table has a search bar: *Find rows* keeps the rows whose cells contain every term typed
(space-separated, case-insensitive) and *Find columns* the columns whose header contains any of the
comma-separated terms (the key column always stays). Rows and columns are hidden, not removed, so
sorting, row tints, the viewer highlight and *Colour labels by* keep working; the filter is kept
when another result is shown.

The window is an nvitk panel (``nvitk:results``) with the panels' title bar: ⧉ docks it in the
main window with the other panels or pops it out again, ⛶ fills the screen, ✕ closes it, and the
panel manager moves it into any panel window (:mod:`nvitk.gui.core.workspace`), where it is
remembered across sessions. It is closed when the app starts and always opens as a window of its
own, apart from the main window: with the next result, the *Results* button
(:func:`results_button`, on the Imaging panel's title bar), or an inspection panel (cross-sections,
hemodynamics, morphometrics, QC tables...), which opens as a tab of that same window
(:func:`nvitk.gui.viz.left_dock.attach_left_inspection_dock`).
"""

from __future__ import annotations

import weakref
from typing import Any, Callable, Mapping

from qtpy.QtCore import QEvent, QObject, Qt, QTimer
from qtpy.QtGui import QBrush, QColor, QIcon, QImage, QPixmap
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from nvitk.gui.core.design import (
    COLOR_ACCENT,
    COLOR_MUTED,
    SPACE_TIGHT,
    bar_tool_button,
    fmt_number,
    mono_font,
)

#: Kept on the viewer so a second measurement re-uses the window.
_WINDOW_ATTR = "_nvitk_results_window"
#: The Results panel's dock name: what a saved layout knows it by.
RESULTS_DOCK_NAME = "nvitk:results"
RESULTS_TITLE = "Results"

#: How many past results stay in the picker before the oldest is dropped.
_HISTORY_LIMIT = 25

#: Colormaps offered for colouring labels by a measurement.
VALUE_COLORMAPS = ("viridis", "plasma", "magma", "inferno", "turbo", "cividis", "coolwarm",
                   "RdYlGn", "RdYlGn_r", "RdYlBu_r", "Blues", "Reds", "Greens", "jet")
#: The column choice meaning "the labels' own colours".
_OWN_COLOURS = "— label colours —"

#: The label colours a layer had before it was first coloured by a measurement.
_ORIGINAL_COLOURS: "weakref.WeakKeyDictionary[Any, dict[str, Any]]" = weakref.WeakKeyDictionary()


def _is_matrix(payload: Mapping[Any, Any]) -> bool:
    """Whether *payload* maps row keys to per-column dicts rather than to values."""
    return bool(payload) and all(isinstance(v, Mapping) for v in payload.values())


def _int_key(key: str) -> Any:
    """*key* as the int a payload may use for it (row keys are compared as text)."""
    try:
        return int(key)
    except (TypeError, ValueError):
        return key


def _gradient(colormap: str, width: int = 140, height: int = 12) -> QPixmap:
    """A horizontal swatch of *colormap*, low on the left."""
    import numpy as np
    from matplotlib import colormaps

    ramp = (np.asarray(colormaps[colormap](np.linspace(0.0, 1.0, width)))[:, :3] * 255).astype(np.uint8)
    rgb = np.ascontiguousarray(np.repeat(ramp[None, :, :], height, axis=0))
    image = QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(image)


def _swatch_icon(rgba: Any, size: int = 10) -> QIcon:
    pix = QPixmap(size, size)
    r, g, b = (max(0.0, min(1.0, float(c))) for c in list(rgba)[:3])
    pix.fill(QColor.fromRgbF(r, g, b, 1.0))
    return QIcon(pix)


#: Metrics that are voxel counts rather than ratios. Formatting is decided by
#: name because the value cannot say: a Dice of 0.0 and a TP of 0 are both
#: integral floats, and rendering the Dice as "0" in a column of "0.912346"
#: breaks the decimal alignment that makes a metrics table readable.
COUNT_METRICS = frozenset({"TP", "TN", "FP", "FN", "n", "n_samples", "count", "voxels"})

#: Decimals shown for anything that is not a count.
_DIGITS = 6


def _format_value(value: Any, key: Any = None) -> str:
    """Render one cell: counts as integers, everything else to a fixed width."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if str(key) in COUNT_METRICS:
            return str(int(value)) if value.is_integer() else fmt_number(value, _DIGITS)
        # A large round number under an unrecognised name is a count too.
        if value.is_integer() and abs(value) >= 1000:
            return str(int(value))
        return f"{value:.{_DIGITS}f}"
    return str(value)


class _Result:
    """One captured result: what to show and how to lay it out."""

    def __init__(
        self,
        title: str,
        payload: Mapping[Any, Any],
        *,
        subtitle: str = "",
        row_header: str = "",
        note: str = "",
        on_select: Callable[[str | None], None] | None = None,
        label_layer: Any = None,
        row_labels: Mapping[Any, int] | None = None,
        on_colour: Callable[..., None] | None = None,
        row_colours: Mapping[Any, Any] | None = None,
        controls: Callable[[], QWidget] | None = None,
    ) -> None:
        self.title = title
        self.on_colour = on_colour
        #: Row key -> tint of that row (any colour Qt understands, or RGB(A) floats).
        self.row_colours = {str(k): v for k, v in dict(row_colours or {}).items()}
        #: Builds the widget shown above the table while this result is displayed.
        self.controls = controls
        self.payload = dict(payload)
        self.subtitle = subtitle
        self.row_header = row_header
        self.note = note
        self.on_select = on_select
        #: The label layer measured (weakly) and the label id of each row key.
        self.label_ref: Any = None
        if label_layer is not None:
            try:
                self.label_ref = weakref.ref(label_layer)
            except TypeError:
                self.label_ref = None
        self.row_labels = {str(k): int(v) for k, v in dict(row_labels or {}).items()}
        #: How this result last coloured its labels.
        self.colour: dict[str, Any] = {"column": "", "colormap": VALUE_COLORMAPS[0], "auto": True,
                                       "limits": None}

    def label_layer(self) -> Any:
        return self.label_ref() if self.label_ref is not None else None

    def numeric_columns(self) -> list[str]:
        """The columns with a number for at least one label row."""
        if not self.row_labels or not _is_matrix(self.payload):
            return []
        out = []
        for column in self._columns():
            for key in self.row_labels:
                value = self.payload.get(key, self.payload.get(_int_key(key), {})).get(column)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    out.append(column)
                    break
        return out

    def label_values(self, column: str) -> dict[int, float]:
        """Label id -> its value in *column* (the first row of a label measured twice)."""
        out: dict[int, float] = {}
        for key, lid in self.row_labels.items():
            row = self.payload.get(key, self.payload.get(_int_key(key), {}))
            value = row.get(column) if isinstance(row, Mapping) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool) and lid not in out:
                out[lid] = float(value)
        return out

    def as_text(self) -> str:
        """The result as plain text, for the clipboard and the GUI log."""
        lines = [self.title]
        if self.subtitle:
            lines.append(self.subtitle)
        if _is_matrix(self.payload):
            columns = self._columns()
            head = self.row_header or ""
            widths = [max(len(head), *(len(str(k)) for k in self.payload))]
            widths += [
                max(len(c), *(len(_format_value(r.get(c, ""), c)) for r in self.payload.values()))
                for c in columns
            ]
            lines.append("  ".join(
                [head.ljust(widths[0])] + [c.rjust(w) for c, w in zip(columns, widths[1:])]
            ))
            for key, row in self.payload.items():
                cells = [_format_value(row.get(c, ""), c) for c in columns]
                lines.append("  ".join(
                    [str(key).ljust(widths[0])]
                    + [c.rjust(w) for c, w in zip(cells, widths[1:])]
                ))
        else:
            width = max((len(str(k)) for k in self.payload), default=0)
            for key, value in self.payload.items():
                lines.append(f"{str(key).ljust(width)}  {_format_value(value, key)}")
        if self.note:
            lines.append(self.note)
        return "\n".join(lines)

    def _columns(self) -> list[str]:
        """Column order for a matrix payload: first-seen order across all rows."""
        columns: list[str] = []
        for row in self.payload.values():
            for key in row:
                if key not in columns:
                    columns.append(str(key))
        return columns


class ResultsWindow(QWidget):
    """A reusable table view for measurement output (the Results panel's contents)."""

    def __init__(self, parent: Any = None) -> None:
        """Build the table and its toolbar."""
        super().__init__(parent)
        self.setWindowTitle(RESULTS_TITLE)
        # Small enough to sit in the panel sidebar when docked there; wide tables scroll.
        self.setMinimumSize(280, 200)
        #: The dock holding this window (see :func:`results_dock`).
        self.dock: QDockWidget | None = None

        self._results: list[_Result] = []
        self._shown: _Result | None = None
        self._filling = False

        self._heading = QLabel("")
        self._heading.setStyleSheet(f"color: {COLOR_ACCENT}; font-weight: 600;")
        self._subtitle = QLabel("")
        self._subtitle.setWordWrap(True)
        self._subtitle.setStyleSheet(f"color: {COLOR_MUTED};")

        self._history = QComboBox()
        self._history.setMinimumWidth(180)
        self._history.currentIndexChanged.connect(self._on_history_changed)

        copy_button = QPushButton("Copy")
        copy_button.setToolTip("Copy this result to the clipboard as text")
        copy_button.clicked.connect(self._copy)

        export_button = QPushButton("Export…")
        export_button.setToolTip("Save the displayed table (the rows and columns the filters show, "
                                 "in their sorted order) as an Excel workbook or a CSV file")
        export_button.clicked.connect(self._export)

        clear_all_button = QPushButton("Clear all")
        clear_all_button.setToolTip("Remove every table from the results window (the history empties)")
        clear_all_button.clicked.connect(self.clear_results)

        self._clear_highlight = QPushButton("Clear highlight")
        self._clear_highlight.setToolTip("Stop showing the selected row in the viewer")
        self._clear_highlight.clicked.connect(self._unhighlight)
        self._clear_highlight.setVisible(False)

        self._table = QTableWidget(0, 0)
        self._table.setFont(mono_font(10))
        self._table.setAlternatingRowColors(True)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.verticalHeader().setVisible(False)
        self._table.setSortingEnabled(True)
        self._table.itemSelectionChanged.connect(self._on_row_selected)

        self._note = QLabel("")
        self._note.setWordWrap(True)
        self._note.setStyleSheet(f"color: {COLOR_MUTED};")

        #: Set by :func:`results_window`: Image masks are turned into Labels to be coloured.
        self._viewer: Any = None
        self._colour_row = self._build_colour_row()
        # The shown result's own controls (``_Result.controls``), rebuilt on every _show.
        self._controls_box = QWidget()
        self._controls_layout = QVBoxLayout(self._controls_box)
        self._controls_layout.setContentsMargins(0, 0, 0, 0)
        self._controls_box.setVisible(False)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(SPACE_TIGHT)
        toolbar.addWidget(QLabel("History"))
        toolbar.addWidget(self._history, stretch=1)
        toolbar.addWidget(self._clear_highlight)
        toolbar.addWidget(copy_button)
        toolbar.addWidget(export_button)
        toolbar.addWidget(clear_all_button)

        root = QVBoxLayout(self)
        root.setSpacing(SPACE_TIGHT)
        root.addWidget(self._heading)
        root.addWidget(self._subtitle)
        root.addLayout(toolbar)
        root.addLayout(self._build_filter_row())
        root.addWidget(self._colour_row)
        # Table and plot of the same rows: the plot follows the filters and the history.
        from qtpy.QtWidgets import QSplitter, QTabWidget

        self._views = QTabWidget()
        self._views.addTab(self._table, "Table")
        self._plot: Any = None
        self._plot_host = QWidget()
        self._plot_host_layout = QVBoxLayout(self._plot_host)
        self._plot_host_layout.setContentsMargins(0, 0, 0, 0)
        self._views.addTab(self._plot_host, "Plot")
        self._views.currentChanged.connect(lambda _i: self._sync_plot())
        # The shown result's own controls above the table / plot, on a splitter: a result with a
        # tall control block (morphometrics, lesions) no longer squeezes the table to a strip.
        self._body_split = QSplitter(Qt.Vertical)
        self._body_split.setChildrenCollapsible(False)
        from qtpy.QtWidgets import QFrame, QScrollArea

        # Scrolled, so the handle can make the controls shorter than their content.
        self._controls_scroll = QScrollArea()
        self._controls_scroll.setWidgetResizable(True)
        self._controls_scroll.setFrameShape(QFrame.NoFrame)
        self._controls_scroll.setWidget(self._controls_box)
        self._controls_scroll.setVisible(False)
        self._body_split.addWidget(self._controls_scroll)
        self._body_split.addWidget(self._views)
        self._body_split.setStretchFactor(0, 0)
        self._body_split.setStretchFactor(1, 1)
        root.addWidget(self._body_split, stretch=1)
        root.addWidget(self._note)

    def _build_filter_row(self) -> QHBoxLayout:
        """*Find rows* / *Find columns*: hide what does not match (see the module docstring)."""
        self._row_filter = QLineEdit()
        self._row_filter.setPlaceholderText("Find rows…")
        self._row_filter.setClearButtonEnabled(True)
        self._row_filter.setToolTip("Keep the rows whose cells contain every term (space-separated).")
        self._col_filter = QLineEdit()
        self._col_filter.setPlaceholderText("Find columns… (comma-separated)")
        self._col_filter.setClearButtonEnabled(True)
        self._col_filter.setToolTip("Keep the columns whose header contains any of the terms (comma-separated); "
                                    "the first column always stays.")
        self._filter_count = QLabel("")
        self._filter_count.setStyleSheet(f"color: {COLOR_MUTED};")
        for field in (self._row_filter, self._col_filter):
            field.textChanged.connect(lambda _t: self._apply_filters())
        # Sorting reorders the rows under the hidden-row flags: filter again once it is done.
        self._table.horizontalHeader().sortIndicatorChanged.connect(
            lambda *_a: QTimer.singleShot(0, self._apply_filters))
        row = QHBoxLayout()
        row.setSpacing(SPACE_TIGHT)
        row.addWidget(self._row_filter, stretch=1)
        row.addWidget(self._col_filter, stretch=1)
        row.addWidget(self._filter_count)
        return row

    def _apply_filters(self) -> None:
        """Hide the rows and columns that do not match the search fields (the plot follows)."""
        self._apply_table_filters()
        if hasattr(self, "_views"):
            self._sync_plot()

    def _apply_table_filters(self) -> None:
        """Hide the rows and columns that do not match the search fields."""
        table = self._table
        n_rows, n_cols = table.rowCount(), table.columnCount()
        row_terms = [t for t in self._row_filter.text().lower().split() if t]
        col_terms = [t.strip() for t in self._col_filter.text().lower().split(",") if t.strip()]
        matrix = self._shown is not None and _is_matrix(self._shown.payload)
        self._col_filter.setVisible(matrix)
        if not matrix:
            col_terms = []
        shown_cols = 0
        for c in range(n_cols):
            header = table.horizontalHeaderItem(c)
            name = header.text().lower() if header is not None else ""
            hide = bool(col_terms) and c > 0 and not any(t in name for t in col_terms)
            table.setColumnHidden(c, hide)
            shown_cols += not hide
        shown_rows = 0
        for r in range(n_rows):
            text = " ".join(table.item(r, c).text().lower() for c in range(n_cols) if table.item(r, c) is not None)
            hide = bool(row_terms) and not all(t in text for t in row_terms)
            table.setRowHidden(r, hide)
            shown_rows += not hide
        if row_terms or col_terms:
            self._filter_count.setText(f"{shown_rows} / {n_rows} rows"
                                       + (f" · {shown_cols} / {n_cols} columns" if matrix else ""))
        else:
            self._filter_count.setText("")

    def _build_colour_row(self) -> QWidget:
        """*Colour labels by*: a measured column, a colormap, the range, a legend."""
        row = QWidget()
        outer = QVBoxLayout(row)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)
        lay = QHBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(SPACE_TIGHT)
        outer.addLayout(lay)
        self._colour_column = QComboBox()
        self._colour_column.setMinimumWidth(150)
        self._colour_column.setToolTip("Colour the measured labels in the viewer by this column "
                                       "(as the Meshlab panel colours a surface by a field).")
        self._colour_map = QComboBox()
        self._colour_map.addItems(VALUE_COLORMAPS)
        self._colour_auto = QCheckBox("auto")
        self._colour_auto.setChecked(True)
        self._colour_auto.setToolTip("Range from the lowest to the highest value; untick to type it.")
        self._colour_lo = QDoubleSpinBox()
        self._colour_hi = QDoubleSpinBox()
        for spin in (self._colour_lo, self._colour_hi):
            spin.setRange(-1e12, 1e12)
            spin.setDecimals(4)
            spin.setEnabled(False)
            spin.setMinimumWidth(120)
        self._colour_lo.setToolTip("Value at the low end of the colormap")
        self._colour_hi.setToolTip("Value at the high end of the colormap")
        self._colour_legend = QLabel()
        self._colour_legend.setToolTip("The colormap, low value on the left")
        self._colour_reset = QPushButton("Original colours")
        self._colour_reset.setToolTip("Give the labels back the colours they had before")
        self._colour_status = QLabel("")
        self._colour_status.setStyleSheet(f"color: {COLOR_MUTED};")
        lay.addWidget(QLabel("Colour labels by"))
        lay.addWidget(self._colour_column, stretch=1)
        lay.addWidget(self._colour_map)
        lay.addWidget(self._colour_legend)
        second = QHBoxLayout()
        second.setContentsMargins(0, 0, 0, 0)
        second.setSpacing(SPACE_TIGHT)
        second.addWidget(QLabel("Range"))
        second.addWidget(self._colour_auto)
        second.addWidget(self._colour_lo)
        second.addWidget(QLabel("–"))
        second.addWidget(self._colour_hi)
        second.addStretch(1)
        second.addWidget(self._colour_reset)
        outer.addLayout(second)
        outer.addWidget(self._colour_status)
        self._colour_column.currentTextChanged.connect(lambda _t: self._on_colour_changed())
        self._colour_map.currentTextChanged.connect(lambda _t: self._on_colour_changed())
        self._colour_auto.toggled.connect(self._on_colour_auto)
        self._colour_lo.editingFinished.connect(self._on_colour_changed)
        self._colour_hi.editingFinished.connect(self._on_colour_changed)
        self._colour_reset.clicked.connect(lambda: self._colour_column.setCurrentText(_OWN_COLOURS))
        row.setVisible(False)
        self._colour_guard = False
        return row

    def colour_status(self) -> str:
        return self._colour_status.text()

    def _on_colour_auto(self, on: bool) -> None:
        for spin in (self._colour_lo, self._colour_hi):
            spin.setEnabled(not on)
        self._on_colour_changed()

    def _sync_colour_row(self, result: _Result) -> None:
        """Offer *Colour labels by* for a per-label result whose layer is still there."""
        columns = result.numeric_columns()
        layer = result.label_layer()
        usable = bool(columns) and layer is not None and (
            self._viewer is None or layer in self._viewer.layers)
        self._colour_row.setVisible(usable)
        if not usable:
            return
        self._colour_guard = True
        try:
            self._colour_column.clear()
            self._colour_column.addItems([_OWN_COLOURS, *columns])
            state = result.colour
            self._colour_column.setCurrentText(state["column"] if state["column"] in columns else _OWN_COLOURS)
            self._colour_map.setCurrentText(state["colormap"])
            self._colour_auto.setChecked(bool(state["auto"]))
            for spin in (self._colour_lo, self._colour_hi):
                spin.setEnabled(not state["auto"])
            if state["limits"] is not None:
                self._colour_lo.setValue(float(state["limits"][0]))
                self._colour_hi.setValue(float(state["limits"][1]))
            self._colour_legend.setPixmap(_gradient(self._colour_map.currentText()))
            if state["column"] in columns and state["limits"] is not None:
                lo, hi = state["limits"]
                self._colour_status.setText(f"“{layer.name}” coloured by {state['column']} ({lo:.4g} – {hi:.4g}).")
            else:
                self._colour_status.setText(f"Colour the {len(result.row_labels)} measured label(s) of "
                                            f"“{layer.name}” by a column.")
        finally:
            self._colour_guard = False

    def _colour_layer(self, result: _Result) -> Any:
        """The result's label layer, as a Labels layer (an Image mask is converted)."""
        from nvitk.gui.labels.visibility import ensure_labels_layer, supports_per_label_color

        layer = result.label_layer()
        if layer is None or supports_per_label_color(layer):
            return layer
        if self._viewer is None:
            raise TypeError("Per-label colours need a Labels layer.")
        labels = ensure_labels_layer(self._viewer, layer)
        result.label_ref = weakref.ref(labels)
        return labels

    def _on_colour_changed(self) -> None:
        """Colour (or give back) the labels as the row's controls say."""
        result = self._shown
        if self._colour_guard or result is None or not self._colour_row.isVisible():
            return
        from nvitk.gui.labels.visibility import (
            apply_label_value_colors,
            label_color_state,
            restore_label_color_state,
        )

        column = self._colour_column.currentText()
        colormap = self._colour_map.currentText()
        self._colour_legend.setPixmap(_gradient(colormap))
        auto = self._colour_auto.isChecked()
        result.colour.update(column="" if column == _OWN_COLOURS else column, colormap=colormap, auto=auto)
        try:
            layer = self._colour_layer(result)
            if layer is None:
                self._colour_status.setText("The measured layer is gone.")
                return
            if column == _OWN_COLOURS:
                original = _ORIGINAL_COLOURS.pop(layer, None)
                if original is not None:
                    restore_label_color_state(layer, original)
                    self._colour_status.setText(f"“{layer.name}”: its own label colours again.")
                self._row_swatches(result)
                self._colour_others(result, None, {}, colormap, None)
                return
            values = result.label_values(column)
            if layer not in _ORIGINAL_COLOURS:
                _ORIGINAL_COLOURS[layer] = label_color_state(layer)
            limits = None if auto else (self._colour_lo.value(), self._colour_hi.value())
            lo, hi = apply_label_value_colors(layer, values, colormap, limits=limits)
        except Exception as exc:  # noqa: BLE001 (a colouring must never break the window)
            self._colour_status.setText(f"Could not colour the labels: {exc}")
            return
        result.colour["limits"] = (lo, hi)
        if auto:
            self._colour_guard = True
            self._colour_lo.setValue(lo)
            self._colour_hi.setValue(hi)
            self._colour_guard = False
        from nvitk.gui.labels.visibility import layer_label_ids

        missing = len(set(layer_label_ids(layer)) - set(values))
        self._colour_status.setText(
            f"{len(values)} label(s) of “{layer.name}” coloured by {column} ({lo:.4g} – {hi:.4g})"
            + (f"; {missing} without a value in grey." if missing else ".")
        )
        self._row_swatches(result)
        self._colour_others(result, column, values, colormap, (lo, hi))

    def _colour_others(self, result: _Result, column: str | None, values: dict[int, float], colormap: str,
                       limits: tuple[float, float] | None) -> None:
        """Pass the colouring on to the result's ``on_colour`` (surfaces of the same labels...)."""
        if result.on_colour is None:
            return
        try:
            result.on_colour(column, values, colormap, limits)
        except Exception as exc:  # noqa: BLE001 (the label colouring already happened)
            self._colour_status.setText(f"{self._colour_status.text()} (Surfaces not coloured: {exc})")

    def _row_swatches(self, result: _Result) -> None:
        """A swatch of each label row's current label colour, beside its key."""
        layer = result.label_layer()
        if layer is None or not result.row_labels or result is not self._shown:
            return
        from nvitk.gui.labels.visibility import get_label_color

        for row in range(self._table.rowCount()):
            item = self._table.item(row, 0)
            if item is None or item.text() not in result.row_labels:
                continue
            try:
                item.setIcon(_swatch_icon(get_label_color(layer, result.row_labels[item.text()])))
            except Exception:  # noqa: BLE001
                continue

    def _tint_rows(self, result: _Result) -> None:
        """Give each row the tint its result asks for (``row_colours``)."""
        if not result.row_colours:
            return
        for row in range(self._table.rowCount()):
            key_item = self._table.item(row, 0)
            colour = result.row_colours.get(key_item.text()) if key_item is not None else None
            if colour is None:
                continue
            brush = QBrush(_tint(colour))
            for col in range(self._table.columnCount()):
                item = self._table.item(row, col)
                if item is not None:
                    item.setBackground(brush)

    def _drop_controls(self) -> None:
        """Remove the shown result's own controls."""
        while self._controls_layout.count():
            widget = self._controls_layout.takeAt(0).widget()
            if widget is not None:
                widget.hide()  # before un-parenting, or Qt shows it as a stray top-level window
                widget.setParent(None)
                widget.deleteLater()
        self._controls_box.setVisible(False)
        if getattr(self, "_controls_scroll", None) is not None:
            self._controls_scroll.setVisible(False)

    def _show_controls(self, result: _Result) -> None:
        """Swap in the shown result's own controls (or none)."""
        self._drop_controls()
        widget = None
        if result.controls is not None:
            try:
                widget = result.controls()
            except Exception as exc:  # noqa: BLE001 (a broken control must not hide the table)
                widget = QLabel(f"Controls unavailable: {exc}")
        if widget is not None:
            self._controls_layout.addWidget(widget)
        self._controls_box.setVisible(widget is not None)
        self._controls_scroll.setVisible(widget is not None)
        split = getattr(self, "_body_split", None)
        if widget is not None and split is not None:
            # Start the controls at their own height (at most half); the handle moves it after.
            total = sum(split.sizes())
            if total > 0:
                want = min(self._controls_box.sizeHint().height(), total // 2)
                split.setSizes([want, max(total - want, 1)])

    def add_result(
        self,
        title: str,
        payload: Mapping[Any, Any],
        *,
        subtitle: str = "",
        row_header: str = "",
        note: str = "",
        on_select: Callable[[str | None], None] | None = None,
        label_layer: Any = None,
        row_labels: Mapping[Any, int] | None = None,
        on_colour: Callable[..., None] | None = None,
        row_colours: Mapping[Any, Any] | None = None,
        controls: Callable[[], QWidget] | None = None,
    ) -> None:
        """Show *payload* and keep the previous results in the history picker.

        With *label_layer* and *row_labels* (row key -> label id), the labels can be
        coloured by any measured column; *on_colour* passes that colouring on.
        *row_colours* tints rows; *controls* builds a widget shown above the table."""
        if on_select is not None and not note:
            note = "Click a row to show it in the viewer."
        result = _Result(title, payload, subtitle=subtitle, row_header=row_header, note=note, on_select=on_select,
                         label_layer=label_layer, row_labels=row_labels, on_colour=on_colour,
                         row_colours=row_colours, controls=controls)
        self._results.insert(0, result)
        del self._results[_HISTORY_LIMIT:]
        # Repopulating fires currentIndexChanged; suppress it so rebuilding the
        # list does not count as the user picking an entry.
        self._history.blockSignals(True)
        self._history.clear()
        self._history.addItems([r.title for r in self._results])
        self._history.setCurrentIndex(0)
        self._history.blockSignals(False)
        self._show(result)

    def clear_results(self) -> None:
        """Drop every result: the history empties and the window shows no table."""
        if self._shown is not None:
            self._notify_row(self._shown, None)  # stop any highlight in the viewer
        self._results.clear()
        self._shown = None
        self._history.blockSignals(True)
        self._history.clear()
        self._history.blockSignals(False)
        self._heading.setText("")
        self._subtitle.setVisible(False)
        self._note.setVisible(False)
        self._clear_highlight.setVisible(False)
        self._colour_row.setVisible(False)
        self._table.clear()
        self._table.setRowCount(0)
        self._table.setColumnCount(0)
        self._drop_controls()
        self._filter_count.setText("")

    def current_text(self) -> str:
        """The displayed result as plain text."""
        index = max(self._history.currentIndex(), 0)
        if not self._results:
            return ""
        return self._results[min(index, len(self._results) - 1)].as_text()

    def _on_history_changed(self, index: int) -> None:
        """Show the result the user picked out of the history."""
        if 0 <= index < len(self._results):
            self._show(self._results[index])

    def _sync_plot(self) -> None:
        """Feed the shown table (as filtered) to the plot tab, when it is the one on screen."""
        if self._views.currentWidget() is not self._plot_host:
            return
        if self._plot is None:
            from nvitk.gui.analysis.plot_builder import PlotBuilder

            self._plot = PlotBuilder()
            self._plot_host_layout.addWidget(self._plot)
        try:
            frame = self.table_frame()
        except Exception:  # noqa: BLE001
            frame = None
        if frame is not None:
            self._plot.set_frame(frame)

    def _copy(self) -> None:
        """Put the displayed result on the clipboard."""
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.current_text())

    def table_frame(self) -> Any:
        """The displayed table as a DataFrame (:func:`~nvitk.gui.viz.table_export.visible_table_frame`)."""
        from nvitk.gui.viz.table_export import visible_table_frame

        return visible_table_frame(self._table, self._shown.payload if self._shown is not None else {})

    def _export(self) -> None:
        """Save the displayed table where the user picks (:func:`~nvitk.gui.viz.table_export.export_dialog`)."""
        from nvitk.gui.viz.table_export import export_dialog

        if self._shown is not None and (out := export_dialog(self, self.table_frame(), self._shown.title)):
            self._note.setText(f"Saved to {out}")
            self._note.setVisible(True)

    def _notify_row(self, result: _Result | None, key: str | None) -> None:
        """Tell *result*'s owner which row is selected (``None``: none)."""
        if result is None or result.on_select is None:
            return
        try:
            result.on_select(key)
        except Exception:  # noqa: BLE001 (a highlight must never break the window)
            pass

    def _on_row_selected(self) -> None:
        if self._filling or self._shown is None or self._shown.on_select is None:
            return
        rows = {i.row() for i in self._table.selectedItems()}
        if not rows:
            self._notify_row(self._shown, None)
            return
        item = self._table.item(min(rows), 0)
        self._notify_row(self._shown, item.text() if item is not None else None)

    def _unhighlight(self) -> None:
        self._filling = True
        self._table.clearSelection()
        self._filling = False
        self._notify_row(self._shown, None)

    def panel_closed(self) -> None:
        """A closed window leaves nothing highlighted (tabbed away, it keeps its highlight)."""
        self._notify_row(self._shown, None)

    def _show(self, result: _Result) -> None:
        """Lay *result* out in the table (and the plot tab, when it is open)."""
        self._show_table(result)
        if hasattr(self, "_views"):
            self._sync_plot()

    def _show_table(self, result: _Result) -> None:
        """Lay *result* out in the table."""
        if self._shown is not None and self._shown is not result:
            self._notify_row(self._shown, None)
        self._shown = result
        self._clear_highlight.setVisible(result.on_select is not None)
        self._filling = True
        self._heading.setText(result.title)
        self._subtitle.setText(result.subtitle)
        self._subtitle.setVisible(bool(result.subtitle))
        self._note.setText(result.note)
        self._note.setVisible(bool(result.note))

        # Sorting has to be off while filling, or rows move under the cursor as
        # they are inserted and the table ends up scrambled.
        self._table.setSortingEnabled(False)
        if _is_matrix(result.payload):
            columns = result._columns()
            self._table.setColumnCount(len(columns) + 1)
            self._table.setHorizontalHeaderLabels([result.row_header or ""] + columns)
            self._table.setRowCount(len(result.payload))
            for row, (key, values) in enumerate(result.payload.items()):
                self._table.setItem(row, 0, _item(str(key), align_left=True))
                for col, name in enumerate(columns, start=1):
                    self._table.setItem(row, col, _item(_format_value(values.get(name, ""), name)))
        else:
            self._table.setColumnCount(2)
            self._table.setHorizontalHeaderLabels(["Metric", "Value"])
            self._table.setRowCount(len(result.payload))
            for row, (key, value) in enumerate(result.payload.items()):
                self._table.setItem(row, 0, _item(str(key), align_left=True))
                self._table.setItem(row, 1, _item(_format_value(value, key)))
        self._tint_rows(result)
        self._table.setSortingEnabled(True)
        self._show_controls(result)

        # Sized to content, not stretched to fill: a 13-column metrics table
        # divided equally leaves every cell too narrow and elides the digits,
        # which is the one thing the table exists to show. Wide tables scroll.
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setStretchLastSection(True)
        self._table.clearSelection()
        self._filling = False
        self._sync_colour_row(result)
        self._row_swatches(result)
        self._apply_filters()


def _tint(colour: Any) -> QColor:
    """*colour* (a name / hex, or RGB(A) floats) as a translucent row tint."""
    if isinstance(colour, (tuple, list)):
        r, g, b = (max(0.0, min(1.0, float(c))) for c in list(colour)[:3])
        qc = QColor.fromRgbF(r, g, b)
    else:
        qc = QColor(str(colour))
    qc.setAlpha(90)
    return qc


def _item(text: str, *, align_left: bool = False) -> QTableWidgetItem:
    """A read-only table cell, numbers right-aligned so decimal points line up."""
    item = QTableWidgetItem(text)
    item.setTextAlignment(
        (Qt.AlignLeft if align_left else Qt.AlignRight) | Qt.AlignVCenter
    )
    return item


class _PanelCloseWatcher(QObject):
    """The Results dock being closed (✕, the Panels menu, its window): drop the highlight, and
    hide the panel window it popped out into when nothing else is open there."""

    def __init__(self, window: ResultsWindow, viewer: Any) -> None:
        super().__init__(window)
        self._window = window
        self._viewer = viewer

    def eventFilter(self, obj: Any, event: Any) -> bool:  # noqa: N802 (Qt naming)
        if event.type() == QEvent.Type.Close:
            self._window.panel_closed()
            QTimer.singleShot(0, self._hide_empty_window)
        return False

    def _hide_empty_window(self) -> None:
        manager = _panel_manager(self._viewer)
        dock = self._window.dock
        if manager is None or dock is None or not dock.isHidden():
            return
        home = manager.window_of(dock)
        if home is not None and not any(not d.isHidden() for d in manager.docks_in(home)):
            home.hide()


def _panel_manager(viewer: Any) -> Any:
    return getattr(viewer, "_nvitk_panel_manager", None)


def _main_window(viewer: Any) -> Any:
    try:
        return viewer.window._qt_window
    except Exception:  # noqa: BLE001 (a viewer without Qt window)
        return None


def results_dock(viewer: Any) -> QDockWidget | None:
    """The viewer's Results panel (dock + :class:`ResultsWindow`), created closed on first use.

    It is added, hidden, to the main window's right edge, so the panel manager can move it like
    any panel and a saved layout can put it back: the app creates it before restoring the layout.
    ``None`` when no Qt application is running.
    """
    if QApplication.instance() is None:
        return None
    window = getattr(viewer, _WINDOW_ATTR, None)
    if window is not None:
        try:
            window.isVisible()  # a window deleted by Qt leaves a dead wrapper
            if window.dock is not None:
                window.dock.isHidden()
                return window.dock
        except RuntimeError:
            window = None
    from nvitk.gui.core.workspace import make_panel_dock

    window = ResultsWindow()
    window._viewer = viewer
    dock = make_panel_dock(viewer, window, object_name=RESULTS_DOCK_NAME, title=RESULTS_TITLE)
    window.dock = dock
    dock.installEventFilter(_PanelCloseWatcher(window, viewer))
    # Closing its own pop-up window closes it (it reopens on demand) rather than docking it in
    # the main window, as other panels' windows do.
    dock._nvitk_close_with_window = True
    dock._nvitk_open = lambda: open_results(viewer)
    main = _main_window(viewer)
    if main is not None:
        main.addDockWidget(Qt.RightDockWidgetArea, dock)
    dock.hide()
    manager = _panel_manager(viewer)
    if manager is not None:
        manager.watch_dock(dock)
    try:
        setattr(viewer, _WINDOW_ATTR, window)
    except Exception:  # noqa: BLE001 (a viewer that rejects attributes just)
        # gets a fresh window each time, which still shows the result.
        pass
    return dock


def results_window(viewer: Any) -> ResultsWindow | None:
    """The viewer's results window (the Results panel's contents), created on first use.

    ``None`` when no Qt application is running: a headless call site should get
    the log line and nothing else rather than an exception.
    """
    dock = results_dock(viewer)
    return None if dock is None else dock.widget()


def open_results(viewer: Any) -> ResultsWindow | None:
    """Bring the Results panel on screen, always in a window of its own (never docked in the main
    window): the panel window it is in, raised, or a new one."""
    dock = results_dock(viewer)
    if dock is None:
        return None
    manager = _panel_manager(viewer)
    home = manager.window_of(dock) if manager is not None else None
    if home is not None:
        home.show()
        dock.show()
        dock.raise_()
        home.raise_()
        manager._tab_timer.start()
    elif manager is not None:
        manager.pop_out(dock)
        dock.show()
        dock.raise_()
    elif dock.isFloating() and not dock.isHidden():
        dock.raise_()
    else:
        _float_alone(viewer, dock)
    return dock.widget()


def results_home(viewer: Any) -> Any:
    """The panel window the Results panel is in once open (``None`` without a panel manager)."""
    open_results(viewer)
    manager = _panel_manager(viewer)
    dock = results_dock(viewer)
    return manager.window_of(dock) if manager is not None and dock is not None else None


def close_results(viewer: Any) -> None:
    """Close the Results panel, and the panel window it is in when nothing else is open there."""
    window = getattr(viewer, _WINDOW_ATTR, None)
    dock = getattr(window, "dock", None)
    if dock is None:
        return
    manager = _panel_manager(viewer)
    home = manager.window_of(dock) if manager is not None else None
    dock.hide()
    if home is not None and not any(not d.isHidden() for d in manager.docks_in(home)):
        home.hide()


def _float_alone(viewer: Any, dock: QDockWidget) -> None:
    """Without a panel manager: a floating window over the viewer, sized for a metrics table."""
    dock.setFloating(True)
    dock.resize(900, 460)
    main = _main_window(viewer)
    if main is not None:
        centre = main.frameGeometry().center()
        dock.move(centre.x() - 450, centre.y() - 230)
    dock.show()
    dock.raise_()


def results_button(viewer: Any) -> QToolButton:
    """A title-bar button that opens the Results window, after it was closed, too."""
    button = bar_tool_button("nvitkResultsButton", min_width=78)
    button.setText("▤  Results")
    button.setToolTip("Show the Results window (the measurement tables): a window of its own, or "
                      "wherever it was docked while open.")
    button.clicked.connect(lambda: open_results(viewer))
    return button


def show_results(
    viewer: Any,
    title: str,
    payload: Mapping[Any, Any],
    *,
    subtitle: str = "",
    row_header: str = "",
    note: str = "",
    on_select: Callable[[str | None], None] | None = None,
    label_layer: Any = None,
    row_labels: Mapping[Any, int] | None = None,
    on_colour: Callable[..., None] | None = None,
    row_colours: Mapping[Any, Any] | None = None,
    controls: Callable[[], QWidget] | None = None,
) -> str:
    """Show *payload* in the viewer's results window; return it as text.

    With *on_select*, selecting a row calls it with the row's key (and ``None``
    when the highlight should go). With *label_layer* and *row_labels* (row key ->
    label id), the window offers to colour those labels by a measured column;
    *on_colour* (see the module docstring) colours other layers along with them.
    *row_colours* (row key -> colour) tints rows; *controls* builds a widget shown above the
    table while this result is displayed.

    The text is returned rather than logged here so the caller keeps control of
    the log: every measurement already writes one line, and this must not
    duplicate it.
    """
    text = _Result(title, payload, subtitle=subtitle, row_header=row_header, note=note).as_text()
    window = results_window(viewer)
    if window is None:
        return text
    window.add_result(title, payload, subtitle=subtitle, row_header=row_header, note=note, on_select=on_select,
                      label_layer=label_layer, row_labels=row_labels, on_colour=on_colour,
                      row_colours=row_colours, controls=controls)
    open_results(viewer)
    return text


__all__ = [
    "COUNT_METRICS",
    "RESULTS_DOCK_NAME",
    "VALUE_COLORMAPS",
    "ResultsWindow",
    "close_results",
    "open_results",
    "results_button",
    "results_dock",
    "results_home",
    "results_window",
    "show_results",
]
