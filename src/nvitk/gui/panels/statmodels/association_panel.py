"""
Association panel form: predictor domains × outcomes, covariate rules, one FDR correction.

Description
-----------
The form for :mod:`nvitk.stats.association_panel`. A panel is many models, so it is written the way
it is thought about rather than one combo box per cell: domains and outcome groups are short text
blocks (``Flow: fl_TCBF, fl_ICA_flow``), the marker-specific adjustments are rules
(``fl_* -> hematocrit, fl_protocol16``), and an "Insert columns…" picker fills names in without
typing them. The window runs the panel off the GUI thread and shows its heatmap, forest and tables;
any cell can then be reopened as a single model.
"""

from __future__ import annotations

# Dependencies
import time

import pandas as pd
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nvitk.core.logger import Logger
from nvitk.stats.association_panel import (
    ENGINES,
    FDR_SCOPES,
    PanelSpec,
    format_groups,
    format_rules,
    parse_groups,
    parse_rules,
)

from .theme import COLOR_ERROR, muted_label_style

log = Logger()

SE_ITEMS: tuple[tuple[str, str], ...] = (
    ("HC3 — heteroscedasticity-robust", "HC3"),
    ("classical", ""),
    ("HC1", "HC1"),
    ("cluster-robust (by column)", "cluster"),
)

_DOMAINS_PLACEHOLDER = (
    "One domain per line — Name: columns\n"
    "Flow: fl_TCBF, fl_ICA_flow, fl_BA_flow\n"
    "Pulsatility: fl_art_pi, fl_MCA_pi\n"
    "Anatomy (TOF): tof_ICA_tort, tof_BA_diam"
)
_OUTCOMES_PLACEHOLDER = (
    "Outcomes, optionally grouped the same way\n"
    "Perfusion: cbf_ctx, asl_mca_cbf\n"
    "Transit: att_ctx, asl_mca_att"
)
_RULES_PLACEHOLDER = (
    "Extra covariates by pattern (optional)\n"
    "fl_* -> hematocrit, fl_protocol16\n"
    "fl_pwv*, fl_pitc*, fl_damp* -> heart_rate\n"
    "outcome: hippo_vol, wmh_vol -> etiv\n"
    "fl_* => in_flow      (rows must have in_flow true)"
)


class ColumnPickerDialog(QDialog):
    """A filterable, checkable list of the frame's columns."""

    def __init__(self, columns: list[str], *, title: str = "Insert columns", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(380, 520)
        lay = QVBoxLayout(self)
        self._filter = QLineEdit()
        self._filter.setPlaceholderText("filter (substring; * and ? work as wildcards)")
        self._filter.textChanged.connect(self._apply_filter)
        lay.addWidget(self._filter)
        self._list = QListWidget()
        for name in columns:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            self._list.addItem(item)
        self._list.itemDoubleClicked.connect(
            lambda it: it.setCheckState(Qt.Unchecked if it.checkState() == Qt.Checked else Qt.Checked)
        )
        lay.addWidget(self._list, stretch=1)
        row = QHBoxLayout()
        tick = QPushButton("Tick shown")
        tick.clicked.connect(lambda: self._set_shown(Qt.Checked))
        untick = QPushButton("Untick shown")
        untick.clicked.connect(lambda: self._set_shown(Qt.Unchecked))
        row.addWidget(tick)
        row.addWidget(untick)
        row.addStretch(1)
        lay.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _apply_filter(self, text: str) -> None:
        import fnmatch

        text = text.strip().lower()
        pattern = text if any(ch in text for ch in "*?") else f"*{text}*"
        for i in range(self._list.count()):
            item = self._list.item(i)
            item.setHidden(bool(text) and not fnmatch.fnmatchcase(item.text().lower(), pattern))

    def _set_shown(self, state) -> None:
        for i in range(self._list.count()):
            item = self._list.item(i)
            if not item.isHidden():
                item.setCheckState(state)

    def selected(self) -> list[str]:
        return [
            self._list.item(i).text()
            for i in range(self._list.count())
            if self._list.item(i).checkState() == Qt.Checked
        ]


class PanelFormPanel(QGroupBox):
    """
    Domains / outcomes / covariates / rules editors, model options and run controls.

    Signals
    -------
    runRequested(PanelSpec)
        Run was pressed and the text blocks parsed.
    cancelRequested
        Cancel was pressed during a run.
    """

    runRequested = Signal(object)
    cancelRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Association panel", parent)
        self._columns: list[str] = []
        self._started_at: float | None = None
        from nvitk.gui.core.widgets import resizable  # drag the handle under it to resize

        lay = QVBoxLayout(self)
        form = QFormLayout()

        self._name = QLineEdit()
        self._name.setPlaceholderText("(optional) shown in the figure title, e.g. H I · macro → micro")
        form.addRow("Name", self._name)

        self._domains = QPlainTextEdit()
        self._domains.setPlaceholderText(_DOMAINS_PLACEHOLDER)
        self._domains.setToolTip(
            "Predictors, one domain per line as 'Domain: col, col, …'. Each predictor is fitted "
            "against each outcome on its own (with the covariates), and the domains label the rows "
            "of the heatmap and can be the scope of the FDR correction."
        )
        form.addRow(self._with_picker("Predictors", self._domains, "domains", resizable))

        self._outcomes = QPlainTextEdit()
        self._outcomes.setPlaceholderText(_OUTCOMES_PLACEHOLDER)
        self._outcomes.setToolTip(
            "Outcomes, comma separated; optional groups ('Perfusion: a, b') are separated by a rule "
            "in the heatmap. With the auto engine, a 0/1 outcome gets a logistic model."
        )
        form.addRow(self._with_picker("Outcomes", self._outcomes, "outcomes", resizable))

        self._covariates = QLineEdit()
        self._covariates.setPlaceholderText("age, sex")
        self._covariates.setToolTip(
            "Adjusted for in every cell. A cell never adjusts for its own predictor or outcome, so "
            "'age' can be both a covariate and a predictor of a risk-factor panel."
        )
        cov_row = QWidget()
        cov_lay = QHBoxLayout(cov_row)
        cov_lay.setContentsMargins(0, 0, 0, 0)
        cov_lay.addWidget(self._covariates, stretch=1)
        btn_cov = QPushButton("…")
        btn_cov.setToolTip("Pick covariates from the frame's columns.")
        btn_cov.clicked.connect(self._pick_covariates)
        cov_lay.addWidget(btn_cov)
        form.addRow("Covariates", cov_row)

        self._rules = QPlainTextEdit()
        self._rules.setPlaceholderText(_RULES_PLACEHOLDER)
        self._rules.setToolTip(
            "One rule per line. 'patterns -> covariates' adds covariates to every cell whose "
            "predictor or outcome matches a pattern (globs: fl_*, fl_pwv*). Prefix the line with "
            "'predictor:' or 'outcome:' to match one side only. 'patterns => column' keeps only rows "
            "where that indicator is set (> 0 / True) for the matching cells — e.g. only the 4D-flow "
            "cohort for 4D-flow markers — without filtering the frame for the rest of the panel."
        )
        form.addRow("Rules", resizable(self._rules, height=80, pref_key="panel.rules"))

        self._modifier = QComboBox()
        self._modifier.setToolTip(
            "Effect modification: each cell fits outcome ~ predictor × modifier + covariates and "
            "reports the interaction term (e.g. apoe4). Leave empty for plain associations."
        )
        form.addRow("Modifier", self._modifier)

        self._engine = QComboBox()
        for key, label in ENGINES.items():
            self._engine.addItem(label, key)
        form.addRow("Engine", self._engine)

        self._standardize = QCheckBox("Standardize (β per SD; logistic: OR per SD)")
        self._standardize.setChecked(True)
        self._standardize.setToolTip(
            "Z-score every continuous column of each cell on that cell's complete-case rows. Binary "
            "columns (sex, a 0/1 finding) stay 0/1, and a binary outcome is never scaled."
        )
        form.addRow("Scale", self._standardize)

        se_row = QWidget()
        se_lay = QHBoxLayout(se_row)
        se_lay.setContentsMargins(0, 0, 0, 0)
        self._se = QComboBox()
        for label, key in SE_ITEMS:
            self._se.addItem(label, key)
        self._se.currentIndexChanged.connect(self._sync_cluster)
        self._cluster = QComboBox()
        self._cluster.setToolTip("Rows sharing a value are one cluster (subject_uid when both sides are pooled).")
        se_lay.addWidget(self._se, stretch=1)
        se_lay.addWidget(self._cluster, stretch=1)
        form.addRow("Std. errors", se_row)

        self._fdr = QComboBox()
        for key, label in FDR_SCOPES.items():
            self._fdr.addItem(f"Benjamini-Hochberg, {label}", key)
        form.addRow("FDR", self._fdr)
        lay.addLayout(form)

        self._hint = QLabel(
            "Each cell is the single model outcome ~ predictor + covariates; double-click a row of "
            "the Hits or All cells table to open that cell as an editable model."
        )
        self._hint.setWordWrap(True)
        self._hint.setStyleSheet(muted_label_style())
        lay.addWidget(self._hint)

        self._error = QLabel("")
        self._error.setWordWrap(True)
        self._error.setStyleSheet(f"color: {COLOR_ERROR}; font-weight: normal;")
        self._error.setVisible(False)
        lay.addWidget(self._error)

        run_row = QHBoxLayout()
        self._btn_run = QPushButton("Run panel")
        self._btn_run.clicked.connect(self._on_run)
        self._btn_cancel = QPushButton("Cancel")
        self._btn_cancel.setEnabled(False)
        self._btn_cancel.clicked.connect(self.cancelRequested.emit)
        self._cells = QLabel("")
        self._cells.setStyleSheet(muted_label_style())
        run_row.addWidget(self._btn_run)
        run_row.addWidget(self._btn_cancel)
        run_row.addWidget(self._cells)
        run_row.addStretch(1)
        lay.addLayout(run_row)
        for editor in (self._domains, self._outcomes):
            editor.textChanged.connect(self._update_cell_count)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        lay.addWidget(self._progress)
        lay.addStretch(1)
        self._sync_cluster()

    # layout helpers
    def _with_picker(self, label: str, editor: QPlainTextEdit, key: str, resizable) -> QWidget:
        box = QWidget()
        box_lay = QVBoxLayout(box)
        box_lay.setContentsMargins(0, 0, 0, 0)
        head = QHBoxLayout()
        head.addWidget(QLabel(label))
        head.addStretch(1)
        btn = QPushButton("Insert columns…")
        btn.setToolTip("Pick columns and insert them at the cursor, comma separated.")
        btn.clicked.connect(lambda: self._insert_columns(editor))
        head.addWidget(btn)
        box_lay.addLayout(head)
        box_lay.addWidget(resizable(editor, height=96, pref_key=f"panel.{key}"))
        return box

    def _pick(self, title: str) -> list[str]:
        if not self._columns:
            self.set_error("Load data first: the picker lists the frame's columns.")
            return []
        dialog = ColumnPickerDialog(self._columns, title=title, parent=self)
        return dialog.selected() if dialog.exec() == QDialog.Accepted else []

    def _insert_columns(self, editor: QPlainTextEdit) -> None:
        names = self._pick("Insert columns")
        if names:
            cursor = editor.textCursor()
            before = editor.toPlainText()[: cursor.position()].rstrip(" ")
            sep = "" if not before or before.endswith((":", ",", "\n")) else ", "
            cursor.insertText(sep + ", ".join(names))
            editor.setTextCursor(cursor)

    def _pick_covariates(self) -> None:
        names = self._pick("Covariates")
        if names:
            current = [c.strip() for c in self._covariates.text().split(",") if c.strip()]
            self._covariates.setText(", ".join(dict.fromkeys([*current, *names])))

    def _sync_cluster(self) -> None:
        self._cluster.setVisible(str(self._se.currentData() or "") == "cluster")

    def _update_cell_count(self) -> None:
        try:
            n_x = sum(len(c) for _, c in parse_groups(self._domains.toPlainText()))
            n_y = sum(len(c) for _, c in parse_groups(self._outcomes.toPlainText()))
        except Exception:  # noqa: BLE001
            self._cells.setText("")
            return
        self._cells.setText(f"{n_x} × {n_y} = {n_x * n_y} cells" if n_x and n_y else "")

    # columns
    def set_columns(self, df: pd.DataFrame | None) -> None:
        """Repopulate the modifier / cluster combos and the pickers from *df*."""
        self._columns = [] if df is None else [str(c) for c in df.columns]
        for combo, preferred in ((self._modifier, ()), (self._cluster, ("subject_uid",))):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            if combo is self._modifier:
                combo.addItem("")
            for name in self._columns:
                combo.addItem(name)
            idx = combo.findText(current)
            if idx < 0:
                for candidate in preferred:
                    idx = combo.findText(candidate)
                    if idx >= 0:
                        break
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.blockSignals(False)

    # spec round-trip
    def spec(self) -> PanelSpec:
        """The panel described by the form; raises ``ValueError`` on a malformed rule."""
        return PanelSpec(
            name=self._name.text().strip(),
            domains=parse_groups(self._domains.toPlainText()),
            outcomes=parse_groups(self._outcomes.toPlainText()),
            covariates=tuple(c.strip() for c in self._covariates.text().replace(";", ",").split(",") if c.strip()),
            rules=parse_rules(self._rules.toPlainText()),
            modifier=self._modifier.currentText().strip(),
            engine=str(self._engine.currentData() or "auto"),
            standardize=self._standardize.isChecked(),
            robust=str(self._se.currentData() or ""),
            cluster=self._cluster.currentText().strip(),
            fdr_scope=str(self._fdr.currentData() or "panel"),
        )

    def apply_spec(self, spec: PanelSpec) -> None:
        """Load *spec* into the form (columns missing from the current frame are kept as text)."""
        self._name.setText(spec.name)
        self._domains.setPlainText(format_groups(spec.domains))
        self._outcomes.setPlainText(format_groups(spec.outcomes))
        self._covariates.setText(", ".join(spec.covariates))
        self._rules.setPlainText(format_rules(spec.rules))
        for combo, value in ((self._modifier, spec.modifier), (self._cluster, spec.cluster)):
            idx = combo.findText(value)
            if idx < 0 and value:
                combo.addItem(value)
                idx = combo.findText(value)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        for combo, value in ((self._engine, spec.engine), (self._se, spec.robust), (self._fdr, spec.fdr_scope)):
            idx = combo.findData(value)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        self._standardize.setChecked(bool(spec.standardize))
        self._sync_cluster()

    # run lifecycle
    def _on_run(self) -> None:
        try:
            spec = self.spec()
        except ValueError as exc:
            self.set_error(str(exc))
            return
        self.set_error("")
        self.runRequested.emit(spec)

    def set_error(self, message: str) -> None:
        self._error.setText(message)
        self._error.setVisible(bool(message))

    def set_running(self, running: bool) -> None:
        self._btn_run.setEnabled(not running)
        self._btn_cancel.setEnabled(running)
        self._progress.setVisible(running)
        if running:
            self._started_at = time.monotonic()
            self._progress.setRange(0, 0)
            self._progress.setFormat("starting…")
        else:
            self._started_at = None
            self._progress.setRange(0, 100)
            self._progress.setValue(0)

    def set_progress(self, done: int, total: int) -> None:
        if total <= 0:
            return
        self._progress.setRange(0, total)
        self._progress.setValue(done)
        text = f"{done} / {total} cells"
        if self._started_at is not None and done >= 10 and done < total:
            remaining = (time.monotonic() - self._started_at) / done * (total - done)
            text += f"  ·  ~{remaining:.0f} s left"
        self._progress.setFormat(text)
