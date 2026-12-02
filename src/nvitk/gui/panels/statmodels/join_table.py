"""
"Join table…": bring columns from a file outside the dataset into the analysis frame.

Description
-----------
For variables that live only in a spreadsheet or a parquet for now (a reader's annotations, a
batch-corrected biomarker, a protocol flag read from DICOM headers). The dialog picks the file,
the key column, the columns and an optional prefix, and previews how many of the frame's keys it
matches; the window stores the result as a :class:`~nvitk.stats.frame_ops.JoinSpec` in the frame
recipe, so the file is re-read on every rebuild and the join is saved with the model.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nvitk.stats.frame_ops import JoinSpec, read_external_table

from .theme import COLOR_ERROR, muted_label_style

FILE_FILTER = "Tables (*.parquet *.csv *.tsv *.txt *.xlsx *.xls);;All (*)"


class JoinTableDialog(QDialog):
    """Choose a table, its key and columns; :meth:`spec` returns the resulting :class:`JoinSpec`."""

    def __init__(
        self,
        frame: pd.DataFrame | None,
        *,
        start_dir: str = "",
        spec: JoinSpec | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Join an external table")
        self.resize(520, 600)
        self._frame = frame
        self._start_dir = start_dir
        self._table: pd.DataFrame | None = None

        lay = QVBoxLayout(self)
        intro = QLabel(
            "Columns from the file are attached to every frame row with the same key (one table row "
            "per key). The file is read again on every reload, and the join is saved with the model."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(muted_label_style())
        lay.addWidget(intro)

        form = QFormLayout()
        path_row = QWidget()
        path_lay = QHBoxLayout(path_row)
        path_lay.setContentsMargins(0, 0, 0, 0)
        self._path = QLineEdit()
        self._path.setPlaceholderText("parquet, csv/tsv or xlsx")
        self._path.editingFinished.connect(self._read)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        path_lay.addWidget(self._path, stretch=1)
        path_lay.addWidget(browse)
        form.addRow("File", path_row)
        self._key = QComboBox()
        self._key.currentIndexChanged.connect(self._preview)
        form.addRow("Key column", self._key)
        self._prefix = QLineEdit()
        self._prefix.setPlaceholderText("(optional) e.g. rad_")
        form.addRow("Prefix", self._prefix)
        lay.addLayout(form)

        self._filter = QLineEdit()
        self._filter.setPlaceholderText("filter columns")
        self._filter.textChanged.connect(self._apply_filter)
        lay.addWidget(self._filter)
        self._columns = QListWidget()
        lay.addWidget(self._columns, stretch=1)
        row = QHBoxLayout()
        for text, state in (("Tick shown", Qt.Checked), ("Untick shown", Qt.Unchecked)):
            btn = QPushButton(text)
            btn.clicked.connect(lambda _=False, s=state: self._set_shown(s))
            row.addWidget(btn)
        row.addStretch(1)
        lay.addLayout(row)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        lay.addWidget(self._status)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        if spec is not None:
            self._path.setText(spec.path)
            self._prefix.setText(spec.prefix)
            self._read(preferred_key=spec.key, ticked=set(spec.columns) or None)

    # file
    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Table to join", self._start_dir or str(Path.home()), FILE_FILTER)
        if path:
            self._path.setText(path)
            self._read()

    def _read(self, *, preferred_key: str = "subject_uid", ticked: set[str] | None = None) -> None:
        path = self._path.text().strip()
        if not path:
            return
        try:
            self._table = read_external_table(path, preferred_key)
        except Exception as exc:  # noqa: BLE001
            self._table = None
            self._show_status(f"Cannot read the table: {exc}", error=True)
            return
        cols = [str(c) for c in self._table.columns]
        self._key.blockSignals(True)
        self._key.clear()
        self._key.addItems(cols)
        for candidate in (preferred_key, "subject_uid", "subject_id", "patient_id"):
            idx = self._key.findText(candidate)
            if idx >= 0:
                self._key.setCurrentIndex(idx)
                break
        self._key.blockSignals(False)
        self._columns.clear()
        for name in cols:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if ticked is None or name in ticked else Qt.Unchecked)
            self._columns.addItem(item)
        self._preview()

    def _preview(self) -> None:
        if self._table is None:
            return
        key = self._key.currentText()
        n_rows, n_cols = self._table.shape
        text = f"{n_rows} rows × {n_cols} columns."
        error = False
        if key and key in self._table.columns:
            dup = int(self._table[key].astype(str).duplicated().sum())
            if dup:
                text += f" Key {key!r} repeats in {dup} rows: a joined table needs one row per key."
                error = True
            if self._frame is not None and key in self._frame.columns:
                keys = set(self._table[key].astype(str))
                frame_keys = self._frame[key].astype(str)
                matched = int(frame_keys.isin(keys).sum())
                text += f" Matches {matched} of {len(frame_keys)} frame rows ({frame_keys[frame_keys.isin(keys)].nunique()} keys)."
            elif self._frame is not None:
                text += f" The current frame has no {key!r} column."
            else:
                text += " No frame loaded: the table will become the analysis frame."
        self._show_status(text, error=error)

    def _apply_filter(self, text: str) -> None:
        text = text.strip().lower()
        for i in range(self._columns.count()):
            item = self._columns.item(i)
            item.setHidden(bool(text) and text not in item.text().lower())

    def _set_shown(self, state) -> None:
        for i in range(self._columns.count()):
            item = self._columns.item(i)
            if not item.isHidden():
                item.setCheckState(state)

    def _show_status(self, text: str, *, error: bool = False) -> None:
        self._status.setText(text)
        self._status.setStyleSheet(f"color: {COLOR_ERROR};" if error else muted_label_style())

    # result
    def _accept(self) -> None:
        if self._table is None:
            self._show_status("Choose a readable table first.", error=True)
            return
        key = self._key.currentText()
        if not any(
            self._columns.item(i).checkState() == Qt.Checked and self._columns.item(i).text() != key
            for i in range(self._columns.count())
        ):
            self._show_status("Tick at least one column.", error=True)
            return
        self.accept()

    def spec(self) -> JoinSpec:
        key = self._key.currentText()
        ticked = [
            self._columns.item(i).text()
            for i in range(self._columns.count())
            if self._columns.item(i).checkState() == Qt.Checked and self._columns.item(i).text() != key
        ]
        everything = len(ticked) == sum(1 for i in range(self._columns.count()) if self._columns.item(i).text() != key)
        return JoinSpec(
            path=self._path.text().strip(),
            key=key or "subject_uid",
            columns=() if everything else tuple(ticked),
            prefix=self._prefix.text().strip(),
        )
