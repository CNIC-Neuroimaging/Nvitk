"""Delete measurements by criteria (Dataset setup, step 8).

Pick a measurement table, then add conditions: a column (``modality``, ``variable_id``,
``source_file``…) and the value(s) it must have. Each condition's value list shows what the table
holds under the conditions above it, with row counts, so ``modality = asl`` then ``variable_id`` lists
only the ASL variables. A row is deleted when it meets every condition; several values in one
condition (comma-separated) are alternatives.

*Preview* counts the matching rows (by modality / variable / pipeline / file); *Delete…* asks once,
copies the table to ``<dataset>/backups/`` and rewrites it (:func:`nvitk.db.prune.delete_rows`).
"""

from __future__ import annotations

import threading
from typing import Any

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from nvitk.gui.core.widgets import hint_label

#: Columns offered as conditions, most useful first (those the table has).
CONDITION_COLUMNS = ("modality", "variable_id", "pipeline_id", "source_file", "source_batch_id", "region_id",
                     "visit_id", "subject_uid", "session_id", "source_sheet", "source_column", "unit")


def _split_values(text: str) -> list[str]:
    """``"asl, t1"`` → ``["asl", "t1"]``; a value picked from the list keeps its text whole."""
    return [t.strip() for t in str(text).split(",") if t.strip()]


class _Condition(QWidget):
    """One ``column = value(s)`` row."""

    def __init__(self, owner: "MeasurementPruneWidget", columns: list[str]) -> None:
        super().__init__(owner)
        self._owner = owner
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.column = QComboBox()
        self.column.addItems(columns)
        self.value = QComboBox()
        self.value.setEditable(True)
        self.value.setInsertPolicy(QComboBox.NoInsert)
        self.value.lineEdit().setPlaceholderText("value (several: comma-separated; blank cells: leave empty)")
        self.value.setToolTip("Values this column must have. Pick from the list (row counts under the conditions "
                              "above) or type several separated by commas.")
        remove = QToolButton()
        remove.setText("✕")
        remove.setToolTip("Remove this condition")
        remove.clicked.connect(lambda: owner.remove_condition(self))
        row.addWidget(self.column, 1)
        row.addWidget(self.value, 3)
        row.addWidget(remove)
        self.column.currentIndexChanged.connect(lambda _i: owner.conditions_changed(self))
        self.value.currentTextChanged.connect(lambda _t: owner.values_changed(self))

    def values(self) -> list[str]:
        data = self.value.currentData()
        if data is not None and self.value.currentText() == self.value.itemText(self.value.currentIndex()):
            return [str(data)]
        return _split_values(self.value.currentText())


class MeasurementPruneWidget(QWidget):
    """Conditions → preview → delete (see the module docstring)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(hint_label(
            "Delete measurement rows that meet every condition below, e.g. image rows whose modality is 'as', or "
            "one variable imported by mistake. Preview first; Delete copies the table to the dataset's backups/ "
            "folder before rewriting it."))
        top = QHBoxLayout()
        self._table = QComboBox()
        self._table.setToolTip("The measurement table to delete from")
        self._table.currentIndexChanged.connect(lambda _i: self._reset_conditions())
        add = QPushButton("+ Condition")
        add.clicked.connect(lambda: self.add_condition())
        top.addWidget(self._table, 1)
        top.addWidget(add)
        lay.addLayout(top)
        self._rows = QVBoxLayout()
        self._rows.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self._rows)
        bottom = QHBoxLayout()
        self._orphans = QCheckBox("Remove variables left without rows from the catalog")
        self._orphans.setChecked(True)
        self._preview_btn = QPushButton("Preview")
        self._preview_btn.clicked.connect(self._preview)
        self._delete_btn = QPushButton("Delete…")
        self._delete_btn.clicked.connect(self._delete)
        bottom.addWidget(self._orphans)
        bottom.addStretch(1)
        bottom.addWidget(self._preview_btn)
        bottom.addWidget(self._delete_btn)
        lay.addLayout(bottom)
        self._status = hint_label("")
        self._status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self._status)
        self._conditions: list[_Condition] = []
        self._columns: list[str] = []
        self.refresh()

    # ------------------------------------------------------------------ data
    def _repo(self) -> Any:
        from nvitk.db.repo import get_repo

        return get_repo()

    def refresh(self) -> None:
        """Re-read the dataset's measurement tables (after a dataset switch)."""
        current = self._table.currentText()
        self._table.blockSignals(True)
        self._table.clear()
        try:
            from nvitk.db.prune import measurement_tables

            tables = measurement_tables(self._repo())
        except Exception as exc:  # noqa: BLE001
            tables = []
            self._status.setText(f"No dataset: {exc}")
        self._table.addItems(tables)
        idx = self._table.findText(current) if current else -1
        if idx < 0:
            idx = self._table.findText("image_measurements")
        self._table.setCurrentIndex(max(0, idx))
        self._table.blockSignals(False)
        self._reset_conditions()

    def _table_columns(self) -> list[str]:
        table = self._table.currentText()
        if not table:
            return []
        try:
            have = set(self._repo().catalog.get_table(table).columns)
        except Exception:  # noqa: BLE001
            return []
        return [c for c in CONDITION_COLUMNS if c in have]

    def _reset_conditions(self) -> None:
        for cond in list(self._conditions):
            self.remove_condition(cond, refill=False)
        self._columns = self._table_columns()
        if self._columns:
            self.add_condition("modality" if "modality" in self._columns else self._columns[0])
        self._status.setText("")

    def add_condition(self, column: str | None = None) -> _Condition | None:
        if not self._columns:
            return None
        used = {c.column.currentText() for c in self._conditions}
        cond = _Condition(self, self._columns)
        pick = column or next((c for c in self._columns if c not in used), self._columns[0])
        cond.column.blockSignals(True)
        cond.column.setCurrentText(pick)
        cond.column.blockSignals(False)
        self._conditions.append(cond)
        self._rows.addWidget(cond)
        self._fill_values(cond)
        return cond

    def remove_condition(self, cond: _Condition, *, refill: bool = True) -> None:
        if cond in self._conditions:
            self._conditions.remove(cond)
        cond.hide()
        self._rows.removeWidget(cond)
        cond.deleteLater()
        if refill:
            for other in self._conditions:
                self._fill_values(other)

    def conditions_changed(self, cond: _Condition) -> None:
        self._fill_values(cond)
        self.values_changed(cond)

    def values_changed(self, cond: _Condition) -> None:
        """Conditions below *cond* list what is left under the new values."""
        if cond not in self._conditions:
            return
        for other in self._conditions[self._conditions.index(cond) + 1:]:
            self._fill_values(other)
        self._status.setText("")

    def _fill_values(self, cond: _Condition) -> None:
        """*cond*'s value list: the column's values under the conditions above it, with row counts."""
        from nvitk.db.inventory import table_inventory
        from nvitk.db.prune import match_mask

        column = cond.column.currentText()
        above = self._conditions[: self._conditions.index(cond)] if cond in self._conditions else []
        criteria = {c.column.currentText(): c.values() for c in above if c.values()}
        keys = list(dict.fromkeys([*criteria, column]))
        kept = cond.values()
        cond.value.blockSignals(True)
        cond.value.clear()
        try:
            inv = table_inventory(self._repo(), self._table.currentText(), keys)
            if criteria:
                inv = inv[match_mask(inv, criteria)]
            counts = inv.groupby(column)["n_rows"].sum().sort_values(ascending=False)
        except Exception:  # noqa: BLE001
            counts = None
        if counts is not None:
            for value, n in counts.items():
                cond.value.addItem(f"{value or '(blank)'} — {int(n):,} rows", str(value))
        # Keep what was chosen: one listed value stays selected, anything else is typed back.
        idx = cond.value.findData(kept[0]) if len(kept) == 1 else -1
        cond.value.setCurrentIndex(idx)
        if idx < 0:
            cond.value.setEditText(", ".join(kept))
        cond.value.blockSignals(False)

    def criteria(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for cond in self._conditions:
            values = cond.values()
            if values:
                out.setdefault(cond.column.currentText(), []).extend(values)
        return out

    # ------------------------------------------------------------------ actions
    def _job(self, work: Any) -> None:
        from nvitk.gui.core.main_thread import call_on_main

        def run() -> None:
            try:
                text = work()
            except Exception as exc:  # noqa: BLE001
                text = f"Failed: {type(exc).__name__}: {exc}"
            call_on_main(self._status.setText, text)
            call_on_main(self._set_busy, False)

        self._set_busy(True)
        threading.Thread(target=run, name="nvitk-prune", daemon=True).start()

    def _set_busy(self, busy: bool) -> None:
        self._preview_btn.setEnabled(not busy)
        self._delete_btn.setEnabled(not busy)
        if not busy:
            for cond in self._conditions:
                self._fill_values(cond)

    def _preview(self) -> None:
        criteria, table = self.criteria(), self._table.currentText()
        if not criteria:
            self._status.setText("Give at least one condition a value.")
            return
        repo = self._repo()
        self._status.setText("Counting…")

        def work() -> str:
            from nvitk.db.prune import preview_delete

            return preview_delete(repo, table, criteria).summary()

        self._job(work)

    def _delete(self) -> None:
        from nvitk.db.prune import preview_delete

        criteria, table = self.criteria(), self._table.currentText()
        if not criteria:
            self._status.setText("Give at least one condition a value.")
            return
        repo = self._repo()
        try:
            preview = preview_delete(repo, table, criteria)
        except Exception as exc:  # noqa: BLE001
            self._status.setText(f"Failed: {exc}")
            return
        self._status.setText(preview.summary())
        if not preview.n_rows:
            return
        conditions = "\n".join(f"  {k} = {', '.join(v) or '(blank)'}" for k, v in criteria.items())
        answer = QMessageBox.warning(
            self, "Delete measurements",
            f"Delete {preview.n_rows:,} row(s) of {table} in\n{repo.root}\nwhere\n{conditions}\n\n"
            f"{preview.summary(limit=8)}\n\nA copy of the table is saved to the dataset's backups/ folder first; "
            "restoring means copying it back over the table.",
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if answer != QMessageBox.Yes:
            return
        orphans = self._orphans.isChecked()
        self._status.setText("Deleting…")

        def work() -> str:
            from nvitk.db.prune import delete_rows

            return delete_rows(repo, table, criteria, unregister_orphans=orphans).summary()

        self._job(work)


__all__ = ["MeasurementPruneWidget"]
