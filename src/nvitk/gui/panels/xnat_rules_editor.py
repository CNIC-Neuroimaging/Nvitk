"""Editor for the XNAT scan-mapping rules (``xnat_rules.json``), with a live tester.

The rules decide which XNAT scans an import takes and what each becomes (sequence, modality,
orientation, asset slot). Here each classifier's rules are a table, edited in place:

* the common fields are columns: rule name, the series-description pattern that must match, the
  one that must not, and the resulting sequence and modality; a pattern that does not compile
  turns red as it is typed;
* everything else a rule may carry (extractors, other match fields, other result keys) is kept
  as it is, and editable as JSON with **Edit JSON…**;
* rules are added, removed and reordered (the first rule that matches wins);
* the **tester** classifies descriptions typed one per line against the rules *as edited*
  (nothing has to be saved first) and says which rule decided each one;
* **Series no rule maps yet**: the series descriptions the dataset's XNAT refreshes met that the
  rules (as edited) leave out; select some and **Map…** to turn them into a rule;
* **Rule set…** edits a whole rule set as JSON (quality filter, experiment steps such as Dixon
  stations); **Import…** takes projects and rule sets from another ``xnat_rules.json``;
* **Save** validates the whole document and writes it to the dataset's own
  ``catalog/xnat_rules.json`` (created on the first save).
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QBrush, QColor
from qtpy.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QHeaderView,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nvitk.gui.core import design
from nvitk.gui.core.widgets import IconButton, hint_label

#: Table columns: (title, getter, setter) over one rule dict.
_FIELD = "series_description"
COLUMNS = ("Rule", "Matches (regex)", "Not matching", "Sequence", "Modality")
_REGEX_COLUMNS = (1, 2)


def _get(rule: dict[str, Any], column: int) -> str:
    if column == 0:
        return str(rule.get("name") or "")
    if column == 1:
        return str((rule.get("match") or {}).get(_FIELD, ""))
    if column == 2:
        return str((rule.get("not_match") or {}).get(_FIELD, ""))
    result = rule.get("result") or {}
    value = result.get("sequence" if column == 3 else "modality")
    return "" if value is None else str(value)


def _set(rule: dict[str, Any], column: int, text: str) -> None:
    text = str(text)
    if column == 0:
        rule["name"] = text
    elif column in (1, 2):
        key = "match" if column == 1 else "not_match"
        part = dict(rule.get(key) or {})
        if text:
            part[_FIELD] = text
        else:
            part.pop(_FIELD, None)
        if part:
            rule[key] = part
        else:
            rule.pop(key, None)
    else:
        result = dict(rule.get("result") or {})
        result["sequence" if column == 3 else "modality"] = text or None
        rule["result"] = result


def regex_error(pattern: str) -> str:
    """Why *pattern* does not compile, or ``""``."""
    try:
        re.compile(pattern)
        return ""
    except re.error as exc:
        return str(exc)


class XnatRulesEditor(QWidget):
    """Edit, test and save the XNAT classification rules."""

    #: The document was saved (path).
    saved = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._doc: dict[str, Any] = {}
        self._path: Path | None = None
        self._dirty = False
        self._filling = False
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(design.SPACE_TIGHT)

        row = QHBoxLayout()
        self._classifier = QComboBox()
        self._classifier.setToolTip("Rule set (classifier); the projects using it are listed beside it")
        self._classifier.currentIndexChanged.connect(lambda _i: self._fill())
        self._projects = hint_label("")
        row.addWidget(hint_label("Rule set"))
        row.addWidget(self._classifier)
        row.addWidget(self._projects, 1)
        for name, tip, slot in (
            ("plus", "Add a rule after the selected one", self._add),
            ("minus", "Remove the selected rule", self._remove),
            ("chevron_up", "Move the selected rule up (earlier rules win)", lambda: self._move(-1)),
            ("chevron_down", "Move the selected rule down", lambda: self._move(1)),
            ("code", "Edit the selected rule as JSON (extractors, other fields)", self._edit_json),
        ):
            button = IconButton(name, tip, icon_size=14)
            button.clicked.connect(lambda _=False, f=slot: f())
            row.addWidget(button)
        for text, tip, slot in (
            ("Rule set…", "Edit the whole rule set as JSON: quality filter, experiment steps (Dixon stations)…",
             self._edit_classifier_json),
            ("Import…", "Take the projects and rule sets of another xnat_rules.json into these rules", self._import_file),
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(lambda _=False, f=slot: f())
            row.addWidget(button)
        root.addLayout(row)

        self._table = QTableWidget(0, len(COLUMNS))
        self._table.setHorizontalHeaderLabels(list(COLUMNS))
        self._table.verticalHeader().setVisible(True)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        self._table.itemChanged.connect(self._on_item_changed)
        from nvitk.gui.core.widgets import resizable  # drag the handle under it to resize

        root.addWidget(resizable(self._table, height=240, minimum=100, pref_key="xnat_rules.table"), 1)

        urow = QHBoxLayout()
        self._unmapped_title = hint_label("Series no rule maps yet")
        urow.addWidget(self._unmapped_title, 1)
        map_button = QPushButton("Map…")
        map_button.setToolTip("Map the selected series descriptions to a sequence (adds a rule)")
        map_button.clicked.connect(self._map_selected)
        urow.addWidget(map_button)
        root.addLayout(urow)
        self._unmapped = QTableWidget(0, 3)
        self._unmapped.setHorizontalHeaderLabels(["Project", "Series description", "Scans"])
        self._unmapped.verticalHeader().setVisible(False)
        self._unmapped.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._unmapped.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._unmapped.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._unmapped.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._unmapped.doubleClicked.connect(lambda _i: self._map_selected())
        root.addWidget(resizable(self._unmapped, height=140, minimum=60, pref_key="xnat_rules.unmapped"))

        self._tester = QPlainTextEdit()
        self._tester.setPlaceholderText("Series descriptions to test, one per line (e.g.  4D flow AP)")
        self._quality = QComboBox()
        self._quality.addItems(["", "usable", "questionable", "unusable"])
        self._quality.setToolTip("Scan quality to test with (empty: unknown, which passes)")
        test = QPushButton("Test")
        test.clicked.connect(self.run_tests)
        trow = QHBoxLayout()
        from nvitk.gui.core.widgets import resizable  # drag the handle under it to resize
        trow.addWidget(resizable(self._tester, height=70, pref_key="xnat_rules.tester"), 1)
        col = QVBoxLayout()
        col.addWidget(self._quality)
        col.addWidget(test)
        col.addStretch(1)
        trow.addLayout(col)
        root.addLayout(trow)
        self._results = hint_label("")
        self._results.setTextInteractionFlags(Qt.TextSelectableByMouse)
        root.addWidget(self._results)

        row = QHBoxLayout()
        self._state = hint_label("")
        self._save = QPushButton("Save")
        self._save.clicked.connect(self.save)
        revert = QPushButton("Revert")
        revert.clicked.connect(self.reload)
        row.addWidget(self._state, 1)
        row.addWidget(revert)
        row.addWidget(self._save)
        root.addLayout(row)
        self.reload()

    # document
    def reload(self) -> None:
        """Read the current dataset's rules again (or the packaged default when it has none yet)."""
        from nvitk.db.config import xnat_rules

        self._path = xnat_rules.config_path()
        try:
            self._doc = xnat_rules.load_document()
        except Exception as exc:  # noqa: BLE001
            self._doc = xnat_rules.default_document()
            self._state.setText(f"Could not read {self._path}: {exc}; showing the packaged default.")
        current = self._classifier.currentText()
        self._classifier.blockSignals(True)
        self._classifier.clear()
        self._classifier.addItems(sorted((self._doc.get("classifiers") or {}).keys()))
        if current and self._classifier.findText(current) >= 0:
            self._classifier.setCurrentText(current)
        self._classifier.blockSignals(False)
        self._set_dirty(False)
        self._fill()

    def document(self) -> dict[str, Any]:
        """The rules document as edited (a copy)."""
        return copy.deepcopy(self._doc)

    def _rules(self) -> list[dict[str, Any]]:
        name = self._classifier.currentText()
        spec = (self._doc.get("classifiers") or {}).get(name)
        if spec is None:
            return []
        spec.setdefault("rules", [])
        return spec["rules"]

    def _set_dirty(self, dirty: bool) -> None:
        self._dirty = dirty
        where = (str(self._path) if self._path is not None
                 else "none yet: Save (or the first XNAT refresh) creates the dataset's xnat_rules.json")
        self._state.setText(("● unsaved changes — " if dirty else "") + f"Rules: {where}")
        self._save.setEnabled(dirty)
        self._fill_unmapped()

    # series no rule maps
    def _fill_unmapped(self) -> None:
        from nvitk.db.config.xnat_rules import _parse, series_seen

        try:
            rows = [r for r in series_seen(rules=_parse(self._doc)) if not r["sequence"]]
        except Exception:  # noqa: BLE001 (half-edited rules, or no dataset)
            rows = []
        self._unmapped.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate((row["project_id"], row["series_description"], str(row["count"]))):
                self._unmapped.setItem(r, c, QTableWidgetItem(value))
        total = sum(int(r["count"]) for r in rows)
        self._unmapped_title.setText(
            f"Series no rule maps yet: {len(rows)} ({total} scans) — select and Map…, then Save and refresh again"
            if rows else "Series no rule maps yet: none (refresh a project from XNAT to list its series)")

    def _map_selected(self) -> None:
        from nvitk.db.config.xnat_rules import exact_pattern, sequence_key

        picked = sorted({i.row() for i in self._unmapped.selectedIndexes()})
        if not picked:
            return
        by_project: dict[str, list[str]] = {}
        for r in picked:
            by_project.setdefault(self._unmapped.item(r, 0).text(), []).append(self._unmapped.item(r, 1).text())
        sequences = sorted({str((rule.get("result") or {}).get("sequence") or "")
                            for spec in (self._doc.get("classifiers") or {}).values() for rule in spec.get("rules") or ()}
                           | set((self._doc.get("asset_slots") or {}).keys()) - {""})
        dialog = QDialog(self)
        dialog.setWindowTitle("Map series to a sequence")
        form = QFormLayout(dialog)
        names = [d for ds in by_project.values() for d in ds]
        form.addRow(hint_label("\n".join(names[:12]) + (f"\n… and {len(names) - 12} more" if len(names) > 12 else "")))
        sequence = QComboBox()
        sequence.setEditable(True)
        sequence.addItems(sequences)
        sequence.setCurrentText("")
        sequence.lineEdit().setPlaceholderText("e.g. T1, TOF, 4DFLOW_AP")
        modality = QComboBox()
        modality.setEditable(True)
        modality.addItems(["mri", "t1", "t2", "flair", "tof", "4dflow", "swi", "qsm", "fmri", "dwi", "asl", "ct", "pt"])
        name = QLineEdit()
        name.setPlaceholderText("rule name (default: the sequence)")
        form.addRow("Sequence", sequence)
        form.addRow("Modality", modality)
        form.addRow("Rule name", name)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        design.apply_theme(dialog)
        if not dialog.exec():
            return
        seq = sequence_key(sequence.currentText())
        if not seq:
            QMessageBox.warning(self, "Not mapped", "Give the sequence a name.")
            return
        classifiers = self._doc.setdefault("classifiers", {})
        default = str(self._doc.get("default_classifier") or "") or next(iter(classifiers), "default")
        for project, descriptions in by_project.items():
            target = str(((self._doc.get("projects") or {}).get(project) or {}).get("classifier") or default)
            spec = classifiers.setdefault(target, {"quality": {"accept": ["usable"], "strip": False}, "rules": []})
            spec.setdefault("rules", []).append({
                "name": name.text().strip() or seq,
                "match": {_FIELD: exact_pattern(descriptions)},
                "result": {"modality": modality.currentText().strip().lower() or seq.lower(), "orientation": None,
                           "sequence": seq},
            })
            self._classifier.setCurrentText(target)
        self._fill()
        self._set_dirty(True)

    def _edit_classifier_json(self) -> None:
        name = self._classifier.currentText()
        classifiers = self._doc.setdefault("classifiers", {})
        if not name:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Rule set: {name}")
        lay = QVBoxLayout(dialog)
        lay.addWidget(hint_label("The whole rule set: 'quality' (accepted qualities), 'rules', and 'experiment' "
                                 "steps that need every scan of a session (e.g. Dixon stations)."))
        text = QPlainTextEdit(json.dumps(classifiers.get(name) or {}, indent=2, ensure_ascii=False))
        text.setMinimumSize(560, 420)
        lay.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        lay.addWidget(buttons)
        design.apply_theme(dialog)
        while dialog.exec():
            try:
                value = json.loads(text.toPlainText())
                if not isinstance(value, dict):
                    raise ValueError("a rule set is a JSON object")
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(dialog, "Not valid", str(exc))
                continue
            classifiers[name] = value
            self._fill()
            self._set_dirty(True)
            break

    def _import_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "XNAT rules to import", "", "JSON (*.json)")
        if not path:
            return
        try:
            other = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(other, dict):
                raise ValueError("not a JSON object")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Not imported", f"{path}: {exc}")
            return
        merge_rules(self._doc, other)
        current = self._classifier.currentText()
        self._classifier.blockSignals(True)
        self._classifier.clear()
        self._classifier.addItems(sorted((self._doc.get("classifiers") or {}).keys()))
        if current and self._classifier.findText(current) >= 0:
            self._classifier.setCurrentText(current)
        self._classifier.blockSignals(False)
        self._fill()
        self._set_dirty(True)

    # table
    def _fill(self) -> None:
        rules = self._rules()
        users = [pid for pid, spec in (self._doc.get("projects") or {}).items()
                 if spec.get("classifier") == self._classifier.currentText()]
        self._projects.setText(("used by " + ", ".join(users)) if users else "used by no project")
        self._filling = True
        self._table.setRowCount(len(rules))
        for r, rule in enumerate(rules):
            for c in range(len(COLUMNS)):
                item = QTableWidgetItem(_get(rule, c))
                extra = sorted(set(rule.get("extract") or {}) | (set(rule.get("match") or {}) - {_FIELD}))
                if c == 0 and extra:
                    item.setToolTip("Also: " + ", ".join(extra) + " (Edit JSON… to change)")
                self._table.setItem(r, c, item)
                self._mark(item, c)
        self._filling = False

    def _mark(self, item: QTableWidgetItem, column: int) -> None:
        if column not in _REGEX_COLUMNS:
            return
        error = regex_error(item.text())
        item.setForeground(QBrush(QColor(design.accent("red") if error else design.COLOR_TEXT)))
        if error:
            item.setToolTip(f"Not a valid regular expression: {error}")

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._filling:
            return
        rules = self._rules()
        if item.row() >= len(rules):
            return
        _set(rules[item.row()], item.column(), item.text())
        self._filling = True
        self._mark(item, item.column())
        self._filling = False
        self._set_dirty(True)

    def _selected(self) -> int:
        rows = self._table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def _add(self) -> None:
        rules = self._rules()
        at = self._selected() + 1 if self._selected() >= 0 else len(rules)
        rules.insert(at, {"name": "New rule", "match": {_FIELD: ""}, "result": {"modality": "mri", "sequence": "NEW"}})
        self._fill()
        self._table.selectRow(at)
        self._set_dirty(True)

    def _remove(self) -> None:
        row = self._selected()
        rules = self._rules()
        if 0 <= row < len(rules):
            del rules[row]
            self._fill()
            self._set_dirty(True)

    def _move(self, delta: int) -> None:
        row = self._selected()
        rules = self._rules()
        target = row + delta
        if 0 <= row < len(rules) and 0 <= target < len(rules):
            rules[row], rules[target] = rules[target], rules[row]
            self._fill()
            self._table.selectRow(target)
            self._set_dirty(True)

    def _edit_json(self) -> None:
        row = self._selected()
        rules = self._rules()
        if not 0 <= row < len(rules):
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Rule: {rules[row].get('name', '')}")
        lay = QVBoxLayout(dialog)
        text = QPlainTextEdit(json.dumps(rules[row], indent=2, ensure_ascii=False))
        text.setMinimumSize(520, 380)
        lay.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        lay.addWidget(buttons)
        design.apply_theme(dialog)
        while dialog.exec():
            try:
                value = json.loads(text.toPlainText())
                if not isinstance(value, dict):
                    raise ValueError("a rule is a JSON object")
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(dialog, "Not valid", str(exc))
                continue
            rules[row] = value
            self._fill()
            self._table.selectRow(row)
            self._set_dirty(True)
            break

    # testing
    def classify(self, description: str, quality: str | None = None) -> tuple[dict[str, Any] | None, str, int]:
        """(result, rule name, rule index) for *description* under the edited rules."""
        from nvitk.db.config.xnat_rules import _parse

        rules = _parse(self._doc)
        classifier = rules.classifiers.get(self._classifier.currentText())
        if classifier is None:
            return None, "", -1
        scan = {_FIELD: description, "quality": quality}
        for i, rule in enumerate(classifier.rules):
            if not classifier.quality_ok(quality) and not rule.ignore_quality:
                continue
            try:
                result = rule.apply(scan)
            except Exception:  # noqa: BLE001 (a half-typed rule)
                continue
            if result is not None:
                return result, rule.name, i
        return None, "", -1

    def run_tests(self) -> list[str]:
        """Classify every line of the tester; returns (and shows) one line of text each."""
        from nvitk.db.config.xnat_rules import _parse

        lines = [ln for ln in self._tester.toPlainText().splitlines() if ln.strip()]
        quality = self._quality.currentText() or None
        out = []
        try:
            rules = _parse(self._doc)
        except Exception as exc:  # noqa: BLE001
            self._results.setText(f"The rules do not parse: {exc}")
            return []
        hit_rows = []
        for line in lines:
            result, name, index = self.classify(line, quality)
            if result is None:
                out.append(f"{line}  →  no rule (not imported)")
                continue
            sequence = result.get("sequence")
            slot = rules.asset_slot(str(sequence)) if sequence else "—"
            out.append(f"{line}  →  {sequence or result}  · slot {slot} · rule {index + 1} “{name}”")
            hit_rows.append(index)
        self._results.setText("\n".join(out))
        if hit_rows:
            self._table.selectRow(hit_rows[-1])
        return out

    # saving
    def save(self) -> Path | None:
        """Validate and write the document as the dataset's ``xnat_rules.json``; returns the path."""
        from nvitk.db.config import xnat_rules

        try:
            target = xnat_rules.save_document(self._doc)
        except ValueError as exc:
            QMessageBox.warning(self, "Rules not saved", f"Fix these first:\n\n{exc}")
            return None
        self._path = target
        self._set_dirty(False)
        self.saved.emit(str(target))
        return target


def merge_rules(doc: dict[str, Any], other: dict[str, Any]) -> None:
    """Take *other*'s projects, rule sets, visit labels, aliases, slots and pipeline resources into
    *doc* (same names: *other*'s win), and its default rule set when *doc* has no rules yet."""
    for key in ("projects", "classifiers", "visit_labels", "sequence_aliases", "asset_slots",
                "asset_slot_labels", "pipeline_resources"):
        if isinstance(other.get(key), dict):
            doc.setdefault(key, {}).update(copy.deepcopy(other[key]))
    if other.get("pipeline_filter_slots"):
        slots = list(doc.get("pipeline_filter_slots") or [])
        doc["pipeline_filter_slots"] = slots + [s for s in other["pipeline_filter_slots"] if s not in slots]
    has_rules = any((spec or {}).get("rules") for name, spec in (doc.get("classifiers") or {}).items()
                    if name not in (other.get("classifiers") or {}))
    if other.get("default_classifier") and not has_rules:
        doc["default_classifier"] = other["default_classifier"]
    if other.get("default_visit_label") and not doc.get("default_visit_label"):
        doc["default_visit_label"] = other["default_visit_label"]
    # An empty rule set nothing uses any more is dropped.
    used = {str((p or {}).get("classifier")) for p in (doc.get("projects") or {}).values()} | {str(doc.get("default_classifier"))}
    for name in [n for n, spec in (doc.get("classifiers") or {}).items() if not (spec or {}).get("rules") and n not in used]:
        del doc["classifiers"][name]


__all__ = ["COLUMNS", "XnatRulesEditor", "merge_rules", "regex_error"]
