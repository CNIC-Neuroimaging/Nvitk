"""The pipeline form of the Tools panel: pick a preset or stages, subjects and folders, then Run.

The pipelines are cohort CLIs that read and write folders, so the form builds their command line:
``--stages`` from the checked stages, ``--subjects``, the folder options, where to run and on
which device. Every other option of the CLI sits, with its default, in a collapsed "Advanced
options" section.
"""

from __future__ import annotations

import importlib
from typing import Any

import click
from click.core import UNSET as CLICK_UNSET
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from nvitk.gui.core.design import COLOR_MUTED, FONT_S, clear_layout
from nvitk.gui.pipeline.stages import FOLDER_LABELS, PipelineDef, pipeline_def_for_script

PIPELINE_FORM_SCROLL_MIN = 120
_CUSTOM = "Custom"


def _muted(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(f"color: {COLOR_MUTED}; font-size: {FONT_S}px;")
    return label


def _form() -> QFormLayout:
    """A form whose rows wrap under their label when the dock is narrow."""
    form = QFormLayout()
    form.setRowWrapPolicy(QFormLayout.WrapLongRows)
    form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    form.setContentsMargins(0, 0, 0, 0)
    form.setVerticalSpacing(4)
    return form


def _path_row(edit: QLineEdit, *, directory: bool = True) -> QWidget:
    """*edit* with a browse button."""
    row = QWidget()
    h = QHBoxLayout(row)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(4)
    edit.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
    edit.setMinimumWidth(60)
    h.addWidget(edit, 1)
    browse = QPushButton("…")
    browse.setFixedWidth(28)

    def pick() -> None:
        if directory:
            path = QFileDialog.getExistingDirectory(None, "Select folder", edit.text())
        else:
            path, _ = QFileDialog.getOpenFileName(None, "Select file", edit.text())
        if path:
            edit.setText(path)

    browse.clicked.connect(pick)
    h.addWidget(browse)
    return row


def _load_click_command(entry: str) -> click.Command | None:
    """The Click command at ``module:function`` *entry*."""
    mod_name, attr = entry.split(":", 1)
    obj = getattr(importlib.import_module(mod_name), attr, None)
    return obj if isinstance(obj, click.Command) else None


def _long_flag(param: click.Parameter) -> str:
    longs = [o for o in getattr(param, "opts", ()) if o.startswith("--")]
    return max(longs, key=len) if longs else f"--{param.name.replace('_', '-')}"


class _Option:
    """One Advanced-section CLI option and the widget holding its value."""

    def __init__(self, param: click.Option, widget: QWidget) -> None:
        self.param = param
        self.widget = widget

    def argv(self) -> list[str]:
        """The tokens for this option, or ``[]`` when it is left at its default."""
        p, w = self.param, self.widget
        if isinstance(w, QCheckBox):
            default = bool(p.default) if p.default not in (None, CLICK_UNSET) else False
            if w.isChecked() == default:
                return []
            if p.is_flag and p.secondary_opts:
                return [p.opts[-1] if w.isChecked() else p.secondary_opts[-1]]
            return [_long_flag(p)] if w.isChecked() else []
        text = w.currentText() if isinstance(w, QComboBox) else w.text().strip()
        default = "" if p.default in (None, CLICK_UNSET) else str(p.default)
        if not text or text == default:
            return []
        return [_long_flag(p), text]


class PipelineForm(QGroupBox):
    """Stages, subjects, folders and run settings of one pipeline CLI."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Pipeline", parent)
        self._script = ""
        self._def: PipelineDef | None = None
        self._stage_boxes: dict[str, QCheckBox] = {}
        self._folders: dict[str, QLineEdit] = {}
        self._options: list[_Option] = []
        self._hint = _muted("Select a pipeline.")
        self._content = QWidget()
        self._content.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._layout = QVBoxLayout(self._content)
        self._layout.setContentsMargins(0, 0, 4, 0)
        self._layout.setSpacing(8)
        self._layout.setAlignment(Qt.AlignTop)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QScrollArea.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setMinimumHeight(PIPELINE_FORM_SCROLL_MIN)
        self._scroll.setWidget(self._content)
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)
        root.addWidget(self._hint)
        root.addWidget(self._scroll, stretch=1)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

    # Dock hooks

    def set_viewer(self, viewer: Any | None) -> None:
        """Pipelines read folders, not layers: nothing to bind."""

    def refresh_layer_combos(self) -> None:
        """Pipelines read folders, not layers: nothing to refresh."""

    def set_expanded(self, expanded: bool) -> None:
        """Fill the dock height while shown; collapse when hidden."""
        policy = QSizePolicy.Expanding if expanded else QSizePolicy.Maximum
        self.setSizePolicy(QSizePolicy.Preferred, policy)
        self._scroll.setSizePolicy(QSizePolicy.Preferred, policy)
        self._scroll.setMinimumHeight(PIPELINE_FORM_SCROLL_MIN if expanded else 0)
        self._scroll.setMaximumHeight(16777215 if expanded else 200)

    # Building

    def set_script(self, script_name: str) -> None:
        """Show the form of pipeline CLI *script_name*."""
        if script_name == self._script:
            return
        self._script = script_name
        clear_layout(self._layout)
        self._stage_boxes.clear()
        self._folders.clear()
        self._options.clear()
        self._def = pipeline_def_for_script(script_name) if script_name else None
        if self._def is None:
            self._hint.setText(f"No pipeline definition for {script_name!r}." if script_name else "Select a pipeline.")
            return
        self._hint.setText(f"{self._def.title}: choose what to run, on which subjects, and press Run.")
        self._build_stages(self._def)
        self._build_inputs(self._def)
        self._build_run_settings()
        self._build_advanced(self._def)

    def _build_stages(self, pdef: PipelineDef) -> None:
        box = QGroupBox("Stages")
        v = QVBoxLayout(box)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(2)
        self._preset = QComboBox()
        self._preset.addItems([*pdef.presets, _CUSTOM])
        self._preset.currentTextChanged.connect(self._apply_preset)
        row = QFormLayout()
        row.setContentsMargins(0, 0, 0, 4)
        row.addRow("Run:", self._preset)
        v.addLayout(row)
        for title, stages in pdef.groups:
            if len(pdef.groups) > 1:
                header = QLabel(title)
                header.setStyleSheet("font-weight: bold; margin-top: 4px;")
                v.addWidget(header)
            for stage in stages:
                cb = QCheckBox(f"{stage.number}  {stage.label}".replace("&", "&&"))
                cb.setToolTip(stage.description)
                cb.toggled.connect(self._on_stage_toggled)
                v.addWidget(cb)
                self._stage_boxes[stage.id] = cb
        self._layout.addWidget(box)
        self._apply_preset(self._preset.currentText())

    def _build_inputs(self, pdef: PipelineDef) -> None:
        box = QGroupBox("Subjects and folders")
        form = _form()
        box.setLayout(form)
        form.setContentsMargins(8, 6, 8, 6)
        self._subjects = QLineEdit()
        self._subjects.setPlaceholderText("all subjects in the input folder")
        self._subjects.setToolTip("Comma-separated subject ids.")
        form.addRow("Subjects:", self._subjects)
        self._source_xnat = QRadioButton("XNAT")
        if pdef.source_option:
            folders = QRadioButton("Folders")
            folders.setChecked(True)
            group = QButtonGroup(box)
            group.addButton(folders)
            group.addButton(self._source_xnat)
            src = QWidget()
            h = QHBoxLayout(src)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(folders)
            h.addWidget(self._source_xnat)
            h.addStretch(1)
            form.addRow("Images from:", src)
        for role, _flag in pdef.folders.items():
            edit = QLineEdit()
            edit.setPlaceholderText("configured default")
            form.addRow(f"{FOLDER_LABELS[role]}:", _path_row(edit))
            self._folders[role] = edit
        self._layout.addWidget(box)

    def _build_run_settings(self) -> None:
        box = QGroupBox("Run")
        form = _form()
        box.setLayout(form)
        form.setContentsMargins(8, 6, 8, 6)
        self._submit = QComboBox()
        self._submit.addItem("This computer", "local")
        self._submit.addItem("SGE cluster", "sge")
        form.addRow("Where:", self._submit)
        self._backend = QComboBox()
        self._backend.addItem("GPU", "gpu")
        self._backend.addItem("CPU", "cpu")
        form.addRow("Device:", self._backend)
        self._layout.addWidget(box)

    def _build_advanced(self, pdef: PipelineDef) -> None:
        cmd = _load_click_command(pdef.entry)
        params = [
            p for p in (cmd.params if cmd else ())
            if isinstance(p, click.Option) and not p.hidden and p.name not in pdef.handled_options
        ]
        if not params:
            return
        toggle = QToolButton()
        toggle.setText(f"Advanced options ({len(params)})")
        toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        toggle.setArrowType(Qt.RightArrow)
        toggle.setCheckable(True)
        toggle.setStyleSheet("QToolButton { border: none; }")
        body = QWidget()
        form = _form()
        body.setLayout(form)
        body.setVisible(False)

        def flip(on: bool) -> None:
            toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
            body.setVisible(on)

        toggle.toggled.connect(flip)
        for p in params:
            flag = _long_flag(p)
            if p.is_flag:
                w: QWidget = QCheckBox(flag.lstrip("-").replace("-", " ").capitalize())
                w.setChecked(bool(p.default) if p.default not in (None, CLICK_UNSET) else False)
                w.setToolTip(p.help or flag)
                form.addRow(w)
            elif isinstance(p.type, click.Choice):
                w = QComboBox()
                if p.default in (None, CLICK_UNSET):
                    w.addItem("")  # unset: the CLI decides
                w.addItems([str(c) for c in p.type.choices])
                if p.default not in (None, CLICK_UNSET):
                    w.setCurrentText(str(p.default))
                w.setToolTip(p.help or "")
                form.addRow(f"{flag.lstrip('-')}:", w)
            else:
                w = QLineEdit()
                if p.default not in (None, CLICK_UNSET) and not callable(p.default):
                    w.setText(str(p.default))
                w.setToolTip(p.help or "")
                field = _path_row(w, directory=getattr(p.type, "dir_okay", True)) if isinstance(p.type, click.Path) else w
                form.addRow(f"{flag.lstrip('-')}:", field)
            self._options.append(_Option(p, w))
        self._layout.addWidget(toggle)
        self._layout.addWidget(body)

    # Stage presets

    def _apply_preset(self, name: str) -> None:
        if self._def is None or name == _CUSTOM:
            return
        chosen = set(self._def.presets.get(name, ()))
        for sid, cb in self._stage_boxes.items():
            cb.blockSignals(True)
            cb.setChecked(sid in chosen)
            cb.blockSignals(False)

    def _on_stage_toggled(self) -> None:
        if self._def is None:
            return
        checked = {sid for sid, cb in self._stage_boxes.items() if cb.isChecked()}
        match = next((n for n, ids in self._def.presets.items() if set(ids) == checked), _CUSTOM)
        self._preset.blockSignals(True)
        self._preset.setCurrentText(match)
        self._preset.blockSignals(False)

    # Command line

    def build_argv(self, exe: str, *, active_layer: Any = None) -> list[str]:
        """The pipeline's command line from the form."""
        if self._def is None:
            raise ValueError("Select a pipeline.")
        stages = [s.id for s in self._def.stages if self._stage_boxes[s.id].isChecked()]
        if not stages:
            raise ValueError("Check at least one stage.")
        argv = [exe, "--stages", ",".join(stages)]
        subjects = self._subjects.text().replace(" ", "").strip(",")
        if subjects:
            argv += ["--subjects", subjects]
        if self._def.source_option:
            folders_value, xnat_value = self._def.source_values
            argv += [self._def.source_option, xnat_value if self._source_xnat.isChecked() else folders_value]
        for role, flag in self._def.folders.items():
            path = self._folders[role].text().strip()
            if path:
                argv += [flag, path]
        argv += ["--submit", self._submit.currentData(), "--backend", self._backend.currentData()]
        for option in self._options:
            argv += option.argv()
        return argv


__all__ = ["PIPELINE_FORM_SCROLL_MIN", "PipelineForm"]
