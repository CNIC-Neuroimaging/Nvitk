"""XNAT setup for the Data tab: the server, the projects indexed, and how their scans are mapped.

Three steps, all kept outside any analysis dataset:

1. **Server**: URL, user and password; *Connect* checks them and lists the projects the user can
   see. *Save* writes the connection profile (``xnat.json`` in the configuration folder, no
   password) and keeps the password in the system keyring when there is one.
2. **Index a project**: read its subjects, sessions and scans (and pipeline results) into the
   imaging index (:mod:`nvitk.db.imaging_index`). Nothing is downloaded. A project indexed for the
   first time joins the scan mapping with its visit, cohort and rule set.
3. **Scan mapping**: the rules that turn a series description into a sequence (TOF, 4DFLOW_AP...);
   the series the last indexing met that no rule maps are listed to be mapped, then the project is
   indexed again (:class:`~nvitk.gui.panels.xnat_rules_editor.XnatRulesEditor`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nvitk.gui.core import design
from nvitk.gui.core.thread_worker import ThreadWorker
from nvitk.gui.core.widgets import Section, hint_label

KEYRING_SERVICE = "nvitk"


def _profile_path() -> Path:
    """The profile file in use, else where a new one goes (``<config dir>/xnat.json``)."""
    from nvitk.core import config_paths
    from nvitk.gui.core.xnat_profile import current_profile

    current = current_profile()
    if current:
        return Path(current)
    return (config_paths.config_dir() or config_paths.default_config_dir()) / "xnat.json"


def _keyring() -> Any | None:
    try:
        import keyring

        keyring.get_keyring()
        return keyring
    except Exception:  # noqa: BLE001 - no keyring backend: the password is asked each time
        return None


def _connection(server: str, user: str, password: str, project: str = "-") -> Any:
    from nvitk.db.xnat_config import XnatConnectionConfig

    return XnatConnectionConfig(server=server, project=project or "-", user=user or None,
                                password=password or None)


class _ProjectsWorker(ThreadWorker):
    """Connects with the form's credentials and lists the server's projects."""

    done = Signal(list)
    failed = Signal(str)

    def __init__(self, conn: Any) -> None:
        super().__init__()
        self._conn = conn

    def run(self) -> None:
        try:
            from nvitk.db.xnat import connect_xnat

            with connect_xnat(self._conn) as session:
                self.done.emit(sorted(str(k) for k in session.projects.keys()))
        except Exception as exc:  # noqa: BLE001 - network, credentials
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _IndexWorker(ThreadWorker):
    """Indexes one XNAT project (and its pipeline results) into the imaging index."""

    progress = Signal(str)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, project: str, *, password: str, subjects: str, pipelines: bool,
                 project_fields: dict[str, Any]) -> None:
        super().__init__()
        self._project = project
        self._password = password
        self._subjects = subjects
        self._pipelines = pipelines
        self._project_fields = project_fields

    def run(self) -> None:
        try:
            from nvitk.db.config.xnat_rules import ensure_project
            from nvitk.db.imaging_index import index_repo
            from nvitk.db.xnat import sync_xnat_project
            from nvitk.db.xnat_config import load_xnat_profile, resolve_xnat_connection

            repo = index_repo()
            ensure_project(self._project, **self._project_fields)
            conn = resolve_xnat_connection(load_xnat_profile(None), project=self._project,
                                           password=self._password or None)
            self.progress.emit(f"Reading {self._project} from {conn.server}…")
            frames = sync_xnat_project(repo, conn, subjects=self._subjects or None, build_sqlite_index=False)
            counts = {name: int(len(frame)) for name, frame in frames.items()}
            if self._pipelines:
                from nvitk.db.xnat_pipeline_resources import sync_xnat_pipeline_resources

                self.progress.emit("Indexing the pipeline results (NeuroVasQ, eICAB…)…")
                counts["pipeline results"] = int(len(sync_xnat_pipeline_resources(
                    repo, conn, subjects=self._subjects or None, build_sqlite_index=False)))
            repo.build_sqlite_index()
            self.done.emit(counts)
        except Exception as exc:  # noqa: BLE001 - network, credentials, an unknown project
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class XnatSetupPanel(QWidget):
    """Server, project indexing and scan mapping (see the module docstring)."""

    #: A project was indexed (its id): the Data tab reloads its subjects.
    indexed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._workers: list[ThreadWorker] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(design.SPACE_TIGHT)
        lay.addWidget(self._build_server())
        lay.addWidget(self._build_index())
        lay.addWidget(self._build_mapping())
        self._load_profile()

    # 1 · server

    def _build_server(self) -> QWidget:
        box = Section("1 · Server", icon_name="server", hue="purple", pref_key="xnat.server", expanded=True)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self._server = QLineEdit()
        self._server.setPlaceholderText("https://xnat.example.org")
        self._user = QLineEdit()
        self._password = QLineEdit()
        self._password.setEchoMode(QLineEdit.Password)
        self._password.setPlaceholderText("kept in the system keyring" if _keyring() else "asked each time (no keyring)")
        form.addRow("Server", self._server)
        form.addRow("User", self._user)
        form.addRow("Password", self._password)
        box.add_layout(form)
        row = QHBoxLayout()
        connect = QPushButton("Connect")
        connect.setToolTip("Log in and list the projects you can see")
        connect.clicked.connect(self._connect)
        save = QPushButton("Save")
        save.setToolTip("Remember the server and user (and the password, in the keyring)")
        save.clicked.connect(self._save_profile)
        row.addWidget(connect)
        row.addWidget(save)
        row.addStretch(1)
        box.add_layout(row)
        self._server_text = hint_label("")
        box.add(self._server_text)
        return box

    def _load_profile(self) -> None:
        try:
            from nvitk.db.xnat_config import load_xnat_profile

            profile = load_xnat_profile(None)
        except Exception:  # noqa: BLE001 - no profile yet
            profile = {}
        self._server.setText(str(profile.get("server") or ""))
        self._user.setText(str(profile.get("user") or ""))
        default = str(profile.get("default_project") or "")
        self._fill_projects([default] if default else [])
        self._server_text.setText(f"Profile: {_profile_path()}" if profile else "No server saved yet.")

    def _password_for(self, server: str) -> str:
        if self._password.text():
            return self._password.text()
        ring = _keyring()
        if ring is not None and server:
            try:
                return ring.get_password(KEYRING_SERVICE, f"xnat:{server}") or ""
            except Exception:  # noqa: BLE001
                return ""
        return ""

    def _connect(self) -> None:
        server = self._server.text().strip()
        if not server:
            self._server_text.setText("Enter the server URL.")
            return
        worker = _ProjectsWorker(_connection(server, self._user.text().strip(), self._password_for(server)))
        worker.setParent(self)
        worker.done.connect(self._connected)
        worker.failed.connect(lambda m: self._server_text.setText(f"Could not connect: {m}"))
        self._workers.append(worker)
        self._server_text.setText(f"Connecting to {server}…")
        worker.start()

    def _connected(self, projects: list) -> None:
        self._fill_projects(projects)
        self._server_text.setText(f"Connected: {len(projects)} project(s). Save to keep this server.")

    def _save_profile(self) -> None:
        server = self._server.text().strip()
        if not server:
            self._server_text.setText("Enter the server URL.")
            return
        path = _profile_path()
        try:
            doc = json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" and path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            doc = {}
        doc.update({"server": server, "user": self._user.text().strip() or None,
                    "default_project": self._project.currentText().strip() or doc.get("default_project")})
        doc = {k: v for k, v in doc.items() if v is not None}
        ring = _keyring()
        if self._password.text() and ring is not None:
            ring.set_password(KEYRING_SERVICE, f"xnat:{server}", self._password.text())
            doc["password_keyring"] = True
            self._password.clear()
        doc.pop("password", None)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        from nvitk.gui.core.xnat_profile import set_profile

        set_profile(path)
        self._server_text.setText(f"Saved to {path}" + (" (password in the keyring)" if doc.get("password_keyring") else ""))

    # 2 · index a project

    def _build_index(self) -> QWidget:
        box = Section("2 · Index a project", icon_name="refresh", hue="cyan", pref_key="xnat.index", expanded=True)
        box.add(hint_label("Reads the project's subjects, sessions and scans into the imaging index; "
                           "downloads no images."))
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self._project = QComboBox()
        self._project.setEditable(True)
        self._project.lineEdit().setPlaceholderText("XNAT project id")
        self._project.currentTextChanged.connect(lambda _t: self._fill_project_fields())
        form.addRow("Project", self._project)
        self._subjects = QLineEdit()
        self._subjects.setPlaceholderText("all subjects (or labels, comma separated)")
        form.addRow("Subjects", self._subjects)
        box.add_layout(form)
        options = Section("Project options", icon_name="settings", hue="grey", pref_key="xnat.options", expanded=False)
        oform = QFormLayout()
        oform.setContentsMargins(0, 0, 0, 0)
        self._visit = QLineEdit()
        self._visit.setPlaceholderText("visit label of its sessions (e.g. 1)")
        self._cohort = QLineEdit()
        self._cohort.setPlaceholderText("default: the project id")
        self._ruleset = QComboBox()
        self._ruleset.setEditable(True)
        self._ruleset.setToolTip("Scan-mapping rule set its scans go through; a new name starts an empty one")
        oform.addRow("Visit", self._visit)
        oform.addRow("Cohort", self._cohort)
        oform.addRow("Rule set", self._ruleset)
        options.add_layout(oform)
        self._pipelines = QCheckBox("Also index the pipeline results (NeuroVasQ, eICAB, 4D flow)")
        self._pipelines.setChecked(True)
        options.add(self._pipelines)
        box.add(options)
        row = QHBoxLayout()
        self._index_button = QPushButton("Index project")
        self._index_button.clicked.connect(self._index)
        row.addWidget(self._index_button)
        row.addStretch(1)
        box.add_layout(row)
        self._index_text = hint_label("")
        box.add(self._index_text)
        return box

    def _rules_doc(self) -> dict[str, Any]:
        from nvitk.db.config.xnat_rules import load_document

        try:
            return load_document()
        except Exception:  # noqa: BLE001
            return {}

    def _fill_projects(self, extra: list) -> None:
        doc = self._rules_doc()
        text = self._project.currentText()
        names = sorted({*(doc.get("projects") or {}).keys(), *[str(p) for p in extra if p]})
        self._project.blockSignals(True)
        self._project.clear()
        self._project.addItems(names)
        self._project.setCurrentText(text or (extra[0] if extra else (names[0] if names else "")))
        self._project.blockSignals(False)
        self._ruleset.clear()
        self._ruleset.addItems(sorted((doc.get("classifiers") or {}).keys()))
        self._fill_project_fields()

    def _fill_project_fields(self) -> None:
        doc = self._rules_doc()
        pid = self._project.currentText().strip()
        spec = (doc.get("projects") or {}).get(pid) or {}
        self._visit.setText(str(spec.get("visit_label") or (doc.get("visit_labels") or {}).get(pid) or ""))
        self._cohort.setText(str(spec.get("cohort_id") or ""))
        self._ruleset.setCurrentText(str(spec.get("classifier") or doc.get("default_classifier") or "default"))

    def _index(self) -> None:
        project = self._project.currentText().strip()
        if not project:
            self._index_text.setText("Choose a project (Connect lists them).")
            return
        worker = _IndexWorker(
            project,
            password=self._password_for(self._server.text().strip()),
            subjects=self._subjects.text().strip(),
            pipelines=self._pipelines.isChecked(),
            project_fields={"visit_label": self._visit.text().strip() or None,
                            "cohort_id": self._cohort.text().strip() or None,
                            "classifier": self._ruleset.currentText().strip() or None},
        )
        worker.setParent(self)
        worker.progress.connect(self._index_text.setText)
        worker.done.connect(lambda counts, p=project: self._indexed(p, counts))
        worker.failed.connect(lambda m: self._index_text.setText(f"Indexing failed: {m}"))
        worker.finished.connect(lambda: self._index_button.setEnabled(True))
        self._workers.append(worker)
        self._index_button.setEnabled(False)
        self._index_text.setText(f"Connecting to XNAT ({project})…")
        worker.start()

    def _indexed(self, project: str, counts: dict) -> None:
        unmapped = int(counts.pop("unmapped series", 0) or 0)
        parts = [f"{name} {n}" for name, n in counts.items() if n]
        text = f"{project}: " + (", ".join(parts) if parts else "nothing new") + "."
        if unmapped:
            text += f" {unmapped} series description(s) no rule maps yet: map them below and index again."
        self._index_text.setText(text)
        self._rules_editor.reload()  # lists the series this indexing met that no rule maps
        self.indexed.emit(project)

    # 3 · scan mapping

    def _build_mapping(self) -> QWidget:
        from nvitk.gui.panels.xnat_rules_editor import XnatRulesEditor

        box = Section("3 · Scan mapping", icon_name="server", hue="purple", pref_key="xnat.mapping", expanded=False)
        box.add(hint_label("How a series description becomes a sequence (TOF, T1, 4DFLOW_AP…); scans no rule "
                           "maps are left out. Map the series listed as unmapped, Save, and index again."))
        self._rules_editor = XnatRulesEditor()
        box.add(self._rules_editor)
        return box


__all__ = ["XnatSetupPanel"]
