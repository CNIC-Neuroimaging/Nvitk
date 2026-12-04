"""Dataset & XNAT setup (Data & QC module): build a dataset from scratch, step by step.

Nothing has to be configured by hand first. A dataset keeps what it learns in its own
``catalog/`` folder, next to its tables, and every step below adds to it:

0. **Dataset**: the working dataset (switch it from the header), or create a new empty one.
1. **Subjects**: import the subject registry, a sheet with one row per subject and one column per
   identifier it goes by (patient id, MRI id, XNAT label…). Everything later is matched through
   these ids, so this goes first.
2. **XNAT**: refresh a project into the dataset (subjects, sessions, scans, assets). A project
   refreshed for the first time is added to the dataset's ``xnat_rules.json`` with the visit,
   cohort and rule set chosen here, and the series descriptions met are remembered.
3. **Scan mapping**: the rules that turn a series description into a sequence. The series the
   last refreshes met that no rule maps are listed; select them and *Map…*, Save, refresh again.
4. **Image folders**: index local DICOM / NIfTI folders (one sub-folder per subject).
5. **Measurements**: clinical, cognitive and image sheets in the import editor
   (:mod:`nvitk.gui.panels.import_editor`). Each import teaches the dataset's ``dataset.json`` the
   column names it used and is recorded there with its recipe.
6. **Imports so far**: every recorded import, with *Re-import…* to bring a newer delivery of the
   same file in through the same recipe.
7. **Pipeline results**: publish the neurovasq results into the dataset (hemodynamics as
   ``4dflow_v1``, morphometrics as ``tof_morpho_v1``, each folder matched to its subject by any id
   it has; :func:`nvitk.pipes.neurovasq.sync_measurements.sync_results`), and upload the eICAB / neurovasq
   result folders to each subject's XNAT session (:func:`~nvitk.pipes.neurovasq.util.io.xnat_upload.run_xnat_upload`).
8. **Delete measurements**: delete rows by conditions (``modality = asl``, a variable, a source
   file…), after a preview and with a backup of the table
   (:mod:`nvitk.gui.panels.measurement_prune`).
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from qtpy.QtCore import Qt, QUrl, Signal
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nvitk.gui.core import design
from nvitk.gui.core.thread_worker import ThreadWorker
from nvitk.gui.core.widgets import Section, hint_label


class XnatRefreshWorker(ThreadWorker):
    """Runs :func:`nvitk.db.xnat.sync_xnat_project` (and the pipeline-resource index) off the GUI thread."""

    progress = Signal(str)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, project: str, *, subjects: str = "", sequences: str = "", password: str = "",
                 pipelines: bool = True, rebuild_index: bool = True, repo: Any = None,
                 visit_label: str | None = None, cohort_id: str | None = None, classifier: str | None = None) -> None:
        super().__init__()
        self._project = project
        self._subjects = subjects
        self._sequences = sequences
        self._password = password
        self._pipelines = pipelines
        self._rebuild_index = rebuild_index
        self._repo = repo
        self._project_fields = {"visit_label": visit_label, "cohort_id": cohort_id, "classifier": classifier}

    def run(self) -> None:
        try:
            from nvitk.db.config.xnat_rules import ensure_project
            from nvitk.db.repo import get_repo
            from nvitk.db.xnat import sync_xnat_project
            from nvitk.db.xnat_config import load_xnat_profile, resolve_xnat_connection

            repo = self._repo or get_repo()
            ensure_project(self._project, root=repo.root, **self._project_fields)
            conn = resolve_xnat_connection(load_xnat_profile(None), project=self._project,
                                           password=self._password or None)
            self.progress.emit(f"Reading {self._project} from {conn.server}…")
            frames = sync_xnat_project(
                repo, conn, subjects=self._subjects or None, requested_sequences=self._sequences or None,
                build_sqlite_index=False,
            )
            counts = {name: int(len(frame)) for name, frame in frames.items()}
            if self._pipelines:
                from nvitk.db.xnat_pipeline_resources import sync_xnat_pipeline_resources

                self.progress.emit("Indexing the pipeline results (neurovasq, eICAB…)…")
                counts["pipeline assets"] = int(len(sync_xnat_pipeline_resources(
                    repo, conn, subjects=self._subjects or None, build_sqlite_index=False)))
            if self._rebuild_index:
                self.progress.emit("Rebuilding the query index…")
                repo.build_sqlite_index()
            self.done.emit(counts)
        except Exception as exc:  # noqa: BLE001 (network, auth, a project the server does not have)
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class XnatProjectsWorker(ThreadWorker):
    """Lists the projects the XNAT server (``xnat.json``) lets this user see."""

    done = Signal(list)
    failed = Signal(str)

    def run(self) -> None:
        try:
            from nvitk.db.xnat import connect_xnat
            from nvitk.db.xnat_config import load_xnat_profile, resolve_xnat_connection

            profile = load_xnat_profile(None)
            conn = resolve_xnat_connection(profile, project=str(profile.get("default_project") or "") or "-")
            with connect_xnat(conn) as session:
                self.done.emit(sorted(str(k) for k in session.projects.keys()))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


def _step(title: str, icon: str, hue: str, key: str, *, expanded: bool = False) -> Section:
    return Section(title, icon_name=icon, hue=hue, pref_key=key, expanded=expanded)


class DatasetSetupPanel(QWidget):
    """Build a dataset from scratch: subjects, XNAT, scan mapping, folders, measurements."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(design.SPACE_TIGHT)
        self._workers: list[Any] = []

        root.addWidget(self._build_dataset())
        root.addWidget(self._build_subjects())
        root.addWidget(self._build_refresh())
        root.addWidget(self._build_mapping())
        root.addWidget(self._build_folders())
        root.addWidget(self._build_measurements())
        root.addWidget(self._build_sources())
        root.addWidget(self._build_results())
        root.addWidget(self._build_prune())
        root.addStretch(1)

        from nvitk.gui.core.dataset_root import dataset_bus

        dataset_bus().changed.connect(lambda _r: self.refresh())
        self.refresh()

    # 0 · dataset
    def _build_dataset(self) -> QWidget:
        from nvitk.gui.core.dataset_root import DatasetRootButton

        box = _step("Dataset", "database", "blue", "setup.config", expanded=True)
        box.add_header_widget(DatasetRootButton())
        self._dataset_text = hint_label("")
        self._dataset_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.add(self._dataset_text)
        row = QHBoxLayout()
        self._new_root = QLineEdit()
        self._new_root.setPlaceholderText("Folder for a new, empty dataset")
        browse = QPushButton("…")
        browse.clicked.connect(lambda: self._pick_dir(self._new_root))
        create = QPushButton("Create and open")
        create.setToolTip("Create an empty dataset in that folder and make it the working dataset")
        create.clicked.connect(self._create)
        row.addWidget(self._new_root, 1)
        row.addWidget(browse)
        row.addWidget(create)
        box.add_layout(row)
        row = QHBoxLayout()
        for text, tip, slot in (
            ("Open catalog folder", "The dataset's own settings: dataset.json, xnat_rules.json, import recipes",
             self._open_catalog),
            ("Validate", "Check the dataset's dataset.json and xnat_rules.json", self._validate),
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            row.addWidget(button)
        row.addStretch(1)
        box.add_layout(row)
        return box

    # 1 · subjects
    def _build_subjects(self) -> QWidget:
        box = _step("1 · Subjects", "tag", "green", "setup.scratch")
        box.add(hint_label(
            "Each subject is kept once (subject_uid); every other id it goes by (patient id, MRI id, XNAT "
            "label, study number…) points at it. Import a sheet with one row per subject and one column per "
            "identifier (sex, birth date and a cohort column are taken too). Do this first: everything "
            "brought in later is matched through these ids."))
        row = QHBoxLayout()
        registry = QPushButton("Import the subject registry…")
        registry.clicked.connect(lambda: self._open_import_editor(kind="subjects"))
        row.addWidget(registry)
        row.addStretch(1)
        box.add_layout(row)
        return box

    # 2 · XNAT
    def _build_refresh(self) -> QWidget:
        box = _step("2 · XNAT", "refresh", "cyan", "setup.sync")
        box.setToolTip("Same as nvitk-xnat-sync: read subjects, sessions, scans and assets from an XNAT project")
        box.add(hint_label(
            "Read a project into the dataset. The first refresh of a project adds it to the dataset's scan "
            "mapping with the visit and cohort below and lists the series it met in step 3; map them, then "
            "refresh again to take their scans. XNAT labels already in the registry join their subject."))
        form = QFormLayout()
        prow = QHBoxLayout()
        self._sync_project = QComboBox()
        self._sync_project.setEditable(True)
        self._sync_project.lineEdit().setPlaceholderText("XNAT project id")
        self._sync_project.currentTextChanged.connect(lambda _t: self._fill_project_fields())
        list_button = QPushButton("List")
        list_button.setToolTip("List the projects the XNAT server (xnat.json) lets you see")
        list_button.clicked.connect(self._list_server_projects)
        prow.addWidget(self._sync_project, 1)
        prow.addWidget(list_button)
        form.addRow("Project", prow)
        self._sync_visit = QLineEdit()
        self._sync_visit.setPlaceholderText("visit label of its sessions (e.g. 1, baseline)")
        form.addRow("Visit", self._sync_visit)
        self._sync_cohort = QLineEdit()
        self._sync_cohort.setPlaceholderText("cohort its subjects join (default: the project id)")
        form.addRow("Cohort", self._sync_cohort)
        self._sync_ruleset = QComboBox()
        self._sync_ruleset.setEditable(True)
        self._sync_ruleset.setToolTip("Scan-mapping rule set its scans go through; a new name starts an empty one")
        form.addRow("Rule set", self._sync_ruleset)
        self._sync_subjects = QLineEdit()
        self._sync_subjects.setPlaceholderText("all subjects (or labels, comma separated)")
        form.addRow("Subjects", self._sync_subjects)
        self._sync_sequences = QLineEdit()
        self._sync_sequences.setPlaceholderText("every mapped sequence (or TOF, 4DFLOW_AP, …)")
        form.addRow("Sequences", self._sync_sequences)
        self._sync_password = QLineEdit()
        self._sync_password.setEchoMode(QLineEdit.Password)
        self._sync_password.setPlaceholderText("only if ~/.netrc has no entry (never stored)")
        form.addRow("Password", self._sync_password)
        box.add_layout(form)
        self._sync_pipelines = QCheckBox("Also index the pipeline results (neurovasq, eICAB, 4dflows)")
        self._sync_pipelines.setChecked(True)
        self._sync_index = QCheckBox("Rebuild the query index afterwards")
        self._sync_index.setChecked(True)
        box.add(self._sync_pipelines)
        box.add(self._sync_index)
        row = QHBoxLayout()
        self._sync_button = QPushButton("Refresh from XNAT")
        self._sync_button.setToolTip("Read the project from XNAT into the dataset tables (asks first)")
        self._sync_button.clicked.connect(self._refresh_from_xnat)
        row.addWidget(self._sync_button)
        row.addStretch(1)
        box.add_layout(row)
        self._sync_text = hint_label("Downloads no images: only the tables that list them.")
        box.add(self._sync_text)
        self._sync_worker: XnatRefreshWorker | None = None
        return box

    def _fill_projects(self) -> None:
        from nvitk.db.config.xnat_rules import load_document

        try:
            doc = load_document()
        except Exception:  # noqa: BLE001
            doc = {}
        text = self._sync_project.currentText()
        projects = sorted((doc.get("projects") or {}).keys())
        try:
            from nvitk.db.xnat_config import load_xnat_profile

            default = str(load_xnat_profile(None).get("default_project") or "")
        except Exception:  # noqa: BLE001
            default = ""
        if default and default not in projects:
            projects.append(default)
        self._sync_project.blockSignals(True)
        self._sync_project.clear()
        self._sync_project.addItems(projects)
        self._sync_project.setCurrentText(text or default or (projects[0] if projects else ""))
        self._sync_project.blockSignals(False)
        upload = getattr(self, "_upload_project", None)
        if upload is not None:
            current = upload.currentText()
            upload.clear()
            upload.addItems(projects)
            upload.setCurrentText(current or default or (projects[0] if projects else ""))
        rulesets = sorted((doc.get("classifiers") or {}).keys())
        current = self._sync_ruleset.currentText()
        self._sync_ruleset.blockSignals(True)
        self._sync_ruleset.clear()
        self._sync_ruleset.addItems(rulesets)
        self._sync_ruleset.setCurrentText(current or str(doc.get("default_classifier") or ""))
        self._sync_ruleset.blockSignals(False)
        self._fill_project_fields()

    def _fill_project_fields(self) -> None:
        """Show what the dataset's rules say about the chosen project (empty for a new one)."""
        from nvitk.db.config.xnat_rules import load_document

        pid = self._sync_project.currentText().strip()
        try:
            doc = load_document()
        except Exception:  # noqa: BLE001
            doc = {}
        spec = (doc.get("projects") or {}).get(pid) or {}
        visit = spec.get("visit_label") or (doc.get("visit_labels") or {}).get(pid) or ""
        self._sync_visit.setText(str(visit))
        self._sync_cohort.setText(str(spec.get("cohort_id") or ""))
        self._sync_ruleset.setCurrentText(str(spec.get("classifier") or doc.get("default_classifier") or "default"))

    def _list_server_projects(self) -> None:
        worker = XnatProjectsWorker()
        worker.setParent(self)
        worker.done.connect(self._server_projects)
        worker.failed.connect(lambda m: self._sync_text.setText(f"Could not list the projects: {m}"))
        self._workers.append(worker)
        self._sync_text.setText("Asking the XNAT server for its projects…")
        worker.start()

    def _server_projects(self, projects: list) -> None:
        text = self._sync_project.currentText()
        known = {self._sync_project.itemText(i) for i in range(self._sync_project.count())}
        for pid in projects:
            if pid not in known:
                self._sync_project.addItem(pid)
        self._sync_project.setCurrentText(text)
        self._sync_text.setText(f"{len(projects)} project(s) on the server; pick one and refresh.")

    def _refresh_from_xnat(self) -> None:
        from nvitk.db.repo import get_repo

        if self._sync_worker is not None and self._sync_worker.isRunning():
            return
        project = self._sync_project.currentText().strip()
        if not project:
            self._sync_text.setText("Choose an XNAT project.")
            return
        try:
            repo = get_repo()
        except Exception as exc:  # noqa: BLE001
            self._sync_text.setText(f"No dataset: {exc}")
            return
        subjects = self._sync_subjects.text().strip()
        answer = QMessageBox.question(
            self, "Refresh from XNAT",
            f"Read {project} ({subjects or 'all subjects'}) from XNAT into the dataset at\n{repo.root}?\n\n"
            "The subjects, sessions, scans and assets rows of those subjects are rewritten.",
        )
        if answer != QMessageBox.Yes:
            return
        worker = XnatRefreshWorker(
            project, subjects=subjects, sequences=self._sync_sequences.text().strip(),
            password=self._sync_password.text(), pipelines=self._sync_pipelines.isChecked(),
            rebuild_index=self._sync_index.isChecked(), repo=repo,
            visit_label=self._sync_visit.text().strip(), cohort_id=self._sync_cohort.text().strip() or None,
            classifier=self._sync_ruleset.currentText().strip() or None,
        )
        worker.setParent(self)
        worker.progress.connect(self._sync_text.setText)
        worker.done.connect(self._sync_done)
        worker.failed.connect(lambda message: self._sync_text.setText(f"Refresh failed: {message}"))
        worker.finished.connect(lambda: self._sync_button.setEnabled(True))
        self._sync_password.clear()
        self._sync_button.setEnabled(False)
        self._sync_text.setText(f"Connecting to XNAT ({project})…")
        self._sync_worker = worker
        worker.start()

    def _sync_done(self, counts: dict) -> None:
        unmapped = int(counts.pop("unmapped series", 0) or 0)
        parts = [f"{name} {n}" for name, n in counts.items() if n]
        text = "Refreshed: " + (", ".join(parts) if parts else "nothing new") + " rows."
        if unmapped:
            text += f"\n{unmapped} series description(s) no rule maps yet: map them in step 3, Save, and refresh again."
        self._sync_text.setText(text)
        self.refresh()

    # 3 · scan mapping
    def _build_mapping(self) -> QWidget:
        from nvitk.gui.panels.xnat_rules_editor import XnatRulesEditor

        box = _step("3 · Scan mapping", "server", "purple", "setup.xnat")
        box.add(hint_label(
            "How a scan's series description becomes a sequence (TOF, T1, 4DFLOW_AP…). Scans no rule maps "
            "are not taken. The rules are the dataset's own (catalog/xnat_rules.json)."))
        self._rules_editor = XnatRulesEditor()
        self._rules_editor.saved.connect(lambda _p: self.refresh())
        box.add(self._rules_editor)
        return box

    # 4 · folders
    def _build_folders(self) -> QWidget:
        box = _step("4 · Image folders", "folder", "orange", "data.local_roots")
        box.add(hint_label(
            "Index a folder of images already on disk: one sub-folder per subject, named by any id the subject "
            "has (registry ids, XNAT label). The files are listed in assets; nothing is copied."))
        folder_row = QHBoxLayout()
        self._local_root = QLineEdit()
        self._local_root.setPlaceholderText("Folder with one sub-folder per subject")
        browse = QPushButton("…")
        browse.clicked.connect(lambda: self._pick_dir(self._local_root))
        self._local_kind = QComboBox()
        self._local_kind.addItem("NIfTI", "nifti")
        self._local_kind.addItem("DICOM", "dicom")
        index_btn = QPushButton("Index")
        index_btn.setToolTip("Add the folder's scans to assets; sub-folders named by any of a subject's ids join it")
        index_btn.clicked.connect(self._index_local)
        folder_row.addWidget(self._local_root, 1)
        folder_row.addWidget(browse)
        folder_row.addWidget(self._local_kind)
        folder_row.addWidget(index_btn)
        box.add_layout(folder_row)
        self._folders_text = hint_label("")
        box.add(self._folders_text)
        return box

    def _index_local(self) -> None:
        root = self._local_root.text().strip()
        if not root:
            self._folders_text.setText("Choose the folder to index.")
            return
        kind = str(self._local_kind.currentData() or "nifti")
        self._folders_text.setText(f"Indexing {root}…")

        from nvitk.gui.core.main_thread import call_on_main

        def work() -> None:
            try:
                from nvitk.db.repo import get_repo

                repo = get_repo()
                if kind == "dicom":
                    from nvitk.db.local_dicom_assets import upsert_dicom_assets as upsert
                else:
                    from nvitk.db.local_nifti_assets import upsert_nifti_assets as upsert
                df = upsert(repo, root, build_sqlite_index=True)
                n_subjects = int(df["subject_uid"].nunique()) if not df.empty else 0
                text = f"Indexed {len(df):,} file(s) of {n_subjects:,} subject(s) from {root}."
            except Exception as exc:  # noqa: BLE001
                text = f"Could not index {root}: {exc}"
            call_on_main(self._folders_text.setText, text)

        threading.Thread(target=work, name="nvitk-index-folder", daemon=True).start()

    # 5 · measurements
    def _build_measurements(self) -> QWidget:
        box = _step("5 · Measurements", "import", "orange", "setup.import")
        box.add(hint_label(
            "Open a CSV / Excel sheet in the import editor: edit the table if needed, say what each column is "
            "(subject id — any id the subjects have —, visit, a variable; for images its region and pipeline "
            "version), check what would change, then import. Each import is recorded below with its recipe, "
            "and the column names it used are remembered for the next sheet."))
        row = QHBoxLayout()
        open_editor = QPushButton("Open a spreadsheet…")
        open_editor.setToolTip("Open a file in the import editor")
        open_editor.clicked.connect(lambda: self._open_import_editor(ask=True))
        empty_editor = QPushButton("Import editor")
        empty_editor.setToolTip("Open the import editor (drop a file on it, or apply a recipe)")
        empty_editor.clicked.connect(lambda: self._open_import_editor(ask=False))
        row.addWidget(open_editor)
        row.addWidget(empty_editor)
        row.addStretch(1)
        box.add_layout(row)
        self._import_text = hint_label("")
        box.add(self._import_text)
        return box

    # 6 · imports so far
    def _build_sources(self) -> QWidget:
        from nvitk.gui.core.widgets import resizable

        box = _step("6 · Imports so far", "table", "cyan", "setup.sources")
        self._sources = QTableWidget(0, 6)
        self._sources.setHorizontalHeaderLabels(["File", "Sheet", "Kind", "Rows", "Imported", "Recipe"])
        self._sources.verticalHeader().setVisible(False)
        self._sources.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._sources.setSelectionMode(QAbstractItemView.SingleSelection)
        self._sources.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._sources.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._sources.doubleClicked.connect(lambda _i: self._reimport())
        box.add(resizable(self._sources, height=150, minimum=60, pref_key="setup.sources"))
        row = QHBoxLayout()
        again = QPushButton("Re-import…")
        again.setToolTip("Open the import editor on the file (or a newer one) with the import's recipe applied")
        again.clicked.connect(self._reimport)
        row.addWidget(again)
        row.addStretch(1)
        box.add_layout(row)
        return box

    def _fill_sources(self) -> None:
        from nvitk.db.config.dataset_config import recorded_sources

        rows = [e for e in recorded_sources() if e.get("kind")]
        self._source_rows = rows
        self._sources.setRowCount(len(rows))
        for r, entry in enumerate(rows):
            when = str(entry.get("imported_at") or "")
            try:
                when = datetime.fromisoformat(when.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M")
            except ValueError:
                pass
            values = (entry.get("filename"), entry.get("sheet"), entry.get("kind"), entry.get("rows"), when,
                      entry.get("recipe"))
            for c, value in enumerate(values):
                item = QTableWidgetItem("" if value is None else str(value))
                if c == 0 and entry.get("path"):
                    item.setToolTip(str(entry["path"]))
                self._sources.setItem(r, c, item)

    def _reimport(self) -> None:
        rows = self._sources.selectionModel().selectedRows()
        if not rows:
            return
        entry = self._source_rows[rows[0].row()]
        path = str(entry.get("path") or "")
        if not path or not Path(path).is_file():
            start = str(Path(path).parent) if path else ""
            path, _ = QFileDialog.getOpenFileName(self, f"Newer delivery of {entry.get('filename')}", start,
                                                  "Tables (*.xlsx *.xls *.csv *.tsv *.parquet)")
            if not path:
                return
        from nvitk.gui.panels.import_editor import open_import_editor

        editor = open_import_editor(self.window(), path=path, kind=str(entry.get("kind") or "") or None)
        if entry.get("recipe"):
            editor.replay(str(entry["recipe"]), sheet=str(entry.get("sheet") or ""))
        editor.imported.connect(lambda _r: self.refresh())

    # status
    def refresh(self) -> None:
        from nvitk.db.config import dataset_config, xnat_rules

        if getattr(self, "_prune", None) is not None:
            self._prune.refresh()
        lines = []
        try:
            from nvitk.gui.core.dataset_root import current_root

            root = current_root()
        except Exception:  # noqa: BLE001
            root = None
        lines.append(f"Working dataset: {root or 'none'}")
        cfg_path = dataset_config.config_path()
        if cfg_path is None:
            lines.append("dataset.json: not yet — the first import creates it")
        else:
            n = len([e for e in dataset_config.recorded_sources() if e.get("kind")])
            lines.append(f"dataset.json: {n} import(s) recorded  ({cfg_path})")
        rules_path = xnat_rules.config_path()
        if rules_path is None:
            lines.append("xnat_rules.json: not yet — the first XNAT refresh (or Save in step 3) creates it")
        else:
            try:
                rules = xnat_rules.load_xnat_rules()
                n_rules = sum(len(c.rules) for c in rules.classifiers.values())
                lines.append(f"xnat_rules.json: {len(rules.projects)} project(s), {n_rules} rule(s)  ({rules_path})")
            except Exception as exc:  # noqa: BLE001
                lines.append(f"xnat_rules.json: unreadable ({exc})")
        self._dataset_text.setText("\n".join(lines))
        self._fill_projects()
        self._fill_sources()
        editor = getattr(self, "_rules_editor", None)
        if editor is not None and not editor._dirty:
            editor.reload()

    def _catalog_dir(self) -> Path | None:
        try:
            from nvitk.db.repo import resolve_dataset_root

            return resolve_dataset_root() / "catalog"
        except Exception:  # noqa: BLE001
            return None

    def _open_catalog(self) -> None:
        folder = self._catalog_dir()
        if folder is not None and folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _validate(self) -> None:
        import json

        from nvitk.db.config import dataset_config, xnat_rules

        out = []
        for name, module in (("dataset.json", dataset_config), ("xnat_rules.json", xnat_rules)):
            path = module.config_path()
            if path is None:
                out.append(f"{name}: not created yet (the packaged default applies)")
                continue
            try:
                problems = module.validate(json.loads(path.read_text(encoding="utf-8")))
            except Exception as exc:  # noqa: BLE001
                problems = [str(exc)]
            out.append(f"{name}: {'ok' if not problems else '; '.join(problems[:4])}")
        self._dataset_text.setText("\n".join(out))

    # 7 · pipeline results
    def _build_results(self) -> QWidget:
        box = _step("7 · Pipeline results", "pipeline", "green", "setup.results")
        box.add(hint_label(
            "The neurovasq / eICAB results folder: one sub-folder per subject, named by its XNAT label. Publish puts "
            "the hemodynamics (4dflow_v1) and morphometrics (tof_morpho_v1) into the dataset, the one version it "
            "keeps; each folder joins its subject through any id the subject has. Upload sends the eicab/ and "
            "neurovasq/ folders to the subject's XNAT session."))
        form = QFormLayout()
        folder_row = QHBoxLayout()
        self._results_root = QLineEdit()
        self._results_root.setPlaceholderText("neurovasq results folder")
        try:
            from nvitk.pipes.neurovasq.util.io.paths import layout_local

            self._results_root.setText(str(layout_local().results_root))
        except Exception:  # noqa: BLE001 (no sge.json neurovasq block)
            pass
        browse = QPushButton("…")
        browse.clicked.connect(lambda: self._pick_dir(self._results_root))
        folder_row.addWidget(self._results_root, 1)
        folder_row.addWidget(browse)
        form.addRow("Results", folder_row)
        self._results_subjects = QLineEdit()
        self._results_subjects.setPlaceholderText("every folder with results (or labels / uids, or one cohort id)")
        form.addRow("Subjects", self._results_subjects)
        box.add_layout(form)

        db_row = QHBoxLayout()
        self._results_measurements = QComboBox()
        self._results_measurements.addItem("Hemodynamics + morphometrics", "all")
        self._results_measurements.addItem("Hemodynamics (stage 6)", "hemodynamics")
        self._results_measurements.addItem("Morphometrics (stage 7)", "morphometrics")
        self._results_replace = QCheckBox("Replace their earlier rows")
        self._results_replace.setChecked(True)
        self._results_replace.setToolTip("A published subject keeps only this run's rows (off: upsert the hemodynamics)")
        self._publish_button = QPushButton("Publish to dataset")
        self._publish_button.setToolTip("Read the results into image_measurements (asks first)")
        self._publish_button.clicked.connect(self._publish_results)
        db_row.addWidget(self._results_measurements)
        db_row.addWidget(self._results_replace)
        db_row.addStretch(1)
        db_row.addWidget(self._publish_button)
        box.add_layout(db_row)

        xnat_form = QFormLayout()
        self._upload_project = QComboBox()
        self._upload_project.setEditable(True)
        self._upload_project.lineEdit().setPlaceholderText("XNAT project id")
        xnat_form.addRow("XNAT project", self._upload_project)
        self._upload_password = QLineEdit()
        self._upload_password.setEchoMode(QLineEdit.Password)
        self._upload_password.setPlaceholderText("only if ~/.netrc has no entry (never stored)")
        xnat_form.addRow("Password", self._upload_password)
        box.add_layout(xnat_form)
        up_row = QHBoxLayout()
        self._upload_eicab = QCheckBox("eICAB")
        self._upload_eicab.setChecked(True)
        self._upload_neurovasq = QCheckBox("NeuroVasQ")
        self._upload_neurovasq.setChecked(True)
        self._upload_neurovasq.setToolTip("Only subjects whose neurovasq run is complete through stage 7")
        self._upload_replace = QCheckBox("Delete files of earlier runs")
        self._upload_replace.setChecked(True)
        self._upload_replace.setToolTip(
            "After the upload, delete the resource's files the local folder no longer has (nothing is deleted "
            "when the upload fails)")
        self._upload_dry = QCheckBox("Dry run")
        self._upload_dry.setChecked(True)
        self._upload_dry.setToolTip("Only report what would be uploaded and deleted")
        self._upload_button = QPushButton("Upload to XNAT")
        self._upload_button.clicked.connect(self._upload_results)
        for widget in (self._upload_eicab, self._upload_neurovasq, self._upload_replace, self._upload_dry):
            up_row.addWidget(widget)
        up_row.addStretch(1)
        up_row.addWidget(self._upload_button)
        box.add_layout(up_row)
        self._results_text = hint_label("")
        self._results_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.add(self._results_text)
        return box

    # 8 · delete measurements
    def _build_prune(self) -> QWidget:
        from nvitk.gui.panels.measurement_prune import MeasurementPruneWidget

        box = _step("8 · Delete measurements", "trash", "red", "setup.prune")
        self._prune = MeasurementPruneWidget(box)
        box.add(self._prune)
        return box

    def _results_folder(self) -> Path | None:
        text = self._results_root.text().strip()
        root = Path(text).expanduser() if text else None
        if root is None or not root.is_dir():
            self._results_text.setText(f"Results folder not found: {text or '(none)'}")
            return None
        return root

    def _subject_tokens(self) -> list[str]:
        return [t.strip() for t in self._results_subjects.text().replace(";", ",").split(",") if t.strip()]

    def _run_results_job(self, button: QPushButton, work: Any) -> None:
        """*work(say)* on a worker thread; its return text (or error) ends up in the status line."""
        from nvitk.gui.core.main_thread import call_on_main

        def say(text: str) -> None:
            call_on_main(self._results_text.setText, text)

        def run() -> None:
            try:
                text = work(say)
            except Exception as exc:  # noqa: BLE001
                text = f"Failed: {type(exc).__name__}: {exc}"
            call_on_main(self._results_text.setText, text)
            call_on_main(button.setEnabled, True)

        button.setEnabled(False)
        threading.Thread(target=run, name="nvitk-pipeline-results", daemon=True).start()

    def _publish_results(self) -> None:
        root = self._results_folder()
        if root is None:
            return
        try:
            from nvitk.db.repo import get_repo

            repo = get_repo()
        except Exception as exc:  # noqa: BLE001
            self._results_text.setText(f"No dataset: {exc}")
            return
        which = str(self._results_measurements.currentData() or "all")
        replace = self._results_replace.isChecked()
        subjects = self._subject_tokens()
        answer = QMessageBox.question(
            self, "Publish pipeline results",
            f"Publish the {self._results_measurements.currentText().lower()} of "
            f"{', '.join(subjects) if subjects else 'every subject'} under\n{root}\ninto the dataset at\n{repo.root}?"
            + ("\n\nTheir earlier rows of these pipelines are replaced." if replace else ""),
        )
        if answer != QMessageBox.Yes:
            return

        def work(say: Any) -> str:
            from nvitk.pipes.neurovasq.sync_measurements import sync_results

            report = sync_results(root, repo=repo, subjects=subjects or None, measurements=which,
                                  replace=replace, progress=say)
            return report.summary()

        self._results_text.setText("Publishing…")
        self._run_results_job(self._publish_button, work)

    def _upload_results(self) -> None:
        root = self._results_folder()
        if root is None:
            return
        project = self._upload_project.currentText().strip()
        if not project:
            self._results_text.setText("Choose the XNAT project to upload to.")
            return
        eicab, neurovasq = self._upload_eicab.isChecked(), self._upload_neurovasq.isChecked()
        if not (eicab or neurovasq):
            self._results_text.setText("Choose what to upload (eICAB, NeuroVasQ).")
            return
        from nvitk.pipes.neurovasq.util.io.xnat_upload import eicab_dir, neurovasq_dir

        folders = [p.name for p in sorted(root.iterdir())
                   if p.is_dir() and ((eicab and eicab_dir(root, p.name).is_dir())
                                      or (neurovasq and neurovasq_dir(root, p.name).is_dir()))]
        tokens = self._subject_tokens()
        if tokens:
            try:
                from nvitk.db.repo import get_repo
                from nvitk.pipes.neurovasq.sync_measurements import _select_folders, match_folders

                repo = get_repo()
                folders = _select_folders(repo, folders, match_folders(repo, folders), tokens)
            except Exception:  # noqa: BLE001 (no dataset: plain folder names)
                folders = [f for f in folders if f in set(tokens)]
        if not folders:
            self._results_text.setText(f"No eicab/ or neurovasq/ results under {root} for those subjects.")
            return
        dry, replace = self._upload_dry.isChecked(), self._upload_replace.isChecked()
        if not dry:
            answer = QMessageBox.question(
                self, "Upload to XNAT",
                f"Upload {' and '.join(n for n, on in (('eicab', eicab), ('neurovasq', neurovasq)) if on)} of "
                f"{len(folders):,} subject(s) to XNAT project {project}?"
                + ("\n\nFiles of earlier runs these folders no longer have are deleted from XNAT; "
                   "this cannot be undone." if replace else ""),
            )
            if answer != QMessageBox.Yes:
                return
        password = self._upload_password.text()
        self._upload_password.clear()

        def work(say: Any) -> str:
            from nvitk.db.xnat_config import load_xnat_profile, resolve_xnat_connection
            from nvitk.pipes.neurovasq.util.io.xnat_upload import format_batch_upload_report, run_xnat_upload

            conn = resolve_xnat_connection(load_xnat_profile(None), project=project, password=password or None)
            summary = run_xnat_upload(
                folders, output_root=root, xnat_config=conn, upload_eicab=eicab, upload_neurovasq=neurovasq,
                overwrite=True, skip_existing=False, dry_run=dry, replace=replace, progress=say,
            )
            lines = format_batch_upload_report(summary).splitlines()
            problems = [ln.strip() for ln in lines[6:] if "error" in ln or ": incomplete" in ln]
            text = "\n".join(lines[1:6])
            if problems:
                text += "\n" + "\n".join(problems[:12]) + ("\n…" if len(problems) > 12 else "")
            text += "\nThe full report (and, with Delete, the files removed) is in the log."
            return ("Dry run, nothing sent:\n" if dry else "Uploaded:\n") + text

        self._results_text.setText(f"Connecting to XNAT ({project})…")
        self._run_results_job(self._upload_button, work)

    # helpers
    def _pick_dir(self, edit: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose a folder")
        if path:
            edit.setText(path)

    def _create(self) -> None:
        from nvitk.db.catalog import DatasetCatalog
        from nvitk.gui.core.dataset_root import is_dataset, set_root

        root = self._new_root.text().strip()
        if not root:
            self._dataset_text.setText("Choose a folder for the new dataset.")
            return
        target = Path(root).expanduser()
        if is_dataset(target):
            self._dataset_text.setText(f"{target} already holds a dataset; opening it.")
        else:
            try:
                target = DatasetCatalog.create_scaffold(target)
            except Exception as exc:  # noqa: BLE001
                self._dataset_text.setText(f"Could not create {target}: {exc}")
                return
        set_root(str(target))
        self.refresh()

    def _open_import_editor(self, ask: bool = True, kind: str | None = None) -> None:
        from nvitk.gui.panels.import_editor import open_import_editor

        path = ""
        if ask:
            path, _ = QFileDialog.getOpenFileName(self, "Spreadsheet", "", "Tables (*.xlsx *.xls *.csv *.tsv *.parquet)")
            if not path:
                return
        editor = open_import_editor(self.window(), path=path or None, kind=kind)
        editor.imported.connect(self._imported)

    def _imported(self, result: dict) -> None:
        self._import_text.setText(
            str(result.get("summary") or "").split("\n")[0] if result.get("summary") else
            f"Imported {result.get('written', result.get('rows'))} row(s) into {result.get('table')}.")
        self.refresh()


__all__ = ["DatasetSetupPanel", "XnatProjectsWorker", "XnatRefreshWorker"]
