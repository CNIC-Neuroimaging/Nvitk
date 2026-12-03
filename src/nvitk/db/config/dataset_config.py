"""What a dataset has learned about its own spreadsheets: ``<dataset>/catalog/dataset.json``.

Nobody writes this file by hand and it does not have to exist: a new dataset starts from the
packaged default (generic identifier column names, nothing imported), and every import from the
GUI (:mod:`nvitk.db.staged_import`) records what it learned into the dataset's own copy:

* ``id_columns``: the column names that held the subject / visit / session / date (so the next
  sheet with the same names is mapped by itself), and ``namespace_exact``: the identifier column
  names of the subject registry (so a measurement sheet never imports an id as a variable).
  ``identifier_prefixes`` are column-name prefixes treated as identifiers too.
* ``default_visit_label`` (the first visit an import named) and ``visits``.
* ``sources``: one entry per imported (file, sheet, kind): the file's last path, the recipe that
  replays the import, the batch id, visit / modality / pipeline version, rows and date.
* ``local_presets`` / ``cohort_dir_rules`` (optional): extra folders the Data browser walks.

The file lives with the dataset (next to ``import_recipes/``), so a dataset copied or pulled
elsewhere keeps it. ``$NVITK_DATASET_CONFIG`` names another file outright.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

CONFIG_NAME = "dataset.json"
ENV_VAR = "NVITK_DATASET_CONFIG"

_DEFAULTS_DIR = Path(__file__).with_name("defaults")
DEFAULT_PATH = _DEFAULTS_DIR / "dataset.json"
_SCHEMA_PATH = Path(__file__).with_name("schema") / "dataset.schema.json"

#: Fields of a legacy source entry (one-shot importer), in :class:`~nvitk.db.importers.SourceSpec` order.
SOURCE_FIELDS: tuple[str, ...] = (
    "filename",
    "sheet",
    "source_kind",
    "domain",
    "layout",
    "modality",
    "cohort_id",
    "batch_id",
    "default_visit_label",
    "default_pipeline_id",
)


@dataclass
class DatasetConfig:
    """The parsed ``dataset.json``."""

    name: str
    subject_columns: list[str]
    visit_columns: list[str]
    session_columns: list[str]
    date_columns: list[str]
    namespace_exact: set[str]
    identifier_prefixes: tuple[str, ...]
    local_project_id: str
    default_visit_label: str
    visits: dict[str, str]
    clinical_metadata_columns: set[str]
    sources: list[dict[str, Any]]
    local_presets: list[dict[str, Any]]
    cohort_dir_rules: dict[str, Any] = field(default_factory=dict)
    #: Image sheets in long form (one row per subject and region): the column naming the region
    #: (territory, vessel, ROI…), the one with its display name, and the frame of a time series.
    region_columns: list[str] = field(default_factory=list)
    region_label_columns: list[str] = field(default_factory=list)
    frame_columns: list[str] = field(default_factory=list)
    #: Long sheets: the column giving a region's side (``left`` / ``right``, folded into the region
    #: id as ``left_precuneus``), its variant (a smoothing kernel: ``left_mca_8``), and the column
    #: naming each row's variable (``measurement`` = GrayVol, ThickAvg…).
    side_columns: list[str] = field(default_factory=list)
    region_variant_columns: list[str] = field(default_factory=list)
    variable_columns: list[str] = field(default_factory=list)
    plaque_source_filename: str = ""
    source: str = ""

    @property
    def legacy_specs(self) -> list[dict[str, Any]]:
        """Source entries the one-shot importer can replay (they name a ``source_kind``)."""
        return [{k: e.get(k) for k in SOURCE_FIELDS} for e in self.sources if e.get("source_kind")]

    def specs_by_filename(self) -> dict[str, list[dict[str, Any]]]:
        """Legacy source entries grouped by file name, in file order (a file may have several sheets)."""
        out: dict[str, list[dict[str, Any]]] = {}
        for entry in self.legacy_specs:
            out.setdefault(str(entry["filename"]), []).append(entry)
        return out

    def specs_for_file(self, filename: str) -> list[dict[str, Any]]:
        """Legacy source entries that apply to *filename*: exact name first, else matching globs."""
        name = Path(str(filename)).name
        specs = self.legacy_specs
        exact = [e for e in specs if str(e["filename"]) == name]
        if exact:
            return exact
        return [e for e in specs if any(ch in str(e["filename"]) for ch in "*?[") and fnmatch.fnmatch(name, str(e["filename"]))]

    def is_cohort_dir_name(self, name: str) -> bool:
        """Whether a folder under a pipeline root is a cohort / batch folder (by ``cohort_dir_rules``)."""
        rules = self.cohort_dir_rules or {}
        if not name:
            return False
        if any(name.startswith(p) for p in rules.get("reject_prefixes", ())):
            return False
        if any(name.startswith(p) for p in rules.get("reject_startswith", ())):
            return False
        upper = name.upper()
        if any(upper.startswith(str(p).upper()) for p in rules.get("reject_upper_prefixes", ())):
            return False
        flags = re.IGNORECASE if "i" in str(rules.get("accept_regex_flags", "i")) else 0
        if any(re.match(p, name, flags) for p in rules.get("accept_regex", ())):
            return True
        if any(upper.startswith(str(p).upper()) for p in rules.get("accept_upper_prefixes", ())):
            return True
        if any(name.startswith(p) for p in rules.get("accept_prefixes", ())):
            return True
        return False


#: Image role columns a ``dataset.json`` written before they existed still recognises.
_PACKAGED_ID_COLUMNS: dict[str, list[str]] = {}


def _names(ids: Mapping[str, Any], role: str) -> list[str]:
    """The ``id_columns`` candidates of *role*; the packaged ones when the document predates it."""
    if role in ids:
        return [str(c) for c in ids.get(role) or ()]
    if not _PACKAGED_ID_COLUMNS:
        try:
            packaged = json.loads((Path(__file__).parent / "defaults" / "dataset.json").read_text(encoding="utf-8"))
            _PACKAGED_ID_COLUMNS.update({k: list(v) for k, v in (packaged.get("id_columns") or {}).items()
                                         if isinstance(v, list)})
        except (OSError, ValueError):
            pass
    return [str(c) for c in _PACKAGED_ID_COLUMNS.get(role, ())]


def _parse(doc: Mapping[str, Any], source: str = "") -> DatasetConfig:
    ids = dict(doc.get("id_columns") or {})
    sources = [dict(entry) for entry in doc.get("sources") or () if isinstance(entry, Mapping) and entry.get("filename")]
    return DatasetConfig(
        name=str(doc.get("name") or ""),
        subject_columns=[str(c) for c in ids.get("subject", ())],
        visit_columns=[str(c) for c in ids.get("visit", ())],
        session_columns=[str(c) for c in ids.get("session", ())],
        date_columns=[str(c) for c in ids.get("date", ())],
        namespace_exact={str(c) for c in ids.get("namespace_exact", ())},
        identifier_prefixes=tuple(str(c) for c in ids.get("identifier_prefixes", ())),
        local_project_id=str(doc.get("local_project_id") or "local_db"),
        default_visit_label=str(doc.get("default_visit_label") or "1"),
        visits={str(k): str(v) for k, v in dict(doc.get("visits") or {}).items()},
        clinical_metadata_columns={str(c) for c in doc.get("clinical_metadata_columns", ())},
        sources=sources,
        local_presets=[dict(p) for p in doc.get("local_presets") or ()],
        cohort_dir_rules=dict(doc.get("cohort_dir_rules") or {}),
        region_columns=_names(ids, "region"),
        region_label_columns=_names(ids, "region_label"),
        frame_columns=_names(ids, "frame"),
        side_columns=_names(ids, "side"),
        region_variant_columns=_names(ids, "region_variant"),
        variable_columns=_names(ids, "variable"),
        plaque_source_filename=str(doc.get("plaque_source_filename") or ""),
        source=source,
    )


def dataset_file(root: str | Path | None = None) -> Path:
    """Where the dataset at *root* (default: the current one) keeps its ``dataset.json``."""
    if root is None:
        from nvitk.db.repo import resolve_dataset_root

        root = resolve_dataset_root()
    return Path(root).expanduser() / "catalog" / CONFIG_NAME


def _env_path() -> Path | None:
    raw = os.environ.get(ENV_VAR, "").strip()
    return Path(raw).expanduser() if raw else None


def config_path(root: str | Path | None = None) -> Path | None:
    """The ``dataset.json`` in force: ``$NVITK_DATASET_CONFIG``, else the dataset's own copy; ``None``
    when neither exists (the packaged default applies)."""
    env = _env_path()
    if env is not None and env.is_file():
        return env
    try:
        path = dataset_file(root)
    except Exception:  # noqa: BLE001 (no dataset configured: the default applies)
        return None
    return path if path.is_file() else None


def validate(doc: Mapping[str, Any]) -> list[str]:
    """Problems with *doc* against the schema; empty when valid."""
    problems: list[str] = []
    try:
        import jsonschema

        schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
        for error in jsonschema.Draft202012Validator(schema).iter_errors(doc):
            where = "/".join(str(p) for p in error.absolute_path) or "(root)"
            problems.append(f"{where}: {error.message}")
    except ImportError:  # pragma: no cover - jsonschema is optional
        pass
    for i, entry in enumerate(doc.get("sources") or ()):
        if not isinstance(entry, Mapping):
            continue
        if not entry.get("filename"):
            problems.append(f"sources/{i}: 'filename' is required")
        if entry.get("source_kind"):
            for key in ("sheet", "domain", "layout"):
                if not entry.get(key):
                    problems.append(f"sources/{i}: '{key}' is required with 'source_kind'")
    return problems


@lru_cache(maxsize=None)
def _load(path_text: str, mtime: float) -> DatasetConfig:
    del mtime
    path = Path(path_text)
    doc = json.loads(path.read_text(encoding="utf-8"))
    problems = validate(doc)
    if problems:
        raise ValueError(f"{path} is not a valid dataset config:\n  " + "\n  ".join(problems[:20]))
    return _parse(doc, source=str(path))


def load_dataset_config(path: str | Path | None = None, *, root: str | Path | None = None) -> DatasetConfig:
    """The dataset config in force: *path*, else the one of the dataset at *root* (default: the
    current dataset), else the packaged default. Re-read whenever the file changes."""
    target = Path(path).expanduser() if path else (config_path(root) or DEFAULT_PATH)
    return _load(str(target), target.stat().st_mtime)


def default_document() -> dict[str, Any]:
    """The packaged default as a JSON document (the starting point of a dataset's ``dataset.json``)."""
    return json.loads(DEFAULT_PATH.read_text(encoding="utf-8"))


def load_document(root: str | Path | None = None) -> dict[str, Any]:
    """The editable document of the dataset at *root*: its ``dataset.json``, or the packaged default."""
    path = config_path(root)
    if path is None:
        doc = default_document()
        doc["name"] = dataset_file(root).parent.parent.name
        doc["description"] = "What nvitk has learned from this dataset's imports (updated by every import)."
        return doc
    return json.loads(path.read_text(encoding="utf-8"))


def save_document(doc: Mapping[str, Any], root: str | Path | None = None) -> Path:
    """Validate *doc* and write it as the dataset's ``dataset.json`` (or ``$NVITK_DATASET_CONFIG``)."""
    problems = validate(doc)
    if problems:
        raise ValueError("dataset.json not saved:\n  " + "\n  ".join(problems[:20]))
    target = _env_path() or dataset_file(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def _add_name(names: list[str], name: str) -> bool:
    """Append *name* unless an entry already matches it ignoring case and spacing."""
    from nvitk.db.storage import normalize_variable_id

    key = normalize_variable_id(str(name))
    if not key or any(normalize_variable_id(str(n)) == key for n in names):
        return False
    names.append(str(name))
    return True


#: Column roles whose names an import teaches ``id_columns``.
LEARNED_ROLES = ("subject", "session", "visit", "date", "region", "region_label", "frame", "side",
                 "region_variant", "variable")


def record_import(
    *,
    root: str | Path,
    kind: str,
    filename: str,
    sheet: str = "0",
    path: str = "",
    recipe: str = "",
    roles: Mapping[str, str] | None = None,
    identifier_columns: Iterable[str] = (),
    batch_id: str = "",
    visit: str = "",
    modality: str = "",
    pipeline_id: str = "",
    rows: int = 0,
) -> Path:
    """Teach the dataset's ``dataset.json`` what an import showed, creating the file if needed.

    *roles* maps the sheet's subject / session / visit / date / variable-name column (images: also
    the region, region label, side, region variant and frame columns) to its role: each name joins
    that role's candidates, so the next sheet naming its columns the same way is mapped without
    help. *identifier_columns* (a registry's id columns) join ``namespace_exact``. The import is
    recorded under ``sources`` (one entry per file, sheet and kind, updated in place)."""
    from nvitk.db.storage import utc_now_iso

    doc = load_document(root)
    ids = doc.setdefault("id_columns", {})
    for column, role in dict(roles or {}).items():
        if role in LEARNED_ROLES and column:
            if role not in ids:
                ids[role] = _names(ids, role)  # a document older than the role keeps the packaged names
            _add_name(ids[role], column)
    exact = ids.setdefault("namespace_exact", [])
    from nvitk.db.storage import normalize_variable_id

    for column in identifier_columns:
        _add_name(exact, normalize_variable_id(str(column)))
    if visit:
        if not str(doc.get("default_visit_label") or "").strip():
            doc["default_visit_label"] = str(visit)
        doc.setdefault("visits", {}).setdefault(str(visit), str(visit))
    entry = {
        "filename": str(filename),
        "sheet": str(sheet or "0"),
        "kind": str(kind),
        "path": str(path or ""),
        "recipe": str(recipe or ""),
        "batch_id": str(batch_id or ""),
        "visit": str(visit or ""),
        "modality": str(modality or ""),
        "pipeline_id": str(pipeline_id or ""),
        "rows": int(rows),
        "imported_at": utc_now_iso(),
    }
    entry = {k: v for k, v in entry.items() if v not in ("", None)}
    sources = doc.setdefault("sources", [])
    key = (entry["filename"], entry["sheet"], entry["kind"])
    for i, old in enumerate(sources):
        if (str(old.get("filename")), str(old.get("sheet") or "0"), str(old.get("kind") or old.get("source_kind") or "")) == key:
            sources[i] = {**old, **entry}
            break
    else:
        sources.append(entry)
    return save_document(doc, root)


def recorded_sources(root: str | Path | None = None) -> list[dict[str, Any]]:
    """The imports recorded in the dataset's ``dataset.json``, oldest first."""
    try:
        return [dict(e) for e in load_document(root).get("sources") or () if isinstance(e, Mapping)]
    except Exception:  # noqa: BLE001
        return []


__all__ = [
    "CONFIG_NAME",
    "DatasetConfig",
    "ENV_VAR",
    "DEFAULT_PATH",
    "SOURCE_FIELDS",
    "config_path",
    "dataset_file",
    "default_document",
    "load_dataset_config",
    "load_document",
    "record_import",
    "recorded_sources",
    "save_document",
    "validate",
]
