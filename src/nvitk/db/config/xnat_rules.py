"""XNAT project mapping as configuration: projects, scan classification rules, asset slots.

``catalog/xnat_rules.json`` of the imaging index (:mod:`nvitk.db.imaging_index`, apart from any
analysis dataset) is grown from the GUI rather than written by hand: it does not have to exist, a
project is added the first time it is refreshed from XNAT (:func:`ensure_project`), the series
descriptions each refresh met are kept beside it
(``xnat_series.json``, :func:`record_series`), and those no rule maps yet are offered in the
scan-mapping editor, where one click turns them into a rule (:func:`add_rule`). Without the file
the packaged ``defaults/xnat_rules.json`` applies: no projects and a classifier without rules.
``$NVITK_XNAT_RULES`` names another file outright.

The document, in short (``schema/xnat_rules.schema.json`` has it all)::

    {
      "projects":   {"<XNAT project id>": {"display_name", "cohort_id", "classifier",
                                           "default_sequences": [...]}},
      "visit_labels": {"<project id>": "<visit label>"},
      "classifiers": {
        "<name>": {
          "quality": {"accept": ["usable"], "strip": false},
          "rules": [                       # first match wins
            {"name": "TOF",
             "match":     {"series_description": "tof|mra"},      # every field must match
             "not_match": {"series_description": "localizer"},    # and none of these
             "ignore_quality": false,      # true: applies even to a scan not accepted by quality
             "extract": {"orientation": {"type": "substring_map", ...}},
             "result": {"modality": "4dflow", "sequence": "4DFLOW_{orientation}"}}
          ],
          "experiment": {"steps": [{"type": "dixon_regions", ...}], "dedupe_sequences": true}
        }
      },
      "sequence_aliases": {"4DFLOW": ["4DFLOW_AP", ...]},
      "asset_slots": {"TOF": "tof", ...}, "asset_slot_labels": {"tof": "TOF", ...},
      "pipeline_resources": {"<resource label>": {"asset_slot", "pipeline_id", "name",
                                                  "bundle", "gui"}},
      "pipeline_filter_slots": [...]
    }

Regexes are Python ``re`` patterns, case-insensitive unless a rule sets ``"flags": ""``. A
scan's fields are whatever the caller passes (``series_description`` and ``quality`` always;
``type``, ``frames``... when known). Extractors compute values a result can use as
``{name}``; they are registered in :data:`EXTRACTORS`, so a site with an unusual naming scheme
adds one function rather than editing the classifier. Experiment-level steps (assigning Dixon
stations by slice location) are registered in :data:`EXPERIMENT_STEPS` the same way.
"""

from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

#: Configuration file name, searched like ``sge.json`` and friends.
CONFIG_NAME = "xnat_rules.json"
#: Environment variable naming the file outright.
ENV_VAR = "NVITK_XNAT_RULES"

_DEFAULTS_DIR = Path(__file__).with_name("defaults")
DEFAULT_PATH = _DEFAULTS_DIR / "xnat_rules.json"
_SCHEMA_PATH = Path(__file__).with_name("schema") / "xnat_rules.schema.json"


# Extractors
def _field(scan: Mapping[str, Any], name: str) -> str:
    value = scan.get(name)
    return "" if value is None else str(value)


def _extract_substring_map(scan: Mapping[str, Any], spec: Mapping[str, Any]) -> str | None:
    """First key of ``map`` one of whose tokens occurs in the field (upper-cased with ``upper``)."""
    text = _field(scan, spec.get("field", "series_description"))
    if spec.get("upper", True):
        text = text.upper()
    for key, tokens in dict(spec.get("map") or {}).items():
        if any(str(token) in text for token in tokens):
            return str(key)
    default = spec.get("default")
    return None if default is None else str(default)


def _extract_regex_group(scan: Mapping[str, Any], spec: Mapping[str, Any]) -> str | None:
    """A regex group of the field; or, failing that, the scan's quality when it is one of
    ``fallback_quality_in`` (BrainVIEW's strong/default/weak variants live in either place)."""
    text = _field(scan, spec.get("field", "series_description")).strip()
    found = re.match(str(spec["pattern"]), text, _flags(spec.get("flags", "i"))) if spec.get(
        "anchored", True
    ) else re.search(str(spec["pattern"]), text, _flags(spec.get("flags", "i")))
    if found:
        value = found.group(int(spec.get("group", 1)))
        return value.lower() if spec.get("lower") else value
    fallback = [str(v).lower() for v in spec.get("fallback_quality_in") or ()]
    quality = _field(scan, "quality").strip().lower()
    if fallback and quality in fallback:
        return quality
    default = spec.get("default")
    return None if default is None else str(default)


#: Extractor type -> ``fn(scan_fields, spec) -> str | None``. ``None`` means "no value": a
#: rule whose extractor is ``"required": true`` then does not apply.
EXTRACTORS: dict[str, Callable[[Mapping[str, Any], Mapping[str, Any]], str | None]] = {
    "substring_map": _extract_substring_map,
    "regex_group": _extract_regex_group,
}


def _dixon_regions_step(
    candidates: list[tuple[Any, str]], step: Mapping[str, Any]
) -> dict[str, str]:
    """Dixon station (HEAD / THORAX / LEGS) per scan id, from the scans' slice locations."""
    from nvitk.pipes.pesa_health.common.dixon_regions import classify_dixon_scans_by_slice_location

    scan_ids = [scan_id for _, scan_id in candidates]
    scans_by_id = {scan_id: scan for scan, scan_id in candidates}
    return dict(classify_dixon_scans_by_slice_location(scan_ids, scans_by_id))


#: Experiment step type -> ``fn([(scan, scan_id)], step) -> {scan_id: sequence}``, run over
#: the scans a classifier marked with the step's ``candidate_flag``.
EXPERIMENT_STEPS: dict[str, Callable[[list[tuple[Any, str]], Mapping[str, Any]], dict[str, str]]] = {
    "dixon_regions": _dixon_regions_step,
}


def _flags(text: str | None) -> int:
    flags = 0
    for letter in str(text or ""):
        flags |= {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL, "x": re.VERBOSE}.get(letter, 0)
    return flags


# Model
@dataclass(frozen=True)
class ScanRule:
    """One classification rule (see the module docstring)."""

    name: str
    match: dict[str, str]
    not_match: dict[str, str] = field(default_factory=dict)
    ignore_quality: bool = False
    extract: dict[str, dict[str, Any]] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)
    flags: str = "i"

    def apply(self, scan: Mapping[str, Any]) -> dict[str, Any] | None:
        """The classification for *scan*, or ``None`` when this rule does not apply."""
        flags = _flags(self.flags)
        for name, pattern in self.match.items():
            if not re.search(pattern, _field(scan, name), flags):
                return None
        for name, pattern in self.not_match.items():
            if re.search(pattern, _field(scan, name), flags):
                return None
        values: dict[str, Any] = {}
        for name, spec in self.extract.items():
            fn = EXTRACTORS.get(str(spec.get("type")))
            if fn is None:
                raise ValueError(f"Rule {self.name!r}: unknown extractor type {spec.get('type')!r}")
            value = fn(scan, spec)
            if value is None and spec.get("required"):
                return None
            values[name] = value
        out: dict[str, Any] = {}
        for key, value in self.result.items():
            if isinstance(value, str) and "{" in value:
                try:
                    out[key] = value.format(**values)
                except (KeyError, IndexError):
                    out[key] = value
            else:
                out[key] = copy.deepcopy(value)
        return out


@dataclass(frozen=True)
class Classifier:
    """A named rule set: quality gate, ordered rules, optional experiment-level steps."""

    name: str
    rules: tuple[ScanRule, ...]
    quality_accept: tuple[str, ...] = ("usable",)
    quality_strip: bool = False
    experiment_steps: tuple[dict[str, Any], ...] = ()
    dedupe_sequences: bool = False

    @property
    def experiment_level(self) -> bool:
        """Whether scans need the whole experiment to be classified (e.g. Dixon stations)."""
        return bool(self.experiment_steps)

    def quality_ok(self, quality: str | None) -> bool:
        """``None`` (unknown) passes; otherwise the quality must be one accepted."""
        if quality is None:
            return True
        text = str(quality).strip() if self.quality_strip else str(quality)
        return text.lower() in {q.lower() for q in self.quality_accept}

    def classify(self, series_description: str | None, quality: str | None = None, **fields: Any) -> dict[str, Any] | None:
        """Classify one scan: the first rule that applies wins; ``None`` when none does."""
        scan = {"series_description": series_description or "", "quality": quality, **fields}
        accepted = self.quality_ok(quality)
        for rule in self.rules:
            if not accepted and not rule.ignore_quality:
                continue
            result = rule.apply(scan)
            if result is not None:
                return result
        return None

    def classify_experiment(self, scans: list[Any]) -> list[tuple[Any, str, str, str, dict[str, Any]]]:
        """Classify every scan of one experiment, running the experiment steps.

        Returns ``(scan, scan_id, series_description, quality, classification)``; with
        ``dedupe_sequences``, the first scan of each sequence only.
        """
        preliminary: list[tuple[Any, str, str, str, dict[str, Any]]] = []
        flagged: dict[str, list[tuple[Any, str]]] = {}
        flags = [str(step.get("candidate_flag") or "") for step in self.experiment_steps]
        for scan in scans:
            scan_id = _scan_attr(scan, "id", "label", "name")
            desc = _scan_attr(scan, "series_description", "type", "label")
            quality = _scan_attr(scan, "quality")
            cls = self.classify(desc, quality or None, scan_id=scan_id)
            if cls is None:
                continue
            flag = next((f for f in flags if f and cls.get(f)), None)
            if flag:
                flagged.setdefault(flag, []).append((scan, scan_id))
                continue
            preliminary.append((scan, scan_id, desc, quality, cls))
        results = list(preliminary)
        for step in self.experiment_steps:
            candidates = flagged.get(str(step.get("candidate_flag") or ""), [])
            if not candidates:
                continue
            fn = EXPERIMENT_STEPS.get(str(step.get("type")))
            if fn is None:
                raise ValueError(f"Classifier {self.name!r}: unknown experiment step {step.get('type')!r}")
            sequences = fn(candidates, step)
            base = dict(step.get("result") or {})
            for scan, scan_id in candidates:
                sequence = sequences.get(scan_id)
                if not sequence:
                    continue
                results.append(
                    (
                        scan,
                        scan_id,
                        _scan_attr(scan, "series_description", "type", "label"),
                        _scan_attr(scan, "quality"),
                        {**base, "sequence": sequence},
                    )
                )
        if not self.dedupe_sequences:
            return results
        seen: set[str] = set()
        unique = []
        for item in results:
            sequence = str(item[4].get("sequence") or "").strip()
            if not sequence or sequence in seen:
                continue
            seen.add(sequence)
            unique.append(item)
        return unique


def _scan_attr(scan: Any, *names: str) -> str:
    """The first non-``None`` attribute among *names* on *scan* (an XNAT scan object), stripped;
    ``""`` if none."""
    for name in names:
        if hasattr(scan, name):
            value = getattr(scan, name)
            if value is not None:
                return str(value).strip()
    return ""


@dataclass(frozen=True)
class ProjectRules:
    """One XNAT project: how it is shown, which cohort it feeds, which classifier reads it."""

    project_id: str
    display_name: str
    cohort_id: str
    classifier: str
    default_sequences: tuple[str, ...]
    visit_label: str | None = None


@dataclass
class XnatRules:
    """The whole document, parsed."""

    name: str
    projects: dict[str, ProjectRules]
    classifiers: dict[str, Classifier]
    visit_labels: dict[str, str]
    default_visit_label: str
    sequence_aliases: dict[str, tuple[str, ...]]
    asset_slots: dict[str, str]
    asset_slot_labels: dict[str, str]
    pipeline_resources: dict[str, dict[str, Any]]
    pipeline_filter_slots: tuple[str, ...]
    default_classifier: str = ""
    source: str = ""

    # projects
    def project(self, project_id: str) -> ProjectRules:
        """The project registered as *project_id* (``KeyError`` listing the known ones)."""
        key = str(project_id).strip()
        if key not in self.projects:
            raise KeyError(f"Unknown XNAT project {key!r}; known: {', '.join(sorted(self.projects))}")
        return self.projects[key]

    def classifier_for(self, project_id: str) -> Classifier:
        """The classifier a project's scans go through."""
        name = self.project(project_id).classifier
        try:
            return self.classifiers[name]
        except KeyError:
            raise KeyError(f"Project {project_id!r} names classifier {name!r}, which is not defined") from None

    def default(self) -> Classifier:
        """The classifier :func:`~nvitk.db.xnat.classify_scan` uses when no project is named."""
        return self.classifiers[self.default_classifier]

    def visit_label(self, project_id: str) -> str:
        """Default visit label for sessions of *project_id* (or a local project id)."""
        return self.visit_labels.get(str(project_id).strip(), self.default_visit_label)

    # sequences and slots
    def asset_slot(self, sequence_label: str) -> str:
        """Canonical ``asset_slot`` for a sequence label (slugified when unregistered)."""
        key = str(sequence_label).strip().upper().replace("-", "_")
        if key in self.asset_slots:
            return self.asset_slots[key]
        return re.sub(r"[^0-9a-z]+", "_", key.lower()).strip("_") or "unknown"

    def asset_slot_label(self, asset_slot: str) -> str:
        """Human-readable label for an ``asset_slot``."""
        key = str(asset_slot).strip().lower()
        if not key:
            return "?"
        return self.asset_slot_labels.get(key, key.replace("_", " ").upper())

    def expand_sequence(self, token: str) -> tuple[str, ...]:
        """A requested sequence token expanded through ``sequence_aliases``."""
        return self.sequence_aliases.get(token, (token,))


def _parse(doc: Mapping[str, Any], source: str = "") -> XnatRules:
    classifiers: dict[str, Classifier] = {}
    for name, spec in dict(doc.get("classifiers") or {}).items():
        quality = dict(spec.get("quality") or {})
        experiment = dict(spec.get("experiment") or {})
        rules = tuple(
            ScanRule(
                name=str(rule.get("name") or f"rule {i + 1}"),
                match={str(k): str(v) for k, v in dict(rule.get("match") or {}).items()},
                not_match={str(k): str(v) for k, v in dict(rule.get("not_match") or {}).items()},
                ignore_quality=bool(rule.get("ignore_quality", False)),
                extract={str(k): dict(v) for k, v in dict(rule.get("extract") or {}).items()},
                result=dict(rule.get("result") or {}),
                flags=str(rule.get("flags", "i")),
            )
            for i, rule in enumerate(spec.get("rules") or ())
        )
        classifiers[str(name)] = Classifier(
            name=str(name),
            rules=rules,
            quality_accept=tuple(str(q) for q in quality.get("accept", ("usable",))),
            quality_strip=bool(quality.get("strip", False)),
            experiment_steps=tuple(dict(s) for s in experiment.get("steps") or ()),
            dedupe_sequences=bool(experiment.get("dedupe_sequences", False)),
        )
    visit_labels = {str(k): str(v) for k, v in dict(doc.get("visit_labels") or {}).items()}
    projects = {
        str(pid): ProjectRules(
            project_id=str(pid),
            display_name=str(spec.get("display_name") or pid),
            cohort_id=str(spec.get("cohort_id") or pid),
            classifier=str(spec.get("classifier") or ""),
            default_sequences=tuple(str(s) for s in spec.get("default_sequences") or ()),
            visit_label=(str(spec["visit_label"]) if spec.get("visit_label") is not None else None),
        )
        for pid, spec in dict(doc.get("projects") or {}).items()
    }
    for pid, project in projects.items():
        if project.visit_label is not None:
            visit_labels[pid] = project.visit_label  # the project's own label wins
    return XnatRules(
        name=str(doc.get("name") or ""),
        projects=projects,
        classifiers=classifiers,
        visit_labels=visit_labels,
        default_visit_label=str(doc.get("default_visit_label") or ""),
        sequence_aliases={str(k): tuple(str(x) for x in v) for k, v in dict(doc.get("sequence_aliases") or {}).items()},
        asset_slots={str(k).upper(): str(v) for k, v in dict(doc.get("asset_slots") or {}).items()},
        asset_slot_labels={str(k).lower(): str(v) for k, v in dict(doc.get("asset_slot_labels") or {}).items()},
        pipeline_resources={str(k).lower(): dict(v) for k, v in dict(doc.get("pipeline_resources") or {}).items()},
        pipeline_filter_slots=tuple(str(s) for s in doc.get("pipeline_filter_slots") or ()),
        default_classifier=str(doc.get("default_classifier") or next(iter(classifiers), "")),
        source=source,
    )


# Loading
#: Series descriptions each refresh met, per project (beside the rules).
SERIES_NAME = "xnat_series.json"


def dataset_file(root: str | Path | None = None, name: str = CONFIG_NAME) -> Path:
    """Where *name* (``xnat_rules.json``) is kept: ``<root>/catalog``, by default the imaging
    index's (:mod:`nvitk.db.imaging_index`), which no analysis dataset owns."""
    if root is None:
        from nvitk.db.imaging_index import catalog_dir, index_repo

        index_repo()  # created, and the dataset's rules taken over, on first use
        return catalog_dir() / name
    return Path(root).expanduser() / "catalog" / name


def _env_path() -> Path | None:
    raw = os.environ.get(ENV_VAR, "").strip()
    return Path(raw).expanduser() if raw else None


def config_path(root: str | Path | None = None) -> Path | None:
    """The ``xnat_rules.json`` in force: ``$NVITK_XNAT_RULES``, else the imaging index's (or
    *root*'s) copy; ``None`` when neither exists (the packaged default applies)."""
    env = _env_path()
    if env is not None and env.is_file():
        return env
    try:
        path = dataset_file(root)
    except Exception:  # noqa: BLE001 (no dataset configured)
        return None
    return path if path.is_file() else None


def validate(doc: Mapping[str, Any]) -> list[str]:
    """Problems with *doc* against the schema and the cross-references; empty when valid."""
    problems: list[str] = []
    try:
        import jsonschema

        schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
        for error in jsonschema.Draft202012Validator(schema).iter_errors(doc):
            where = "/".join(str(p) for p in error.absolute_path) or "(root)"
            problems.append(f"{where}: {error.message}")
    except ImportError:  # pragma: no cover - jsonschema is optional
        pass
    if problems:
        return problems
    try:
        rules = _parse(doc)
    except Exception as exc:  # noqa: BLE001
        return [f"unreadable: {exc}"]
    for pid, project in rules.projects.items():
        if project.classifier not in rules.classifiers:
            problems.append(f"projects/{pid}: classifier {project.classifier!r} is not defined")
    for name, classifier in rules.classifiers.items():
        for rule in classifier.rules:
            for field_name, pattern in {**rule.match, **rule.not_match}.items():
                try:
                    re.compile(pattern)
                except re.error as exc:
                    problems.append(f"classifiers/{name}/{rule.name}/{field_name}: bad regex: {exc}")
            for key, spec in rule.extract.items():
                if spec.get("type") not in EXTRACTORS:
                    problems.append(f"classifiers/{name}/{rule.name}/extract/{key}: unknown type {spec.get('type')!r}")
        for step in classifier.experiment_steps:
            if step.get("type") not in EXPERIMENT_STEPS:
                problems.append(f"classifiers/{name}/experiment: unknown step {step.get('type')!r}")
    return problems


@lru_cache(maxsize=None)
def _load(path_text: str, mtime: float) -> XnatRules:
    del mtime  # part of the cache key only: an edited file is read again
    path = Path(path_text)
    doc = json.loads(path.read_text(encoding="utf-8"))
    problems = validate(doc)
    if problems:
        raise ValueError(f"{path} is not a valid XNAT rules file:\n  " + "\n  ".join(problems[:20]))
    return _parse(doc, source=str(path))


def load_xnat_rules(path: str | Path | None = None, *, root: str | Path | None = None) -> XnatRules:
    """The XNAT rules in force: *path*, else those of the dataset at *root* (default: the current
    dataset), else the packaged default. Re-read whenever the file changes."""
    target = Path(path).expanduser() if path else (config_path(root) or DEFAULT_PATH)
    return _load(str(target), target.stat().st_mtime)


def default_document() -> dict[str, Any]:
    """The packaged default as a JSON document (the starting point of a dataset's ``xnat_rules.json``)."""
    return json.loads(DEFAULT_PATH.read_text(encoding="utf-8"))


def load_document(root: str | Path | None = None) -> dict[str, Any]:
    """The editable document of the dataset at *root*: its ``xnat_rules.json``, or the packaged default."""
    path = config_path(root)
    if path is None:
        doc = default_document()
        doc["name"] = dataset_file(root).parent.parent.name
        doc["description"] = "XNAT projects and scan mapping of this dataset (grown from the GUI)."
        return doc
    return json.loads(path.read_text(encoding="utf-8"))


def sequence_key(text: str) -> str:
    """A sequence name as rules use it: upper case, words joined by ``_`` (``3D T1`` → ``3D_T1``)."""
    return re.sub(r"[^0-9A-Z{}]+", "_", str(text).strip().upper()).strip("_")


def _fill_asset_slots(doc: dict[str, Any]) -> None:
    """Give every sequence a rule produces an asset slot (its name in lower case) when it has none."""
    slots = doc.setdefault("asset_slots", {})
    for spec in (doc.get("classifiers") or {}).values():
        for rule in spec.get("rules") or ():
            sequence = str((rule.get("result") or {}).get("sequence") or "").strip()
            if sequence and "{" not in sequence and sequence.upper() not in {k.upper() for k in slots}:
                slots[sequence.upper()] = re.sub(r"[^0-9a-z]+", "_", sequence.lower()).strip("_")


def save_document(doc: dict[str, Any], root: str | Path | None = None) -> Path:
    """Validate *doc* and write it as the dataset's ``xnat_rules.json`` (or ``$NVITK_XNAT_RULES``).
    Sequences without an asset slot get one first."""
    _fill_asset_slots(doc)
    problems = validate(doc)
    if problems:
        raise ValueError("xnat_rules.json not saved:\n  " + "\n  ".join(problems[:20]))
    target = _env_path() or dataset_file(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def ensure_project(
    project_id: str,
    *,
    root: str | Path | None = None,
    display_name: str | None = None,
    cohort_id: str | None = None,
    visit_label: str | None = None,
    classifier: str | None = None,
) -> Path | None:
    """Add XNAT project *project_id* to the dataset's rules, or update the given fields of it.

    A new project reads its scans with the default rule set (created empty when there is none),
    feeds the cohort named like the project, and takes every sequence a rule maps. Returns the
    path written, or ``None`` when nothing changed."""
    pid = str(project_id).strip()
    if not pid:
        raise ValueError("An XNAT project id is required.")
    doc = load_document(root)
    classifiers = doc.setdefault("classifiers", {})
    projects = doc.setdefault("projects", {})
    before = json.dumps(doc, sort_keys=True)
    default = str(doc.get("default_classifier") or "").strip() or next(iter(classifiers), "") or "default"
    classifiers.setdefault(default, {"quality": {"accept": ["usable"], "strip": False}, "rules": []})
    doc["default_classifier"] = default
    entry = projects.setdefault(pid, {"display_name": pid, "cohort_id": pid, "classifier": default,
                                      "default_sequences": []})
    for key, value in (("display_name", display_name), ("cohort_id", cohort_id), ("classifier", classifier)):
        if value is not None and str(value).strip():
            entry[key] = str(value).strip()
    if entry["classifier"] not in classifiers:
        classifiers[entry["classifier"]] = {"quality": {"accept": ["usable"], "strip": False}, "rules": []}
    if visit_label is not None:
        if str(visit_label).strip():
            entry["visit_label"] = str(visit_label).strip()
        else:
            entry.pop("visit_label", None)
    if json.dumps(doc, sort_keys=True) == before and config_path(root) is not None:
        return None
    return save_document(doc, root)


def exact_pattern(descriptions: Iterable[str]) -> str:
    """A regex matching exactly these series descriptions (case-insensitive, outer spaces ignored)."""
    names = sorted({str(d).strip() for d in descriptions if str(d).strip()})
    if not names:
        return ""
    body = "|".join(re.escape(n) for n in names)
    return rf"^\s*(?:{body})\s*$" if len(names) > 1 else rf"^\s*{body}\s*$"


def add_rule(
    *,
    sequence: str,
    modality: str = "",
    descriptions: Iterable[str] = (),
    pattern: str = "",
    classifier: str | None = None,
    name: str = "",
    root: str | Path | None = None,
) -> Path:
    """Append a rule mapping *descriptions* (or *pattern*) to *sequence* in *classifier* (default:
    the default rule set) and save the dataset's rules. The sequence gets an asset slot."""
    regex = pattern.strip() or exact_pattern(descriptions)
    if not regex:
        raise ValueError("A rule needs series descriptions or a pattern to match.")
    seq = sequence_key(sequence)
    if not seq:
        raise ValueError("A rule needs a sequence name.")
    doc = load_document(root)
    classifiers = doc.setdefault("classifiers", {})
    target = classifier or str(doc.get("default_classifier") or "") or next(iter(classifiers), "") or "default"
    spec = classifiers.setdefault(target, {"quality": {"accept": ["usable"], "strip": False}, "rules": []})
    doc.setdefault("default_classifier", target)
    spec.setdefault("rules", []).append({
        "name": name.strip() or seq,
        "match": {"series_description": regex},
        "result": {"modality": (modality.strip().lower() or seq.lower()), "orientation": None, "sequence": seq},
    })
    return save_document(doc, root)


def series_file(root: str | Path | None = None) -> Path:
    """The dataset's record of series descriptions met per project (``catalog/xnat_series.json``)."""
    return dataset_file(root, SERIES_NAME)


def record_series(project_id: str, counts: Mapping[str, int], *, root: str | Path | None = None,
                  merge: bool = False) -> Path:
    """Remember the series descriptions a refresh of *project_id* met (description → scan count).
    With *merge* (a refresh of some subjects only) descriptions met before are kept."""
    from nvitk.db.storage import utc_now_iso

    path = series_file(root)
    try:
        doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except Exception:  # noqa: BLE001 (a damaged record is rebuilt by the next refresh)
        doc = {}
    series = dict((doc.get(str(project_id)) or {}).get("series") or {}) if merge else {}
    series.update({str(k): int(v) for k, v in counts.items() if str(k).strip()})
    doc[str(project_id)] = {"updated_at": utc_now_iso(), "series": dict(sorted(series.items()))}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def series_seen(project_id: str | None = None, *, root: str | Path | None = None,
                rules: "XnatRules | None" = None) -> list[dict[str, Any]]:
    """The series descriptions refreshes met, each with its scan count and the sequence the rules
    *now* map it to (``""``: unmapped), for one project or all of them."""
    path = series_file(root)
    try:
        doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except Exception:  # noqa: BLE001
        doc = {}
    rules = rules or load_xnat_rules(root=root)
    out: list[dict[str, Any]] = []
    for pid, block in doc.items():
        if project_id and pid != project_id:
            continue
        try:
            classifier = rules.classifier_for(pid)
        except KeyError:
            classifier = rules.classifiers.get(rules.default_classifier)
        for description, count in dict((block or {}).get("series") or {}).items():
            result = None
            if classifier is not None:
                try:
                    result = classifier.classify(description, None)
                except Exception:  # noqa: BLE001
                    result = None
            sequence = str((result or {}).get("sequence") or "") if result else ""
            out.append({"project_id": pid, "series_description": description, "count": int(count),
                        "sequence": sequence})
    return sorted(out, key=lambda r: (r["project_id"], r["sequence"] != "", -r["count"], r["series_description"]))


def classify_with(
    classifier: str,
    series_description: str | None,
    quality: str | None = None,
    *,
    rules: XnatRules | None = None,
    **fields: Any,
) -> dict[str, Any] | None:
    """Classify one scan with the named classifier of the rules in force."""
    rules = rules or load_xnat_rules()
    return rules.classifiers[classifier].classify(series_description, quality, **fields)


def iter_projects(rules: XnatRules | None = None) -> Iterable[ProjectRules]:
    """Every configured project, sorted by id."""
    rules = rules or load_xnat_rules()
    return [rules.projects[k] for k in sorted(rules.projects)]


__all__ = [
    "CONFIG_NAME",
    "Classifier",
    "ENV_VAR",
    "EXPERIMENT_STEPS",
    "EXTRACTORS",
    "DEFAULT_PATH",
    "ProjectRules",
    "ScanRule",
    "XnatRules",
    "SERIES_NAME",
    "add_rule",
    "classify_with",
    "config_path",
    "dataset_file",
    "default_document",
    "ensure_project",
    "exact_pattern",
    "iter_projects",
    "load_document",
    "load_xnat_rules",
    "record_series",
    "save_document",
    "sequence_key",
    "series_file",
    "series_seen",
    "validate",
]
