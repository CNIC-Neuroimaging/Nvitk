"""Publish neurovasq results into the dataset: stage-6 hemodynamics and stage-7 morphometrics.

Stage 6 (``loc_measurements.csv`` / ``vessel_hemodynamics.csv``) goes to ``image_measurements``
under pipeline ``4dflow_v1``, stage 7 (``morphometrics_report.csv``, rebuilt from the run's tables
when missing) under ``tof_morpho_v1``: the one version of each a dataset keeps, registered as its
modality's default. :func:`sync_results` is the whole job (the GUI's *Dataset setup* calls it);
``nvitk-neurovasq-sync-measurements`` is its command line.

Each results folder is named by the subject's XNAT label (the neurovasq layout is
``<results>/<subject>/neurovasq/stage6_measure``). It is matched to a ``subject_uid`` through any id
the dataset knows (``subject_uid``, XNAT label, session code, registry ids), so the measurements
land on the subjects the registry and the XNAT refresh made. Folders no subject has are reported
and left out (``keep_unmatched`` publishes them under the folder name). A folder named by a session
code also fills the rows' ``session_id``.

By default a published subject's rows of both pipelines are *replaced*: variables or regions an
earlier run wrote and this one no longer has do not linger. ``replace=False`` upserts the stage-6
rows instead (stage-7 rows always replace, the report being the whole variable set).
"""

from __future__ import annotations

import getpass
import os
import shutil
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import click
import pandas as pd

from nvitk.cluster.remote_transfer import (
    download_remote_file,
    remote_path_exists,
    resolve_cluster_host,
    cluster_session,
)
from nvitk.core.logger import Logger
from nvitk.db.repo import DataRepo
from nvitk.pipes.neurovasq import config as cfg
from nvitk.pipes.neurovasq.common.db_publish import (
    NEUROVASQ_PIPELINE_ID,
    _UPSERT_KEY,
    build_image_measurement_rows_from_stage6,
    count_pcomm_rows,
    neurovasq_pipeline_catalog_spec,
    register_default_pipeline,
    resolve_repo,
)
from nvitk.pipes.neurovasq.common.morpho_db_publish import (
    TOF_MORPHO_PIPELINE_ID,
    build_image_measurement_rows_from_stage7,
    tof_morpho_pipeline_catalog_spec,
)
from nvitk.pipes.neurovasq.util.eicab.morpho_paths import STAGE7_SKIP_MARKER
from nvitk.pipes.neurovasq.util.io.paths import CLUSTER_HOST_ALIASES, layout_cluster, layout_local

log = Logger()

_STAGE6_FILES: tuple[str, ...] = (
    "loc_measurements.csv",
    "vessel_hemodynamics.csv",
)
#: What the stage-7 publisher reads: the report (or what it is rebuilt from), and the Excel the
#: legacy path aggregates when there is no ``vessel_summary.csv``.
_STAGE7_FILES: tuple[str, ...] = (
    STAGE7_SKIP_MARKER,
    "morphometrics_report.csv",
    "vessel_summary.csv",
    "lesions.csv",
    "volumetry.csv",
    "centerlines/tortuosity_metrics.csv",
)

#: ``measurements`` choices -> (stage 6, stage 7).
MEASUREMENTS: dict[str, tuple[bool, bool]] = {
    "all": (True, True),
    "hemodynamics": (True, False),
    "morphometrics": (False, True),
}


def _stage6_dir(output_root: Path, subject: str) -> Path:
    """Stage 6 (measure) output directory for *subject* under *output_root*."""
    return output_root / subject / cfg.QVT_SUBDIR / cfg.STAGE6_MEASURE_DIR


def _stage7_dir(output_root: Path, subject: str) -> Path:
    """Stage 7 (morphometrics) output directory for *subject* under *output_root*."""
    return output_root / subject / cfg.QVT_SUBDIR / cfg.STAGE7_MORPHOMETRICS_DIR


def _has_stage6(root: Path, subject: str) -> bool:
    s6 = _stage6_dir(root, subject)
    return any((s6 / name).is_file() for name in _STAGE6_FILES)


def _has_stage7(root: Path, subject: str) -> bool:
    return (_stage7_dir(root, subject) / STAGE7_SKIP_MARKER).is_file()


def subjects_on_disk(results_root: Path, *, stage6: bool = True, stage7: bool = True) -> list[str]:
    """Subject folders under *results_root* with stage-6 measurements (*stage6*) and/or a
    completed stage 7 (*stage7*)."""
    root = Path(results_root)
    if not root.is_dir():
        return []
    return [
        p.name for p in sorted(root.iterdir())
        if p.is_dir() and ((stage6 and _has_stage6(root, p.name)) or (stage7 and _has_stage7(root, p.name)))
    ]


@dataclass
class FolderMatch:
    """How results folders map onto the dataset's subjects."""

    #: folder -> subject_uid
    uids: dict[str, str] = field(default_factory=dict)
    #: folder -> session_id, for folders named by a session code
    sessions: dict[str, str] = field(default_factory=dict)
    #: folders no subject has (or more than one has)
    unmatched: list[str] = field(default_factory=list)


def match_folders(repo: DataRepo, folders: Iterable[str]) -> FolderMatch:
    """Each of *folders* (subject folder names) as the ``subject_uid`` it names: the subject's own
    uid, its XNAT label, a session code, then any other id the dataset has (unambiguous only)."""
    from nvitk.db.subjects import SESSION_NAMESPACE, UID, SubjectIndex

    index = SubjectIndex.load(repo)
    out = FolderMatch()
    for folder in folders:
        for namespace in (UID, "xnat_subject", SESSION_NAMESPACE, "any"):
            hits = index.lookup(folder, namespace)
            if len(hits) == 1:
                out.uids[folder] = next(iter(hits))
                if namespace == SESSION_NAMESPACE:
                    out.sessions[folder] = folder
                break
        else:
            out.unmatched.append(folder)
    return out


@dataclass
class SyncReport:
    """What :func:`sync_results` published."""

    folders: int = 0
    hemodynamics_rows: int = 0
    hemodynamics_subjects: int = 0
    morphometrics_rows: int = 0
    morphometrics_subjects: int = 0
    replaced_rows: int = 0
    skipped: int = 0
    unmatched: list[str] = field(default_factory=list)
    empty: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Hemodynamics ({NEUROVASQ_PIPELINE_ID}): {self.hemodynamics_rows:,} row(s) of "
            f"{self.hemodynamics_subjects:,} subject(s).",
            f"Morphometrics ({TOF_MORPHO_PIPELINE_ID}): {self.morphometrics_rows:,} row(s) of "
            f"{self.morphometrics_subjects:,} subject(s).",
        ]
        if self.replaced_rows:
            lines.append(f"Replaced {self.replaced_rows:,} earlier row(s) of those subjects.")
        if self.skipped:
            lines.append(f"Skipped {self.skipped:,} subject result(s) already in the dataset.")
        if self.unmatched:
            shown = ", ".join(self.unmatched[:10]) + (" …" if len(self.unmatched) > 10 else "")
            lines.append(f"{len(self.unmatched):,} folder(s) match no subject of the dataset, left out: {shown}")
        if self.empty:
            lines.append(f"{len(self.empty):,} folder(s) had no rows to publish.")
        return "\n".join(lines)


def _existing_subjects(repo: DataRepo, pipeline_id: str) -> set[str]:
    try:
        df = repo.get("image_measurements", columns=["subject_uid", "pipeline_id"], cohort_id=False,
                      use_sqlite=False)
    except Exception:  # noqa: BLE001 (no table yet)
        return set()
    if df is None or df.empty:
        return set()
    return set(df.loc[df["pipeline_id"].astype(str) == pipeline_id, "subject_uid"].astype(str).unique())


def _keys(frame: pd.DataFrame) -> pd.Series:
    """The upsert key of each row of *frame* as one string (missing parts as ``<NA>``; a frame
    index read back from Parquet as ``3.0`` is the same key as ``3``)."""
    parts = frame[_UPSERT_KEY].copy()
    parts["frame_index"] = pd.to_numeric(parts["frame_index"], errors="coerce").astype("Int64")
    return parts.astype("string").fillna("<NA>").agg("|".join, axis=1)


def _select_folders(repo: DataRepo, folders: list[str], match: FolderMatch,
                    subjects: Iterable[str] | None) -> list[str]:
    """*folders* restricted to *subjects*: folder names, subject uids, or one cohort id."""
    tokens = [str(t).strip() for t in (subjects or ()) if str(t).strip()]
    if not tokens:
        return folders
    wanted = set(tokens)
    if len(tokens) == 1:
        try:
            members = repo._cohort_subject_uid_set(tokens[0])
        except Exception:  # noqa: BLE001
            members = None
        if members:
            wanted = set(members)
    return [f for f in folders if f in wanted or match.uids.get(f) in wanted]


def sync_results(
    results_root: Path | str,
    *,
    repo: DataRepo | None = None,
    subjects: Iterable[str] | None = None,
    measurements: str = "all",
    replace: bool = True,
    skip_existing: bool = False,
    keep_unmatched: bool = False,
    build_sqlite_index: bool = True,
    progress: Callable[[str], None] | None = None,
) -> SyncReport:
    """Publish the neurovasq results under *results_root* into *repo* (the working dataset).

    *subjects* limits the folders (folder names, subject uids, or one cohort id); *measurements*
    is ``all``, ``hemodynamics`` or ``morphometrics``. All rows are written in one rewrite.
    """
    say = progress or (lambda text: log.info(text))
    do_s6, do_s7 = MEASUREMENTS[str(measurements).lower()]
    repo = repo or resolve_repo()
    root = Path(results_root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Results folder not found: {root}")

    report = SyncReport()
    folders = subjects_on_disk(root, stage6=do_s6, stage7=do_s7)
    say(f"Matching {len(folders):,} result folder(s) to the dataset's subjects…")
    match = match_folders(repo, folders)
    folders = _select_folders(repo, folders, match, subjects)
    report.folders = len(folders)
    if keep_unmatched:
        for folder in match.unmatched:
            match.uids.setdefault(folder, folder)
    report.unmatched = [f for f in folders if f not in match.uids]

    skip6 = _existing_subjects(repo, NEUROVASQ_PIPELINE_ID) if skip_existing and do_s6 else set()
    skip7 = _existing_subjects(repo, TOF_MORPHO_PIPELINE_ID) if skip_existing and do_s7 else set()

    frames6: list[pd.DataFrame] = []
    frames7: list[pd.DataFrame] = []
    uids6: set[str] = set()
    uids7: set[str] = set()
    todo = [f for f in folders if f in match.uids]
    for i, folder in enumerate(todo, 1):
        uid = match.uids[folder]
        if i == 1 or i % 25 == 0 or i == len(todo):
            say(f"Reading results {i:,}/{len(todo):,} ({folder})…")
        got = False
        session = match.sessions.get(folder)

        def tag(rows: pd.DataFrame) -> pd.DataFrame:
            if session and not rows.empty:
                rows = rows.assign(session_id=session)
            return rows

        if do_s6 and _has_stage6(root, folder):
            if uid in skip6:
                report.skipped += 1
            else:
                rows = tag(build_image_measurement_rows_from_stage6(subject_uid=uid, stage6_dir=_stage6_dir(root, folder)))
                if not rows.empty:
                    frames6.append(rows)
                    uids6.add(uid)
                    got = True
        if do_s7 and _has_stage7(root, folder):
            if uid in skip7:
                report.skipped += 1
            else:
                rows = tag(build_image_measurement_rows_from_stage7(subject_uid=uid, stage7_dir=_stage7_dir(root, folder)))
                if not rows.empty:
                    frames7.append(rows)
                    uids7.add(uid)
                    got = True
        if not got and uid not in skip6 | skip7:
            report.empty.append(folder)

    if not frames6 and not frames7:
        say("Nothing to publish.")
        return report

    new = repo._enforce_measurement_columns("image_measurements", pd.concat(frames6 + frames7, ignore_index=True))
    report.hemodynamics_rows = sum(len(f) for f in frames6)
    report.morphometrics_rows = sum(len(f) for f in frames7)
    report.hemodynamics_subjects, report.morphometrics_subjects = len(uids6), len(uids7)
    if frames6:
        pcomm = count_pcomm_rows(pd.concat(frames6, ignore_index=True))
        log.info("stage6 PCOMM rows: LPCOMM=%d RPCOMM=%d", pcomm["LPCOMM"], pcomm["RPCOMM"])

    # The subjects' earlier rows go first: always for stage 7 (the report is the whole variable
    # set), for stage 6 unless *replace* is off (then an upsert keeps what this run lacks).
    scopes = {TOF_MORPHO_PIPELINE_ID: uids7}
    if replace:
        scopes[NEUROVASQ_PIPELINE_ID] = uids6
    say(f"Writing {len(new):,} row(s) into the dataset…")
    try:
        existing = repo.get("image_measurements", cohort_id=False, use_sqlite=False)
    except Exception:  # noqa: BLE001 (first publish: no table yet)
        existing = pd.DataFrame()
    if existing is not None and not existing.empty:
        drop = pd.Series(False, index=existing.index)
        for pid, uids in scopes.items():
            drop |= existing["pipeline_id"].astype(str).eq(pid) & existing["subject_uid"].astype(str).isin(uids)
        report.replaced_rows = int(drop.sum())
        existing = existing.loc[~drop]
        if not replace and uids6:
            # stage-6 upsert: the new rows win on the key, the rest stay
            existing = existing.loc[~_keys(existing).isin(set(_keys(new)))]
    if frames6:
        register_default_pipeline(repo, neurovasq_pipeline_catalog_spec())
    if frames7:
        register_default_pipeline(repo, tof_morpho_pipeline_catalog_spec())
    frames = [f for f in (existing, new) if f is not None and not f.empty]
    combined = repo._enforce_measurement_columns("image_measurements", pd.concat(frames, ignore_index=True))
    repo.write_table(
        "image_measurements",
        combined,
        provenance={
            "importer": "neurovasq_sync_results",
            "results_root": str(root),
            "pipelines": [pid for pid, f in ((NEUROVASQ_PIPELINE_ID, frames6), (TOF_MORPHO_PIPELINE_ID, frames7)) if f],
            "subjects": len(uids6 | uids7),
            "replaced_rows": report.replaced_rows,
        },
        build_sqlite_index=False,
    )
    if build_sqlite_index:
        say("Rebuilding the query index…")
        repo.build_sqlite_index()
    return report


def _resolve_ssh_credentials(
    *,
    remote_host: str | None,
    remote_user: str | None,
) -> tuple[str, str, str]:
    """Resolve (host, user, password) from args, env vars, or interactive prompts, resolving
    *host* through :data:`~nvitk.pipes.neurovasq.util.io.paths.CLUSTER_HOST_ALIASES`."""
    host = (remote_host or os.environ.get("NVITK_SGE_SSH_HOST", "")).strip()
    user = (remote_user or os.environ.get("NVITK_SGE_SSH_USER", "")).strip()
    password = os.environ.get("NVITK_SGE_SSH_PASSWORD", "")
    if not host:
        host = click.prompt("SSH hostname (short name or IP)")
    if not user:
        user = click.prompt("SSH user")
    if not password:
        password = getpass.getpass("SSH password: ")
    host_resolved = resolve_cluster_host(CLUSTER_HOST_ALIASES.get(host, host))
    return host_resolved, user, password


def _download_stage6_and_stage7_from_sge(
    *,
    subjects: list[str],
    cluster_results_root: Path,
    local_temp_root: Path,
    host: str,
    user: str,
    password: str,
    stage6: bool = True,
    stage7: bool = True,
) -> list[str]:
    """Fetch the stage-6 CSVs and the stage-7 report files (*stage6* / *stage7*) into
    ``local_temp_root``."""
    ready: list[str] = []
    with cluster_session(host=host, user=user, password=password) as session:
        for subject in subjects:
            got_any = False
            remote_s6 = _stage6_dir(cluster_results_root, subject)
            local_s6 = _stage6_dir(local_temp_root, subject)
            local_s6.mkdir(parents=True, exist_ok=True)
            for name in _STAGE6_FILES if stage6 else ():
                remote_s = str(remote_s6 / name)
                if not remote_path_exists(session, remote_s):
                    continue
                local_path = local_s6 / name
                try:
                    download_remote_file(session, remote_s, local_path)
                    got_any = True
                    log.info("Downloaded %s -> %s", remote_s, local_path)
                except OSError as exc:
                    log.warning("[%s] download failed for %s: %s", subject, name, exc)

            remote_s7 = _stage7_dir(cluster_results_root, subject)
            local_s7 = _stage7_dir(local_temp_root, subject)
            local_s7.mkdir(parents=True, exist_ok=True)
            for name in _STAGE7_FILES if stage7 else ():
                remote_s = str(remote_s7 / name)
                if not remote_path_exists(session, remote_s):
                    continue
                local_path = local_s7 / name
                local_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    download_remote_file(session, remote_s, local_path)
                    got_any = True
                    log.info("Downloaded %s -> %s", remote_s, local_path)
                except OSError as exc:
                    log.warning("[%s] download failed for %s: %s", subject, name, exc)

            if got_any:
                ready.append(subject)
            else:
                log.warning("[%s] no stage6/stage7 measurement files on cluster", subject)
    return ready


@click.command("nvitk-neurovasq-sync-measurements")
@click.option(
    "--results-path", "--output-root", "results_path",
    type=click.Path(path_type=Path),
    default=None,
    help="neurovasq results root (<subject>/neurovasq/stage6_measure, stage7_morphometrics). "
         "Default: sge.json pipelines.neurovasq local_results_root.",
)
@click.option("--subjects", default="", help="Comma-separated folder names or subject uids, or one cohort id "
              "(default: every folder with results).")
@click.option("--subjects-file", type=click.Path(exists=True, path_type=Path), default=None,
              help=".txt/.csv/.xlsx subject list (instead of --subjects).")
@click.option("--measurements", type=click.Choice(sorted(MEASUREMENTS), case_sensitive=False), default="all",
              show_default=True, help="all, hemodynamics (stage 6) or morphometrics (stage 7).")
@click.option("--replace/--update", default=True, show_default=True,
              help="Replace the published subjects' earlier rows (default), or upsert the stage-6 rows.")
@click.option("--skip-existing", is_flag=True, default=False,
              help="Leave out subjects the dataset already has results of (per pipeline).")
@click.option("--keep-unmatched", is_flag=True, default=False,
              help="Publish folders no subject has under the folder name (default: report and leave out).")
@click.option(
    "--from-source",
    type=click.Choice(["local", "sge"], case_sensitive=False),
    default="local",
    show_default=True,
    help="Target dataset: the working one (local) or the SGE cluster dataset root.",
)
@click.option(
    "--from-sge",
    is_flag=True,
    default=False,
    help="Fetch the stage-6/7 files from the cluster results tree into a temporary directory first "
         "(needs --subjects).",
)
@click.option("--remote-host", default=None, help="SSH hostname or CLUSTER_HOST_ALIASES key.")
@click.option("--remote-user", default=None, help="SSH username.")
@click.option(
    "--cluster-results-root",
    type=click.Path(path_type=Path),
    default=None,
    help="Override cluster results root (default: layout_cluster().results_root).",
)
@click.option("--build-sqlite-index/--no-build-sqlite-index", default=True, show_default=True)
def main(
    results_path: Path | None,
    subjects: str,
    subjects_file: Path | None,
    measurements: str,
    replace: bool,
    skip_existing: bool,
    keep_unmatched: bool,
    from_source: str,
    from_sge: bool,
    remote_host: str | None,
    remote_user: str | None,
    cluster_results_root: Path | None,
    build_sqlite_index: bool,
) -> None:
    """Publish neurovasq stage-6 hemodynamics (4dflow_v1) and stage-7 morphometrics (tof_morpho_v1)
    into the dataset's image_measurements."""
    Logger()
    if subjects and subjects_file is not None:
        raise click.UsageError("Provide at most one of --subjects or --subjects-file.")
    if subjects_file is not None:
        from nvitk.pipes.neurovasq.stage0_download import load_subjects

        subject_list = load_subjects(subjects=None, subjects_file=subjects_file)
    else:
        subject_list = [s.strip() for s in subjects.replace(";", ",").split(",") if s.strip()]
    do_s6, do_s7 = MEASUREMENTS[measurements.lower()]
    repo = resolve_repo(prefer_sge=(from_source.lower() == "sge"))
    temp_root: Path | None = None
    try:
        if from_sge:
            if not subject_list:
                raise click.UsageError("--from-sge needs --subjects (the cluster tree is not listed).")
            remote_results = Path(cluster_results_root or layout_cluster().results_root)
            host, user, password = _resolve_ssh_credentials(remote_host=remote_host, remote_user=remote_user)
            temp_root = Path(tempfile.mkdtemp(prefix="nvitk_neurovasq_sync_sge_"))
            log.info("Cluster staging directory: %s", temp_root)
            subject_list = _download_stage6_and_stage7_from_sge(
                subjects=subject_list, cluster_results_root=remote_results, local_temp_root=temp_root,
                host=host, user=user, password=password, stage6=do_s6, stage7=do_s7,
            )
            root = temp_root
        else:
            root = Path(results_path or layout_local().results_root)
        report = sync_results(
            root, repo=repo, subjects=subject_list or None, measurements=measurements, replace=replace,
            skip_existing=skip_existing, keep_unmatched=keep_unmatched, build_sqlite_index=build_sqlite_index,
        )
        click.echo(report.summary())
    except FileNotFoundError as exc:
        raise click.UsageError(str(exc)) from exc
    finally:
        if temp_root is not None and temp_root.exists():
            shutil.rmtree(temp_root, ignore_errors=True)
            log.info("Removed temporary cluster staging directory %s", temp_root)


__all__ = ["MEASUREMENTS", "FolderMatch", "SyncReport", "main", "match_folders", "subjects_on_disk", "sync_results"]


if __name__ == "__main__":
    main()
