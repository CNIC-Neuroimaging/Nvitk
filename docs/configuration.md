# Configuration

nvitk keeps every site-specific path in JSON configuration files, never in the source. A fresh
install therefore knows *what* it needs but not *where* anything is, and the first thing to do
after installing is create a configuration.

```bash
nvitk-config init        # writes ~/.config/nvitk/{sge,settings,atlas,xnat}.json from templates
nvitk-config path        # show every directory searched, and which one is in use
nvitk-config validate    # list settings still holding <PLACEHOLDER> values
nvitk-config show        # resolved values, and the file each came from
```

## The files

| File | Holds |
|---|---|
| `sge.json` | Cluster/SGE settings and every pipeline's data roots (DICOM, NIfTI, results, model weights, containers). |
| `settings.json` | The dataset (`dataset.root`, DVC source, cluster root, Stats GUI models). |
| `atlas.json` | Atlas locations (`root`, `desikan`, `vascular`). |
| `xnat.json` | XNAT server, `default_project` and how to obtain credentials. |
| `external_tools.json` | Third-party tool locations (e.g. the FreeSurfer licence). |
| `gui.json` | Window layout; the GUI writes it for itself. |

## What a dataset keeps for itself

`catalog/dataset.json` describes a *dataset* rather than a machine, so it lives in the dataset's
`catalog/` folder (next to its `import_recipes/`) instead of here; the **Dataset** part of
`nvitk-statmodels` grows it. The XNAT setup is not a dataset's: `catalog/xnat_rules.json` lives in
the **imaging index** (`$NVITK_IMAGING_INDEX`, default `~/.local/share/nvitk/imaging_index`,
`nvitk.db.imaging_index`), which the image GUI's *Data ▸ XNAT setup* grows together with the
indexed projects' subjects, sessions and scans. Nobody writes either file by hand.

| File | Grown by |
|---|---|
| `catalog/dataset.json` | Every spreadsheet import: the column names that held the subject / visit / session / date and, in long sheets, each row's variable name (`measurement`); image sheets in long form also the region / territory, its label, its side (laterality), its variant (smoothing kernel) and the frame, the registry's identifier columns, the default visit, and one `sources` entry per imported file with its recipe (so **Re-import…** can bring a newer delivery in the same way). |
| `catalog/xnat_rules.json` (imaging index) | Every XNAT indexing (a new project is added with its visit, cohort and rule set) and the scan-mapping editor (rules made from the series descriptions a refresh met; those are kept in `catalog/xnat_series.json`). |

Without them nvitk uses packaged defaults: generic identifier column names, and no projects or
rules. `$NVITK_DATASET_CONFIG` / `$NVITK_XNAT_RULES` name other files outright;
`nvitk-config validate` checks them.

## Where they are looked for

The first directory that exists wins — the candidates are **not** merged, so "which file am I
actually using?" always has one answer, and `nvitk-config path` prints it.

| # | Location | Typical use |
|---|---|---|
| 1 | `--config-dir PATH` | One-off run against a different configuration |
| 2 | `$NVITK_SGE_JSON` / `$NVITK_SETTINGS_JSON` / `$NVITK_ATLAS_JSON` / `$NVITK_XNAT_CONFIG` | Override a single file |
| 3 | `$NVITK_CONFIG_DIR` | Per-shell or per-job configuration |
| 4 | `$NVITK_HOME/.nvitk` | Legacy; still honoured |
| 5 | `~/.config/nvitk` | **Default for an installed package** |
| 6 | `~/.nvitk` | Per-user alternative |
| 7 | `./.nvitk` | Per-project, relative to the working directory |
| 8 | `<source checkout>/.nvitk` | Developers working from a clone |

`--config-dir` also exports `$NVITK_CONFIG_DIR`, so SGE jobs, containers and any subprocess
inherit the same configuration as the command that launched them.

```{note}
Prefer `import … as cfg` + `cfg.CONSTANT` over `from … import CONSTANT` in nvitk code.
Configuration constants resolve on attribute access, so the former follows a late
`--config-dir` while the latter snapshots the value at import time.
```

## How a path is resolved

Three independent layers:

1. **Which file** — the table above.
2. **What it says** — `sge.json` is read once and cached.
3. **Which value wins** — per pipeline, as below.

A CLI flag beats configuration. For neurovasq and pesa_health this holds under `--submit local` and
`--submit sge` alike (cvit and topbrain still prefer `cluster_*` under SGE):

```
--nifti-root  →  pipelines.<id>.local_nifti_root    →  error   (local)
--nifti-root  →  pipelines.<id>.cluster_nifti_root  →  error   (sge)
```

```{note}
Under `--submit sge`, `nvitk-neurovasq` only requires the `cluster_*` roots. The local layout (the
XNAT download target) falls back to them when the `local_*` keys are unset.
```

Nothing falls back to a built-in path. An unset-but-required value raises immediately, naming
the key and every location searched:

```
Required setting "pipelines.neurovasq.cluster_nifti_root" is not configured in sge.json.
Looked in: $NVITK_CONFIG_DIR (…); ~/.config/nvitk/sge.json; …
Run `nvitk-config init` to create a starter configuration, then set the key.
```

## Which keys a pipeline needs

Only configure what you run — `nvitk-config init` writes every section, and unused ones can be
deleted.

| Section | Used by |
|---|---|
| `defaults` | Every qsub setting all pipelines start from: `sge_project`, `sge_account`, `sge_queue`, `sge_ngpu`, `sge_h_vmem`, `sge_pe_smp` |
| `paths` | Everything: cluster source tree, container image, job-script/log/err roots, host aliases |
| `sshfs` | How cluster storage is mounted on the workstation: `mount_root`, `extra_roots`, `reuse_existing_mounts`, `idle_ttl_seconds`, `options` |
| `pipelines.neurovasq` | {doc}`pipelines/neurovasq` |
| `pipelines.pesa_health_ct_pet`, `pipelines.pesa_health_dixon`, `pipelines.pesa_health_validation` | {doc}`pipelines/pesa-health` |
| `pipelines.topbrain` | {doc}`pipelines/topbrain` |
| `pipelines.cvit` | {doc}`pipelines/cvit` |
| `pipelines.eicab`, `pipelines.totalsegmentator` | The external segmentation engines |
| `pipelines.image_tools` | The `nvitk-morph` / `-filter` / `-measure` / … CLIs under `--submit sge` |
| `pipelines.voxelwise` | `nvitk-voxelwise` |

Each `pipelines.<id>` block holds everything about that pipeline: the qsub keys it overrides on
top of `defaults`, its container/script/log settings, and its `local_*` / `cluster_*` data roots.

`settings.json`'s `dataset.root` is needed by anything touching the dataset, including
{doc}`the Stats GUI <stats-gui/index>`.

`dataset.statmodels_root` is where the Stats GUI saves model configurations, reports and exports.
It is deliberately separate from the dataset: saved models are a researcher's own working
output, written far more often than the dataset changes, and are usually better placed on a
backed-up share than inside a DVC-tracked dataset. When unset it falls back to
`<dataset.root>/nvitk-statmodels`, which is where models lived before the setting existed.

```{note}
This directory is also a trust boundary. A saved config can define derived columns as Python
expressions; the Stats GUI evaluates them without prompting for configs found under
`statmodels_root`, and asks first for configs opened from anywhere else. Pointing the setting
at a shared directory therefore extends that trust to everyone who can write there.
```

## Credentials

Never put a password in `xnat.json`. nvitk resolves credentials in this order, and any of them
is a better home than the config file:

1. `~/.netrc` (set `netrc_file`; `chmod 600`)
2. the system keyring (`"password_keyring": true` — service `nvitk`, key `xnat:<server>`)
3. `$XNAT_USER` / `$XNAT_PASSWORD`

`$XNAT_SERVER` and `$XNAT_PROJECT` stand in for `server` and `default_project`, so a shared profile can be committed
while per-user details stay in the environment.

## For the CNIC team: the private configuration submodule

The real configuration — actual cluster paths, dataset roots, the XNAT server — lives in a
**private repository** mounted at `.nvitk/`, not in this public repo:

```bash
git submodule update --init .nvitk
```

Because `<source checkout>/.nvitk` is search location #8, a clone with the submodule checked
out is configured with no further steps.

```{note}
This repository already carries private submodules (`registry/containers`, `registry/models`),
so `git clone --recurse-submodules` fails for anyone outside CNIC. That is expected: the
submodules are optional, and nvitk works without them. Public users configure nvitk with
`nvitk-config init` instead.
```

### The dataset, via DVC

The dataset is far too large for git, so it is tracked with [DVC](https://dvc.org). DVC keeps a
small text pointer in git and stores the actual bytes on CNIC storage:

```
dataset/nvitk-dataset/tables/    real files, gitignored, never in git history
dataset/nvitk-dataset/tables.dvc ~5 lines: an md5 hash, a size, a path — this IS in git
.dvc/config                      the remote location (shared, committed)
```

Each pointer records a hash of its directory's contents. `dvc push` uploads anything whose hash
is not already on the remote; `dvc pull` downloads whatever the checked-out pointer names.
Because pointers are versioned in git alongside the code, checking out an older commit and
pulling gives the dataset *as it was at that commit* — the property that makes an analysis
reproducible.

The pointers are public and the content is not. A hash reveals nothing, so access is enforced
where the bytes are: only someone with the storage mounted can download them. That is what lets
`nvitk-dataset pull` work from a plain conda install with no repository clone — see
{ref}`get-the-data`.

Three targets are tracked separately so a routine pull stays small:

| Target | Size | Pulled by default |
|---|---|---|
| `catalog` | ~150 KB | yes |
| `tables` | ~19 MB | yes |
| `cache` (SQLite index) | ~1.3 GB | only with `--all` |

The index is derived from the tables and rebuilds in about 15 seconds
(`python -m nvitk.db.sqlite_index --dataset-root <root>`), so transferring it is usually the
slower option. It is tracked anyway, for anyone who would rather download than rebuild.

Maintaining it, from a repository clone:

```bash
dvc pull                                  # fetch what the current commit names
dvc status                                # is the working data in sync with its pointers?
dvc add dataset/nvitk-dataset/tables      # after changing data: re-hash
dvc push                                  # upload, then commit the updated .dvc file
```
