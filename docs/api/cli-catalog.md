# CLI Catalog

Every nvitk command is a registered entry point (`[project.scripts]` in `pyproject.toml`).
`pyhelp` discovers and renders all of them from that same source, so this page and `pyhelp`
never drift apart.

```{code-block} bash
pyhelp                    # interactive tree; Enter on a command selects it and prints --help
pyhelp --no-interactive   # full static tree (colors)
pyhelp --flat             # legacy flat listing
```

`nvitk.cli.catalog` (`CatalogNode`, `ToolEntry`, `build_catalog_tree`,
`parse_pyproject_scripts`) parses `pyproject.toml` directly and builds the tree that both
`pyhelp` (`nvitk.util.list_cli_commands`, `nvitk.util.pyhelp_tree`) and
{doc}`nvitk-gui's Imaging dock <../gui/index>` render from — the GUI's tool catalog is a
superset that adds parameter forms on top of the same underlying command list.

`nvitk.cli` also hosts the module-level CLI implementations themselves (`ants`, `fireants`,
`morphology`, `restoration`, `filters`, `measure`, `transform`, `segmentation`) — the click
commands backing the entry points in the table below.

## Full command reference

| Command | Role |
|---|---|
| **Conversion** | |
| `dcm2nii` | DICOM → NIfTI |
| `stl2nifti` | Surface mesh → labelmap/NIfTI |
| `phase2volume` | Phase-contrast MRI → velocity volume |
| `nikon2nifti` | Nikon microscopy → NIfTI |
| **Segmentation** | |
| `nvitk-totalseg` | TotalSegmentator wrapper (local/SGE, CPU/GPU) |
| `nvitk-eicab` | eICAB TOF / Circle-of-Willis segmentation |
| `nvitk-seg` | General segmentation entry point |
| `nvitk-fastsurfer` | FastSurfer v2.5.4: whole-brain, cerebellum, hypothalamus, corpus callosum, surfaces, longitudinal |
| **Registration** | |
| `nvitk-flirt` | FSL FLIRT wrapper |
| `nvitk-fsl` | FSL suite: BET, FAST, FIRST, fsl_anat, SIENA/X, FNIRT, MCFLIRT, TOPUP, EDDY, DTIFIT, BEDPOSTX, PROBTRACKX2, TBSS, XTRACT, MELODIC, SUSAN, BASIL ASL perfusion (oxford_asl, basil, asl_file, asl_calib), fslmaths/fslstats/cluster, any FSL command |
| `nvitk-freesurfer` | FreeSurfer topology tools on any mask or surface: `info`, `use`, `pretess`, `mc` (marching cubes), `main-component`, `euler`, `smooth`, `inflate`, `sphere` (`mris_sphere -q` or FastSurfer's spectral projection), `fix-topology` (`mris_fix_topology` / `mris_topo_fixer` chain + `defect-seg`) |
| `nvitk-ants` | ANTsPy registration |
| `nvitk-fireants` | FireANTs (GPU) registration |
| **Image module CLIs** | |
| `nvitk-morph` | Morphology |
| `nvitk-restore` | Restoration |
| `nvitk-filter` | Filters |
| `nvitk-measure` | Metrics |
| `nvitk-transform` | Geometric transforms |
| **PESA-Health pipeline** — see {doc}`../pipelines/pesa-health` | |
| `nvitk-pesa-health` | Batch driver |
| `nvitk-pesa-health-ctpet` | CT/PET pipeline |
| `nvitk-pesa-health-dixon` | Dixon pipeline |
| `nvitk-pesa-health-hotspot` | Hotspot viewer |
| `nvitk-pesa-health-qc` | QC report |
| `nvitk-pesa-health-qc-portal` | QC review portal |
| `nvitk-pesa-health-sync-measurements` | Publish measurements to the DB |
| **PESA-Brain cohort pipelines** — see {doc}`../pipelines/neurovasq` | |
| `nvitk-neurovasq` | 4D-flow hemodynamics pipeline |
| `nvitk-neurovasq-flowshow` | 4D-flow interactive viewer |
| `nvitk-neurovasq-sync-measurements` | Publish hemodynamics + morphometrics to the DB |
| `nvitk-neurovasq-xnat-upload` | XNAT upload (`--replace` mirrors the local results) |
| `nvitk-neurovasq-autoqc` | Automated QC |
| **Database / sync** | |
| `nvitk-xnat-sync` | XNAT dataset sync |
| `nvitk-xnat-pipeline-sync` | XNAT pipeline-resource sync |
| **GUI** — see {doc}`../gui/index` and {doc}`../stats-gui/index` | |
| `nvitk-gui` | Napari workbench |
| `nvitk-statmodels` | Data and analysis application: dataset setup, tables and plots, statistical models (alias `nvitk-statsmodels`) |
| **General** | |
| `pyhelp` | This catalog, interactively |

```{seealso}
Full generated reference: [`nvitk.cli`](../autoapi/nvitk/cli/index),
[`nvitk.util`](../autoapi/nvitk/util/index).
```
