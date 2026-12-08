# Main GUI (napari)

`nvitk-gui` is a full [napari](https://napari.org) workbench built on nvitk: nearly the
entire {doc}`CLI tool catalog <../api/cli-catalog>` is available as a form-driven dock
alongside napari's own layer viewer, plus mesh and point-cloud tools, a session pipeline recorder,
and its own image reader that takes priority over napari's built-ins.

```{code-block} bash
nvitk-gui
```

The GUI stack is part of every install — the conda package and both `install.sh` variants.

## Layout

The main window (`nvitk.gui.app.run_app`) is napari's viewer plus a right-hand group of
panels, each its own dock, tabbed together. It is for images, meshes and labeling only: setting up
an analysis dataset, importing measurements and statistics live in `nvitk-statmodels`
({doc}`../stats-gui/index`).


| Panel | What it's for |
|---|---|
| **Imaging** | The full tool catalog (below), form-driven via magicgui, with the tool search bar. Its title bar carries **▤ Results**, which opens the results window (below) at any time, closed or not, and the theme toggle (the light theme also turns the canvas behind the images white; the dark one keeps it black). |
| **Labels** | Label selection for any label layer, whatever tool is selected (below). |
| **Meshlab** | Meshes and point clouds, MeshLab/ParaView style (below): surfaces from labels, click-to-edit, clean/repair, smoothing, remeshing, alignment, measurements, vessel centerlines, image ↔ mesh ↔ points conversion, colouring, mesh time series. |
| **Image properties** | Spacing, affine, orientation, and other metadata for the active layer. |
| **DICOM tags** | DICOM header inspection. |
| **DICOM browser** | Look inside a DICOM folder before loading: studies, series and files from the headers alone; load or export only what you tick, with header edits and anonymization (below). |
| **Spectral** | Philips spectral base images (SBI): virtual monoenergetic images at any keV (live slider), iodine density, virtual non-contrast, effective Z, electron density, and HU–keV curves (below). |
| **Data** | Load subjects' images from XNAT or from local pipeline folders. *XNAT setup* (server, projects to index, scan mapping) fills the imaging index (`nvitk.db.imaging_index`), kept apart from any analysis dataset. |
| **Labeling** | Manual segmentation and re-segmentation of a label layer: Napari's brush, bucket and polygon plus a magic wand, an editable area, grow / shrink / smooth, slice interpolation, merge / split / renumber (below). |
| **QC** | Quality-control review panels for pipeline outputs (subjects from the imaging index or local folders). |
| **Export** | Layer export to disk, view captures, and **scenes**: the whole viewer saved to one file and opened again where it was left (below). |
| **Layers** | Layer management, a "record pipeline steps" toggle, and the CT display window picker (below). |
| **Pipeline** | Writes the recorded step sequence (open/mesh/export/...) as JSON. |

*File ▸ Open Folders… (several)* opens several folders at once (Ctrl / Shift-click in the
dialog) — DICOM series folders, for instance, each loaded through nvitk's reader; dropping
several folders on the viewer does the same.

**The mouse wheel scrolls panels; it does not change settings**
(`nvitk.gui.core.wheel_guard`): scrolling over a dropdown never changes its choice, and a
spin box or slider only takes the wheel once clicked into — otherwise the panel underneath
scrolls. Choose from a dropdown with a click or the arrow keys.

**Activity indicator** (`nvitk.gui.core.activity`): the main window's status bar says what is
running — loading files or DICOM series, a tool, a Meshlab operation, a Labeling operation, a
pipeline, a DICOM scan or export, saving or opening a scene — with a bar (filled as far as the
work has got when it says, sweeping when it does not) and the time it has run; "✓ Done … (s)"
or "✗ Failed …" stays a moment after anything that took more than half a second. Reading
files, DICOM series, scenes and a pipeline's output happen on a worker thread, so the window
keeps redrawing meanwhile (clicks wait until it is done). A tool from the Imaging tab runs on
the GUI thread: its line is shown before it starts, but the window cannot redraw until it
ends.

Cluster work shows there too. A *Run SGE* submission reports as it goes: preparing (staging
the job), uploading, submitting. After that, a "Cluster: *tool* on “*layer*”" line stays
for as long as the job runs. The state comes from polling (`nvitk.gui.sge.poll`): the
`.done` marker every few seconds and `qstat` every 15 s (`query_sge_job_states`). It reads:
- submitted (job *N*)
- queued (job *N*)
- running (job *N*)
- held, suspended, or in error (Eqw), as `qstat` reports them
- finishing (job *N*): the job has left the queue and the marker is not written yet
- done: then the download, the import and the remote clean-up each show their own line
- failed (exit *N*)

A Voxelwise run sent to the cluster is followed the same way: its line holds until all its
jobs have left the queue. With several things running, the line shows one of them with
"· +*n* more", and its tooltip lists them all.

**Scenes** (`nvitk.gui.io.scene`; *Export ▸ Scene*): *Save scene…* writes the whole viewer
to one `.nvscene` file — every layer (images, labels, surfaces, points, shapes, vectors,
tracks) with its data, placement, display (colormap, window, opacity, label colours and
names, the labels shown), metadata (the source file's affine and axes, so a layer still
exports as before), the layer folders (and which are folded), nvitk's per-layer state (mesh
fields and colouring, mesh series, image masks), and the view (2D/3D, axis order, slice,
camera, grid, active layer). *Open scene…* (or opening / dropping a `.nvscene` file) asks
whether to replace the layers there are or add to them, and says what, if anything, could
not be restored. Replacing closes the tool windows bound to the old layers (vessel CPR,
cross-sections). The layers are added with the canvas in 2D and the saved view (3D
included) is put back once they are all in. Tool windows and the overlays they draw (the
CPR's centerline, control points, station and plane; the cross-sections' centerlines and
picks) are not part of a scene: run the tool again on the restored layers. The file is a
zip: `scene.json` (the manifest), each array as a standard `.npy`, the rest pickled — open
scenes you or someone you trust saved. *Compress* makes a smaller file, more slowly.

Keybindings: <kbd>Ctrl</kbd>+<kbd>T</kbd> transpose axes, <kbd>Ctrl</kbd>+<kbd>O</kbd> open,
<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>S</kbd> save the active layer,
<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>L</kbd> show the Labels panel with the cursor in its
filter. A bottom dock streams the shared nvitk logger's output.

### Panels and panel windows

Every panel — nvitk's tabs, napari's own docks (layer list, layer controls, console, plugin
docks) and the orthogonal views — is a dock (`nvitk.gui.core.workspace`), and can live in
the main window or in a **panel window**: a window of its own, on any screen, holding any
mix of panels, tabbed or side by side.

- **Pop out one panel**: double-click its **tab**, or use the ⧉ button / a double-click on
  its title bar, or right-click the tab or title bar ▸ *Pop out … into its own window*. It
  opens in a panel window (half the screen; move it to another monitor); the panels it was
  tabbed with stay where they are. ⧉ again (⧈) puts it back in the main window at the tab it
  came from. ⛶ fills the screen with a panel.
- **Put panels together on another screen**: right-click a panel's tab or title bar ▸
  *Move to window* ▸ one of the open windows, *as a tab* or *beside* the panels there (or *A
  new window*). Or drag a panel by its title bar and drop it on that window — it joins as a
  tab of the panel under the pointer; dropped on another popped-out (floating) panel, the two
  get a window of their own. Inside a panel window, drag title bars and tabs to rearrange,
  as in the main window. Example: pop out the DICOM browser to a second screen, then *Move to
  window ▸ DICOM browser — beside* on the layer list and on the orthogonal views.
  (napari's floating docks use the system title bar, whose drags Qt cannot see: move those
  with the menu.)
- **napari's layer list and layer controls with the nvitk tabs**: right-click their title
  bar (or the Panels menu) ▸ *Tab with the nvitk panels*, or drag the title bar onto the tabs;
  *Back to napari's left side* puts them back (controls above the list).
- **Panels menu** (in every window's menu bar): show or hide any panel and do any of the
  above for it; *New empty window*, *Move all panels to a new window*, *Return all panels to
  the main window*, *Dock all floating panels*.
- Closing a panel window gives its panels back to the main window; a window whose last
  panel leaves closes itself. Dragging a title bar moves that panel only, not its tab group.
  The results window is the exception: closing its own window just closes it, and it comes
  back there (below).

The layout is remembered in `gui.json`: the main window's dock state, plus every panel
window's panels, dock state, geometry and whether it was open (`panel_windows`; the single
`workspace_layout` of earlier versions is read once as one window). A layout saved before
panels became separate docks (`dock_layout_version` < 2) keeps napari's docks and the
orthogonal views where they were and regroups the nvitk panels as tabs once.

### Layer folders

The 📁 button beside napari's new-layer buttons groups the selected layers into a
**folder**; folders nest (*New subfolder from selected layers* in a folder's menu). A
folder's header sits above its first layer, its layers are indented beneath it:

- the ▾ / ▸ arrow folds and unfolds it, the box shows or hides every layer in it;
- a click on the header selects all its layers (so napari's delete, duplicate… act on
  the folder), a double click renames it, the right button opens its menu (rename,
  move the selection in, ungroup, delete with its layers);
- dragging a layer between two layers of a folder puts it in that folder, dragging it
  out takes it out, and dragging a folded folder moves the whole folder.

Membership is the layer's `metadata["nvitk_folder"]` path (`"CT/Masks"`); folders exist
through their layers. *Show folders in the layer list* in the 📁 menu switches back to the
flat list without forgetting them (`nvitk.gui.core.layer_folders`).

### Label selection

The **Labels** panel lists the labels of a label layer: Labels layers and Image masks
with few integer values. It follows the active layer, or the one picked in its *Layer*
list. Each label has a checkbox to show or hide it and a colour dot to recolour it.
The *Mapping* names the ids (eICAB, TotalSegmentator, …), and the filter box narrows
long vocabularies by name or id. **All** and **None** act on the labels the filter
shows.

Each label layer's row in napari's layer list also carries a **▾** button. It unfolds the
row to list that layer's labels underneath it, and **▴** folds it back. Each line shows a
show/hide box, the label's colour as drawn on the canvas, and its name. Click a line to
show or hide that label; <kbd>Alt</kbd>+click shows only that label (and again brings the
others back). Click the colour dot to recolour a label. **All** and **None** act on the
whole layer, and **Panel** opens the full Labels panel on it. A list longer than twelve
labels scrolls with the mouse wheel. The layer's own eye (visibility box) keeps working
while its labels are unfolded.

- **Double-click** a label line to rename it in place: <kbd>Enter</kbd> keeps the name,
  <kbd>Esc</kbd> cancels, and an empty name brings the vocabulary's back. Names given by hand
  are kept in the layer's metadata (`nvitk_label_names`), win over the vocabulary's
  everywhere a label is named (pickers, Labeling, Meshlab), and travel with the layers
  derived from it.
- **Right-click** a label line for its menu: *Rename…*, *Change colour…*, *Show only this*,
  *Show all*, *Go to label* (its centre's slice, the camera on it), *Edit in the Labeling
  tab*, and *Delete label N* — which clears its voxels; on a Labels layer
  <kbd>Ctrl</kbd>+<kbd>Z</kbd> brings them back, an Image mask (no undo) asks first.

Names come from the layer's own vocabulary: the one picked for it in a picker, otherwise
the one guessed from its name, path and contents. Each layer keeps its own, so moving
between two segmentations never names one with the other's labels. Every picker (this
panel and the layer list) edits the same per-layer filter, so they always agree.

## Labeling

The **Labeling** tab (just before **QC**) is for drawing a segmentation by hand or
correcting one (`nvitk.gui.labels.labeling`; the operations are in
`nvitk.gui.labels.editing`). It follows the active label layer. Its Draw tools work in the
**orthogonal views** as well as on the canvas (see *Labeling in the views* under
[Orthogonal views](#orthogonal-views)). Every edit — a brush
stroke or any tool here — goes through Napari's history, so <kbd>Ctrl</kbd>+<kbd>Z</kbd>
(or *Undo*) takes back one at a time, and the layer list, the Labels panel and the
orthogonal views follow undo and redo too.

- **Layer.** The label layer drawn on, and the *Reference* image the intensity tools read
  (one on the same grid). *New…* makes an empty Labels layer on the reference's (or the
  active image's) grid, with its placement and metadata, and starts painting label 1. An
  Image mask is offered *Convert to Labels* (brush and undo need a Labels layer).
- **Layer display (Napari controls).** Napari's own layer controls — the very ones of its
  layer-controls dock — for the label layer (opacity, blending, colour mode, contour, show
  selected, the editing modes, brush…) and for the reference image (opacity, blending,
  contrast limits, auto-contrast, gamma, colormap, interpolation…), each folded under its
  header; they follow the layer and the reference picked.
- **Label.** The active label: its colour (click to change), id, and name — typing shows the
  names of the layer's vocabulary, and picking one makes its id the active label; any other
  text, with <kbd>Enter</kbd>, names the label. *New id* takes the next unused id. The list
  shows every label with its voxel count (click: draw with it; double-click: rename;
  right-click: show only, go to, merge into the active label, delete), and below it the
  active label's size in voxels, mm³ and mL, and *Go to*.
- **Draw.** Napari's tools — *Pan*, *Paint*, *Erase*, *Fill* (bucket), *Pick* — and the
  tab's own, which work in the orthogonal views as well. A **right-drag erases** with the
  brush whatever the tool (on the canvas and in the views; one stroke, one undo) and the tool
  comes back on release.
  - **Polygon**: click the corners (on the canvas in a 2D view, or in an orthogonal view),
    then double-click — or click the first corner — to fill it with the active label in that
    plane; a yellow path shows it while drawn, *Cancel* (or <kbd>Esc</kbd> in the views)
    drops it. The corners are placed in the layer's own voxels whatever the view's axis
    order or the layer's spacing (Napari's own polygon mode, picked from its controls,
    switches to this one).
  - **Magic wand**: click a voxel and the region grown from it through similar reference
    intensities joins the active label (in the slice, or through the volume with *3D*).
    **Drag** to add a region at every voxel the cursor reaches (one undo step for the
    drag); <kbd>Shift</kbd> takes out instead; **<kbd>Alt</kbd>+drag** tunes the tolerance
    live from one seed (right: wider) — the region shows as it changes and the value stays
    in the box. On the **3D canvas** a click grows from the voxel the image shows there (the
    brightest along the ray for MIP, the first at the iso threshold for iso, the plane's for
    a plane, else the first structure in the display window), through the volume; a drag
    still turns the view. The growth is configurable — these settings are shared by the
    three region tools: *Tolerance ±* (the wand's) in % of the reference's display window
    (default 10 %) — or of the box's intensity range, see *Box* — or in absolute units;
    *Smoothing* (a Gaussian of σ voxels first, so noise no longer breaks the region into
    single voxels); *Seed average* (the seed value is the mean around the click);
    *Connectivity* (faces, or all neighbours); *Max distance* from the click in mm (stops
    leaks); *Close gaps*; *Fill holes*; *3D*.
  - **Flood** (adaptive): the region within *k* standard deviations of its own mean, both
    learned again from what it took in for a few *Rounds* — it settles on the structure's
    spread instead of a guessed tolerance. Click, drag, <kbd>Alt</kbd>+drag (tunes *k*), in
    2D or 3D, like the wand.
  - **Vessel** (vessel flood): grows through Frangi's vesselness at the vessel *Radius*
    range (bright or dark vessels), from the seed's vesselness down to the *Vesselness ≥*
    fraction of it, and no darker than the seed by more than *Intensity within* — so it
    runs along a vessel and stops where a blob or the background touches it, then takes in
    the vessel's wall. 3D by default; <kbd>Alt</kbd>+drag tunes the fraction.
  - **Tracer** (vessel tracer): click points along a vessel — on the canvas (2D or 3D), in
    any orthogonal view, on any slice. The cheapest path between them follows the lumen
    (vesselness and intensity); it shows as yellow dots on the canvas and a yellow line in
    the views. Double-click or *Fill* labels, as *Fill* says:
    - *tube* — a tube around the path, its radius measured from the lumen point by point
      (or a fixed *Tube radius*);
    - *intensities around the path* — a segmentation guided by the path: every voxel out to
      the largest *Radius* whose intensity lies in the range of the path's own voxels (their
      2–98 %, widened by *Range ±* % of the window — of the box's range with *Intensity range
      from the box*) and that connects to the path through such voxels, after *Smoothing*;
      holes are filled. A structure as bright that does not touch the vessel stays out.

    The path stays after a fill: <kbd>Ctrl</kbd>+<kbd>Z</kbd>, change the settings and *Fill*
    again; the next click starts a new path. *Undo point*, *Cancel*.
  - **Smart brush**: a brush (its size, 3D with *3D brush*) that paints only the voxels under
    it that go with the intensity at its centre — the brush's voxels split in two by Otsu, or
    within *Tolerance ±* % of the window.

  With the drag tools (the region tools in 2D, the smart brush) a drag draws, so
  <kbd>Ctrl</kbd>+drag pans the canvas; the wheel zooms as always. **Hold the Pan
  key** (<kbd>Q</kbd> by default; set it in the Draw card, it is remembered) to pan with any
  tool: while it is down the tool is *Pan* — a left-drag moves the canvas, and in the
  orthogonal views a left-drag pans the view — and letting go brings the tool back. A polygon
  or a traced path being drawn waits meanwhile. The key is heard wherever the focus is
  (canvas, views, tabs, panel windows), except while typing in a text box. Brush size, *Preserve
  other labels* (write only over background and the active label — the region tools also
  stop growing at other labels), *Restrict to this layer's labels* (below), *3D brush / fill*,
  *Fill contiguous only*, *Outlines*
  (drawn in the orthogonal views even when the canvas is in 3D, where Napari cannot draw
  them), opacity, *Undo* / *Redo*. Napari's own brush paints on the **3D canvas** too: on the
  first label the ray meets (Napari's rule) or, where there is none, on the voxel the image
  shows (the reference, else the top visible image on the grid). Every region tool runs on
  the GPU when the GPU toggle is on ({mod}`nvitk.segmentation.interactive`).
- **Restrict to this layer's labels** (Draw card) is a rule on the layer's own labels. Tick
  the labels it is about in its list. The background is listed too, unticked by default.
  *All labels* means every label but the background, new ones included as they are drawn,
  which is also the default. Two modes:
  - *Only over the ticked* is *preserve labels* the other way round. The brush, the bucket
    and every tool write only over the ticked labels, so a structure can be drawn inside an
    existing one, e.g. a thrombus inside the aorta, without spilling over its edge. The
    eraser clears only the active label, as with preserve labels, so the labels painted over
    are safe from it. Erased voxels become background.
  - *Never over the ticked* protects them instead: nothing paints over them and the eraser
    leaves them alone, while everything else stays editable, e.g. redraw around a vessel
    without touching it.
  - It applies as you paint, on the canvas (2D and 3D) and in the orthogonal views. A stroke
    over the edge never shows outside it.
  - It applies to the Refine tools, slice interpolation and *Copy slice* too.
  - Ticking it unticks *Preserve other labels*, and the other way round. Ticks are kept per
    layer, and the mode is remembered.
- **Editable area.** Restrict where anything paints: *Only where the reference is between*
  two values (*From view* takes the reference's display window — *From box* the box's
  intensity range) and/or *Restrict to* another layer's labels, in one of two modes: *only
  inside the ticked* (all its labels, or the ones ticked) or *only outside the ticked* (with
  all ticked, its background). The ticks are kept per layer (*All* / *None*), and the mode
  is remembered. A brush stroke over the edge only paints the part allowed, as you draw, and
  Undo takes back exactly that. Erasing is never restricted by this rule.
- **Box.** A box on the volume (`nvitk.gui.labels.roi_box`). *Draw box*, then drag a
  rectangle on the canvas (2D) or in an orthogonal view: it sets the box on those two axes,
  and a drag in another view sets the third (the tool in use comes back afterwards;
  <kbd>Esc</kbd> in the views cancels). *Around label* fits it to the active label (5 voxels
  more each way); the first and last voxel of each axis can be typed; *Depth* sets the axis
  across a 2D view to the slice on screen ± *n*, or *Full*. It is drawn on the canvas (a
  rectangle on the slice — faint outside its depth — or the twelve edges in 3D) and in each
  orthogonal view. Then:
  - **Crop** the reference, the labels, or every image and label layer on its grid: new
    layers placed where they came from — their affine moves by the box's corner, and so does
    the file affine they are saved with, so the crop also opens in place in other software
    (3D+t layers keep every frame; axis-reordered layers are saved in their file's order).
    The search bar's *Crop to box* does the same for the active layer.
  - **Intensity range from the box**: the relative settings — the wand's and the smart
    brush's % of the window, the vessel flood's intensity bound, the *From…* buttons — read
    the 1–99 % intensity range inside the box instead of the display window.
  - **Keep edits inside the box**: every tool and the brush write only inside it, and the
    region tools grow only there (faster on a large volume).
- **Refine the active label**, on the *Slice on screen* or the *Whole volume* (the frame on
  screen, for 3D+t): *Grow* / *Shrink* by a radius (a ball), *Smooth* (an opening then a
  closing: removes spurs, fills dents), *Fill holes*, *Keep largest* piece, *Remove islands*
  smaller than a size, and *Threshold fill* (every voxel whose reference intensity is in the
  range). Preserve and the editable area apply to all of them. These run on the GPU when the
  GPU toggle is on.
- **Between slices.** *Interpolate* fills the slices between the ones drawn for the active
  label — across the view, or along its sparsest axis — by morphing one outline into the
  next (*Shape*) or copying the nearest (*Nearest*). *Copy slice to ◀ Previous / Next ▶*
  copies the active label's outline to the neighbouring slice and moves there: draw, correct,
  copy on.
- **Manage labels.** *Merge in* (another label's voxels become the active one, its name too
  when the active one has none), *Split pieces* (each connected piece gets its own id; the
  largest keeps it), *Renumber 1…N* (names follow their labels), *Delete label*.

## CT display windows

CT is the one modality with a physically calibrated intensity scale — Hounsfield units are fixed
by definition (−1000 air, 0 water) — so a *fixed* display window shows the same tissue contrast
on every scan. Napari's default is per-layer auto-contrast, which for CT is actively unhelpful:
two scans of the same anatomy look different because one happened to include more bone in the
field of view.

The **Layers** tab therefore carries a window picker backed by
{mod}`nvitk.viz.ct_windows`, a registry of standard windows stored as level/width in HU:

| Window | Level / Width | For |
|---|---|---|
| Brain | 40 / 80 | Grey-white differentiation; the head-CT default |
| CT angiography | 300 / 600 | Contrast-filled lumen against wall and tissue |
| Vessels | 525 / 1150 (−50 … 1100 HU) | Vessels from the wall and soft tissue up to calcified plaque |
| Heart | 700 / 600 (400 … 1000 HU) | Contrast-filled chambers and coronaries, calcium on top |
| Stroke / posterior fossa | 35 / 30 | Narrow window for early infarct |
| Subdural | 70 / 200 | Extra-axial collection against adjacent bone |
| Bone | 500 / 2000 | Cortical detail and fractures |
| Soft tissue, Mediastinum, Lung, Liver, Full range | — | General review |

Choosing a preset applies it immediately to the selected Image layer. Level and width can also
be typed directly, in which case the picker switches to *Custom* — unless the values happen to
match a registered window, when it snaps back to that name. **Apply to all image layers** windows
the whole viewer at once, and **Auto** restores napari's per-layer min/max.

The same windows are in the Imaging tab's search bar (*CT display window…*). Its dialog also
takes the window as **lower / upper HU**: picking a preset shows its bounds, and typing a
bound switches to *Custom (lower / upper HU)*; the window previews live on the layer. The
dialog opens on the window the layer shows (its preset, or Custom with its bounds).

```{note}
Only CT is offered a window. MR intensities are arbitrary units with no fixed zero, so an HU
range is meaningless there — the picker detects this from layer modality metadata (falling back
to the intensity range, since CT goes well below zero and MR magnitude data never does), disables
itself, and says why. "Apply to all" skips non-CT layers rather than blanking them.
```

The registry is display-only and never modifies voxels. For intensity rescaling that feeds a
model, see {mod}`nvitk.normalization.intensity`.

## 3D+t volumes

A 4D image — a dynamic CT, a perfusion or cine series, a cardiac phase stack from
`dcm2nii --stack-phases` — opens as a **time-first** layer: napari sees a `T x X x Y x Z`
view of the `X x Y x Z x T` file (no copy) with a block-diagonal 5x5 affine, the time step on
the first axis and the file's full spatial affine on the other three.

Why it matters: napari aligns layers by their *trailing* dimensions. Time last put a 3D mask of
the same patient on world axes (Y, Z, T), so overlays never lined up and inflated the time
slider; and 4D layers had to drop their (oblique) affine to keep the slider sane. Time-first,
the spatial axes are the trailing three — exactly where every 3D layer sits — so a 3D
segmentation, a 3D tool output or a CT of another phase overlays the 4D volume voxel for voxel,
and nothing couples time and space.

- It opens like a 3D volume (axial, 2D) on its first frame; the time slider's play button is a
  cine. The slider runs in seconds when the frame interval is known.
- Tools get the array as shown (`TXYZ`, axes labelled accordingly); 3D results of a 3D+t layer
  land on its spatial grid. Export writes the file's own `XYZT` order and 4x4 affine back.
- 4D-flow phase arithmetic reads the file order through
  `nvitk.gui.core.spatial.layer_source_order`, so the flow tools work unchanged.

### Sagittal, coronal and single-slice series

napari slices a layer assuming its data axis *i* runs along world axis *i*. A file stored in
another order (a sagittal MR volume, a coronal cine, any non-axial single slice) breaks that.
In the axial view, a coronal plane is seen edge-on, and napari raises `Singular matrix` on
every repaint. Such files open **world-ordered**: the same voxels, read in world axis order
(a view, no copy), with every flip and obliquity kept in the affine.

A 2D image with a real position (localizer, surview, a single DICOM slice) opens as a
**one-voxel-thick 3D layer at that position**. It overlays the volume where the planes
cross, instead of sitting on the viewer's last two axes in coordinates of its own. Export
writes the file's own axis order (2D stays 2D) and affine back; the image properties show
the axes as displayed. Colour captures (dose sheets, tracker graphs) and plain 2D images
without a position keep the ordinary 2D path.

## Orthogonal views

The main canvas opens in **3D**, and stays in 3D when the first volume is opened (its axial
order is still set, for when you switch to 2D). Set `"gui.ndisplay": 2` in `gui.json` to open in
2D instead.

The **Orthogonal views** dock opens with the window (tabbed with napari's layer controls; a
position you give it is remembered) and shows axial / coronal / sagittal through one crosshair,
drawing every visible layer on the bound layer's grid (off-grid layers are resampled once and
cached). It follows the active layer onto volumes and 2D images. Selecting shapes, points, a
mesh or a colour capture keeps the volume already shown.

- **2D images**: a 2D active layer is shown in the first (axial) view, with the layers on its
  grid drawn over it (a 2D labels layer of the same size, say). This covers a plain 2D layer
  (a photo, a TIFF, a 2D tool output) and a positioned slice opened as a one-voxel-thick 3D layer
  (a localizer, one DICOM image, a 2D+t series; the title names its own plane). The other two
  views stay empty, and projection, plane rotation and the 3D cuts are off. Selecting a volume
  brings the three views back.
- **Projection**: the *Projection* button above the views shows a projection of the volume in
  the three views instead of slices, each along its own axis. Pick the type beside it: MIP
  (maximum), MinIP (minimum) or AIP (average). *Slab* sets a thickness in mm centred on the
  crosshair (a thin-slab projection that follows the slice); *full* projects the whole volume.
  Every visible layer is projected with its own window and colours; label layers take their
  highest id along the ray. Whole-volume projections are computed once per layer and axis
  (0.15 s on a 328×406×192 TOF with its eICAB mask), so moving the crosshair costs nothing.
  Drawing in the views is off while a projection shows, and turned planes go back to the
  volume's axes. The type and slab are remembered in `gui.json`.

- **Display follows the layers**: colormap, window, gamma, opacity, blending, the labels
  shown or hidden in a label list (the Labels panel, the layer list) — and
  **interpolation**. Each layer is magnified with its napari `interpolation2d` (napari's default,
  `nearest`, stays blocky; `linear`/`cubic` smooth), labels always nearest as on the canvas; an
  oblique plane is resliced with the matching spline order (0 / 1 / 3), and an off-grid layer set to
  `nearest` is resampled nearest. The 3D slice planes copy the interpolation too.
- **Zoom**: Ctrl+wheel, 10 % per wheel notch in proportion to the wheel's travel (touchpads and
  high-resolution wheels no longer race through the range), **about the cursor**: the point
  under the mouse stays under it, as in any image viewer (it used to jump to the middle of the
  view); double-click resets. The plain wheel steps one slice per notch the same way.
- **Resizable panes**: drag the gap between the two rows, or between the two columns (it moves
  in both rows, so the panes stay a grid), to give a view more room — the 3D card included,
  which scrolls when made small. A pane dragged to nothing collapses; drag the gap back to
  bring it out. Double-click a gap to even the panes out, double-click a view's title to show
  that view alone (and again to go back). The sizes are remembered in `gui.json`.
- **Orientation follows the image**: each view is laid out in the image's own orientation —
  the direction its orientation codes name runs to the right (and down, on the axial plane),
  the superior/inferior letter stays at the top. An RAS image reads L→R and P→A; an LPS one (a
  DICOM series) R→L and A→P, exactly as the DICOM images are stored (the radiological view).
  Changing the orientation with the orientation tools (RAS ↔ LPS, a swap of two axes) changes
  the views at once: a mirrored display shows the image as a native one of that orientation
  would look. Napari's own view settings — Ctrl+T, axis rolls, its camera — only rearrange the
  main window.
- **Outlines**: a Labels layer set to contours (*Outlines* in the Labeling tab, *contour* in its
  controls) is drawn as outlines in the views too — also while the canvas is in 3D, where
  Napari cannot draw them.

- **Labeling in the views** (`nvitk.gui.labels.ortho_edit`): the views draw with the same tool
  as the canvas — the label layer being edited (the Labeling tab's, else the active Labels layer)
  and its mode. *Paint* / *Erase* lay Napari's brush (its size, round in the layer's scale,
  *preserve labels*; a disc in the plane, or a ball through slices with *3D brush*), a white
  outline following the cursor; a drag is one stroke and one <kbd>Ctrl</kbd>+<kbd>Z</kbd>.
  *Fill* buckets the region clicked in that plane (the volume with 3D fill), *Pick* takes the
  label clicked. The Labeling tab's region tools — *Wand*, *Flood*, *Vessel* — grow from the
  voxel clicked, add a region at every voxel a drag reaches (one undo step) and tune their
  setting with <kbd>Alt</kbd>+drag (<kbd>Shift</kbd>+click removes); the *Tracer* takes points in
  any view and slice (double-click fills); the *Smart brush* paints like the brush; its
  *Polygon* takes corners in a view (double-click or the first corner fills, <kbd>Esc</kbd>
  cancels). A right-drag erases whatever the tool. With *Draw box*, a drag sets the box on the
  view's two axes; the box and a traced vessel are drawn in every view. The editable area
  applies, and the canvas, the views and
  every label list follow each stroke. With a drawing tool, <kbd>Ctrl</kbd>+click moves the
  crosshair (with *Pan* or *Polygon*, a click does, as before); <kbd>Shift</kbd>+drag still
  pans and the wheel still scrolls. <kbd>Ctrl</kbd>+<kbd>Z</kbd> / <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>Z</kbd>
  undo and redo from the panel too. A line above the views says what a click does — or why it
  cannot draw: the label layer is on another grid than the views (it is drawn resampled; select
  it so the views take its grid) or the planes are turned (reset the orientation).
- **3D+t**: a 4D layer binds like a 3D one; a *Time* slider appears above the views and stays in
  step with napari's time slider both ways, so playing the cine drives the views and the 3D
  planes too. **▶ Play / ⏸ Pause** beside it runs the cine from the panel itself (looping, rate in
  fps), moving napari's slider with it. The label shows the frame time, the cardiac phase, or — for
  a monoenergetic stack — the energy in keV.
- **3D slices**: *Show the three slices in 3D* puts the cuts on the canvas; *…and the slice
  image* draws them with the **same window, colormap and gamma** as the layer (labels keep
  their colours) and follows later edits — they used to appear in napari's default grey range.
- **Per-layer control**: a table lists every drawn layer with two checkboxes — *3D slice*
  (which layers get a slice image on the planes; default the layer bound when it was first
  drawn, and it stays so when another layer is clicked) and *Cut* (which layers the *See
  inside* cut opens; default all). Keep a mask whole while the CT around it is cut away, or
  the other way round. Several layers' slices on one plane are stacked: each one above draws a
  slightly thicker slab that wraps the one below, so it shows in front instead of fighting
  it for the same depth; an edited layer's slices are refilled. The cut goes through the
  crosshair in each layer's own grid, so a layer on another grid (a PET under a CT) is cut at
  the same place in space, not at the same voxel index.

The 3D card of the orthogonal views reports how many layers are drawn and how many were
resampled onto the active layer's grid (the names are in its tooltip). *Resample layers on
other grids* can be turned off to draw only same-grid layers. *Orientation figure on the 3D
canvas* shows a person with R/L, A/P and H/F arrows — the marker of the QC reports' 3D
renders — in the corner of the 3D view, turning with the camera
(`nvitk.gui.viz.orientation_overlay`). Both choices are remembered in `gui.json`.

**The main canvas** (`nvitk.gui.viz.main_canvas`) has its own switches in the same card, which
leave the layer list and these views alone:

- *Main canvas: resample layers into world space* — on (the default), napari draws every layer
  in world (scanner) space through its affine: an oblique or flipped acquisition is turned into
  place, and a layer on another grid is resampled into alignment with the others. Off, every image
  and label layer is drawn **as stored, on its own voxel grid** — its voxel size kept, but no
  rotation, flip, obliquity or offset, the way these views lay a volume out (2D slicing of an
  oblique series is then a plain slice through its voxels). Layers on the same grid still overlay
  exactly; layers on other grids are shown but not aligned. Meshes, points and shapes stay in world
  space. This is display only: each layer keeps its real transform, and tools, the orientation
  buttons, saving and exports always work on the real geometry (they put the real transforms back
  while they run; a layer created while it is off is placed by its real geometry).
- *Main* column of the layers table — untick a layer to hide it **on the main canvas only**: it
  stays visible in the layer list and is still drawn in the orthogonal views (its napari
  `visible` is untouched; only its canvas node is hidden, through every path napari redraws it).
- *Show the main canvas* (also **View ▸ Show main canvas**) — hide the whole main canvas: it stops
  rendering and the docks, the orthogonal views first, take its space. Closing the orthogonal
  views brings it back.

The resampling and canvas switches are remembered in `gui.json`; the per-layer choices last
for the session.

## Spectral CT (Philips SBI)

A Philips Spectral CT stores, next to each reconstruction, a *spectral base image* (SBI) series
— the per-voxel photoelectric and Compton-scatter parts of the attenuation that every spectral
result is derived from. nvitk decodes them (`nvitk.io.conversors.philips_sbi`) and derives the
results itself (`nvitk.transform.spectral`), in the **Spectral** tab (`nvitk.gui.viz.spectral_panel`):

- **Loading**: in the DICOM browser, SBI series are listed as *spectral base — opens in the
  Spectral tab*; tick and load them (or double-click) like any series. *Open SBI series…* in
  the tab picks them from a folder. A series reads in a few seconds (416 slices ≈ 4–9 s).
- **One live layer per series** (`SBI IMR, 78% · …`) on the reconstruction's own grid — it
  overlays the conventional series exactly — showing the chosen **result**: *Virtual
  monoenergetic* at the energy of the **keV slider** (40–200 keV; the layer follows the slider,
  computed on a worker thread, on the GPU when GPU computing is on), *Conventional*, *Iodine
  density* (mg/mL), *Virtual non-contrast* (HU), *Effective Z*, *Electron density* (% of
  water's), and the *Photoelectric* / *Compton-scatter* parts themselves. Each result opens with
  a fitting colormap and range (the series' CT window for HU results; a range you set is kept
  when you come back to that result).
- **Add a copy** keeps the current result as a layer of its own (40 keV beside 70 keV);
  **Energy series…** stacks monoenergetic images (e.g. 40–200 keV every 20) into one 3D+E layer
  with an energy slider, which the time tools plot.
- **Spectral curves**: *Curve at the cursor* plots HU against keV for the voxel under the mouse
  (else the orthogonal views' crosshair); *Curve over a label* for the mean over a mask's label
  (a Labels layer on the series' grid). They go to the time–intensity curve window (CSV export).
- **Calibration**: the constants that tie Philips' photoelectric / scatter pair to physics
  (reference energy 70 keV, the photoelectric share of water's and of iodine's attenuation, the
  Z_eff exponent), with the defaults measured for SBI V5.1 at 120 kVp.

The results are **nvitk's derivation, not Philips' calibrated results**: a two-process model
(photoelectric ~E⁻³ and Klein–Nishina Compton, fitted to NIST water and iodine) mapped onto
Philips' pair. Water stays at 0 HU at every energy and the 70 keV image reproduces the
conventional one (±3 HU on average); iodine follows its NIST curve to about ±10 % between 40
and 100 keV. On a contrast-enhanced cardiac study the blood pool gives ~11 mg/mL iodine, VNC
~50 HU, electron density ~106 %; bone reads as iodine on the iodine map, as on any water–iodine
decomposition. Fat comes out with Z_eff ≈ 7.2 rather than ~6.3 (Philips' photoelectric image
separates fat from water less than the physics predicts). Expect the same picture as the
workstation, not the same numbers to the HU.

## Performance (CPU threads)

The views' host work — slicing and compositing every layer, resampling off-grid layers, oblique
and CPR reformats, FFTs — runs on nvitk's shared worker pool ({mod}`nvitk.core.parallel`).
The **CPU: N / M threads** button in the Imaging dock sets the budget: default **75 % of the cores**,
presets 25/50/75 %/all, stored in `gui.json` (`"performance"`) and overridden per session by
`$NVITK_WORKERS`. The same dialog toggles napari's experimental *asynchronous slicing*.

Measured on a 512x512x416 float64 CT with a mask and an off-grid layer: a three-view redraw
dropped from 8.2 s to 18 ms. Most of that was not threading but a slicing fix — `np.take`
copied the whole Fortran-ordered NIfTI array for every slice; the views now index views of it.
Resampling the off-grid layer: 13.8 s on one thread, 0.67 s on 24.

## Time & frequency tools

| Tool | What it does |
|---|---|
| **3D+t: extract time frame** | One frame (or the one on screen) as a 3D layer. |
| **3D+t: temporal projection** | max / mean / min / std / sum / median, plus **ttp** (time to peak, s) and **auc** maps. |
| **3D+t: time–intensity curve** | The curve at the cursor voxel or over a mask label, in a window that collects curves and saves CSV — bolus tracking, enhancement. On a monoenergetic stack (`dcm2nii --stack-energies`) it is the spectral curve, HU vs keV. |
| **3D+t: stack layers** | Same-grid 3D layers → one 3D+t layer, ordered by energy for monoenergetic results or by cardiac phase when known. |
| **K-space (FFT)** | Spatial FFT (3D, or 2D slice by slice; per time point for 3D+t) shown as log-magnitude (or phase/real/imag) on the same grid. The complex data stays attached to the layer. |
| **Inverse FFT** | Back to image space from the active k-space layer, optionally keeping or removing the region painted in a mask over k-space. |
| **K-space filter** | Radial low/high/band-pass/band-stop with a Hann, Gaussian, Butterworth or ideal edge. |

All run on the GPU when GPU computing is on; the FFTs use the worker pool on the CPU.

## Quick tools: brightness / contrast

The search-bar quick operations that set a window — *Brightness / contrast*, *Rescale
intensity*, *Find contours* — take **absolute intensities** (HU for CT) on sliders spanning the
layer's data range, each with a box to type an exact value. They start on the robust 1–99 %
window expressed in intensity units, and the live preview is reverted if the dialog is cancelled.

## Tool catalog

`nvitk.gui.tools.registry` defines every tool as a `GuiToolSpec` (id, category, parameter
spec, whether it needs a reference layer or 3D data, and its run mode), merged with the
pipeline shortcuts from `nvitk.gui.pipeline.catalog`. **188 tools across 18 categories**,
each backed by the same functions documented in the {doc}`Main API Reference <../api/index>`:

| Category | Count | Examples |
|---|---|---|
| Restoration | 3 | Bilateral filter, N4 bias correction, MRI super-resolution |
| Reconstruction | 1 | Background phase correction (neurovasq's polynomial correction of the complex difference; 3D and 3D+t) |
| Filters | 18 | Sliding threshold, Hessian, Jerman vesselness, VMTK vessel enhancement (Frangi / Sato / VED), snakes, skimage thresholds and filters |
| Morphology | 11 | Dilate/erode/open/close, fill holes, connected components, ICA siphon correction, mask genus |
| Centerline | 5 | Detect/cut junctions, convert to polyline, centerline network (branches with inscribed radius), centre a centerline on the lumen |
| Segmentation | 27 | Label ops, mask boolean algebra, mask image (keep / remove regions), region growing, blood flood, ANTsPyNet brain/vessel/DKT, TotalSegmentator, eICAB, eICAB post-process |
| FastSurfer | 14 | Whole-brain aseg+DKT segmentation with cerebellum (CerebNet), hypothalamus (HypVINN) and corpus callosum modules, recon-surf surfaces, full and longitudinal pipelines, subject loading, PV-corrected label stats, aseg reduction, conforming, FreeSurfer installer, spectral sphere and the recon-surf topology chain (shown when FastSurfer and lapy are found) — see below |
| FreeSurfer | 9 | Topology tools on any mask or surface: mri_pretess, mri_mc, main component, Euler number / defects, smooth, inflate, quick sphere, mris_fix_topology and mris_topo_fixer chains. Listed only when FreeSurfer is found — see below |
| FSL | 35 | BET, FAST, FIRST, fsl_anat, SIENA/SIENAX, FNIRT/applywarp/invwarp, MCFLIRT, epi_reg, TOPUP, EDDY, DTIFIT, BEDPOSTX, PROBTRACKX2, TBSS, XTRACT, MELODIC, SUSAN, slice timing, FUGUE, fslmaths/fslstats/cluster/smoothest, any FSL command, FSL core installer — see below |
| ASL perfusion | 4 | FSL BASIL: CBF (ml/100g/min), arrival time and aCBV with oxford_asl (calibration, partial-volume correction, MNI space, atlas region tables), the BASIL fit alone, asl_file subtraction, asl_calib M0 — see below |
| Registration | 6 | FLIRT register (6/7/9/12 DOF, cost, search range) / apply; ANTsPy register (every `type_of_transform`, stage metrics, iteration schedules, masks) / apply; FireANTs register (moments → rigid → affine → greedy / SyN chains on the GPU) / apply. Each can also warp further layers with the new transform. |
| Visualization | 12 | PET/SUV hotspots, 4D-flow vectors, 4D-flow particle tracing (VMTK streamlines / pathlines), vessel cross-sections, hemodynamics, TOF morphometrics |
| Transform | 8 | Volume projection, reorient, rotate, swap axes, isotropy, resample, oblique slice |
| Interpolation | 4 | Up/down-sample selected axes (factor, spacing or size; shape-based for masks), block downsampling, interpolate masks between annotated slices, fill missing slices |
| Time & frequency | 8 | 3D+t frame / projection / time curve / stacking / frame interpolation, k-space FFT, inverse FFT, k-space filter |
| Measure | 19 | NeuroVasQ LOCs, LOC/mask hemodynamics, volume, morphometrics, Dice/Jaccard, SUV stats |
| Lab | 1 | Mouse TOF Circle-of-Willis interactive session |
| Pipelines | 3 | Pipeline CLI shortcuts |

**Skeletonization method.** Every tool that skeletonizes or traces centerlines has a
*Skeletonization method* choice: Skeletonize, Detect / cut junctions, Convert to polyline,
Centerline arc length, Centerline network, Vessel CPR and Generic cross-sections. The Mesh panel's
*Centerlines* operation has the same choice, and TOF morphometrics has it as its centerline backend.

| Method | What it does |
|---|---|
| `vmtk` (default) | VMTK Voronoi centerlines on the label's surface, between its skeleton end points: sub-voxel, centred, with the maximum inscribed sphere radius |
| `native (skimage)` | scikit-image 3D thinning, the historical behaviour; networks are re-centred on the lumen |
| `raycast (experimental)` | EXPIGEO ray probing of the surface (inverted normals → centres → MST skeleton) |

Tools that work on a voxel skeleton receive the VMTK or ray-cast network rasterized to a 1-voxel
skeleton, so junction detection and cutting behave the same with every method.

**VMTK coverage.** A single VMTK run from the widest end point to every other one traces a
shortest-path tree. It skips one segment of every loop (the circle of Willis is a ring) and
reaches nothing outside that end's connected piece. On a whole circle-of-Willis tree it recovered
about half the vessel length.

*VMTK centerlines: all branches (full network)* is the default. It works per connected piece of
the surface:
1. a first VMTK run from the widest end point;
2. further runs from other end points, keeping only what the first one skipped;
3. for any skeleton branch still missed, a run between that branch's own two ends;
4. where VMTK cannot trace a branch, the skeleton re-centred on the lumen.

On the same tree this covers 97 % of the skeleton, in about 30 s. *widest end → end points
(tree)* keeps the single run. The voxel-skeleton tools always use the full network.

**Centerline network** has a coverage choice and a *Network of* choice. Its default, *all selected
labels together*, builds one network: the bifurcations between vessels lie on label boundaries
(ICA → MCA / ACA), so per-label networks cannot contain them. Every branch and point is still
tagged with its label, and the summary gives each label's branches, length and diameter. *each
label separately* builds one network per label.

**Centre centerline on the lumen** (Centerline) moves a centerline onto the lumen centre of the
active vessel mask (the selected labels, else every label):
1. each point moves to the centroid of the lumen cross-section;
2. it then climbs the inscribed-radius ridge, where VMTK's centerlines run.

The centerline can be any Shapes path (*To polyline*, CPR, *Centerline network*), the Mesh panel's
centerline lines or points, or a skeleton mask. With none, the mask's own skeleton is centred. The
tool adds the centred paths and radius-coloured points. It reports the shift and the median
inscribed radius before → after; the radius grows when the line was off-centre. The Mesh panel has
the same operation for surfaces.

**4D-flow particle tracing (VMTK)** replaces the former PyVista streamline tool. It traces
**streamlines** (one phase, steady) or **pathlines** (released at a phase, integrated periodically
through the cycle) with VMTK's temporal stream tracer, in physical units. Seeds are planar or
volume seeds inside the mask; colour is by speed, integration time or arc length. Every phase is
traced up front, so scrubbing the cardiac phase is instant. The standalone `nvitk-neurovasq-flowshow`
viewer uses the same tracer.

*Display* picks how the traces are drawn: **lines** (the paths above), **particles**, or
**both**. Particles replay the pathlines as moving spheres, coloured like the lines, with a
fading trail. Each cardiac phase releases one cohort from the seeds, and the cohorts loop together
through the periodic cycle. Particle display always traces pathlines. A *Flow particles* panel
has play / pause, a cycle-position slider, the screen time of one cycle, particle size, and trail
length. It can also move the cardiac-phase slider along, so the phase images follow the
particles. While paused, scrubbing that slider moves the particles to the chosen phase.

Tools that act on labels run on the labels currently **shown** on a label layer — the
selection made in the **Labels** panel or from the layer's ▾ in the layer list — or on the
ids typed in the form's *Label id(s)* field. The dock (`nvitk.gui.tools.dock`) adds a
TotalSegmentator ROI checklist (shown only for that tool), a pipeline-CLI form (for the
Pipelines category; it takes the dock's spare height), the GPU toggle, the CPU-threads
button, and a "Run SGE" button (enabled per-tool via `is_sge_capable`).

Every parameter a tool declares in the registry gets a widget, whether or not the form
declares one by hand (`nvitk.gui.tools.panel._add_registry_widgets`), laid out in the
order the tool lists them. Widgets are shared between tools by parameter name; selecting a
tool gives each of its fields that tool's own caption, choices and numeric range.

### FastSurfer and FSL tools

The *FastSurfer* and *FSL* categories run the same code as `nvitk-fastsurfer` / `nvitk-fsl`
({doc}`../api/segmentation`, {doc}`../installation`). Each tool writes the layers it needs to a
run folder (its *Output directory*, or a temporary one), runs the suite, and opens the outputs as
layers placed by **their own affine** — FastSurfer's conformed grid, or the input's with
*native image* (the default); FSL's reoriented / cropped / registered grids — never assumed to
match the input. Label maps (segmentations, masks, cluster indices) open as Labels layers named
from their lookup table; reports and tables (stats files, SIENA/SIENAX, fslstats, cluster,
MCFLIRT motion) go to the results window.

Long runs — FastSurfer, FAST, FIRST, fsl_anat, FNIRT, EDDY, BEDPOSTX, TBSS, … — are **background
jobs** (`nvitk.gui.core.external_jobs`): the tool returns at once, the GUI stays usable, a
*Jobs* window lists each job with its current stage and a **Cancel** button, the activity bar
counts the time, and the outputs open when the job ends. Closing the window with jobs running
asks first and stops them. These tools manage their own outputs, so they are not recorded as
replayable steps.

**On the cluster.** *Run SGE* works for every FastSurfer and FSL tool except loading a subject and
the installers (`nvitk.gui.sge.external`). The job is staged with everything the tool reads: the
active layer, the layers its form names, layers named in a command (`{layer:NAME}`) or as
longitudinal time points, and every file or folder a path field names (bvecs/bvals — found next to
the layer's source when left blank —, acqp/index, warps and matrices, a BEDPOSTX folder, the FA
list, the FreeSurfer license). On the node the worker runs the same tool definition headless, in
the nvitk container (which carries FSL, FastSurfer and a pruned FreeSurfer), and writes an import
manifest into `.done`; the GUI downloads the files it lists and opens them exactly as a local run
does — label maps named and coloured, tables in the results window. FastSurfer, eddy, bedpostx,
probtrackx2 and XTRACT ask for a GPU node.

When FastSurfer or FSL is missing, the tool offers to install it in the background
(*FastSurfer ▸ Install FreeSurfer 7.4.1* and *FSL ▸ Install nvitk's FSL core* do it on request).
DWI tools find `bvecs` / `bvals` next to the layer's source file when those fields are blank;
`{layer:NAME}` in *fslmaths* and *Run any FSL command* stands for another layer's file, and
`{out:NAME}` in the latter names an output to open afterwards.

### FreeSurfer topology tools

The *FreeSurfer* category (`nvitk.gui.tools.freesurfer_tools`, the same code as
`nvitk-freesurfer` and `nvitk.freesurfer`) appears only when a FreeSurfer installation is found:
`$FREESURFER_HOME`, `freesurfer_home` in `external_tools.json`, `/usr/local/freesurfer`,
`/opt/freesurfer`, `~/.local/opt/freesurfer`, `~/freesurfer` or FastSurfer's installer folder. A
tool whose programs that installation lacks is not listed.

- **Volume tools** run on the active label / mask layer (*Label*: one id, or 0 for every nonzero
  voxel). *Pretess* opens a Labels layer; *Marching cubes* opens a Surface layer in scanner RAS.
- **Surface tools** run on the active Surface layer (*Marching cubes*, FastSurfer or the Meshlab
  panel): *Main component*, *Smooth*, *Inflate* and *Quick sphere* open a new Surface layer.
  *Euler number* shows FreeSurfer's Euler number, holes and defect index beside nvitk's own
  V − E + F count, which needs no license.
- **Fix topology** (`mris_fix_topology`) and **Topology fixer** (`mris_topo_fixer`) run the whole
  `recon-all` chain on a mask: pretess → marching cubes → main component → smooth → inflate →
  sphere → fixer → remove intersections, then `defect-seg`.
  - The mask becomes a minimal subject (`filled`, `wm`, and `brain` / `norm` from the *Image the
    mask came from*, scaled to FreeSurfer's white-matter level).
  - They open the surface before and after, the defects as a Labels layer and an Euler report.
  - They run as background jobs.
  - Built for the cortex, they are offered to test and compare, e.g. with *ICA siphon centerline
    correction*.

FastSurfer's own parts sit in the *FastSurfer* category:

- **Spectral sphere** projects a genus-0 surface onto the sphere with the first Laplace–Beltrami
  eigenfunctions (FastSurfer's replacement for `mris_sphere -q`). It needs FastSurfer and
  `lapy`, not FreeSurfer. Any surface is first turned so its principal axes match the
  hemisphere layout FastSurfer expects.
- **Topology chain (recon-surf order)** runs the fix chain with that sphere (`mris_sphere -q` when
  the spectral map fails, as FastSurfer does) and FastSurfer's orientation rewrite.

**License.** FreeSurfer's programs refuse to run without a license file (free:
https://surfer.nmr.mgh.harvard.edu/registration.html). Give it in *FreeSurfer license file*, or
with `$FS_LICENSE` / `nvitk-freesurfer use --license FILE`. FreeSurfer 5.x reads only
`$FREESURFER_HOME/license.txt`, so nvitk runs it from a folder of links to the installation plus
the license (`~/.cache/nvitk/freesurfer-…`) and never writes into the installation. A run
without a license stops with that explanation. These tools run on this machine only (no *Run
SGE*).

### ASL perfusion (BASIL)

The *ASL perfusion* category runs FSL's BASIL on the active ASL series, the same code as
`nvitk-fsl asl` / `basil` / `asl-file` / `asl-calib` ({doc}`../api/measure`). *BASIL perfusion*
takes the labelling (pCASL / pASL), the delays and labelling duration, the volume layout, and
optionally an M0 calibration layer (or an M0 value), a brain mask, a structural layer or an
`fsl_anat` folder, and GM / WM partial-volume layers. It runs as a background job and opens CBF
in ml/100g/min (calibrated; *inferno*), with arrival time, aCBV, the CBF variance, the
partial-volume-corrected GM / WM maps and the MNI-space maps as hidden layers; the GM / WM means
and, with *Region analysis*, the per-region CBF and ATT tables go to the results window. *Run SGE*
works for all four tools (the `fsl_anat` folder is uploaded with the job).

### Measurement results: colouring the labels

Measurements open the **results window** (`nvitk.gui.viz.results_window`): one table per run,
earlier runs kept in *History*, *Copy* as text. Above each table, *Find rows* keeps the rows whose cells contain
every term typed (space-separated) and *Find columns* the columns whose header contains any of
the comma-separated terms; the key column always stays, and the filter is kept when another
result is shown. It is a panel (*Results*) with the panels' title
bar, and it opens as a window of its own. ⧈ docks it with the nvitk panels, and it can be moved
into any panel window, tabbed or beside other panels. ⛶ fills the screen with it, and ✕ closes
it. While it is open, new results appear wherever it is. Once closed, the next measurement or
**▤ Results** on the Imaging title bar brings it back:
- in the window it was closed in, when it was in a panel window;
- as a window of its own, when it was docked in the main window or has never been shown.

Its place is remembered with the rest of the layout. Closing it clears any row highlight in the
viewer. When a measurement was taken label by label
— volumes, intensity statistics, Dice / Jaccard / surface metrics against a reference,
centerline arc length, mask hemodynamics — each label row carries a swatch of its label's
colour, and **Colour labels by** colours the measured layer's labels by any measured column,
as the Meshlab panel colours a surface by a field: pick the column and a colormap; the range
is the values' own (*auto*) or typed, with a legend beside it. Labels without a value (not
measured) turn grey; labels hidden in a label list stay hidden, and every label list follows.
*Original colours* gives the labels back the colours they had, hand-picked ones included
(`nvitk.gui.labels.visibility.apply_label_value_colors`). An image mask is turned into a
Labels layer to take per-label colours, as when a label's colour is changed by hand.

**TOF morphometrics** (Measure → *Morphometrics*, and Visualization → *TOF morphometrics* for a
stage-7 folder) shows its results the same way (`nvitk.gui.viz.morpho_results`). It adds five
results to the history:
- **vessels**: one row per vessel with the stage-7 report's columns (`morphometrics_report.csv`): the
  selected features and the high-confidence lesion flags, the same table the pipeline writes and
  the database imports (built from the run's tables for older runs).
- **all vessel measures**: one row per vessel, with every measure. That is every column of `vessel_summary.csv`
  (calibre, end-window diameters, bifurcation blanking, first / last-N-mm tortuosity, curvature
  integrals, direction angles, branching, lesion counts, worst-lesion severity and confidence),
  then the earlier measures: cow_morpho's path metrics per vessel, volumetry, and the literature
  tortuosity metrics. Names that clash with a new column get `_legacy`.
- **lesions**: severity (taper %, and diameter / area % against the healthy reference interpolated
  between a proximal and a distal window, `LESION_REFERENCE_METHOD`) and confidence
  with its flags. Clicking a row selects and centres that lesion. Absent main vessels (ICAs,
  basilar, MCAs, ACAs, PCA P1 / P2) are listed as *hypoplasia* rows: high confidence when a
  neighbouring vessel is present, low when the whole territory is missing. They have no position,
  so they get no point or extent; clicking one shows its card in the Lesion inspector.
- **segments** and **subject** (circle-of-Willis variants, asymmetry, totals).

The run folder also holds the stage-7 final report, `morphometrics_report.csv` (and the workbook's
first sheet, *Report*): 14 selected vessel features plus `has_stenosis` / `has_enlargement` /
`has_hypoplasia` and the maximum diameter %, counting **high-confidence lesions only**. It is what
the pipeline publishes to the database (`src/nvitk/pipes/neurovasq/README/M-Morphometrics.md` §6.5, §9).

*Colour labels by* on the vessel table colours the measured mask **and the vessel surfaces** by the
chosen column, in the same colours. The surfaces are one Mesh-panel surface whose vertices carry
their `label` field. The tool also draws the centerlines, the vessel surfaces in their label
colours, and the lesions as points: orange stenoses, blue enlargements, more opaque the higher
their confidence, larger the more severe.

Lesions can be analysed in the viewer:
- hovering a lesion point shows its card (severity, length, position, confidence and each penalty
  in words);
- clicking it, or its table row, opens the **Lesion inspector**. It plots the calibre along the
  measured path: the tested radius against the taper reference and threshold, the lesion's run,
  the reference window, the siphon mask and the path's other lesions. ◀ / ▶ step through them;
- *Morpho lesion extents* draws each lesion's run along its centerline;
- the lesion table's rows are tinted by confidence class: green high (≥ 0.7), yellow moderate
  (≥ 0.4), red low;
- the filter above the lesion table hides the less confident lesions in the viewer, points and
  extents alike: *all lesions*, *moderate and high*, *high only*, or any minimum confidence. Hidden
  lesions are skipped by hover, click and ◀ / ▶, and the filter is kept for later runs.

Further options:
- the case id (default: the layer name);
- cow_morpho's legacy siphon mask;
- the enlargement radius: the profile's value (`cow`: cross-section, inscribed on re-measured
  paths), the cross-section on every path, or the inscribed radius on every path;
- a running median of the cross-section radius for enlargements;
- *Parallel vessel jobs*: how many vessels (label / component jobs) are measured at once, one
  process each. The default is 1, one at a time. The results do not depend on it.
- whether to show the lesions.

### Background phase correction

*Reconstruction ▸ Background phase correction (polynomial)*
(`nvitk.gui.tools.reconstruction_tools`) is the correction neurovasq's stage 0 applies to the 4D-flow
complex difference: a smooth spatial polynomial (order 2 or 3, in voxel coordinates) fitted by
least squares on the image's background voxels — the lowest *N* % of the values (25 % by
default, as neurovasq) — and subtracted, the result floored at 0. It runs on the active layer: a 3D
image, or a **3D+t** series either **per frame** (each frame its own fit, as neurovasq does) or with
one background fitted on the **temporal mean** and taken off every frame (steadier on noisy
frames). *Signed image* is for phase / velocity maps: the background is then the lowest
|values| and nothing is clipped. An optional mask limits the fit (e.g. static tissue); *Also add
the fitted background* adds it as a layer. The result (`<name>_bgc`) is on the source's grid —
time-first for a 3D+t series — and runs on the GPU when GPU computing is on
(`nvitk.io.conversors._phase2volume_bg.subtract_polynomial_background`).

### ICA siphon correction

*Morphology ▸ ICA siphon centerline correction* opens the cavernous ICA siphon where its two
limbs touch on TOF and close a loop (`nvitk.morphology.siphon_cut`). Run it on the vessel label
map with the TOF as the reference layer; *ICA label ids* says which labels to correct (eICAB:
1 and 2).

The segmentation is kept and only the contact is removed:
- edge- and corner-only touches are repaired first (*Pretess*);
- for each remaining loop, the contact is located where the loop's TOF intensity and lumen
  radius dip, then cut by an intensity-weighted minimum cut;
- a cut is kept only if it opens the loop without splitting the vessel, costs at most 0.6 of a
  lumen slice, and stays under *Largest cut* (20 mm³) and 2 % of the vessel;
- *Re-segment* `common` first re-thresholds both ICAs with one shared Otsu threshold.

The earlier correction (per-ICA Otsu, erosion, a ball cut, thickness recovery) shrank the whole
ICA and was removed on 2026-10-23.

The result adds three layers: the corrected label map, the removed voxels and the corrected
centerlines. The results window lists, per label, β₁ before and after, the loops cut and left,
the voxels pretess removed, the mm³ cut and removed, the volume change, and the centerline
length. With *Output directory* set, `siphon_correction.json` (every cut attempt, and
|ΔL − ΔR| of the two ICAs' volume changes) and the QC figures are written there too. The
command line is `nvitk-morph siphon-correct --tof TOF.nii.gz -i labels.nii.gz -o corrected.nii.gz`
(`--method`, `--no-pretess`, `--resegment`, `--max-cut-mm3`, `--out-dir`).

### eICAB post-process

*Segmentation ▸ eICAB post-process* runs stage 1's eICAB post-process
(`nvitk.pipes.neurovasq.util.eicab.eicab_postprocess`) on a label layer, with the TOF as the
reference layer. Each step can be switched off:

- drop the anterior choroidals;
- re-segment every label at its local half maximum;
- ICAs / basilar down to the image floor along a multi-scale Frangi tree;
- split the vertebral arteries off the basilar (LVA 19 / RVA 20);
- grow the ACAs / MCAs / PCAs / SCAs along the tree, in competition, with the ACA guard: each side
  of the AComm starts that side's front, and the ACAs stay within 5 mm of the midline;
- the ICA siphon correction (minimum cut).

The label ids of each step can be changed. The result is a new `… pp` Labels layer, with the
new vertebral labels named. The results window lists, per label, the voxels before and after,
each extension and how it ended, the distal growth (mm³) and the siphon cuts. With *Output
directory* set, the mask and `eicab_postprocess.json` are also written there. The steps are
described in the NeuroVasQ pipeline docs (stage 1).

### Mask image: keep / remove regions

*Segmentation ▸ Mask image: keep / remove regions* (`seg_mask_image`, backed by
`nvitk.segmentation.mask_ops.apply_mask_to_image`) keeps the voxels of an image that lie in a
mask's labels — or removes them — with a binary or a multilabel segmentation:

- **Which layer is which.** *Image* and *Mask / segmentation* are layer fields; leave either
  on *(none)* and it is the active layer. So: select the image and pick the mask, or select
  the mask and pick the image.
- **Which labels.** The ids typed in *Mask label id(s)*; else the labels the mask
  **shows** — its filter from the layer list's ▾ or the Labels tab (with the mask active, the
  form's own *Label id(s)* too); else every label.
- **Mode**: *keep inside the labels* (the rest is removed) or *remove inside the labels*.
- **Removed voxels become** the *image minimum* (air on a CT, the background of an MR), a
  *value*, or *NaN* (the result turns floating point). The image's dtype is kept when the
  value fits in it.
- **Margin mm** grows (+) or shrinks (−) the region first, as a Euclidean distance in
  millimetres with the image's spacing — keep an organ plus a 5 mm rim, or its core.
- **Crop to the kept region** cuts the result to the region's bounding box, placed exactly
  where it was (its translate moves by the crop's origin).
- **Output**: a new image layer named after both (`ct_in_seg`, `ct_without_seg`), with the
  image's colormap, window and placement — or *Replace the image*.

A mask on another grid is resampled onto the image's (nearest); a 3D mask applies to every
frame of a 3D+t image, and a 3D+t mask of the same shape frame by frame. It runs on the GPU
when the GPU toggle is on. The former *Filters ▸ Mask: keep inside / keep outside* tools are
this one; their ids still run (`TOOL_ID_ALIASES`).

### Vessel CPR (curved planar reformation)

*Visualization ▸ Vessel CPR* (`nvitk.gui.viz.vessel_cpr_panel`), run on a lumen label layer
with an optional intensity image, opens the vessel flattened along its centerline: arc length
across, millimetres from the centerline up and down, the calibre profile under it and the true
perpendicular cross-section beside it. A click picks a station; the cut angle, the ray, the
station count and the centerline (its control points in 3D, or *Edit on image* drags) can be
changed.

- **Retouching the lumen** (*Mouse: Paint / Erase*, *Brush* radius in mm): drag on the flat
  image or on the cross-section. Every point under the brush there is a point in the volume, so
  a stroke paints (erases) a ball of that radius around each one, into the lumen layer itself:
  only the vessel's label is written or erased, the other labels are kept, and the stroke is
  one undo step (*Undo*, or Ctrl+Z on the canvas). A right-drag erases while painting. The flat
  image and the calibre are rendered again from the new mask, through the same centerline
  (*Reset centerline* derives it again). Napari's own brush on the volume updates the panel too.
- **A 3D+t intensity image plays**: with an image that has time, a *Frame* row appears — play /
  pause, a frame slider and the speed (fps). The frames are sampled straight from the image
  layer along the reformation, so playing costs no resampling of the volume; Napari's time
  slider and the panel's follow each other. The lumen, the centerline and the calibre are the 3D
  mask's.

## Meshlab panel

`nvitk.gui.mesh` puts {doc}`nvitk.meshlab <../api/types-transform>` in a dock, the tab
after **Labels**. The active layer decides what can run: a Surface (mesh), a Points layer,
an image / labels layer, or a mesh time series.

| Category | Operations |
|---|---|
| Create | Surfaces from labels / mask, isosurface of an image, convex hull |
| Edit (click on the surface) | Erase around a click (or keep only inside), keep / delete the piece under a click, push / pull the surface, smooth around a click |
| Select (on the surface) | Brush, screen box, piece under a click; grow / shrink, invert, all, clear; delete, keep or copy the selection |
| Clean & repair | Merge duplicates and drop degenerate faces, keep largest / drop small / split pieces, fill holes, orient faces; VMTK: cap open ends, remove marching-cubes kites |
| Smooth | Taubin (volume-preserving) or Laplacian; VMTK Taubin / Laplace |
| Remesh | Decimate, subdivide (Loop / butterfly), isotropic remesh (even triangles), remesh through voxels (watertight), clip at a click; VMTK isotropic remesh, decimate, subdivide |
| Transform & align | Translate / rotate / scale, ICP onto another surface or cloud, principal axes |
| Measure | Area, volume, sphericity, topology (holes, genus), curvature maps, cross-section at a click; VMTK surface curvature, area / volume / shape index |
| Vessels & tubes | Centerlines and diameter profile with the VMTK / native / ray-cast method (VMTK: all branches, loops and separate pieces, or one tree; native / ray-cast lines optionally re-centred on the lumen; per-branch length, tortuosity, curvature, min / max diameter, stenosis; bifurcation angles — click a row of the table to see that branch or junction), centre any centerline layer on the lumen, vessel cross-section at a click, local thickness map; VMTK branches & bifurcation angles (surface coloured by branch), centerline sections, distance to centerlines, flow extensions; ray-cast skeleton + EXPIGEO descriptors (experimental) |
| Compare | Distance maps and ASSD / Hausdorff |
| Convert (image ↔ mesh ↔ points) | Mesh → mask or signed-distance image on any grid, mesh → points (vertices or uniform samples), mask → points, points → mask (dots or filled), points → mesh, sample an image onto a surface or cloud |
| Point cloud | Surface reconstruction (Poisson, MeshLab's screened Poisson and ball pivoting, IMLS, implicit, alpha shape, hull), voxel / random downsampling, outlier removal, normals |
| Time (3D+t) | Area and volume over time (plot, ejection fraction), track a surface through time, displacement / speed maps, temporal smoothing, frame interpolation, extract a frame |

**Ray-cast skeleton + EXPIGEO descriptors (experimental).** This implements the base method of
Layachi et al. (MICCAI 2026):
1. Each surface vertex casts a cone of rays along its inverted normal.
2. The ray hits give a centre and a radius (spatial medians).
3. The centres are voxelized into skeleton vertices, joined by a minimum spanning tree, pruned of
   spurs, and close vertices are merged.

The skeleton is added as lines plus a radius-coloured point cloud. The surface gets one field per
descriptor:
- the radius gradient ‖∇R‖ (aneurysm necks, stenoses);
- termination likelihood (closeness to a branch end);
- blockage at the leaves (whether the end is closed);
- geometric sphericity (sphere-like vs tube-like: high on bulbs and aneurysms);
- projected flow.

It is offered for experimentation and used by default nowhere.

**Surfaces from labels.** The labels of the active layer are listed with their names and
colours; tick the ones to mesh (filter, *All*, *None*). The output can be one layer per
label (gathered in a layer folder, each in its label's colour), one layer coloured by
label, one merged surface, or groups. For groups, tick a group's labels, press *Add ticked
labels as a group*, name it, and go on with the next; the groups are also plain text
(`Left: 1,2 ; Right: 3-5`). A 3D+t mask gives time series.

**Picking a point.** Operations that need a point (cross-sections, clip, the edits) do not
read the cursor. *Run* arms them (the button turns into *Cancel picking*), and the next
click in the viewer runs them: in 3D the click is cast into the scene and lands on the
front-most face of the active surface (or the nearest point of a Points layer); dragging
still rotates the camera. A red *picked point* marker shows where it landed. *Undo edit*
puts back what the last edit changed — a crop, an erase, a move of several layers — up to 20
steps back.

**Selecting.** The **Selection** card, always on screen under *Active layer* whatever operation
is chosen, holds the selection tools: **Brush**, **Box** and **Piece** stay on — every stroke,
box or click selects — until clicked again, and move on to whichever surface or points layer
becomes active (another kind of layer switches them off). **Add / Remove / Replace** say how
each stroke, box or click combines with the selection (with *Replace* each one starts a new
selection); the brush radius and *Box: front side only* sit beside them. **All**, **Invert**,
**Clear**, **Grow** / **Shrink** (by the rings given), **Delete**, **Keep only** and **Copy
out** (to a new layer) act at once on the active layer; Delete and Keep only can be undone
(*Undo edit*). The card says how much is selected. Running an operation from the form
switches an armed card tool off.

The same tools are also *Select* operations in the form. The selection is per vertex (or per
point), drawn red over grey. *Brush*: Run, then drag on the surface to paint (mode *add* or
*remove*, a radius in mm); a drag that starts off the surface still turns the camera; *Done
selecting* ends it.
*Box*: drag a rectangle over the view — only what faces you, or straight through — adding,
removing or replacing; the camera waits until Done (the wheel still zooms). *Piece under a
click* takes a whole connected piece. The selection can be grown or shrunk by rings,
inverted or cleared (the layer's previous colouring comes back; every brush stroke or box
starts from the selection as it is then, so a cleared one stays cleared), and the selected part
deleted, kept alone or copied into a new layer. MeshLab's selection-based filters (delete
selected, dilate / erode, geodesic distance from the selection…) start from it and say so
when nothing is selected.

**Display.** It acts on every selected surface, points and series layer at once (a layer
without the chosen field keeps its colouring). *Colour by* a solid colour (colour picker) or any per-vertex field an
operation attached (curvature, distance, diameter, thickness, sampled image values,
labels, displacement) or the x / y / z coordinates, with a colormap and an automatic
(2nd–98th percentile) or manual range. Opacity, shading and face normals for surfaces, and
**Show**: *Faces*, *Wireframe* and *Points* (the vertices, as dots of a set size), each on its
own — the edges over the faces (dark), the edges alone (in the surface's colour), the
vertices alone, or any mix; they follow the layer's colouring, moves and frames. Size,
symbol and 3D shading for points layers. Fields of a time series follow its frames.

**Move by hand.** Translate, rotate and scale with a live preview — every selected layer
together, about their common centre; *Apply* bakes the move into the vertices (one undo
step), *Reset* drops it. Works on surfaces, points and whole time series.

**Several meshes at once.** With several surfaces (or point clouds, or images) selected,
*Run on N layers* runs the operation on each of them, as if each were a label of one
multilabel mesh: one results table — a row per layer, or a block of rows per layer named
`"aorta · branch 2"` — every layer's curves on one plot, a row click highlighting in the
layer it came from, and **one** undo step for every layer an edit changed. The layers stay
selected. A layer an operation's own layer field names (the reference of a comparison) is
an input, not one of the runs. Operations that wait for a click on the surface run on one
layer: select it alone.

**Results tables.** Where a table row stands for something in the viewer, clicking it shows
it: a centerline branch or bifurcation is highlighted on the surface and on the centerline
points (amber over grey) and on the centerline lines (red) — the camera stays where it is; a
frame of *Measure over time* jumps the series to that frame. *Clear highlight*, another result or closing the window puts the
colouring back.

**MeshLab filters.** With [PyMeshLab](https://pymeshlab.readthedocs.io) installed (a
dependency of nvitk), the categories below the separator hold MeshLab's own filters — about
170 of them, one operation each: *Create*, *Cleaning & repair* (non-manifold repair, close
holes, small pieces…), *Remeshing & simplification* (isotropic remeshing, quadric
decimation, subdivision, uniform resampling…), *Smoothing & deformation* (HC Laplacian,
two-step, surface-preserving…), *Reconstruction & point clouds* (screened Poisson, ball
pivoting, alpha wrap, VCG, MLS marching cubes…), *Sampling* (Poisson disk, Monte Carlo,
volumetric…), *Curvature, normals & quality*, *Measures & distances* (Hausdorff, geometric
and topological measures, geodesic distance from a click…), *Booleans & pieces*,
*Selection* and *Transform & align*. Their forms are built from MeshLab's parameters, with
the defaults MeshLab computes for the active mesh; lengths take `1%` (of the bounding-box
diagonal) or a number in mm; a filter on two meshes asks for the other layer. What a filter
produces comes back as new layers (several in a folder), the changed surface (*Replace the
active layer* writes it in place, undoable), a field to colour by (MeshLab's per-vertex
*quality*: curvature, distances…), a *selected* field (red) that the next selection-based
filter (delete, dilate, geodesic from the selection…) starts from, and a table of measures.
The field shown in *Display* is what MeshLab sees as quality for filters that read it
(select by quality range, scalar smoothing…). Filters for photogrammetry (cameras,
rasters, textures, vertex colours) and those needing an OpenGL context are not listed. The
filter list is read from PyMeshLab once per version and cached in `~/.cache/nvitk`.

**Search.** Every Meshlab operation, native or MeshLab's own, is in the Imaging tab's search bar and
the <kbd>Alt</kbd>+<kbd>F</kbd> palette (“isotropic”, “ball pivot”, “hausdorff”,
“geodesic”…): choosing one brings the Meshlab tab forward with it selected.

Meshes it adds are in world millimetres. A time series is one Surface layer that follows
napari's time slider when a 3D+t image is open, or the panel's own frame slider and play
button otherwise. *Open…* reads STL, OBJ, OFF, PLY, VTK/VTP, GIfTI, XYZ and PCD (a ParaView
`.pvd` as a series); *Save…* writes them (a series as one file per frame plus a `.pvd`).
The same files open with <kbd>Ctrl</kbd>+<kbd>O</kbd> or by dropping them on the viewer.

## DICOM browser

The **DICOM browser** tab (after **DICOM tags**) indexes DICOM folders — one or several
(*Folders…* takes several at once, *Add…* adds more to what is listed, and folders can be
dropped on the tab; a study or series spread over several folders is shown once, merged; a
folder of a patient already listed — opened with *Folders…* too — joins that patient: its
series are added, nothing listed before is replaced; a different patient starts a new list) —
or chosen files, without loading any pixels (`nvitk.io.dicom_index`): every study, its series, and each series'
files, read from the headers in parallel (the 4,737 files of a cardiac CT study take about 5
s). Series are split as nvitk's loader splits them into volumes — by `ImageType` when a series
mixes magnitude / phase or water / fat — and anything that is not a volume (ECG waveforms,
dose reports, Philips spectral base images) is listed greyed out. Expand a series to see its
files, with instance number, matrix and acquisition time.

- **Header.** Click a series or a file to show its header (sequences unfold). The header is
  shown as it will be exported: edited tags in amber (the tooltip has the original value),
  removed tags struck through.
- **Getting DICOM here.** Besides *Folders…* / *Add…* / *Files…* and dropping on the tab:
  dropping a DICOM folder or file on the **viewer** asks whether to load it straight away or
  open it here first (*Remember my choice* keeps the answer; *DICOM dropped on the viewer* in
  the browser's source card changes it — ask / load / open here, `dicom_drop_action` in
  `gui.json`). Other files dropped alongside load as usual. On the **Data** tab, *Open DICOM
  in the DICOM browser first* (under *Raw scan reader* when it is DICOM, and under the local
  pipeline's *DICOM series*) sends downloaded or local DICOM scans here instead of loading
  them; NIfTI and pipeline results still load directly.
- **Load ticked into the viewer.** Tick series, or single files of a series, and they are
  loaded through nvitk's DICOM stack exactly as opening the folder would — one volume per
  ticked series (or from just its ticked files). Double-click a series to load it at once.
- **Export ticked…** copies the ticked files as DICOM into a folder (series folders, patient /
  study / series, or flat), with the pending edits applied; the originals are never changed.
- **Editing.** Double-click a value to change it; *Add / set tag…* takes a keyword
  (`PatientName`) or a number (`0010,0010`); *Delete tag* removes the selected one. *Edits apply
  to* the file shown, its series, the ticked files, or every scanned file. Edits are pending
  until export; *Undo edit* and *Clear edits* take them back.
- **Anonymize…** replaces the patient's name and ID, removes the other identifying attributes
  (DICOM PS3.15 basic profile, subset: addresses, physicians, institution, station, device
  serial, other IDs…), keeps or shifts or blanks the dates, drops private tags, gives new
  study / series / instance UIDs that stay consistent across the files, and can blank the
  descriptions. Anonymized exports are numbered (`IM00001.dcm`), since original file names
  often hold UIDs. Text burned into the pixels (screen captures, dose screens) is not touched.

## GPU toggle

A single "GPU computing: ON/OFF" button (`nvitk.gui.tools.gpu_toggle`) calls the same
{doc}`process-wide backend switch <../api/core-backend>` as `nvitk-gui --backend`, falling
back to CPU with a log warning if no CUDA/CuPy is available. It's a global switch, not
per-filter — only tools with an actual GPU code path benefit.

## The `nvitk-io` reader plugin

nvitk registers itself as a [napari plugin](https://napari.org/stable/plugins/index.html)
(`napari.yaml`), reading `.nii`/`.nii.gz`/`.mha`/`.mhd`/`.tif`/`.tiff`/`.nd2`/`.png`/`.jpg`/
`.jpeg`/`.bmp`/`.gif`/`.dcm` and whole DICOM-series directories through nvitk's own `imread`
(and meshes / point clouds — `.stl`/`.obj`/`.off`/`.ply`/`.vtk`/`.vtp`/`.gii`/`.xyz`/`.pcd` —
through `nvitk.meshlab.io`)
rather than napari's default `imageio`-based reader. Programmatic/plugin-manager opens use
ordinary npe2 filename-pattern matching; for interactive drag-and-drop and File → Open,
`nvitk.gui.app.install_nvitk_io` additionally patches napari's `QtViewer._qt_open` so nvitk's
reader gets first refusal, falling back to napari's built-in reader only if nvitk can't open
the file.

## Command reference

```{eval-rst}
.. click:: nvitk.gui.main:main
   :prog: nvitk-gui
   :nested: full
```

```{seealso}
Full generated reference: [`nvitk.gui`](../autoapi/nvitk/gui/index).
```
