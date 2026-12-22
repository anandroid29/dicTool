# CutCorr

[Measurement guide and validation](docs/measurement-guide.md)

CutCorr is an application for 2D Digital Image Correlation (DIC). It tracks a surface (preferably speckled) through an image sequence and reports displacement, velocity, strain, and strain-rate fields.
On the Parameters page, **Auto acceleration** selects compatible hardware for
each stage. Click it to switch to **CPU only** for reproducible CPU comparisons.

This application is intended for planar, in-plane measurements. It does not
perform stereo DIC or reconstruct out-of-plane motion.

## Result semantics

strainX uses an updated-Lagrangian sequence: every image is correlated against the
immediately previous image. This distinction is important when interpreting the
results.

| Result family                           | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                |
|-----------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Displacement `u`, `v`, magnitude        | Motion from the immediately previous frame to the current frame; it is not accumulated                                                                                                                                                                                                                                                                                                                                                                 |
| Velocity `Vx`, `Vy`, effective velocity | Displacement of the frame pair, divided by the frame time interval                                                                                                                                                                                                                                                                                                                                                                                     |
| Strain `Exx`, `Eyy`, `Exy`              | First arrival history of material-path strain from the initially selected strain tracking line. Each pixel retains its first value obtained during the analysis, rather than the strain of material currently occupying it. In simple words, the software tracks a specific set of particles from an "initially selected strain tracking line", and shows the strain value when those initial particles reach that particular pixel/point in the body. |
| Equivalent strain                       | Path integral of equivalent strain rate (Von-Mises); never decreases along a material path.                                                                                                                                                                                                                                                                                                                                                            |
| Strain rate                             | Spatial gradient of velocity                                                                                                                                                                                                                                                                                                                                                                                                                           |

`Exy` is tensor shear strain, not engineering shear (`Gxy = 2 Exy`). The out of plane term is inferred from plastic incompressibility. It is a necessary modelling
assumption, as in plane DIC alone cannot establish out of plane strain components.

The strain-rate and equivalent-strain estimates assume small deformation and
rotation **per image interval**. These are not exact, but approximate instantaneous spatial rates
for finite steps. Due to this approximation, the camera's capture rate should be maximized. For example, a pure 10° rotation in one interval produces
about $0.03038$ spurious/false equivalent strain, but split in two 5° approximations, it would create only $0.00761 + 0.00761 = 0.01522$ false strain, although the ground truth should correctly remain zero. 
Hence, it is recommended to use temporal convergence checks when interpreting these fields.

## Features

- Import a video / Import an ordered image folder / Reopen a previous analysis session (HDF5).
- load a ROI (region of Interest) mask, or Draw ROI using onscreen tools, followed by dynamic (frame wise) - Contrast based Filtering/Edge Detection or Hybrid ROI masking.
- Separate chip and workpiece from air and tool by painting a few strokes on one frame.
- ICGN reliability mode, if successful correlation is priority.
- Optional mode where second order terms considered in elasticity equations, for high strains.
- Unit calibration for distance and time.
- streakline tracking
- Temporal averaging.
- Export the analysis results to Video / Image sequence / CSV / HDF5 for better presentation or further processing.

## Requirements and installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/anandroid29/strainX.git
cd strainX
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the required packages and start the application from the repository
root:

```bash
python -m pip install -r requirements.txt
python src/strainx/__main__.py
```

### Automatic acceleration

The source launcher on Apple silicon uses the local Xcode command line tools
to build a double-precision C++ affine solver in a temporary directory once
per process. If the compiler is unavailable, the SciPy solver remains usable.
No PyTorch installation is required.

- **Correlation.** Auto checks the native NVIDIA library and the CUDA device
  before dispatching first-order correlation. Second-order correlation uses the
  CPU. On Apple silicon the CPU solver runs independent seed regions in parallel.
  The image gradient and spline preparation overlap for large images. Each
  image pair follows its predecessor to preserve motion estimates and masks.
- **Hessian.** For a fixed reference subset and support, IC-GN forms the
  normalized Jacobian and factors its normal matrix once. Iterations reuse
  the factor. A changed mask or reference requires a fresh fit. The fast path
  delegates clipped support and uncertain conditioning to the checked solver.
- **Strain.** Aligned grids skip empty pixels between centres. Derivatives are
  converted back to pixel coordinates. At spacing 3 this removes about eight
  of every nine grid cells from the spatial fit. Cuts still separate materials.
  Sweeps share integral images across windows and retain only the last repeated
  grid radius.
- **Apple GPU.** Auto tries Metal on eligible float32 spatial fits of at least
  8,192 grid cells and radii of 1 to 12 cells. The first fit in a size, radius
  and component-count class returns the CPU reference. Later fits use Metal
  only if its measured time including transfers was over 10% lower and all four
  gradients agreed within relative tolerance 0.00002 and absolute tolerance
  0.000000001 with matching missing values. A failed dispatch falls back to CPU.
  The terminal prints the calibration decision. CPU only keeps native CPU
  acceleration and disables GPU selection.

The Apple silicon default caps concurrent correlation workers at half the
logical cores. Set `CUTCORR_WORKERS=1` to serialize those regions and image
preparation, or specify another positive limit. The seed partition remains
fixed when the limit changes. Set `CUTCORR_DISABLE_MAC=1` before launch to
disable both native Apple paths. The first run includes compilation overhead.

### NVIDIA CUDA build

GPU analysis uses a native C++/CUDA shared library, for which the following build tools are required

- an NVIDIA CUDA-capable GPU and compatible display driver;
- the NVIDIA CUDA Toolkit, including `nvcc`;
- CMake 3.24 or newer; and
- a CUDA-compatible C++ host compiler (64-bit Visual Studio C++ tools on
  Windows, or a supported GCC/Clang toolchain on Linux).

From the repository root, run:

```bash
python scripts/build_cuda.py
```

Run all commands from the `strainX` repository root. CMake configuration, object
files, import libraries, and the final shared library are written under the
ignored root-level directory `build/native_cuda/`, never under `src/strainx`.
Typical outputs are:

```text
build/native_cuda/bin/Release/strainx_cuda_23.dll Windows Release build
build/native_cuda/bin/libstrainx_cuda.so         Linux single-config build
```

Use `python scripts/build_cuda.py --clean` to remove only that native build tree
before rebuilding. Restart CutCorr after rebuilding and select
**Auto acceleration** on the Parameters page.

Native CUDA runs NCC seeding, affine IC-GN, wave propagation, temporal warm
starts, recovery and plane fitting. Warm starts and interpolation differences
can affect which fits converge, especially near material boundaries.
Auto routes second-order correlation to the CPU.

## Application workflow

### 1. Import

Choose one of the following sources:

- **Video:** select a video, choose frame extraction settings and the reference
  frame, and optionally set the physical size represented by one pixel. Analysis
  proceeds chronologically through frames following that reference; earlier
  extracted frames are not spliced into the forward pair sequence.
- **Image folder:** images are sorted by filename. Configure sampling, frame
  rate, an optional ROI-mask file, and pixel-to-length calibration. A file with
  `roi` in its name is offered as the ROI mask rather than as a specimen frame.
- **HDF5:** reopen a previously saved analysis directly in Results.

The effective frame rate determines the interval used for velocity and strain
rate. When no reliable rate is available, strainX uses an interval of one second.

### 2. Static ROI

Choose the full-sequence frame on which accumulated strain is zero. The canvas
shows that frame while masks are drawn. Draw the material region eligible for
pairwise analysis, load a binary mask, or use the complete image. Place the
correlation seed in a well-textured part of that ROI.

Use the **ROI / ε₀** channel buttons to switch between the blue analysis ROI and
the amber strain-origin line/curve. The main ROI remains visible in blue while
the origin is drawn, and the line is clipped to stay inside it. The origin is an
inlet or wall cross-section through which material paths continuously begin at
zero accumulated strain. It is sampled on every frame from the selected start frame onward, so
new material entering later is included. A thin wall is snapped to the nearest
measurable DIC subset layer. Both masks are required by the GUI.

Subset centres outside the analysis ROI are never admitted by Dynamic ROI.

Choose **Disabled** to use the static ROI on every frame, or **Enabled** to
configure masks before analysis.

### 3. Dynamic ROI (optional)

Choose **Review sequence** to prepare a full-resolution mask for each frame before
running DIC. The review shows material in image coordinates. Blue marks pixels outside the
static ROI. These may still be valid destinations for moving subsets. The static ROI limits
source centres and source pixels. Select a row in **Layers** to see its controls.
Higher rows win where masks overlap.

**Separating chip, air and tool.** Click **Paint material** and brush a few
strokes on one frame: **Material** on the chip and the workpiece, **Air** on the
background, **Tool** on the tool. The mask updates after each stroke and applies to
every frame. Keep strokes inside their class. A stroke that cuts across a chip
edge widens the mask. Add **Air** strokes close to the chip for a tighter outline.
Scrub through the sequence and add a stroke wherever the mask is wrong. Strokes
from all frames are combined. Larger strokes count for more, and a dot that contradicts
a large stroke on the same-looking surface is ignored. **Draw tool shape** outlines a stationary tool once
and excludes it on every frame. Black stabilisation borders are rejected
automatically, and outlines snap to the nearest image edge. Use `1`, `2` and `3`
to switch class and `[` and `]` to resize the brush.

1. **Combined** starts with every pixel in the static ROI selected. This base
   stays hidden and read-only. No dynamic mask is created until you choose
   **+ Mask** or **Remove area**. Yellow search outlines remain visible over blue.
   Draw the search area or click **Full ROI** to
   copy the Step 2 ROI into the selected drawing. The original stays hidden and read-only.
   In **Selected mask**, excluded pixels appear red. **Manual** uses the drawing directly. **Contrast**,
   **Edge Detection** and **Hybrid** detect texture. **Colour** uses a sample.
2. Use **+ Mask** to add another mask. Each mask has its own method, threshold,
   cleanup and tracking
   settings. **Selected mask** isolates the detection. **Combined** shows the
   bottom-to-top composition. Include adds, Exclude subtracts, Intersect keeps
   the overlap. The first detector defaults to Intersect so it can narrow the
   starting selection. Frame edits apply last. Older projects retain their
   original starting selection and saved operations.
   Duplicate a mask to try another detector in the same area. Existing manual
   drawings retain their original Include and Exclude channels. Switching such a
   mask to a detector uses the union of those drawings as its search area.

   Intensity uses percentages of the image range. Motion thresholds absolute
   brightness change between adjacent frames. For GrabCut, draw around the
   subject with some background outside and adjust the inset for the internal
   foreground seed. Shape keys and motion tracking are hidden for new masks.
   Existing projects retain their saved keys and tracking settings.
3. **Frame … only** corrects the displayed frame. Open **More frame options**
   for inheritance controls.
4. **Sequence settings** controls frame interpolation and review mode.
   Review interpolated shapes carefully near splits and merges.
5. In **Parameters**, choose **Subset support** below grid spacing. This applies
   to static and reviewed ROIs. Changing support preserves approved masks and
   clears results calculated with the old threshold.

Older sessions open with their enabled full-image detector converted to an
editable **Imported mask** below existing drawings. Approved masks remain
available until the setup changes.

Ctrl+Z and Ctrl+Y undo and redo mask edits across frame changes during the
current visit. Drag the timeline and release to load the new frame.

- **Independent masks** applies the detector to each image. Leave temporal
  hysteresis off for frame-independent decisions. Texture normalization and Otsu
  use the zero-strain image.
- **Saved tracking** appears for previously approved optical-flow sequences.
- **Mask options** controls the closing radius, minimum area and hole filling
  for the selected mask.
- Click the area graph or jump to empty frames and area jumps above eight
  percentage points. Review **Subset support** and **Texture quality** again
  after setting radius and spacing in Parameters. These estimate source quality.
  **Test pair** runs a fresh adjacent CPU solve without changing the saved masks.

Approval freezes the masks in a temporary bit-packed file and includes them in
exported HDF5 sessions. Changing a mask setting or edit requires another review.
The CPU and strainX 2.3 CUDA solvers clip circular subsets to the static ROI
and source material. Both check warped pixels against the destination mask
and rebuild the fit when pixels drop out. Choose 30%, 50% or full coverage.
These are support criteria, not uncertainty bounds. Gradients and interpolation
use nearest-material extension outside the masks. Failed measurements stay invalid.
The support previews cannot predict final displacement or convergence.

Reviewed first-order CUDA analysis reuses GPU buffers and prior affine fits
at eligible centres across consecutive pairs. Older native libraries use CPU
fallback for boundary fits. Second-order correlation runs on CPU.
**Live centre checks** filters displaced centres during analysis and allows
native CUDA. With Dynamic ROI off, the same static ROI constrains both frames.

To evaluate against manually labelled material, run
`python scripts/benchmark_roi_masks.py session.h5 labels`. Use full-size binary
PNGs named `frame_000000.png` etc. Zero is background. Output reports per-frame
IoU, precision and recall inside the static ROI for pixels and source grid centres.

Available controls are:

- **Automatic (Otsu):** derive the normalized threshold from the reference
  image. Turn it off to set the threshold manually.
- **Texture threshold:** a higher value keeps only stronger texture or edges.
- **Keep low contrast** selects smoother material in Contrast mode. Hover over the
  image to see the texture score.
- **Pick material side** in Edge Detection keeps the connected area reached from
  the clicked pixel without crossing a detected edge or the drawn ROI boundary.
  The clicked position is fixed in image coordinates. A gap in the edge can
  connect the two sides.
- **Keep colour / Reject colour** uses the median CIELAB colour of a clicked
  5×5 patch. Adjust the ΔE tolerance and inspect the overlay. Colour can be
  used on its own or combined with a texture method. Video import preserves
  colour by default. Previously greyscale footage provides brightness alone.
- **Minimum region size:** remove connected regions smaller than this fraction
  of the largest retained region.
- **Fill enclosed holes:** restore rejected islands completely enclosed by a
  retained material region.
- **Temporal hysteresis (±3%):** optionally retain the preceding frame's
  decision for borderline pixels. It is off by default, so the mask is the
  independently thresholded frame shown in the editor.
- **Include / Exclude overrides:** draw persistent image-space rectangle,
  polygon, or circle overrides. Reviewed masks apply these before subset
  truncation. Include wins when both channels overlap in the same layer.
- **Frame override toolbar:** scrub to any frame with the bottom transport, then
  draw frame-owned Include/Exclude/Erase corrections.
  **Copy prev** duplicates an adjacent frame's correction.
  **Set → future** stores the current correction once as the inherited default
  for following frames, while later exact-frame edits still take precedence.

The full sequence can be played or scrubbed before analysis. Frame overrides
take precedence over the global base and are stored with HDF5 sessions. The
selected zero-strain-frame mask is also used by the Parameters preview. A failed
point in one interval does not disable the corresponding image location in later
intervals.

### 4. Parameters

The current defaults are:

| Parameter | Default | Meaning |
|---|---:|---|
| Subset radius | 21 px | Half-size of the correlation subset |
| Grid spacing | 3 px | Distance between neighbouring subset centres |
| Strain window | 15 px | Half-width of the local displacement/velocity plane fit |
| Maximum iterations | 50 | IC-GN iteration limit per subset |
| Convergence tolerance | 0.001 px | Subset-edge motion threshold for stopping IC-GN |
| Correlation cutoff | 0.30 | Maximum accepted ZNSSD cost |
| Hole recovery | Neighbour retry | Second IC-GN pass seeded from accepted neighbours |
| Recovery passes | 3 | Maximum passes; stops when accepted coverage no longer grows |
| Shape order | 1 | First-order affine, six-parameter warp |
| NCC search radius | 50 px | Half-width of the integer-pixel seed search |

For unit-normalized subsets, ZNSSD lies in `[0, 4]` and equals
`2 × (1 − ZNCC)`. The default cutoff `0.30` therefore corresponds to
`ZNCC >= 0.85`; lower cutoffs are stricter.

Hole recovery can be disabled, seeded by an accepted neighbouring affine
solution, or seeded by a fresh NCC search. Recovered subsets are never filled by
interpolation: each one reruns IC-GN and must pass the same correlation cutoff.
Recovery continues only while the accepted subset count grows and stops at the
configured pass limit. GPU NCC recovery searches every failed subset and uses
accepted neighbouring motion when available. Every disconnected ROI component
is independently initialized, including after complete tracking dropout. The GPU
tries the supplied affine guess before integer rescue and uses the same
subset-edge convergence units as the CPU. These corrections require native
runtime 2.2.0 or newer; rebuild and restart after updating the source.

The strain window is measured in image pixels while samples occur only at DIC
grid points. Its regular support per axis is:

```text
2 * floor(strain_window / grid_spacing) + 1
```

At least three grid points per axis are required. The UI warns when the entered
window is too small, and the analysis uses the minimum valid window rather than
silently producing an all-NaN strain field.

Larger subsets are usually more robust and less noisy but reduce spatial
resolution. A wider strain window reduces gradient noise but smooths local strain
features. Parameters must be selected for the specimen texture, expected motion,
and feature scale; the defaults are starting points, not universal settings.

In **Parameter study** mode, subset radius, grid spacing, strain window, and
temporal span can be entered as inclusive ranges with a step. The application
runs the selected combinations on the same dataset and presents the results in
the parametric-results view for comparison. Temporal spans use motion-aware
frame windows; a span of `1` uses each frame directly. **Precompute temporal
spans during analysis** can be enabled to calculate and save the requested
temporal results before the comparison view opens. Parametric output can be
written to a separate selected folder, and completed correlation and temporal
checkpoints can be reused when a sweep is resumed.

### 5. Analysis

strainX tracks each current frame from the immediately previous one on a fresh
spatial grid. Integer-pixel NCC provides or repairs an initial guess, IC-GN
refines it to sub-pixel precision, and a reliability-guided wavefront propagates
good solutions through the ROI. The previous interval may supply numerical CPU
or GPU warm starts, but never determines which points are eligible or valid.

Before gradients or strain transport, measurements that are outside the
current frame, rejected by Dynamic ROI, non-finite, or otherwise invalid are
converted to missing values. Gradient fitting and dropout recovery are restricted
to connected valid material regions so smoothing does not bridge cuts or bleed
background values into the specimen.

After each pair is measured, material states are continuously injected through
the strain-origin region. Pair displacement advects each state and the measured
displacement gradient updates it. A path ends if the necessary pair measurement
is unavailable or it leaves the ROI; this never removes pairwise displacement,
velocity, or strain-rate measurements from future frames.

Accumulated-strain coverage is persistent and swept: once a valid material path
reaches a DIC grid element, that element remains populated on later strain
frames. The moving front therefore expands the coloured region instead of making
the existing coloured region translate or disappear. Its complete strain state
is fixed at the first arrival: later material paths only populate grid elements
that have never been encountered and cannot overwrite an existing value.

Analysis may be cancelled. Completed frames remain available in the current
session.

### 6. Results

Select a result family and field, scrub or play the sequence, inspect statistics,
reset the view, and control overlay opacity. Available families are:

- **Displacement:** `u`, `v`, and magnitude.
- **Velocity:** `Vx`, `Vy`, and effective velocity.
- **Strain rate:** `Exx`, `Eyy`, tensor shear `Exy`, and effective rate.
- **Strain:** accumulated Green–Lagrange `Exx`, `Eyy`, tensor shear `Exy`, and
  equivalent strain magnitude.

The display range can be automatic per frame, global across the sequence, or
manual. A symmetric-about-zero option is useful for signed component fields.
Statistics, colourbar values, plots, and exports ignore invalid and non-finite
pixels rather than treating them as zeros.

For a parametric analysis, the parametric-results view compares the completed
parameter combinations and lets you inspect the corresponding result sets.

## Spatial and temporal calibration

The solver always works in pixels. Pixel-to-length calibration changes only
presentation and export units:

- displacement: `px` becomes the selected length unit;
- velocity: `px/s` becomes the selected length unit per second;
- strain remains dimensionless;
- strain rate remains `s^-1`.

Enter the physical size of one pixel during video extraction, while importing an
image folder, or on the Results page. The calibration is cached in application
settings, written to extracted-frame metadata, and stored in HDF5 sessions.
Entering `0` leaves the analysis uncalibrated.

## Export

### CSV

**CSV (this frame)** exports the fields for the selected result frame. Values are
written with their applicable calibrated units.

### HDF5

**HDF5 (all frames)** stores the complete result sequence, analysis ROI,
strain-origin mask and start frame, Dynamic ROI configuration and overrides,
analysis backend, core grid/strain parameters, frame-rate information,
calibration, and result-semantics metadata.
HDF5 files can be loaded from the Import page without rerunning correlation.
Source images are referenced by path rather than embedded, so keep them available
if image backdrops are needed after moving the HDF5 file. Compatibility aliases
are retained for older sessions and integrations, but the UI presents only the
current result convention.

### Video and image-sequence export

The exporter can create a `1 x 1` through `4 x 4` panel layout. Each cell can be
configured independently as a result field, raw frame, streaklines only, or an
empty panel. Applicable field panels can choose their field, colourmap, colour
range, symmetric scale, colourbar, label, background, and optional streakline
overlay. Controls that do not apply to raw-frame, streakline-only, or empty
panels are hidden.

Supported outputs are MP4 (`mp4v`), AVI (`XVID`, `MJPG`, or lossless `FFV1`), and
a numbered PNG image sequence. Backgrounds may use the deformed frame, reference
frame, a solid colour, or transparency. True alpha transparency is preserved
only by the PNG image-sequence output; transparent pixels become black in the
available video codecs.

Temporal averaging is configured from the Parameters page. The selected span
controls motion-aware frame intervals used for displacement, velocity, strain
rate, and accumulated strain in the temporal result sequence. Temporal results
are cached as they are opened and can be exported through the same HDF5 and
video/image-sequence workflows. Parametric sweeps may also precompute their
requested temporal spans and store them in the selected parametric output
folder.

## Algorithm overview

1. Correlation images are decoded at source depth and normalized to greyscale. Colour selection reads the original frame separately.
2. The CPU path constructs quintic B-spline coefficients for sub-pixel intensity
   interpolation. The GPU path performs its corresponding interpolation and
   solver work in the native C++/CUDA library.
3. NCC finds an integer-pixel seed estimate when a global or rescue search is
   needed.

The NCC search is used both for initial global seeding and, when configured,
for rescue of failed subsets. Hole recovery can instead start from a reliable
neighbouring affine solution; in either case the subset still runs IC-GN and
must pass the normal correlation cutoff. The search and rescue radii are
measured in pixels and are separate from the subset radius and grid spacing.
4. Inverse-compositional Gauss–Newton minimizes ZNSSD for each circular subset.
5. Reliability-guided propagation prioritizes the best converged subsets and
   warm-starts neighbouring points. Each new pair resets spatial eligibility;
   previous-frame solver parameters are guesses only.
6. Local least-squares plane fits are applied to immediate displacement fields.
   Dividing by the frame interval gives velocity gradients and strain rate.
   Invalid pixels are excluded, and disconnected material components are fitted
   independently.
7. Starting on the selected zero-strain frame, new material states are seeded
   continuously through the strain-origin region.
8. States sample the pair displacement and gradient at their current positions,
   move to the next frame, and retain their own strain history.
9. Signed infinitesimal components integrate the symmetric incremental gradient.
   Green–Lagrange components are derived from the multiplicatively composed
   deformation gradient. Equivalent accumulated strain integrates the
   non-negative equivalent strain rate and therefore never decreases.

## Testing

Run the automated test suite from the repository root:

```bash
python -m pytest tests -q
```

The `tests/` directory also contains manual and hardware-dependent verification
scripts for off-screen UI/export checks, real image sequences, GPU behaviour,
memory use, CPU/GPU consistency, and HDF5 compatibility. GPU checks require the
compiled native CUDA library and compatible NVIDIA hardware; data-dependent
checks require their local sample frames.

## Important limitations

- strainX is 2D DIC. Out-of-plane displacement, perspective change, defocus, and
  major illumination changes can appear as false in-plane motion or correlation
  loss.
- Reliable measurement requires a suitable random, high-contrast speckle pattern
  and enough subset support inside the ROI.
- Automatic detectors can confuse material and tool surfaces. Review the
  sequence and correct boundaries before approving the masks.
- Accumulated strain exists only along continuously valid paths that crossed the
  selected strain-origin region. A lost path is terminated rather than having a
  missing strain increment fabricated; continuous seeding supplies later paths.
- Second-order shape functions are CPU-only in the current implementation.
- Long, high-resolution sequences retain result fields for every completed frame
  and can still require substantial system memory. GPU temporary-memory pools are
  released between frames, but GPU hardware and driver limits still apply.
- Scientific results should be validated for the camera, optics, calibration,
  specimen, loading mode, and expected deformation range before use in critical
  decisions.

## Project structure

```text
strainX/
|-- README.md
|-- requirements.txt
|-- scripts/
|   `-- build_cuda.py      Out-of-source native CUDA build entry point
|-- tests/
|-- build/                 Generated and ignored; created by build_cuda.py
`-- src/                   Python source root (not an import package)
    `-- strainx/             The actual import package
        |-- __main__.py          Application entry point
        |-- core/
        |   |-- analysis.py       Sequence orchestration, results, and persistence
        |   |-- bspline.py        CPU B-spline interpolation
        |   |-- icgn.py           CPU IC-GN solver
        |   |-- cuda_native.py    ctypes boundary and native-library discovery
        |   |-- ncc.py            Integer-pixel initial search
        |   |-- native_cuda/      C++/CUDA source and CMake project only
        |   |   |-- CMakeLists.txt
        |   |   |-- strainx_cuda.cu
        |   |   `-- strainx_cuda.h
        |   |-- rg_dic.py         CPU reliability-guided DIC and parameters
        |   |-- strain.py         Gradient fitting and strain-rate calculation
        |   |-- strain_accum.py   Continuous material-path strain transport
        |   `-- units.py          Spatial calibration and unit conversion
        `-- ui/
            |-- wizard.py         Six-stage application workflow
            |-- image_canvas.py   ROI, zoom, marker, and overlay canvas
            |-- render.py         Shared results/export rendering
            |-- video_export.py   Headless multi-panel rendering and encoding
            `-- pages/            Import, ROI, Dynamic ROI, Parameters, Analysis,
                                 Results, frame-pair, and export screens
```

## References

- Blaber, J., Adair, B., & Antoniou, A. (2015). Ncorr: Open-Source 2D Digital
  Image Correlation Matlab Software. *Experimental Mechanics*, 55(6), 1105–1122.
  https://doi.org/10.1007/s11340-015-0009-1
- Pan, B., Li, K., & Tong, W. (2013). Fast, robust and accurate digital image
  correlation calculation without redundant computation. *Experimental
  Mechanics*, 53, 1277–1289.
- Pan, B., Qian, K., Xie, H., & Asundi, A. (2009). Two-dimensional digital image
  correlation for in-plane displacement and strain measurement: a review.
  *Measurement Science and Technology*, 20, 062001.
- Baker, S., & Matthews, I. (2004). Lucas-Kanade 20 Years On: A Unifying
  Framework. *International Journal of Computer Vision*, 56(3), 221–255.
- Sutton, M. A., Orteu, J. J., & Schreier, H. W. (2009). *Image Correlation for
  Shape, Motion and Deformation Measurements*. Springer.

### Launching from a protected macOS folder

If Terminal opens the source launcher but Python cannot read the adjacent source
files, double-click `CutCorr-Standalone.command` in Finder. It contains a snapshot
of the application code and uses the existing `~/cut_corr/bin/python` environment.
It extracts the code into a private temporary directory and removes that copy on
exit. Save your results in a permanent folder. To refresh the snapshot after
committing changes, run `python3 scripts/build_mac_launcher.py` in the repository.
