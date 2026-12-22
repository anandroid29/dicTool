# CutCorr measurement guide

## Start and inspect a run

Run `python src/strainx/__main__.py` from the repository with the dependencies in `requirements.txt` installed. The Python package remains named strainx for compatibility. On this Mac, double-click **Run-CutCorr.command** in the project to use the existing cut_corr environment.

1. **Single analysis** uses one configuration. **Parametric analysis** compares settings on the same frames. **Load HDF5** opens a saved session. Old files default to a zero offset. Recompute to change the fitting method. Opening an existing result preserves its measurements.
2. **Import** a video or image sequence in acquisition order. Set the acquisition rate in Hz and the length represented by one pixel. Check the effective rate after skipping frames. For example, every fifth frame of a 1000 Hz sequence represents a 5 ms interval.
3. **ROI** selects the material whose deformation you want to measure. Exclude the chip, background and moving tool if you are measuring the workpiece. To measure the tool itself, keep its textured surface and exclude the workpiece. Use Seed and click inside the mask in a high-contrast region. The seed starts correlation propagation. The separate strain-origin line starts tracked paths for accumulated strain.
4. **Dynamic ROI** updates the mask across frames. Paint material in green, air in blue and tool in orange. Paint mode treats the tool class as excluded. Use a consistent material definition. Review the mask at contact, mid-cut and after separation. Check holes, slivers, stabilization padding and the subset-support preview. Global edits affect every frame. Frame edits affect the selected frame. Hover over shape icons for tool names. The paint classifier uses OpenCV ML when available and a deterministic NumPy/SciPy tree ensemble otherwise. Review masks after changing backends because predictions can differ.
5. **Parameters** control which surface features get correlated and how displacement becomes strain. The run screen estimates remaining time from elapsed time and overall progress. Unequal frame costs can make early estimates unstable.
6. **Results** show the field over the image. The sidebar scrolls to exports and trajectory controls. Streaklines follow markers. The temporal sequence composes motion over longer intervals. Frame scaling adjusts contrast independently. Sequence or fixed limits make different frames visually comparable. Set colour coverage to 100% to inspect extremes, or use clipping flags. Check the underlying values before interpreting a saturated region.

## What each setting measures

| Setting | Meaning and trade-off |
| --- | --- |
| Subset radius | Size of the texture patch used for each correlation. Large patches stabilize matching and can blur a narrow shear band. |
| Grid spacing | Distance in pixels between measured centres. Smaller spacing produces more overlapping samples. It cannot restore missing texture. |
| Strain window | Half-width of the local least-squares plane in pixels. A radius of 14 px on a 3 px grid spans 4 grid intervals each way, up to 9 × 9 centres. Windows in the same grid bin may yield identical curves. |
| Minimum support | Fraction of the correlation subset that must remain usable. An overly permissive setting can accept weak matches near the boundary. |
| Shape order | Affine motion or a more flexible quadratic fit. The latter needs stronger texture. |
| ZNSSD | Residual cost of matching normalized subsets. Lower is better. Check coverage too, since rejecting many difficult points can lower the median cost. |
| Temporal span | Number of acquisition intervals composed for one result. Longer spans can reduce velocity scatter and obscure brief events. |

Displacement u and v are horizontal and vertical changes over an interval. Velocity divides that motion by elapsed time. The symmetric part of the velocity gradient gives strain rate in inverse seconds. Tensor shear is half the engineering shear. Equivalent strain rate combines the components using plastic incompressibility to infer the out-of-plane term. Accumulated strain depends on material history and the chosen origin. A missing path can leave an empty region even when local strain rate is measurable.

## Establish the noise floor

1. Acquire stationary frames before loading under the same lighting, magnification, exposure and acquisition rate. Include them in the run. Use several independent unloaded intervals when possible. Avoid baseline pairs overlapping the loaded event, especially for sliding temporal windows.
2. Select displacement, velocity or strain rate. Open **Quality report** in the sidebar. In a sweep select the case. Pair numbers are one-based positions on the current timeline. Select the measurement pair and an inclusive unloaded range excluding that pair. Click **Compare**. For example, if pairs 1–5 are stationary, compare pair 6 with 1–5. Those numbers are illustrative.
3. CutCorr pools finite absolute baseline readings and takes their 95th percentile. If the floor is 0.002 per second, an absolute reading of 0.003 exceeds it. Orange marks exceedances, blue marks readings at or below the floor, and blank locations lack common support. The percentage uses only centres finite in every selected pair. Coordinates are fixed in the image, so moving material may enter or leave this comparison.
4. Keep the same range while stepping through measurement pairs and click Compare again. Re-estimate for each field, spatial window, edge offset, grid and temporal span. Hold out an unloaded pair to check how many false positives appear. Overlapping subsets are correlated. The threshold is an empirical screening rule, not a statistical confidence interval. No measurement is changed by the report.
5. Accumulated strain, valid masks and correlation cost have diagnostic displays only. A zero-motion threshold for instantaneous fields does not model accumulated drift. Curve noise describes roughness across parameter settings and can also respond to curvature. It cannot establish a physical noise floor.

## Resolve an edge without forcing a peak

Start with **ROI edge offset = 0** for the original least-squares fit. Repeat with one grid spacing, e.g. 3 px on a 3 px grid. The offset is rounded down to grid steps. A value below one step has no effect.

- At valid centres missing an axial neighbour, the solver tries a smaller window by subtracting the offset in grid steps, retaining at least one step of radius. It uses the smaller plane only with at least six samples and a full-rank fit. This also affects boundaries of internal holes.
- If the original plane lacks support, the solver looks along eight grid directions for a supported plane within the offset and original radius. A shift cannot jump an invalid centre along the search direction. The slope of that plane is an estimate shared with a nearby centre. It adds no independent measurement. Unsupported centres remain blank.
- No outside-ROI pixel is created. A narrow window can increase noise. Check raw texture, cost, valid centres and the stationary benchmark together. A large local value is more convincing if it persists over neighbouring frames and reasonable window sizes.

For sweeps, select an x parameter and fix the remaining settings. Add a second axis for 3D. The graph previews the median until you hover. F freezes a probe and R releases it. ROI mean, median and P95 of absolute readings describe the whole measured region. A thin edge can occupy less than 5% of the ROI, so inspect a probe there as well. The valid-mask summary counts centres and depends on spacing. Across grids, also compare the valid fraction in each case card. Multi-frame Quality uses the validity mask because one ZNSSD cost is unavailable for composed motion.

## Validation on this Mac

The local 11-interval HDF5 session was read without writing it. With a 14 px radius and 3 px grid, changing the offset from 0 to 3 px changed 916–922 equivalent strain-rate readings per interval at a numerical difference above 1e-10 per second. Finite counts were unchanged. The whole-ROI absolute P95 shifted by less than 0.5% per interval. This is a sensitivity check. No stationary interval or known edge ground truth was supplied.

Run `QT_QPA_PLATFORM=offscreen PYTHONPATH=src python -m pytest -q` to repeat automated checks. Tests include synthetic affine and curved motion, gaps, single/sweep agreement, seed placement, quality maps, dynamic painting and graph rendering. Physical touch hardware and native CUDA require separate validation.
