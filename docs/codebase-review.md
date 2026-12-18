# strainX codebase review (everything except Dynamic ROI)

Reviewed on 2026-12-18 against the working tree. Dynamic ROI is covered in
`dynamic-roi-suggestions.md` and `dynamic-roi-review-2.md`, and was being
rewritten while this review ran (`roi_detector.py` and five other files
changed at 15:32–15:36 IST), so it's left out here. Line numbers would go
stale quickly, so findings cite function names.

Finding IDs are `C-xx`.

## How this was checked

- **Read** the solver (`rg_dic`, `icgn`, `ncc`), strain fitting and transport
  (`strain`, `strain_accum`), post-processing, frame-pair kinematics, HDF5
  save/load, settings, the analysis and export threads, and the image and
  video importers. I didn't repeat what `docs/solver-audit.md` and
  `docs/small-window-strain-audit.md` already settle.
- **Static check:** `ruff` (pyflakes plus bugbear rules) on `src/` and
  `scripts/`.
- **Tests:** the full suite (21 files) on Linux without a GPU. Results:
  174 passed, 4 failed, 35 skipped (all CUDA). See C-07.
- **Reproduced every P0/P1 finding** with a script on your own frames or a
  minimal synthetic case. The evidence is under each finding.

## Summary

| ID | Pri | Finding | Effort |
|---|---|---|---|
| C-01 | **P0** | 10/12/14-bit images stored in 16-bit files: the solver rejects **every** subset (CPU, and the same rule on GPU) | S |
| C-02 | **P0** | CPU results depend on the number of cores, and the threads make it slower | S–M |
| C-03 | **P1** | Caches keyed on Python object ids serve **stale gradients** after a re-run | S |
| C-04 | **P1** | HDF5 save isn't atomic; closing the app mid-save can truncate the session; can't save over a lazily opened session | S |
| C-05 | **P1** | Sessions with ≥ 10,000 frames reload **out of order** | XS |
| C-06 | P2 | `DICParams.dynamic_roi` defaults to `"Hybrid"`, not `"None"` | XS |
| C-07 | P2 | 3 tests fail with the pytest you ship; CUDA tests unverified here | XS |
| C-08 | P2 | `cv2.imread`/`imwrite`/`VideoWriter` with non-ASCII paths on Windows | S |
| C-09 | P3 | Any image whose filename contains "roi" is taken as the ROI mask | XS |
| C-10 | P3 | Silent `except Exception: pass` hides a moved/missing reference image | S |
| C-11 | P3 | Lint: 13 unused imports, 1 unused variable; bugbear B023 hits are false positives | XS |

---

## P0

### C-01 · 10/12/14-bit images in 16-bit containers: no subsets accepted
High-speed cameras (Photron, Phantom and others) usually save 10/12-bit data
in 16-bit TIFF/PNG. Here's what happens to that data:

1. `_load_image` divides by `iinfo(uint16).max = 65535`, so 12-bit data ends
   up in **[0, 0.0625]**.
2. `infer_intensity_scale` sees a maximum ≤ 1.5 and returns **1.0**.
3. The occlusion test in `icgn.py` (`OCCLUSION_FRACTION_LOW = 12/255` of that
   scale) then marks every pixel below 0.047 as "near-black". That's about 75 %
   of the 12-bit range.
4. `MAX_OCCLUDED_FRACTION = 0.12` rejects the subset before correlation even
   runs.

The native CUDA code uses the same `infer_intensity_scale` and the same
`12/255` and `250/255` cutoffs, so the GPU path should behave the same way. I
couldn't run CUDA here to confirm.

**Reproduction:** `good_vid_frames` 330→331, ROI on the workpiece, radius 15,
spacing 10, 1 worker. The same frames were saved three ways:

| Stored as | Image max after `_load_image` | Accepted subsets |
|---|---:|---:|
| 8-bit PNG | 1.000 | **748 / 768** |
| 12-bit values in a 16-bit PNG (×16) | 0.062 | **0 / 768** |
| Full-range 16-bit PNG (×257) | 1.000 | 748 / 768 |

The comment above the cutoffs in `icgn.py` describes exactly this failure
("every subset was rejected before correlation… silently returned an empty
field"). It has come back through the container scaling.

**Fix:**
- Work out the intensity scale **once per sequence from the data**, not from
  the container type. For integer images, take the reference frame's maximum
  (or its 99.9th percentile) and round up to a bit depth:
  `bits = max(8, ceil(log2(max + 1)))`, then `scale = 2**bits − 1`.
- Store it on the analysis, pass it to both solvers, and save it in the
  session.
- Don't normalise per frame. That would change the scale between frames.
- Add a regression test: a 12-bit PNG pair must accept roughly as many
  subsets as its 8-bit copy.

### C-02 · CPU results depend on the number of cores, and threading makes it slower
`run_rg_dic` splits the grid into `os.cpu_count()` horizontal stripes
(`np.array_split` of the row-sorted points). Each stripe is a separate domain:

- **Separate seeds.** Each stripe gets its own NCC seed. Only one stripe can
  contain your chosen seed point; the others fall back to "highest local
  contrast".
- **No crossing.** Reliability-guided growth and the hole-recovery passes
  never cross a stripe boundary (`grid_map` is per domain).
- **All or nothing.** A stripe whose 13 seed candidates all fail produces
  **nothing**, a whole horizontal band (`for…else: return`).
- **No speedup.** The work is small NumPy operations in Python threads, so the
  GIL serialises it.

**Reproduction** (same pair as above, radius 15, spacing 10, workpiece ROI,
`os.cpu_count` patched):

| Workers | Accepted | Time | Points lost vs 1 worker | Max \|Δu\| on shared points |
|---:|---:|---:|---:|---:|
| 1 | **1,003** / 1,045 | **1.0 s** | — | — |
| 4 | 968 | 5.2 s | 35 | 0.050 px |
| 16 | 917 | 5.0 s | **86 (8.6 %)** | **0.093 px** |

So the same session gives different coverage and slightly different
displacements on a laptop and a workstation, and the extra threads cost
about 5× in time on this 4-core machine. Your Windows PC has more cores,
so it probably sits closer to the 16-worker row. Worth timing there.

The previous audit already noticed the symptom ("the CPU's independently
seeded row domains also leave some measurable points unreached").

**Fix:**
- Immediate: use one wavefront per **connected component** of the grid,
  regardless of cores (`n_workers = 1` already does this). It's
  deterministic and faster.
- If you want CPU parallelism later, parallelise **across frame pairs** in
  worker *processes*. Each pair only uses the previous one as a seed hint.
  Or vectorise the IC-GN inner loop. Don't use stripes.

---

## P1

### C-03 · Caches keyed on `id()` return stale data after a re-run
These caches key on Python object identities:
- `_pair_step_gradients`: `(id(result), window, gpu)`
- `_temporal_accumulated_strains`: `id(self.results)`, `id(first)`, `id(last)`, …
- `_results_token` (marker paths)
- some `results_page` caches (`id(results[0])`, `id(results[-1])`)

None of them is cleared when the analysis re-runs or a session is loaded. Two
things make the collision likely:
- `run()` calls `self.results.clear()`, so `id(self.results)` **never
  changes**.
- CPython reuses the addresses of freed objects, so new `PairResult`s can get
  old ids.

**Reproduction** (synthetic, the `_increment` helper from
`test_frame_pair_sequence.py`):
1. Four intervals with du/dx = 0.01; call `pair_kinematics(0, 3)`.
2. `results.clear()` and refill with du/dx = 0.03, as `run()` does.
3. Query again.

```
interval 0: cached du/dx = 0.0300   correct = 0.0300   id reused: False
interval 1: cached du/dx = 0.0100   correct = 0.0300   id reused: True   ← stale
interval 2: cached du/dx = 0.0300   correct = 0.0300   id reused: False
interval 3: cached du/dx = 0.0300   correct = 0.0300   id reused: False
```

The stale gradient goes straight into the accumulated strain of frame-pair and
temporal results, and it doesn't raise an error. The same applies to cached
marker paths.

**Fix:**
- Add `self.results_generation += 1` in `run`, `load_hdf5`,
  `postprocess_correlations`, `clear_deformed` and `set_reference`. Put it in
  every cache key instead of `id()`, and clear the dicts at the same points.
- Alternatively, store per-result derived data **on the result object** (or
  in a `WeakKeyDictionary`), so it dies with it.

### C-04 · HDF5 save isn't atomic, and two related failure modes
`export_hdf5` opens the target with `h5py.File(path, "w")` and writes
directly. This causes three problems:
- **An interrupted save destroys the previous file.** If the save stops
  partway (an exception, a full disk, the app closing), the previous session
  at that path is already gone and the new one is partial. Loading it reads
  whatever frames made it.
- **Closing the app mid-export kills the save thread.**
  `Wizard.closeEvent` only waits for the *analysis* worker. The `ExportWorker`
  and `_VideoWorker` QThreads are torn down while running, which Qt reports as
  "Destroyed while thread is still running" and usually aborts.
- **You can't save over a lazily loaded session.** Sessions of 512 MB or more
  keep their file open. Saving to the same path fails with h5py's *"unable to
  truncate a file which is already open"* (reproduced).

**Fix:**
- Write to `tempfile.mkstemp(dir=same_folder)`, then `os.replace`, exactly
  like `save_settings` already does.
- For the lazy case: write the temp file, close the lazy handle, replace,
  then reopen.
- In `closeEvent`, cancel or wait for any running export/video worker, or ask
  the user first.

### C-05 · Sessions with 10,000 or more frames reload out of order
`export_hdf5` names groups `frame_{i:04d}`. `load_hdf5` orders them with
`sorted(...)`, which compares strings:

```
>>> sorted(['frame_9999', 'frame_10000', 'frame_1001'])
['frame_10000', 'frame_1001', 'frame_9999']
```

A long high-speed sequence therefore reloads with its intervals shuffled, and
the displacement history, velocities and markers are silently wrong. (The
temporal groups use `{:06d}` and are fine up to a million.)

**Fix:** sort by `int(key.split("_", 1)[1])` on load, which keeps old files
readable, and write `{:06d}` from now on.

---

## P2

### C-06 · `DICParams.dynamic_roi` defaults to `"Hybrid"`
- A new install with no settings file, a headless script, or a test that builds
  `DICParams()` runs with the Hybrid texture mask on.
- The GUI pre-selects Hybrid in step 3, while the README describes Dynamic ROI
  as optional.
- The value also persists through `save_settings`, so one session's choice
  carries into the next.

Default it to `"None"`. Since Dynamic ROI is being rewritten, decide this as
part of that work.

### C-07 · Test suite health
| Group | Result | Cause |
|---|---|---|
| `test_marker_advection.py` (3 tests) | **fail** | `pytest.approx()` on lists of `(x, y)` tuples. pytest 9 rejects nested structures, `.codex-deps` ships **pytest 9.1.1**, and `requirements.txt` only pins `pytest>=8.0.0`, so these fail on your setup too. Use `np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-9)`. |
| `test_dynamic_roi_coordinates.py` (1 test) | fail | Uses `DICAnalysis.make_dynamic_roi`, which the in-progress rewrite removed. Expected for now; update or delete it with the rewrite. |
| `test_video_export_unicode.py` | pass | Only failed here because my test environment lacked matplotlib, which `requirements.txt` already lists. |
| CUDA (`test_cuda_stage_parity`, `test_gpu_pipeline_optimizations`, parts of `small_window`/`solver_audit`) | 35 skipped | No GPU here. Run them on the RTX 5060 machine after C-01. |

### C-08 · Non-ASCII paths on Windows
`_load_image`, `_load_lab`, the analysis-page thumbnail, the parametric mosaic,
`video_importer` (`imwrite`) and `video_export` (`VideoWriter`, `imwrite`) all
pass paths straight to OpenCV.

On Windows, OpenCV's file functions have long failed on non-ASCII paths.
Typical triggers are a folder with accented or Devanagari characters, or a
OneDrive "Documents" path in another language. When that happens, `imread`
returns `None`, which shows up here as "Cannot read". `imwrite` for frame
sequences isn't checked, so frames can be silently missing.

I couldn't verify this on Windows from here. To check it on your PC, rename a
test folder to something like `टेस्ट` and import from it.

**Fix:**
- Read with `cv2.imdecode(np.fromfile(path, np.uint8), flags)`.
- Write with `cv2.imencode(ext, img)[1].tofile(path)`.
- Check the return value of every `imwrite`.

### C-09 · Filenames containing "roi" are treated as the ROI mask
`WelcomePage._load_images` treats any image with `"roi"` anywhere in its name
as the ROI and drops it from the sequence. Example:
`microindentation_0001.png` contains "roi", so every frame becomes an ROI
candidate and the import fails with "must contain at least 2 images".

**Fix:** match a whole token. For example, the stem equals `roi`, or matches
`(^|[_\-. ])roi([_\-. ]|$)`.

---

## P3

### C-10 · Silent failures on load
There are 13 `except Exception: pass` blocks in `src/`. The one that matters
for users: `load_hdf5` ignores a missing reference image. Sessions store
**absolute** paths, so after moving or copying a project to another PC,
results open with no background and no explanation, and anything that needs
frames fails later.

**Fix:**
- Store paths relative to the `.h5` as well as absolute, and try the relative
  path first.
- Warn once, listing how many frame files couldn't be found.

### C-11 · Lint
- 13 unused imports (mostly `wizard.py`, `analysis_page.py`,
  `results_page.py`) and an unused variable (`results_page.py`, `blocked`).
  `ruff --fix` handles them.
- The B023 "loop variable in closure" warnings in `analysis.py` and
  `parametric.py` are **false positives**: each closure is called within the
  same iteration.
- The ones in `scripts/run_parameter_sweep.py` are worth one look for the same
  reason.

---

## Checked and fine

These are worth knowing so they don't get re-audited:

- **Frame rate and extraction step.** `capture_fps / step` is written to
  `dic_metadata.json` and used for dt.
- **Video seeking with step > 1.** OpenCV seeking matched a sequential read on
  `1000stable.mp4`, `50_1000stable.mp4` and `1000mmps_100um_bothstable.mp4`:
  26/26 frames identical each.
- **Finite strain.** Green–Lagrange from the composed incremental F
  (F ← (I + H)·F, E = ½(FᵀF − I)) is correct for the updated-Lagrangian
  pairs. The small-step rate limits are documented in `solver-audit.md`.
- **Strain fitting.** The plane fit and the multi-window integral-image fit
  were independently validated in `small-window-strain-audit.md`. The
  component labelling correctly joins neighbours at any spacing.
- **Masked NCC.** The intersection-normalised correlation and its
  destination-centre eligibility check are correct.
- **Settings file.** Written atomically, and an unreadable file is never
  overwritten.
- **Analysis thread.** Uses a queue and a GUI-thread poller. No Qt calls from
  the worker.

---

## Suggested order

1. **C-05** (10 minutes) and **C-01** (an hour plus a regression test). Both
   silently corrupt or empty results.
2. **C-02.** Switch to one wavefront per component, then re-time on your PC.
3. **C-03.** Add a generation counter to the cache keys.
4. **C-04.** Atomic save, and wait for workers on close.
5. **C-07.** Fix the 3 test helpers, then run the CUDA tests on the GPU
   machine.
6. The rest as convenient.
