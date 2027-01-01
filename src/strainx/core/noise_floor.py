"""Stationary-pair benchmark in sensor coordinates, before display interpolation."""
import numpy as np


def compare_floor(current, unloaded):
    """Compare to the empirical P95 absolute error for the zero-motion null."""
    current = np.asarray(current, dtype=float)
    if current.ndim != 2:
        raise ValueError("Select an available numeric field.")
    common = np.ones(current.shape, bool)
    samples = []
    for field in unloaded:
        reference = np.asarray(field, dtype=float)
        if reference.shape != current.shape:
            raise ValueError("Baseline and measurement grids differ.")
        finite = np.isfinite(reference)
        common &= finite
        samples.append(np.abs(reference[finite]))
    common &= np.isfinite(current)
    if not samples or not common.any():
        raise ValueError("No shared finite centres. Check the ROI and baseline range.")
    errors = np.concatenate(samples)
    floor = float(np.percentile(errors, 95))
    excess = np.full(current.shape, np.nan)
    excess[common] = np.abs(current[common]) - floor
    return floor, excess


def parse_pairs(text, count, spans=(1,)):
    """One-based adjacent intervals. A span is unloaded only if fully covered."""
    import re
    if not text.strip():
        return ()
    pairs = set()
    for token in text.split(","):
        match = re.fullmatch(r"\s*(\d+)(?:\s*[-–]\s*(\d+))?\s*", token)
        if not match:
            raise ValueError("Enter pair numbers or ranges, for example 1-5, 9, 12-15.")
        lo, hi = int(match[1]), int(match[2] or match[1])
        if not 1 <= lo <= hi <= count:
            raise ValueError(f"Use increasing pair ranges between 1 and {count}.")
        pairs.update(range(lo, hi + 1))
    for span in spans:
        if not baseline_ends(pairs, span):
            raise ValueError(f"Span {span} needs at least {span} consecutive unloaded pairs.")
        if not any(all(k not in pairs for k in range(i-span+1, i+1))
                   for i in range(span, count+1)):
            raise ValueError("Leave a complete measurement span outside the baseline.")
    return tuple(sorted(pairs))


def baseline_ends(pairs, span):
    selected = set(pairs)
    return tuple(i for i in sorted(selected)
                 if all(j in selected for j in range(i-span+1, i+1)))


def pair_label(pairs):
    from itertools import groupby
    ranges = []
    for _, group in groupby(enumerate(pairs), key=lambda row: row[1]-row[0]):
        values = [p for _, p in group]
        ranges.append(str(values[0]) if len(values) == 1 else f"{values[0]}-{values[-1]}")
    return ", ".join(ranges)


def noise_path(case):
    return case.path.with_name("noise_" + case.path.stem + ".h5")


def _signature(case, pairs, windows, spans):
    import json
    stats = [(p.stat().st_size, p.stat().st_mtime_ns)
             for p in (case.path, case.derived_path)]
    return json.dumps([2, stats, list(pairs), list(windows), list(spans)])


def _case_fields(sweep, ci, raw, derived, frame, windows, span):
    """Read all instantaneous fields together, sharing compact sensor indices."""
    if span == 1:
        group = raw[f"correlations/frame_{frame:06d}"]
        indices = group["valid_indices"][:]
        u, v = group["u"][:], group["v"][:]
        fps = float(raw.attrs.get("fps", 1.0))
        mag = np.hypot(u, v)
        fields = dict(u=u, v=v, magnitude=mag, Vx=u*fps, Vy=v*fps, Veff=mag*fps)
        for key, values in fields.items():
            yield key, indices, values
        for w in windows:
            rates = derived[f"windows/w{w:04d}/frames/frame_{frame:06d}/Eeff_rate"][:]
            yield f"rate_{w}", indices, rates
    else:
        # Request rate first so the temporal solver also caches displacement
        # and velocity. Never compose temporal fields from averaged thresholds.
        for w in windows:
            for name in ("Eeff_rate", "u", "v", "magnitude", "Vx", "Vy", "Veff"):
                field, _ = sweep.frame_data(ci, frame, name, w, temporal_span=span)
                yield f"w{w}_{name}", field.indices, field.values


def _write_maps(group, count, span, pairs, read, stop):
    ends = baseline_ends(pairs, span)
    samples, support = {}, {}
    for end in ends:
        if stop():
            raise InterruptedError
        for key, idx, values in read(end-1):
            finite = np.isfinite(values)
            samples.setdefault(key, []).append(np.abs(values[finite]))
            cells = idx[finite]
            support[key] = (np.intersect1d(support[key], cells, assume_unique=True)
                            if key in support else cells)
    tables = {}
    for key, cells in support.items():
        entry = group.create_group(key)
        entry.create_dataset("cells", data=cells)
        data = np.concatenate(samples.pop(key))
        entry.attrs["floor"] = float(np.percentile(data, 95)) if data.size else np.nan
        if cells.size:
            width = (cells.size + 7)//8
            bits = entry.create_dataset("maps", (count, 2, width), dtype="u1",
                                        chunks=(1, 2, width), compression="lzf")
            tables[key] = (bits, float(entry.attrs["floor"]))
    # Bit plane 0 records common support, plane 1 records strict exceedances.
    # Missing samples cannot be misread as below the floor.
    selected = set(pairs)
    for frame in range(span-1, count):
        if selected.intersection(range(frame + 2 - span, frame + 2)):
            continue
        if stop():
            raise InterruptedError
        for key, idx, values in read(frame):
            if key not in tables:
                continue
            bits, floor = tables[key]
            cells = support[key]
            pos = np.searchsorted(idx, cells)
            ok = pos < idx.size
            ok[ok] &= idx[pos[ok]] == cells[ok]
            ok[ok] &= np.isfinite(values[pos[ok]])
            above = np.zeros_like(ok)
            above[ok] = np.abs(values[pos[ok]].astype(float)) > floor
            bits[frame] = np.packbits([ok, above], axis=1)


def cache_noise(sweep, ci, pairs, stop=lambda: False):
    """Atomically publish all pair maps for one completed radius/grid case."""
    import h5py
    case = sweep.cases[ci]
    target = noise_path(case)
    signature = _signature(case, pairs, sweep.strain_windows, sweep.temporal_spans)
    if target.exists():
        with h5py.File(target, "r") as old:
            if old.attrs.get("signature") == signature:
                return
    temp = target.with_suffix(".h5.part")
    with h5py.File(case.path, "r") as raw, h5py.File(case.derived_path, "r") as derived, \
            h5py.File(temp, "w") as out:
        out.attrs["signature"] = signature
        out.attrs["unloaded_pairs"] = pairs
        out.attrs["shape"] = raw["roi_mask"].shape
        for span in sweep.temporal_spans:
            windows = (tuple(map(int, derived.attrs["strain_windows_computed"]))
                       if span == 1 else sweep.strain_windows)
            group = out.create_group(f"span_{span}")
            group.attrs["baseline_ends"] = baseline_ends(pairs, span)
            def read(frame):
                return _case_fields(sweep, ci, raw, derived, frame, windows, span)
            _write_maps(group, case.frame_count, span, pairs, read, stop)
    temp.replace(target)


def read_map(sweep, ci, frame, field, window, span):
    import h5py
    case = sweep.cases[ci]
    if frame + 1 < span or set(sweep.unloaded_pairs).intersection(range(frame+2-span, frame+2)):
        return None
    path = noise_path(case)
    if not path.exists() or not case.derived_path:
        return None
    with h5py.File(path, "r") as handle:
        if handle.attrs.get("signature") != _signature(
                case, sweep.unloaded_pairs, sweep.strain_windows, sweep.temporal_spans):
            return None
        key = field
        if span > 1:
            key = f"w{window}_{field}"
        elif field == "Eeff_rate":
            spacing = case.grid_spacing
            canonical = min(max(w, spacing) for w in sweep.strain_windows
                            if max(w, spacing)//spacing == max(window, spacing)//spacing)
            key = f"rate_{canonical}"
        entry = handle[f"span_{span}/{key}"]
        if "maps" not in entry:
            raise ValueError("No common unloaded centres for this configuration.")
        cells = entry["cells"][:]
        valid, above = np.unpackbits(entry["maps"][frame], axis=1,
                                     count=cells.size).astype(bool)
        data = np.full(tuple(handle.attrs["shape"]), np.nan)
        data.flat[cells[valid]] = above[valid]
        return float(entry.attrs["floor"]), data
