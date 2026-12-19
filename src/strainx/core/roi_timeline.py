"""Full-resolution, bit-packed masks shared by review and correlation."""
import json
import tempfile
import threading

import numpy as np


class StaticMasks:
    """Read-only review view of a fixed ROI without a copy for each frame."""
    mode = "Static ROI"

    def __init__(self, analysis):
        self._mask = analysis.roi_mask
        self.support = analysis.params.minimum_support
        self.areas = [float(self._mask.any())] * (len(analysis.def_paths) + 1)

    def mask(self, index):
        return self._mask


class MaskTimeline:
    def __init__(self, shape, support=0.30, mode="Independent"):
        self.shape = tuple(shape)
        self.support = float(support)
        self.mode = mode
        self.stride = (int(np.prod(shape)) + 7) // 8
        if not 0.2 <= self.support <= 1:
            raise ValueError("Subset support must be between 20% and 100%.")
        self.file = tempfile.TemporaryFile()
        self._lock = threading.Lock()
        self.areas = []

    def append(self, mask, static):
        if mask.shape != self.shape:
            raise ValueError("Frame size changed during mask generation.")
        self.file.seek(0, 2)
        self.file.write(np.packbits(mask).tobytes())
        self.areas.append(np.count_nonzero(mask & static) / max(1, static.sum()))

    def mask(self, index):
        if not 0 <= index < len(self.areas):
            raise IndexError(index)
        data = np.frombuffer(self.packed(index), np.uint8)
        return np.unpackbits(data, count=int(np.prod(self.shape))).reshape(self.shape).view(bool)

    def packed(self, index):
        with self._lock:
            self.file.seek(index * self.stride)
            return self.file.read(self.stride)

    def save(self, handle):
        ds = handle.create_dataset("approved_masks", (len(self.areas), self.stride),
                                   dtype="u1", compression="gzip", chunks=(1, self.stride))
        ds.attrs.update(support=self.support, mode=self.mode)
        ds.attrs["image_shape"] = self.shape
        for i in range(len(self.areas)):
            ds[i] = np.frombuffer(self.packed(i), np.uint8)

    @classmethod
    def load(cls, handle, static):
        if "approved_masks" not in handle:
            return None
        ds = handle["approved_masks"]
        result = cls(static.shape, ds.attrs["support"], ds.attrs["mode"])
        if ds.shape[1] != result.stride or tuple(ds.attrs["image_shape"]) != result.shape:
            raise ValueError("Saved masks do not match the analysis image.")
        for row in ds:
            mask = np.unpackbits(row, count=static.size).reshape(static.shape).view(bool)
            result.append(mask, static)
        return result


def _gray(image):
    import cv2
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)


def stationary_pixels(analysis, threshold, cancelled):
    """Low temporal range in sampled frames, in 8-bit display units."""
    lo = hi = None
    for i in np.unique(np.linspace(0, len(analysis.def_paths), 16, dtype=int)):
        if cancelled():
            return None
        frame = _gray(analysis.frame_image(i))
        lo = frame if lo is None else np.minimum(lo, frame)
        hi = frame if hi is None else np.maximum(hi, frame)
    return hi - lo <= threshold


def segment_samples(image, static, include, exclude):
    """Initialize GrabCut using the user's fixed material and tool strokes."""
    import cv2
    if include is None or exclude is None or not (exclude & ~include).any():
        raise ValueError("Draw both a global Include sample and a separate Exclude sample.")
    labels = np.where(static, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    labels[exclude] = cv2.GC_BGD
    labels[include] = cv2.GC_FGD
    cv2.grabCut(cv2.cvtColor(_gray(image), cv2.COLOR_GRAY2BGR), labels, None,
                None, None, 2, cv2.GC_INIT_WITH_MASK)
    return (labels & 1).astype(bool)


def interpolate_shape(left, right, fraction):
    """Translate silhouettes to a common centre before blending signed distances."""
    import cv2
    def centre(mask):
        m = cv2.moments(np.uint8(mask), binaryImage=True)
        return np.array([m["m10"], m["m01"]]) / m["m00"]

    def distance(mask, shift):
        transform = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
        shifted = cv2.warpAffine(np.uint8(mask), transform, mask.shape[::-1],
                                 flags=cv2.INTER_NEAREST)
        return (cv2.distanceTransform(shifted, cv2.DIST_L2, 5) -
                cv2.distanceTransform(1-shifted, cv2.DIST_L2, 5))

    motion = centre(right)-centre(left)
    return ((1-fraction)*distance(left, motion*fraction) +
            fraction*distance(right, motion*(fraction-1))) > 0


def between_keys(entries, index):
    """Blend exact corrections only between two keys of the same sign."""
    result = {}
    for channel in ("include", "exclude"):
        keys = sorted(i for i, entry in entries.items() if channel in entry)
        if not keys or index <= keys[0] or index >= keys[-1] or index in keys:
            continue
        j = next(k for k in keys if k > index)
        i = max(k for k in keys if k < index)
        result[channel] = interpolate_shape(entries[i][channel], entries[j][channel],
                                            (index-i)/(j-i))
        if entries[i].get("replace") and entries[j].get("replace"):
            result["replace"] = True
    return result


class SequenceMasks:
    """Shared stack for review, reference previews and live centre checks."""

    def __init__(self, analysis, mode="Independent", cancelled=lambda: False):
        from .roi_layers import LayerEngine, resolved_layers
        self.analysis = analysis
        reference = analysis.strain_reference_image()
        self.layers = resolved_layers(analysis, reference.shape)
        self.engine = LayerEngine(reference)
        if mode == "Smart":
            for layer in self.layers:
                if layer.get("config"):
                    layer["config"]["track"] = True
        self.temporal = any(layer["enabled"] and (layer.get("config", {}).get("hysteresis")
                                                 or layer.get("config", {}).get("track"))
                            for layer in self.layers)
        settings = getattr(analysis, "dynamic_selection", {})
        self.interpolate = settings.get("interpolate", False)
        self.stationary = None
        if settings.get("stationary") and analysis.def_paths:
            self.stationary = stationary_pixels(analysis, settings["stationary"], cancelled)

    def mask(self, index, image):
        a = self.analysis
        combined, _, _ = self.engine.compose(self.layers, image, index, a)
        if self.stationary is not None:
            combined &= ~self.stationary
        intermediate = between_keys(a.dynamic_frame_overrides, index) if self.interpolate else {}
        return a.apply_dynamic_frame_override(combined, index, intermediate=intermediate)


def generate(analysis, mode, support, progress, cancelled):
    static = analysis.roi_mask
    result = MaskTimeline(static.shape, support, mode)
    sequence = SequenceMasks(analysis, mode, cancelled)
    for i in range(len(analysis.def_paths) + 1):
        if cancelled():
            result.file.close()
            return None
        result.append(sequence.mask(i, analysis.frame_image(i)), static)
        progress(i + 1)
    return result


def subset_scores(image, mask, radius):
    """Disk coverage and minimum structure-tensor eigenvalue on valid pixels."""
    import cv2
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    disk = np.float32(x*x + y*y <= radius*radius)

    def total(a):
        return cv2.filter2D(np.float32(a), -1, disk, borderType=cv2.BORDER_CONSTANT)

    coverage = total(mask) / disk.sum()
    safe = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    gx = cv2.Sobel(np.float32(image), cv2.CV_32F, 1, 0) * safe
    gy = cv2.Sobel(np.float32(image), cv2.CV_32F, 0, 1) * safe
    a, b, d = total(gx*gx), total(gx*gy), total(gy*gy)
    return coverage, np.maximum(0, (a+d-np.hypot(a-d, 2*b))/2)


def compose_layers(layers):
    """Flatten bottom-to-top fixed layers into disjoint solver overrides."""
    include = exclude = None
    for layer in layers:
        if not layer["enabled"]:
            continue
        if layer.get("config"):
            continue
        for key in ("exclude", "include"):
            mask = layer.get(key)
            if mask is None or not mask.any():
                continue
            if include is None:
                include = np.zeros_like(mask)
                exclude = np.zeros_like(mask)
            if key == "include":
                include |= mask
                exclude[mask] = False
            else:
                exclude |= mask
                include[mask] = False
    return (include if include is not None and include.any() else None,
            exclude if exclude is not None and exclude.any() else None)


def save_layers(handle, layers):
    if not layers:
        return
    group = handle.create_group("fixed_layers")
    for i, layer in enumerate(layers):
        item = group.create_group(str(i))
        item.attrs.update(name=layer["name"], enabled=layer["enabled"])
        if layer.get("config"):
            item.create_dataset("config", data=json.dumps(layer["config"]).encode())
        for key in ("include", "exclude"):
            if layer[key] is not None and layer[key].any():
                item.create_dataset(key, data=layer[key], compression="gzip")


def read_layers(handle):
    layers = []
    for key in sorted(handle.get("fixed_layers", {}), key=int):
        item = handle["fixed_layers"][key]
        layer = dict(name=str(item.attrs["name"]), enabled=bool(item.attrs["enabled"]))
        if "config" in item:
            layer["config"] = json.loads(item["config"][()])
        for channel in ("include", "exclude"):
            layer[channel] = item[channel][:].astype(bool) if channel in item else None
        layers.append(layer)
    return layers
