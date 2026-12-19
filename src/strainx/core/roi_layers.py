"""Independent, cropped detectors for the dynamic mask stack."""
import base64
import json
import cv2
from .roi_detector import LayerDetector
import numpy as np


def geometry(layer, index):
    from .roi_timeline import interpolate_shape
    cfg = layer.get("config", {})
    area = layer["include"] | layer["exclude"]
    keys = cfg.get("keys", {})
    if not keys:
        return area

    def read(i):
        bits = np.frombuffer(base64.b64decode(keys[str(i)]), np.uint8)
        return np.unpackbits(bits, count=area.size).reshape(area.shape).view(bool)

    order = sorted(map(int, keys))
    left = max((i for i in order if i <= index), default=order[0])
    right = min((i for i in order if i >= index), default=order[-1])
    if left == right:
        return read(left)
    return interpolate_shape(read(left), read(right), (index-left)/(right-left))


def resolved_layers(analysis, shape):
    """Translate pre-stack settings into ordinary, editable layers once on entry."""
    from copy import deepcopy
    layers = deepcopy(getattr(analysis, "fixed_layers", []))
    for layer in layers:
        for channel in ("include", "exclude"):
            if layer.get(channel) is None:
                layer[channel] = np.zeros(shape, bool)
            elif layer[channel].shape != shape:
                raise ValueError("Saved mask does not match the image dimensions.")
    method = getattr(analysis.params, "dynamic_roi", "None")
    if method in ("Layers", "None", None):
        return layers
    selection = getattr(analysis, "dynamic_selection", {})
    inc = getattr(analysis, "dynamic_include_mask", None)
    exc = getattr(analysis, "dynamic_exclude_mask", None)
    if not layers and (inc is not None or exc is not None):
        layers.append(dict(name="Corrections", enabled=True,
                           include=inc.copy() if inc is not None else np.zeros(shape, bool),
                           exclude=exc.copy() if exc is not None else np.zeros(shape, bool)))
    if not selection.get("empty_base"):
        params = analysis.params
        threshold = getattr(params, "dynamic_roi_threshold", None)
        cfg = dict(id="imported", method=method, operation="Include",
                   auto=threshold is None, threshold=30 if threshold is None else threshold*100,
                   closing=selection.get("closing_radius", 7),
                   fill=getattr(params, "dynamic_roi_fill_holes", True),
                   minimum=selection.get("min_pixels", 0),
                   fraction=getattr(params, "dynamic_roi_min_area_frac", .02),
                   hysteresis=getattr(params, "dynamic_roi_hysteresis", False),
                   weight=selection.get("weight", 50), frame_thresholds=True)
        for key in ("side_seed", "low_contrast", "lab", "colour_mode", "tolerance", "hole_limit"):
            if key in selection:
                cfg[key] = selection[key]
        if method == "Colour":
            cfg["threshold"] = selection.get("tolerance", 15)
        if method == "GrabCut":
            cfg["use_samples"] = True
        layers.insert(0, dict(name="Imported mask", enabled=True, config=cfg,
                              include=np.ones(shape, bool), exclude=np.zeros(shape, bool)))
    return layers


def starts_with_static_roi(analysis):
    """Stacks created before the static base was introduced started empty."""
    return (analysis.params.dynamic_roi == "Layers"
            and not getattr(analysis, "dynamic_selection", {}).get("empty_base"))


def migrate_layers(analysis, shape):
    """Persist a converted stack without changing previously approved frame masks."""
    analysis.fixed_layers = resolved_layers(analysis, shape)
    analysis.params.dynamic_roi = "Layers"
    settings = getattr(analysis, "dynamic_selection", {})
    analysis.dynamic_selection = {k: settings[k] for k in ("interpolate", "stationary")
                                  if k in settings}
    analysis.dynamic_selection["empty_base"] = True


class LayerEngine:
    def __init__(self, reference):
        self.reference = reference
        self.frame = None
        self.cache = {}
        self.calibrated = {}
        self.history = {}
        self.decisions = {}
        self.flow = None
        self.painters = {}
        self.prepared = {}

    def compose(self, layers, image, index, analysis, selected=None, sequential=True):
        # Layer operations mutate their accumulator, never the Step 2 ROI.
        if selected is None and starts_with_static_roi(analysis):
            static = analysis.roi_mask
            output = np.ones(image.shape, bool) if static is None else static.copy()
        else:
            output = np.zeros(image.shape, bool)
        labels = np.zeros(image.shape, np.uint8)
        if self.frame != index:
            self.cache.clear()
            self.frame = index
        for number, layer in enumerate(layers):
            if selected is not None and selected != number:
                continue
            if not layer["enabled"] and selected is None:
                continue
            cfg = layer.get("config")
            if not cfg:
                exc, inc = layer["exclude"], layer["include"]
                if selected is not None:
                    return inc | exc, inc, exc
                output[exc] = False
                labels[exc] = 1
                output[inc] = True
                labels[inc] = 2
                continue
            if cfg["method"] == "Paint":
                # Strokes describe the whole picture, so no search area applies.
                region = np.ones(image.shape, bool)
            else:
                region = geometry(layer, index)
            uid = cfg["id"]
            old = self.history.get(uid)
            if (sequential and cfg.get("track") and old is not None and old[0] == index-1
                    and str(index) not in cfg.get("keys", {}) and min(image.shape) >= 16):
                from .roi_timeline import _gray
                if self.flow is None:
                    self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
                gray = _gray(image)
                back = self.flow.calc(gray, old[1], None)
                y, x = np.indices(image.shape, dtype=np.float32)
                mx, my = x+back[..., 0], y+back[..., 1]
                moved = cv2.remap(np.uint8(old[2]), mx, my, cv2.INTER_NEAREST)
                delta = cv2.absdiff(gray, cv2.remap(old[1], mx, my, cv2.INTER_LINEAR))
                region = np.where(delta < 20, moved != 0, region)
            if sequential and cfg.get("track"):
                from .roi_timeline import _gray
                self.history[uid] = index, _gray(image), region
            if not region.any():
                if selected is not None:
                    return region, region, region
                continue
            if cfg["method"] == "Paint":
                detected = self.painted(cfg, image, index, analysis)
                if detected is None:
                    if selected is not None:
                        return ~region, None, None
                    continue
            else:
                detected = self.detect(cfg, region, image, index, analysis, sequential)
            if selected is not None:
                if cfg["operation"] == "Exclude":
                    return detected, None, detected
                return detected, detected, None
            op = cfg["operation"]
            if op == "Exclude":
                output &= ~detected
                labels[detected] = 1
            elif op == "Intersect":
                output &= detected
                labels[~detected] = 1
            elif op == "Replace":  # Read older saved stacks only.
                output[:] = detected
                labels[:] = np.where(detected, 2, 1)
            else:
                output |= detected
                labels[detected] = 2
        return output, labels == 2, labels == 1

    def painted(self, cfg, image, index, analysis):
        """Apply the painted classes, or return None until there are enough strokes."""
        from .analysis import _load_image
        from .roi_paint import PaintModel, prepare, ready
        strokes = cfg.get("strokes", {})
        settings = json.dumps(strokes, sort_keys=True)
        key = cfg["id"], "Paint"
        cached = self.cache.get(key)
        if cached and cached[0] == settings:
            return cached[1]
        known = self.painters.get(cfg["id"])
        if known is None or known[0] != settings:
            if not ready(strokes, image.shape):
                return None

            def load(i):
                if i not in self.prepared:
                    if i > len(analysis.def_paths):
                        raise ValueError(f"Frame {i} has painted strokes but is not loaded. "
                                         "Import the full image sequence to use this mask.")
                    # Read the file directly: the analysis keeps a one-frame cache
                    # that belongs to the interface thread.
                    frame = analysis.reference_image if i == 0 else _load_image(analysis.def_paths[i-1])
                    if len(self.prepared) >= 6:
                        self.prepared.pop(next(iter(self.prepared)))
                    self.prepared[i] = prepare(frame)
                return self.prepared[i]
            known = settings, PaintModel(strokes, image.shape, load)
            self.painters[cfg["id"]] = known
        result = known[1].mask(self.prepared.get(index) or prepare(image), image.shape)
        self.cache[key] = settings, result, None
        return result

    def detect(self, cfg, region, image, index, analysis, sequential):
        from .analysis import _load_image
        method = cfg["method"]
        x, y, w, h = cv2.boundingRect(np.uint8(region))
        sl = np.s_[max(0,y-8):y+h+8, max(0,x-8):x+w+8]
        area, crop = region[sl], image[sl]
        key = (cfg["id"], method, cfg.get("weight",50), x, y, w, h, np.packbits(area).tobytes())
        cached = self.cache.get(key)
        if cfg.get("frame_thresholds"):
            override = analysis.dynamic_override_for_frame(index).get("threshold")
            if override is not None and method in ("Contrast", "Hybrid", "Edge Detection"):
                cfg = dict(cfg, threshold=override*100, auto=False)
        settings = json.dumps(cfg, sort_keys=True)
        if cached and cached[0] == settings and not cfg.get("use_samples"):
            return cached[1]
        threshold = cfg["threshold"]/100
        options = dict(cfg, closing_radius=cfg.get("closing", 0), min_pixels=cfg.get("minimum", 0))
        if method == "Colour":
            options.update(colour_mode=cfg.get("colour_mode", "Keep"), tolerance=cfg["threshold"])
        if "side_seed" in options:
            sx, sy = options["side_seed"]
            options["side_seed"] = [sx-sl[1].start, sy-sl[0].start]
        detector = LayerDetector(method, roi_mask=area, selection=options,
                                 keep_min_area_frac=cfg.get("fraction", 0),
                                 fill_holes=cfg.get("fill", False),
                                 hysteresis=.03 if sequential and cfg.get("hysteresis") else 0)
        score = initial = None
        if method in ("Contrast", "Hybrid", "Edge Detection"):
            calibration = self.calibrated.get(key)
            if calibration is None:
                detector.calibrate(self.reference[sl])
                if len(self.calibrated) >= 12:
                    self.calibrated.clear()
                calibration = detector.scale, detector.hybrid_scales, detector.auto_thresh
                self.calibrated[key] = calibration
            detector.scale, detector.hybrid_scales, detector.auto_thresh = calibration
            detector.set_threshold_normalised(None if cfg["auto"] else threshold)
            score = cached[2] if cached else detector._metric8(crop)
            previous = self.decisions.get(cfg["id"])
            if detector.hysteresis and previous is not None and previous[0] == index-1:
                detector._previous_mask = previous[1][sl]
        elif method == "Intensity":
            initial = (crop >= threshold) & (crop <= cfg.get("upper", 100)/100)
        elif method == "Motion":
            if not analysis.def_paths:
                initial = np.zeros_like(area)
            else:
                other = (analysis.reference_image if index == 1 else
                         _load_image(analysis.def_paths[max(0,index-2)]))
                initial = np.abs(crop-other[sl]) >= threshold
        elif method == "GrabCut":
            if cfg.get("use_samples"):
                inc, exc = analysis.dynamic_include_mask, analysis.dynamic_exclude_mask
                detector.include_mask = None if inc is None else inc[sl]
                detector.exclude_mask = None if exc is None else exc[sl]
            else:
                r = max(1, int(threshold*min(w,h)/2))
                detector.include_mask = cv2.distanceTransform(np.uint8(area), cv2.DIST_L2, 3) > r
                detector.exclude_mask = ~area
                if not detector.include_mask.any() or area.all():
                    raise ValueError("GrabCut needs a smaller inset and background outside the drawing.")
        lab = analysis.frame_lab(index)[sl] if detector.uses_colour else None
        mask = detector.mask(crop, score=score, area=area, initial=initial, lab=lab)
        if detector.hysteresis and detector._previous_mask is not None:
            kept = np.zeros_like(region)
            kept[sl] = detector._previous_mask & area
            self.decisions[cfg["id"]] = index, kept
        result = np.zeros_like(region)
        result[sl] = mask
        if len(self.cache) >= 24:
            self.cache.clear()
        self.cache[key] = settings, result, score
        return result
