"""Material masks learned from a few painted strokes.

Strokes are stored per frame as a small label image. A random forest learns the
local appearance of each class, so the same strokes apply to the whole sequence.
Every result depends only on the strokes and the frame itself: the editor
preview, sequence review and live analysis therefore produce the same mask.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import os

import cv2
import numpy as np

MATERIAL, AIR, TOOL = 1, 2, 3
_SAMPLES = 2000     # most training pixels per class
_NEIGHBOURS = 100   # lookalikes that vote on each training pixel
_WORKERS = min(8, os.cpu_count() or 1)
_POOL = ThreadPoolExecutor(_WORKERS, thread_name_prefix="roi-paint")


def encode_labels(labels):
    return base64.b64encode(cv2.imencode(".png", labels)[1]).decode()


def decode_labels(text, shape):
    if not text:
        return np.zeros(shape, np.uint8)
    labels = cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), cv2.IMREAD_GRAYSCALE)
    if labels is None or labels.shape != tuple(shape):
        raise ValueError("Painted strokes do not match the image dimensions.")
    return labels


def painted_classes(strokes, shape):
    found = set()
    for text in strokes.values():
        found.update(np.unique(decode_labels(text, shape)).tolist())
    return found - {0}


def ready(strokes, shape):
    """Training needs material and at least one thing that is not material."""
    found = painted_classes(strokes, shape)
    return MATERIAL in found and len(found) > 1


def _working_size(shape):
    longest = max(shape)
    scale = 1.0 if longest <= 800 else min(0.5, 960 / longest)
    return max(1, round(shape[1]*scale)), max(1, round(shape[0]*scale))


def _blank_border(gray):
    """Empty black areas touching the image edge, such as stabilisation padding."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray <= 2))
    height, width = gray.shape
    x, y, w, h, area = stats.T
    blank = (area >= min(height, width)) & (
        (x == 0) | (y == 0) | (x + w == width) | (y + h == height))
    blank[0] = False
    return cv2.dilate(np.uint8(blank[labels]), np.ones((5, 5), np.uint8)) > 0


def prepare(image):
    """Return the working-resolution frame, its blank border and pixel features."""
    gray = cv2.resize(np.float32(image) * 255, _working_size(image.shape),
                      interpolation=cv2.INTER_AREA)
    blank = _blank_border(gray)
    if blank.any() and not blank.all():
        # Extend the picture over the padding, whose edge would look like material.
        from scipy.ndimage import distance_transform_edt
        y, x = distance_transform_edt(blank, return_distances=False, return_indices=True)
        gray = gray[y, x]
    features = []
    squared = gray * gray
    for sigma in (1, 2, 4, 8):
        mean = cv2.GaussianBlur(gray, (0, 0), sigma)
        features += [mean, cv2.magnitude(cv2.Sobel(mean, cv2.CV_32F, 1, 0),
                                         cv2.Sobel(mean, cv2.CV_32F, 0, 1)),
                     np.sqrt(np.maximum(cv2.GaussianBlur(squared, (0, 0), sigma) - mean*mean, 0))]
    # Strength and direction of the surface lay.
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    xx, yy, xy = (cv2.GaussianBlur(a, (0, 0), 5) for a in (gx*gx, gy*gy, gx*gy))
    energy = xx + yy
    features += [np.sqrt(energy), np.hypot((xx-yy)/2, xy)/(energy+1),
                 (xx-yy)/(energy+1), 2*xy/(energy+1)]
    return gray, blank, np.dstack(features)


def _drop_outvoted(samples, kinds):
    """Ignore pixels painted differently from most pixels that look like them.

    Otherwise a dot inside a big stroke's territory forms a tight cluster that the
    forest gives a rule of its own, whatever its share of the samples.
    """
    scaled = np.float32((samples - samples.mean(0)) / (samples.std(0) + 1e-6))
    if not hasattr(cv2, "ml"):
        from scipy.spatial import cKDTree
        indices = cKDTree(scaled).query(scaled, k=min(_NEIGHBOURS + 1, len(kinds)))[1]
        labels = kinds[indices[:, 1:]]
    else:
        nearest = cv2.ml.KNearest_create()
        nearest.train(scaled, cv2.ml.ROW_SAMPLE, np.float32(kinds))
    # The closest match is the pixel itself.
        labels = nearest.findNearest(scaled, min(_NEIGHBOURS + 1, len(kinds)))[2][:, 1:]
    keep = (labels == kinds[:, None]).mean(1) >= .5
    for kind in np.unique(kinds):
        own = kinds == kind
        if not keep[own].any():     # the only strokes of a class always count
            keep |= own
    return samples[keep], kinds[keep]


def _tree(samples, labels, rng, depth=0):
    """Small randomized classification tree for OpenCV builds without ml."""
    if depth == 6 or len(labels) < 40 or np.all(labels == labels[0]):
        return np.bincount(labels).argmax() == MATERIAL
    best = None
    n = len(labels)
    counts = np.arange(1, n, dtype=float)
    for column in rng.choice(samples.shape[1], 5, replace=False):
        order = samples[:, column].argsort()
        x = samples[order, column]
        # Minimize weighted Gini impurity across all painted classes.
        score = np.zeros_like(counts)
        for kind in np.unique(labels):
            positive = np.cumsum(labels[order] == kind)
            left = positive[:-1]
            score += left**2 / counts + (positive[-1] - left)**2 / (n - counts)
        score[x[1:] == x[:-1]] = -1
        i = score.argmax()
        if score[i] >= 0 and (best is None or score[i] > best[0]):
            best = score[i], column, (float(x[i]) + float(x[i+1])) / 2
    if best is None:
        return np.mean(labels == MATERIAL) >= .5
    _, column, threshold = best
    side = samples[:, column].astype(float) < threshold
    return (column, threshold, *(_tree(samples[m], labels[m], rng, depth + 1)
                                for m in (side, ~side)))


def _predict(tree, rows):
    if not isinstance(tree, tuple):
        return np.full(len(rows), tree, dtype=bool)
    column, threshold, left, right = tree
    side = rows[:, column].astype(float) < threshold
    out = np.empty(len(rows), bool)
    out[side] = _predict(left, rows[side])
    out[~side] = _predict(right, rows[~side])
    return out


class PaintModel:
    def __init__(self, strokes, shape, load):
        """``load(i)`` returns the prepared frame ``i``."""
        rng = np.random.default_rng(0)
        size = _working_size(shape)
        groups = {}
        for key in sorted(strokes, key=int):
            prepared = load(int(key))
            labels = decode_labels(strokes[key], shape)
            for kind in (MATERIAL, AIR, TOOL):
                # Keep thin strokes that nearest-neighbour shrinking would drop.
                painted = cv2.resize(np.float32(labels == kind), size,
                                     interpolation=cv2.INTER_AREA) >= .25
                groups.setdefault(kind, []).append(prepared[2][painted & ~prepared[1]])
        groups = {kind: np.concatenate(parts) for kind, parts in groups.items()}
        groups = {kind: pixels for kind, pixels in groups.items() if len(pixels)}
        if MATERIAL not in groups or len(groups) < 2:
            raise ValueError("Paint larger strokes for Material and for Air or Tool.")
        samples, kinds = [], []
        for kind, pixels in groups.items():
            # Use each painted pixel at most once, so a long stroke outweighs a dot.
            chosen = rng.permutation(len(pixels))[:_SAMPLES]
            samples.append(pixels[chosen])
            kinds.append(np.full(len(chosen), kind, np.int32))
        samples, kinds = _drop_outvoted(np.vstack(samples), np.concatenate(kinds))
        if not hasattr(cv2, "ml"):
            self.trees = []
            for _ in range(31):
                ids = rng.integers(len(kinds), size=len(kinds))
                self.trees.append(_tree(samples[ids], kinds[ids], rng))
            return
        self.forest = cv2.ml.RTrees_create()
        # Keep the trees coarse, or a few stray pixels would earn a rule of their own.
        self.forest.setMaxDepth(6)
        self.forest.setMinSampleCount(40)
        self.forest.setActiveVarCount(5)
        self.forest.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 60, 0))
        # OpenCV's generator carries over between calls. Reset it so the preview and
        # the review, which train separately, get the same forest.
        cv2.setRNGSeed(0)
        self.forest.train(samples, cv2.ml.ROW_SAMPLE, kinds)

    def mask(self, prepared, shape):
        gray, blank, features = prepared
        rows = features.reshape(-1, features.shape[2])
        if hasattr(self, "trees"):
            votes = sum(_predict(tree, rows).astype(np.int16) for tree in self.trees)
            kinds = np.where(votes > len(self.trees) // 2, MATERIAL, AIR)
        else:
            kinds = np.concatenate(list(_POOL.map(
                lambda part: self.forest.predict(part)[1], np.array_split(rows, _WORKERS))))
        material = _tidy((kinds.reshape(gray.shape) == MATERIAL) & ~blank)
        material = _tidy(_snap(gray, material) & ~blank)
        return cv2.resize(np.float32(material), shape[::-1],
                          interpolation=cv2.INTER_LINEAR) >= .5


def _ellipse(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))


def _tidy(mask):
    """Remove specks and close pinholes, but keep real gaps inside a curled chip."""
    mask = cv2.morphologyEx(np.uint8(mask), cv2.MORPH_OPEN, _ellipse(1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse(3))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - mask)
    holes = stats[:, cv2.CC_STAT_AREA] < .002 * mask.size
    holes[0] = False
    mask |= np.uint8(holes[labels])
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, cv2.CC_STAT_AREA] > .003 * mask.size
    keep[0] = False
    return keep[labels]


def _snap(gray, mask, reach=4):
    """Move the outline to the strongest image edge within ``reach`` pixels."""
    from skimage.segmentation import watershed
    inside = cv2.erode(np.uint8(mask), _ellipse(reach)) > 0
    outside = cv2.erode(np.uint8(~mask), _ellipse(reach)) > 0
    if not inside.any() or not outside.any():
        return mask
    smooth = cv2.GaussianBlur(gray, (0, 0), 1)
    edges = cv2.magnitude(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    return watershed(edges, inside + 2*outside.astype(np.int32)) == 1
