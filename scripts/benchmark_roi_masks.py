"""Compare approved masks in an exported session with binary frame_NNNNNN.png labels."""
import argparse
import csv
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np


def metrics(actual, expected, domain):
    tp = np.count_nonzero(actual & expected & domain)
    fp = np.count_nonzero(actual & ~expected & domain)
    fn = np.count_nonzero(~actual & expected & domain)
    return (tp/(tp+fp+fn) if tp+fp+fn else 1.,
            tp/(tp+fp) if tp+fp else float("nan"),
            tp/(tp+fn) if tp+fn else float("nan"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    labels = sorted(args.labels.glob("frame_*.png"))
    if not labels:
        parser.error("Expected full-resolution binary frame_NNNNNN.png masks")
    with h5py.File(args.session, "r") as f:
        if "approved_masks" not in f:
            parser.error("No reviewed masks in this session")
        domain = f["roi_mask"][:].astype(bool)
        r, step = int(f.attrs["subset_radius"]), int(f.attrs["subset_spacing"])
        grid = np.zeros_like(domain)
        grid[r:domain.shape[0]-r:step, r:domain.shape[1]-r:step] = True
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(["frame", "iou", "precision", "recall", "grid_iou",
                      "grid_precision", "grid_recall"])
        for path in labels:
            index = int(path.stem.split("_")[-1])
            if not 0 <= index < len(f["approved_masks"]):
                parser.error(f"Frame outside session: {path}")
            label = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if label is None or label.shape != domain.shape:
                parser.error(f"Invalid image or dimensions: {path}")
            expected = label > 0
            actual = np.unpackbits(f["approved_masks"][index], count=domain.size)
            actual = actual.reshape(domain.shape).view(bool)
            out.writerow([index, *metrics(actual, expected, domain),
                          *metrics(actual, expected, domain & grid)])


if __name__ == "__main__":
    main()
