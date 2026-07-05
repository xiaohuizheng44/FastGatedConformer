"""
Convert BCI Competition IV Data set 1 calibration files to the standard
DBConformer numpy layout:

    data/Blankertz2007/X.npy
    data/Blankertz2007/labels.npy

The output keeps the seven subjects concatenated in subject order, with
200 trials per subject, matching the original Blankertz2007 calibration set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat


SUBJECT_LETTERS = list("abcdefg")


def _as_text_list(value) -> list[str]:
    arr = np.asarray(value).reshape(-1)
    return [str(x) for x in arr]


def convert_one_file(path: Path, trial_samples: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    cnt = np.asarray(mat["cnt"], dtype=np.float32)
    mrk = mat["mrk"]
    nfo = mat["nfo"]

    positions = np.asarray(mrk.pos, dtype=np.int64).reshape(-1)
    labels_raw = np.asarray(mrk.y).reshape(-1)
    classes = _as_text_list(nfo.classes)

    if cnt.ndim != 2:
        raise ValueError(f"{path.name}: expected cnt as 2D array, got {cnt.shape}")
    if len(positions) != len(labels_raw):
        raise ValueError(f"{path.name}: marker positions and labels have different lengths.")
    if len(classes) != 2:
        raise ValueError(f"{path.name}: expected two classes, got {classes}")

    starts = positions - 1  # MATLAB indices are 1-based.
    x_trials = []
    y_trials = []
    for start, label in zip(starts, labels_raw):
        stop = int(start + trial_samples)
        if start < 0 or stop > cnt.shape[0]:
            raise ValueError(
                f"{path.name}: invalid trial window start={start}, stop={stop}, cnt={cnt.shape}"
            )
        x_trials.append(cnt[int(start):stop].T)
        y_trials.append(0 if int(label) == -1 else 1)

    return np.stack(x_trials, axis=0), np.asarray(y_trials, dtype=np.int64), classes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert BCICIV Data set 1 to standard Blankertz2007 DBConformer format."
    )
    parser.add_argument(
        "--source-dir",
        default="data/Blankertz2007",
        help="Folder containing BCICIV_calib_ds1a-g_1000Hz.mat files.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/Blankertz2007",
        help="Output folder for X.npy, labels.npy, and subject_trial_counts.npy.",
    )
    parser.add_argument(
        "--trial-samples",
        type=int,
        default=3000,
        help="Samples to cut from each marker at 1000 Hz. Default: 3000 samples = 3 s.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)

    all_x = []
    all_y = []
    subject_counts = []
    for letter in SUBJECT_LETTERS:
        path = source_dir / f"BCICIV_calib_ds1{letter}_1000Hz.mat"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        x, y, classes = convert_one_file(path, args.trial_samples)
        all_x.append(x)
        all_y.append(y)
        subject_counts.append(len(y))
        print(f"{path.name}: X={x.shape}, labels={y.shape}, classes={classes}")

    x_out = np.concatenate(all_x, axis=0).astype(np.float64, copy=False)
    y_out = np.concatenate(all_y, axis=0)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "X.npy", x_out)
    np.save(output_dir / "labels.npy", y_out)
    np.save(output_dir / "subject_trial_counts.npy", np.asarray(subject_counts, dtype=np.int64))

    print(f"Saved {output_dir / 'X.npy'} {x_out.shape}")
    print(f"Saved {output_dir / 'labels.npy'} {y_out.shape}")
    print(f"Saved {output_dir / 'subject_trial_counts.npy'} {subject_counts}")
    unique, counts = np.unique(y_out, return_counts=True)
    print("Label counts:", dict(zip(unique.tolist(), counts.tolist())))


if __name__ == "__main__":
    main()
