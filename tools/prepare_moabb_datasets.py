"""
Download and export MOABB motor-imagery datasets to the numpy layout used here.

The training scripts in this repository read datasets from:

    data/<dataset_name>/X.npy
    data/<dataset_name>/labels.npy

This script uses MOABB only as the downloader/epoch extractor, then saves arrays
in that local format. Run it from the repository root, for example:

    python tools/prepare_moabb_datasets.py --datasets Zhou2016 OpenBMI

OpenBMI is exported from MOABB's Lee2019_MI dataset. By default it is resampled
from 1000 Hz to 250 Hz to keep local training practical.
"""

from __future__ import annotations

import argparse
import socket
from pathlib import Path
from typing import Iterable

import numpy as np
from numpy.lib.format import open_memmap


def _import_moabb():
    try:
        from moabb.datasets import Lee2019_MI, Zhou2016
        from moabb.datasets.Lee2019 import Lee2019
        from moabb.paradigms import LeftRightImagery, MotorImagery
    except ImportError as exc:
        raise SystemExit(
            "MOABB is required. Install it with `pip install moabb` in the "
            "same Python environment used by this project."
        ) from exc
    return Zhou2016, Lee2019_MI, Lee2019, LeftRightImagery, MotorImagery


def _resample_trials(x: np.ndarray, original_rate: int, target_rate: int) -> np.ndarray:
    if original_rate == target_rate:
        return x
    if original_rate % target_rate != 0:
        raise ValueError(
            f"Only integer downsampling is supported, got {original_rate} -> {target_rate}."
        )
    try:
        import mne
    except ImportError as exc:
        raise SystemExit(
            "mne is required for resampling. Install it with `pip install mne`, "
            "or rerun with --openbmi-sfreq 1000."
        ) from exc
    down = original_rate // target_rate
    print(f"Resampling trials from {original_rate} Hz to {target_rate} Hz (down={down})...")
    return mne.filter.resample(x, down=down)


def _sort_metadata(metadata):
    sort_cols = [c for c in ["subject", "session", "run"] if c in metadata.columns]
    if sort_cols:
        metadata = metadata.copy()
        metadata["_trial_position"] = np.arange(len(metadata))
        return metadata.sort_values(sort_cols, kind="stable")["_trial_position"].to_numpy()
    return np.arange(len(metadata))


def _export_left_right(
    dataset,
    output_dir: Path,
    subjects: Iterable[int],
    sfreq: int | None = None,
    source_sfreq: int | None = None,
) -> None:
    _, _, _, LeftRightImagery, _ = _import_moabb()
    paradigm = LeftRightImagery()
    _export_with_paradigm(dataset, paradigm, output_dir, subjects, sfreq, source_sfreq)


def _export_with_paradigm(
    dataset,
    paradigm,
    output_dir: Path,
    subjects: Iterable[int],
    sfreq: int | None = None,
    source_sfreq: int | None = None,
) -> None:
    all_x = []
    all_y = []
    subject_counts = []

    for subject in subjects:
        print(f"Loading {dataset.code}, subject {subject}...")
        x, labels, metadata = paradigm.get_data(dataset=dataset, subjects=[subject])
        order = _sort_metadata(metadata)
        x = x[order]
        labels = np.asarray(labels)[order]
        if sfreq is not None and source_sfreq is not None:
            x = _resample_trials(x, source_sfreq, sfreq)
        all_x.append(x.astype(np.float32, copy=False))
        all_y.append(labels.astype(str, copy=False))
        subject_counts.append(len(labels))
        print(f"  subject {subject}: X={x.shape}, labels={labels.shape}")

    x_out = np.concatenate(all_x, axis=0)
    y_out = np.concatenate(all_y, axis=0)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "X.npy", x_out)
    np.save(output_dir / "labels.npy", y_out)
    np.save(output_dir / "subject_trial_counts.npy", np.asarray(subject_counts, dtype=np.int64))
    print(f"Saved {output_dir / 'X.npy'} {x_out.shape}")
    print(f"Saved {output_dir / 'labels.npy'} {y_out.shape}")
    print(f"Saved subject counts: {subject_counts}")


def _subject_cache_paths(output_dir: Path, subject: int) -> tuple[Path, Path]:
    cache_dir = output_dir / "subjects"
    return cache_dir / f"s{subject:02d}_X.npy", cache_dir / f"s{subject:02d}_labels.npy"


def _save_subject_cache(
    dataset,
    paradigm,
    output_dir: Path,
    subjects: Iterable[int],
    sfreq: int | None = None,
    source_sfreq: int | None = None,
    overwrite_subjects: bool = False,
    continue_on_error: bool = False,
) -> list[int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "subjects").mkdir(parents=True, exist_ok=True)
    saved_subjects = []

    for subject in subjects:
        x_path, y_path = _subject_cache_paths(output_dir, subject)
        if x_path.exists() and y_path.exists() and not overwrite_subjects:
            print(f"Subject {subject} cache exists, skipping download.")
            saved_subjects.append(subject)
            continue

        try:
            print(f"Loading {dataset.code}, subject {subject}...")
            x, labels, metadata = paradigm.get_data(dataset=dataset, subjects=[subject])
            order = _sort_metadata(metadata)
            x = x[order]
            labels = np.asarray(labels)[order]
            if sfreq is not None and source_sfreq is not None:
                x = _resample_trials(x, source_sfreq, sfreq)
            np.save(x_path, x.astype(np.float32, copy=False))
            np.save(y_path, labels.astype(str, copy=False))
            saved_subjects.append(subject)
            print(f"  saved subject {subject}: X={x.shape}, labels={labels.shape}")
        except Exception as exc:
            if not continue_on_error:
                raise
            print(f"  failed subject {subject}: {exc}")

    return saved_subjects


def _combine_subject_cache(output_dir: Path, subjects: Iterable[int]) -> None:
    subjects = list(subjects)
    x_paths = []
    y_paths = []
    for subject in subjects:
        x_path, y_path = _subject_cache_paths(output_dir, subject)
        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"Missing cached subject {subject}. Expected {x_path} and {y_path}."
            )
        x_paths.append(x_path)
        y_paths.append(y_path)

    x_shapes = [np.load(path, mmap_mode="r").shape for path in x_paths]
    y_arrays = [np.load(path, mmap_mode="r") for path in y_paths]
    if len({shape[1:] for shape in x_shapes}) != 1:
        raise ValueError(f"Subject trial shapes do not match: {x_shapes}")

    total_trials = int(sum(shape[0] for shape in x_shapes))
    out_shape = (total_trials,) + x_shapes[0][1:]
    x_out = open_memmap(output_dir / "X.npy", mode="w+", dtype=np.float32, shape=out_shape)
    y_out = np.empty((total_trials,), dtype=y_arrays[0].dtype)
    subject_counts = []

    start = 0
    for x_path, y_arr, shape in zip(x_paths, y_arrays, x_shapes):
        stop = start + shape[0]
        x_out[start:stop] = np.load(x_path, mmap_mode="r")
        y_out[start:stop] = y_arr[:]
        subject_counts.append(shape[0])
        start = stop
    x_out.flush()

    np.save(output_dir / "labels.npy", y_out)
    np.save(output_dir / "subject_trial_counts.npy", np.asarray(subject_counts, dtype=np.int64))
    print(f"Saved {output_dir / 'X.npy'} {out_shape}")
    print(f"Saved {output_dir / 'labels.npy'} {y_out.shape}")
    print(f"Saved subject counts: {subject_counts}")


def export_zhou2016(data_root: Path) -> None:
    Zhou2016, _, _, _, MotorImagery = _import_moabb()
    dataset = Zhou2016()
    # Keep all three MI labels here. utils/dataloader.py follows the original
    # DBConformer protocol: select session 1 first, then keep left/right hand.
    paradigm = MotorImagery(events=["left_hand", "right_hand", "feet"], n_classes=3)
    _export_with_paradigm(
        dataset=dataset,
        paradigm=paradigm,
        output_dir=data_root / "Zhou2016",
        subjects=dataset.subject_list,
    )


def export_openbmi(
    data_root: Path,
    sfreq: int,
    subjects: Iterable[int] | None = None,
    sessions: Iterable[int] = (1, 2),
    mat_root: Path | None = None,
    overwrite_subjects: bool = False,
    continue_on_error: bool = False,
    combine_only: bool = False,
) -> None:
    _, Lee2019_MI, Lee2019, LeftRightImagery, _ = _import_moabb()
    if mat_root is None:
        dataset = Lee2019_MI(sessions=tuple(sessions), train_run=True, test_run=False)
    else:
        dataset = make_local_openbmi_dataset(Lee2019, mat_root, sessions=tuple(sessions))
    subjects = list(subjects) if subjects is not None else list(dataset.subject_list)
    output_dir = data_root / "OpenBMI"
    paradigm = LeftRightImagery()

    if not combine_only:
        _save_subject_cache(
            dataset=dataset,
            paradigm=paradigm,
            output_dir=output_dir,
            subjects=subjects,
            sfreq=sfreq,
            source_sfreq=1000,
            overwrite_subjects=overwrite_subjects,
            continue_on_error=continue_on_error,
        )
    _combine_subject_cache(output_dir, subjects)


def make_local_openbmi_dataset(lee2019_base, mat_root: Path, sessions: tuple[int, ...]):
    class LocalOpenBMI(lee2019_base):
        def __init__(self):
            super().__init__("MI", train_run=True, test_run=False, sessions=sessions)
            self.mat_root = Path(mat_root)
            self.code = "LocalOpenBMI"

        def data_path(self, subject, path=None, force_update=False, update_path=None, verbose=None):
            subject_paths = []
            for session in self.sessions:
                filename = f"sess{session:02d}_subj{subject:02d}_EEG_MI.mat"
                candidates = [
                    self.mat_root / f"session{session}" / f"s{subject}" / filename,
                    self.mat_root / f"session{session}" / f"s{subject:02d}" / filename,
                    self.mat_root / f"session{session}" / filename,
                    self.mat_root / f"s{subject}" / filename,
                    self.mat_root / f"s{subject:02d}" / filename,
                    self.mat_root / filename,
                ]
                for candidate in candidates:
                    if candidate.exists():
                        subject_paths.append(str(candidate))
                        break
                else:
                    tried = "\n  ".join(str(candidate) for candidate in candidates)
                    raise FileNotFoundError(
                        f"Cannot find OpenBMI subject {subject}, session {session} .mat file. "
                        f"Expected filename: {filename}\nTried:\n  {tried}"
                    )
            return subject_paths

    return LocalOpenBMI()


def export_openbmi_small_legacy(data_root: Path, sfreq: int) -> None:
    _, Lee2019_MI, _, _, _ = _import_moabb()
    dataset = Lee2019_MI(sessions=(1, 2), train_run=True, test_run=False)
    _export_left_right(
        dataset=dataset,
        output_dir=data_root / "OpenBMI",
        subjects=dataset.subject_list,
        sfreq=sfreq,
        source_sfreq=1000,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare MOABB datasets for FastGatedConformer_LOSO.py.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["Zhou2016", "OpenBMI"],
        choices=["Zhou2016", "OpenBMI"],
        help="Datasets to export.",
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="Repository data directory. Default: data",
    )
    parser.add_argument(
        "--openbmi-sfreq",
        type=int,
        default=250,
        choices=[250, 1000],
        help="Saved OpenBMI sampling rate. 250 is recommended for local training.",
    )
    parser.add_argument(
        "--openbmi-subjects",
        nargs="+",
        type=int,
        default=None,
        help="Optional OpenBMI subject ids, e.g. --openbmi-subjects 1 2 3. Useful for testing/resume.",
    )
    parser.add_argument(
        "--openbmi-sessions",
        nargs="+",
        type=int,
        default=[1, 2],
        choices=[1, 2],
        help="OpenBMI sessions to export. Default: both sessions.",
    )
    parser.add_argument(
        "--openbmi-mat-root",
        default=None,
        help=(
            "Local folder containing OpenBMI .mat files. Use this when MOABB's FTP "
            "download is blocked. The script searches common layouts such as "
            "session1/s1/sess01_subj01_EEG_MI.mat and flat folders."
        ),
    )
    parser.add_argument(
        "--overwrite-subjects",
        action="store_true",
        help="Redownload/re-export subject cache files even if they already exist.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue exporting later OpenBMI subjects if one subject fails.",
    )
    parser.add_argument(
        "--combine-only",
        action="store_true",
        help="Only combine existing OpenBMI subject cache files into X.npy/labels.npy.",
    )
    parser.add_argument(
        "--download-timeout",
        type=int,
        default=120,
        help="Socket timeout in seconds for MOABB downloads. Default: 120.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    socket.setdefaulttimeout(args.download_timeout)
    data_root = Path(args.data_root)
    if "Zhou2016" in args.datasets:
        export_zhou2016(data_root)
    if "OpenBMI" in args.datasets:
        export_openbmi(
            data_root,
            sfreq=args.openbmi_sfreq,
            subjects=args.openbmi_subjects,
            sessions=args.openbmi_sessions,
            mat_root=Path(args.openbmi_mat_root) if args.openbmi_mat_root else None,
            overwrite_subjects=args.overwrite_subjects,
            continue_on_error=args.continue_on_error,
            combine_only=args.combine_only,
        )


if __name__ == "__main__":
    main()
