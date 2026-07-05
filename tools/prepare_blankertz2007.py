import argparse
from pathlib import Path

import mne
import numpy as np
import scipy.io as sio


RAW_DIR = Path("data/Blankertz2007")
OUT_DIR = Path("data/MI1")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert Blankertz2007 raw MAT files into the MI1 / MI1-7 numpy format."
    )
    parser.add_argument(
        "--start-sec",
        type=float,
        default=0.5,
        help="Window start in seconds relative to the cue marker. Default: 0.5",
    )
    parser.add_argument(
        "--end-sec",
        type=float,
        default=3.5,
        help="Window end in seconds relative to the cue marker. Default: 3.5",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(OUT_DIR),
        help="Output directory for X-7.npy and labels-7.npy. Default: data/MI1",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Optional suffix appended to the output directory name, e.g. _0to3",
    )
    parser.add_argument(
        "--moabb-style",
        action="store_true",
        help="Apply a MOABB-like MotorImagery preprocessing flow: 8-32 Hz IIR filtering, epoching, no baseline.",
    )
    parser.add_argument(
        "--fmin",
        type=float,
        default=8.0,
        help="High-pass cutoff for MOABB-style preprocessing. Default: 8.0",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=32.0,
        help="Low-pass cutoff for MOABB-style preprocessing. Default: 32.0",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Enable baseline correction using the full epoch window. Off by default to match MOABB MotorImagery.",
    )
    parser.add_argument(
        "--resample-hz",
        type=int,
        default=250,
        help="Resample exported trials to this sampling rate inside the preparation script. Default: 250",
    )
    args = parser.parse_args()
    if args.end_sec <= args.start_sec:
        raise ValueError("--end-sec must be greater than --start-sec.")
    return args


def _extract_channel_names(mat):
    clab = mat["nfo"][0, 0]["clab"]
    names = []
    for i in range(clab.shape[1]):
        entry = clab[0, i]
        if isinstance(entry, np.ndarray):
            names.append(str(entry.squeeze().item()))
        else:
            names.append(str(entry))
    return names


def _resample_trials(X: np.ndarray, original_fs: int, target_fs: int) -> np.ndarray:
    if original_fs == target_fs:
        return X
    if original_fs % target_fs != 0:
        raise ValueError(f"Only integer downsampling is supported, got {original_fs} -> {target_fs}")
    down = original_fs // target_fs
    return mne.filter.resample(X.astype(np.float64, copy=False), down=down)


def _build_epochs_moabb_style(mat, cnt_t, pos, labels, window_start_sec, window_end_sec, fmin, fmax, baseline):
    fs = int(np.array(mat["nfo"][0, 0]["fs"]).squeeze())
    ch_names = _extract_channel_names(mat)
    info = mne.create_info(ch_names=ch_names, sfreq=fs, ch_types=["eeg"] * len(ch_names))
    raw = mne.io.RawArray(cnt_t, info, verbose=False)
    raw.filter(l_freq=fmin, h_freq=fmax, method="iir", picks="eeg", verbose=False)

    event_ids = np.array([1 if int(label) == 1 else 2 for label in labels], dtype=np.int32)
    events = np.column_stack([
        pos.astype(np.int32),
        np.zeros(len(pos), dtype=np.int32),
        event_ids,
    ])
    event_map = {"class_0": 1, "class_1": 2}
    baseline_arg = (window_start_sec, window_end_sec) if baseline else None
    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_map,
        tmin=window_start_sec,
        tmax=window_end_sec,
        baseline=baseline_arg,
        preload=True,
        verbose=False,
    )
    # Keep float64 here because the current MNE resample path used later in
    # utils/dataloader.py rejects float32 for this dataset pipeline.
    X = epochs.get_data(copy=True).astype(np.float64)
    y = epochs.events[:, 2]
    y = np.where(y == 1, 0, 1).astype(np.int64)
    return X, y, fs


def load_subject_trials(mat_path: Path, window_start_sec: float, window_end_sec: float, moabb_style: bool, fmin: float, fmax: float, baseline: bool, target_fs: int):
    mat = sio.loadmat(str(mat_path), struct_as_record=True)

    cnt = mat["cnt"].astype(np.float32).T  # (channels, time)
    pos = np.array(mat["mrk"][0, 0]["pos"]).squeeze()
    labels = np.array(mat["mrk"][0, 0]["y"]).squeeze()
    fs = int(np.array(mat["nfo"][0, 0]["fs"]).squeeze())

    start_offset = int(window_start_sec * fs)
    end_offset = int(window_end_sec * fs)
    win_len = end_offset - start_offset

    if moabb_style:
        X, y, fs = _build_epochs_moabb_style(
            mat,
            cnt,
            pos,
            labels,
            window_start_sec,
            window_end_sec,
            fmin,
            fmax,
            baseline,
        )
        expected_len = win_len + 1
        if X.shape == (200, 59, expected_len):
            X = X[:, :, :-1]
        elif X.shape != (200, 59, win_len):
            raise ValueError(f"{mat_path.name}: unexpected MOABB-style shape {X.shape}")
        X = _resample_trials(X, fs, target_fs)
        return X, y, target_fs

    trials = []
    trial_labels = []
    for onset, label in zip(pos, labels):
        start = int(onset) + start_offset
        end = int(onset) + end_offset
        if start < 0 or end > cnt.shape[1]:
            raise ValueError(
                f"{mat_path.name}: trial window [{start}, {end}) is outside data range {cnt.shape[1]}"
            )
        trials.append(cnt[:, start:end])
        # Keep a consistent binary label space across all 7 subjects.
        # Original labels are {1, -1}; we map them to {0, 1}.
        trial_labels.append(0 if int(label) == 1 else 1)

    # Keep float64 so the later MNE downsampling path in dataloader stays
    # compatible across MNE versions.
    X = np.stack(trials, axis=0).astype(np.float64, copy=False)
    y = np.asarray(trial_labels, dtype=np.int64)

    if X.shape != (200, 59, win_len):
        raise ValueError(f"{mat_path.name}: unexpected shape {X.shape}")

    X = _resample_trials(X, fs, target_fs)
    return X, y, target_fs


def main():
    args = parse_args()
    files = sorted(RAW_DIR.glob("BCICIV_calib_ds1*_1000Hz.mat"))
    if len(files) != 7:
        raise FileNotFoundError(f"Expected 7 raw files in {RAW_DIR}, found {len(files)}")

    out_dir = Path(args.out_dir + args.suffix)

    all_x = []
    all_y = []
    for mat_path in files:
        X_sub, y_sub, fs = load_subject_trials(
            mat_path,
            args.start_sec,
            args.end_sec,
            args.moabb_style,
            args.fmin,
            args.fmax,
            args.baseline,
            args.resample_hz,
        )
        print(
            f"{mat_path.name}: X={X_sub.shape}, y={y_sub.shape}, fs={fs}, "
            f"class_counts={dict(zip(*np.unique(y_sub, return_counts=True)))}"
        )
        all_x.append(X_sub)
        all_y.append(y_sub)

    X = np.concatenate(all_x, axis=0)
    y = np.concatenate(all_y, axis=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X-7.npy", X)
    np.save(out_dir / "labels-7.npy", y)

    print(f"Window: {args.start_sec:.3f}s to {args.end_sec:.3f}s relative to cue")
    if args.moabb_style:
        print(
            f"MOABB-style preprocessing: filter={args.fmin:.1f}-{args.fmax:.1f} Hz, "
            f"baseline={'on' if args.baseline else 'off'}"
        )
    print(f"Saved sampling rate: {args.resample_hz} Hz")
    print(f"Saved {(out_dir / 'X-7.npy').as_posix()} with shape {X.shape}")
    print(f"Saved {(out_dir / 'labels-7.npy').as_posix()} with shape {y.shape}")


if __name__ == "__main__":
    main()
