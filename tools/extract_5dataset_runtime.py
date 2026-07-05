"""
Extract runtime summaries for the five-dataset main-model comparison.

This script reads existing log files only; it does not run training.

Outputs:
    docs/bspc_submission/figure_data/runtime_5datasets_by_seed.csv
    docs/bspc_submission/figure_data/runtime_5datasets_summary.csv
    docs/bspc_submission/figure_data/runtime_5datasets_comparison.csv

The previous generic extractor inferred log duration from the timestamp embedded
in the filename plus a fixed UTC+8 offset. Most early logs follow that rule, but
some later Zhou2016 logs already use local timestamps in their filenames. To
avoid reporting a false 0.00 min runtime, this script primarily uses filesystem
creation time -> last write time on Windows, and falls back to filename-derived
times when the metadata duration is invalid.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_DIR = ROOT / "logs"
DEFAULT_OUT_DIR = ROOT / "docs" / "bspc_submission" / "figure_data"

DATASETS = ["BNCI2014001", "BNCI2014002", "BNCI2014004", "Zhou2016", "MI1-7"]
DATASET_LABELS = {
    "BNCI2014001": "BNCI2014001",
    "BNCI2014002": "BNCI2014002",
    "BNCI2014004": "BNCI2014004",
    "Zhou2016": "Zhou2016",
    "MI1-7": "Blankertz2007",
}
MODELS = ["EEGNet", "shallow", "DBConformer", "FastGatedConformer"]
MODEL_LABELS = {
    "EEGNet": "EEGNet",
    "shallow": "ShallowConvNet",
    "DBConformer": "DBConformer",
    "FastGatedConformer": "FastGatedConformer",
}

HEADER_RE = re.compile(r"^([A-Za-z0-9_]+):(.+)$", re.MULTILINE)
START_RE = re.compile(r"_(\d{4}-\d{2}-\d{2}_\d{2}_\d{2}_\d{2})$")


@dataclass
class LogRuntime:
    path: Path
    rel_path: str
    model: str
    dataset: str
    data_env: str
    seed: int | None
    runtime_min: float
    start_time: datetime
    end_time: datetime
    runtime_method: str


def read_text(path: Path) -> str:
    for encoding in ("utf-8", "cp936", "gbk"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def parse_header(text: str) -> dict[str, str]:
    header = {}
    for key, value in HEADER_RE.findall(text[:5000]):
        header[key] = value.strip()
    return header


def infer_from_filename(path: Path) -> tuple[str | None, str | None]:
    stem = path.stem
    for dataset in DATASETS:
        marker = f"_{dataset}_"
        if marker in stem:
            return stem.split(marker)[0], dataset
    return None, None


def parse_filename_time(path: Path) -> datetime | None:
    match = START_RE.search(path.stem)
    if not match:
        return None
    return datetime.strptime(match.group(1), "%Y-%m-%d_%H_%M_%S")


def choose_runtime(path: Path, utc_offset_hours: int, max_reasonable_min: float) -> tuple[float, datetime, datetime, str]:
    end_time = datetime.fromtimestamp(path.stat().st_mtime)
    candidates: list[tuple[str, datetime]] = []

    # On Windows, st_ctime is the file creation time. This is the most reliable
    # source for the current experiment logs because it handles both UTC-like and
    # local-time filenames.
    candidates.append(("file_creation_to_last_write", datetime.fromtimestamp(path.stat().st_ctime)))

    filename_time = parse_filename_time(path)
    if filename_time is not None:
        candidates.append((f"filename_plus_utc_offset_{utc_offset_hours}", filename_time + timedelta(hours=utc_offset_hours)))
        candidates.append(("filename_without_offset", filename_time))

    valid: list[tuple[float, datetime, str]] = []
    for method, start_time in candidates:
        duration = (end_time - start_time).total_seconds() / 60.0
        if 0 < duration <= max_reasonable_min:
            valid.append((duration, start_time, method))

    if valid:
        # Prefer the first valid candidate, which is usually file creation time.
        duration, start_time, method = valid[0]
        return duration, start_time, end_time, method

    # Last-resort fallback: clamp non-positive duration to 0.0 and keep the best
    # available start time so the anomaly is visible in the CSV.
    fallback_start = candidates[0][1] if candidates else end_time
    fallback_duration = max(0.0, (end_time - fallback_start).total_seconds() / 60.0)
    return fallback_duration, fallback_start, end_time, "fallback_nonpositive_or_implausible"


def parse_log(
    path: Path,
    log_dir: Path,
    utc_offset_hours: int,
    max_reasonable_min: float,
    allowed_data_envs: set[str] | None,
) -> LogRuntime | None:
    filename_model, filename_dataset = infer_from_filename(path)
    if filename_model not in MODELS or filename_dataset not in DATASETS:
        return None

    text = read_text(path)
    header = parse_header(text)
    model = header.get("backbone") or filename_model
    dataset = header.get("data_name") or filename_dataset
    if model not in MODELS or dataset not in DATASETS:
        return None
    data_env = header.get("data_env", "")
    if allowed_data_envs is not None and data_env not in allowed_data_envs:
        return None

    seed_raw = header.get("SEED", "")
    seed = int(seed_raw) if seed_raw.isdigit() else None
    runtime_min, start_time, end_time, runtime_method = choose_runtime(path, utc_offset_hours, max_reasonable_min)

    return LogRuntime(
        path=path,
        rel_path=str(path.relative_to(log_dir.parent)),
        model=model,
        dataset=dataset,
        data_env=data_env,
        seed=seed,
        runtime_min=runtime_min,
        start_time=start_time,
        end_time=end_time,
        runtime_method=runtime_method,
    )


def select_latest_five_seed_run(rows: list[LogRuntime]) -> list[LogRuntime]:
    rows = sorted(rows, key=lambda r: (r.start_time, r.end_time, r.rel_path))

    # Prefer the latest contiguous 5-log window containing seeds 1..5. This
    # handles reruns such as BNCI2014002 FastGatedConformer.
    windows: list[list[LogRuntime]] = []
    for idx in range(0, max(0, len(rows) - 4)):
        window = rows[idx : idx + 5]
        if {r.seed for r in window} == {1, 2, 3, 4, 5}:
            windows.append(window)

    if windows:
        return sorted(windows, key=lambda w: max(r.end_time for r in w))[-1]

    # Fallback: keep the latest log for each seed.
    latest_by_seed: dict[int, LogRuntime] = {}
    for row in rows:
        if row.seed is None:
            continue
        current = latest_by_seed.get(row.seed)
        if current is None or row.end_time > current.end_time:
            latest_by_seed[row.seed] = row
    return [latest_by_seed[s] for s in sorted(latest_by_seed) if s in latest_by_seed]


def round_or_blank(value: float | None, digits: int = 2) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_outputs(log_rows: list[LogRuntime], out_dir: Path) -> None:
    selected: list[LogRuntime] = []
    summary_rows: list[dict] = []

    for dataset in DATASETS:
        for model in MODELS:
            group = [r for r in log_rows if r.dataset == dataset and r.model == model]
            chosen = select_latest_five_seed_run(group)
            selected.extend(chosen)
            if not chosen:
                continue
            chosen = sorted(chosen, key=lambda r: (r.seed or 999, r.start_time))
            total = sum(r.runtime_min for r in chosen)
            mean_seed = total / len(chosen)
            last_seed = next((r for r in chosen if r.seed == 5), chosen[-1]).runtime_min
            wall_clock = (max(r.end_time for r in chosen) - min(r.start_time for r in chosen)).total_seconds() / 60.0
            summary_rows.append({
                "dataset": dataset,
                "dataset_label": DATASET_LABELS[dataset],
                "model": model,
                "model_label": MODEL_LABELS.get(model, model),
                "n_seed_logs": len(chosen),
                "data_envs": ";".join(sorted({r.data_env for r in chosen})),
                "five_seed_total_runtime_min": round_or_blank(total),
                "mean_seed_runtime_min": round_or_blank(mean_seed),
                "last_seed_runtime_min": round_or_blank(last_seed),
                "wall_clock_runtime_min": round_or_blank(wall_clock),
                "runtime_methods": ";".join(sorted({r.runtime_method for r in chosen})),
                "selected_paths": " | ".join(r.rel_path for r in chosen),
            })

    by_seed_rows = []
    for row in sorted(selected, key=lambda r: (DATASETS.index(r.dataset), MODELS.index(r.model), r.seed or 999, r.start_time)):
        by_seed_rows.append({
            "dataset": row.dataset,
            "dataset_label": DATASET_LABELS[row.dataset],
            "model": row.model,
            "model_label": MODEL_LABELS.get(row.model, row.model),
            "seed": row.seed if row.seed is not None else "",
            "data_env": row.data_env,
            "runtime_min": round_or_blank(row.runtime_min),
            "start_time": row.start_time.isoformat(sep=" ", timespec="seconds"),
            "end_time": row.end_time.isoformat(sep=" ", timespec="seconds"),
            "runtime_method": row.runtime_method,
            "path": row.rel_path,
        })

    summary_lookup = {(r["dataset"], r["model"]): r for r in summary_rows}
    comparison_rows = []
    for dataset in DATASETS:
        db = summary_lookup.get((dataset, "DBConformer"))
        fg = summary_lookup.get((dataset, "FastGatedConformer"))
        if not db or not fg:
            continue
        db_total = float(db["five_seed_total_runtime_min"])
        fg_total = float(fg["five_seed_total_runtime_min"])
        db_last = float(db["last_seed_runtime_min"])
        fg_last = float(fg["last_seed_runtime_min"])
        comparison_rows.append({
            "dataset": dataset,
            "dataset_label": DATASET_LABELS[dataset],
            "dbconformer_five_seed_total_min": round_or_blank(db_total),
            "fastgated_five_seed_total_min": round_or_blank(fg_total),
            "five_seed_reduction_percent": round_or_blank((db_total - fg_total) / db_total * 100 if db_total > 0 else None),
            "dbconformer_last_seed_min": round_or_blank(db_last),
            "fastgated_last_seed_min": round_or_blank(fg_last),
            "last_seed_reduction_percent": round_or_blank((db_last - fg_last) / db_last * 100 if db_last > 0 else None),
        })

    write_csv(
        out_dir / "runtime_5datasets_by_seed.csv",
        by_seed_rows,
        [
            "dataset",
            "dataset_label",
            "model",
            "model_label",
            "seed",
            "data_env",
            "runtime_min",
            "start_time",
            "end_time",
            "runtime_method",
            "path",
        ],
    )
    write_csv(
        out_dir / "runtime_5datasets_summary.csv",
        summary_rows,
        [
            "dataset",
            "dataset_label",
            "model",
            "model_label",
            "n_seed_logs",
            "data_envs",
            "five_seed_total_runtime_min",
            "mean_seed_runtime_min",
            "last_seed_runtime_min",
            "wall_clock_runtime_min",
            "runtime_methods",
            "selected_paths",
        ],
    )
    write_csv(
        out_dir / "runtime_5datasets_comparison.csv",
        comparison_rows,
        [
            "dataset",
            "dataset_label",
            "dbconformer_five_seed_total_min",
            "fastgated_five_seed_total_min",
            "five_seed_reduction_percent",
            "dbconformer_last_seed_min",
            "fastgated_last_seed_min",
            "last_seed_reduction_percent",
        ],
    )

    print(out_dir / "runtime_5datasets_by_seed.csv")
    print(out_dir / "runtime_5datasets_summary.csv")
    print(out_dir / "runtime_5datasets_comparison.csv")
    print("\nFive-seed runtime comparison:")
    for row in comparison_rows:
        print(
            f"{row['dataset_label']}: DBConformer={row['dbconformer_five_seed_total_min']} min, "
            f"FastGatedConformer={row['fastgated_five_seed_total_min']} min, "
            f"reduction={row['five_seed_reduction_percent']}%"
        )

    print("\nSelected five-seed totals for all main models:")
    for row in summary_rows:
        print(
            f"{row['dataset_label']} | {MODEL_LABELS.get(row['model'], row['model'])}: "
            f"{row['five_seed_total_runtime_min']} min"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract five-dataset runtime comparisons from existing logs.")
    parser.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR), help="Directory containing training logs.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory for runtime CSV files.")
    parser.add_argument("--utc-offset-hours", type=int, default=8, help="Fallback filename timestamp UTC offset.")
    parser.add_argument("--max-reasonable-min", type=float, default=240.0, help="Reject inferred per-log durations above this value.")
    parser.add_argument(
        "--data-envs",
        nargs="+",
        default=["gpu"],
        help="Only include logs with these data_env values. Default keeps GPU logs only.",
    )
    parser.add_argument(
        "--include-all-data-envs",
        action="store_true",
        help="Include GPU and local/CPU logs. Useful for auditing, not for fair runtime comparison.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = Path(args.log_dir)
    out_dir = Path(args.out_dir)
    allowed_data_envs = None if args.include_all_data_envs else set(args.data_envs)
    logs = sorted(log_dir.glob("*.txt"), key=lambda p: p.stat().st_mtime)
    parsed = [
        row
        for path in logs
        if (row := parse_log(path, log_dir, args.utc_offset_hours, args.max_reasonable_min, allowed_data_envs)) is not None
    ]
    build_outputs(parsed, out_dir)


if __name__ == "__main__":
    main()
