"""
Extract LOSO experiment results from DBConformer log files.

Outputs:
    docs/bspc_submission/figure_data/log_seed_runs.csv
    docs/bspc_submission/figure_data/log_experiment_summary.csv

The training script creates one log per seed. The last seed log usually also
contains the "final results" block summarizing all seeds, so this script keeps
both seed-level rows and final experiment-level rows.
"""

from __future__ import annotations

import argparse
import ast
import csv
import re
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_DIR = ROOT / "logs"
DEFAULT_OUT_DIR = ROOT / "docs" / "bspc_submission" / "figure_data"
DEFAULT_SKIP_DIR_PREFIXES = ("archived",)

DATASET_NAMES = [
    "BNCI2014001",
    "BNCI2014002",
    "BNCI2014004",
    "Zhou2016",
    "MI1-7",
    "OpenBMI",
]

MODEL_DISPLAY = {
    "shallow": "ShallowConvNet",
    "EEGNet": "EEGNet",
    "DBConformer": "DBConformer",
    "FastGatedConformer": "FastGatedConformer",
    "FGTM_SpatialTransformer": "FGTM + S-Transformer",
    "TemporalTransformer_NoSpatialTransformer": "T-Transformer + no S-Transformer",
    "FGTM_SpatialFGTM": "T-FGTM + S-FGTM",
    "DGMambaConformer": "DGMambaConformer",
}

HEADER_RE = re.compile(r"^([A-Za-z0-9_]+):(.+)$", re.MULTILINE)
PARAM_RE = re.compile(r"Model params: total=(\d+), trainable=(\d+)")
START_RE = re.compile(r"_(\d{4}-\d{2}-\d{2}_\d{2}_\d{2}_\d{2})$")


def read_text(path: Path) -> str:
    for encoding in ("utf-8", "cp936", "gbk"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def infer_from_filename(path: Path) -> tuple[str | None, str | None]:
    stem = path.stem
    for dataset in DATASET_NAMES:
        marker = f"_{dataset}_"
        if marker in stem:
            return stem.split(marker)[0], dataset
    return None, None


def parse_start_time(path: Path, utc_offset_hours: int) -> datetime | None:
    match = START_RE.search(path.stem)
    if not match:
        return None
    utc_time = datetime.strptime(match.group(1), "%Y-%m-%d_%H_%M_%S")
    return utc_time + timedelta(hours=utc_offset_hours)


def parse_header(text: str) -> dict[str, str]:
    header = {}
    for key, value in HEADER_RE.findall(text[:5000]):
        header[key] = value.strip()
    return header


def parse_float_line(line: str) -> float | None:
    try:
        return float(line.strip())
    except ValueError:
        return None


def parse_vector(line: str) -> list[float] | None:
    line = line.strip()
    if not line.startswith("[") or not line.endswith("]"):
        return None
    try:
        return [float(x) for x in ast.literal_eval(line)]
    except Exception:
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?", line)
        return [float(x) for x in nums] if nums else None


def parse_numpy_vector_block(text: str) -> list[float] | None:
    blocks = re.findall(r"\[[^\[\]]+\]", text, flags=re.S)
    if not blocks:
        return None
    block = blocks[-1]
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", block)
    return [float(x) for x in nums] if nums else None


def parse_seed_result(text: str) -> tuple[list[float] | None, float | None]:
    before_final = text.split("####################final results####################")[0]
    lines = [line.strip() for line in before_final.splitlines() if line.strip()]
    for idx in range(len(lines) - 2, -1, -1):
        vector = parse_vector(lines[idx])
        avg = parse_float_line(lines[idx + 1]) if idx + 1 < len(lines) else None
        if vector is not None and avg is not None:
            return vector, avg
    return None, None


def parse_final_result(text: str) -> tuple[list[float] | None, float | None, float | None]:
    marker = "####################final results####################"
    if marker not in text:
        return None, None, None
    tail = text.split(marker)[-1]
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    floats = [parse_float_line(line) for line in lines]
    floats = [value for value in floats if value is not None]
    if len(floats) < 2:
        return None, None, None
    return parse_numpy_vector_block(tail), floats[-2], floats[-1]


def parse_log(path: Path, log_dir: Path, utc_offset_hours: int) -> dict:
    text = read_text(path)
    header = parse_header(text)
    filename_backbone, filename_dataset = infer_from_filename(path)
    params = PARAM_RE.search(text)
    seed_subjects, seed_avg = parse_seed_result(text)
    final_subject_mean, final_mean, final_std = parse_final_result(text)
    start_time = parse_start_time(path, utc_offset_hours)
    end_time = datetime.fromtimestamp(path.stat().st_mtime)
    duration_min = None
    if start_time is not None:
        duration_min = max(0.0, (end_time - start_time).total_seconds() / 60.0)

    backbone = header.get("backbone") or filename_backbone
    dataset = header.get("data_name") or filename_dataset
    seed = header.get("SEED")
    rel_path = str(path.relative_to(log_dir.parent))

    return {
        "path": rel_path,
        "folder": str(path.parent.relative_to(log_dir.parent)),
        "backbone": backbone,
        "model": MODEL_DISPLAY.get(backbone, backbone),
        "dataset": dataset,
        "seed": int(seed) if seed and seed.isdigit() else "",
        "max_epoch": header.get("max_epoch", ""),
        "batch_size": header.get("batch_size", ""),
        "branch": header.get("branch", ""),
        "channel_attention": header.get("chn_atten_flag", ""),
        "params_total": int(params.group(1)) if params else "",
        "params_trainable": int(params.group(2)) if params else "",
        "seed_subject_acc": seed_subjects,
        "seed_avg_accuracy": seed_avg,
        "has_final_results": final_mean is not None,
        "final_subject_mean": final_subject_mean,
        "final_mean_accuracy": final_mean,
        "final_seed_std": final_std,
        "duration_min": duration_min,
        "last_write_time": end_time.isoformat(sep=" ", timespec="seconds"),
    }


def vector_to_columns(prefix: str, vector: list[float] | None, max_len: int = 60) -> dict[str, float | str]:
    columns = {f"{prefix}{i}": "" for i in range(max_len)}
    if vector is None:
        return columns
    for idx, value in enumerate(vector[:max_len]):
        columns[f"{prefix}{idx}"] = value
    return columns


def write_csv(path: Path, rows: list[dict], vector_fields: list[str]) -> None:
    scalar_keys = []
    for row in rows:
        for key in row:
            if key not in vector_fields and key not in scalar_keys:
                scalar_keys.append(key)
    fieldnames = scalar_keys[:]
    for field in vector_fields:
        fieldnames.extend(f"{field}{i}" for i in range(60))

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = {key: value for key, value in row.items() if key not in vector_fields}
            for field in vector_fields:
                out.update(vector_to_columns(field, row.get(field)))
            writer.writerow(out)


def build_experiment_summary(seed_rows: list[dict]) -> list[dict]:
    final_rows = [row for row in seed_rows if row["has_final_results"]]
    # If reruns exist, keep all final rows in the CSV but add a latest flag so
    # plotting scripts can choose the most recent completed run.
    groups = {}
    for row in final_rows:
        key = (row["backbone"], row["dataset"], row["folder"])
        groups.setdefault(key, []).append(row)
    latest_paths = set()
    for rows in groups.values():
        latest = sorted(rows, key=lambda r: r["last_write_time"])[-1]
        latest_paths.add(latest["path"])

    summary = []
    for row in final_rows:
        summary.append({
            "path": row["path"],
            "folder": row["folder"],
            "backbone": row["backbone"],
            "model": row["model"],
            "dataset": row["dataset"],
            "params_total": row["params_total"],
            "params_trainable": row["params_trainable"],
            "mean_accuracy": row["final_mean_accuracy"],
            "seed_std": row["final_seed_std"],
            "duration_min_last_seed": row["duration_min"],
            "is_latest_in_folder": row["path"] in latest_paths,
            "subject_mean": row["final_subject_mean"],
            "last_write_time": row["last_write_time"],
        })
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract DBConformer LOSO log results to CSV.")
    parser.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR), help="Log directory.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="CSV output directory.")
    parser.add_argument(
        "--include-archived",
        action="store_true",
        help="Also parse logs in archived* subdirectories under the log directory.",
    )
    parser.add_argument(
        "--utc-offset-hours",
        type=int,
        default=8,
        help="Offset added to timestamps embedded in log filenames. Default: 8.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = Path(args.log_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logs = sorted(log_dir.rglob("*.txt"), key=lambda p: p.stat().st_mtime)
    if not args.include_archived:
        logs = [
            path for path in logs
            if not any(part.startswith(DEFAULT_SKIP_DIR_PREFIXES) for part in path.relative_to(log_dir).parts[:-1])
        ]
    seed_rows = [parse_log(path, log_dir, args.utc_offset_hours) for path in logs]
    seed_rows = [row for row in seed_rows if row["backbone"] and row["dataset"]]
    summary_rows = build_experiment_summary(seed_rows)

    seed_csv = out_dir / "log_seed_runs.csv"
    summary_csv = out_dir / "log_experiment_summary.csv"
    write_csv(seed_csv, seed_rows, ["seed_subject_acc", "final_subject_mean"])
    write_csv(summary_csv, summary_rows, ["subject_mean"])

    print(f"Parsed log files: {len(seed_rows)}")
    print(f"Final experiment summaries: {len(summary_rows)}")
    print(seed_csv)
    print(summary_csv)

    for row in summary_rows:
        print(
            f"{row['folder']} | {row['model']} | {row['dataset']} | "
            f"acc={row['mean_accuracy']:.5f} | std={row['seed_std']:.5f} | "
            f"params={row['params_trainable']}"
        )


if __name__ == "__main__":
    main()
