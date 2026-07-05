"""
Build a paper-ready model efficiency table from existing logs.

This combines:
  - parameters and accuracy from log_experiment_summary.csv
  - single-seed training duration from runtime_5datasets_by_seed.csv
  - inference latency from inference_latency.csv

If runtime_5datasets_by_seed.csv is missing, run:
    python tools/extract_5dataset_runtime.py

If inference_latency.csv is missing or outdated, run:
    python tools/measure_inference_latency.py --batch-size 32 --warmup 50 --repeats 200

Outputs:
    docs/bspc_submission/figure_data/model_efficiency_table.csv
    docs/bspc_submission/figure_data/model_efficiency_macro_summary.csv
    docs/bspc_submission/log_tables/model_efficiency_table.md
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DATA = ROOT / "docs" / "bspc_submission" / "figure_data"
LOG_TABLES = ROOT / "docs" / "bspc_submission" / "log_tables"

DATASETS = ["BNCI2014001", "BNCI2014002", "BNCI2014004", "Zhou2016", "MI1-7"]
DATASET_LABELS = {
    "BNCI2014001": "BNCI2014001",
    "BNCI2014002": "BNCI2014002",
    "BNCI2014004": "BNCI2014004",
    "Zhou2016": "Zhou2016",
    "MI1-7": "Blankertz2007",
}
MODELS = ["EEGNet", "ShallowConvNet", "DBConformer", "FastGatedConformer"]
BACKBONE_TO_MODEL = {
    "EEGNet": "EEGNet",
    "shallow": "ShallowConvNet",
    "DBConformer": "DBConformer",
    "FastGatedConformer": "FastGatedConformer",
}
MODEL_TO_BACKBONE = {v: k for k, v in BACKBONE_TO_MODEL.items()}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def maybe_run(script: str) -> None:
    subprocess.run([sys.executable, str(ROOT / "tools" / script)], cwd=str(ROOT), check=True)


def ensure_inputs(auto_run: bool) -> None:
    if not (FIGURE_DATA / "runtime_5datasets_by_seed.csv").exists():
        if not auto_run:
            raise FileNotFoundError("runtime_5datasets_by_seed.csv is missing. Run tools/extract_5dataset_runtime.py first.")
        maybe_run("extract_5dataset_runtime.py")
    if not (FIGURE_DATA / "inference_latency.csv").exists():
        if not auto_run:
            raise FileNotFoundError("inference_latency.csv is missing. Run tools/measure_inference_latency.py first.")
        maybe_run("measure_inference_latency.py")


def latest_main_rows(summary_rows: list[dict]) -> dict[tuple[str, str], dict]:
    rows = [
        r for r in summary_rows
        if r.get("model") in MODELS
        and r.get("dataset") in DATASETS
        and r.get("is_latest_in_folder", "").lower() == "true"
    ]
    rows.sort(key=lambda r: r.get("last_write_time", ""))
    out: dict[tuple[str, str], dict] = {}
    for r in rows:
        # Prefer root logs over exploratory subfolders.
        key = (r["dataset"], r["model"])
        if key not in out or r.get("folder") == "logs":
            out[key] = r
    return out


def selected_runtime_rows(runtime_rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for r in runtime_rows:
        model = BACKBONE_TO_MODEL.get(r.get("model"), r.get("model"))
        dataset = r.get("dataset")
        if dataset in DATASETS and model in MODELS:
            grouped.setdefault((dataset, model), []).append(r)
    return grouped


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def fmt_float(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def build_table() -> tuple[list[dict], list[dict]]:
    summary_rows = read_csv(FIGURE_DATA / "log_experiment_summary.csv")
    runtime_rows = read_csv(FIGURE_DATA / "runtime_5datasets_by_seed.csv")
    latency_rows = read_csv(FIGURE_DATA / "inference_latency.csv")

    summaries = latest_main_rows(summary_rows)
    runtimes = selected_runtime_rows(runtime_rows)
    latencies = {
        (r["dataset"], r["model_label"]): r
        for r in latency_rows
        if r.get("dataset") in DATASETS and r.get("model_label") in MODELS
    }

    table_rows: list[dict] = []
    for dataset in DATASETS:
        for model in MODELS:
            summary = summaries.get((dataset, model), {})
            runtime_group = runtimes.get((dataset, model), [])
            latency = latencies.get((dataset, model), {})

            runtime_values = [float(r["runtime_min"]) for r in runtime_group if r.get("runtime_min")]
            single_seed_duration = mean(runtime_values)
            params = summary.get("params_trainable") or latency.get("trainable_params") or ""
            accuracy = summary.get("mean_accuracy", "")
            latency_s = latency.get("inference_latency_s_mean", "")

            table_rows.append({
                "dataset": dataset,
                "dataset_label": DATASET_LABELS[dataset],
                "model": model,
                "parameters": str(int(float(params))) if params not in ("", None) else "",
                "single_seed_training_duration_s": fmt_float(single_seed_duration * 60.0, 2) if runtime_values else "",
                "inference_latency_per_batch_s": fmt_float(float(latency_s), 6) if latency_s not in ("", None) else "",
                "accuracy_percent": fmt_float(float(accuracy), 3) if accuracy not in ("", None) else "",
                "n_seed_runtime_logs": str(len(runtime_values)),
            })

    macro_rows: list[dict] = []
    for model in MODELS:
        sub = [r for r in table_rows if r["model"] == model]
        macro_rows.append({
            "model": model,
            "mean_parameters": fmt_float(mean([float(r["parameters"]) for r in sub if r["parameters"]]), 0),
            "mean_single_seed_training_duration_s": fmt_float(
                mean([float(r["single_seed_training_duration_s"]) for r in sub if r["single_seed_training_duration_s"]]), 2
            ),
            "mean_inference_latency_per_batch_s": fmt_float(
                mean([float(r["inference_latency_per_batch_s"]) for r in sub if r["inference_latency_per_batch_s"]]), 6
            ),
            "macro_accuracy_percent": fmt_float(
                mean([float(r["accuracy_percent"]) for r in sub if r["accuracy_percent"]]), 3
            ),
        })

    return table_rows, macro_rows


def write_markdown(path: Path, table_rows: list[dict], macro_rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Model efficiency table",
        "",
        "## Per-dataset values",
        "",
        "| Dataset | Model | Parameters | Single-seed training duration (s) | Inference latency per batch (s) | Accuracy (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in table_rows:
        lines.append(
            f"| {r['dataset_label']} | {r['model']} | {int(float(r['parameters'])):,} | "
            f"{r['single_seed_training_duration_s']} | {r['inference_latency_per_batch_s']} | {r['accuracy_percent']} |"
        )
    lines.extend([
        "",
        "## Macro average across five datasets",
        "",
        "| Model | Mean parameters | Mean single-seed training duration (s) | Mean inference latency per batch (s) | Macro accuracy (%) |",
        "|---|---:|---:|---:|---:|",
    ])
    for r in macro_rows:
        lines.append(
            f"| {r['model']} | {int(float(r['mean_parameters'])):,} | "
            f"{r['mean_single_seed_training_duration_s']} | {r['mean_inference_latency_per_batch_s']} | {r['macro_accuracy_percent']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build efficiency table from training and inference logs.")
    parser.add_argument("--auto-run-missing", action="store_true", help="Run prerequisite scripts when required CSVs are missing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_inputs(args.auto_run_missing)
    table_rows, macro_rows = build_table()

    table_fields = [
        "dataset",
        "dataset_label",
        "model",
        "parameters",
        "single_seed_training_duration_s",
        "inference_latency_per_batch_s",
        "accuracy_percent",
        "n_seed_runtime_logs",
    ]
    macro_fields = [
        "model",
        "mean_parameters",
        "mean_single_seed_training_duration_s",
        "mean_inference_latency_per_batch_s",
        "macro_accuracy_percent",
    ]
    write_csv(FIGURE_DATA / "model_efficiency_table.csv", table_rows, table_fields)
    write_csv(FIGURE_DATA / "model_efficiency_macro_summary.csv", macro_rows, macro_fields)
    write_markdown(LOG_TABLES / "model_efficiency_table.md", table_rows, macro_rows)

    print(FIGURE_DATA / "model_efficiency_table.csv")
    print(FIGURE_DATA / "model_efficiency_macro_summary.csv")
    print(LOG_TABLES / "model_efficiency_table.md")


if __name__ == "__main__":
    main()
