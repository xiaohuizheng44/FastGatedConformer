import argparse
import ast
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


MODEL_LABELS = {
    "EEGNet": "EEGNet",
    "shallow": "ShallowConvNet",
    "DBConformer": "DBConformer",
    "FastGatedConformer": "FastGatedConformer",
    "FGTM_SpatialTransformer": "FGTM + Spatial Transformer",
    "TemporalTransformer_NoSpatialTransformer": "Temporal Transformer + No Spatial Transformer",
    "DGMambaConformer": "DGMambaConformer",
}


def parse_log(path: Path):
    text = path.read_text(encoding="cp936", errors="ignore")
    seed = re.findall(r"\nSEED:(\d+)", text)
    backbone = re.findall(r"\nbackbone:([^\n]+)", text)
    env = re.findall(r"\ndata_env:([^\n]+)", text)
    epoch = re.findall(r"\nmax_epoch:([^\n]+)", text)
    params = re.findall(r"Model params: total=(\d+), trainable=(\d+)", text)
    arrays = []
    for line in text.splitlines():
        line = line.strip()
        if not (line.startswith("[") and line.endswith("]") and "," in line):
            continue
        try:
            value = ast.literal_eval(line)
        except Exception:
            continue
        if isinstance(value, list) and value and all(isinstance(x, (int, float)) for x in value):
            arrays.append(value)
    if not arrays or not seed or not backbone:
        return None
    dataset_match = re.search(r"(BNCI\d+)", path.name)
    if not dataset_match:
        return None
    return {
        "file": path.name,
        "dataset": dataset_match.group(1),
        "seed": int(seed[-1]),
        "backbone": backbone[-1].strip(),
        "env": env[-1].strip() if env else "NA",
        "epoch": epoch[-1].strip() if epoch else "NA",
        "params": int(params[-1][0]) if params else None,
        "arr": arrays[-1],
        "avg": float(np.mean(arrays[-1])),
        "mtime": path.stat().st_mtime,
    }


def collect_runs(log_dir: Path, datasets, min_runs: int):
    rows = []
    for dataset in datasets:
        for path in log_dir.glob(f"*{dataset}_*.txt"):
            parsed = parse_log(path)
            if parsed and parsed["env"] == "gpu" and parsed["epoch"] == "100":
                rows.append(parsed)

    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["backbone"])].append(row)

    selected = {}
    for key, group in groups.items():
        latest_by_seed = {}
        for row in sorted(group, key=lambda r: r["mtime"]):
            latest_by_seed[row["seed"]] = row
        deduped = [latest_by_seed[s] for s in sorted(latest_by_seed)]
        if len(deduped) >= min_runs:
            selected[key] = deduped
    return selected


def build_dataset_rows(selected, datasets, backbones):
    rows = []
    for backbone in backbones:
        label = MODEL_LABELS.get(backbone, backbone)
        per_dataset = []
        params = None
        for dataset in datasets:
            runs = selected.get((dataset, backbone))
            if not runs:
                continue
            seed_means = np.array([run["avg"] for run in runs], dtype=float)
            rows.append(
                {
                    "model": label,
                    "dataset": dataset,
                    "n_runs": len(runs),
                    "mean_accuracy": float(seed_means.mean()),
                    "seed_std": float(seed_means.std(ddof=1)) if len(seed_means) > 1 else 0.0,
                    "params": runs[-1]["params"],
                }
            )
            per_dataset.append(float(seed_means.mean()))
            params = runs[-1]["params"]
        if per_dataset:
            rows.append(
                {
                    "model": label,
                    "dataset": "Macro average",
                    "n_runs": min(len(selected[(d, backbone)]) for d in datasets if (d, backbone) in selected),
                    "mean_accuracy": float(np.mean(per_dataset)),
                    "seed_std": float(np.std(per_dataset, ddof=0)),
                    "params": params,
                }
            )
    return rows


def write_csv(rows, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "dataset", "n_runs", "mean_accuracy", "seed_std", "params"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "model": row["model"],
                    "dataset": row["dataset"],
                    "n_runs": row["n_runs"],
                    "mean_accuracy": f"{row['mean_accuracy']:.3f}",
                    "seed_std": f"{row['seed_std']:.3f}",
                    "params": row["params"],
                }
            )


def write_markdown(rows, out_path: Path):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"]].append(row)

    order = ["BNCI2014001", "BNCI2014002", "BNCI2014004", "Macro average"]
    lines = []
    for dataset in order:
        dataset_rows = grouped.get(dataset, [])
        if not dataset_rows:
            continue
        dataset_rows.sort(key=lambda x: x["mean_accuracy"], reverse=True)
        lines.append(f"## {dataset}")
        lines.append("")
        lines.append("| Model | Accuracy (%) | Seed std | Params |")
        lines.append("| --- | ---: | ---: | ---: |")
        for row in dataset_rows:
            lines.append(
                f"| {row['model']} | {row['mean_accuracy']:.3f} | {row['seed_std']:.3f} | {row['params']} |"
            )
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--out-dir", default="docs/bspc_submission/log_tables")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["BNCI2014001", "BNCI2014002", "BNCI2014004"],
    )
    parser.add_argument("--min-runs", type=int, default=5)
    parser.add_argument(
        "--backbones",
        nargs="*",
        default=[
            "EEGNet",
            "shallow",
            "DBConformer",
            "FastGatedConformer",
            "FGTM_SpatialTransformer",
            "TemporalTransformer_NoSpatialTransformer",
        ],
    )
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    selected = collect_runs(log_dir, args.datasets, args.min_runs)
    rows = build_dataset_rows(selected, args.datasets, args.backbones)
    out_dir = Path(args.out_dir)
    write_csv(rows, out_dir / "log_summary_table.csv")
    write_markdown(rows, out_dir / "log_summary_table.md")
    print(f"Wrote {out_dir / 'log_summary_table.csv'}")
    print(f"Wrote {out_dir / 'log_summary_table.md'}")


if __name__ == "__main__":
    main()
