"""
Measure inference latency for EEGNet, ShallowConvNet, DBConformer, and FastGatedConformer.

This script does not train models and does not require real EEG data. It builds
the same network definitions used by FastGatedConformer_LOSO.py, creates dataset-shaped
dummy tensors, and measures forward-pass latency with fixed batch size.

Outputs:
    docs/bspc_submission/figure_data/inference_latency.csv
    docs/bspc_submission/figure_data/inference_latency_summary.csv
    logs/efficiency/inference_latency_YYYY-mm-dd_HH_MM_SS.txt

Example:
    python tools/measure_inference_latency.py
    python tools/measure_inference_latency.py --device cuda --batch-size 32 --warmup 50 --repeats 200
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.network import (  # noqa: E402
    backbone_net,
    backbone_net_dbconformer,
    backbone_net_fastgatedconformer,
    backbone_net_shallow,
)


DATASET_CONFIGS = {
    "BNCI2014001": dict(N=9, chn=22, class_num=2, time_sample_num=1001, sample_rate=250, trial_num=144),
    "BNCI2014002": dict(N=14, chn=15, class_num=2, time_sample_num=2561, sample_rate=512, trial_num=100),
    "BNCI2014004": dict(N=9, chn=3, class_num=2, time_sample_num=1126, sample_rate=250, trial_num=120),
    "Zhou2016": dict(N=4, chn=14, class_num=2, time_sample_num=1251, sample_rate=250, trial_num=-1),
    "MI1-7": dict(N=7, chn=59, class_num=2, time_sample_num=750, sample_rate=250, trial_num=200),
}

DATASET_LABELS = {
    "BNCI2014001": "BNCI2014001",
    "BNCI2014002": "BNCI2014002",
    "BNCI2014004": "BNCI2014004",
    "Zhou2016": "Zhou2016",
    "MI1-7": "Blankertz2007",
}

MODEL_LABELS = {
    "EEGNet": "EEGNet",
    "shallow": "ShallowConvNet",
    "DBConformer": "DBConformer",
    "FastGatedConformer": "FastGatedConformer",
}


def make_args(dataset: str, model: str, batch_size: int) -> SimpleNamespace:
    cfg = DATASET_CONFIGS[dataset].copy()
    args = SimpleNamespace(**cfg)
    args.data_name = dataset
    args.backbone = model
    args.batch_size = batch_size
    args.F1 = 4
    args.D = 2
    args.F2 = 8
    args.dropoutRate = 0.25
    args.dropout_rate = 0.25
    args.weight = 1
    args.gate_flag = False
    args.posemb_flag = True
    args.chn_atten_flag = True
    args.branch = "all"
    args.emb_size = 40
    args.spa_dim = 16
    if dataset in ["BNCI2014001", "BNCI2014004"]:
        args.transformer_depth_tem = 2
        args.transformer_depth_chn = 2
    else:
        args.transformer_depth_tem = 6
        args.transformer_depth_chn = 6
    args.patch_size = 128 if dataset in ["BNCI2014002"] else 125
    return args


def build_model(args: SimpleNamespace) -> nn.Module:
    if args.backbone == "EEGNet":
        net_f, net_c = backbone_net(args, return_type="xy")
        return nn.Sequential(net_f, net_c)
    if args.backbone == "shallow":
        net_f, net_c = backbone_net_shallow(args, return_type="xy")
        return nn.Sequential(net_f, net_c)
    if args.backbone == "DBConformer":
        return backbone_net_dbconformer(args)
    if args.backbone == "FastGatedConformer":
        return backbone_net_fastgatedconformer(args)
    raise ValueError(f"Unsupported model: {args.backbone}")


def make_dummy(args: SimpleNamespace, device: torch.device) -> torch.Tensor:
    if args.backbone in ["EEGNet", "shallow"]:
        shape = (args.batch_size, 1, args.chn, args.time_sample_num)
    else:
        # Match FastGatedConformer_LOSO.py before END_TO_END_BACKBONES forward:
        # inputs_source.unsqueeze_(3).permute(0, 3, 1, 2)
        shape = (args.batch_size, 1, args.chn, args.time_sample_num)
    return torch.randn(*shape, device=device)


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_latency(
    model: nn.Module,
    dummy: torch.Tensor,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> tuple[float, float, float]:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        synchronize(device)

        if device.type == "cuda":
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            elapsed_ms = []
            for _ in range(repeats):
                starter.record()
                _ = model(dummy)
                ender.record()
                torch.cuda.synchronize(device)
                elapsed_ms.append(starter.elapsed_time(ender))
        else:
            elapsed_ms = []
            for _ in range(repeats):
                start = time.perf_counter()
                _ = model(dummy)
                elapsed_ms.append((time.perf_counter() - start) * 1000.0)

    mean_ms = sum(elapsed_ms) / len(elapsed_ms)
    variance = sum((x - mean_ms) ** 2 for x in elapsed_ms) / max(1, len(elapsed_ms) - 1)
    std_ms = math.sqrt(variance)
    median_ms = sorted(elapsed_ms)[len(elapsed_ms) // 2]
    return mean_ms, std_ms, median_ms


def measure_one(dataset: str, model_name: str, args_cli: argparse.Namespace, device: torch.device) -> dict:
    args = make_args(dataset, model_name, args_cli.batch_size)
    torch.manual_seed(args_cli.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args_cli.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = build_model(args).to(device)
    dummy = make_dummy(args, device)
    total_params, trainable_params = count_params(model)
    mean_ms, std_ms, median_ms = measure_latency(model, dummy, device, args_cli.warmup, args_cli.repeats)
    peak_memory_mb = ""
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    return {
        "dataset": dataset,
        "dataset_label": DATASET_LABELS[dataset],
        "model": model_name,
        "model_label": MODEL_LABELS[model_name],
        "batch_size": args.batch_size,
        "input_shape": "x".join(str(x) for x in tuple(dummy.shape)),
        "device": str(device),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "warmup": args_cli.warmup,
        "repeats": args_cli.repeats,
        "inference_latency_ms_mean": mean_ms,
        "inference_latency_ms_std": std_ms,
        "inference_latency_ms_median": median_ms,
        "inference_latency_s_mean": mean_ms / 1000.0,
        "peak_memory_mb": peak_memory_mb,
    }


def fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(v) for k, v in row.items()})


def build_summary(rows: list[dict]) -> list[dict]:
    summary = []
    for model_name in MODEL_LABELS:
        model_rows = [r for r in rows if r["model"] == model_name]
        if not model_rows:
            continue
        summary.append({
            "model": model_name,
            "model_label": MODEL_LABELS[model_name],
            "mean_trainable_params": sum(r["trainable_params"] for r in model_rows) / len(model_rows),
            "mean_inference_latency_ms": sum(r["inference_latency_ms_mean"] for r in model_rows) / len(model_rows),
            "mean_inference_latency_s": sum(r["inference_latency_s_mean"] for r in model_rows) / len(model_rows),
            "mean_peak_memory_mb": (
                sum(float(r["peak_memory_mb"]) for r in model_rows if r["peak_memory_mb"] != "")
                / len([r for r in model_rows if r["peak_memory_mb"] != ""])
                if any(r["peak_memory_mb"] != "" for r in model_rows)
                else ""
            ),
        })
    return summary


def write_log(path: Path, rows: list[dict], summary: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Inference latency measurement",
        f"Time: {datetime.now().isoformat(sep=' ', timespec='seconds')}",
        f"Rows: {len(rows)}",
        "",
        "Per-dataset results:",
    ]
    for r in rows:
        lines.append(
            f"{r['dataset_label']} | {r['model_label']} | "
            f"params={r['trainable_params']} | input={r['input_shape']} | "
            f"latency={r['inference_latency_ms_mean']:.4f} ms "
            f"({r['inference_latency_s_mean']:.6f} s)"
        )
    lines.extend(["", "Macro summaries:"])
    for r in summary:
        lines.append(
            f"{r['model_label']} | mean params={r['mean_trainable_params']:.0f} | "
            f"mean latency={r['mean_inference_latency_ms']:.4f} ms "
            f"({r['mean_inference_latency_s']:.6f} s)"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure inference latency for EEG decoding models.")
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_CONFIGS), choices=list(DATASET_CONFIGS))
    parser.add_argument("--models", nargs="+", default=list(MODEL_LABELS), choices=list(MODEL_LABELS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--out-dir", default=str(ROOT / "docs" / "bspc_submission" / "figure_data"))
    parser.add_argument("--log-dir", default=str(ROOT / "logs" / "efficiency"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    rows = []
    for dataset in args.datasets:
        for model_name in args.models:
            print(f"Measuring {DATASET_LABELS[dataset]} / {MODEL_LABELS[model_name]}...")
            rows.append(measure_one(dataset, model_name, args, device))

    summary = build_summary(rows)
    out_dir = Path(args.out_dir)
    write_csv(out_dir / "inference_latency.csv", rows)
    write_csv(out_dir / "inference_latency_summary.csv", summary)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H_%M_%S")
    log_path = Path(args.log_dir) / f"inference_latency_{timestamp}.txt"
    write_log(log_path, rows, summary)

    print(out_dir / "inference_latency.csv")
    print(out_dir / "inference_latency_summary.csv")
    print(log_path)


if __name__ == "__main__":
    main()
