"""Estimate forward-pass MACs/FLOPs for DBConformer-family models.

The estimate counts Linear and Conv layers with hooks and adds the two
attention matrix multiplications inside each MultiHeadAttention block.
Reported values are for a single trial (batch size 1), inference only.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.network import (
    backbone_net,
    backbone_net_dbconformer,
    backbone_net_fastgatedconformer,
    backbone_net_fgtm_spatial_fgtm,
    backbone_net_fgtm_spatial_transformer,
    backbone_net_shallow,
    backbone_net_temporal_transformer_no_spatial_transformer,
)


OUT = ROOT / "docs" / "bspc_submission" / "figure_data" / "model_macs_flops.csv"

DATASETS = {
    "BNCI2014001": dict(chn=22, class_num=2, time_sample_num=1001, sample_rate=250, patch_size=125),
    "BNCI2014002": dict(chn=15, class_num=2, time_sample_num=2561, sample_rate=512, patch_size=128),
    "BNCI2014004": dict(chn=3, class_num=2, time_sample_num=1126, sample_rate=250, patch_size=125),
    "Zhou2016": dict(chn=14, class_num=2, time_sample_num=1251, sample_rate=250, patch_size=125),
    "MI1-7": dict(chn=59, class_num=2, time_sample_num=750, sample_rate=250, patch_size=125),
}

DBCONFORMER_FAMILY_MODELS = {
    "DBConformer": backbone_net_dbconformer,
    "FGTM + S-Transformer": backbone_net_fgtm_spatial_transformer,
    "T-Transformer + no S-Transformer": backbone_net_temporal_transformer_no_spatial_transformer,
    "T-FGTM + S-FGTM": backbone_net_fgtm_spatial_fgtm,
    "FastGatedConformer": backbone_net_fastgatedconformer,
}

MAIN_BASELINE_MODELS = ["EEGNet", "ShallowConvNet"]


def make_args(dataset: str) -> SimpleNamespace:
    cfg = DATASETS[dataset]
    depth = 2 if dataset in ["BNCI2014001", "BNCI2014004"] else 6
    return SimpleNamespace(
        data_name=dataset,
        trial_num=-1,
        N=-1,
        F1=4,
        D=2,
        F2=8,
        weight=1,
        gate_flag=False,
        posemb_flag=True,
        chn_atten_flag=True,
        branch="all",
        emb_size=40,
        spa_dim=16,
        transformer_depth_tem=depth,
        transformer_depth_chn=depth,
        subject_adv_weight=0.0,
        align=True,
        dropoutRate=0.25,
        lr=0.001,
        batch_size=32,
        max_epoch=100,
        data_env="gpu",
        SEED=1,
        data=dataset,
        local_dir=f"./data/{dataset}/",
        result_dir="./logs/",
        **cfg,
    )


def estimate_macs(model: nn.Module, x: torch.Tensor) -> int:
    macs = 0
    handles = []

    def add_linear(module: nn.Linear, inputs, output):
        nonlocal macs
        inp = inputs[0]
        batch_items = inp.numel() // inp.shape[-1]
        macs += int(batch_items * module.in_features * module.out_features)

    def add_conv(module, inputs, output):
        nonlocal macs
        out = output
        if isinstance(out, tuple):
            out = out[0]
        kernel_ops = module.weight[0].numel()
        macs += int(out.numel() * kernel_ops)

    def add_attention_matmul(module, inputs, output):
        nonlocal macs
        x_in = inputs[0]
        if x_in.ndim != 3:
            return
        bsz, tokens, dim = x_in.shape
        macs += int(2 * bsz * tokens * tokens * dim)

    for module in model.modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(add_linear))
        elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
            handles.append(module.register_forward_hook(add_conv))
        elif module.__class__.__name__ == "MultiHeadAttention":
            handles.append(module.register_forward_hook(add_attention_matmul))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(x)
    model.train(was_training)

    for handle in handles:
        handle.remove()
    return macs


def build_main_baseline(model_name: str, args: SimpleNamespace) -> nn.Module:
    if model_name == "EEGNet":
        net_f, net_c = backbone_net(args, return_type="xy")
        return nn.Sequential(net_f, net_c)
    if model_name == "ShallowConvNet":
        net_f, net_c = backbone_net_shallow(args, return_type="xy")
        return nn.Sequential(net_f, net_c)
    raise ValueError(model_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT))
    args_cli = parser.parse_args()

    rows = []
    for dataset in DATASETS:
        args = make_args(dataset)
        x = torch.zeros(1, 1, args.chn, args.time_sample_num)
        for model_name in MAIN_BASELINE_MODELS:
            torch.manual_seed(1)
            model = build_main_baseline(model_name, args)
            macs = estimate_macs(model, x)
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            rows.append(
                {
                    "dataset": dataset,
                    "model": model_name,
                    "trainable_params": params,
                    "macs_per_trial": macs,
                    "flops_per_trial": macs * 2,
                    "macs_million": round(macs / 1e6, 4),
                    "flops_million": round((macs * 2) / 1e6, 4),
                }
            )
            print(dataset, model_name, "params", params, "MACs(M)", round(macs / 1e6, 4))

        for model_name, builder in DBCONFORMER_FAMILY_MODELS.items():
            torch.manual_seed(1)
            model = builder(args)
            macs = estimate_macs(model, x)
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            rows.append(
                {
                    "dataset": dataset,
                    "model": model_name,
                    "trainable_params": params,
                    "macs_per_trial": macs,
                    "flops_per_trial": macs * 2,
                    "macs_million": round(macs / 1e6, 4),
                    "flops_million": round((macs * 2) / 1e6, 4),
                }
            )
            print(dataset, model_name, "params", params, "MACs(M)", round(macs / 1e6, 4))

    out = Path(args_cli.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote", out)


if __name__ == "__main__":
    main()
