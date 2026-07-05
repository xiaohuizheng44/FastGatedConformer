import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.FastGatedConformer import FastGatedConformer
from utils.dataloader import read_mi_combine_tar
from utils.utils import data_loader


DATASET_CONFIGS = {
    "BNCI2014001": dict(N=9, chn=22, class_num=2, time_sample_num=1001, sample_rate=250, trial_num=144),
    "BNCI2014002": dict(N=14, chn=15, class_num=2, time_sample_num=2561, sample_rate=512, trial_num=100),
    "BNCI2014004": dict(N=9, chn=3, class_num=2, time_sample_num=1126, sample_rate=250, trial_num=120),
    "Zhou2016": dict(N=4, chn=14, class_num=2, time_sample_num=1251, sample_rate=250, trial_num=-1),
    "MI1-7": dict(N=7, chn=59, class_num=2, time_sample_num=750, sample_rate=250, trial_num=200),
}

CHANNEL_NAMES = {
    "BNCI2014002": [
        "Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2",
        "A1", "A2", "F3", "F4", "T3", "T4", "Cz",
    ],
    "BNCI2014001": [
        "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4",
        "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
    ],
    "BNCI2014004": ["C3", "Cz", "C4"],
}


def build_args(dataset, subject, batch_size):
    cfg = DATASET_CONFIGS[dataset]
    transformer_depth = 2 if dataset in {"BNCI2014001", "BNCI2014004"} else 6
    patch_size = 128 if dataset in {"BNCI2014002", "BNCI2015001"} else 125
    return SimpleNamespace(
        data_name=dataset,
        data=dataset,
        idt=subject,
        paradigm="MI",
        N=cfg["N"],
        chn=cfg["chn"],
        class_num=cfg["class_num"],
        time_sample_num=cfg["time_sample_num"],
        sample_rate=cfg["sample_rate"],
        trial_num=cfg["trial_num"],
        backbone="FastGatedConformer",
        method=f"FastGatedConformer_{dataset}",
        gate_flag=False,
        posemb_flag=True,
        chn_atten_flag=True,
        branch="all",
        fgtm_flag=True,
        emb_size=40,
        spa_dim=16,
        transformer_depth_tem=transformer_depth,
        transformer_depth_chn=transformer_depth,
        patch_size=patch_size,
        align=True,
        batch_size=batch_size,
        data_env="local",
        SEED=1,
        dropoutRate=0.5,
        weight=1,
        return_source_index=False,
    )


def load_model(args, ckpt_path, device):
    model = FastGatedConformer(
        args,
        emb_size=args.emb_size,
        tem_depth=args.transformer_depth_tem,
        chn_depth=args.transformer_depth_chn,
        chn=args.chn,
        n_classes=args.class_num,
    )
    state = torch.load(ckpt_path, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch for {ckpt_path}: missing={missing}, unexpected={unexpected}"
        )
    model.to(device)
    model.eval()
    return model


def attention_weights(model, inputs):
    x = inputs.squeeze(1)
    x_spatial = model.channel_embedding(x)
    if model.posemb_flag:
        x_spatial = x_spatial + model.pos_embedding_spatial
    scores = model.spatial_attn_pool(x_spatial)
    return torch.softmax(scores, dim=1).squeeze(-1)


def compute_for_subject(dataset, subject, seed, batch_size, device):
    args = build_args(dataset, subject, batch_size)
    ckpt = Path("runs") / dataset / f"FastGatedConformer_S{subject}_seed{seed}.ckpt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    model = load_model(args, ckpt, device)

    x_src, y_src, x_tar, y_tar = read_mi_combine_tar(args)
    loaders = data_loader(x_src, y_src, x_tar, y_tar, args)
    loader = loaders["target-online"]

    attn_sum = torch.zeros(args.chn, device=device)
    grad_sum = torch.zeros(args.chn, device=device)
    n_samples = 0
    correct = 0

    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        bs = inputs.shape[0]

        with torch.no_grad():
            attn = attention_weights(model, inputs)
            _, logits = model(inputs)
            pred = logits.argmax(dim=1)
            correct += int((pred == labels).sum().item())
            attn_sum += attn.sum(dim=0)

        grad_inputs = inputs.detach().clone().requires_grad_(True)
        _, grad_logits = model(grad_inputs)
        selected = grad_logits.gather(1, labels.view(-1, 1)).sum()
        model.zero_grad(set_to_none=True)
        if grad_inputs.grad is not None:
            grad_inputs.grad.zero_()
        selected.backward()
        grad = grad_inputs.grad.detach().abs().squeeze(1).mean(dim=2)
        grad_sum += grad.sum(dim=0)
        n_samples += bs

    return {
        "subject": subject,
        "attention": (attn_sum / n_samples).detach().cpu().numpy(),
        "gradient": (grad_sum / n_samples).detach().cpu().numpy(),
        "accuracy": correct / n_samples * 100,
        "n_samples": n_samples,
    }


def normalize(values):
    values = np.asarray(values, dtype=float)
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def save_csv(path, channel_names, attention, gradient):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["channel_index", "channel", "attention_weight", "gradient_saliency"])
        for idx, (name, attn, grad) in enumerate(zip(channel_names, attention, gradient)):
            writer.writerow([idx, name, f"{attn:.8f}", f"{grad:.8f}"])


def plot_figure(path_png, path_svg, dataset, channel_names, attention, gradient, subject_accs, seed):
    attn_norm = normalize(attention)
    grad_norm = normalize(gradient)
    order = np.arange(len(channel_names))

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=300, constrained_layout=True)

    colors_a = plt.cm.Blues(0.35 + 0.6 * attn_norm)
    axes[0].bar(order, attn_norm, color=colors_a, edgecolor="#2f3b4a", linewidth=0.35)
    axes[0].set_title("A  Channel-attentive pooling", loc="left", fontweight="bold")
    axes[0].set_ylabel("Normalized importance")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_xticks(order)
    axes[0].set_xticklabels(channel_names, rotation=60, ha="right")
    for idx in np.argsort(attn_norm)[-3:]:
        axes[0].text(idx, attn_norm[idx] + 0.035, channel_names[idx], ha="center", va="bottom", fontsize=7)

    colors_b = plt.cm.Greens(0.35 + 0.6 * grad_norm)
    axes[1].bar(order, grad_norm, color=colors_b, edgecolor="#2f3b4a", linewidth=0.35)
    axes[1].set_title("B  Input-gradient saliency", loc="left", fontweight="bold")
    axes[1].set_ylim(0, 1.08)
    axes[1].set_xticks(order)
    axes[1].set_xticklabels(channel_names, rotation=60, ha="right")
    for idx in np.argsort(grad_norm)[-3:]:
        axes[1].text(idx, grad_norm[idx] + 0.035, channel_names[idx], ha="center", va="bottom", fontsize=7)

    fig.savefig(path_png, bbox_inches="tight")
    fig.savefig(path_svg, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="BNCI2014002", choices=sorted(DATASET_CONFIGS))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--subjects", nargs="*", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out-dir", default="docs/bspc_submission/interpretability")
    args = parser.parse_args()

    dataset_cfg = DATASET_CONFIGS[args.dataset]
    subjects = args.subjects if args.subjects else list(range(dataset_cfg["N"]))
    channel_names = CHANNEL_NAMES.get(args.dataset, [f"Ch{i + 1}" for i in range(dataset_cfg["chn"])])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_attention = []
    all_gradient = []
    subject_accs = []
    for subject in subjects:
        result = compute_for_subject(args.dataset, subject, args.seed, args.batch_size, device)
        all_attention.append(result["attention"])
        all_gradient.append(result["gradient"])
        subject_accs.append(result["accuracy"])
        print(
            f"S{subject}: n={result['n_samples']}, acc={result['accuracy']:.2f}%, "
            f"top-attn={channel_names[int(np.argmax(result['attention']))]}, "
            f"top-grad={channel_names[int(np.argmax(result['gradient']))]}"
        )

    attention = np.mean(np.stack(all_attention), axis=0)
    gradient = np.mean(np.stack(all_gradient), axis=0)

    stem = f"fastgated_interpretability_{args.dataset}_seed{args.seed}"
    save_csv(out_dir / f"{stem}.csv", channel_names, attention, gradient)
    plot_figure(
        out_dir / f"{stem}.png",
        out_dir / f"{stem}.svg",
        args.dataset,
        channel_names,
        attention,
        gradient,
        subject_accs,
        args.seed,
    )

    print("Saved:")
    print(out_dir / f"{stem}.csv")
    print(out_dir / f"{stem}.png")
    print(out_dir / f"{stem}.svg")


if __name__ == "__main__":
    main()
