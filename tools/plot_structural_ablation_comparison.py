from pathlib import Path

import pandas as pd

try:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
except ImportError as exc:
    raise SystemExit(
        "matplotlib and pandas are required. Install them, then rerun:\n"
        "  pip install matplotlib pandas\n"
        "  python tools\\plot_structural_ablation_comparison.py"
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "docs" / "bspc_submission" / "figure_data"
OUT_DIR = ROOT / "docs" / "bspc_submission" / "data_result_csv"

DATASET_ORDER = ["BNCI2014001", "BNCI2014002", "BNCI2014004", "Macro average"]
DATASET_ORDER_NO_MACRO = DATASET_ORDER[:-1]
VARIANT_ORDER = [
    "DBConformer",
    "FGTM + S-Transformer",
    "T-Transformer + no S-Transformer",
    "T-FGTM + S-FGTM",
    "FastGatedConformer",
]
COLORS = {
    "DBConformer": "#F58518",
    "FGTM + S-Transformer": "#B279A2",
    "T-Transformer + no S-Transformer": "#E45756",
    "T-FGTM + S-FGTM": "#4C78A8",
    "FastGatedConformer": "#54A24B",
}


STRUCTURAL_ABLATION = [
    # variant, dataset, mean accuracy, seed std, trainable parameters
    ("DBConformer", "BNCI2014001", 77.09877, 0.91480, 93747),
    ("DBConformer", "BNCI2014002", 76.85714, 0.80433, 251427),
    ("DBConformer", "BNCI2014004", 69.27778, 0.83107, 92267),
    ("DBConformer", "Macro average", 74.41100, None, None),
    ("FGTM + S-Transformer", "BNCI2014001", 76.31173, 0.79741, 64547),
    ("FGTM + S-Transformer", "BNCI2014002", 76.44286, 1.62343, 163827),
    ("FGTM + S-Transformer", "BNCI2014004", 69.55556, 0.22981, 63067),
    ("FGTM + S-Transformer", "Macro average", 74.10400, None, None),
    ("T-Transformer + no S-Transformer", "BNCI2014001", 75.58642, 0.46193, 54307),
    ("T-Transformer + no S-Transformer", "BNCI2014002", 76.51429, 0.60844, 133107),
    ("T-Transformer + no S-Transformer", "BNCI2014004", 69.74074, 0.58678, 52827),
    ("T-Transformer + no S-Transformer", "Macro average", 73.94700, None, None),
    ("T-FGTM + S-FGTM", "BNCI2014001", 76.23457, 0.42543, 35347),
    ("T-FGTM + S-FGTM", "BNCI2014002", 76.81429, 1.20000, 76227),
    ("T-FGTM + S-FGTM", "BNCI2014004", 69.92593, 0.46628, 33867),
    ("T-FGTM + S-FGTM", "Macro average", 74.32500, None, None),
    ("FastGatedConformer", "BNCI2014001", 76.34259, 0.82037, 25107),
    ("FastGatedConformer", "BNCI2014002", 77.34286, 1.00448, 45507),
    ("FastGatedConformer", "BNCI2014004", 70.33333, 0.64841, 23627),
    ("FastGatedConformer", "Macro average", 74.67300, None, None),
]


def setup_style():
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.7,
    })


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{name}.png"
    pdf = OUT_DIR / f"{name}.pdf"
    fig.tight_layout()
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(png)
    print(pdf)


def export_csv():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        STRUCTURAL_ABLATION,
        columns=["variant", "dataset", "mean_accuracy", "seed_std", "parameters"],
    )
    csv_path = DATA_DIR / "structural_ablation_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(csv_path)
    return df


def grouped_bar(ax, df, x_order, y_col, yerr_col=None, show_labels=True):
    x_pos = list(range(len(x_order)))
    width = min(0.82 / len(VARIANT_ORDER), 0.16)

    for idx, variant in enumerate(VARIANT_ORDER):
        subset = df[df["variant"] == variant].set_index("dataset")
        values = [subset.loc[x, y_col] if x in subset.index else float("nan") for x in x_order]
        yerr = None
        if yerr_col:
            yerr = [
                0 if pd.isna(subset.loc[x, yerr_col]) else subset.loc[x, yerr_col]
                for x in x_order
            ]
        offsets = [p + (idx - (len(VARIANT_ORDER) - 1) / 2) * width for p in x_pos]
        bars = ax.bar(
            offsets,
            values,
            width=width,
            label=variant,
            color=COLORS[variant],
            yerr=yerr,
            capsize=2 if yerr_col else 0,
            linewidth=0.5,
            edgecolor="#334155",
        )
        if show_labels:
            for bar in bars:
                height = bar.get_height()
                if pd.isna(height):
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.18,
                    f"{height:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    rotation=90,
                )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_order)


def plot_accuracy(df):
    plot_df = df.copy()
    plot_df["dataset"] = pd.Categorical(plot_df["dataset"], DATASET_ORDER, ordered=True)
    plot_df["variant"] = pd.Categorical(plot_df["variant"], VARIANT_ORDER, ordered=True)
    plot_df = plot_df.sort_values(["dataset", "variant"])

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    grouped_bar(
        ax,
        plot_df,
        x_order=DATASET_ORDER,
        y_col="mean_accuracy",
        yerr_col="seed_std",
    )
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("")
    ax.set_title("Structural ablation comparison")
    ax.set_ylim(68, 79)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    save(fig, "figure_structural_ablation_comparison")


def plot_parameters(df):
    plot_df = df[df["dataset"].isin(DATASET_ORDER_NO_MACRO)].copy()
    plot_df["dataset"] = pd.Categorical(plot_df["dataset"], DATASET_ORDER_NO_MACRO, ordered=True)
    plot_df["variant"] = pd.Categorical(plot_df["variant"], VARIANT_ORDER, ordered=True)
    plot_df = plot_df.sort_values(["dataset", "variant"])

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    grouped_bar(
        ax,
        plot_df,
        x_order=DATASET_ORDER_NO_MACRO,
        y_col="parameters",
        yerr_col=None,
        show_labels=False,
    )
    ax.set_ylabel("Trainable parameters")
    ax.set_xlabel("")
    ax.set_title("Parameter count of structural ablation variants")
    ax.set_ylim(0, plot_df["parameters"].max() * 1.18)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    for patch in ax.patches:
        height = patch.get_height()
        if pd.isna(height):
            continue
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            height * 1.04,
            f"{int(height):,}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            rotation=90,
        )
    save(fig, "figure_structural_ablation_parameters")


def main():
    setup_style()
    df = export_csv()
    plot_accuracy(df)
    plot_parameters(df)
    print(f"Saved structural ablation figures to: {OUT_DIR}")


if __name__ == "__main__":
    main()
