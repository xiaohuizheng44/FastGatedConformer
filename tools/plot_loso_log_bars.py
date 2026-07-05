"""
Plot bar charts from extracted LOSO log CSVs.

Run:
    python tools/extract_loso_log_results.py
    python tools/plot_loso_log_bars.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

try:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
except ImportError as exc:
    raise SystemExit(
        "matplotlib and pandas are required. Install them, then rerun:\n"
        "  pip install matplotlib pandas"
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "docs" / "bspc_submission" / "figure_data"
OUT_DIR = ROOT / "docs" / "bspc_submission" / "data_result_csv"

SUMMARY_CSV = DATA_DIR / "log_experiment_summary.csv"

DATASET_ORDER = ["BNCI2014001", "BNCI2014002", "BNCI2014004", "Zhou2016", "MI1-7"]
STRUCTURAL_DATASET_ORDER = DATASET_ORDER
DATASET_LABELS = {
    "BNCI2014001": "BNCI2014001",
    "BNCI2014002": "BNCI2014002",
    "BNCI2014004": "BNCI2014004",
    "Zhou2016": "Zhou2016",
    "MI1-7": "Blankertz2007",
}

MAIN_MODELS = ["EEGNet", "ShallowConvNet", "DBConformer", "FastGatedConformer"]
STRUCTURAL_MODELS = [
    "DBConformer",
    "FGTM + S-Transformer",
    "T-Transformer + no S-Transformer",
    "T-FGTM + S-FGTM",
    "FastGatedConformer",
]
COLORS = {
    "EEGNet": "#4C78A8",
    "ShallowConvNet": "#72B7B2",
    "DBConformer": "#F58518",
    "FastGatedConformer": "#54A24B",
    "FGTM + S-Transformer": "#B279A2",
    "T-Transformer + no S-Transformer": "#E45756",
    "T-FGTM + S-FGTM": "#4C78A8",
}

PARAMETER_FALLBACKS = {
    ("DBConformer", "BNCI2014001"): 93747,
    ("FastGatedConformer", "BNCI2014001"): 25107,
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.7,
    })


def latest_main_logs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df["is_latest_in_folder"].astype(str).str.lower().eq("true")]
    # Drop exploratory folders from default plots. The official ablation folder
    # for T-FGTM + S-FGTM is kept because those logs live in logs/双fgtm.
    df = df.sort_values("last_write_time")
    return df.drop_duplicates(["model", "dataset", "folder"], keep="last")


def add_macro_average(df: pd.DataFrame, models: list[str], datasets: list[str]) -> pd.DataFrame:
    rows = [df]
    for model in models:
        sub = df[(df["model"] == model) & (df["dataset"].isin(datasets))]
        if sub.empty:
            continue
        rows.append(pd.DataFrame([{
            "model": model,
            "dataset": "Macro average",
            "mean_accuracy": sub["mean_accuracy"].mean(),
            "seed_std": pd.NA,
            "params_trainable": pd.NA,
            "duration_min_last_seed": sub["duration_min_last_seed"].sum(),
        }]))
    return pd.concat(rows, ignore_index=True)


def complete_params(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for idx, row in df.iterrows():
        if pd.isna(row["params_trainable"]):
            df.at[idx, "params_trainable"] = PARAMETER_FALLBACKS.get((row["model"], row["dataset"]), pd.NA)
    return df


def dedupe_model_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("last_write_time")
    # Prefer root logs over exploratory subfolders when the same model/dataset
    # appears more than once; otherwise keep the most recent row.
    root = df[df["folder"].astype(str).eq("logs")]
    non_root = df[~df.index.isin(root.index)]
    root_keys = set(zip(root["model"], root["dataset"]))
    non_root = non_root[
        ~non_root.apply(lambda r: (r["model"], r["dataset"]) in root_keys, axis=1)
    ]
    df = pd.concat([non_root, root], ignore_index=True)
    return df.sort_values("last_write_time").drop_duplicates(["model", "dataset"], keep="last")


def save(fig, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{name}.png"
    pdf = OUT_DIR / f"{name}.pdf"
    fig.tight_layout()
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(png)
    print(pdf)


def grouped_bar(
    ax,
    df: pd.DataFrame,
    models: list[str],
    datasets: list[str],
    y_col: str,
    yerr_col: str | None = None,
    label_fmt: str = "{:.1f}",
    label_rotation: int = 90,
) -> None:
    x_pos = list(range(len(datasets)))
    width = min(0.82 / len(models), 0.18)

    for idx, model in enumerate(models):
        sub = df[df["model"] == model].set_index("dataset")
        values = [sub.loc[d, y_col] if d in sub.index else float("nan") for d in datasets]
        yerr = None
        if yerr_col:
            yerr = [
                0 if d not in sub.index or pd.isna(sub.loc[d, yerr_col]) else sub.loc[d, yerr_col]
                for d in datasets
            ]
        offsets = [p + (idx - (len(models) - 1) / 2) * width for p in x_pos]
        bars = ax.bar(
            offsets,
            values,
            width=width,
            label=model,
            color=COLORS.get(model, "#64748B"),
            yerr=yerr,
            capsize=2 if yerr_col else 0,
            linewidth=0.45,
            edgecolor="#334155",
        )
        for bar in bars:
            height = bar.get_height()
            if pd.isna(height):
                continue
            offset = max(abs(height) * 0.018, 0.15)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + offset,
                label_fmt.format(height),
                ha="center",
                va="bottom",
                fontsize=6.4,
                rotation=label_rotation,
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets])


def plot_main_accuracy(df: pd.DataFrame) -> None:
    datasets = DATASET_ORDER + ["Macro average"]
    plot_df = add_macro_average(df[df["model"].isin(MAIN_MODELS)], MAIN_MODELS, DATASET_ORDER)
    fig, ax = plt.subplots(figsize=(12.2, 5.3))
    grouped_bar(ax, plot_df, MAIN_MODELS, datasets, "mean_accuracy", "seed_std")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(58, 88)
    ax.set_title("LOSO accuracy comparison across datasets")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save(fig, "figure_log_main_accuracy")


def plot_main_parameters(df: pd.DataFrame) -> None:
    plot_df = df[df["model"].isin(MAIN_MODELS) & df["dataset"].isin(DATASET_ORDER)].copy()
    fig, ax = plt.subplots(figsize=(12.2, 5.3))
    grouped_bar(
        ax,
        plot_df,
        MAIN_MODELS,
        DATASET_ORDER,
        "params_trainable",
        None,
        label_fmt="{:,.0f}",
    )
    ax.set_ylabel("Trainable parameters")
    ax.set_ylim(0, plot_df["params_trainable"].max() * 1.22)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_title("Parameter count comparison")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save(fig, "figure_log_main_parameters")


def plot_main_runtime(df: pd.DataFrame) -> None:
    models = ["DBConformer", "FastGatedConformer"]
    plot_df = df[df["model"].isin(models) & df["dataset"].isin(DATASET_ORDER)].copy()
    fig, ax = plt.subplots(figsize=(10.6, 5.1))
    grouped_bar(
        ax,
        plot_df,
        models,
        DATASET_ORDER,
        "duration_min_last_seed",
        None,
        label_fmt="{:.0f}",
        label_rotation=0,
    )
    ax.set_ylabel("Training time of last seed log (min)")
    ax.set_ylim(0, plot_df["duration_min_last_seed"].max() * 1.22)
    ax.set_title("Estimated runtime comparison from log timestamps")
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    save(fig, "figure_log_runtime_db_vs_fastgated")


def plot_structural_accuracy(df: pd.DataFrame) -> None:
    datasets = STRUCTURAL_DATASET_ORDER + ["Macro average"]
    plot_df = df[df["model"].isin(STRUCTURAL_MODELS)].copy()
    plot_df = add_macro_average(plot_df, STRUCTURAL_MODELS, STRUCTURAL_DATASET_ORDER)
    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    grouped_bar(ax, plot_df, STRUCTURAL_MODELS, datasets, "mean_accuracy", "seed_std")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(68, 88)
    ax.set_title("Structural ablation comparison")
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.23))
    save(fig, "figure_log_structural_ablation_accuracy")


def export_plot_data(df: pd.DataFrame) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    main = add_macro_average(
        df[df["model"].isin(MAIN_MODELS) & df["dataset"].isin(DATASET_ORDER)],
        MAIN_MODELS,
        DATASET_ORDER,
    )
    structural = add_macro_average(
        df[df["model"].isin(STRUCTURAL_MODELS) & df["dataset"].isin(STRUCTURAL_DATASET_ORDER)],
        STRUCTURAL_MODELS,
        STRUCTURAL_DATASET_ORDER,
    )
    main["model"] = pd.Categorical(main["model"], MAIN_MODELS, ordered=True)
    main["dataset"] = pd.Categorical(main["dataset"], DATASET_ORDER + ["Macro average"], ordered=True)
    main = main.sort_values(["dataset", "model"])
    structural["model"] = pd.Categorical(structural["model"], STRUCTURAL_MODELS, ordered=True)
    structural["dataset"] = pd.Categorical(
        structural["dataset"], STRUCTURAL_DATASET_ORDER + ["Macro average"], ordered=True
    )
    structural = structural.sort_values(["dataset", "model"])
    main.to_csv(DATA_DIR / "plot_main_comparison_from_logs.csv", index=False, encoding="utf-8-sig")
    structural.to_csv(DATA_DIR / "plot_structural_ablation_from_logs.csv", index=False, encoding="utf-8-sig")
    print(DATA_DIR / "plot_main_comparison_from_logs.csv")
    print(DATA_DIR / "plot_structural_ablation_from_logs.csv")


def main() -> None:
    setup_style()
    df = pd.read_csv(SUMMARY_CSV)
    df = latest_main_logs(df)
    df = complete_params(df)
    for col in ["mean_accuracy", "seed_std", "params_trainable", "duration_min_last_seed"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = dedupe_model_dataset(df)

    export_plot_data(df)
    plot_main_accuracy(df)
    plot_main_parameters(df)
    plot_main_runtime(df)
    plot_structural_accuracy(df)


if __name__ == "__main__":
    main()
