"""Build extended efficiency and ablation CSV tables for manuscript editing."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "bspc_submission" / "figure_data"
OUT_LOG = ROOT / "docs" / "bspc_submission" / "log_tables"


def read_csv(name: str) -> list[dict[str, str]]:
    with (FIG / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, rows: list[dict[str, object]], title: str) -> None:
    headers = list(rows[0].keys())
    lines = [f"# {title}", "", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt_float(value: str | float, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return ""


def main() -> None:
    efficiency = read_csv("model_efficiency_table.csv")
    latency = read_csv("inference_latency.csv")
    macs = read_csv("model_macs_flops.csv")
    structural = read_csv("plot_structural_ablation_from_logs.csv")

    latency_by_key = {(r["dataset"], r["model_label"]): r for r in latency}
    macs_by_key = {(r["dataset"], r["model"]): r for r in macs}

    main_rows = []
    for r in efficiency:
        dataset = r["dataset"]
        model = r["model"]
        lat = latency_by_key.get((dataset, model), {})
        mc = macs_by_key.get((dataset, model), {})
        latency_s = float(r["inference_latency_per_batch_s"])
        main_rows.append(
            {
                "Dataset": r["dataset_label"],
                "Model": model,
                "Accuracy (%)": fmt_float(r["accuracy_percent"], 3),
                "Params": f"{int(float(r['parameters'])):,}",
                "Single-seed train (s)": fmt_float(r["single_seed_training_duration_s"], 2),
                "Latency batch32 (ms)": fmt_float(latency_s * 1000, 3),
                "Throughput (trials/s)": fmt_float(32.0 / latency_s, 1),
                "Peak GPU memory (MB)": fmt_float(lat.get("peak_memory_mb", ""), 2),
                "MACs/trial (M)": fmt_float(mc.get("macs_million", ""), 3),
                "FLOPs/trial (M)": fmt_float(mc.get("flops_million", ""), 3),
            }
        )

    write_csv(FIG / "model_efficiency_extended.csv", main_rows)
    write_md(OUT_LOG / "model_efficiency_extended.md", main_rows, "Extended model efficiency table")

    # Structural ablation: dataset-level rows plus macro average.
    structural_rows = []
    for r in structural:
        if r["dataset"] == "Macro average":
            continue
        dataset = r["dataset"]
        model = r["model"]
        mc = macs_by_key.get((dataset, model), {})
        structural_rows.append(
            {
                "Architecture": model,
                "Dataset": "Blankertz2007" if dataset == "MI1-7" else dataset,
                "Accuracy (%)": fmt_float(r["mean_accuracy"], 3),
                "Seed std": fmt_float(r["seed_std"], 3),
                "Params": f"{int(float(r['params_trainable'])):,}",
                "Runtime last seed (min)": fmt_float(r["duration_min_last_seed"], 2),
                "MACs/trial (M)": fmt_float(mc.get("macs_million", ""), 3),
                "FLOPs/trial (M)": fmt_float(mc.get("flops_million", ""), 3),
            }
        )

    macro_rows = []
    by_model: dict[str, list[dict[str, object]]] = {}
    for row in structural_rows:
        by_model.setdefault(str(row["Architecture"]), []).append(row)
    for model, rows in by_model.items():
        macro_rows.append(
            {
                "Architecture": model,
                "Dataset": "Macro average",
                "Accuracy (%)": fmt_float(sum(float(r["Accuracy (%)"]) for r in rows) / len(rows), 3),
                "Seed std": "",
                "Params": f"{round(sum(int(str(r['Params']).replace(',', '')) for r in rows) / len(rows)):,}",
                "Runtime last seed (min)": fmt_float(sum(float(r["Runtime last seed (min)"]) for r in rows) / len(rows), 2),
                "MACs/trial (M)": fmt_float(sum(float(r["MACs/trial (M)"]) for r in rows) / len(rows), 3),
                "FLOPs/trial (M)": fmt_float(sum(float(r["FLOPs/trial (M)"]) for r in rows) / len(rows), 3),
            }
        )

    ablation_rows = structural_rows + macro_rows
    write_csv(FIG / "structural_ablation_efficiency_extended.csv", ablation_rows)
    write_md(OUT_LOG / "structural_ablation_efficiency_extended.md", ablation_rows, "Extended structural ablation table")

    print("Wrote extended tables")


if __name__ == "__main__":
    main()
