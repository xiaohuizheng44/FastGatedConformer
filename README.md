# FastGatedConformer

Code for **FastGatedConformer: A Lightweight Gated Temporal Mixer for Cross-Subject EEG Motor Imagery Decoding**.

FastGatedConformer is a lightweight modification of DBConformer for cross-subject EEG motor imagery classification. It keeps the DBConformer temporal/spatial EEG embedding design, replaces the temporal Transformer with a Fast Gated Temporal Mixer (FGTM), removes the spatial Transformer, and retains channel-attentive spatial aggregation.

## What Is Included

```text
FastGatedConformer_LOSO.py                 Main LOSO training and evaluation entry
run_baseline_experiments.py         Runs EEGNet and ShallowConvNet baselines
run_batch_experiments.py            Runs FastGatedConformer, DBConformer, and ablations
models/
  DBConformer.py                    Reference DBConformer baseline and shared backbone components
  FastGatedConformer.py             Proposed lightweight model
  DBConformerAblations.py           Structural ablation variants
  DGMambaConformer.py               Exploratory Mamba-style variant
  EEGNet.py                         CNN baseline
  ShallowConvNet.py                 CNN baseline
  FC.py                             Classifier heads for non-end-to-end baselines
utils/                              Data loading, Euclidean Alignment, logging, training utilities
tools/
  prepare_moabb_datasets.py         Export MOABB datasets to local NumPy format
  prepare_blankertz2007.py          Prepare Blankertz2007 / BCI Competition IV Data set 1
  convert_bciciv_ds1_to_mi1.py      Convert manually downloaded BCIC IV DS1 files
  extract_loso_log_results.py       Parse LOSO logs into CSV summaries
  statistical_test.py               Subject-level paired statistical tests
  measure_inference_latency.py      Forward latency and GPU memory measurement
  estimate_model_macs.py            MACs/FLOPs estimation
  build_efficiency_table.py         Build efficiency tables
  build_extended_efficiency_tables.py
  plot_bspc_figures.py              Generate paper bar charts
  plot_structural_ablation_comparison.py
  generate_interpretability_figure.py
docs/bspc_submission/figure_data/   CSV files used to generate paper figures
docs/bspc_submission/statistics/     Statistical test outputs
```

Local datasets, checkpoints, and logs are intentionally ignored by Git. They are generated during reproduction.

## Environment

Python 3.8+ is recommended.

Install PyTorch according to your CUDA version first, then install the remaining packages:

```bash
pip install -r requirements.txt
```

The experiments were run with PyTorch, MOABB/MNE data utilities, and an NVIDIA RTX 4060 Laptop GPU. CPU execution is possible but slow.

## Data Preparation

The training scripts expect processed NumPy data under:

```text
data/<dataset>/
```

Supported datasets in this release:

- `BNCI2014001`
- `BNCI2014002`
- `BNCI2014004`
- `Zhou2016`
- `MI1-7` for Blankertz2007 / BCI Competition IV Data set 1

Prepare MOABB-supported datasets:

```bash
python tools/prepare_moabb_datasets.py --datasets BNCI2014001 BNCI2014002 BNCI2014004 Zhou2016
```

For Blankertz2007 / BCI Competition IV Data set 1, place the downloaded source files in the expected local folder and run:

```bash
python tools/prepare_blankertz2007.py
```

If using manually downloaded BCIC IV DS1 files, use:

```bash
python tools/convert_bciciv_ds1_to_mi1.py
```

## Main LOSO Experiments

Run FastGatedConformer on the five datasets:

```bash
python FastGatedConformer_LOSO.py 0 --backbone FastGatedConformer --data-names BNCI2014001 BNCI2014002 BNCI2014004 Zhou2016 MI1-7 --seeds 1 2 3 4 5 --max-epoch 100 --batch-size 32
```

Run DBConformer:

```bash
python FastGatedConformer_LOSO.py 0 --backbone DBConformer --data-names BNCI2014001 BNCI2014002 BNCI2014004 Zhou2016 MI1-7 --seeds 1 2 3 4 5 --max-epoch 100 --batch-size 32
```

Run EEGNet and ShallowConvNet:

```bash
python run_baseline_experiments.py --datasets BNCI2014001 BNCI2014002 BNCI2014004 Zhou2016 MI1-7 --seeds 1 2 3 4 5 --device-id 0
```

Run structural ablations:

```bash
python run_batch_experiments.py --experiments fgtm_spatial_transformer temporal_transformer_no_spatial_transformer fgtm_spatial_fgtm fastgate_full --datasets BNCI2014001 BNCI2014002 BNCI2014004 Zhou2016 MI1-7 --seeds 1 2 3 4 5 --device-id 0
```

## Efficiency and Figure Generation

After training, parse logs:

```bash
python tools/extract_loso_log_results.py
python tools/extract_5dataset_runtime.py
```

Measure forward latency and memory:

```bash
python tools/measure_inference_latency.py --device cuda --batch-size 32
```

Estimate MACs/FLOPs and build tables:

```bash
python tools/estimate_model_macs.py
python tools/build_efficiency_table.py
python tools/build_extended_efficiency_tables.py
```

Run statistical tests and plot figures:

```bash
python tools/statistical_test.py
python tools/plot_bspc_figures.py
python tools/plot_structural_ablation_comparison.py
```

Generate the channel-level interpretability figure from trained FastGatedConformer checkpoints:

```bash
python tools/generate_interpretability_figure.py --dataset BNCI2014002 --seed 1 --batch-size 64
```

## Notes

- The primary evaluation protocol is leave-one-subject-out (LOSO).
- Euclidean Alignment is enabled in the data pipeline.
- `MI1-7` denotes Blankertz2007 / BCI Competition IV Data set 1 in the implementation logs.
- `DGMambaConformer` is included only as an exploratory Mamba-style variant and is not the main method.
- Generated checkpoints are written to `runs/`; logs are written to `logs/`.

## Acknowledgements

This project is derived from the DBConformer codebase and uses standard EEG baselines such as EEGNet and ShallowConvNet. Please cite DBConformer, EEGNet, ShallowConvNet, MOABB, and the original dataset papers when using this code.
