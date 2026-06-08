# Audio Deepfake Zero-Shot Benchmark

A small zero-shot benchmark for audio deepfake detection on CompSpoof-style manifests.
The working demo currently evaluates DF-Arena and Nes2Net, then builds an expanded report with ROC-AUC, average precision, EER, FPR, FNR, precision, recall, specificity, F1, accuracy, and confusion counts.

## What Is Included

- `zero_shot_benchmark.ipynb` - main end-to-end notebook/demo.
- `src/` - reusable dataset loading, model wrappers, audio helpers, and report metrics.
- `scripts/infer.py` - command-line inference entry point for `df_arena`, `nes2net`, and `wavesp`.
- `configs/` - dataset and evaluation configuration.
- `data/manifests/compspoof.csv` - manifest used by the demo; audio files are not committed.
- `results/` - lightweight example score/report outputs from the current demo run.

## Not Committed

The following are intentionally ignored because they are large, generated, private, or third-party artifacts:

- `.env` and Hugging Face tokens.
- `.venv*` virtual environments.
- `data/raw/` and `data/processed/` audio data.
- `checkpoints/` model weights.
- `models/nes2net/` and `models/wavesp/` cloned upstream repositories.
- Python caches, notebook checkpoints, logs, and local IDE files.

## Detailed Operations Guide

For full setup notes, dataset onboarding, batching behavior, terminal commands, folder utility, and admin-server packaging, see:

```text
docs/SETUP_AND_OPERATIONS.md
```

## Setup

```bash
python -m venv .venv_audio
source .venv_audio/bin/activate
pip install -r requirements.txt
```

WaveSP-Net has extra CUDA-sensitive dependencies. Install them only if you plan to run WaveSP-Net:

```bash
pip install causal-conv1d mamba-ssm pytorch_wavelets PyWavelets
```

For gated Hugging Face downloads, create a local `.env`:

```bash
cp .env.example .env
# edit .env and set HF_TOKEN=hf_...
```

## Third-Party Model Code

Nes2Net and WaveSP-Net are used as local upstream clones and are not vendored into this repository.
Clone them when you need to run those models:

```bash
git clone https://github.com/Liu-Tianchi/Nes2Net models/nes2net
git clone https://github.com/xxuan-acoustics/WaveSP-Net models/wavesp
```

The Nes2Net wrapper expects a checkpoint at:

```text
checkpoints/nes2net/WavLM_Nes2Net_X.pt
```

WaveSP-Net expects either a local checkpoint at:

```text
checkpoints/wavesp/WaveSP-Net.pt
```

or access to the gated Hugging Face model:

```text
https://huggingface.co/xxuan-speech/WaveSP-Net
```

## Run The Demo

Open and run:

```text
zero_shot_benchmark.ipynb
```

The current reusable report cell is:

```python
from src.evaluate import build_report, print_report, save_report, plot_results

results_df, pool_eer, pool_auc = build_report("results/scores/")
print_report(results_df, pool_eer, pool_auc, dataset_name=DATASET_NAME)
save_report(results_df, pool_eer, pool_auc, "results/zero_shot_report.csv")
plot_results("results/scores/", results_df, pool_eer, "results/plots/zero_shot.png")
```

## Command-Line Inference

After data, model code, and checkpoints are available:

```bash
python scripts/infer.py \
  --model df_arena \
  --dataset compspoof \
  --device cuda \
  --batch-size 1 \
  --output results/scores/df_arena_scores.csv

python scripts/infer.py \
  --model nes2net \
  --dataset compspoof \
  --device cuda \
  --batch-size 8 \
  --output results/scores/nes2net_scores.csv
```

Nes2Net supports true tensor batching through `--batch-size`; DF-Arena and WaveSP-Net currently use the compatible fallback loop.

Build the report from terminal:

```bash
python scripts/evaluate.py \
  --scores-dir results/scores \
  --output results/zero_shot_report.csv \
  --dataset-name CompSpoof
```

Package a clean source zip for admin/server deployment:

```bash
python scripts/package_release.py --include-results
```

## Current Demo Results

Using `spoof` as the positive class:

| Model | ROC-AUC | EER | FPR | FNR | F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DF-Arena | 0.8347 | 0.2525 | 0.2550 | 0.2500 | 0.7812 | 0.7480 |
| Nes2Net | 0.7368 | 0.3158 | 0.3150 | 0.3167 | 0.7218 | 0.6840 |

The generated report is saved at `results/zero_shot_report.csv`.
