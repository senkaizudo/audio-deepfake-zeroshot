# Setup And Operations Guide

This document explains how the audio deepfake zero-shot benchmark is organized, how to install it, how to add datasets, how to run inference/evaluation from the terminal, and how to package the setup for installation under an admin account on a shared server.

## 1. Project Purpose

The project evaluates audio deepfake detectors in a zero-shot setting: a model is used as-is on a dataset that was not necessarily part of its training setup. The current working demo scores CompSpoof-style audio manifests with DF-Arena and Nes2Net, then builds a report with ROC-AUC, average precision, EER, FPR, FNR, precision, recall, specificity, F1, accuracy, and confusion counts.

All project scores follow this convention:

```text
higher score = more likely spoof/fake
```

The evaluation code treats `spoof` / `fake` labels as the positive class and bonafide/real labels as the negative class.

## 2. Repository Layout

```text
.
├── zero_shot_benchmark.ipynb       # Main notebook demo and interactive workflow
├── README.md                       # Short project overview and quick start
├── requirements.txt                # Core Python dependencies
├── .env.example                    # Example local secret file; copy to .env
├── configs/
│   ├── constants.py                # Secret/env helpers, project constants
│   ├── eval_config.yaml            # Human-readable model/eval configuration notes
│   └── datasets/
│       ├── compspoof.yaml          # Registered CompSpoof dataset config
│       └── template.yaml           # Dataset config examples
├── data/
│   └── manifests/
│       └── compspoof.csv           # Lightweight CSV manifest: file_path,label
├── src/
│   ├── audio.py                    # Audio loading/resampling helpers
│   ├── dataset.py                  # DatasetRegistry and dataset loading logic
│   ├── evaluate.py                 # Canonical report metrics and plotting
│   └── models/
│       ├── base.py                 # BaseModel interface, including predict_batch
│       ├── df_arena.py             # DF-Arena wrapper
│       ├── nes2net.py              # Nes2Net wrapper
│       └── wavesp.py               # WaveSP-Net wrapper
├── scripts/
│   ├── infer.py                    # Terminal inference for a model/dataset
│   ├── evaluate.py                 # Terminal report wrapper around src.evaluate
│   ├── verify_models.py            # Quick model wrapper smoke test
│   └── package_release.py          # Build a clean zip for sharing/admin install
└── results/
    ├── scores/                     # Model score CSV files
    ├── plots/                      # Evaluation plots
    └── zero_shot_report.csv        # Expanded metrics table
```

## 3. Intentionally Local Or Ignored Files

These files/directories are useful locally but should not be committed to GitHub or copied into a lightweight source release by default:

```text
.env                         # private tokens
.venv_audio/                 # local Python environment
data/raw/                    # raw audio dataset files
data/processed/              # generated audio/preprocessing artifacts
checkpoints/                 # large model weights
models/nes2net/              # cloned upstream repo
models/wavesp/               # cloned upstream repo
logs/                        # local logs
__pycache__/                 # Python caches
*.pt, *.pth, *.ckpt          # model weights
*.wav, *.flac, *.mp3         # audio payloads
```

For a shared server, the best pattern is:

1. Put source code in a shared admin-owned location.
2. Put large datasets/checkpoints in admin-managed storage.
3. Let users create their own `.env` or environment variables if gated downloads are required.
4. Keep writable outputs in user-owned paths or a controlled shared results directory.

## 4. Environment Setup

Create and activate a virtual environment:

```bash
cd /path/to/audio_deepfake_zeroshot
python -m venv .venv_audio
source .venv_audio/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

WaveSP-Net needs extra CUDA-sensitive packages. Install only if you plan to run WaveSP-Net:

```bash
pip install causal-conv1d mamba-ssm pytorch_wavelets PyWavelets
```

If a Hugging Face token is needed:

```bash
cp .env.example .env
# edit .env and set HF_TOKEN=hf_...
```

The token is read by `configs.constants.get_hf_token()` from either environment variables or `.env`.

## 5. Third-Party Model Setup

DF-Arena is loaded through Hugging Face `transformers.pipeline`:

```text
Speech-Arena-2025/DF_Arena_1B_V_1
```

Nes2Net expects upstream source code and a checkpoint:

```bash
git clone https://github.com/Liu-Tianchi/Nes2Net models/nes2net
mkdir -p checkpoints/nes2net
# place WavLM_Nes2Net_X.pt at checkpoints/nes2net/WavLM_Nes2Net_X.pt
```

WaveSP-Net expects upstream source code and either a local checkpoint or gated Hugging Face access:

```bash
git clone https://github.com/xxuan-acoustics/WaveSP-Net models/wavesp
mkdir -p checkpoints/wavesp
# optional local path: checkpoints/wavesp/WaveSP-Net.pt
```

WaveSP-Net Hugging Face page:

```text
https://huggingface.co/xxuan-speech/WaveSP-Net
```

## 6. Dataset Registration

Datasets are registered through YAML files in `configs/datasets/`. The `DatasetRegistry` loads every YAML file except `template.yaml`.

Each dataset config has this general shape:

```yaml
name: my_dataset
type: manifest
display_name: "My Dataset"
manifest_path: data/manifests/my_dataset.csv
target_sr: 16000
target_len_s: 4.0
```

The three supported dataset types are manifest, local directory, and Hugging Face.

### 6.1 Manifest Dataset

Use this when you already have a CSV file.

Manifest format:

```csv
file_path,label
/path/or/relative/audio_001.wav,spoof
/path/or/relative/audio_002.wav,bonafide
```

Example config:

```yaml
name: my_manifest_dataset
type: manifest
display_name: "My Manifest Dataset"
manifest_path: data/manifests/my_manifest_dataset.csv
target_sr: 16000
target_len_s: 4.0
```

Run it with:

```bash
python scripts/infer.py \
  --model df_arena \
  --dataset my_manifest_dataset \
  --device cuda \
  --output results/scores/df_arena_my_manifest_dataset_scores.csv
```

### 6.2 Local Directory Dataset

Use this when labels can be inferred from parent folders. The loader scans for `.wav`, `.mp3`, and `.flac` files and uses the immediate parent folder as the label.

Example structure:

```text
data/raw/my_local_dataset/
├── bonafide/
│   ├── a.wav
│   └── b.wav
└── spoof/
    ├── c.wav
    └── d.wav
```

Example config:

```yaml
name: my_local_dataset
type: local
display_name: "My Local Dataset"
local_dir: data/raw/my_local_dataset
target_sr: 16000
target_len_s: 4.0
```

The first load writes `data/manifests/my_local_dataset.csv` automatically.

### 6.3 Hugging Face Dataset

Use this when a dataset can be loaded via the `datasets` library.

Example config:

```yaml
name: my_hf_dataset
type: hf
display_name: "My HF Dataset"
hf_repo: org/repo-name
hf_split: test
local_dir: data/raw/my_hf_dataset
label_map:
  label_key: label
target_sr: 16000
target_len_s: 4.0
```

The loader expects an audio/path field and a label field. If the Hugging Face dataset schema is unusual, inspect its columns first and adjust `src/dataset.py` or create a manifest manually.

## 7. Running Inference From Terminal

General form:

```bash
python scripts/infer.py \
  --model MODEL_NAME \
  --dataset DATASET_NAME \
  --device cuda \
  --output results/scores/MODEL_DATASET_scores.csv \
  --batch-size 1
```

Supported model names:

```text
df_arena
nes2net
wavesp
```

Quick smoke test on a few samples:

```bash
python scripts/infer.py \
  --model df_arena \
  --dataset compspoof \
  --device cuda \
  --limit 10 \
  --batch-size 1 \
  --output results/scores/df_arena_smoke_scores.csv
```

Full current demo commands:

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

CPU fallback:

```bash
python scripts/infer.py \
  --model df_arena \
  --dataset compspoof \
  --device cpu \
  --output results/scores/df_arena_cpu_scores.csv
```

## 8. Batched Inference

The CLI now accepts:

```bash
--batch-size N
```

The model interface is:

```python
model.predict_batch(audio_batch, sr_batch)
```

Current behavior:

| Model | Batch API | True model-level batching? | Notes |
| --- | --- | --- | --- |
| DF-Arena | Yes | Fallback loop | `predict_batch` works, but calls `predict` per item unless the wrapper is later extended to use a confirmed upstream batch API. |
| Nes2Net | Yes | Yes | Audio is padded/truncated to 4 seconds, concatenated into a tensor batch, and scored in one forward pass. |
| WaveSP-Net | Yes | Fallback loop | Compatible API, but no confirmed true batching yet. |

Recommended starting points:

```bash
# DF-Arena: start with 1 unless you verify upstream list batching.
--batch-size 1

# Nes2Net: try 4, 8, 16 depending on GPU memory.
--batch-size 8
```

If you hit CUDA out-of-memory, lower `--batch-size`.

## 9. Running Evaluation From Terminal

After score CSVs exist in `results/scores/`:

```bash
python scripts/evaluate.py \
  --scores-dir results/scores \
  --output results/zero_shot_report.csv \
  --dataset-name CompSpoof
```

This calls `src.evaluate.build_report()` and writes a CSV with:

```text
model, positive_label, samples, roc_auc, average_precision, eer,
eer_threshold, threshold, accuracy, balanced_accuracy, precision,
recall_tpr, specificity_tnr, f1, fpr, fnr, tp, fp, tn, fn
```

A plot can be created from the notebook or directly in Python:

```bash
python - <<'EOF_PLOT'
from src.evaluate import build_report, plot_results
results_df, pool_eer, pool_auc = build_report('results/scores')
plot_results('results/scores', results_df, pool_eer, 'results/plots/zero_shot.png')
EOF_PLOT
```

## 10. Smoke Testing Models

Use:

```bash
python scripts/verify_models.py --model df_arena --device cuda
python scripts/verify_models.py --model nes2net --device cuda
python scripts/verify_models.py --model all --device cuda
```

This loads the first manifest sample and checks that each model returns a finite score in `[0, 1]`.

## 11. Packaging A Clean Zip

For GitHub or admin-account distribution, create a lightweight source package:

```bash
python scripts/package_release.py
```

Default output:

```text
dist/audio_deepfake_zeroshot_source.zip
```

The default package excludes secrets, virtual environments, raw audio, processed data, checkpoints, caches, and upstream cloned repos.

To include current lightweight results:

```bash
python scripts/package_release.py --include-results
```

To include the full local payload for an internal server package, including data/checkpoints/model clones, use this only if you understand the size and licensing implications:

```bash
python scripts/package_release.py \
  --include-results \
  --include-data \
  --include-checkpoints \
  --include-model-repos \
  --output dist/audio_deepfake_zeroshot_full_internal.zip
```

Do not include `.env` in any zip. The script always excludes `.env`.

## 12. Suggested Admin Server Deployment

As an admin user:

```bash
cd /opt
unzip audio_deepfake_zeroshot_source.zip
cd audio_deepfake_zeroshot
python -m venv .venv_audio
source .venv_audio/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Set shared read permissions:

```bash
chmod -R a+rX /opt/audio_deepfake_zeroshot
```

If users should write results, either create a shared writable results directory or instruct each user to copy the project to their own workspace.

Example shared-output pattern:

```bash
mkdir -p /shared/audio_deepfake_results
chmod -R 1777 /shared/audio_deepfake_results
```

Then users can run:

```bash
cd /opt/audio_deepfake_zeroshot
source .venv_audio/bin/activate
python scripts/infer.py \
  --model df_arena \
  --dataset compspoof \
  --device cuda \
  --output /shared/audio_deepfake_results/df_arena_scores_$USER.csv
```

## 13. Common Issues

### CUDA out of memory

Lower `--batch-size`, switch to CPU for quick testing, or run fewer models concurrently.

### GitHub push protection blocks a push

A token or secret is still present in committed history. Clear notebook outputs, remove the secret, amend/rewrite the commit, and push again. Never bypass push protection for a real token.

### Dataset loads but produces zero rows

Check the dataset YAML and manifest format. The loader needs `file_path` and `label`. For Hugging Face datasets, inspect available columns and make a manual manifest if needed.

### Scores look inverted

This repo expects higher scores to mean more fake. If a new model outputs higher = more real, flip it in the model wrapper before writing CSV scores.
