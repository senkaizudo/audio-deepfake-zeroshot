"""Inference script for zero-shot deepfake detection."""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

import torch
import soundfile as sf
from tqdm import tqdm


def get_model(model_name, device):
    """Get model instance by name."""
    if model_name == "df_arena":
        from src.models.df_arena import DFArenaModel
        return DFArenaModel(device=device)
    elif model_name == "nes2net":
        from src.models.nes2net import Nes2NetModel
        return Nes2NetModel(device=device)
    elif model_name == "wavesp":
        from src.models.wavesp import WaveSPNetModel
        return WaveSPNetModel(device=device)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def main():
    parser = argparse.ArgumentParser(description="Run deepfake detection inference")
    parser.add_argument("--model", required=True, choices=["df_arena", "nes2net", "wavesp"],
                        help="Model to run")
    parser.add_argument("--dataset", required=True, help="Dataset name")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="Device to use")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only run on the first N samples (for quick tests)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Number of samples to score per model call when supported")

    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("WARN  CUDA requested but unavailable in this subprocess; falling back to CPU")
        print(f"      torch={torch.__version__} torch_cuda={torch.version.cuda}")
        args.device = "cpu"

    print(f"Loading dataset: {args.dataset}")
    from src.dataset import DatasetRegistry
    registry = DatasetRegistry()
    manifest_rows = registry.load(args.dataset)

    if args.limit is not None:
        manifest_rows = manifest_rows[:args.limit]

    print(f"Initializing {args.model}...")
    model = get_model(args.model, args.device)
    model.load_model()
    model.eval()
    
    scores = []
    batch_size = max(1, args.batch_size)
    print(f"Running inference on {len(manifest_rows)} samples (batch_size={batch_size})...")
    
    for start in tqdm(range(0, len(manifest_rows), batch_size), desc=args.model):
        batch_rows = manifest_rows[start:start + batch_size]
        audio_batch = []
        sr_batch = []
        valid_rows = []

        for row in batch_rows:
            try:
                audio, sr = sf.read(row["file_path"], dtype="float32")
                audio_batch.append(audio)
                sr_batch.append(sr)
                valid_rows.append(row)
            except Exception as e:
                print(f"Error loading {row['file_path']}: {e}")

        if not valid_rows:
            continue

        try:
            batch_scores = model.predict_batch(audio_batch, sr_batch)
        except Exception as e:
            print(f"Error processing batch starting at row {start}: {e}")
            continue

        for row, score in zip(valid_rows, batch_scores):
            scores.append({
                "file_path": row["file_path"],
                "label": row.get("label", "unknown"),
                "score": score
            })
    
    df = pd.DataFrame(scores)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Scores saved to {output_path}")


if __name__ == "__main__":
    main()
