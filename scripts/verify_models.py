"""Sanity-check model wrappers: load one sample, run predict(), validate score.

Usage:
    python scripts/verify_models.py --model df_arena
    python scripts/verify_models.py --model nes2net --device cpu
    python scripts/verify_models.py --model all
"""

import argparse
import math
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import soundfile as sf
import torch

from scripts.infer import get_model

MANIFEST = "data/manifests/compspoof.csv"


def verify(model_name, device):
    rows = pd.read_csv(MANIFEST).to_dict("records")
    sample = rows[0]
    audio, sr = sf.read(sample["file_path"], dtype="float32")
    print(f"[{model_name}] sample: {sample['file_path']} "
          f"(label={sample.get('label')}, sr={sr}, n={len(audio)})")

    model = get_model(model_name, device)
    model.load_model()
    model.eval()
    score = model.predict(audio, sr)

    ok = isinstance(score, float) and math.isfinite(score) and 0.0 <= score <= 1.0
    status = "PASS" if ok else "FAIL"
    print(f"[{model_name}] score={score!r}  ->  {status} "
          f"(finite float in [0,1] = {ok})")
    if not ok:
        raise SystemExit(f"{model_name} produced an invalid score: {score!r}")
    return score


def main():
    parser = argparse.ArgumentParser(description="Verify model wrappers")
    parser.add_argument("--model", default="all",
                        choices=["df_arena", "nes2net", "all"])
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; falling back to CPU.")
        device = "cpu"

    models = ["df_arena", "nes2net"] if args.model == "all" else [args.model]
    for m in models:
        verify(m, device)


if __name__ == "__main__":
    main()
