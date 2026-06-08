"""CLI wrapper around the shared zero-shot evaluation report."""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import build_report, print_report, save_report


def main(scores_dir: str, output_path: str, dataset_name: str):
    results_df, pool_eer, pool_auc = build_report(scores_dir)
    print_report(results_df, pool_eer, pool_auc, dataset_name=dataset_name)
    save_report(results_df, pool_eer, pool_auc, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate zero-shot deepfake detection scores")
    parser.add_argument("--scores-dir", default="results/scores/", help="Directory containing *_scores.csv files")
    parser.add_argument("--output", default="results/zero_shot_report.csv", help="Output report CSV path")
    parser.add_argument("--dataset-name", default="CompSpoof", help="Name printed in the report header")
    args = parser.parse_args()
    main(args.scores_dir, args.output, args.dataset_name)
