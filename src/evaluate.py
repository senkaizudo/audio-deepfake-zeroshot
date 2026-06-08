"""Evaluation metrics and reporting."""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import matplotlib.pyplot as plt


def build_report(scores_dir="results/scores/") -> tuple:
    """Build evaluation report from score files.
    
    Args:
        scores_dir: Directory containing model score CSV files
    
    Returns:
        Tuple of (results_df, pool_eer, pool_auc)
    """
    scores_dir = Path(scores_dir)
    all_results = []
    
    for score_file in sorted(scores_dir.glob("*_scores.csv")):
        try:
            df = pd.read_csv(score_file)
            model_name = score_file.stem.replace("_scores", "")
            labels, scores, positive_label = prepare_labels_scores(df)
            metrics = calculate_metrics(labels, scores)
            all_results.append({
                "model": model_name,
                "positive_label": positive_label,
                "samples": len(df),
                **metrics,
            })
        except Exception as e:
            print(f"Warning: Failed to process {score_file}: {e}")
    
    results_df = pd.DataFrame(all_results)
    
    all_labels = []
    all_scores = []
    for score_file in sorted(scores_dir.glob("*_scores.csv")):
        try:
            df = pd.read_csv(score_file)
            labels, scores, _ = prepare_labels_scores(df)
            all_labels.extend(labels.tolist())
            all_scores.extend(scores.tolist())
        except Exception:
            pass
    
    pooled = calculate_metrics(np.array(all_labels), np.array(all_scores)) if all_labels else {}
    pool_auc = pooled.get("roc_auc", 0.0)
    pool_eer = pooled.get("eer", 0.0)
    
    return results_df, pool_eer, pool_auc


def prepare_labels_scores(df: pd.DataFrame):
    """Return binary labels and scores aligned to the positive score class."""
    if "score" in df.columns:
        score_col = "score"
        score_positive = "spoof"
    elif "spoof_score" in df.columns:
        score_col = "spoof_score"
        score_positive = "spoof"
    elif "bonafide_score" in df.columns:
        score_col = "bonafide_score"
        score_positive = "bonafide"
    else:
        raise ValueError("Expected one of: score, spoof_score, bonafide_score")

    label_col = "true_label" if "true_label" in df.columns else "label"
    if label_col not in df.columns:
        raise ValueError("Expected a label or true_label column")

    raw_labels = df[label_col].astype(str).str.lower()
    scores = df[score_col].astype(float).to_numpy()
    if score_positive == "bonafide":
        labels = raw_labels.apply(_is_bonafide).astype(int).to_numpy()
        positive_label = "bonafide"
    else:
        labels = raw_labels.apply(_is_spoof).astype(int).to_numpy()
        positive_label = "spoof"

    return labels, scores, positive_label


def _is_bonafide(label: str) -> bool:
    return label in {"bonafide", "bona-fide", "bonafide_bonafide", "real", "human"}


def _is_spoof(label: str) -> bool:
    if _is_bonafide(label):
        return False
    if "spoof" in label or "fake" in label:
        return True
    return label in {"1", "true", "attack", "deepfake", "synthetic"}


def calculate_metrics(labels, scores, threshold=None):
    """Calculate threshold-free metrics plus confusion metrics at EER threshold."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if labels.size == 0 or len(np.unique(labels)) < 2:
        return {
            "roc_auc": 0.0,
            "average_precision": 0.0,
            "eer": 0.0,
            "eer_threshold": 0.0,
            "threshold": 0.0,
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "precision": 0.0,
            "recall_tpr": 0.0,
            "specificity_tnr": 0.0,
            "f1": 0.0,
            "fpr": 0.0,
            "fnr": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
        }

    eer, eer_threshold = calculate_eer(labels, scores, return_threshold=True)
    threshold = eer_threshold if threshold is None else threshold
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()

    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "eer": float(eer),
        "eer_threshold": float(eer_threshold),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float((tpr + tnr) / 2.0),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall_tpr": float(recall_score(labels, pred, zero_division=0)),
        "specificity_tnr": float(tnr),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def calculate_eer(labels, scores, return_threshold=False):
    """Calculate Equal Error Rate from an ROC curve."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if labels.size == 0 or len(np.unique(labels)) < 2:
        return (0.0, 0.0) if return_threshold else 0.0

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    threshold = float(thresholds[idx])
    return (eer, threshold) if return_threshold else eer


def print_report(results_df: pd.DataFrame, pool_eer: float, pool_auc: float, 
                 dataset_name: str = "unknown"):
    """Print formatted evaluation report."""
    print("\n" + "="*70)
    print(f"ZERO-SHOT BENCHMARK RESULTS  |  Dataset: {dataset_name}")
    print("="*70)
    
    if len(results_df) > 0:
        print("\nPer-Model Performance:")
        print("-"*70)
        for _, row in results_df.iterrows():
            print(
                f"  {row['model']:20s}  ROC-AUC: {row['roc_auc']:.4f}  "
                f"EER: {row['eer']:.4f}  FPR: {row['fpr']:.4f}  "
                f"FNR: {row['fnr']:.4f}  F1: {row['f1']:.4f}  "
                f"Acc: {row['accuracy']:.4f}  ({int(row['samples'])} samples)"
            )
    
    print("\n" + "-"*70)
    print(f"Pooled Metrics (all models):  ROC-AUC: {pool_auc:.4f}  EER: {pool_eer:.4f}")
    print("="*70 + "\n")


def save_report(results_df: pd.DataFrame, pool_eer: float, pool_auc: float, 
                output_path: str):
    """Save report to CSV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    results_df.to_csv(output_path, index=False)
    print(f"\nReport saved: {output_path}")


def plot_results(scores_dir: str, results_df: pd.DataFrame, pool_eer: float, 
                 output_path: str):
    """Plot and save evaluation results."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if len(results_df) == 0:
        print("No results to plot")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax = axes[0]
    results_df.sort_values("roc_auc").plot(x="model", y="roc_auc", kind="barh", ax=ax, legend=False)
    ax.set_xlabel("ROC-AUC Score")
    ax.set_ylabel("Model")
    ax.set_title("ROC-AUC Performance Comparison")
    ax.set_xlim([0, 1])
    
    ax = axes[1]
    results_df.sort_values("eer").plot(x="model", y="eer", kind="barh", ax=ax, legend=False, color="orange")
    ax.set_xlabel("EER (lower is better)")
    ax.set_ylabel("Model")
    ax.set_title("EER Performance Comparison")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {output_path}")
