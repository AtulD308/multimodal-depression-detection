"""
Evaluation Metrics — IM-CoT Sentinel
F1, accuracy, MAE, RMSE, confusion matrix, rationale quality.
"""

import json
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logger = logging.getLogger(__name__)


def classification_metrics(y_true: List[int], y_pred: List[int]) -> Dict:
    from sklearn.metrics import (
        f1_score, accuracy_score, precision_score,
        recall_score, confusion_matrix, roc_auc_score
    )
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    return {
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def regression_metrics(y_true: List[float], y_pred: List[float]) -> Dict:
    arr_t = np.array(y_true, dtype=float)
    arr_p = np.array(y_pred, dtype=float)
    mae   = float(np.mean(np.abs(arr_t - arr_p)))
    rmse  = float(np.sqrt(np.mean((arr_t - arr_p) ** 2)))
    r2    = 1 - np.sum((arr_t - arr_p) ** 2) / (np.sum((arr_t - arr_t.mean()) ** 2) + 1e-8)
    return {
        "mae":  round(mae,  4),
        "rmse": round(rmse, 4),
        "r2":   round(float(r2), 4),
    }


def rationale_quality(rationale: str, segment_records: List[Dict]) -> Dict:
    """
    Measure multimodal grounding: fraction of cited tags that are
    actually present in the transcript.
    """
    import re
    cited_tags = re.findall(r"\[[\w:().,']+\]", rationale)
    all_tags   = []
    for rec in segment_records:
        all_tags.extend(rec.get("all_tags", []))
    all_tags_set = set(all_tags)

    if not cited_tags:
        return {"grounding_score": 1.0, "cited_tags": [], "grounded": [], "hallucinated": []}

    grounded     = [t for t in cited_tags if t in all_tags_set]
    hallucinated = [t for t in cited_tags if t not in all_tags_set]
    score        = len(grounded) / len(cited_tags)

    return {
        "grounding_score": round(score, 4),
        "cited_tags":      cited_tags,
        "grounded":        grounded,
        "hallucinated":    hallucinated,
    }


def evaluate_dataset(
    predictions:  List[Dict],
    ground_truth: List[Dict],
    segment_records_list: Optional[List[List[Dict]]] = None,
) -> Dict:
    """
    predictions: list of {diagnosis, phq8_score, rationale}
    ground_truth: list of {phq8_binary, phq8_score}
    """
    y_true_bin  = [int(gt["phq8_binary"]) for gt in ground_truth]
    y_pred_bin  = [1 if p["diagnosis"] == "Depressed" else 0 for p in predictions]
    y_true_reg  = [float(gt["phq8_score"]) for gt in ground_truth]
    y_pred_reg  = [float(p.get("phq8_score", 0)) for p in predictions]

    clf = classification_metrics(y_true_bin, y_pred_bin)
    reg = regression_metrics(y_true_reg, y_pred_reg)

    grounding_scores = []
    if segment_records_list:
        for pred, recs in zip(predictions, segment_records_list):
            q = rationale_quality(pred.get("rationale", ""), recs)
            grounding_scores.append(q["grounding_score"])

    result = {
        "classification": clf,
        "regression":     reg,
        "n_samples":      len(predictions),
    }
    if grounding_scores:
        result["mean_grounding_score"] = round(float(np.mean(grounding_scores)), 4)

    logger.info("Evaluation: F1=%.4f  Acc=%.4f  MAE=%.4f",
                clf["f1"], clf["accuracy"], reg["mae"])
    return result


def print_report(metrics: Dict):
    print("\n" + "═" * 50)
    print("  IM-CoT SENTINEL — Evaluation Report")
    print("═" * 50)
    clf = metrics["classification"]
    reg = metrics["regression"]
    print(f"  Samples   : {metrics['n_samples']}")
    print(f"  F1 Score  : {clf['f1']:.4f}")
    print(f"  Accuracy  : {clf['accuracy']:.4f}")
    print(f"  Precision : {clf['precision']:.4f}")
    print(f"  Recall    : {clf['recall']:.4f}")
    print(f"  MAE       : {reg['mae']:.4f} PHQ-8 points")
    print(f"  RMSE      : {reg['rmse']:.4f}")
    print(f"  R²        : {reg['r2']:.4f}")
    if "mean_grounding_score" in metrics:
        print(f"  Grounding : {metrics['mean_grounding_score']:.4f}")
    cm = clf["confusion_matrix"]
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"    FN={cm[1][0]}  TP={cm[1][1]}")
    print("═" * 50 + "\n")
