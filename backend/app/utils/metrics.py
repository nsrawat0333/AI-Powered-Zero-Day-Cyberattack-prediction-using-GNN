"""
Metrics Utility — Evaluation metrics from the E-GraphSAGE paper.

Table I from paper:
- Detection Rate (Recall) = TP / (TP + FN)
- Precision = TP / (TP + FP)
- F1-Score = 2 * Recall * Precision / (Recall + Precision)
- Accuracy = (TP + TN) / (TP + FP + TN + FN)
- False Alarm Rate (FAR) = FP / (FP + TN)
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


def compute_metrics(y_true, y_pred, labels=None, label_names=None):
    """
    Compute all evaluation metrics from the paper.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Unique label values
        label_names: Human-readable names for labels
        
    Returns:
        dict with all metrics
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    is_binary = len(set(y_true)) <= 2
    avg = 'binary' if is_binary else 'weighted'
    
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()
    
    # Per-class metrics
    if not is_binary:
        metrics["precision_per_class"] = precision_score(
            y_true, y_pred, average=None, zero_division=0
        ).tolist()
        metrics["recall_per_class"] = recall_score(
            y_true, y_pred, average=None, zero_division=0
        ).tolist()
        metrics["f1_per_class"] = f1_score(
            y_true, y_pred, average=None, zero_division=0
        ).tolist()
    
    # False Alarm Rate (FAR) from paper
    if is_binary and cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics["false_alarm_rate"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        metrics["detection_rate"] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    
    # Classification report
    if label_names:
        report = classification_report(y_true, y_pred, target_names=label_names,
                                       output_dict=True, zero_division=0)
        metrics["classification_report"] = report
    
    # Label names for confusion matrix axis
    if label_names:
        metrics["label_names"] = label_names
    
    return metrics


def compute_class_weights(y):
    """
    Compute class weights inversely proportional to class frequency.
    Used for weighted cross-entropy loss to handle imbalanced datasets.
    """
    y = np.array(y)
    classes = np.unique(y)
    total = len(y)
    weights = {}
    for c in classes:
        count = np.sum(y == c)
        weights[int(c)] = total / (len(classes) * count)
    return weights
