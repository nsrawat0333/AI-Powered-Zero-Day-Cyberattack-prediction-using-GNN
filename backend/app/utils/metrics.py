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

    if labels is None:
        if label_names:
            labels = list(range(len(label_names)))
        elif is_binary:
            labels = [0, 1]
    
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
    }
    
                      
    cm = confusion_matrix(y_true, y_pred, labels=labels) if labels is not None else confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()
    
                       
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
    
                                       
    if is_binary and cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics["false_alarm_rate"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        metrics["detection_rate"] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    
                           
    if label_names:
        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        )
        metrics["classification_report"] = report
    
                                           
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


def compute_balanced_class_weights(y, attack_weight_floor=1.0, max_weight_ratio=10.0):
    """
    Compute balanced class weights that handle both attack-dominant and
    benign-dominant datasets correctly.

    Unlike compute_class_weights, this function:
    1. Caps the maximum weight ratio to avoid extreme over-boosting
    2. Ensures the attack class (1) weight never drops below attack_weight_floor
    3. Normalizes weights so the minimum is 1.0

    Args:
        y: Array of binary labels (0=Benign, 1=Attack)
        attack_weight_floor: Minimum weight for attack class (default: 1.0)
        max_weight_ratio: Maximum ratio between any two class weights (default: 10.0)

    Returns:
        dict mapping class_id -> weight
    """
    y = np.array(y)
    classes = np.unique(y)
    total = len(y)
    n_classes = len(classes)

    raw_weights = {}
    for c in classes:
        count = max(np.sum(y == c), 1)
        raw_weights[int(c)] = total / (n_classes * count)

                                        
    min_w = max(min(raw_weights.values()), 1e-12)
    for c in raw_weights:
        raw_weights[c] = raw_weights[c] / min_w

                       
    for c in raw_weights:
        raw_weights[c] = min(raw_weights[c], max_weight_ratio)

                                     
    if 1 in raw_weights:
        raw_weights[1] = max(raw_weights[1], attack_weight_floor)

    return raw_weights


def compute_far(y_true, y_pred):
    """Compute False Alarm Rate = FP / (FP + TN)."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        return float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return 0.0
