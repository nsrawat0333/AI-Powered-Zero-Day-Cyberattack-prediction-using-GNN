"""
Prediction Route — /api/predict

Runs edge classification on graph data using trained E-GraphSAGE model.
Returns predictions, attack counts, and evaluation metrics.
"""

import torch
import torch.nn.functional as F
import numpy as np
from fastapi import APIRouter, Request
from pydantic import BaseModel
from typing import Optional

from app.utils.metrics import compute_metrics

router = APIRouter()


class PredictRequest(BaseModel):
    dataset: str = "nf-bot-iot"
    sample_size: int = 1000


@router.post("/predict")
async def predict(req: PredictRequest, request: Request):
    """Run prediction on the loaded graph data."""
    
    app = request.app
    model = app.state.models.get(req.dataset)
    data = app.state.graphs.get(req.dataset)
    metadata = app.state.metadata.get(req.dataset)
    
    if model is None or data is None:
        return {"error": f"Model for '{req.dataset}' not trained. Call /api/train-model first."}
    
    model.eval()
    with torch.no_grad():
        logits = model(data)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)
    
    # Get sample predictions
    num_edges = data.edge_index.size(1)
    sample_size = min(req.sample_size, num_edges)
    sample_indices = np.random.choice(num_edges, sample_size, replace=False)
    
    # Build predictions list
    if model.num_classes == 2:
        label_names = ["Benign", "Attack"]
    else:
        label_names = metadata.get("label_names") or metadata.get("attack_type_names")
    predictions = []
    for idx in sample_indices:
        idx = int(idx)
        src = data.edge_index[0, idx].item()
        dst = data.edge_index[1, idx].item()
        pred_class = preds[idx].item()
        prob = probs[idx].max().item()
        true_label = data.y[idx].item() if data.y is not None else None
        
        src_label = metadata["node_labels"].get(src, str(src))
        dst_label = metadata["node_labels"].get(dst, str(dst))
        
        pred_entry = {
            "edge_idx": idx,
            "source": src_label,
            "target": dst_label,
            "predicted_class": pred_class,
            "predicted_label": label_names[pred_class] if label_names and pred_class < len(label_names) else str(pred_class),
            "probability": round(prob, 4),
            "is_attack": pred_class > 0 if label_names else bool(pred_class),
        }
        
        if true_label is not None:
            pred_entry["true_class"] = true_label
            pred_entry["true_label"] = label_names[true_label] if label_names and true_label < len(label_names) else str(true_label)
            pred_entry["correct"] = pred_class == true_label
        
        predictions.append(pred_entry)
    
    # Overall stats
    all_preds = preds.numpy()
    all_true = data.y.numpy() if data.y is not None else None
    
    attack_count = int((all_preds > 0).sum()) if label_names else int(all_preds.sum())
    benign_count = int(len(all_preds) - attack_count)
    
    # Per-class counts
    class_distribution = {}
    for cls in range(len(label_names)) if label_names else range(int(all_preds.max()) + 1):
        name = label_names[cls] if label_names and cls < len(label_names) else str(cls)
        class_distribution[name] = int((all_preds == cls).sum())
    
    # Metrics
    metrics = None
    if all_true is not None:
        metrics = compute_metrics(all_true, all_preds, label_names=label_names)
    
    return {
        "dataset": req.dataset,
        "total_edges": num_edges,
        "sample_size": sample_size,
        "attack_count": attack_count,
        "benign_count": benign_count,
        "class_distribution": class_distribution,
        "predictions": predictions,
        "metrics": metrics,
    }
