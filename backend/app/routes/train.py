"""
Training Route — /api/train-model

Trains the E-GraphSAGE model on a selected dataset.
Training follows the paper's methodology:
- Cross-entropy loss with class weights (for imbalance)
- Adam optimizer, lr=0.001
- 2 E-GraphSAGE layers, 128 hidden units
"""

import torch
import torch.nn.functional as F
import numpy as np
import time
import asyncio
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
import json

from app.config import MODEL_CONFIG, MODEL_DIR
from app.models.egraphsage import EGraphSAGE
from app.preprocessing.dataset_loader import load_dataset, DATASET_COLUMNS
from app.preprocessing.graph_builder import build_graph_from_flows, create_train_test_split
from app.utils.metrics import compute_metrics, compute_class_weights

router = APIRouter()


class TrainRequest(BaseModel):
    dataset: str = "nf-bot-iot"
    classification: str = "binary"  # "binary" or "multi"
    epochs: int = 50
    max_samples: int = 50000
    learning_rate: float = 0.001
    hidden_dim: int = 128


@router.post("/train-model")
async def train_model(req: TrainRequest, request: Request):
    """Train the E-GraphSAGE model on selected dataset."""
    
    app = request.app
    dataset_name = req.dataset
    
    # Update training status
    app.state.training_status[dataset_name] = {
        "status": "loading",
        "progress": 0,
        "message": "Loading dataset..."
    }
    
    try:
        # Load dataset
        df, columns = load_dataset(dataset_name, max_samples=req.max_samples)
        
        app.state.training_status[dataset_name]["message"] = "Building graph..."
        app.state.training_status[dataset_name]["progress"] = 10
        
        # Determine label column based on classification type
        label_col = columns["label"]
        attack_type_col = columns.get("attack_type")
        
        if req.classification == "multi" and attack_type_col:
            label_col = attack_type_col
        
        # Build graph
        data, metadata = build_graph_from_flows(
            df,
            src_ip_col=columns["src_ip"],
            src_port_col=columns["src_port"],
            dst_ip_col=columns["dst_ip"],
            dst_port_col=columns["dst_port"],
            label_col=label_col,
            attack_type_col=attack_type_col if req.classification == "binary" else None,
            max_flows=req.max_samples,
        )
        
        # Train/test split
        data = create_train_test_split(data, test_ratio=0.2)
        
        # Number of classes
        num_classes = len(torch.unique(data.y))
        
        # Class weights for imbalanced data
        class_weights = compute_class_weights(data.y[data.train_mask].numpy())
        weight_tensor = torch.zeros(num_classes)
        for cls, w in class_weights.items():
            if cls < num_classes:
                weight_tensor[cls] = w
        
        app.state.training_status[dataset_name]["message"] = "Initializing model..."
        app.state.training_status[dataset_name]["progress"] = 20
        
        # Initialize model (paper architecture)
        model = EGraphSAGE(
            node_feat_dim=data.x.size(1),
            edge_feat_dim=data.edge_attr.size(1),
            hidden_dim=req.hidden_dim,
            num_classes=num_classes,
            dropout=MODEL_CONFIG["dropout"],
        )
        
        optimizer = torch.optim.Adam(model.parameters(), lr=req.learning_rate)
        criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor)
        
        # Training loop
        app.state.training_status[dataset_name]["status"] = "training"
        training_history = []
        
        model.train()
        for epoch in range(req.epochs):
            optimizer.zero_grad()
            
            # Forward pass
            logits = model(data)
            
            # Loss only on training edges
            loss = criterion(logits[data.train_mask], data.y[data.train_mask])
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Compute training accuracy
            preds = logits[data.train_mask].argmax(dim=-1)
            train_acc = (preds == data.y[data.train_mask]).float().mean().item()
            
            # Test accuracy
            model.eval()
            with torch.no_grad():
                test_logits = model(data)
                test_preds = test_logits[data.test_mask].argmax(dim=-1)
                test_acc = (test_preds == data.y[data.test_mask]).float().mean().item()
            model.train()
            
            progress = 20 + int(70 * (epoch + 1) / req.epochs)
            
            epoch_data = {
                "epoch": epoch + 1,
                "loss": round(loss.item(), 4),
                "train_accuracy": round(train_acc, 4),
                "test_accuracy": round(test_acc, 4),
            }
            training_history.append(epoch_data)
            
            app.state.training_status[dataset_name].update({
                "progress": progress,
                "message": f"Epoch {epoch+1}/{req.epochs} — Loss: {loss.item():.4f}, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}",
                "current_epoch": epoch_data,
                "history": training_history,
            })
        
        # Final evaluation
        model.eval()
        with torch.no_grad():
            final_logits = model(data)
            final_preds = final_logits[data.test_mask].argmax(dim=-1).numpy()
            final_true = data.y[data.test_mask].numpy()
        
        if req.classification == "binary":
            label_names = ["Benign", "Attack"]
        else:
            label_names = metadata.get("label_names") or metadata.get("attack_type_names")
            
        final_metrics = compute_metrics(final_true, final_preds, label_names=label_names)
        
        # Save model
        model_path = MODEL_DIR / f"egraphsage_{dataset_name}.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": {
                "node_feat_dim": data.x.size(1),
                "edge_feat_dim": data.edge_attr.size(1),
                "hidden_dim": req.hidden_dim,
                "num_classes": num_classes,
            },
            "metrics": final_metrics,
            "metadata": {k: v for k, v in metadata.items() if k != "scaler"},
        }, model_path)
        
        # Store in app state
        app.state.models[dataset_name] = model
        app.state.graphs[dataset_name] = data
        app.state.metadata[dataset_name] = metadata
        app.state.metrics[dataset_name] = final_metrics
        
        app.state.training_status[dataset_name] = {
            "status": "completed",
            "progress": 100,
            "message": "Training complete!",
            "history": training_history,
        }
        
        return {
            "status": "completed",
            "dataset": dataset_name,
            "epochs": req.epochs,
            "metrics": final_metrics,
            "training_history": training_history,
            "graph_info": {
                "num_nodes": metadata["num_nodes"],
                "num_edges": metadata["num_edges"],
                "num_features": metadata["num_features"],
            }
        }
        
    except Exception as e:
        app.state.training_status[dataset_name] = {
            "status": "error",
            "progress": 0,
            "message": str(e),
        }
        return {"status": "error", "message": str(e)}


@router.get("/training-status/{dataset}")
async def get_training_status(dataset: str, request: Request):
    """Get current training status for a dataset."""
    status = request.app.state.training_status.get(dataset, {
        "status": "not_started",
        "progress": 0,
        "message": "Training has not been started"
    })
    return status


@router.get("/metrics/{dataset}")
async def get_metrics(dataset: str, request: Request):
    """Get evaluation metrics for a trained model."""
    metrics = request.app.state.metrics.get(dataset)
    if not metrics:
        return {"error": "No metrics available. Train the model first."}
    return metrics
