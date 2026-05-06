"""
Explain Route — /api/explain

Uses the E-Explainer module to explain E-GraphSAGE predictions.
Returns feature importance, node importance, edge importance, and attack paths.

Includes demo mode when model hasn't been trained yet.
"""

import torch
import numpy as np
import random
from fastapi import APIRouter, Request
from pydantic import BaseModel
from typing import Optional

from app.explainability.service import enrich_explanation_payload
from app.models.e_explainer import EExplainer, explain_edge_with_gnnexplainer
from app.config import DATASETS
from app.preprocessing.dataset_loader import load_dataset

router = APIRouter()


class ExplainRequest(BaseModel):
    dataset: str = "nf-bot-iot"
    edge_idx: int = 0
    top_k: int = 10
    epochs: int = 100
    method: str = "custom"                         


def _generate_demo_explanation(dataset_name, edge_idx, top_k=8):
    """
    Generate a realistic mock explanation when the model hasn't been trained.
    Uses actual dataset column names for feature importance.
    """
    random.seed(edge_idx)
    np.random.seed(edge_idx % 2**31)
    
    try:
        df, columns = load_dataset(dataset_name, max_samples=2000)
        
                                                                      
        non_feature = {columns["src_ip"], columns["src_port"],
                       columns["dst_ip"], columns["dst_port"],
                       columns["label"]}
        if columns.get("attack_type"):
            non_feature.add(columns["attack_type"])
        
        feature_cols = [c for c in df.columns if c not in non_feature
                        and df[c].dtype in ['int64', 'float64', 'int32', 'float32']]
        
                                 
        src_ips = df[columns["src_ip"]].unique()[:20]
        dst_ips = df[columns["dst_ip"]].unique()[:20]
        
    except Exception:
        feature_cols = ["duration", "total_packets", "total_bytes", "packet_rate",
                        "byte_rate", "mean_pkt_size", "std_pkt_size", "tcp_flags"]
        src_ips = [f"192.168.1.{i}" for i in range(1, 11)]
        dst_ips = [f"10.0.0.{i}" for i in range(1, 11)]
    
                                                     
    importances = sorted(np.random.dirichlet(np.ones(len(feature_cols[:top_k]))), reverse=True)
    feature_importance = [
        {
            "feature_idx": i,
            "name": feature_cols[i] if i < len(feature_cols) else f"Feature_{i}",
            "importance": round(float(imp), 4)
        }
        for i, imp in enumerate(importances)
    ]
    
                              
    all_ips = list(src_ips) + list(dst_ips)
    important_nodes = []
    for i in range(min(4, len(all_ips))):
        important_nodes.append({
            "node_id": i,
            "label": str(all_ips[i]),
            "importance": round(float(np.random.uniform(0.4, 1.0)), 3)
        })
    important_nodes.sort(key=lambda x: x["importance"], reverse=True)
    
                          
    attack_path = []
    for i in range(min(top_k, 6)):
        s = random.choice(list(src_ips))
        d = random.choice(list(dst_ips))
        attack_path.append({
            "source": i * 2,
            "target": i * 2 + 1,
            "source_label": str(s),
            "target_label": str(d),
            "importance": round(float(np.random.uniform(0.3, 1.0)), 3),
            "edge_idx": edge_idx + i,
        })
    attack_path.sort(key=lambda x: x["importance"], reverse=True)
    
                              
    important_edges = []
    for i, ap in enumerate(attack_path):
        important_edges.append({
            "edge_idx": ap["edge_idx"],
            "source_node": ap["source"],
            "target_node": ap["target"],
            "source_label": ap["source_label"],
            "target_label": ap["target_label"],
            "importance": ap["importance"],
        })
    
                               
    predicted_class = 1          
    attack_types = DATASETS.get(dataset_name, {}).get("attack_types", ["DDoS", "DoS", "Recon"])
    attack_types_no_benign = [a for a in attack_types if a.lower() not in ('benign', 'normal')]
    predicted_name = random.choice(attack_types_no_benign) if attack_types_no_benign else "Attack"
    
    return {
        "edge_idx": edge_idx,
        "predicted_class": predicted_class,
        "predicted_class_name": predicted_name,
        "original_probability": round(float(np.random.uniform(0.75, 0.98)), 4),
        "true_class": 1,
        "true_class_name": predicted_name,
        "important_edges": important_edges,
        "important_nodes": important_nodes,
        "feature_importance": feature_importance,
        "attack_path": attack_path,
        "demo_mode": True,
        "demo_note": "This is a demo explanation. Train the model first for real XAI results."
    }


@router.post("/explain")
async def explain_prediction(req: ExplainRequest, request: Request):
    """
    Explain a specific edge prediction using E-Explainer.
    Falls back to demo mode if model isn't trained.
    """
    app = request.app
    model = app.state.models.get(req.dataset)
    data = app.state.graphs.get(req.dataset)
    metadata = app.state.metadata.get(req.dataset) or {}
    
                                                   
    if model is None or data is None:
        return _generate_demo_explanation(req.dataset, req.edge_idx, req.top_k)
    
                         
    num_edges = data.edge_index.size(1)
    if req.edge_idx < 0 or req.edge_idx >= num_edges:
        return {"error": f"Invalid edge_idx. Must be 0-{num_edges-1}"}
    
    try:
        if req.method == "gnnexplainer":
            explanation = explain_edge_with_gnnexplainer(
                model=model,
                data=data,
                edge_idx=req.edge_idx,
                epochs=req.epochs,
                top_k_edges=req.top_k,
                top_k_features=req.top_k,
            )
        else:
                                
            explainer = EExplainer(
                model=model,
                epochs=req.epochs,
                top_k_edges=req.top_k,
                top_k_features=req.top_k,
            )
            explanation = explainer.explain_edge(data, req.edge_idx)
            explanation["method"] = "custom"

        return enrich_explanation_payload(
            explanation=explanation,
            metadata=metadata,
            model=model,
            data=data,
            edge_idx=req.edge_idx,
        )
    
    except Exception as e:
        if req.method == "gnnexplainer":
                                                                                                 
            try:
                explainer = EExplainer(
                    model=model,
                    epochs=req.epochs,
                    top_k_edges=req.top_k,
                    top_k_features=req.top_k,
                )
                explanation = explainer.explain_edge(data, req.edge_idx)
                explanation["method"] = "custom_fallback"
                explanation["fallback_note"] = f"GNNExplainer failed: {str(e)}"

                return enrich_explanation_payload(
                    explanation=explanation,
                    metadata=metadata,
                    model=model,
                    data=data,
                    edge_idx=req.edge_idx,
                )
            except Exception as fallback_error:
                result = _generate_demo_explanation(req.dataset, req.edge_idx, req.top_k)
                result["demo_note"] = (
                    f"Real explanation failed (gnn={str(e)}; custom={str(fallback_error)}). "
                    "Showing demo data."
                )
                return result

                                        
        result = _generate_demo_explanation(req.dataset, req.edge_idx, req.top_k)
        result["demo_note"] = f"Real explanation failed ({str(e)}). Showing demo data."
        return result


@router.get("/explain/summary/{dataset}")
async def explain_summary(dataset: str, request: Request, num_samples: int = 20):
    """
    Get a global explanation summary for the dataset.
    """
    app = request.app
    model = app.state.models.get(dataset)
    data = app.state.graphs.get(dataset)
    metadata = app.state.metadata.get(dataset)
    
    if model is None or data is None:
                           
        demo = _generate_demo_explanation(dataset, 42, 15)
        return {
            "dataset": dataset,
            "num_samples": num_samples,
            "global_feature_importance": demo["feature_importance"][:15],
            "demo_mode": True,
        }
    
    explainer = EExplainer(model=model, epochs=50, top_k_edges=5, top_k_features=15)
    
    model.eval()
    with torch.no_grad():
        logits = model(data)
        preds = logits.argmax(dim=-1)
    
    attack_indices = torch.where(preds > 0)[0].numpy()
    if len(attack_indices) == 0:
        return {"error": "No attack predictions found."}
    
    sample_indices = np.random.choice(
        attack_indices, min(num_samples, len(attack_indices)), replace=False
    )
    
    feature_names = metadata.get("feature_names", [])
    
    global_importance = explainer.get_global_feature_importance(
        data, num_samples=len(sample_indices)
    )
    
    feature_importance = []
    for feat_idx, imp in sorted(global_importance.items(), key=lambda x: x[1], reverse=True):
        name = feature_names[feat_idx] if feat_idx < len(feature_names) else f"Feature_{feat_idx}"
        feature_importance.append({
            "feature_idx": feat_idx,
            "name": name,
            "importance": round(imp, 4),
        })
    
    return {
        "dataset": dataset,
        "num_samples": len(sample_indices),
        "global_feature_importance": feature_importance[:15],
        "demo_mode": False,
    }
