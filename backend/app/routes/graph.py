"""
Graph Route — /api/get-graph and /api/build-graph

Returns graph structure as JSON for frontend visualization.
Includes nodes, edges, predictions, and importance scores.

The build-graph endpoint works WITHOUT training — uses raw dataset labels
for visualization with malicious/benign node highlighting.
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import math
from fastapi import APIRouter, Request
from pydantic import BaseModel
from typing import Optional

from app.config import DATASETS, DATA_DIR
from app.preprocessing.dataset_loader import load_dataset, DATASET_COLUMNS

router = APIRouter()


@router.get("/build-graph/{dataset}")
def build_graph_from_data(dataset: str, request: Request,
                          max_nodes: int = 150, max_edges: int = 400):
    """
    Build a graph directly from raw CSV data — NO model training required.
    
    Uses ground-truth labels to color nodes as malicious (red) or benign (blue).
    This is the primary visualization endpoint for the Graph Model page.
    """
    if dataset not in DATASETS:
        return {"error": f"Unknown dataset: {dataset}"}

    try:
                                                                                
        sample_budget = min(max(max_edges * 4, 900), 3000)
        df, columns = load_dataset(dataset, max_samples=sample_budget)
    except Exception as e:
        return {"error": str(e)}
    
    src_ip_col = columns["src_ip"]
    src_port_col = columns["src_port"]
    dst_ip_col = columns["dst_ip"]
    dst_port_col = columns["dst_port"]
    label_col = columns["label"]
    attack_type_col = columns.get("attack_type")
    
                                                
    if len(df) > max_edges:
                                                    
        attack_df = df[df[label_col] != 0] if df[label_col].dtype != 'object' else df[df[label_col].str.lower().isin(['1', 'attack'])]
        benign_df = df[df[label_col] == 0] if df[label_col].dtype != 'object' else df[~df[label_col].str.lower().isin(['1', 'attack'])]
        
        n_attack = min(len(attack_df), max_edges // 2)
        n_benign = min(len(benign_df), max_edges - n_attack)
        
        sampled = pd.concat([
            attack_df.sample(n=n_attack, random_state=42) if n_attack > 0 else pd.DataFrame(),
            benign_df.sample(n=n_benign, random_state=42) if n_benign > 0 else pd.DataFrame(),
        ]).reset_index(drop=True)
    else:
        sampled = df
    
                                                 
    node_map = {}
    node_id_counter = 0
    
    def get_or_create_node(ip, port):
        nonlocal node_id_counter
                                                         
        key = str(ip)
        if key not in node_map:
            node_map[key] = {
                "id": str(node_id_counter),
                "label": str(ip),
                "ip": str(ip),
                "ports": set(),
                "attack_count": 0,
                "benign_count": 0,
                "total_connections": 0,
            }
            node_id_counter += 1
        node_map[key]["ports"].add(str(port))
        return node_map[key]["id"]
    
    edges = []
    for _, row in sampled.iterrows():
        src_id = get_or_create_node(row[src_ip_col], row[src_port_col])
        dst_id = get_or_create_node(row[dst_ip_col], row[dst_port_col])
        
                                             
        label_val = row[label_col]
        if isinstance(label_val, str):
            is_attack = label_val.lower() not in ('0', 'normal', 'benign')
        else:
            is_attack = int(label_val) > 0
        
                                      
        attack_type = "Unknown"
        if attack_type_col and attack_type_col in sampled.columns:
            attack_type = str(row[attack_type_col])
        
                                          
        src_ip_key = str(row[src_ip_col])
        dst_ip_key = str(row[dst_ip_col])
        
        if is_attack:
            node_map[src_ip_key]["attack_count"] += 1
            node_map[dst_ip_key]["attack_count"] += 1
        else:
            node_map[src_ip_key]["benign_count"] += 1
            node_map[dst_ip_key]["benign_count"] += 1
        
        node_map[src_ip_key]["total_connections"] += 1
        node_map[dst_ip_key]["total_connections"] += 1
        
        edges.append({
            "id": f"e{len(edges)}",
            "source": src_id,
            "target": dst_id,
            "is_attack": is_attack,
            "attack_type": attack_type if is_attack else "Benign",
            "label": "Attack" if is_attack else "Benign",
            "edge_idx": len(edges),
        })
    
                            
    nodes = []
    for ip, node_data in node_map.items():
        total = node_data["total_connections"]
        attack_ratio = node_data["attack_count"] / max(total, 1)
        is_malicious = attack_ratio > 0.5
        
        nodes.append({
            "id": node_data["id"],
            "label": node_data["label"],
            "ip": node_data["ip"],
            "ports": list(node_data["ports"])[:5],               
            "degree": total,
            "attack_count": node_data["attack_count"],
            "benign_count": node_data["benign_count"],
            "attack_ratio": round(attack_ratio, 3),
            "is_malicious": is_malicious,
            "is_suspicious": attack_ratio > 0.3,
            "node_type": "malicious" if is_malicious else ("suspicious" if attack_ratio > 0.3 else "benign"),
        })
    
                             
    if len(nodes) > max_nodes:
                                             
        nodes.sort(key=lambda n: n["degree"], reverse=True)
        keep_ids = set(n["id"] for n in nodes[:max_nodes])
        nodes = nodes[:max_nodes]
        edges = [e for e in edges if e["source"] in keep_ids and e["target"] in keep_ids]
    
                
    total_attack_edges = sum(1 for e in edges if e["is_attack"])
    total_benign_edges = len(edges) - total_attack_edges
    total_malicious_nodes = sum(1 for n in nodes if n["is_malicious"])
    total_benign_nodes = len(nodes) - total_malicious_nodes
    
                              
    attack_type_dist = {}
    for e in edges:
        t = e.get("attack_type", "Unknown")
        attack_type_dist[t] = attack_type_dist.get(t, 0) + 1
    
    return {
        "dataset": dataset,
        "nodes": nodes,
        "edges": edges,
        "total_nodes": len(nodes),
        "total_edges": len(edges),
        "stats": {
            "malicious_nodes": total_malicious_nodes,
            "benign_nodes": total_benign_nodes,
            "attack_edges": total_attack_edges,
            "benign_edges": total_benign_edges,
            "attack_type_distribution": attack_type_dist,
        },
        "label_names": DATASETS[dataset].get("attack_types", []),
    }


@router.get("/get-graph/{dataset}")
def get_graph(dataset: str, request: Request, max_nodes: int = 200,
              max_edges: int = 500):
    """
    Get graph data for visualization (requires trained model).
    Falls back to build-graph if model not available.
    """
    app = request.app
    model = app.state.models.get(dataset)
    data = app.state.graphs.get(dataset)
    metadata = app.state.metadata.get(dataset)
    
    if data is None:
                                       
        return build_graph_from_data(dataset, request, max_nodes, max_edges)
    
                                           
    preds = None
    probs = None
    if model is not None:
        model.eval()
        with torch.no_grad():
            logits = model(data)
            probs_tensor = F.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1).numpy()
            probs = probs_tensor.numpy()
    
    if model is not None and model.num_classes == 2:
        label_names = ["Benign", "Attack"]
    else:
        label_names = metadata.get("label_names") or metadata.get("attack_type_names")
    
                                 
    num_edges = data.edge_index.size(1)
    if num_edges > max_edges:
        if preds is not None:
            attack_indices = np.where(preds > 0)[0]
            benign_indices = np.where(preds == 0)[0]
            
            n_attack = min(len(attack_indices), max_edges // 2)
            n_benign = min(len(benign_indices), max_edges - n_attack)
            
            selected = np.concatenate([
                np.random.choice(attack_indices, n_attack, replace=False) if n_attack > 0 else [],
                np.random.choice(benign_indices, n_benign, replace=False) if n_benign > 0 else [],
            ]).astype(int)
        else:
            selected = np.random.choice(num_edges, max_edges, replace=False)
    else:
        selected = np.arange(num_edges)
    
                                              
    used_nodes = set()
    edges = []
    
    for idx in selected:
        idx = int(idx)
        src = data.edge_index[0, idx].item()
        dst = data.edge_index[1, idx].item()
        used_nodes.add(src)
        used_nodes.add(dst)
        
        edge_data = {
            "id": f"e{idx}",
            "source": str(src),
            "target": str(dst),
            "edge_idx": idx,
        }
        
        if data.y is not None:
            true_label = data.y[idx].item()
            edge_data["true_label"] = true_label
            edge_data["true_name"] = label_names[true_label] if label_names and true_label < len(label_names) else str(true_label)
        
        if preds is not None:
            pred_label = int(preds[idx])
            edge_data["predicted_label"] = pred_label
            edge_data["predicted_name"] = label_names[pred_label] if label_names and pred_label < len(label_names) else str(pred_label)
            edge_data["probability"] = float(probs[idx].max())
            edge_data["is_attack"] = pred_label > 0
        
        edges.append(edge_data)
    
                 
    nodes = []
    node_labels = metadata.get("node_labels", {})
    
    degree = {}
    for e in edges:
        src, dst = e["source"], e["target"]
        degree[src] = degree.get(src, 0) + 1
        degree[dst] = degree.get(dst, 0) + 1
    
    for node_id in used_nodes:
        node_label = node_labels.get(node_id, f"Node_{node_id}")
        ip_port = node_label.split(":")
        
        attack_connections = 0
        total_connections = 0
        for e in edges:
            if e["source"] == str(node_id) or e["target"] == str(node_id):
                total_connections += 1
                if e.get("is_attack", False):
                    attack_connections += 1
        
        attack_ratio = attack_connections / max(total_connections, 1)
        
        nodes.append({
            "id": str(node_id),
            "label": node_label,
            "ip": ip_port[0] if ip_port else node_label,
            "port": ip_port[1] if len(ip_port) > 1 else "?",
            "degree": degree.get(str(node_id), 0),
            "attack_ratio": round(attack_ratio, 3),
            "is_malicious": attack_ratio > 0.5,
            "is_suspicious": attack_connections > total_connections * 0.3,
        })
    
    return {
        "dataset": dataset,
        "nodes": nodes,
        "edges": edges,
        "total_nodes": metadata.get("num_nodes", 0),
        "total_edges": metadata.get("num_edges", 0),
        "shown_nodes": len(nodes),
        "shown_edges": len(edges),
        "label_names": label_names,
    }
