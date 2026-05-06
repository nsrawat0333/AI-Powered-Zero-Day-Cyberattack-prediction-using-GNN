"""
Graph Builder — Converts network flow data to PyTorch Geometric graphs.

From paper Section IV-B1:
- Nodes = (IP Address, Port) tuples
- Edges = Network flows between source and destination nodes
- Edge features = All remaining flow fields (normalized)
- Node features = All-ones vector (dimensionality = num edge features)
- Source IPs randomly remapped to 172.16.0.1–172.31.0.1 to avoid label leakage
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler, LabelEncoder
import random


RESERVED_COLUMNS = {
    "src_ip",
    "src_port",
    "dst_ip",
    "dst_port",
    "label",
    "attack_type",
    "dataset",
    "source_file",
}


def _random_ip():
    """Generate random IP in 172.16.0.1 to 172.31.255.254 range."""
    second_octet = random.randint(16, 31)
    third_octet = random.randint(0, 255)
    fourth_octet = random.randint(1, 254)
    return f"172.{second_octet}.{third_octet}.{fourth_octet}"


def _normalize_label_series(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(int).values
    as_text = series.astype(str).str.strip().str.lower()
    normal_tokens = {"0", "normal", "benign", "safe"}
    return (~as_text.isin(normal_tokens)).astype(int).values


def get_default_feature_columns(df: pd.DataFrame) -> list[str]:
    feature_cols = []
    for col in df.columns:
        if col in RESERVED_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            feature_cols.append(col)
    return feature_cols


def align_feature_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Create a numeric feature frame with missing columns filled as zero."""
    frame = pd.DataFrame(index=df.index)
    for col in feature_cols:
        if col in df.columns:
            frame[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        else:
            frame[col] = 0.0
    return frame


def build_graph_from_flows(df, src_ip_col, src_port_col, dst_ip_col, dst_port_col,
                           label_col, feature_cols=None, attack_type_col=None,
                           randomize_src_ip=False, max_flows=None,
                           scaler=None, fit_scaler=True, node_representation="ip_port",
                           binary_labels=True):
 
    if max_flows and len(df) > max_flows:
        df = df.sample(n=max_flows, random_state=42).reset_index(drop=True)

    df = df.copy()

                                              
    for col, default in ((src_ip_col, "src_unknown"), (dst_ip_col, "dst_unknown")):
        if col not in df.columns:
            df[col] = default
    for col in (src_port_col, dst_port_col):
        if col not in df.columns:
            df[col] = 0

                                 
    non_feature_cols = {src_ip_col, src_port_col, dst_ip_col, dst_port_col,
                        label_col}
    if attack_type_col:
        non_feature_cols.add(attack_type_col)

    if feature_cols is None:
        feature_cols = [c for c in get_default_feature_columns(df) if c not in non_feature_cols]

    if not feature_cols:
        raise ValueError("No numeric feature columns found for graph construction.")

                                                
    if randomize_src_ip:
        unique_src_ips = df[src_ip_col].astype(str).unique()
        ip_mapping = {ip: _random_ip() for ip in unique_src_ips}
        df[src_ip_col] = df[src_ip_col].astype(str).map(ip_mapping)

                                                             
    if node_representation == "ip":
        src_nodes = list(df[src_ip_col].astype(str))
        dst_nodes = list(df[dst_ip_col].astype(str))
    else:
        src_nodes = list(zip(df[src_ip_col].astype(str), df[src_port_col].astype(str)))
        dst_nodes = list(zip(df[dst_ip_col].astype(str), df[dst_port_col].astype(str)))

    all_nodes = list(set(src_nodes + dst_nodes))
    node_to_idx = {node: idx for idx, node in enumerate(all_nodes)}
    num_nodes = len(all_nodes)

                      
    src_indices = [node_to_idx[n] for n in src_nodes]
    dst_indices = [node_to_idx[n] for n in dst_nodes]
    edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)

                               
    feature_frame = align_feature_frame(df, feature_cols)
    edge_features = feature_frame.values.astype(np.float32)

    if scaler is None:
        scaler = StandardScaler()
        edge_features = scaler.fit_transform(edge_features)
    elif fit_scaler:
        edge_features = scaler.fit_transform(edge_features)
    else:
        edge_features = scaler.transform(edge_features)

    edge_attr = torch.tensor(edge_features, dtype=torch.float32)

                                                          
                                              
    x = torch.ones(num_nodes, len(feature_cols), dtype=torch.float32)

            
    if label_col in df.columns:
        if binary_labels:
            labels = _normalize_label_series(df[label_col])
            label_names = ["Benign", "Attack"]
        else:
            raw_labels = df[label_col].astype(str)
            label_encoder = LabelEncoder()
            labels = label_encoder.fit_transform(raw_labels)
            label_names = list(label_encoder.classes_)
    else:
        labels = np.zeros(len(df), dtype=np.int64)
        label_names = ["Benign", "Attack"]

    y = torch.tensor(labels, dtype=torch.long)
                     
    attack_types = None
    attack_type_names = None
    if attack_type_col and attack_type_col in df.columns:
        le_attack = LabelEncoder()
        attack_types = torch.tensor(
            le_attack.fit_transform(df[attack_type_col]), dtype=torch.long
        )
        attack_type_names = list(le_attack.classes_)
                           
    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
    )
    if attack_types is not None:
        data.attack_type = attack_types

                                         
    if node_representation == "ip":
        node_labels = {
            idx: str(node_key) for node_key, idx in node_to_idx.items()
        }
    else:
        node_labels = {
            idx: f"{ip}:{port}" for (ip, port), idx in node_to_idx.items()
        }

    metadata = {
        "num_nodes": num_nodes,
        "num_edges": edge_index.size(1),
        "num_features": len(feature_cols),
        "feature_names": feature_cols,
        "node_labels": node_labels,
        "label_names": label_names,
        "attack_type_names": attack_type_names,
        "scaler": scaler,
        "node_representation": node_representation,
    }

    return data, metadata


def create_train_test_split(data, test_ratio=0.2, seed=42):
    """
    Create train/test masks for edge classification.
    Splits edges into training and test sets.
    """
    num_edges = data.edge_index.size(1)
    indices = np.arange(num_edges)

    rng = np.random.default_rng(seed)
    labels = data.y.cpu().numpy() if hasattr(data, "y") else np.zeros(num_edges)
    unique_classes = np.unique(labels)

    train_indices = []
    test_indices = []
    for cls in unique_classes:
        cls_idx = indices[labels == cls]
        rng.shuffle(cls_idx)
        cls_split = int(len(cls_idx) * (1 - test_ratio))
        train_indices.extend(cls_idx[:cls_split].tolist())
        test_indices.extend(cls_idx[cls_split:].tolist())

    if not train_indices or not test_indices:
        rng.shuffle(indices)
        split = int(num_edges * (1 - test_ratio))
        train_indices = indices[:split].tolist()
        test_indices = indices[split:].tolist()

    train_mask = torch.zeros(num_edges, dtype=torch.bool)
    test_mask = torch.zeros(num_edges, dtype=torch.bool)

    train_mask[torch.tensor(train_indices, dtype=torch.long)] = True
    test_mask[torch.tensor(test_indices, dtype=torch.long)] = True

    data.train_mask = train_mask
    data.test_mask = test_mask

    return data
