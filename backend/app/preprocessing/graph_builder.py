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
import ipaddress


def _random_ip():
    """Generate random IP in 172.16.0.1 to 172.31.255.254 range."""
    second_octet = random.randint(16, 31)
    third_octet = random.randint(0, 255)
    fourth_octet = random.randint(1, 254)
    return f"172.{second_octet}.{third_octet}.{fourth_octet}"


def build_graph_from_flows(df, src_ip_col, src_port_col, dst_ip_col, dst_port_col,
                           label_col, feature_cols=None, attack_type_col=None,
                           randomize_src_ip=True, max_flows=None):
    """
    Convert network flow DataFrame into a PyTorch Geometric Data object.

    Args:
        df: DataFrame with flow records
        src_ip_col: Column name for source IP
        src_port_col: Column name for source port
        dst_ip_col: Column name for destination IP
        dst_port_col: Column name for destination port
        label_col: Column name for binary label (0=benign, 1=attack)
        feature_cols: List of feature column names (if None, auto-detect)
        attack_type_col: Column name for attack type (multi-class)
        randomize_src_ip: Whether to randomly remap source IPs
        max_flows: Maximum flows to use (subsample if larger)

    Returns:
        data: PyTorch Geometric Data object
        metadata: dict with node/edge mappings and feature names
    """
    if max_flows and len(df) > max_flows:
        df = df.sample(n=max_flows, random_state=42).reset_index(drop=True)

    # Auto-detect feature columns
    non_feature_cols = {src_ip_col, src_port_col, dst_ip_col, dst_port_col,
                        label_col}
    if attack_type_col:
        non_feature_cols.add(attack_type_col)

    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in non_feature_cols]
        # Only keep numeric columns
        feature_cols = [c for c in feature_cols if df[c].dtype in
                        ['int64', 'float64', 'int32', 'float32']]

    # Randomize source IPs (paper Section IV-B1)
    if randomize_src_ip:
        unique_src_ips = df[src_ip_col].unique()
        ip_mapping = {ip: _random_ip() for ip in unique_src_ips}
        df = df.copy()
        df[src_ip_col] = df[src_ip_col].map(ip_mapping)

    # Build node mapping: each unique (IP, Port) → node index
    src_nodes = list(zip(df[src_ip_col].astype(str), df[src_port_col].astype(str)))
    dst_nodes = list(zip(df[dst_ip_col].astype(str), df[dst_port_col].astype(str)))

    all_nodes = list(set(src_nodes + dst_nodes))
    node_to_idx = {node: idx for idx, node in enumerate(all_nodes)}
    num_nodes = len(all_nodes)

    # Build edge index
    src_indices = [node_to_idx[n] for n in src_nodes]
    dst_indices = [node_to_idx[n] for n in dst_nodes]
    edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)

    # Edge features (normalize)
    edge_features = df[feature_cols].fillna(0).values.astype(np.float32)
    scaler = StandardScaler()
    edge_features = scaler.fit_transform(edge_features)
    edge_attr = torch.tensor(edge_features, dtype=torch.float32)

    # Node features: all-ones vector (paper Section IV-B1)
    # Dimensionality = number of edge features
    x = torch.ones(num_nodes, len(feature_cols), dtype=torch.float32)

    # Labels
    if df[label_col].dtype == 'object':
        le = LabelEncoder()
        labels = le.fit_transform(df[label_col])
        label_names = list(le.classes_)
    else:
        labels = df[label_col].values.astype(int)
        label_names = None

    y = torch.tensor(labels, dtype=torch.long)

    # Attack types (multi-class)
    attack_types = None
    attack_type_names = None
    if attack_type_col and attack_type_col in df.columns:
        le_attack = LabelEncoder()
        attack_types = torch.tensor(
            le_attack.fit_transform(df[attack_type_col]), dtype=torch.long
        )
        attack_type_names = list(le_attack.classes_)

    # Build PyG Data object
    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
    )
    if attack_types is not None:
        data.attack_type = attack_types

    # Metadata for frontend visualization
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
    }

    return data, metadata


def create_train_test_split(data, test_ratio=0.2, seed=42):
    """
    Create train/test masks for edge classification.
    Splits edges into training and test sets.
    """
    num_edges = data.edge_index.size(1)
    indices = np.arange(num_edges)
    np.random.seed(seed)
    np.random.shuffle(indices)

    split = int(num_edges * (1 - test_ratio))
    train_mask = torch.zeros(num_edges, dtype=torch.bool)
    test_mask = torch.zeros(num_edges, dtype=torch.bool)

    train_mask[indices[:split]] = True
    test_mask[indices[split:]] = True

    data.train_mask = train_mask
    data.test_mask = test_mask

    return data
