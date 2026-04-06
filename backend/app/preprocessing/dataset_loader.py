"""
Dataset Loader — Load and preprocess IoT IDS datasets.

Supports 4 datasets from the E-GraphSAGE paper:
1. BoT-IoT (47 features, 6 attack types)
2. ToN-IoT (44 features, 9 attack types)
3. NF-BoT-IoT (12 NetFlow features)
4. NF-ToN-IoT (12 NetFlow features)

Also includes a synthetic data generator for demo/testing purposes.
"""

import numpy as np
import pandas as pd
import os
from pathlib import Path
from ..config import DATA_DIR, DATASETS


# Column mappings for each dataset
DATASET_COLUMNS = {
    "bot-iot": {
        "src_ip": "saddr",
        "src_port": "sport",
        "dst_ip": "daddr",
        "dst_port": "dport",
        "label": "attack",
        "attack_type": "category",
    },
    "ton-iot": {
        "src_ip": "src_ip",
        "src_port": "src_port",
        "dst_ip": "dst_ip",
        "dst_port": "dst_port",
        "label": "label",
        "attack_type": "type",
    },
    "nf-bot-iot": {
        "src_ip": "IPV4_SRC_ADDR",
        "src_port": "L4_SRC_PORT",
        "dst_ip": "IPV4_DST_ADDR",
        "dst_port": "L4_DST_PORT",
        "label": "Label",
        "attack_type": "Attack",
    },
    "nf-ton-iot": {
        "src_ip": "IPV4_SRC_ADDR",
        "src_port": "L4_SRC_PORT",
        "dst_ip": "IPV4_DST_ADDR",
        "dst_port": "L4_DST_PORT",
        "label": "Label",
        "attack_type": "Attack",
    },
}


def load_dataset(dataset_name, max_samples=None):
    """
    Load a dataset by name.
    
    Args:
        dataset_name: One of 'bot-iot', 'ton-iot', 'nf-bot-iot', 'nf-ton-iot'
        max_samples: Maximum number of samples to load
        
    Returns:
        df: DataFrame with flow records
        columns: dict with column name mappings
    """
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}. "
                         f"Available: {list(DATASETS.keys())}")
    
    config = DATASETS[dataset_name]
    columns = DATASET_COLUMNS[dataset_name]
    file_path = DATA_DIR / config["file"]
    
    if not file_path.exists():
        print(f"Dataset file not found: {file_path}")
        print("Generating synthetic data for demo...")
        df = generate_synthetic_dataset(dataset_name, n_samples=max_samples or 50000)
        return df, columns
    
    # Load CSV
    df = pd.read_csv(file_path, nrows=max_samples)
    
    # Basic cleaning
    df = df.dropna(subset=[columns["src_ip"], columns["dst_ip"]])
    
    return df, columns


def generate_synthetic_dataset(dataset_name, n_samples=50000):
    """
    Generate synthetic IoT network flow data that mimics the structure
    of the real datasets. This is for demo/testing when real datasets
    are not available.
    
    The synthetic data preserves:
    - Realistic IP:Port structure
    - Class imbalance (more attacks than benign, like real IoT datasets)
    - Multiple attack types
    - Realistic feature distributions
    """
    np.random.seed(42)
    config = DATASETS[dataset_name]
    columns = DATASET_COLUMNS[dataset_name]
    
    # Generate realistic IPs
    num_internal_ips = 20
    num_external_ips = 50
    internal_ips = [f"192.168.1.{i}" for i in range(1, num_internal_ips + 1)]
    external_ips = [f"10.0.{i // 256}.{i % 256}" for i in range(1, num_external_ips + 1)]
    attacker_ips = [f"203.0.113.{i}" for i in range(1, 11)]
    
    common_ports = [80, 443, 22, 53, 8080, 8443, 3306, 5432, 21, 25, 110, 143]
    high_ports = list(range(49152, 49252))
    
    attack_types = config["attack_types"]
    attack_types_no_normal = [a for a in attack_types 
                               if a.lower() not in ('normal', 'benign')]
    
    # Class distribution: ~85% attack, ~15% benign (mimicking IoT datasets)
    n_attack = int(n_samples * 0.85)
    n_benign = n_samples - n_attack
    
    records = []
    
    # Generate benign flows
    for _ in range(n_benign):
        src_ip = np.random.choice(internal_ips)
        dst_ip = np.random.choice(internal_ips + external_ips)
        src_port = np.random.choice(high_ports)
        dst_port = np.random.choice(common_ports)
        records.append(_generate_flow(src_ip, src_port, dst_ip, dst_port,
                                       label=0, attack_type="Normal",
                                       dataset_name=dataset_name))
    
    # Generate attack flows
    for _ in range(n_attack):
        attack_type = np.random.choice(attack_types_no_normal)
        src_ip = np.random.choice(attacker_ips + external_ips)
        dst_ip = np.random.choice(internal_ips)
        
        if attack_type.lower() in ('ddos', 'dos'):
            src_port = np.random.choice(high_ports)
            dst_port = np.random.choice([80, 443, 53])
        elif attack_type.lower() in ('reconnaissance', 'scanning'):
            src_port = np.random.choice(high_ports)
            dst_port = np.random.randint(1, 65535)
        elif attack_type.lower() in ('theft', 'injection', 'xss'):
            src_port = np.random.choice(high_ports)
            dst_port = np.random.choice([80, 443, 8080])
        else:
            src_port = np.random.choice(high_ports)
            dst_port = np.random.choice(common_ports)
        
        records.append(_generate_flow(src_ip, src_port, dst_ip, dst_port,
                                       label=1, attack_type=attack_type,
                                       dataset_name=dataset_name))
    
    df = pd.DataFrame(records)
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save for reuse
    save_path = DATA_DIR / config["file"]
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Synthetic dataset saved to: {save_path}")
    
    return df


def _generate_flow(src_ip, src_port, dst_ip, dst_port, label, attack_type,
                    dataset_name):
    """Generate a single flow record with realistic features."""
    cols = DATASET_COLUMNS[dataset_name]
    
    is_attack = label == 1
    
    # Common NetFlow-like features
    if is_attack and attack_type.lower() in ('ddos', 'dos'):
        duration = np.random.exponential(0.5)
        packets = np.random.randint(100, 50000)
        bytes_val = packets * np.random.randint(40, 1500)
        rate = packets / max(duration, 0.001)
    elif is_attack and attack_type.lower() in ('reconnaissance', 'scanning'):
        duration = np.random.exponential(0.1)
        packets = np.random.randint(1, 10)
        bytes_val = packets * np.random.randint(40, 100)
        rate = packets / max(duration, 0.001)
    elif is_attack:
        duration = np.random.exponential(5.0)
        packets = np.random.randint(10, 500)
        bytes_val = packets * np.random.randint(100, 1500)
        rate = packets / max(duration, 0.001)
    else:
        duration = np.random.exponential(10.0)
        packets = np.random.randint(5, 100)
        bytes_val = packets * np.random.randint(200, 1400)
        rate = packets / max(duration, 0.001)
    
    flow = {
        cols["src_ip"]: src_ip,
        cols["src_port"]: int(src_port),
        cols["dst_ip"]: dst_ip,
        cols["dst_port"]: int(dst_port),
        cols["label"]: label,
        cols["attack_type"]: attack_type,
        "duration": round(duration, 6),
        "total_packets": int(packets),
        "total_bytes": int(bytes_val),
        "src_bytes": int(bytes_val * np.random.uniform(0.3, 0.7)),
        "dst_bytes": int(bytes_val * np.random.uniform(0.3, 0.7)),
        "packet_rate": round(rate, 2),
        "byte_rate": round(bytes_val / max(duration, 0.001), 2),
        "mean_pkt_size": round(bytes_val / max(packets, 1), 2),
        "std_pkt_size": round(np.random.exponential(200), 2),
        "min_pkt_size": int(np.random.randint(40, 100)),
        "max_pkt_size": int(np.random.randint(500, 1500)),
        "tcp_flags": int(np.random.randint(0, 255)),
        "tos": int(np.random.choice([0, 32, 64, 128, 192])),
        "ttl": int(np.random.randint(32, 255)),
    }
    
    # Add extra features for non-NetFlow datasets
    if dataset_name in ("bot-iot", "ton-iot"):
        flow.update({
            "syn_count": int(np.random.randint(0, 50) if is_attack else np.random.randint(0, 5)),
            "ack_count": int(np.random.randint(0, packets)),
            "fin_count": int(np.random.randint(0, 5)),
            "rst_count": int(np.random.randint(0, 20) if is_attack else 0),
            "psh_count": int(np.random.randint(0, packets)),
            "urg_count": int(np.random.randint(0, 3) if is_attack else 0),
            "conn_count": int(np.random.randint(1, 100) if is_attack else np.random.randint(1, 10)),
            "srv_count": int(np.random.randint(1, 50)),
            "same_srv_rate": round(np.random.uniform(0, 1), 4),
            "diff_srv_rate": round(np.random.uniform(0, 1), 4),
            "dst_host_count": int(np.random.randint(1, 255)),
            "dst_host_srv_count": int(np.random.randint(1, 255)),
            "is_ftp_login": int(np.random.choice([0, 1]) if dst_port == 21 else 0),
            "ct_ftp_cmd": int(np.random.randint(0, 5) if dst_port == 21 else 0),
            "ct_srv_src": int(np.random.randint(1, 50)),
            "ct_srv_dst": int(np.random.randint(1, 50)),
            "ct_dst_ltm": int(np.random.randint(1, 50)),
            "ct_src_ltm": int(np.random.randint(1, 50)),
            "ct_src_dport_ltm": int(np.random.randint(1, 20)),
            "ct_dst_sport_ltm": int(np.random.randint(1, 20)),
            "ct_dst_src_ltm": int(np.random.randint(1, 20)),
            "ct_state_ttl": int(np.random.randint(0, 6)),
            "ct_flw_http_mthd": int(np.random.randint(0, 5)),
        })
    
    return flow


def get_dataset_info(dataset_name):
    """Get dataset information without loading full data."""
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    config = DATASETS[dataset_name]
    file_path = DATA_DIR / config["file"]
    
    info = {
        "name": config["name"],
        "description": config["description"],
        "attack_types": config["attack_types"],
        "file_exists": file_path.exists(),
    }
    
    if file_path.exists():
        df = pd.read_csv(file_path, nrows=5)
        info["columns"] = list(df.columns)
        info["num_rows"] = sum(1 for _ in open(file_path)) - 1
    
    return info


def get_all_datasets_info():
    """Get information about all available datasets."""
    return {name: get_dataset_info(name) for name in DATASETS}
