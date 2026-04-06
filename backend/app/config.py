"""
Configuration settings for the E-GraphSAGE IoT IDS Backend.
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "saved_models"

# Create directories
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Model hyperparameters (from E-GraphSAGE paper)
MODEL_CONFIG = {
    "K": 2,                    # Number of E-GraphSAGE layers
    "hidden_dim": 128,         # Hidden feature size per layer
    "edge_emb_dim": 256,       # Edge embedding = concat(node_u, node_v) = 128*2
    "dropout": 0.2,            # Dropout rate between layers
    "lr": 0.001,               # Adam learning rate
    "epochs": 50,              # Default training epochs
    "batch_size": 512,         # Mini-batch size
    "activation": "relu",      # Nonlinear activation
    "aggregator": "mean",      # Aggregation function
}

# Dataset configurations
DATASETS = {
    "bot-iot": {
        "name": "BoT-IoT",
        "description": "Botnet IoT dataset - 6 attack types, 47 features",
        "attack_types": ["DDoS", "DoS", "Reconnaissance", "Theft", "Normal"],
        "num_features": 47,
        "total_flows": 3668522,
        "file": "bot_iot.csv",
    },
    "ton-iot": {
        "name": "ToN-IoT",
        "description": "Telemetry of Network IoT - 9 attack types, 44 features",
        "attack_types": ["backdoor", "ddos", "dos", "injection", "mitm",
                         "password", "ransomware", "scanning", "xss", "normal"],
        "num_features": 44,
        "total_flows": 22339021,
        "file": "ton_iot.csv",
    },
    "nf-bot-iot": {
        "name": "NF-BoT-IoT",
        "description": "NetFlow version of BoT-IoT - 12 features",
        "attack_types": ["DDoS", "DoS", "Reconnaissance", "Theft", "Benign"],
        "num_features": 12,
        "total_flows": 600100,
        "file": "nf_bot_iot.csv",
    },
    "nf-ton-iot": {
        "name": "NF-ToN-IoT",
        "description": "NetFlow version of ToN-IoT - 12 features",
        "attack_types": ["backdoor", "ddos", "dos", "injection", "mitm",
                         "password", "ransomware", "scanning", "xss", "Benign"],
        "num_features": 12,
        "total_flows": 1379274,
        "file": "nf_ton_iot.csv",
    },
}

# Server settings
HOST = "0.0.0.0"
PORT = 8000
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
