"""
Configuration settings for the E-GraphSAGE IoT IDS Backend.
"""
from pathlib import Path

            
BASE_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BASE_DIR.parent
DATA_ROOT_CANDIDATES = [BASE_DIR / "data", WORKSPACE_DIR / "data"]
DATA_DIR = next((p for p in DATA_ROOT_CANDIDATES if p.exists()), BASE_DIR / "data")
MODEL_DIR = BASE_DIR / "saved_models"

                    
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

                                                
MODEL_CONFIG = {
    "K": 2,                                                  
    "hidden_dim": 128,                                        
    "edge_emb_dim": 256,                                                        
    "dropout": 0.2,                                         
    "lr": 0.001,                                   
    "epochs": 50,                                       
    "batch_size": 512,                          
    "activation": "relu",                            
    "aggregator": "mean",                            
}

SAMPLING_CONFIG = {
    "mode": "none",                                          
    "neighbors_per_hop": 12,
    "hops": 2,
    "seed_edges_per_batch": 2048,
    "runtime_compare_epochs": 3,
}

                        
DATASETS = {
    "bot-iot": {
        "name": "BoT-IoT",
        "description": "Botnet IoT dataset with flow records and attack labels",
        "attack_types": ["DDoS", "DoS", "Reconnaissance", "Theft", "Normal"],
        "num_features": 46,
        "total_flows": 3668522,
        "folder": "BoT-IoT",
        "patterns": [
            "All features/*.csv",
            "10-best features/*.csv",
        ],
    },
    "ton-iot": {
        "name": "ToN-IoT",
        "description": "ToN-IoT telemetry files converted to graph-friendly flows",
        "attack_types": ["backdoor", "ddos", "dos", "injection", "mitm",
                         "password", "ransomware", "scanning", "xss", "normal"],
        "num_features": 2,
        "total_flows": 0,
        "folder": "TON-IoT",
        "patterns": ["*.csv"],
    },
    "nf-bot-iot": {
        "name": "NF-BoT-IoT",
        "description": "NetFlow version of BoT-IoT (Parquet + metadata CSV)",
        "attack_types": ["DDoS", "DoS", "Reconnaissance", "Theft", "Benign"],
        "num_features": 43,
        "total_flows": 600100,
        "folder": "NF-BoT-IoT",
        "patterns": ["*.parquet", "*.csv"],
    },
    "nf-ton-iot": {
        "name": "NF-ToN-IoT",
        "description": "NetFlow version of ToN-IoT (Parquet + metadata CSV)",
        "attack_types": ["backdoor", "ddos", "dos", "injection", "mitm",
                         "password", "ransomware", "scanning", "xss", "Benign"],
        "num_features": 43,
        "total_flows": 1379274,
        "folder": "NF-ToN-IoT",
        "patterns": ["*.parquet", "*.csv"],
    },
}

                 
HOST = "0.0.0.0"
PORT = 8000
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
