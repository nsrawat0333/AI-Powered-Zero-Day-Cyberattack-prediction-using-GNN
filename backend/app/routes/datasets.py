"""
Datasets Route — /api/datasets

Provides dataset information throughout and sample data viewing.
"""

import pandas as pd
import numpy as np
import math
from fastapi import APIRouter, Request
from app.config import DATASETS, DATA_DIR
from app.preprocessing.dataset_loader import get_all_datasets_info, load_dataset, DATASET_COLUMNS

router = APIRouter()


def safe_float(val):
    """Convert to JSON-safe float (handle NaN, Inf)."""
    if val is None:
        return 0.0
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return 0.0
    return f


@router.get("/datasets")
async def list_datasets():
    """List all available datasets with their info."""
    info = get_all_datasets_info()
    return {"datasets": info}


@router.get("/datasets/{dataset}")
async def get_dataset_detail(dataset: str, page: int = 1, page_size: int = 50):
    """
    Get detailed dataset view with paginated data.
    """
    if dataset not in DATASETS:
        return {"error": f"Unknown dataset: {dataset}"}
    
    try:
        df, columns = load_dataset(dataset, max_samples=10000)
    except Exception as e:
        return {"error": str(e)}
    
    # Pagination
    total_rows = len(df)
    start = (page - 1) * page_size
    end = min(start + page_size, total_rows)
    page_data = df.iloc[start:end]
    
    # Column statistics
    stats = {}
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
            stats[col] = {
                "type": "numeric",
                "min": safe_float(df[col].min()),
                "max": safe_float(df[col].max()),
                "mean": round(safe_float(df[col].mean()), 4),
                "std": round(safe_float(df[col].std()), 4),
            }
        else:
            value_counts = df[col].value_counts().head(10)
            stats[col] = {
                "type": "categorical",
                "unique": int(df[col].nunique()),
                "top_values": {str(k): int(v) for k, v in value_counts.items()},
            }
    
    # Class distribution
    label_col = columns.get("label", columns.get("attack_type"))
    class_dist = {}
    if label_col and label_col in df.columns:
        vc = df[label_col].value_counts()
        class_dist = {str(k): int(v) for k, v in vc.items()}
    
    attack_type_col = columns.get("attack_type")
    attack_dist = {}
    if attack_type_col and attack_type_col in df.columns:
        vc = df[attack_type_col].value_counts()
        attack_dist = {str(k): int(v) for k, v in vc.items()}
    
    return {
        "dataset": dataset,
        "name": DATASETS[dataset]["name"],
        "description": DATASETS[dataset]["description"],
        "total_rows": total_rows,
        "page": page,
        "page_size": page_size,
        "total_pages": (total_rows + page_size - 1) // page_size,
        "columns": list(df.columns),
        "data": page_data.to_dict(orient="records"),
        "column_stats": stats,
        "class_distribution": class_dist,
        "attack_distribution": attack_dist,
    }
