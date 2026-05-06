"""
Datasets Route — /api/datasets

Provides dataset information throughout and sample data viewing.
"""

import pandas as pd
import numpy as np
import math
from fastapi import APIRouter, Request, UploadFile, File, Form
from app.config import DATASETS, DATA_DIR
from app.preprocessing.dataset_loader import (
    align_common_features,
    get_all_datasets_info,
    get_numeric_feature_columns,
    load_dataset,
    DATASET_COLUMNS,
)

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
def list_datasets():
    """List all available datasets with their info."""
    info = get_all_datasets_info(include_sample=False)
    return {"datasets": info}


@router.get("/datasets/common-features")
def get_common_features(datasets: str = "nf-bot-iot,nf-ton-iot", max_samples: int = 1200):
    """Return aligned feature space across selected datasets."""
    dataset_names = [name.strip() for name in datasets.split(",") if name.strip()]
    sample_budget = max(500, min(int(max_samples), 5_000))
    frames = {}
    for name in dataset_names:
        if name not in DATASETS:
            return {"error": f"Unknown dataset: {name}"}
        frame, _ = load_dataset(name, max_samples=sample_budget)
        frames[name] = frame

    aligned, common_features, _ = align_common_features(frames)
    stats = {
        name: {
            "rows": int(len(frame)),
            "attack_ratio": round(float(frame["label"].mean()), 4),
        }
        for name, frame in aligned.items()
    }
    return {
        "datasets": dataset_names,
        "num_common_features": len(common_features),
        "common_features": common_features,
        "stats": stats,
    }


@router.get("/datasets/{dataset}")
def get_dataset_detail(
    dataset: str,
    page: int = 1,
    page_size: int = 50,
    sample_size: int = 2500,
    stats_sample_size: int = 1200,
):
    """
    Get detailed dataset view with paginated data.
    """
    if dataset not in DATASETS:
        return {"error": f"Unknown dataset: {dataset}"}

    sample_budget = max(1000, min(int(sample_size), 20_000))
    stats_budget = max(500, min(int(stats_sample_size), sample_budget))

    try:
        df, columns = load_dataset(dataset, max_samples=sample_budget)
    except Exception as e:
        return {"error": str(e)}

                
    total_rows = len(df)
    start = (page - 1) * page_size
    end = min(start + page_size, total_rows)
    page_data = df.iloc[start:end]

    stats_df = df
    if len(df) > stats_budget:
        stats_df = df.sample(n=stats_budget, random_state=42)
    
                       
    stats = {}
    for col in stats_df.columns:
        if pd.api.types.is_numeric_dtype(stats_df[col]):
            stats[col] = {
                "type": "numeric",
                "min": safe_float(stats_df[col].min()),
                "max": safe_float(stats_df[col].max()),
                "mean": round(safe_float(stats_df[col].mean()), 4),
                "std": round(safe_float(stats_df[col].std()), 4),
            }
        else:
            value_counts = stats_df[col].value_counts().head(10)
            stats[col] = {
                "type": "categorical",
                "unique": int(stats_df[col].nunique()),
                "top_values": {str(k): int(v) for k, v in value_counts.items()},
            }
    
                        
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
        "sample_size_used": sample_budget,
        "stats_sample_rows": int(len(stats_df)),
        "columns": list(df.columns),
        "data": page_data.to_dict(orient="records"),
        "column_stats": stats,
        "class_distribution": class_dist,
        "attack_distribution": attack_dist,
    }


@router.post("/datasets/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    dataset_name: str = Form("custom"),
):
    """Upload a CSV or Parquet file for quick inspection in the dashboard."""
    suffix = file.filename.split(".")[-1].lower() if file.filename else ""
    if suffix not in {"csv", "parquet"}:
        return {"error": "Only CSV and Parquet files are supported."}

    target_dir = DATA_DIR / "custom_uploads" / dataset_name
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / (file.filename or f"upload.{suffix}")

    with open(target_path, "wb") as out_file:
        out_file.write(await file.read())

    if suffix == "csv":
        sample_df = pd.read_csv(target_path, nrows=1000)
    else:
        sample_df = pd.read_parquet(target_path).head(1000)

    label_col = None
    for candidate in ("label", "Label", "attack", "Attack", "type", "category"):
        if candidate in sample_df.columns:
            label_col = candidate
            break

    label_stats = {}
    if label_col:
        vc = sample_df[label_col].astype(str).value_counts().head(20)
        label_stats = {str(k): int(v) for k, v in vc.items()}

    return {
        "status": "uploaded",
        "dataset_name": dataset_name,
        "file": str(target_path.name),
        "saved_in": str(target_dir),
        "rows_previewed": int(len(sample_df)),
        "columns": list(sample_df.columns),
        "numeric_feature_count": len(get_numeric_feature_columns(sample_df)),
        "label_distribution": label_stats,
        "preview": sample_df.head(25).to_dict(orient="records"),
    }
