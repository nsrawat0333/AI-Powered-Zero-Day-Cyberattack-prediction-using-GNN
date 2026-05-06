"""Dataset loading and preprocessing utilities for IoT IDS graphs.

This module provides:
1. Robust CSV and Parquet loading for all datasets in `backend/data/`
2. Standardized columns (`src_ip`, `dst_ip`, `src_port`, `dst_port`, `label`)
3. Binary label mapping (`Normal/Benign -> 0`, attacks -> 1)
4. Common-feature alignment utilities for cross-dataset evaluation
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..config import DATA_DIR, DATASETS


STANDARD_COLUMNS = {
    "src_ip",
    "src_port",
    "dst_ip",
    "dst_port",
    "label",
    "attack_type",
    "dataset",
    "source_file",
}

                                                    
DATASET_COLUMNS = {
    dataset: {
        "src_ip": "src_ip",
        "src_port": "src_port",
        "dst_ip": "dst_ip",
        "dst_port": "dst_port",
        "label": "label",
        "attack_type": "attack_type",
    }
    for dataset in DATASETS
}

COLUMN_ALIASES = {
    "src_ip": ["src_ip", "saddr", "IPV4_SRC_ADDR", "src_addr"],
    "src_port": ["src_port", "sport", "L4_SRC_PORT", "src_prt"],
    "dst_ip": ["dst_ip", "daddr", "IPV4_DST_ADDR", "dst_addr"],
    "dst_port": ["dst_port", "dport", "L4_DST_PORT", "dst_prt"],
    "label": ["label", "attack", "Label", "binary_label", "is_attack"],
    "attack_type": ["attack_type", "category", "type", "Attack", "subcategory"],
}

NORMAL_TOKENS = {
    "0",
    "normal",
    "benign",
    "bening",
    "legitimate",
    "safe",
    "background",
}

CACHEABLE_MAX_SAMPLES = 25_000


def _detect_csv_separator(file_path: Path) -> str:
    sep = ","
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline()
        if header.count(";") > header.count(","):
            sep = ";"
    return sep


def _safe_read_csv(file_path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
    sep = _detect_csv_separator(file_path)

    df = pd.read_csv(file_path, sep=sep, nrows=nrows, low_memory=False)

                                                                                      
    if df.shape[1] == 1 and "," in str(df.columns[0]):
        df = pd.read_csv(file_path, sep=",", nrows=nrows, low_memory=False)
    if df.shape[1] == 1 and ";" in str(df.columns[0]):
        df = pd.read_csv(file_path, sep=";", nrows=nrows, low_memory=False)

    return df


def _sample_csv_random_rows(
    file_path: Path,
    target_rows: int,
    seed: int = 42,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    """Randomly sample rows from large CSVs without loading all rows at once."""
    sep = _detect_csv_separator(file_path)
    rng = np.random.default_rng(seed)

    selected_df: Optional[pd.DataFrame] = None
    selected_scores = np.array([], dtype=np.float64)

    try:
        reader = pd.read_csv(file_path, sep=sep, chunksize=chunksize, low_memory=False)
    except Exception:
        return _safe_read_csv(file_path, nrows=target_rows)

    for chunk in reader:
        if chunk.empty:
            continue

        chunk_scores = rng.random(len(chunk))
        if selected_df is None:
            selected_df = chunk.reset_index(drop=True)
            selected_scores = chunk_scores
        else:
            selected_df = pd.concat([selected_df, chunk], ignore_index=True)
            selected_scores = np.concatenate([selected_scores, chunk_scores])

        if len(selected_df) > target_rows:
            keep_idx = np.argpartition(selected_scores, target_rows - 1)[:target_rows]
            selected_df = selected_df.iloc[keep_idx].reset_index(drop=True)
            selected_scores = selected_scores[keep_idx]

    if selected_df is None:
        return pd.DataFrame()

    return selected_df.head(target_rows)


def _safe_read_parquet(file_path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
    if nrows is None:
        return pd.read_parquet(file_path)

                                                                             
    try:
        import pyarrow.parquet as pq

        parquet_file = pq.ParquetFile(str(file_path))
        first_batch = next(parquet_file.iter_batches(batch_size=nrows), None)
        if first_batch is None:
            return pd.DataFrame()
        return first_batch.to_pandas().head(nrows)
    except Exception:
        try:
            import pyarrow.dataset as ds

            dataset = ds.dataset(str(file_path), format="parquet")
            batches = dataset.to_batches(batch_size=nrows)
            first_batch = next(iter(batches), None)
            if first_batch is None:
                return pd.DataFrame()
            return first_batch.to_pandas().head(nrows)
        except Exception:
            return pd.read_parquet(file_path).head(nrows)


def _resolve_column(df: pd.DataFrame, key: str) -> Optional[str]:
    for candidate in COLUMN_ALIASES[key]:
        if candidate in df.columns:
            return candidate
    return None


def _normalize_binary_label(raw_label: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(raw_label):
        return (pd.to_numeric(raw_label, errors="coerce").fillna(0) > 0).astype(int)

    as_text = raw_label.astype(str).str.strip().str.lower()
    return (~as_text.isin(NORMAL_TOKENS)).astype(int)


def _encode_low_cardinality_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if col in STANDARD_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        nunique = df[col].nunique(dropna=True)
        if 1 < nunique <= 30:
            encoded = pd.Categorical(df[col].astype(str)).codes.astype(np.int32)
            df[f"{col}__cat"] = encoded
    return df


def _prepare_standard_columns(
    df: pd.DataFrame,
    dataset_name: str,
    source_file: str,
) -> pd.DataFrame:
    src_ip_col = _resolve_column(df, "src_ip")
    src_port_col = _resolve_column(df, "src_port")
    dst_ip_col = _resolve_column(df, "dst_ip")
    dst_port_col = _resolve_column(df, "dst_port")
    label_col = _resolve_column(df, "label")
    attack_type_col = _resolve_column(df, "attack_type")

    prepared = df.copy()
    prepared["dataset"] = dataset_name
    prepared["source_file"] = source_file

                                                                           
    if src_ip_col and dst_ip_col:
        prepared["src_ip"] = prepared[src_ip_col].astype(str)
        prepared["dst_ip"] = prepared[dst_ip_col].astype(str)
    elif dataset_name.startswith("nf-"):
        proto_col = "PROTOCOL" if "PROTOCOL" in prepared.columns else None
        proto_val = prepared[proto_col].astype(str) if proto_col else "x"
        src_port = pd.to_numeric(
            prepared[src_port_col], errors="coerce"
        ).fillna(0).astype(int) if src_port_col else pd.Series(0, index=prepared.index)
        dst_port = pd.to_numeric(
            prepared[dst_port_col], errors="coerce"
        ).fillna(0).astype(int) if dst_port_col else pd.Series(0, index=prepared.index)
        prepared["src_ip"] = "nf_src_" + src_port.astype(str) + "_p" + proto_val.astype(str)
        prepared["dst_ip"] = "nf_dst_" + dst_port.astype(str) + "_p" + proto_val.astype(str)
    elif dataset_name == "ton-iot":
        device = source_file.replace("Train_Test_IoT_", "").replace(".csv", "").lower()
        prepared["src_ip"] = f"device_{device}"
        prepared["dst_ip"] = "iot_gateway"
    else:
        row_ids = prepared.index.astype(str)
        prepared["src_ip"] = "src_" + row_ids
        prepared["dst_ip"] = "dst_" + row_ids

    if src_port_col:
        prepared["src_port"] = pd.to_numeric(
            prepared[src_port_col], errors="coerce"
        ).fillna(0).astype(int)
    else:
        prepared["src_port"] = 0

    if dst_port_col:
        prepared["dst_port"] = pd.to_numeric(
            prepared[dst_port_col], errors="coerce"
        ).fillna(0).astype(int)
    else:
        prepared["dst_port"] = 0

    if label_col:
        prepared["label"] = _normalize_binary_label(prepared[label_col])
    elif attack_type_col:
        prepared["label"] = _normalize_binary_label(prepared[attack_type_col])
    else:
        prepared["label"] = 0

    if attack_type_col:
        prepared["attack_type"] = prepared[attack_type_col].astype(str)
    else:
        prepared["attack_type"] = np.where(prepared["label"] > 0, "Attack", "Benign")

    return _encode_low_cardinality_categoricals(prepared)


def _is_metadata_table(df: pd.DataFrame) -> bool:
    cols = {str(c).strip().lower() for c in df.columns}
    return cols == {"feature", "description"}


def _candidate_data_roots() -> List[Path]:
    roots = [DATA_DIR]
    workspace_data = DATA_DIR.parent.parent / "data"
    if workspace_data.exists() and workspace_data != DATA_DIR:
        roots.append(workspace_data)
    return roots


def _find_dataset_files(dataset_name: str) -> List[Path]:
    cfg = DATASETS[dataset_name]
    folder = cfg.get("folder", "")
    patterns = cfg.get("patterns", ["*.csv"])

    all_files: List[Path] = []
    for root in _candidate_data_roots():
        folder_path = root / folder
        if not folder_path.exists():
            continue
        for pattern in patterns:
            all_files.extend(sorted(folder_path.glob(pattern)))

                                         
    seen = set()
    deduped: List[Path] = []
    for fp in all_files:
        key = str(fp.resolve())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(fp)
    return deduped


def _load_single_file(
    file_path: Path,
    nrows: Optional[int] = None,
    random_sample: bool = False,
) -> pd.DataFrame:
    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        return _safe_read_parquet(file_path, nrows=nrows)
    if suffix == ".csv":
        if nrows is not None and random_sample:
            return _sample_csv_random_rows(file_path, target_rows=nrows)
        return _safe_read_csv(file_path, nrows=nrows)
    raise ValueError(f"Unsupported file type: {file_path}")


def _load_dataset_uncached(dataset_name: str, max_samples: Optional[int] = None) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Load and preprocess one dataset into a standardized flow table."""
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(DATASETS.keys())}")

    files = _find_dataset_files(dataset_name)
    if not files:
        raise FileNotFoundError(
            f"No files found for dataset '{dataset_name}' under data roots: {_candidate_data_roots()}"
        )

    per_file_rows = None
    if max_samples:
        budget_files = [fp for fp in files if fp.suffix.lower() == ".parquet"]
        if not budget_files:
            budget_files = files
        per_file_rows = max(1, math.ceil(max_samples / max(1, len(budget_files))))

    parts: List[pd.DataFrame] = []
    for fp in files:
        if fp.suffix.lower() not in {".csv", ".parquet"}:
            continue

        chunk = _load_single_file(
            fp,
            nrows=per_file_rows,
            random_sample=per_file_rows is not None and fp.suffix.lower() == ".csv",
        )
        if chunk.empty or _is_metadata_table(chunk):
            continue

        prepared = _prepare_standard_columns(chunk, dataset_name, fp.name)
        parts.append(prepared)

    if not parts:
        raise ValueError(f"Dataset '{dataset_name}' did not produce any usable rows.")

    df = pd.concat(parts, ignore_index=True)
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)

    return df, DATASET_COLUMNS[dataset_name]


@lru_cache(maxsize=24)
def _load_dataset_cached(dataset_name: str, max_samples: int) -> Tuple[pd.DataFrame, Dict[str, str]]:
    return _load_dataset_uncached(dataset_name, max_samples=max_samples)


def load_dataset(dataset_name: str, max_samples: Optional[int] = None) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Load and preprocess one dataset into a standardized flow table.

    Uses a small in-memory cache for frequently requested sampled views to
    keep dashboard interactions responsive.
    """
    if max_samples is not None:
        max_samples = int(max_samples)

    if max_samples is not None and 0 < max_samples <= CACHEABLE_MAX_SAMPLES:
        df, columns = _load_dataset_cached(dataset_name, max_samples)
    else:
        df, columns = _load_dataset_uncached(dataset_name, max_samples=max_samples)

                                                                        
    return df.copy(deep=False), dict(columns)


def get_numeric_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return numeric feature columns excluding graph keys and labels."""
    excluded = set(STANDARD_COLUMNS)
    numeric_cols: List[str] = []
    for col in df.columns:
        if col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
    return numeric_cols


def align_common_features(
    dataset_frames: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, pd.DataFrame], List[str], StandardScaler]:
    """Align datasets to their common numeric feature set and scale globally."""
    if not dataset_frames:
        raise ValueError("No datasets provided for feature alignment.")

    common_features: Optional[set] = None
    for df in dataset_frames.values():
        features = set(get_numeric_feature_columns(df))
        common_features = features if common_features is None else common_features.intersection(features)

    common_feature_list = sorted(common_features or [])
    if not common_feature_list:
        raise ValueError("No common numeric features found across datasets.")

    scaler = StandardScaler()
    merged_matrix = pd.concat(
        [
            frame[common_feature_list].apply(pd.to_numeric, errors="coerce").fillna(0)
            for frame in dataset_frames.values()
        ],
        axis=0,
        ignore_index=True,
    )
    scaler.fit(merged_matrix.values.astype(np.float32))

    aligned: Dict[str, pd.DataFrame] = {}
    for name, frame in dataset_frames.items():
        out = frame.copy()
        matrix = out[common_feature_list].apply(pd.to_numeric, errors="coerce").fillna(0).values
        scaled = scaler.transform(matrix.astype(np.float32))
        scaled_df = pd.DataFrame(
            scaled.astype(np.float32),
            columns=common_feature_list,
            index=out.index,
        )
        for col in common_feature_list:
            out[col] = scaled_df[col]
        aligned[name] = out

    return aligned, common_feature_list, scaler


def load_merged_binary_dataset(
    dataset_names: Iterable[str],
    max_samples_per_dataset: int = 50000,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Load multiple datasets, align common features, and return merged binary data."""
    dataset_names = list(dataset_names)
    if not dataset_names:
        raise ValueError("At least one dataset is required.")

    frames: Dict[str, pd.DataFrame] = {}
    for name in dataset_names:
        frame, _ = load_dataset(name, max_samples=max_samples_per_dataset)
        frames[name] = frame

    aligned_frames, common_features, scaler = align_common_features(frames)
    merged = pd.concat([aligned_frames[name] for name in dataset_names], ignore_index=True)

    metadata = {
        "datasets": dataset_names,
        "common_features": common_features,
        "num_common_features": len(common_features),
        "num_rows": int(len(merged)),
        "scaler": scaler,
    }
    return merged, metadata


@lru_cache(maxsize=16)
def _get_dataset_info_cached(dataset_name: str, include_sample: bool = False) -> Dict[str, object]:
    """Return lightweight metadata for one dataset."""
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    config = DATASETS[dataset_name]
    files = _find_dataset_files(dataset_name)

    info: Dict[str, object] = {
        "name": config["name"],
        "description": config["description"],
        "attack_types": config.get("attack_types", []),
        "available": len(files) > 0,
        "num_files": len(files),
        "files": [str(fp.relative_to(fp.parents[1])) for fp in files[:20]],
        "estimated_total_flows": config.get("total_flows", 0),
        "columns": [],
        "sample_rows": 0,
        "sample_attack_ratio": 0.0,
        "numeric_feature_count": 0,
    }

    if include_sample and files:
        sample_df = _load_single_file(files[0], nrows=2000)
        if not sample_df.empty and not _is_metadata_table(sample_df):
            standardized = _prepare_standard_columns(sample_df, dataset_name, files[0].name)
            info["columns"] = list(standardized.columns)
            info["sample_rows"] = int(len(standardized))
            info["sample_attack_ratio"] = float(standardized["label"].mean())
            info["numeric_feature_count"] = int(len(get_numeric_feature_columns(standardized)))
        else:
            info["columns"] = list(sample_df.columns)
            info["sample_rows"] = int(len(sample_df))

    return info


def get_dataset_info(dataset_name: str, include_sample: bool = False) -> Dict[str, object]:
    """Return metadata for one dataset; include_sample can be expensive."""
    return dict(_get_dataset_info_cached(dataset_name, include_sample=include_sample))


def get_all_datasets_info(include_sample: bool = False) -> Dict[str, Dict[str, object]]:
    """Get metadata for all configured datasets."""
    return {name: get_dataset_info(name, include_sample=include_sample) for name in DATASETS}
