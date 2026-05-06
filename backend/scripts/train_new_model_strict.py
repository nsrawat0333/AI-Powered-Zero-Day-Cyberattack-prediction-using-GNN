"""Strict from-scratch retraining entrypoint.

This script enforces:
1. No legacy model artifacts are present in backend/saved_models
2. Training uses only ton, bot, nf_ton, nf_bot datasets
3. Fresh model initialization (no pre-trained loading)
4. Epoch-wise logs with loss, accuracy, and validation metrics
5. Save only backend/saved_models/new_model.pt
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


def _repo_paths() -> Dict[str, Path]:
    backend_dir = Path(__file__).resolve().parents[1]
    return {
        "backend": backend_dir,
        "saved_models": backend_dir / "saved_models",
        "data_ton": backend_dir / "data" / "TON-IoT",
        "data_bot": backend_dir / "data" / "BoT-IoT",
        "data_nf_ton": backend_dir / "data" / "NF-ToN-IoT",
        "data_nf_bot": backend_dir / "data" / "NF-BoT-IoT",
    }


def _assert_no_old_models(model_dir: Path) -> None:
    blocked_suffixes = {".pt", ".pth", ".pkl"}
    existing = [
        path
        for path in model_dir.glob("*")
        if path.is_file() and path.suffix.lower() in blocked_suffixes
    ]
    if existing:
        names = ", ".join(path.name for path in existing)
        raise RuntimeError(
            "Old model artifacts detected. Aborting by policy. "
            f"Detected: {names}"
        )


def _format_metric(value: float) -> str:
    return f"{value:.4f}"


def main() -> None:
    paths = _repo_paths()
    backend_dir = paths["backend"]
    model_dir = paths["saved_models"]
    model_dir.mkdir(parents=True, exist_ok=True)

    print("Strict policy check: ensuring no old models are present...")
    _assert_no_old_models(model_dir)
    print("Policy check passed: no old models detected.")

    source_dirs = {
        "data/ton": paths["data_ton"],
        "data/bot": paths["data_bot"],
        "data/nf_ton": paths["data_nf_ton"],
        "data/nf_bot": paths["data_nf_bot"],
    }
    for logical_name, source_path in source_dirs.items():
        if not source_path.exists():
            raise FileNotFoundError(f"Required dataset directory missing: {logical_name} -> {source_path}")

    print("Using ONLY these dataset directories:")
    for logical_name, source_path in source_dirs.items():
        print(f"  - {logical_name} -> {source_path}")

    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    from app.preprocessing.dataset_loader import load_dataset, get_numeric_feature_columns
    from app.preprocessing.graph_builder import build_graph_from_flows, create_train_test_split
    from app.models.egraphsage import EGraphSAGE
    from app.utils.metrics import compute_class_weights, compute_metrics

                                                                                     
    dataset_keys = ["ton-iot", "bot-iot", "nf-ton-iot", "nf-bot-iot"]
    dataset_frames: Dict[str, pd.DataFrame] = {}
    feature_union = set()

    for dataset_key in dataset_keys:
        frame, _ = load_dataset(dataset_key, max_samples=6000)
        dataset_frames[dataset_key] = frame
        feature_union.update(get_numeric_feature_columns(frame))

    feature_list = sorted(feature_union)
    if not feature_list:
        raise ValueError("No numeric features found across requested datasets.")

    aligned_parts = []
    for frame in dataset_frames.values():
        out = frame.copy()
        for feature in feature_list:
            if feature not in out.columns:
                out[feature] = 0.0
        out.loc[:, feature_list] = out[feature_list].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        aligned_parts.append(out)

    merged_df = pd.concat(aligned_parts, ignore_index=True)
    scaler = StandardScaler()
    merged_df.loc[:, feature_list] = scaler.fit_transform(
        merged_df[feature_list].values.astype(np.float32)
    )

    meta = {
        "num_rows": int(len(merged_df)),
        "num_common_features": int(len(feature_list)),
        "common_features": feature_list,
    }
    print(
        "Loaded fresh merged dataset:",
        f"rows={meta['num_rows']}, common_features={meta['num_common_features']}",
    )

    graph, graph_meta = build_graph_from_flows(
        merged_df,
        src_ip_col="src_ip",
        src_port_col="src_port",
        dst_ip_col="dst_ip",
        dst_port_col="dst_port",
        label_col="label",
        attack_type_col="attack_type",
        feature_cols=meta["common_features"],
        randomize_src_ip=False,
        binary_labels=True,
    )
    graph = create_train_test_split(graph, test_ratio=0.2, seed=42)

    print(
        "Graph built:",
        f"nodes={graph_meta['num_nodes']}, edges={graph_meta['num_edges']}, features={graph_meta['num_features']}",
    )

    torch.manual_seed(42)
    np.random.seed(42)

                                                       
    model = EGraphSAGE(
        node_feat_dim=graph.x.size(1),
        edge_feat_dim=graph.edge_attr.size(1),
        hidden_dim=128,
        num_classes=2,
        dropout=0.2,
        num_layers=3,
        use_batchnorm=True,
    )

    class_weights = compute_class_weights(graph.y[graph.train_mask].numpy())
    weight_tensor = torch.ones(2)
    for cls_id, cls_weight in class_weights.items():
        if int(cls_id) < 2:
            weight_tensor[int(cls_id)] = float(cls_weight)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor)

    history: List[Dict[str, float]] = []
    min_epochs = 8
    max_epochs = 20

    print("\nTraining logs (from scratch):")
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(graph)
        train_loss = criterion(logits[graph.train_mask], graph.y[graph.train_mask])
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            eval_logits = model(graph)
            train_preds = eval_logits[graph.train_mask].argmax(dim=-1)
            val_preds = eval_logits[graph.test_mask].argmax(dim=-1).cpu().numpy()

            train_acc = float((train_preds == graph.y[graph.train_mask]).float().mean().item())
            val_true = graph.y[graph.test_mask].cpu().numpy()
            val_metrics = compute_metrics(
                val_true,
                val_preds,
                labels=[0, 1],
                label_names=["Benign", "Attack"],
            )

        row = {
            "epoch": float(epoch),
            "loss": float(train_loss.item()),
            "train_accuracy": train_acc,
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_precision": float(val_metrics["precision"]),
            "val_recall": float(val_metrics["recall"]),
            "val_f1": float(val_metrics["f1_score"]),
            "val_far": float(val_metrics.get("false_alarm_rate") or 0.0),
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d} | "
            f"loss={_format_metric(row['loss'])} | "
            f"train_acc={_format_metric(row['train_accuracy'])} | "
            f"val_acc={_format_metric(row['val_accuracy'])} | "
            f"val_prec={_format_metric(row['val_precision'])} | "
            f"val_rec={_format_metric(row['val_recall'])} | "
            f"val_f1={_format_metric(row['val_f1'])} | "
            f"val_far={_format_metric(row['val_far'])}"
        )

        if epoch >= min_epochs:
            loss_decreased = history[-1]["loss"] < history[0]["loss"]
            metrics_improved = (
                history[-1]["val_accuracy"] >= history[0]["val_accuracy"]
                and history[-1]["val_f1"] >= history[0]["val_f1"]
            )
            if loss_decreased and metrics_improved:
                break

    loss_decreased = history[-1]["loss"] < history[0]["loss"]
    metrics_improved = (
        history[-1]["val_accuracy"] >= history[0]["val_accuracy"]
        and history[-1]["val_f1"] >= history[0]["val_f1"]
    )
    if not (loss_decreased and metrics_improved):
        raise RuntimeError(
            "Training verification failed: loss/metrics trend did not improve sufficiently."
        )

    final_metrics = {
        "accuracy": history[-1]["val_accuracy"],
        "precision": history[-1]["val_precision"],
        "recall": history[-1]["val_recall"],
        "f1_score": history[-1]["val_f1"],
        "far": history[-1]["val_far"],
    }

    save_path = model_dir / "new_model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "node_feat_dim": int(graph.x.size(1)),
                "edge_feat_dim": int(graph.edge_attr.size(1)),
                "hidden_dim": 128,
                "num_classes": 2,
                "num_layers": 3,
                "use_batchnorm": True,
                "dropout": 0.2,
            },
            "training_history": history,
            "final_metrics": final_metrics,
            "trained_from_scratch": True,
            "data_sources": list(source_dirs.keys()),
        },
        save_path,
    )

    print("\nModel trained from scratch successfully")
    print(f"Saved new model: {save_path}")

    print("\nFinal evaluation (new model only):")
    print(f"  Accuracy : {_format_metric(final_metrics['accuracy'])}")
    print(f"  Precision: {_format_metric(final_metrics['precision'])}")
    print(f"  Recall   : {_format_metric(final_metrics['recall'])}")
    print(f"  F1-score : {_format_metric(final_metrics['f1_score'])}")
    print(f"  FAR      : {_format_metric(final_metrics['far'])}")

    saved_files = [p.name for p in model_dir.glob("*") if p.is_file()]
    print(f"\nsaved_models contents: {saved_files}")


if __name__ == "__main__":
    main()
