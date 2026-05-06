"""Paper-oriented benchmarking utilities for E-GraphSAGE IoT IDS."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from app.config import DATASETS
from app.models.egraphsage import EGraphSAGE
from app.models.training_utils import compare_sampling_runtime, train_egraphsage
from app.preprocessing.dataset_loader import load_dataset
from app.preprocessing.graph_builder import build_graph_from_flows, create_train_test_split
from app.utils.metrics import compute_class_weights

PAPER_TARGETS: Dict[str, Dict[str, float]] = {
    "nf-bot-iot": {"accuracy": 0.9357, "f1_score": 0.97},
    "nf-ton-iot": {"accuracy": 0.9969, "f1_score": 1.00},
    "bot-iot": {"accuracy": 0.9999},
    "ton-iot": {"accuracy": 0.97},
}


def _train_single_dataset(
    dataset_name: str,
    classification: str,
    epochs: int,
    max_samples: int,
    learning_rate: float,
    hidden_dim: int,
    sampling_mode: str,
    neighbors_per_hop: int,
    hops: int,
    seed_edges_per_batch: int,
    min_seeds_per_missing_class: int,
    preserve_top_k: int,
    loss_name: str,
    focal_gamma: float,
    threshold_tuning: bool,
    threshold_objective: str,
    num_layers: int,
    use_batchnorm: bool,
    dropout: float,
    runtime_compare: bool,
    runtime_compare_epochs: int,
) -> Dict[str, object]:
    df, columns = load_dataset(dataset_name, max_samples=max_samples)

    label_col = columns["label"]
    attack_type_col = columns.get("attack_type")
    if classification == "multi" and attack_type_col:
        label_col = attack_type_col

    data, metadata = build_graph_from_flows(
        df,
        src_ip_col=columns["src_ip"],
        src_port_col=columns["src_port"],
        dst_ip_col=columns["dst_ip"],
        dst_port_col=columns["dst_port"],
        label_col=label_col,
        attack_type_col=attack_type_col,
        max_flows=max_samples,
        randomize_src_ip=False,
        binary_labels=(classification == "binary"),
    )
    data = create_train_test_split(data, test_ratio=0.2)

    unique_classes = len(torch.unique(data.y))
    num_classes = max(2, unique_classes) if classification == "binary" else unique_classes
    class_weights = compute_class_weights(data.y[data.train_mask].numpy())
    weight_tensor = torch.ones(num_classes)
    for cls, value in class_weights.items():
        if cls < num_classes:
            weight_tensor[cls] = value

    model = EGraphSAGE(
        node_feat_dim=data.x.size(1),
        edge_feat_dim=data.edge_attr.size(1),
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        dropout=dropout,
        num_layers=num_layers,
        use_batchnorm=use_batchnorm,
    )

    if classification == "binary":
        label_names: Optional[List[str]] = ["Benign", "Attack"]
    else:
        label_names = metadata.get("label_names") or metadata.get("attack_type_names")

    training_output = train_egraphsage(
        model=model,
        data=data,
        epochs=epochs,
        learning_rate=learning_rate,
        class_weights=weight_tensor,
        sampling_mode=sampling_mode,
        neighbors_per_hop=neighbors_per_hop,
        hops=hops,
        seed_edges_per_batch=seed_edges_per_batch,
        loss_name=loss_name,
        focal_gamma=focal_gamma,
        threshold_tuning=threshold_tuning,
        threshold_objective=threshold_objective,
        min_seeds_per_missing_class=min_seeds_per_missing_class,
        preserve_top_k=preserve_top_k,
        label_names=label_names,
    )

    runtime_comparison = None
    if runtime_compare:
        def model_factory() -> EGraphSAGE:
            return EGraphSAGE(
                node_feat_dim=data.x.size(1),
                edge_feat_dim=data.edge_attr.size(1),
                hidden_dim=hidden_dim,
                num_classes=num_classes,
                dropout=dropout,
                num_layers=num_layers,
                use_batchnorm=use_batchnorm,
            )

        runtime_comparison = compare_sampling_runtime(
            model_factory=model_factory,
            data=data,
            epochs=max(1, runtime_compare_epochs),
            learning_rate=learning_rate,
            class_weights=weight_tensor,
            neighbors_per_hop=neighbors_per_hop,
            hops=hops,
            seed_edges_per_batch=seed_edges_per_batch,
            loss_name=loss_name,
            focal_gamma=focal_gamma,
            threshold_tuning=threshold_tuning,
            threshold_objective=threshold_objective,
            min_seeds_per_missing_class=min_seeds_per_missing_class,
            preserve_top_k=preserve_top_k,
            label_names=label_names,
        )

    final_eval = training_output.get("evaluation", {})
    metrics = final_eval.get("metrics", {})

    return {
        "dataset": dataset_name,
        "metrics": metrics,
        "runtime": training_output.get("runtime", {}),
        "runtime_comparison": runtime_comparison,
        "best_threshold": float(final_eval.get("best_threshold", 0.5)),
        "class_distribution": training_output.get("class_distribution", {}),
        "graph_info": {
            "num_nodes": int(metadata.get("num_nodes", 0)),
            "num_edges": int(metadata.get("num_edges", 0)),
            "num_features": int(metadata.get("num_features", 0)),
        },
    }


def run_paper_benchmark(
    datasets: List[str],
    classification: str = "binary",
    epochs: int = 3,
    max_samples: int = 12000,
    learning_rate: float = 0.001,
    hidden_dim: int = 128,
    sampling_mode: str = "non_uniform",
    neighbors_per_hop: int = 12,
    hops: int = 2,
    seed_edges_per_batch: int = 1024,
    min_seeds_per_missing_class: int = 8,
    preserve_top_k: int = 2,
    loss_name: str = "focal",
    focal_gamma: float = 2.0,
    threshold_tuning: bool = True,
    threshold_objective: str = "f1",
    num_layers: int = 3,
    use_batchnorm: bool = True,
    dropout: float = 0.2,
    runtime_compare: bool = True,
    runtime_compare_epochs: int = 1,
) -> Dict[str, object]:
    dataset_results: Dict[str, Dict[str, object]] = {}
    errors: Dict[str, str] = {}

    for dataset_name in datasets:
        if dataset_name not in DATASETS:
            errors[dataset_name] = f"Unknown dataset: {dataset_name}"
            continue
        try:
            dataset_results[dataset_name] = _train_single_dataset(
                dataset_name=dataset_name,
                classification=classification,
                epochs=epochs,
                max_samples=max_samples,
                learning_rate=learning_rate,
                hidden_dim=hidden_dim,
                sampling_mode=sampling_mode,
                neighbors_per_hop=neighbors_per_hop,
                hops=hops,
                seed_edges_per_batch=seed_edges_per_batch,
                min_seeds_per_missing_class=min_seeds_per_missing_class,
                preserve_top_k=preserve_top_k,
                loss_name=loss_name,
                focal_gamma=focal_gamma,
                threshold_tuning=threshold_tuning,
                threshold_objective=threshold_objective,
                num_layers=num_layers,
                use_batchnorm=use_batchnorm,
                dropout=dropout,
                runtime_compare=runtime_compare,
                runtime_compare_epochs=runtime_compare_epochs,
            )
        except Exception as exc:
            errors[dataset_name] = str(exc)

    evaluation_table: List[Dict[str, object]] = []
    confusion_matrices: Dict[str, Dict[str, object]] = {}
    pr_curves: Dict[str, List[Dict[str, float]]] = {}
    f1_comparison: List[Dict[str, object]] = []
    sampling_comparison: Dict[str, Dict[str, Dict[str, float]]] = {}

    for dataset_name, payload in dataset_results.items():
        metrics = payload.get("metrics", {})
        target = PAPER_TARGETS.get(dataset_name, {})

        accuracy = float(metrics.get("accuracy", 0.0))
        precision = float(metrics.get("precision", 0.0))
        recall = float(metrics.get("recall", 0.0))
        f1_value = float(metrics.get("f1_score", 0.0))
        far = float(metrics.get("false_alarm_rate", 0.0)) if metrics.get("false_alarm_rate") is not None else None

        target_acc = target.get("accuracy")
        target_f1 = target.get("f1_score")

        row = {
            "dataset": dataset_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_value,
            "far": far,
            "target_accuracy": target_acc,
            "target_f1_score": target_f1,
            "delta_accuracy": (accuracy - target_acc) if target_acc is not None else None,
            "delta_f1_score": (f1_value - target_f1) if target_f1 is not None else None,
            "meets_accuracy_target": bool(target_acc is None or accuracy >= target_acc),
            "meets_f1_target": bool(target_f1 is None or f1_value >= target_f1),
        }
        evaluation_table.append(row)

        confusion_matrices[dataset_name] = {
            "label_names": metrics.get("label_names", ["Benign", "Attack"]),
            "matrix": metrics.get("confusion_matrix", []),
        }
        pr_curves[dataset_name] = metrics.get("pr_curve", [])

        f1_comparison.append(
            {
                "dataset": dataset_name,
                "achieved_f1": f1_value,
                "target_f1": target_f1,
            }
        )

        if payload.get("runtime_comparison"):
            sampling_comparison[dataset_name] = payload["runtime_comparison"]

    return {
        "datasets": datasets,
        "evaluation_table": evaluation_table,
        "results": dataset_results,
        "confusion_matrices": confusion_matrices,
        "pr_curves": pr_curves,
        "f1_comparison": f1_comparison,
        "sampling_comparison": sampling_comparison,
        "paper_targets": PAPER_TARGETS,
        "errors": errors,
    }
