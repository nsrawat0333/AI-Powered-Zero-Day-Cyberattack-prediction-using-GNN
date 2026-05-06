"""Training utilities for full-batch and sampled E-GraphSAGE optimization."""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_curve
from torch_geometric.data import Data

from app.utils.metrics import compute_metrics


def _evaluate_accuracy(model: torch.nn.Module, data: Data, mask: torch.Tensor) -> float:
    if mask is None or int(mask.sum()) == 0:
        return 0.0

    model.eval()
    with torch.no_grad():
        logits = model(data)
        preds = logits[mask].argmax(dim=-1)
        acc = (preds == data.y[mask]).float().mean().item()
    return float(acc)


def _evaluate_mask_metrics_thresholded(
    model: torch.nn.Module,
    data: Data,
    mask: torch.Tensor,
    threshold: float = 0.5,
    label_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Evaluate with a specific probability threshold instead of argmax."""
    if mask is None or int(mask.sum()) == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "false_alarm_rate": 0.0,
        }

    model.eval()
    with torch.no_grad():
        logits = model(data)
        probs = torch.softmax(logits[mask], dim=-1)[:, 1].detach().cpu().numpy()
        y_true = data.y[mask].detach().cpu().numpy()

    preds = (probs >= threshold).astype(int)

    labels = None
    if label_names:
        labels = list(range(len(label_names)))

    metrics = compute_metrics(y_true, preds, labels=labels, label_names=label_names)
    return {
        "accuracy": float(metrics.get("accuracy", 0.0)),
        "precision": float(metrics.get("precision", 0.0)),
        "recall": float(metrics.get("recall", 0.0)),
        "f1_score": float(metrics.get("f1_score", 0.0)),
        "false_alarm_rate": float(metrics.get("false_alarm_rate", 0.0) or 0.0),
    }


def _normalize_vector(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    vmin = float(values.min())
    vmax = float(values.max())
    if vmax - vmin < 1e-12:
        return np.ones_like(values, dtype=np.float64)
    return (values - vmin) / (vmax - vmin)


def _build_node_to_edges(edge_index: torch.Tensor, num_nodes: int) -> List[List[int]]:
    rows = edge_index[0].cpu().numpy()
    cols = edge_index[1].cpu().numpy()
    node_to_edges: List[List[int]] = [[] for _ in range(num_nodes)]

    for edge_id, (src, dst) in enumerate(zip(rows, cols)):
        node_to_edges[int(src)].append(edge_id)
        node_to_edges[int(dst)].append(edge_id)

    return node_to_edges


def _build_edge_importance_scores(data: Data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build edge-level importance from feature magnitude + endpoint degree."""
    rows = data.edge_index[0].cpu().numpy()
    cols = data.edge_index[1].cpu().numpy()

    node_degree = np.zeros(data.x.size(0), dtype=np.float64)
    np.add.at(node_degree, rows, 1)
    np.add.at(node_degree, cols, 1)

    edge_attr = data.edge_attr.detach().cpu().numpy()
    feature_strength = np.mean(np.abs(edge_attr), axis=1)
    degree_strength = (node_degree[rows] + node_degree[cols]) / 2.0

    feature_strength = _normalize_vector(feature_strength)
    degree_strength = _normalize_vector(degree_strength)
    combined = 0.55 * feature_strength + 0.45 * degree_strength

    critical_cutoff = np.quantile(combined, 0.90)
    critical_edges = np.where(combined >= critical_cutoff)[0]
    return node_degree, combined, critical_edges


def _expand_neighborhood(
    seed_edges: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    node_to_edges: List[List[int]],
    hops: int,
    neighbors_per_hop: int,
    rng: np.random.Generator,
    edge_weights: Optional[np.ndarray] = None,
    non_uniform: bool = False,
    preserve_top_k: int = 2,
) -> List[int]:
    sampled_edges = set(int(e) for e in seed_edges.tolist())

    frontier_nodes = set(rows[seed_edges].tolist())
    frontier_nodes.update(cols[seed_edges].tolist())
    visited_nodes = set(frontier_nodes)

    for _ in range(hops):
        new_nodes = set()
        for node in frontier_nodes:
            incident = node_to_edges[int(node)]
            if not incident:
                continue

            if len(incident) <= neighbors_per_hop:
                chosen = incident
            else:
                chosen_arr = np.array(incident, dtype=np.int64)
                top_keep = np.array([], dtype=np.int64)
                if edge_weights is not None and preserve_top_k > 0:
                    local_scores = edge_weights[chosen_arr]
                    top_idx = np.argsort(local_scores)[-min(preserve_top_k, len(chosen_arr)):]
                    top_keep = chosen_arr[top_idx]

                remaining = np.setdiff1d(chosen_arr, top_keep, assume_unique=False)
                sample_count = max(0, neighbors_per_hop - len(top_keep))

                sampled = np.array([], dtype=np.int64)
                if sample_count > 0 and len(remaining) > 0:
                    if non_uniform and edge_weights is not None:
                        local_w = edge_weights[remaining]
                        local_w = np.clip(local_w, 1e-12, None)
                        local_w = local_w / local_w.sum()
                        sampled = rng.choice(
                            remaining,
                            size=min(sample_count, len(remaining)),
                            replace=False,
                            p=local_w,
                        )
                    else:
                        sampled = rng.choice(
                            remaining,
                            size=min(sample_count, len(remaining)),
                            replace=False,
                        )

                if len(top_keep) > 0:
                    chosen = np.unique(np.concatenate([top_keep, sampled])).tolist()
                else:
                    chosen = sampled.tolist()

                if not chosen:
                    chosen = chosen_arr[:neighbors_per_hop].tolist()

            for edge_id in chosen:
                edge_id = int(edge_id)
                sampled_edges.add(edge_id)
                src = int(rows[edge_id])
                dst = int(cols[edge_id])
                if src not in visited_nodes:
                    new_nodes.add(src)
                if dst not in visited_nodes:
                    new_nodes.add(dst)

        if not new_nodes:
            break
        visited_nodes.update(new_nodes)
        frontier_nodes = new_nodes

    return sorted(sampled_edges)


def _ensure_class_coverage(
    sampled_seed: np.ndarray,
    train_edge_indices: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    min_edges_per_missing_class: int,
) -> np.ndarray:
    """Ensure each training class appears in sampled seed edges."""
    sampled_seed = np.asarray(sampled_seed, dtype=np.int64)
    if sampled_seed.size == 0:
        return sampled_seed

    present_classes = set(labels[sampled_seed].tolist())
    expected_classes = set(labels[train_edge_indices].tolist())

    additions = []
    for cls in expected_classes:
        if cls in present_classes:
            continue
        cls_pool = train_edge_indices[labels[train_edge_indices] == cls]
        if cls_pool.size == 0:
            continue
        take = min(int(min_edges_per_missing_class), int(cls_pool.size))
        picked = rng.choice(cls_pool, size=take, replace=False)
        additions.append(np.asarray(picked, dtype=np.int64))

    if additions:
        sampled_seed = np.unique(np.concatenate([sampled_seed, *additions]))
    return sampled_seed


def _focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    gamma: float = 2.0,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)

    target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

    alpha = 1.0
    if class_weights is not None:
        alpha = class_weights[targets]

    loss = -alpha * ((1.0 - target_probs).pow(gamma)) * target_log_probs
    return loss.mean()


def _compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: Optional[torch.Tensor],
    loss_name: str,
    focal_gamma: float,
) -> torch.Tensor:
    if loss_name == "focal":
        return _focal_loss(logits, targets, class_weights=class_weights, gamma=focal_gamma)
    return F.cross_entropy(logits, targets, weight=class_weights)


def _edge_sampling_probabilities(
    data: Data,
    train_edge_indices: np.ndarray,
    mode: str,
    edge_importance: np.ndarray,
) -> Optional[np.ndarray]:
    if mode != "non_uniform":
        return None

    labels = data.y.cpu().numpy()
    sampled_labels = labels[train_edge_indices]
    class_counts = np.bincount(sampled_labels, minlength=max(int(labels.max()) + 1, 2)).astype(np.float64)
    class_priors = class_counts / max(class_counts.sum(), 1.0)

                                                                                  
    class_balance = np.power(1.0 / np.clip(class_priors, 1e-6, None), 0.35)
    class_balance = class_balance / max(np.mean(class_balance[class_balance > 0]), 1e-12)

    class_factor = class_balance[sampled_labels]
    edge_factor = 0.25 + 0.75 * edge_importance[train_edge_indices]

    weights = class_factor * edge_factor
    weights = np.clip(weights, 1e-12, None)
    return weights / weights.sum()


def optimize_binary_threshold(
    y_true: np.ndarray,
    positive_probs: np.ndarray,
    objective: str = "f1",
    max_curve_points: int = 300,
) -> Dict[str, object]:
    """Select a binary decision threshold using PR-curve statistics."""
    y_true = np.asarray(y_true).astype(int)
    positive_probs = np.asarray(positive_probs).astype(np.float64)

    if len(np.unique(y_true)) < 2:
        return {
            "best_threshold": 0.5,
            "best_score": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "objective": objective,
            "pr_curve": [
                {"precision": 0.0, "recall": 0.0},
                {"precision": 1.0, "recall": 1.0},
            ],
        }

    precision, recall, thresholds = precision_recall_curve(y_true, positive_probs)
    if thresholds.size == 0:
        return {
            "best_threshold": 0.5,
            "best_score": 0.0,
            "precision": float(precision[-1]),
            "recall": float(recall[-1]),
            "objective": objective,
            "pr_curve": [
                {"precision": float(p), "recall": float(r)}
                for p, r in zip(precision.tolist(), recall.tolist())
            ],
        }

    if objective == "recall":
        objective_values = recall[:-1]
    else:
        objective_values = (2.0 * precision[:-1] * recall[:-1]) / (
            precision[:-1] + recall[:-1] + 1e-12
        )

    best_idx = int(np.argmax(objective_values))
    best_threshold = float(thresholds[best_idx])

    if len(precision) > max_curve_points:
        keep_idx = np.linspace(0, len(precision) - 1, num=max_curve_points, dtype=int)
    else:
        keep_idx = np.arange(len(precision), dtype=int)

    pr_curve = [
        {"precision": float(precision[i]), "recall": float(recall[i])}
        for i in keep_idx
    ]

    return {
        "best_threshold": best_threshold,
        "best_score": float(objective_values[best_idx]),
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
        "objective": objective,
        "pr_curve": pr_curve,
    }


def _evaluate_binary_logits(
    logits: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    test_mask: torch.Tensor,
    threshold_tuning: bool,
    threshold_objective: str,
    label_names: Optional[List[str]] = None,
) -> Tuple[Dict[str, object], float]:
    probs_pos = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
    labels = y.detach().cpu().numpy().astype(int)
    train_idx = train_mask.detach().cpu().numpy()
    test_idx = test_mask.detach().cpu().numpy()

    threshold_info = {
        "best_threshold": 0.5,
        "best_score": 0.0,
        "objective": threshold_objective,
        "pr_curve": [],
    }
    if threshold_tuning:
        threshold_info = optimize_binary_threshold(
            labels[train_idx],
            probs_pos[train_idx],
            objective=threshold_objective,
        )

    threshold = float(threshold_info["best_threshold"])
    preds = (probs_pos[test_idx] >= threshold).astype(int)
    target_names = label_names or ["Benign", "Attack"]
    metrics = compute_metrics(
        labels[test_idx],
        preds,
        labels=[0, 1],
        label_names=target_names,
    )
    metrics["optimized_threshold"] = threshold
    metrics["threshold_objective"] = threshold_objective
    metrics["validation_objective_score"] = float(threshold_info.get("best_score", 0.0))
    metrics["pr_curve"] = threshold_info.get("pr_curve", [])
    return metrics, threshold


def _class_distribution(y: torch.Tensor) -> Dict[int, int]:
    y_np = y.detach().cpu().numpy().astype(int)
    unique, counts = np.unique(y_np, return_counts=True)
    return {int(k): int(v) for k, v in zip(unique.tolist(), counts.tolist())}


def _build_subgraph(
    data: Data,
    sampled_edge_ids: List[int],
    seed_edge_ids: np.ndarray,
) -> Tuple[Data, torch.Tensor]:
    edge_ids = torch.tensor(sampled_edge_ids, dtype=torch.long)
    sub_edge_index = data.edge_index[:, edge_ids]
    sub_edge_attr = data.edge_attr[edge_ids]
    sub_y = data.y[edge_ids]

    unique_nodes = torch.unique(sub_edge_index.reshape(-1))
    node_map = torch.full((data.x.size(0),), -1, dtype=torch.long)
    node_map[unique_nodes] = torch.arange(unique_nodes.size(0), dtype=torch.long)

    remapped_edge_index = node_map[sub_edge_index]
    sub_x = data.x[unique_nodes]

    sub_data = Data(
        x=sub_x,
        edge_index=remapped_edge_index,
        edge_attr=sub_edge_attr,
        y=sub_y,
    )

    seed_set = set(int(e) for e in seed_edge_ids.tolist())
    seed_mask = torch.tensor([int(e) in seed_set for e in sampled_edge_ids], dtype=torch.bool)
    return sub_data, seed_mask


def train_egraphsage(
    model: torch.nn.Module,
    data: Data,
    epochs: int,
    learning_rate: float,
    class_weights: Optional[torch.Tensor] = None,
    sampling_mode: str = "none",
    neighbors_per_hop: int = 12,
    hops: int = 2,
    seed_edges_per_batch: int = 2048,
    seed: int = 42,
    loss_name: str = "cross_entropy",
    focal_gamma: float = 2.0,
    threshold_tuning: bool = True,
    threshold_objective: str = "f1",
    min_seeds_per_missing_class: int = 8,
    preserve_top_k: int = 2,
    label_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Train model and return history with runtime diagnostics."""
    if sampling_mode not in {"none", "uniform", "non_uniform"}:
        raise ValueError("sampling_mode must be one of: none, uniform, non_uniform")

    rng = np.random.default_rng(seed)
    train_mask = data.train_mask if hasattr(data, "train_mask") else torch.ones(data.edge_index.size(1), dtype=torch.bool)
    test_mask = data.test_mask if hasattr(data, "test_mask") else torch.zeros(data.edge_index.size(1), dtype=torch.bool)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = []
    epoch_times = []

    if sampling_mode == "none":
        for epoch in range(epochs):
            t0 = time.perf_counter()
            model.train()
            optimizer.zero_grad()

            logits = model(data)
            loss = _compute_loss(
                logits[train_mask],
                data.y[train_mask],
                class_weights=class_weights,
                loss_name=loss_name,
                focal_gamma=focal_gamma,
            )
            loss.backward()
            optimizer.step()

            train_preds = logits[train_mask].argmax(dim=-1)
            train_acc = (train_preds == data.y[train_mask]).float().mean().item()
            test_metrics = _evaluate_mask_metrics_thresholded(model, data, test_mask, threshold=0.5, label_names=label_names)

            epoch_time = time.perf_counter() - t0
            epoch_times.append(epoch_time)
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": float(loss.item()),
                    "train_accuracy": float(train_acc),
                    "test_accuracy": float(test_metrics["accuracy"]),
                    "test_precision": float(test_metrics["precision"]),
                    "test_recall": float(test_metrics["recall"]),
                    "test_f1": float(test_metrics["f1_score"]),
                    "epoch_time_sec": float(epoch_time),
                }
            )
    else:
        train_edge_indices = torch.where(train_mask)[0].cpu().numpy()
        train_labels = data.y.cpu().numpy().astype(int)
        rows = data.edge_index[0].cpu().numpy()
        cols = data.edge_index[1].cpu().numpy()
        node_to_edges = _build_node_to_edges(data.edge_index, data.x.size(0))

        _, edge_importance, _ = _build_edge_importance_scores(data)
        edge_weights = edge_importance
        train_probs = _edge_sampling_probabilities(
            data,
            train_edge_indices,
            sampling_mode,
            edge_importance=edge_importance,
        )

        batches_per_epoch = max(1, math.ceil(len(train_edge_indices) / max(seed_edges_per_batch, 1)))

        for epoch in range(epochs):
            t0 = time.perf_counter()
            model.train()

            epoch_loss = 0.0
            correct = 0
            seen = 0

            if sampling_mode == "uniform":
                shuffled = train_edge_indices.copy()
                rng.shuffle(shuffled)
            else:
                shuffled = train_edge_indices

            for batch_idx in range(batches_per_epoch):
                if sampling_mode == "non_uniform" and train_probs is not None:
                    n_take = min(seed_edges_per_batch, len(train_edge_indices))
                    sampled_seed = rng.choice(
                        train_edge_indices,
                        size=n_take,
                        replace=len(train_edge_indices) < n_take,
                        p=train_probs,
                    )
                    sampled_seed = np.unique(sampled_seed)
                    sampled_seed = _ensure_class_coverage(
                        sampled_seed,
                        train_edge_indices,
                        train_labels,
                        rng,
                        min_edges_per_missing_class=min_seeds_per_missing_class,
                    )
                else:
                    start = batch_idx * seed_edges_per_batch
                    stop = min((batch_idx + 1) * seed_edges_per_batch, len(shuffled))
                    sampled_seed = shuffled[start:stop]

                if sampled_seed.size == 0:
                    continue

                sampled_edges = _expand_neighborhood(
                    sampled_seed,
                    rows,
                    cols,
                    node_to_edges,
                    hops=hops,
                    neighbors_per_hop=neighbors_per_hop,
                    rng=rng,
                    edge_weights=edge_weights,
                    non_uniform=(sampling_mode == "non_uniform"),
                    preserve_top_k=preserve_top_k,
                )

                sub_data, seed_mask = _build_subgraph(data, sampled_edges, sampled_seed)

                optimizer.zero_grad()
                sub_logits = model(sub_data)
                loss = _compute_loss(
                    sub_logits[seed_mask],
                    sub_data.y[seed_mask],
                    class_weights=class_weights,
                    loss_name=loss_name,
                    focal_gamma=focal_gamma,
                )
                loss.backward()
                optimizer.step()

                preds = sub_logits[seed_mask].argmax(dim=-1)
                correct += int((preds == sub_data.y[seed_mask]).sum().item())
                seen += int(seed_mask.sum().item())
                epoch_loss += float(loss.item())

            train_acc = float(correct / max(seen, 1))
            test_metrics = _evaluate_mask_metrics_thresholded(model, data, test_mask, threshold=0.5, label_names=label_names)
            epoch_time = time.perf_counter() - t0
            epoch_times.append(epoch_time)
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": float(epoch_loss / max(batches_per_epoch, 1)),
                    "train_accuracy": train_acc,
                    "test_accuracy": float(test_metrics["accuracy"]),
                    "test_precision": float(test_metrics["precision"]),
                    "test_recall": float(test_metrics["recall"]),
                    "test_f1": float(test_metrics["f1_score"]),
                    "epoch_time_sec": float(epoch_time),
                }
            )

    model.eval()
    with torch.no_grad():
        final_logits = model(data)

    if model.num_classes == 2:
        final_metrics, best_threshold = _evaluate_binary_logits(
            final_logits,
            data.y,
            train_mask=train_mask,
            test_mask=test_mask,
            threshold_tuning=threshold_tuning,
            threshold_objective=threshold_objective,
            label_names=label_names,
        )
    else:
        final_preds = final_logits[test_mask].argmax(dim=-1).detach().cpu().numpy()
        final_true = data.y[test_mask].detach().cpu().numpy()
        final_metrics = compute_metrics(final_true, final_preds, label_names=label_names)
        best_threshold = 0.5

    runtime = {
        "sampling_mode": sampling_mode,
        "total_time_sec": float(sum(epoch_times)),
        "avg_epoch_time_sec": float(np.mean(epoch_times) if epoch_times else 0.0),
        "max_epoch_time_sec": float(np.max(epoch_times) if epoch_times else 0.0),
        "min_epoch_time_sec": float(np.min(epoch_times) if epoch_times else 0.0),
        "loss_name": loss_name,
    }

    return {
        "history": history,
        "runtime": runtime,
        "evaluation": {
            "metrics": final_metrics,
            "best_threshold": float(best_threshold),
        },
        "class_distribution": _class_distribution(data.y),
    }


def compare_sampling_runtime(
    model_factory: Callable[[], torch.nn.Module],
    data: Data,
    epochs: int,
    learning_rate: float,
    class_weights: Optional[torch.Tensor] = None,
    neighbors_per_hop: int = 12,
    hops: int = 2,
    seed_edges_per_batch: int = 2048,
    loss_name: str = "cross_entropy",
    focal_gamma: float = 2.0,
    threshold_tuning: bool = True,
    threshold_objective: str = "f1",
    min_seeds_per_missing_class: int = 8,
    preserve_top_k: int = 2,
    label_names: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Benchmark runtime across full-batch, uniform, and non-uniform sampling."""
    results: Dict[str, Dict[str, float]] = {}

    for mode in ("none", "uniform", "non_uniform"):
        model = model_factory()
        trained = train_egraphsage(
            model=model,
            data=data,
            epochs=epochs,
            learning_rate=learning_rate,
            class_weights=class_weights,
            sampling_mode=mode,
            neighbors_per_hop=neighbors_per_hop,
            hops=hops,
            seed_edges_per_batch=seed_edges_per_batch,
            seed=42,
            loss_name=loss_name,
            focal_gamma=focal_gamma,
            threshold_tuning=threshold_tuning,
            threshold_objective=threshold_objective,
            min_seeds_per_missing_class=min_seeds_per_missing_class,
            preserve_top_k=preserve_top_k,
            label_names=label_names,
        )
        history = trained["history"]
        runtime = trained["runtime"]
        final_metrics = trained.get("evaluation", {}).get("metrics", {})
        final_test_acc = final_metrics.get("accuracy", history[-1]["test_accuracy"] if history else 0.0)
        results[mode] = {
            "total_time_sec": float(runtime["total_time_sec"]),
            "avg_epoch_time_sec": float(runtime["avg_epoch_time_sec"]),
            "final_test_accuracy": float(final_test_acc),
            "final_test_precision": float(final_metrics.get("precision", 0.0)),
            "final_test_recall": float(final_metrics.get("recall", 0.0)),
            "final_test_f1": float(final_metrics.get("f1_score", 0.0)),
            "best_threshold": float(trained.get("evaluation", {}).get("best_threshold", 0.5)),
        }

    baseline = max(results["none"]["total_time_sec"], 1e-12)
    for mode, payload in results.items():
        payload["speedup_vs_full_batch"] = float(baseline / max(payload["total_time_sec"], 1e-12))

    return results
