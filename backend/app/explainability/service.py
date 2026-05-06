"""Shared explainability helpers for response enrichment."""

from __future__ import annotations

from typing import Dict, List, Optional


def resolve_label_names(model, metadata: Dict[str, object]) -> Optional[List[str]]:
    if getattr(model, "num_classes", 2) == 2:
        return ["Benign", "Attack"]
    return metadata.get("label_names") or metadata.get("attack_type_names")


def enrich_explanation_payload(
    explanation: Dict[str, object],
    metadata: Dict[str, object],
    model,
    data,
    edge_idx: int,
) -> Dict[str, object]:
    """Attach feature/node labels and class names to explanation payload."""
    feature_names = metadata.get("feature_names", [])
    node_labels = metadata.get("node_labels", {})
    label_names = resolve_label_names(model, metadata)

    for feature_item in explanation.get("feature_importance", []):
        idx = int(feature_item.get("feature_idx", -1))
        feature_item["name"] = feature_names[idx] if 0 <= idx < len(feature_names) else f"Feature_{idx}"

    for node_item in explanation.get("important_nodes", []):
        node_id = int(node_item.get("node_id", -1))
        node_item["label"] = node_labels.get(node_id, f"Node_{node_id}")

    for edge_item in explanation.get("important_edges", []):
        src = int(edge_item.get("source_node", -1))
        dst = int(edge_item.get("target_node", -1))
        edge_item["source_label"] = node_labels.get(src, f"Node_{src}")
        edge_item["target_label"] = node_labels.get(dst, f"Node_{dst}")

    for path_item in explanation.get("attack_path", []):
        src = int(path_item.get("source", -1))
        dst = int(path_item.get("target", -1))
        path_item["source_label"] = node_labels.get(src, f"Node_{src}")
        path_item["target_label"] = node_labels.get(dst, f"Node_{dst}")

    pred_class = int(explanation.get("predicted_class", -1))
    if label_names and 0 <= pred_class < len(label_names):
        explanation["predicted_class_name"] = label_names[pred_class]

    if getattr(data, "y", None) is not None:
        true_label = int(data.y[edge_idx].item())
        explanation["true_class"] = true_label
        if label_names and 0 <= true_label < len(label_names):
            explanation["true_class_name"] = label_names[true_label]

    explanation["demo_mode"] = False
    return explanation
