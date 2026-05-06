"""
E-Explainer Module — Explainability for E-GraphSAGE

Inspired by GNNExplainer (Ying et al., 2019) — referenced in the paper Section VII.

For each edge prediction, this module learns:
1. Edge Mask (M_e) — which edges in the neighborhood influence the prediction
2. Feature Mask (M_f) — which edge features are most important
3. Node Importance — derived from edge importance scores
4. Attack Path — chain of important edges forming attack route

Objective:
    min_{M_e, M_f}  -Σ log P_Φ(Y | G_s, X_s)
                     + λ₁ · ||M_e||₁           (edge sparsity)
                     + λ₂ · H(M_e)             (entropy regularization)
                     + λ₃ · ||M_f||₁           (feature sparsity)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict

try:
    from torch_geometric.explain import Explainer, GNNExplainer
    _PYG_EXPLAINER_AVAILABLE = True
except Exception:
    Explainer = None
    GNNExplainer = None
    _PYG_EXPLAINER_AVAILABLE = False


def _build_attack_path_from_scores(edge_index, edge_importance, top_indices):
    """Build a simple high-importance path by chaining connected edges."""
    edges = []
    for idx in top_indices:
        src = edge_index[0, idx].item()
        dst = edge_index[1, idx].item()
        edges.append(
            {
                "source": int(src),
                "target": int(dst),
                "importance": float(edge_importance[idx]),
                "edge_idx": int(idx),
            }
        )

    edges.sort(key=lambda x: x["importance"], reverse=True)
    if not edges:
        return []

    path = [edges[0]]
    used = {0}

    for _ in range(len(edges) - 1):
        last_node = path[-1]["target"]
        best_next = None
        best_imp = -1.0

        for i, edge in enumerate(edges):
            if i in used:
                continue
            if edge["source"] == last_node and edge["importance"] > best_imp:
                best_next = i
                best_imp = edge["importance"]

        if best_next is None:
            break
        path.append(edges[best_next])
        used.add(best_next)

    return path


class _EdgeModelAdapter(nn.Module):
    """Adapter to expose E-GraphSAGE forward(x, edge_index, edge_attr)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, edge_index, edge_attr):
        from torch_geometric.data import Data

        graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        return self.model(graph)


class EExplainer:
    """
    E-Explainer: Custom explainability module for E-GraphSAGE.
    
    Given a trained E-GraphSAGE model and a graph, explains why a specific
    edge (network flow) was classified as an attack by identifying:
    - Important edges (attack path)
    - Important nodes (attack sources/targets)
    - Important features (which flow features indicate attack)
    """

    def __init__(self, model, epochs=100, lr=0.01,
                 edge_sparsity=1.0, feature_sparsity=0.5,
                 entropy_weight=1.0, top_k_edges=10, top_k_features=10):
        """
        Args:
            model: Trained EGraphSAGE model
            epochs: Number of optimization epochs for mask learning
            lr: Learning rate for mask optimization
            edge_sparsity: λ₁ — L1 penalty on edge mask
            feature_sparsity: λ₃ — L1 penalty on feature mask
            entropy_weight: λ₂ — entropy regularization weight
            top_k_edges: Number of top important edges to return
            top_k_features: Number of top important features to return
        """
        self.model = model
        self.model.eval()
        self.epochs = epochs
        self.lr = lr
        self.edge_sparsity = edge_sparsity
        self.feature_sparsity = feature_sparsity
        self.entropy_weight = entropy_weight
        self.top_k_edges = top_k_edges
        self.top_k_features = top_k_features

    def _entropy(self, mask):
        """
        Compute entropy of mask: H(M) = -M·log(M) - (1-M)·log(1-M)
        Encourages mask values to be close to 0 or 1 (binary).
        """
        mask = torch.clamp(mask, 1e-6, 1 - 1e-6)
        return -mask * torch.log(mask) - (1 - mask) * torch.log(1 - mask)

    def explain_edge(self, data, edge_idx, target_class=None):
        """
        Explain a single edge prediction.

        Args:
            data: PyTorch Geometric Data object
            edge_idx: Index of the edge to explain
            target_class: If None, explains the predicted class

        Returns:
            explanation: dict with edge_importance, node_importance,
                        feature_importance, attack_path, prediction_info
        """
        self.model.eval()
        device = next(self.model.parameters()).device
        data = data.to(device) if hasattr(data, 'to') else data

        num_edges = data.edge_index.size(1)
        num_features = data.edge_attr.size(1)

                                 
        with torch.no_grad():
            original_logits = self.model(data)
            original_probs = F.softmax(original_logits, dim=-1)
            if target_class is None:
                target_class = original_logits[edge_idx].argmax().item()
            original_prob = original_probs[edge_idx, target_class].item()

                                    
        edge_mask = nn.Parameter(torch.zeros(num_edges, device=device))
        feature_mask = nn.Parameter(torch.zeros(num_features, device=device))

        optimizer = torch.optim.Adam([edge_mask, feature_mask], lr=self.lr)

                        
        for epoch in range(self.epochs):
            optimizer.zero_grad()

                                                        
            edge_mask_sigmoid = torch.sigmoid(edge_mask)
            feature_mask_sigmoid = torch.sigmoid(feature_mask)

                                                       
            masked_edge_attr = data.edge_attr * feature_mask_sigmoid.unsqueeze(0)

                                                                
            masked_edge_attr = masked_edge_attr * edge_mask_sigmoid.unsqueeze(-1)

                                
            masked_data = data.clone()
            masked_data.edge_attr = masked_edge_attr

                                           
            logits = self.model(masked_data)
            probs = F.softmax(logits, dim=-1)

                                                                   
            pred_loss = -torch.log(probs[edge_idx, target_class] + 1e-6)

                                                        
            edge_l1 = self.edge_sparsity * torch.mean(edge_mask_sigmoid)

                                                     
            edge_entropy = self.entropy_weight * torch.mean(
                self._entropy(edge_mask_sigmoid)
            )

                                                           
            feature_l1 = self.feature_sparsity * torch.mean(feature_mask_sigmoid)

                        
            loss = pred_loss + edge_l1 + edge_entropy + feature_l1

            loss.backward()
            optimizer.step()

                                     
        with torch.no_grad():
            edge_importance = torch.sigmoid(edge_mask).cpu().numpy()
            feature_importance = torch.sigmoid(feature_mask).cpu().numpy()

                                   
        top_edge_indices = np.argsort(edge_importance)[::-1][:self.top_k_edges]
        
                                    
        edge_importance_list = []
        for idx in top_edge_indices:
            src = data.edge_index[0, idx].item()
            dst = data.edge_index[1, idx].item()
            edge_importance_list.append({
                "edge_idx": int(idx),
                "source_node": int(src),
                "target_node": int(dst),
                "importance": float(edge_importance[idx]),
            })

                                                                  
        node_importance = defaultdict(float)
        for idx in range(num_edges):
            src = data.edge_index[0, idx].item()
            dst = data.edge_index[1, idx].item()
            node_importance[src] += edge_importance[idx]
            node_importance[dst] += edge_importance[idx]

                                   
        max_node_imp = max(node_importance.values()) if node_importance else 1.0
        node_importance = {
            k: v / max_node_imp for k, v in node_importance.items()
        }

                   
        top_nodes = sorted(node_importance.items(), key=lambda x: x[1], reverse=True)
        node_importance_list = [
            {"node_id": int(nid), "importance": float(imp)}
            for nid, imp in top_nodes[:self.top_k_edges]
        ]

                                       
        top_feat_indices = np.argsort(feature_importance)[::-1][:self.top_k_features]
        feature_importance_list = [
            {"feature_idx": int(idx), "importance": float(feature_importance[idx])}
            for idx in top_feat_indices
        ]

                                                                
        attack_path = self._build_attack_path(
            data.edge_index, edge_importance, top_edge_indices
        )

        return {
            "edge_idx": int(edge_idx),
            "predicted_class": int(target_class),
            "original_probability": float(original_prob),
            "important_edges": edge_importance_list,
            "important_nodes": node_importance_list,
            "feature_importance": feature_importance_list,
            "attack_path": attack_path,
        }

    def _build_attack_path(self, edge_index, edge_importance, top_indices):
        """
        Build attack path by connecting top important edges.
        
        Finds chains of connected edges with high importance scores
        to trace the attack propagation path through the network.
        """
                                        
        edges = []
        for idx in top_indices:
            src = edge_index[0, idx].item()
            dst = edge_index[1, idx].item()
            edges.append({
                "source": int(src),
                "target": int(dst),
                "importance": float(edge_importance[idx]),
                "edge_idx": int(idx),
            })

                            
        edges.sort(key=lambda x: x["importance"], reverse=True)

                                                    
        if not edges:
            return []
            
        path = [edges[0]]
        used = {0}
        
        for _ in range(len(edges) - 1):
            last_node = path[-1]["target"]
            best_next = None
            best_imp = -1
            
            for i, e in enumerate(edges):
                if i not in used and e["source"] == last_node:
                    if e["importance"] > best_imp:
                        best_next = i
                        best_imp = e["importance"]
            
            if best_next is not None:
                path.append(edges[best_next])
                used.add(best_next)
            else:
                break

        return path

    def explain_batch(self, data, edge_indices, feature_names=None):
        """
        Explain multiple edge predictions at once.
        
        Args:
            data: PyTorch Geometric Data object
            edge_indices: List of edge indices to explain
            feature_names: Optional list of feature names
            
        Returns:
            List of explanation dicts
        """
        explanations = []
        for idx in edge_indices:
            exp = self.explain_edge(data, idx)
            
                                           
            if feature_names:
                for fi in exp["feature_importance"]:
                    feat_idx = fi["feature_idx"]
                    if feat_idx < len(feature_names):
                        fi["name"] = feature_names[feat_idx]
            
            explanations.append(exp)
        
        return explanations

    def get_global_feature_importance(self, data, num_samples=100):
        """
        Compute global feature importance across multiple edges.
        Useful for understanding which features the model relies on overall.
        """
        num_edges = data.edge_index.size(1)
        sample_indices = np.random.choice(
            num_edges, min(num_samples, num_edges), replace=False
        )

        all_importances = []
        for idx in sample_indices:
            exp = self.explain_edge(data, int(idx))
            importances = {
                fi["feature_idx"]: fi["importance"]
                for fi in exp["feature_importance"]
            }
            all_importances.append(importances)

                                
        global_importance = defaultdict(list)
        for imp_dict in all_importances:
            for feat_idx, imp in imp_dict.items():
                global_importance[feat_idx].append(imp)

        return {
            feat_idx: float(np.mean(imps))
            for feat_idx, imps in global_importance.items()
        }


def explain_edge_with_gnnexplainer(
    model,
    data,
    edge_idx,
    target_class=None,
    epochs=100,
    top_k_edges=10,
    top_k_features=10,
):
    """Explain one edge with PyG GNNExplainer + gradient feature attribution."""
    if not _PYG_EXPLAINER_AVAILABLE:
        raise RuntimeError("torch_geometric.explain is unavailable in this environment.")

    model.eval()
    adapter = _EdgeModelAdapter(model)

    with torch.no_grad():
        logits = model(data)
        probs = F.softmax(logits, dim=-1)
        if target_class is None:
            target_class = int(logits[edge_idx].argmax().item())
        original_prob = float(probs[edge_idx, target_class].item())

    explainer = Explainer(
        model=adapter,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config={
            "mode": "multiclass_classification",
            "task_level": "edge",
            "return_type": "raw",
        },
    )

    explanation = explainer(
        x=data.x,
        edge_index=data.edge_index,
        edge_attr=data.edge_attr,
        index=int(edge_idx),
    )

    if getattr(explanation, "edge_mask", None) is None:
        raise RuntimeError("GNNExplainer did not return an edge mask.")

    edge_importance = explanation.edge_mask.detach().cpu().numpy()
    if edge_importance.max() > edge_importance.min():
        edge_importance = (edge_importance - edge_importance.min()) / (
            edge_importance.max() - edge_importance.min()
        )

                                                                    
    edge_attr = data.edge_attr.clone().detach().requires_grad_(True)
    grads_logits = adapter(data.x, data.edge_index, edge_attr)
    edge_score = grads_logits[edge_idx, target_class]
    edge_score.backward()
    feature_importance = edge_attr.grad[edge_idx].detach().abs().cpu().numpy()
    if feature_importance.max() > 0:
        feature_importance = feature_importance / feature_importance.max()

    top_edge_indices = np.argsort(edge_importance)[::-1][:top_k_edges]
    top_feat_indices = np.argsort(feature_importance)[::-1][:top_k_features]

    edge_importance_list = []
    node_importance = defaultdict(float)
    for idx in top_edge_indices:
        src = data.edge_index[0, idx].item()
        dst = data.edge_index[1, idx].item()
        imp = float(edge_importance[idx])
        edge_importance_list.append(
            {
                "edge_idx": int(idx),
                "source_node": int(src),
                "target_node": int(dst),
                "importance": imp,
            }
        )
        node_importance[int(src)] += imp
        node_importance[int(dst)] += imp

    max_node_imp = max(node_importance.values()) if node_importance else 1.0
    node_importance_list = [
        {"node_id": int(node), "importance": float(score / max_node_imp)}
        for node, score in sorted(node_importance.items(), key=lambda x: x[1], reverse=True)[:top_k_edges]
    ]

    feature_importance_list = [
        {"feature_idx": int(idx), "importance": float(feature_importance[idx])}
        for idx in top_feat_indices
    ]

    attack_path = _build_attack_path_from_scores(
        data.edge_index,
        edge_importance,
        top_edge_indices,
    )

    return {
        "edge_idx": int(edge_idx),
        "predicted_class": int(target_class),
        "original_probability": original_prob,
        "important_edges": edge_importance_list,
        "important_nodes": node_importance_list,
        "feature_importance": feature_importance_list,
        "attack_path": attack_path,
        "method": "gnnexplainer",
    }
