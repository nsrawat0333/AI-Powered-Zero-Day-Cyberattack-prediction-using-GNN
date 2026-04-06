"""
E-GraphSAGE Model Implementation
Based on: "E-GraphSAGE: A Graph Neural Network based Intrusion Detection System for IoT"
(Lo et al., 2021) - arXiv:2103.16329

Architecture:
- K=2 E-GraphSAGE layers with mean aggregator
- Edge features incorporated into message passing
- Node embeddings: 128-dim, Edge embeddings: 256-dim (concat of two nodes)
- ReLU activation, dropout=0.2, Adam optimizer lr=0.001
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops


class EGraphSAGEConv(MessagePassing):
    """
    Single E-GraphSAGE Convolution Layer.

    Implements Algorithm 1 from the paper:
    1. Aggregate edge features from neighborhood using mean aggregator (Eq. 4, 6)
       h^k_N(v) = SUM(e^{k-1}_uv) / |N(v)|_e   for u in N(v), uv in E
    2. Update node embedding (Eq. 2):
       h^k_v = σ(W^k · CONCAT(h^{k-1}_v, h^k_N(v)))
    3. Update edge features (Eq. 3):
       e^k_uv = σ(W^k_e · CONCAT(e^{k-1}_uv, h^k_u, h^k_v))
    4. L2 normalize node embeddings
    """

    def __init__(self, node_in_channels, edge_in_channels, out_channels):
        super().__init__(aggr='mean')  # Mean aggregator (Eq. 6)
        self.node_in_channels = node_in_channels
        self.edge_in_channels = edge_in_channels
        self.out_channels = out_channels

        # W^k: transforms CONCAT(h^{k-1}_v, h^k_N(v)) -> h^k_v
        # Input: node features + aggregated edge features
        self.node_linear = nn.Linear(node_in_channels + edge_in_channels, out_channels)

        # W^k_e: transforms edge features for next layer
        # Keeps edge feature dimension consistent across layers
        self.edge_linear = nn.Linear(edge_in_channels + out_channels, edge_in_channels)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.node_linear.weight)
        nn.init.zeros_(self.node_linear.bias)
        nn.init.xavier_uniform_(self.edge_linear.weight)
        nn.init.zeros_(self.edge_linear.bias)

    def forward(self, x, edge_index, edge_attr):
        """
        Forward pass of one E-GraphSAGE layer.

        Args:
            x: Node features [num_nodes, node_in_channels]
            edge_index: Edge connectivity [2, num_edges]
            edge_attr: Edge features [num_edges, edge_in_channels]

        Returns:
            x_new: Updated node embeddings [num_nodes, out_channels]
            edge_attr_new: Updated edge features [num_edges, edge_in_channels]
        """
        # Step 1: Aggregate edge features from neighborhood (Eq. 4, 6)
        # Messages are edge features; aggregation is mean
        agg = self.propagate(edge_index, x=x, edge_attr=edge_attr,
                             size=(x.size(0), x.size(0)))

        # Step 2: Update node embeddings (Eq. 2)
        # h^k_v = σ(W^k · CONCAT(h^{k-1}_v, h^k_N(v)))
        x_new = torch.cat([x, agg], dim=-1)
        x_new = self.node_linear(x_new)
        x_new = F.relu(x_new)

        # Step 4: L2 normalize
        x_new = F.normalize(x_new, p=2, dim=-1)

        # Step 3: Update edge features (Eq. 3)
        row, col = edge_index
        edge_input = torch.cat([edge_attr, x_new[col]], dim=-1)
        edge_attr_new = self.edge_linear(edge_input)
        edge_attr_new = F.relu(edge_attr_new)

        return x_new, edge_attr_new

    def message(self, edge_attr):
        """
        Message function: pass edge features as messages.
        Each edge sends its feature vector as the message.
        """
        return edge_attr

    def update(self, aggr_out):
        """
        Update function: return aggregated messages.
        The actual node update is done in forward() after concat.
        """
        return aggr_out


class EGraphSAGE(nn.Module):
    """
    Complete E-GraphSAGE model for edge (network flow) classification.

    Architecture (from paper Section IV-B2):
    - 2 E-GraphSAGE layers (K=2)
    - Hidden dimension: 128
    - Dropout: 0.2 between layers
    - Edge embedding: concat(z_u, z_v) = 256-dim (Eq. 5)
    - Softmax classifier for edge classification

    Supports both binary classification (attack/benign) and
    multi-class classification (specific attack types).
    """

    def __init__(self, node_feat_dim, edge_feat_dim, hidden_dim=128,
                 num_classes=2, dropout=0.2):
        super().__init__()

        self.node_feat_dim = node_feat_dim
        self.edge_feat_dim = edge_feat_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # E-GraphSAGE Layer 1
        self.conv1 = EGraphSAGEConv(
            node_in_channels=node_feat_dim,
            edge_in_channels=edge_feat_dim,
            out_channels=hidden_dim
        )

        # E-GraphSAGE Layer 2
        self.conv2 = EGraphSAGEConv(
            node_in_channels=hidden_dim,
            edge_in_channels=edge_feat_dim,
            out_channels=hidden_dim
        )

        # Dropout (rate=0.2 from paper)
        self.dropout = nn.Dropout(p=dropout)

        # Edge classifier: edge_emb (256) -> num_classes
        # Edge embedding = CONCAT(z_u, z_v) = 128 + 128 = 256
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def get_edge_embeddings(self, data):
        """
        Forward pass that returns edge embeddings (before classification).
        Useful for the E-Explainer module.
        """
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        # Layer 1
        x, edge_attr_updated = self.conv1(x, edge_index, edge_attr)
        x = self.dropout(x)

        # Layer 2
        x, edge_attr_updated = self.conv2(x, edge_index, edge_attr_updated)

        # Edge embeddings (Eq. 5): z_uv = CONCAT(z_u, z_v)
        row, col = edge_index
        edge_embeddings = torch.cat([x[row], x[col]], dim=-1)  # [num_edges, 256]

        return edge_embeddings, x  # edge_emb, node_emb

    def forward(self, data):
        """
        Full forward pass with classification.

        Args:
            data: PyTorch Geometric Data object with:
                - x: Node features [num_nodes, node_feat_dim]
                - edge_index: [2, num_edges]
                - edge_attr: [num_edges, edge_feat_dim]

        Returns:
            logits: Edge class logits [num_edges, num_classes]
        """
        edge_embeddings, _ = self.get_edge_embeddings(data)

        # Classification
        logits = self.classifier(edge_embeddings)

        return logits

    def predict_proba(self, data):
        """Get class probabilities for each edge."""
        logits = self.forward(data)
        return F.softmax(logits, dim=-1)
