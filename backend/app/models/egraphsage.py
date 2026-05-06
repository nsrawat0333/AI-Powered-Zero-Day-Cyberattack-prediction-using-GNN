
#E-GraphSAGE Model Implementation

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops


class EGraphSAGEConv(MessagePassing):
    
   # Single E-GraphSAGE Convolution Layer.

    

    def __init__(self, node_in_channels, edge_in_channels, out_channels):
        super().__init__(aggr='mean')                           
        self.node_in_channels = node_in_channels
        self.edge_in_channels = edge_in_channels
        self.out_channels = out_channels

                                                              
                                                         
        self.node_linear = nn.Linear(node_in_channels + edge_in_channels, out_channels)

                                                        
                                                               
        self.edge_linear = nn.Linear(edge_in_channels + (2 * out_channels), edge_in_channels)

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
                                                                      
                                                         
        agg = self.propagate(edge_index, x=x, edge_attr=edge_attr,
                             size=(x.size(0), x.size(0)))

                                                
                                                      
        x_new = torch.cat([x, agg], dim=-1)
        x_new = self.node_linear(x_new)
        x_new = F.relu(x_new)

                              
        x_new = F.normalize(x_new, p=2, dim=-1)

                                              
        row, col = edge_index
        edge_input = torch.cat([edge_attr, x_new[row], x_new[col]], dim=-1)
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
                 num_classes=2, dropout=0.2, num_layers=2,
                 use_batchnorm=True):
        super().__init__()

        self.node_feat_dim = node_feat_dim
        self.edge_feat_dim = edge_feat_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = max(2, int(num_layers))
        self.use_batchnorm = bool(use_batchnorm)

        self.convs = nn.ModuleList()
        for layer_idx in range(self.num_layers):
            in_dim = node_feat_dim if layer_idx == 0 else hidden_dim
            self.convs.append(
                EGraphSAGEConv(
                    node_in_channels=in_dim,
                    edge_in_channels=edge_feat_dim,
                    out_channels=hidden_dim,
                )
            )

        self.batch_norms = nn.ModuleList()
        if self.use_batchnorm:
            self.batch_norms = nn.ModuleList(
                [nn.BatchNorm1d(hidden_dim) for _ in range(self.num_layers)]
            )

                                       
        self.dropout = nn.Dropout(p=dropout)

                                                        
                                                             
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def get_edge_embeddings(self, data):
        
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

                                                                     
        edge_attr_updated = edge_attr
        for layer_idx, conv in enumerate(self.convs):
            x, edge_attr_updated = conv(x, edge_index, edge_attr_updated)
            if self.use_batchnorm:
                x = self.batch_norms[layer_idx](x)
            if layer_idx < self.num_layers - 1:
                x = self.dropout(x)

                                                          
        row, col = edge_index
        edge_embeddings = torch.cat([x[row], x[col]], dim=-1)                    

        return edge_embeddings, x                      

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

                        
        logits = self.classifier(edge_embeddings)

        return logits

    def predict_proba(self, data):
        """Get class probabilities for each edge."""
        logits = self.forward(data)
        return F.softmax(logits, dim=-1)
