"""
models/gnn_model.py
====================
Graph Neural Network model for Gene-Disease link prediction.
Architecture: GraphSAGE encoder + MLP decoder (dot-product scoring).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GCNConv, BatchNorm


class GNNEncoder(nn.Module):
    """
    Multi-layer GraphSAGE encoder.
    Produces node embeddings by aggregating neighborhood information.
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 num_layers: int = 3, dropout: float = 0.3):
        super(GNNEncoder, self).__init__()

        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        # Input → hidden
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        self.bns.append(BatchNorm(hidden_channels))

        # Hidden → hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            self.bns.append(BatchNorm(hidden_channels))

        # Hidden → output
        self.convs.append(SAGEConv(hidden_channels, out_channels))
        self.bns.append(BatchNorm(out_channels))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            x = conv(x, edge_index)
            x = bn(x)
            if i < len(self.convs) - 1:          # no activation on last layer
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class LinkPredictor(nn.Module):
    """
    MLP-based link predictor.
    Takes the element-wise product of two node embeddings and passes
    through a small MLP to predict edge probability.
    """

    def __init__(self, in_channels: int, hidden_channels: int, dropout: float = 0.3):
        super(LinkPredictor, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.BatchNorm1d(hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, z_src: torch.Tensor, z_dst: torch.Tensor) -> torch.Tensor:
        """Predict link probability for (src, dst) node pairs."""
        # Hadamard product captures pairwise feature interactions
        x = z_src * z_dst
        return self.mlp(x).squeeze(-1)


class GNNLinkPrediction(nn.Module):
    """
    Full model: GNNEncoder + LinkPredictor pipeline.
    """

    def __init__(self, num_nodes: int, in_channels: int = 64,
                 hidden_channels: int = 128, out_channels: int = 64,
                 num_layers: int = 3, dropout: float = 0.3):
        super(GNNLinkPrediction, self).__init__()

        # Learnable node feature embeddings (no raw features available)
        self.node_emb = nn.Embedding(num_nodes, in_channels)
        nn.init.xavier_uniform_(self.node_emb.weight)

        self.encoder  = GNNEncoder(in_channels, hidden_channels, out_channels,
                                   num_layers, dropout)
        self.predictor = LinkPredictor(out_channels, hidden_channels // 2, dropout)

    def encode(self, node_ids: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.node_emb(node_ids)
        return self.encoder(x, edge_index)

    def decode(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        src = z[edge_label_index[0]]
        dst = z[edge_label_index[1]]
        return self.predictor(src, dst)

    def forward(self, node_ids: torch.Tensor, edge_index: torch.Tensor,
                edge_label_index: torch.Tensor) -> torch.Tensor:
        z = self.encode(node_ids, edge_index)
        return self.decode(z, edge_label_index)
