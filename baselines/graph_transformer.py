"""
Baseline 3: Graph Transformer
Reference: Dwivedi & Bresson, "A Generalization of Transformer Networks to Graphs" (AAAI 2021)
Applies transformer architecture to graph-structured data
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv


class GraphTransformer(nn.Module):
    """
    Graph Transformer with multi-head attention on graph structure.
    """

    def __init__(self, config):
        super().__init__()

        self.node_features = config['node_features']
        self.window_size = config['window_size']
        self.hidden_dim = config['hidden_dim']
        self.num_heads = 4

        input_dim = self.node_features * self.window_size

        # Graph Transformer layers
        self.transformer1 = TransformerConv(
            input_dim,
            self.hidden_dim,
            heads=self.num_heads,
            concat=True,
            dropout=0.1,
            edge_dim=None
        )

        self.transformer2 = TransformerConv(
            self.hidden_dim * self.num_heads,
            self.hidden_dim,
            heads=self.num_heads,
            concat=True,
            dropout=0.1,
            edge_dim=None
        )

        self.transformer3 = TransformerConv(
            self.hidden_dim * self.num_heads,
            self.hidden_dim,
            heads=1,
            concat=False,
            dropout=0.1,
            edge_dim=None
        )

        # Layer normalization
        self.ln1 = nn.LayerNorm(self.hidden_dim * self.num_heads)
        self.ln2 = nn.LayerNorm(self.hidden_dim * self.num_heads)
        self.ln3 = nn.LayerNorm(self.hidden_dim)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        )

        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim // 2, 1)
        )

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        # Transformer layer 1 with residual connection
        identity = x
        x = self.transformer1(x, edge_index)
        x = self.ln1(x)
        x = F.dropout(x, p=0.1, training=self.training)

        # Transformer layer 2 with residual connection
        identity = x
        x = self.transformer2(x, edge_index)
        x = self.ln2(x)
        x = F.dropout(x, p=0.1, training=self.training)

        # Transformer layer 3
        x = self.transformer3(x, edge_index)
        x = self.ln3(x)

        # Feed-forward network with residual
        identity = x
        x = self.ffn(x) + identity

        # Prediction
        out = self.predictor(x)

        return out.squeeze(-1)
