"""
Ablation Study 1: Remove attention mechanism
Use GCN instead of GAT to show the importance of attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class NoAttention(nn.Module):
    """Ablation: Use GCN without attention mechanism."""

    def __init__(self, config):
        super().__init__()

        self.node_features = config['node_features']
        self.window_size = config['window_size']
        self.hidden_dim = config['hidden_dim']

        input_dim = self.node_features * self.window_size

        # Use GCN instead of GAT (no attention)
        self.gcn1 = GCNConv(input_dim, self.hidden_dim * 4)

        self.predictor = nn.Sequential(
            nn.Linear(self.hidden_dim * 4, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        )

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        x = self.gcn1(x, edge_index)
        x = F.relu(x)
        x = self.predictor(x)

        return x.squeeze(-1)
