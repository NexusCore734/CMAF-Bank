"""
Ablation Study 3: Single-head attention
Use single-head GAT instead of multi-head to show the importance of multi-head attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class SingleHead(nn.Module):
    """Ablation: Use single-head GAT instead of multi-head."""

    def __init__(self, config):
        super().__init__()

        self.node_features = config['node_features']
        self.window_size = config['window_size']
        self.hidden_dim = config['hidden_dim']

        input_dim = self.node_features * self.window_size

        # Single-head GAT instead of 4-head
        self.gat1 = GATConv(input_dim, self.hidden_dim * 4, heads=1, concat=False, dropout=0.0)

        self.predictor = nn.Sequential(
            nn.Linear(self.hidden_dim * 4, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        )

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        x = self.gat1(x, edge_index)
        x = F.relu(x)
        x = self.predictor(x)

        return x.squeeze(-1)
