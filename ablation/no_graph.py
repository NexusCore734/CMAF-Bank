"""
Ablation Study 2: Remove graph structure
Use MLP only to show the importance of graph structure
"""

import torch
import torch.nn as nn


class NoGraph(nn.Module):
    """Ablation: Use MLP without graph structure."""

    def __init__(self, config):
        super().__init__()

        self.node_features = config['node_features']
        self.window_size = config['window_size']
        self.hidden_dim = config['hidden_dim']

        input_dim = self.node_features * self.window_size

        # MLP without graph structure
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim * 4, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        )

    def forward(self, data):
        x = data.x
        
        # Apply MLP to each node independently (no graph structure)
        x = self.mlp(x)

        return x.squeeze(-1)
