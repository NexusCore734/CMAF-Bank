"""
Baseline 5: Graph Isomorphism Network (GIN)
Reference: Xu et al., "How Powerful are Graph Neural Networks?" (ICLR 2019)
More expressive than standard GNNs for graph classification tasks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool, global_mean_pool


class GIN(nn.Module):
    """
    Graph Isomorphism Network with sum aggregation.
    Proven to be as powerful as the Weisfeiler-Lehman test.
    """

    def __init__(self, config):
        super().__init__()

        self.node_features = config['node_features']
        self.window_size = config['window_size']
        self.hidden_dim = config['hidden_dim']

        input_dim = self.node_features * self.window_size

        # MLP for each GIN layer
        mlp1 = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim * 2),
            nn.BatchNorm1d(self.hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU()
        )

        mlp2 = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.BatchNorm1d(self.hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU()
        )

        mlp3 = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.BatchNorm1d(self.hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU()
        )

        mlp4 = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.BatchNorm1d(self.hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU()
        )

        # GIN layers with trainable epsilon
        self.gin1 = GINConv(mlp1, train_eps=True)
        self.gin2 = GINConv(mlp2, train_eps=True)
        self.gin3 = GINConv(mlp3, train_eps=True)
        self.gin4 = GINConv(mlp4, train_eps=True)

        # Jumping knowledge (concatenate all layer outputs)
        self.jump_linear = nn.Linear(self.hidden_dim * 4, self.hidden_dim)

        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim // 2, 1)
        )

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        # GIN layers with jumping knowledge
        h1 = self.gin1(x, edge_index)
        h1 = F.dropout(h1, p=0.1, training=self.training)

        h2 = self.gin2(h1, edge_index)
        h2 = F.dropout(h2, p=0.1, training=self.training)

        h3 = self.gin3(h2, edge_index)
        h3 = F.dropout(h3, p=0.1, training=self.training)

        h4 = self.gin4(h3, edge_index)

        # Jumping knowledge: concatenate all layers
        h_jump = torch.cat([h1, h2, h3, h4], dim=-1)
        h_final = self.jump_linear(h_jump)
        h_final = F.relu(h_final)

        # Prediction
        out = self.predictor(h_final)

        return out.squeeze(-1)
