"""
Baseline 2: GraphSAGE with Temporal Pooling
Reference: Hamilton et al., "Inductive Representation Learning on Large Graphs" (NeurIPS 2017)
Enhanced with temporal modeling for financial time series
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, global_mean_pool


class GraphSAGE(nn.Module):
    """
    GraphSAGE with mean aggregation and temporal attention.
    """

    def __init__(self, config):
        super().__init__()

        self.node_features = config['node_features']
        self.window_size = config['window_size']
        self.hidden_dim = config['hidden_dim']

        input_dim = self.node_features * self.window_size

        # GraphSAGE layers with mean aggregation
        self.sage1 = SAGEConv(input_dim, self.hidden_dim, aggr='mean')
        self.sage2 = SAGEConv(self.hidden_dim, self.hidden_dim, aggr='mean')
        self.sage3 = SAGEConv(self.hidden_dim, self.hidden_dim, aggr='mean')

        # Batch normalization
        self.bn1 = nn.BatchNorm1d(self.hidden_dim)
        self.bn2 = nn.BatchNorm1d(self.hidden_dim)
        self.bn3 = nn.BatchNorm1d(self.hidden_dim)

        # Temporal attention
        self.temporal_attn = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 4),
            nn.Tanh(),
            nn.Linear(self.hidden_dim // 4, 1)
        )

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

        # GraphSAGE layers
        x = self.sage1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=0.1, training=self.training)

        x = self.sage2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, p=0.1, training=self.training)

        x = self.sage3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)

        # Prediction
        out = self.predictor(x)

        return out.squeeze(-1)
