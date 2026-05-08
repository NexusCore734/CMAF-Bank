"""
Baseline 1: Temporal Graph Convolutional Network (T-GCN)
Reference: Zhao et al., "T-GCN: A Temporal Graph Convolutional Network for Traffic Prediction" (2019)
Adapted for financial risk prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class TemporalGCN(nn.Module):
    """
    Temporal GCN combining GRU and GCN for time-series graph data.
    """

    def __init__(self, config):
        super().__init__()

        self.node_features = config['node_features']
        self.window_size = config['window_size']
        self.hidden_dim = config['hidden_dim']

        # GCN layers
        self.gcn1 = GCNConv(self.node_features, self.hidden_dim)
        self.gcn2 = GCNConv(self.hidden_dim, self.hidden_dim)

        # GRU for temporal modeling
        self.gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )

        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim // 2, 1)
        )

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(
            x.size(0), dtype=torch.long, device=x.device
        )

        # Reshape: [num_nodes, node_features * window_size] -> [num_nodes, window_size, node_features]
        num_nodes = x.size(0)
        x = x.view(num_nodes, self.window_size, self.node_features)

        # Process each time step with GCN
        temporal_embeddings = []
        for t in range(self.window_size):
            x_t = x[:, t, :]  # [num_nodes, node_features]

            # GCN layers
            h = self.gcn1(x_t, edge_index)
            h = F.relu(h)
            h = self.gcn2(h, edge_index)
            h = F.relu(h)

            temporal_embeddings.append(h)

        # Stack temporal embeddings: [num_nodes, window_size, hidden_dim]
        temporal_embeddings = torch.stack(temporal_embeddings, dim=1)

        # GRU for temporal aggregation
        gru_out, _ = self.gru(temporal_embeddings)  # [num_nodes, window_size, hidden_dim]

        # Use last time step output
        final_embedding = gru_out[:, -1, :]  # [num_nodes, hidden_dim]

        # Prediction
        out = self.predictor(final_embedding)

        return out.squeeze(-1)
