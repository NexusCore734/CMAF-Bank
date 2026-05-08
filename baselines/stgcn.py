"""
Baseline 6: Spatio-Temporal Graph Convolutional Network (STGCN)
Reference: Yu et al., "Spatio-Temporal Graph Convolutional Networks" (AAAI 2018)
Originally for traffic forecasting, adapted for financial networks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import ChebConv


class TemporalConvBlock(nn.Module):
    """Temporal convolutional block with gated activation."""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.conv2 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.ln = nn.LayerNorm(out_channels)

    def forward(self, x):
        """
        Args:
            x: [batch, in_channels, time_steps]
        Returns:
            [batch, out_channels, time_steps]
        """
        # Gated activation
        p = self.conv1(x)
        q = torch.sigmoid(self.conv2(x))
        out = p * q

        # Layer norm
        out = out.transpose(1, 2)  # [batch, time_steps, out_channels]
        out = self.ln(out)
        out = out.transpose(1, 2)  # [batch, out_channels, time_steps]

        return out


class STConvBlock(nn.Module):
    """Spatio-temporal convolutional block."""

    def __init__(self, in_channels, spatial_channels, out_channels, num_nodes, K=3):
        super().__init__()

        self.temporal1 = TemporalConvBlock(in_channels, out_channels)
        self.chebyshev = ChebConv(out_channels, spatial_channels, K=K)
        self.temporal2 = TemporalConvBlock(spatial_channels, out_channels)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x, edge_index):
        """
        Args:
            x: [num_nodes, in_channels, time_steps]
            edge_index: graph edges
        Returns:
            [num_nodes, out_channels, time_steps]
        """
        # Temporal convolution 1
        t1 = self.temporal1(x)  # [num_nodes, out_channels, time_steps]

        # Spatial convolution (process each time step)
        time_steps = t1.size(2)
        spatial_out = []

        for t in range(time_steps):
            x_t = t1[:, :, t]  # [num_nodes, out_channels]
            s_t = self.chebyshev(x_t, edge_index)  # [num_nodes, spatial_channels]
            spatial_out.append(s_t)

        spatial_out = torch.stack(spatial_out, dim=2)  # [num_nodes, spatial_channels, time_steps]

        # Temporal convolution 2
        t2 = self.temporal2(spatial_out)  # [num_nodes, out_channels, time_steps]

        # Batch normalization
        t2 = self.bn(t2)

        return F.relu(t2)


class STGCN(nn.Module):
    """
    Spatio-Temporal Graph Convolutional Network.
    Combines graph convolutions with temporal convolutions.
    """

    def __init__(self, config):
        super().__init__()

        self.node_features = config['node_features']
        self.window_size = config['window_size']
        self.hidden_dim = config['hidden_dim']
        self.num_nodes = 14  # Number of banks

        # ST-Conv blocks
        self.st_block1 = STConvBlock(
            in_channels=self.node_features,
            spatial_channels=self.hidden_dim,
            out_channels=self.hidden_dim,
            num_nodes=self.num_nodes,
            K=3
        )

        self.st_block2 = STConvBlock(
            in_channels=self.hidden_dim,
            spatial_channels=self.hidden_dim,
            out_channels=self.hidden_dim,
            num_nodes=self.num_nodes,
            K=3
        )

        # Output layer
        self.output_conv = nn.Conv1d(self.hidden_dim, 1, kernel_size=1)

        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(self.window_size, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim // 2, 1)
        )

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        # Reshape: [num_nodes, node_features * window_size] -> [num_nodes, node_features, window_size]
        num_nodes = x.size(0)
        x = x.view(num_nodes, self.node_features, self.window_size)

        # ST-Conv blocks
        x = self.st_block1(x, edge_index)
        x = self.st_block2(x, edge_index)

        # Output convolution
        x = self.output_conv(x)  # [num_nodes, 1, window_size]
        x = x.squeeze(1)  # [num_nodes, window_size]

        # Temporal pooling and prediction
        out = self.predictor(x)

        return out.squeeze(-1)
