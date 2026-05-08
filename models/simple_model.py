"""
Improved GNN model for bank risk prediction.
Combines GAT (graph structure) + LSTM (temporal) + Attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class SimpleBankRiskGNN(nn.Module):
    """
    Improved GNN model with:
    - Multi-layer GAT for graph structure
    - Bidirectional LSTM for temporal modeling
    - Multi-head attention for feature aggregation
    - Residual connections and LayerNorm
    """

    def __init__(self, config):
        super().__init__()

        self.node_features = config['node_features']
        self.window_size = config['window_size']
        self.hidden_dim = config['hidden_dim']
        self.num_heads = 4
        self.dropout = 0.2

        input_dim = self.node_features * self.window_size

        # === Graph Attention Layers ===
        self.gat1 = GATConv(input_dim, self.hidden_dim, heads=self.num_heads,
                           concat=True, dropout=self.dropout)
        self.gat2 = GATConv(self.hidden_dim * self.num_heads, self.hidden_dim,
                           heads=self.num_heads, concat=False, dropout=self.dropout)

        # Layer normalization for GAT
        self.ln_gat1 = nn.LayerNorm(self.hidden_dim * self.num_heads)
        self.ln_gat2 = nn.LayerNorm(self.hidden_dim)

        # === Temporal Modeling (LSTM) ===
        self.lstm = nn.LSTM(
            input_size=self.node_features,
            hidden_size=self.hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=self.dropout,
            bidirectional=True
        )
        self.ln_lstm = nn.LayerNorm(self.hidden_dim * 2)

        # === Feature Fusion ===
        # GAT output: hidden_dim, LSTM output: hidden_dim * 2
        fusion_dim = self.hidden_dim + self.hidden_dim * 2

        # Multi-head attention for fusion
        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=self.num_heads,
            dropout=0.1,
            batch_first=True
        )
        self.ln_fusion = nn.LayerNorm(fusion_dim)

        # === Prediction Head ===
        self.predictor = nn.Sequential(
            nn.Linear(fusion_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim // 2, 1)
        )

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        num_nodes = x.size(0)

        # === Graph Branch ===
        # First GAT layer with residual
        h_gat = self.gat1(x, edge_index)
        h_gat = F.elu(h_gat)
        h_gat = self.ln_gat1(h_gat)
        h_gat = F.dropout(h_gat, p=self.dropout, training=self.training)

        # Second GAT layer
        h_gat = self.gat2(h_gat, edge_index)
        h_gat = F.elu(h_gat)
        h_gat = self.ln_gat2(h_gat)  # [num_nodes, hidden_dim]

        # === Temporal Branch ===
        # Reshape for LSTM: [num_nodes, window_size, node_features]
        x_temporal = x.view(num_nodes, self.window_size, self.node_features)

        # LSTM encoding
        lstm_out, _ = self.lstm(x_temporal)  # [num_nodes, window_size, hidden_dim*2]

        # Temporal pooling (mean over time)
        h_lstm = lstm_out.mean(dim=1)  # [num_nodes, hidden_dim*2]
        h_lstm = self.ln_lstm(h_lstm)

        # === Feature Fusion ===
        # Concatenate graph and temporal features
        h_fused = torch.cat([h_gat, h_lstm], dim=-1)  # [num_nodes, fusion_dim]

        # Self-attention for feature refinement
        h_fused = h_fused.unsqueeze(0)  # [1, num_nodes, fusion_dim]
        h_attn, _ = self.fusion_attention(h_fused, h_fused, h_fused)
        h_fused = self.ln_fusion(h_fused + h_attn)  # Residual connection
        h_fused = h_fused.squeeze(0)  # [num_nodes, fusion_dim]

        # === Prediction ===
        out = self.predictor(h_fused)

        return out.squeeze(-1)
