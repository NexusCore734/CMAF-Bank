"""
Baseline 4: LSTM with Multi-Head Attention (No Graph)
Reference: Vaswani et al., "Attention Is All You Need" (NeurIPS 2017)
Pure sequence model without graph structure as ablation study
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMAttention(nn.Module):
    """
    Bi-directional LSTM with multi-head self-attention for time series.
    Ignores graph structure to show the importance of graph modeling.
    """

    def __init__(self, config):
        super().__init__()

        self.node_features = config['node_features']
        self.window_size = config['window_size']
        self.hidden_dim = config['hidden_dim']
        self.num_heads = 4

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=self.node_features,
            hidden_size=self.hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=True
        )

        # Multi-head self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim * 2,  # bidirectional
            num_heads=self.num_heads,
            dropout=0.1,
            batch_first=True
        )

        # Layer normalization
        self.ln1 = nn.LayerNorm(self.hidden_dim * 2)
        self.ln2 = nn.LayerNorm(self.hidden_dim * 2)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim * 4, self.hidden_dim * 2)
        )

        # Temporal pooling
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)

        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim // 2, 1)
        )

    def forward(self, data):
        x = data.x

        # Reshape: [num_nodes, node_features * window_size] -> [num_nodes, window_size, node_features]
        num_nodes = x.size(0)
        x = x.view(num_nodes, self.window_size, self.node_features)

        # LSTM encoding
        lstm_out, _ = self.lstm(x)  # [num_nodes, window_size, hidden_dim*2]

        # Self-attention with residual
        identity = lstm_out
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = self.ln1(attn_out + identity)

        # Feed-forward with residual
        identity = attn_out
        ffn_out = self.ffn(attn_out)
        ffn_out = self.ln2(ffn_out + identity)

        # Temporal pooling (average over time)
        # [num_nodes, window_size, hidden_dim*2] -> [num_nodes, hidden_dim*2]
        pooled = ffn_out.mean(dim=1)

        # Prediction
        out = self.predictor(pooled)

        return out.squeeze(-1)
