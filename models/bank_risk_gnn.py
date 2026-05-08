"""
参考论文：
1. Graph Attention Networks (Veličković et al., 2018)
2. Cross-Modal Attention for Multi-Modal Learning (2023)
3. Temporal Graph Networks (Rossi et al., 2020)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, GraphConv
from torch_geometric.nn import global_mean_pool, global_max_pool


class CrossModalAttention(nn.Module):
    """
    （2023年方法）
    用于融合图特征和文本特征
    """
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads

        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        # Query, Key, Value projections
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: [batch, num_nodes, dim] (图特征)
            key: [batch, num_nodes, dim] (文本特征)
            value: [batch, num_nodes, dim] (文本特征)

        Returns:
            output: [batch, num_nodes, dim]
        """
        batch_size, num_nodes, _ = query.shape

        # Project and reshape
        Q = self.q_proj(query).view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        context = torch.matmul(attn, V)

        # Reshape and project
        context = context.transpose(1, 2).contiguous().view(batch_size, num_nodes, self.dim)
        output = self.out_proj(context)

        return output


class BankRiskGNN(nn.Module):
    """
    银行系统性风险预测模型

    架构：
    1. 图神经网络层（捕捉银行间关系）
    2. 跨模态注意力（融合图特征和文本情感）
    3. 时序建模层（LSTM）
    4. 风险预测头
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        in_channels = config['node_features'] * config['window_size']
        hidden_dim = config['hidden_dim']
        num_layers = config['num_layers']
        dropout = config['dropout']

        # 1. GNN layers
        self.gnn_layers = nn.ModuleList()

        if config['gnn_type'] == 'GAT':
            self.gnn_layers.append(GATConv(in_channels, hidden_dim, heads=4, concat=True, dropout=dropout))
            for _ in range(num_layers - 1):
                self.gnn_layers.append(GATConv(hidden_dim * 4, hidden_dim, heads=4, concat=True, dropout=dropout))
        elif config['gnn_type'] == 'GCN':
            self.gnn_layers.append(GCNConv(in_channels, hidden_dim))
            for _ in range(num_layers - 1):
                self.gnn_layers.append(GCNConv(hidden_dim, hidden_dim))
        else:
            raise ValueError(f"Unknown GNN type: {config['gnn_type']}")

        # 最后一层GNN输出固定维度
        if config['gnn_type'] == 'GAT':
            final_gnn_dim = hidden_dim * 4
        else:
            final_gnn_dim = hidden_dim

        # 2. 文本嵌入层（将sentiment_score映射到高维空间）
        self.text_embed = nn.Sequential(
            nn.Linear(1, config['text_embed_dim']),
            nn.ReLU(),
            nn.Linear(config['text_embed_dim'], final_gnn_dim)
        )

        # 3. 跨模态注意力
        if config['fusion_method'] == 'cross_attention':
            self.cross_attention = CrossModalAttention(
                dim=final_gnn_dim,
                num_heads=config['fusion_heads']
            )
            fusion_dim = final_gnn_dim
        elif config['fusion_method'] == 'concat':
            fusion_dim = final_gnn_dim * 2
        elif config['fusion_method'] == 'gated':
            self.gate = nn.Sequential(
                nn.Linear(final_gnn_dim * 2, final_gnn_dim),
                nn.Sigmoid()
            )
            fusion_dim = final_gnn_dim
        else:
            fusion_dim = final_gnn_dim

        # 4. 时序建模（可选）
        if config['use_temporal']:
            self.lstm = nn.LSTM(
                input_size=fusion_dim,
                hidden_size=config['lstm_hidden'],
                num_layers=config['lstm_layers'],
                batch_first=True,
                dropout=dropout if config['lstm_layers'] > 1 else 0
            )
            final_dim = config['lstm_hidden']
        else:
            final_dim = fusion_dim

        # 5. 风险预测头
        self.risk_predictor = nn.Sequential(
            nn.Linear(final_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, config['output_dim'])
        )

        # Batch normalization
        self.bn = nn.BatchNorm1d(final_gnn_dim)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        """
        前向传播

        Args:
            data: PyG Data对象，包含
                - x: [num_nodes, feature_dim]
                - edge_index: [2, num_edges]
                - edge_attr: [num_edges]
                - batch: [num_nodes] (batch索引)

        Returns:
            risk: [num_nodes, 1] 风险预测值
        """
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        # 1. GNN特征提取
        h = x
        for i, gnn_layer in enumerate(self.gnn_layers):
            if self.config['gnn_type'] == 'GAT':
                h = gnn_layer(h, edge_index)
            else:
                h = gnn_layer(h, edge_index, edge_attr)

            if i < len(self.gnn_layers) - 1:
                h = F.elu(h)
                h = self.dropout(h)

        # [num_nodes, hidden_dim]
        graph_features = h

        # 2. 提取文本特征（情感得分）
        # 假设情感得分在最后一个特征维度
        # 实际上情感已经在x中了，这里重新提取是为了演示跨模态融合
        sentiment_idx = 4  # sentiment_score在第5个特征位置（0-indexed）
        text_raw = x[:, sentiment_idx:sentiment_idx+1]  # [num_nodes, 1]
        text_features = self.text_embed(text_raw)  # [num_nodes, hidden_dim]

        # 3. 多模态融合
        if self.config['fusion_method'] == 'cross_attention':
            # 需要batch维度
            if hasattr(data, 'batch'):
                batch = data.batch
                num_graphs = batch.max().item() + 1
                num_nodes_per_graph = x.shape[0] // num_graphs

                # Reshape为 [batch, num_nodes, dim]
                graph_features_batched = graph_features.view(num_graphs, num_nodes_per_graph, -1)
                text_features_batched = text_features.view(num_graphs, num_nodes_per_graph, -1)

                # Cross attention
                fused = self.cross_attention(
                    query=graph_features_batched,
                    key=text_features_batched,
                    value=text_features_batched
                )

                # Reshape回 [num_nodes, dim]
                fused = fused.view(-1, fused.shape[-1])
            else:
                # 单图情况
                graph_features_batched = graph_features.unsqueeze(0)
                text_features_batched = text_features.unsqueeze(0)

                fused = self.cross_attention(
                    query=graph_features_batched,
                    key=text_features_batched,
                    value=text_features_batched
                )

                fused = fused.squeeze(0)

        elif self.config['fusion_method'] == 'concat':
            fused = torch.cat([graph_features, text_features], dim=-1)

        elif self.config['fusion_method'] == 'gated':
            combined = torch.cat([graph_features, text_features], dim=-1)
            gate = self.gate(combined)
            fused = gate * graph_features + (1 - gate) * text_features

        else:
            fused = graph_features

        # Batch normalization
        fused = self.bn(fused)
        fused = self.dropout(fused)

        # 4. 时序建模（可选）
        if self.config['use_temporal']:
            # 添加时间维度
            fused = fused.unsqueeze(1)  # [num_nodes, 1, dim]
            fused, _ = self.lstm(fused)
            fused = fused.squeeze(1)  # [num_nodes, dim]

        # 5. 风险预测
        risk = self.risk_predictor(fused)  # [num_nodes, 1]

        return risk


def test_model():
    """测试模型"""
    from torch_geometric.data import Data

    print("="*60)
    print("测试模型")
    print("="*60)

    # 配置
    config = {
        'node_features': 7,
        'window_size': 20,
        'hidden_dim': 64,
        'num_layers': 3,
        'dropout': 0.3,
        'gnn_type': 'GAT',
        'fusion_method': 'cross_attention',
        'text_embed_dim': 32,
        'fusion_heads': 4,
        'use_temporal': True,
        'lstm_hidden': 64,
        'lstm_layers': 2,
        'output_dim': 1
    }

    # 创建模型
    model = BankRiskGNN(config)
    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 创建假数据
    num_nodes = 14
    feature_dim = config['node_features'] * config['window_size']

    x = torch.randn(num_nodes, feature_dim)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    edge_attr = torch.ones(edge_index.shape[1])

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    # 前向传播
    with torch.no_grad():
        output = model(data)

    print(f"\n输入形状: {x.shape}")
    print(f"边数量: {edge_index.shape[1]}")
    print(f"输出形状: {output.shape}")
    print(f"输出范围: [{output.min():.4f}, {output.max():.4f}]")

    print("\nModel test passed!")


if __name__ == "__main__":
    test_model()
