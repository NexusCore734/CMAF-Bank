"""
Quick test to verify all baseline models can be instantiated.
"""

import sys
sys.path.append('..')

import torch
import yaml
from temporal_gcn import TemporalGCN
from graphsage import GraphSAGE
from graph_transformer import GraphTransformer
from lstm_attention import LSTMAttention
from gin import GIN
from stgcn import STGCN
from models.simple_model import SimpleBankRiskGNN
from data.dataloader import create_dataloaders


def test_model(model_name, model_class, model_config, sample_data):
    """Test if a model can be instantiated and do forward pass."""

    print(f"\nTesting {model_name}...")

    try:
        # Create model
        model = model_class(model_config)
        model.eval()

        # Forward pass
        with torch.no_grad():
            output = model(sample_data)

        # Check output
        assert output.shape[0] == sample_data.x.shape[0], \
            f"Output shape mismatch: {output.shape} vs {sample_data.x.shape}"
        assert not torch.isnan(output).any(), "Output contains NaN"
        assert not torch.isinf(output).any(), "Output contains Inf"

        num_params = sum(p.numel() for p in model.parameters())

        print(f"  [PASS] {model_name}: OK")
        print(f"    Parameters: {num_params:,}")
        print(f"    Output shape: {output.shape}")
        print(f"    Output range: [{output.min():.4f}, {output.max():.4f}]")

        return True

    except Exception as e:
        print(f"  [FAIL] {model_name}: FAILED")
        print(f"    Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("="*70)
    print("BASELINE MODELS TEST")
    print("="*70)

    # Load config
    with open('../configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Load a sample batch
    print("\nLoading sample data...")
    train_loader, _, _ = create_dataloaders(config)
    sample_data = next(iter(train_loader))

    print(f"  Sample batch size: {sample_data.x.shape[0]} nodes")
    print(f"  Feature dimension: {sample_data.x.shape[1]}")
    print(f"  Number of edges: {sample_data.edge_index.shape[1]}")

    # Model config
    input_features = sample_data.x.shape[1]
    model_config = config['model'].copy()
    model_config['node_features'] = input_features // config['data']['window_size']
    model_config['window_size'] = config['data']['window_size']

    print(f"  Node features: {model_config['node_features']}")
    print(f"  Window size: {model_config['window_size']}")
    print(f"  Hidden dim: {model_config['hidden_dim']}")

    # Test all models
    models = {
        'T-GCN': TemporalGCN,
        'GraphSAGE': GraphSAGE,
        'GraphTransformer': GraphTransformer,
        'LSTM-Attention': LSTMAttention,
        'GIN': GIN,
        'STGCN': STGCN,
        'Ours (SimpleBankRiskGNN)': SimpleBankRiskGNN
    }

    results = {}
    for model_name, model_class in models.items():
        success = test_model(model_name, model_class, model_config, sample_data)
        results[model_name] = success

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    passed = sum(results.values())
    total = len(results)

    print(f"\nPassed: {passed}/{total}")

    if passed == total:
        print("All models passed!")
    else:
        print("\nSome models failed:")
        for model_name, success in results.items():
            if not success:
                print(f"  - {model_name}")

    print("\n" + "="*70)


if __name__ == '__main__':
    main()
