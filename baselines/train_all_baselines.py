"""
Train all baseline models and compare with our method.
"""

import sys
sys.path.append('..')

import torch
import yaml
import argparse
import os
from pathlib import Path

from temporal_gcn import TemporalGCN
from graphsage import GraphSAGE
from graph_transformer import GraphTransformer
from lstm_attention import LSTMAttention
from gin import GIN
from stgcn import STGCN

from models.simple_model import SimpleBankRiskGNN
from models.trainer import Trainer
from data.dataloader import create_dataloaders


BASELINE_MODELS = {
    'T-GCN': TemporalGCN,
    'GraphSAGE': GraphSAGE,
    'GraphTransformer': GraphTransformer,
    'LSTM-Attention': LSTMAttention,
    'GIN': GIN,
    'STGCN': STGCN,
    'Ours': SimpleBankRiskGNN
}


def train_baseline(model_name, model_class, config):
    """Train a single baseline model."""

    print("\n" + "="*70)
    print(f"Training: {model_name}")
    print("="*70)

    # Load data
    train_loader, val_loader, test_loader = create_dataloaders(config)

    # Get input dimension
    sample_data = next(iter(train_loader))
    input_features = sample_data.x.shape[1]

    # Model config
    model_config = config['model'].copy()
    model_config['node_features'] = input_features // config['data']['window_size']
    model_config['window_size'] = config['data']['window_size']

    # Create model
    model = model_class(model_config)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Update experiment name
    config['experiment']['name'] = f"{model_name.lower().replace('-', '_')}_v1"

    # Create trainer
    trainer = Trainer(model, train_loader, val_loader, config)

    # Train
    trainer.train()

    # Test
    print(f"\nTesting {model_name}...")
    model.eval()
    test_loss = 0
    predictions = []
    targets = []

    with torch.no_grad():
        for data in test_loader:
            data = data.to(trainer.device)
            output = model(data)
            loss = trainer.criterion(output.squeeze(), data.y)

            test_loss += loss.item()
            predictions.append(output.cpu())
            targets.append(data.y.cpu())

    test_loss /= len(test_loader)
    predictions = torch.cat(predictions, dim=0).squeeze()
    targets = torch.cat(targets, dim=0)
    test_metrics = trainer._calculate_metrics(predictions, targets)

    print(f"\n{model_name} Results: MES={test_metrics['MES']:.4f} | CoVaR={test_metrics['CoVaR']:.4f} | MSE={test_metrics['MSE']:.6f}")

    return test_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='../configs/config.yaml')
    parser.add_argument('--models', nargs='+', default=None,
                       help='Models to train (default: all)')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Models to train
    models_to_train = args.models if args.models else list(BASELINE_MODELS.keys())

    # Results storage
    all_results = {}

    # Train each model
    for model_name in models_to_train:
        if model_name not in BASELINE_MODELS:
            print(f"Warning: Unknown model {model_name}, skipping...")
            continue

        try:
            model_class = BASELINE_MODELS[model_name]
            metrics = train_baseline(model_name, model_class, config)
            all_results[model_name] = metrics
        except Exception as e:
            print(f"\nError training {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Print comparison table
    print("\n" + "="*70)
    print("COMPARISON TABLE")
    print("="*70)

    metrics_list = ['MES', 'CoVaR', 'MSE']

    # Header
    header = f"{'Model':<20}"
    for metric in metrics_list:
        header += f"{metric:>12}"
    print(header)
    print("-"*70)

    # Results
    for model_name, metrics in all_results.items():
        row = f"{model_name:<20}"
        for metric in metrics_list:
            value = metrics.get(metric, 0.0)
            row += f"{value:>12.4f}"
        print(row)

    print("="*70)

    # Find best model for each metric (all lower is better)
    print("\nBest Models (lower is better):")
    for metric in metrics_list:
        best_model = min(all_results.items(), key=lambda x: x[1].get(metric, 999))
        print(f"  {metric:>12}: {best_model[0]} ({best_model[1].get(metric, 0):.4f})")

    print("\n" + "="*70)


if __name__ == '__main__':
    main()
