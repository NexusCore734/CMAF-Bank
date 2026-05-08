"""
Model evaluation script with comprehensive metrics.
"""

import torch
import yaml
import numpy as np
import argparse
import os
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import mean_squared_error, mean_absolute_error
from models.simple_model import SimpleBankRiskGNN
from models.bank_risk_gnn import BankRiskGNN
from data.dataloader import create_dataloaders


def evaluate_model(checkpoint_path, config_path='configs/config.yaml'):
    """
    Evaluate a trained model.

    Args:
        checkpoint_path: Path to model checkpoint
        config_path: Path to configuration file
    """

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("="*70)
    print("MODEL EVALUATION")
    print("="*70)
    print(f"\nCheckpoint: {checkpoint_path}")

    # Load data
    print("\nLoading data...")
    _, _, test_loader = create_dataloaders(config)

    # Determine model type and create model
    sample_data = next(iter(test_loader))
    input_features = sample_data.x.shape[1]

    model_config = config['model'].copy()
    model_config['node_features'] = input_features // config['data']['window_size']
    model_config['window_size'] = config['data']['window_size']

    # Try loading as SimpleBankRiskGNN first
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    if 'gat1.att_src' in checkpoint['model_state_dict']:
        print("Model type: SimpleBankRiskGNN")
        model = SimpleBankRiskGNN(model_config)
    else:
        print("Model type: BankRiskGNN")
        model = BankRiskGNN(model_config)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Collect predictions
    print("\nGenerating predictions...")
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for data in test_loader:
            output = model(data)
            all_predictions.append(output.numpy())
            all_targets.append(data.y.numpy())

    predictions = np.concatenate(all_predictions)
    targets = np.concatenate(all_targets)

    # Calculate metrics
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)

    # PRIMARY METRICS - Ranking Correlation
    print("\n[1] PRIMARY METRICS - Ranking Correlation")
    print("-"*70)
    spearman_corr, spearman_p = spearmanr(predictions, targets)
    kendall_tau, kendall_p = kendalltau(predictions, targets)
    ic = np.corrcoef(predictions, targets)[0, 1]  # Information Coefficient

    print(f"Spearman Correlation: {spearman_corr:.4f} (p={spearman_p:.2e})")
    print(f"Kendall's Tau:        {kendall_tau:.4f} (p={kendall_p:.2e})")
    print(f"IC (Pearson):         {ic:.4f}")

    # SECONDARY METRICS - Error Measures
    print("\n[2] SECONDARY METRICS - Error Measures")
    print("-"*70)
    mae = mean_absolute_error(targets, predictions)
    mse = mean_squared_error(targets, predictions)
    rmse = np.sqrt(mse)

    print(f"MAE:  {mae:.6f}")
    print(f"MSE:  {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")

    # Ranking performance
    print("\n[3] RANKING PERFORMANCE")
    print("-"*70)

    target_quartiles = np.percentile(targets, [25, 50, 75])
    pred_quartiles = np.percentile(predictions, [25, 50, 75])

    def classify_risk(values, quartiles):
        classes = np.zeros(len(values), dtype=int)
        classes[values <= quartiles[0]] = 0
        classes[(values > quartiles[0]) & (values <= quartiles[1])] = 1
        classes[(values > quartiles[1]) & (values <= quartiles[2])] = 2
        classes[values > quartiles[2]] = 3
        return classes

    true_classes = classify_risk(targets, target_quartiles)
    pred_classes = classify_risk(predictions, pred_quartiles)

    exact_accuracy = np.mean(true_classes == pred_classes)
    within_one = np.mean(np.abs(true_classes - pred_classes) <= 1)

    print(f"Exact Quartile Match: {exact_accuracy*100:.2f}%")
    print(f"Within ±1 Level:      {within_one*100:.2f}%")

    # Top-K accuracy
    print("\n[4] HIGH-RISK IDENTIFICATION")
    print("-"*70)

    for k_pct in [10, 20, 30]:
        k = int(len(targets) * k_pct / 100)
        true_topk = set(np.argsort(targets)[-k:])
        pred_topk = set(np.argsort(predictions)[-k:])
        overlap = len(true_topk & pred_topk)
        precision = overlap / k

        print(f"Top {k_pct}% Precision: {precision*100:.1f}% ({overlap}/{k})")

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    if spearman_corr > 0.3:
        status = "GOOD"
    elif spearman_corr > 0.15:
        status = "MODERATE"
    else:
        status = "WEAK"

    print(f"\nRanking Quality: {status}")
    print(f"  Spearman Correlation: {spearman_corr:.3f}")
    print(f"  Kendall's Tau: {kendall_tau:.3f}")
    print(f"  Within 1 Level: {within_one*100:.1f}%")

    print("\n" + "="*70)

    return {
        'spearman': spearman_corr,
        'kendall': kendall_tau,
        'ic': ic,
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'exact_match': exact_accuracy,
        'within_one': within_one
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate trained model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to config file')

    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        exit(1)

    metrics = evaluate_model(args.checkpoint, args.config)
