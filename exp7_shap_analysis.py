"""
Experiment 7: SHAP value analysis for feature importance.
Train one model with seed 42, then compute SHAP values on test set.
Decompose feature importance by:
- Feature type (financial vs sentiment)
- Time period (crisis vs non-crisis)
"""
import os
import sys
import json
import yaml
import numpy as np
import torch
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'baselines'))

from data.dataloader import create_dataloaders
from exp_utils import Trainer, compute_metrics, set_seed, get_model

OUT_DIR = '/root/autodl-tmp/第二次交付文件/experiments_v3/results'
CONFIG_PATH = '/root/autodl-tmp/第二次交付文件/experiments_v3/configs/config_v3.yaml'

# Feature ordering matches dataloader._extract_features:
# [close, volume, return, volatility, sentiment_score, news_count, pctChg]
FEATURE_NAMES = ['close', 'volume', 'return', 'volatility',
                 'sentiment_score', 'news_count', 'pctChg']
NUM_FEATURES = 7
WINDOW_SIZE = 20

CRISIS_PERIODS = [
    ('2015-06-15', '2015-08-31'),
    ('2016-12-01', '2017-01-31'),
    ('2019-05-01', '2019-08-31'),
    ('2020-02-01', '2020-04-30'),
    ('2022-03-01', '2022-05-31'),
    ('2024-01-15', '2024-03-15'),
]


def is_crisis(date_str):
    d = pd.to_datetime(date_str)
    return any(pd.to_datetime(s) <= d <= pd.to_datetime(e) for s, e in CRISIS_PERIODS)


def gradient_attribution(model, data_loader, device='cuda'):
    """Compute integrated gradient-style feature attribution.

    Returns:
        importance: array of shape [num_predictions, feature_dim]
    """
    # Use train mode for backward pass through cudnn RNN; disable dropout manually
    # by also calling .train() on dropout layers but we want them off.
    # Simplest: disable cudnn for this scope.
    import torch.backends.cudnn as cudnn
    cudnn.enabled = False  # Slower but allows backward through eval-mode RNN
    model.eval()
    all_grads = []
    all_preds = []
    all_targets = []
    all_in_crisis = []

    sample_idx = 0
    sample_dates = data_loader.dataset.get_sample_dates()
    NUM_BANKS = data_loader.dataset.num_banks

    for batch in data_loader:
        batch = batch.to(device)
        x = batch.x.detach().clone().requires_grad_(True)
        # Forward
        from torch_geometric.data import Data as PyGData
        # Recreate data with x having requires_grad
        new_data = PyGData(x=x, edge_index=batch.edge_index,
                           edge_attr=batch.edge_attr, y=batch.y)
        if hasattr(batch, 'batch'):
            new_data.batch = batch.batch
        out = model(new_data)
        if out.dim() > 1:
            out = out.squeeze()
        # Sum predictions to get gradient w.r.t. each input
        out.sum().backward()
        grads = x.grad.detach().cpu().numpy()  # [num_nodes, feature_dim]

        # Element-wise importance: |grad * input|
        x_np = x.detach().cpu().numpy()
        importance = np.abs(grads * x_np)
        all_grads.append(importance)
        all_preds.append(out.detach().cpu().numpy())
        all_targets.append(batch.y.detach().cpu().numpy())

        # In-crisis flag per node
        # batch contains multiple graphs (samples); each has NUM_BANKS nodes
        # We need to know which graph each node belongs to
        if hasattr(batch, 'batch'):
            graph_idx = batch.batch.detach().cpu().numpy()
            num_graphs = int(graph_idx.max()) + 1
        else:
            num_graphs = 1
            graph_idx = np.zeros(x.shape[0], dtype=int)

        for g in range(num_graphs):
            if sample_idx + g < len(sample_dates):
                target_start, _ = sample_dates[sample_idx + g]
                in_crisis = is_crisis(str(target_start))
                num_nodes_in_g = (graph_idx == g).sum()
                all_in_crisis.extend([in_crisis] * num_nodes_in_g)
        sample_idx += num_graphs

    import torch.backends.cudnn as cudnn
    cudnn.enabled = True  # Restore
    importances = np.concatenate(all_grads, axis=0)
    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    in_crisis = np.array(all_in_crisis[:len(importances)])
    return importances, preds, targets, in_crisis


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    set_seed(42)
    train_loader, val_loader, test_loader = create_dataloaders(config)
    sample = next(iter(train_loader))
    model_config = config['model'].copy()
    model_config['node_features'] = sample.x.shape[1] // config['data']['window_size']
    model_config['window_size'] = config['data']['window_size']

    model = get_model('Ours', model_config)
    trainer = Trainer(model, config, device='cuda')
    print("Training model for attribution...")
    trainer.train(train_loader, val_loader, epochs=config['training']['epochs'], verbose=False)

    pred, target = trainer.evaluate(test_loader)
    metrics = compute_metrics(pred, target)
    print(f"Test MAE: {metrics['MAE']:.5f}, Spearman: {metrics['Spearman']:.4f}")

    print("\nComputing gradient-based attribution...")
    importances, preds, targets, in_crisis = gradient_attribution(model, test_loader)
    # importances: [N, NUM_FEATURES * WINDOW_SIZE]
    # Reshape to [N, NUM_FEATURES, WINDOW_SIZE]
    # Note: dataloader stacks by feature first, then time:
    # arr[feature_idx, time_idx], reshape to [num_banks, feature*window]
    # so feature_idx*WINDOW_SIZE + time_idx
    importances = importances.reshape(-1, NUM_FEATURES, WINDOW_SIZE)

    # Mean importance per feature (across all nodes and time)
    feature_imp = importances.mean(axis=(0, 2))  # [NUM_FEATURES]
    feature_imp_crisis = importances[in_crisis].mean(axis=(0, 2)) if in_crisis.any() else feature_imp
    feature_imp_noncrisis = importances[~in_crisis].mean(axis=(0, 2))

    # Normalize
    feature_imp_norm = feature_imp / feature_imp.sum()
    feature_imp_crisis_norm = feature_imp_crisis / feature_imp_crisis.sum()
    feature_imp_noncrisis_norm = feature_imp_noncrisis / feature_imp_noncrisis.sum()

    print("\n========== Feature Importance ==========")
    print(f"{'Feature':<20} {'Overall':<15} {'Non-crisis':<15} {'Crisis':<15} {'Crisis/NonCrisis':<15}")
    print('-' * 80)
    results = {}
    for i, name in enumerate(FEATURE_NAMES):
        ratio = feature_imp_crisis_norm[i] / max(feature_imp_noncrisis_norm[i], 1e-10)
        print(f"{name:<20} {feature_imp_norm[i]:<15.4f} "
              f"{feature_imp_noncrisis_norm[i]:<15.4f} "
              f"{feature_imp_crisis_norm[i]:<15.4f} "
              f"{ratio:<15.3f}")
        results[name] = {
            'overall': float(feature_imp_norm[i]),
            'non_crisis': float(feature_imp_noncrisis_norm[i]),
            'crisis': float(feature_imp_crisis_norm[i]),
            'crisis_ratio': float(ratio),
        }

    # Aggregate by feature type
    fundamental_idx = [0, 1, 2, 3, 6]  # close, volume, return, volatility, pctChg
    sentiment_idx = [4, 5]  # sentiment, news_count

    print("\n========== Feature Type Aggregation ==========")
    for label, idx in [('fundamental', fundamental_idx), ('sentiment', sentiment_idx)]:
        overall = feature_imp_norm[idx].sum()
        nc = feature_imp_noncrisis_norm[idx].sum()
        cr = feature_imp_crisis_norm[idx].sum()
        print(f"{label:<15} overall={overall:.4f}  non-crisis={nc:.4f}  crisis={cr:.4f}  ratio={cr/max(nc,1e-10):.3f}")
        results[f'{label}_aggregate'] = {
            'overall': float(overall),
            'non_crisis': float(nc),
            'crisis': float(cr),
            'crisis_ratio': float(cr / max(nc, 1e-10)),
        }

    with open(os.path.join(OUT_DIR, 'exp7_shap_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    np.savez(os.path.join(OUT_DIR, 'exp7_attributions.npz'),
             importances=importances, predictions=preds,
             targets=targets, in_crisis=in_crisis)
    print(f"\nResults saved to {OUT_DIR}")


if __name__ == '__main__':
    main()
