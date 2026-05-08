"""
Experiment 1: Multi-seed main results (Table 1).
Train Ours + 6 baselines with 5 seeds each.
Save predictions + metrics for crisis analysis (Exp 2) reuse.
"""
import os
import sys
import json
import yaml
import torch
import numpy as np
import pandas as pd
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'baselines'))

from data.dataloader import create_dataloaders
from exp_utils import Trainer, compute_metrics, aggregate_seeds, set_seed, get_model

OUT_DIR = '/root/autodl-tmp/第二次交付文件/experiments_v3/results'
os.makedirs(OUT_DIR, exist_ok=True)

CONFIG_PATH = '/root/autodl-tmp/第二次交付文件/experiments_v3/configs/config_v3.yaml'
SEEDS = [42, 123, 456, 789, 2024]
MODELS = ['Ours', 'T-GCN', 'GraphTransformer', 'LSTM-Attention', 'GraphSAGE', 'STGCN', 'GIN']


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    # Load data once - features are deterministic, only model init varies by seed
    print("Loading data (once)...")
    t0 = time.time()
    set_seed(42)
    train_loader, val_loader, test_loader = create_dataloaders(config)
    print(f"Data loaded in {time.time()-t0:.1f}s. "
          f"Train={len(train_loader.dataset)}, Val={len(val_loader.dataset)}, Test={len(test_loader.dataset)}")

    all_results = {}        # model -> list of metric dicts (one per seed)
    all_predictions = {}    # model -> seed -> predictions (np.array)
    test_targets_global = None
    test_dates_global = None

    for model_name in MODELS:
        print(f"\n===== Model: {model_name} =====", flush=True)
        seed_metrics = []
        all_predictions[model_name] = {}

        for seed in SEEDS:
            set_seed(seed)

            sample = next(iter(train_loader))
            model_config = config['model'].copy()
            model_config['node_features'] = sample.x.shape[1] // config['data']['window_size']
            model_config['window_size'] = config['data']['window_size']

            t0 = time.time()
            try:
                model = get_model(model_name, model_config)
            except Exception as e:
                print(f"  seed={seed}: FAIL to build {model_name}: {e}", flush=True)
                continue

            try:
                trainer = Trainer(model, config, device='cuda')
                trainer.train(train_loader, val_loader, epochs=config['training']['epochs'], verbose=False)
                pred, target = trainer.evaluate(test_loader)
                metrics = compute_metrics(pred, target)
                elapsed = time.time() - t0
                print(f"  seed={seed}: MAE={metrics['MAE']:.5f} RMSE={metrics['RMSE']:.5f} "
                      f"Spearman={metrics['Spearman']:.4f} ({elapsed:.0f}s)", flush=True)
                seed_metrics.append(metrics)
                all_predictions[model_name][seed] = pred
            except Exception as e:
                print(f"  seed={seed}: TRAIN FAIL: {type(e).__name__}: {e}", flush=True)
                continue

            if test_targets_global is None:
                test_targets_global = target
                # Compute test sample dates per-graph (each sample produces 14 nodes)
                test_dates_global = test_loader.dataset.get_sample_dates()

        all_results[model_name] = {
            'per_seed': seed_metrics,
            'aggregated': aggregate_seeds(seed_metrics),
        }

    # Save full results
    with open(os.path.join(OUT_DIR, 'exp1_multiseed_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    # Save predictions (for crisis-window reuse)
    np.savez(os.path.join(OUT_DIR, 'exp1_predictions.npz'),
             targets=np.asarray(test_targets_global),
             **{f'{m}__seed{s}': np.asarray(p)
                for m, sd in all_predictions.items() for s, p in sd.items()})

    # Save dates
    dates_str = [(str(s), str(e)) for s, e in test_dates_global]
    with open(os.path.join(OUT_DIR, 'exp1_test_dates.json'), 'w') as f:
        json.dump(dates_str, f)

    # Print summary table
    print("\n\n========== SUMMARY TABLE (Mean ± Std across 5 seeds) ==========")
    print(f"{'Model':<20} {'MAE':<18} {'RMSE':<18} {'Spearman':<18} {'MSE':<15}")
    print('-' * 95)
    for m in MODELS:
        if m in all_results:
            agg = all_results[m]['aggregated']
            print(f"{m:<20} "
                  f"{agg['MAE_mean']:.5f}±{agg['MAE_std']:.5f}   "
                  f"{agg['RMSE_mean']:.5f}±{agg['RMSE_std']:.5f}   "
                  f"{agg['Spearman_mean']:.4f}±{agg['Spearman_std']:.4f}   "
                  f"{agg['MSE_mean']:.2e}")

    print(f"\nResults saved to {OUT_DIR}")


if __name__ == '__main__':
    main()
