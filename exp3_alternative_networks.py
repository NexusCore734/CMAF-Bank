"""
Experiment 3: Alternative network construction (Table 4).
Test: correlation (baseline), DCC-GARCH, partial correlation, Granger causality.
Run our model with each network type, 3 seeds each.
"""
import os
import sys
import json
import yaml
import numpy as np
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'baselines'))

from data.dataloader import create_dataloaders
from exp_utils import Trainer, compute_metrics, aggregate_seeds, set_seed, get_model

OUT_DIR = '/root/autodl-tmp/第二次交付文件/experiments_v3/results'
CONFIG_PATH = '/root/autodl-tmp/第二次交付文件/experiments_v3/configs/config_v3.yaml'

NETWORK_METHODS = ['correlation', 'dcc', 'partial', 'granger']
SEEDS = [42, 123, 456]


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    all_results = {}
    for method in NETWORK_METHODS:
        print(f"\n===== Network: {method} =====")
        seed_metrics = []
        for seed in SEEDS:
            set_seed(seed)
            t0 = time.time()
            try:
                # Force rebuild graph for first seed of each method
                rebuild = (seed == SEEDS[0])
                train_loader, val_loader, test_loader = create_dataloaders(
                    config,
                    network_method=method,
                    rebuild_graph=rebuild,
                    graph_cache_suffix=f'main_{method}',
                )

                num_edges = train_loader.dataset.edge_index.shape[1] // 2
                if seed == SEEDS[0]:
                    print(f"  Network has {num_edges} edges (undirected)")

                sample = next(iter(train_loader))
                model_config = config['model'].copy()
                model_config['node_features'] = sample.x.shape[1] // config['data']['window_size']
                model_config['window_size'] = config['data']['window_size']

                model = get_model('Ours', model_config)
                trainer = Trainer(model, config, device='cuda')
                trainer.train(train_loader, val_loader, epochs=config['training']['epochs'], verbose=False)
                pred, target = trainer.evaluate(test_loader)
                metrics = compute_metrics(pred, target)
                metrics['num_edges'] = num_edges
                seed_metrics.append(metrics)
                print(f"  seed={seed}: MAE={metrics['MAE']:.5f} RMSE={metrics['RMSE']:.5f} "
                      f"Spearman={metrics['Spearman']:.4f} ({time.time()-t0:.0f}s)")
            except Exception as e:
                print(f"  seed={seed}: FAIL {type(e).__name__}: {e}")
                continue

        if seed_metrics:
            all_results[method] = {
                'per_seed': seed_metrics,
                'aggregated': aggregate_seeds(seed_metrics),
            }

    with open(os.path.join(OUT_DIR, 'exp3_alt_network_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print("\n========== TABLE 4: Alternative Network Construction ==========")
    print(f"{'Network':<20} {'MAE':<18} {'RMSE':<18} {'Spearman':<18}")
    print('-' * 75)
    for method in NETWORK_METHODS:
        if method in all_results:
            agg = all_results[method]['aggregated']
            label = {'correlation': 'Rolling Pearson',
                     'dcc': 'DCC-GARCH',
                     'partial': 'Partial corr',
                     'granger': 'Granger causality'}[method]
            print(f"{label:<20} "
                  f"{agg['MAE_mean']:.5f}±{agg['MAE_std']:.5f}   "
                  f"{agg['RMSE_mean']:.5f}±{agg['RMSE_std']:.5f}   "
                  f"{agg['Spearman_mean']:.4f}±{agg['Spearman_std']:.4f}")


if __name__ == '__main__':
    main()
