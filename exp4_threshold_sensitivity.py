"""
Experiment 4: Correlation threshold sensitivity.
Test thresholds 0.3, 0.4, 0.5, 0.6, 0.7 with 3 seeds each.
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

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
SEEDS = [42, 123, 456]


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    all_results = {}
    for thr in THRESHOLDS:
        print(f"\n===== Threshold: {thr} =====")
        config_local = yaml.safe_load(open(CONFIG_PATH))
        config_local['network']['correlation_threshold'] = thr
        seed_metrics = []
        for seed in SEEDS:
            set_seed(seed)
            t0 = time.time()
            try:
                rebuild = (seed == SEEDS[0])
                train_loader, val_loader, test_loader = create_dataloaders(
                    config_local,
                    rebuild_graph=rebuild,
                    graph_cache_suffix=f'thr_{thr}',
                )
                num_edges = train_loader.dataset.edge_index.shape[1] // 2
                if seed == SEEDS[0]:
                    print(f"  Edges: {num_edges}")
                sample = next(iter(train_loader))
                model_config = config_local['model'].copy()
                model_config['node_features'] = sample.x.shape[1] // config_local['data']['window_size']
                model_config['window_size'] = config_local['data']['window_size']

                model = get_model('Ours', model_config)
                trainer = Trainer(model, config_local, device='cuda')
                trainer.train(train_loader, val_loader, epochs=config_local['training']['epochs'], verbose=False)
                pred, target = trainer.evaluate(test_loader)
                metrics = compute_metrics(pred, target)
                metrics['num_edges'] = num_edges
                seed_metrics.append(metrics)
                print(f"  seed={seed}: MAE={metrics['MAE']:.5f} ({time.time()-t0:.0f}s)")
            except Exception as e:
                print(f"  seed={seed}: FAIL {e}")

        if seed_metrics:
            all_results[str(thr)] = {
                'per_seed': seed_metrics,
                'aggregated': aggregate_seeds(seed_metrics),
            }

    with open(os.path.join(OUT_DIR, 'exp4_threshold_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print("\n========== Threshold Sensitivity ==========")
    print(f"{'Threshold':<12} {'#Edges':<10} {'MAE':<18} {'RMSE':<18} {'Spearman':<15}")
    print('-' * 75)
    for thr in THRESHOLDS:
        if str(thr) in all_results:
            agg = all_results[str(thr)]['aggregated']
            ne = all_results[str(thr)]['per_seed'][0]['num_edges']
            print(f"{thr:<12} {ne:<10} "
                  f"{agg['MAE_mean']:.5f}±{agg['MAE_std']:.5f}   "
                  f"{agg['RMSE_mean']:.5f}±{agg['RMSE_std']:.5f}   "
                  f"{agg['Spearman_mean']:.4f}")


if __name__ == '__main__':
    main()
