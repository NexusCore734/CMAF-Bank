"""
Experiment 5: COVID-19 exclusion test.
Train+evaluate excluding 2020-02-01 to 2020-04-30.
3 seeds.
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

SEEDS = [42, 123, 456]
COVID_START = '2020-02-01'
COVID_END = '2020-04-30'


def run_one(config, exclude=False, label=''):
    seed_metrics = []
    for seed in SEEDS:
        set_seed(seed)
        t0 = time.time()
        kwargs = dict(rebuild_graph=(seed == SEEDS[0]),
                      graph_cache_suffix=f'covid_{label}')
        if exclude:
            kwargs['excluded_dates'] = (COVID_START, COVID_END)
        train_loader, val_loader, test_loader = create_dataloaders(config, **kwargs)
        sample = next(iter(train_loader))
        model_config = config['model'].copy()
        model_config['node_features'] = sample.x.shape[1] // config['data']['window_size']
        model_config['window_size'] = config['data']['window_size']
        model = get_model('Ours', model_config)
        trainer = Trainer(model, config, device='cuda')
        trainer.train(train_loader, val_loader, epochs=config['training']['epochs'], verbose=False)
        pred, target = trainer.evaluate(test_loader)
        metrics = compute_metrics(pred, target)
        seed_metrics.append(metrics)
        print(f"  [{label}] seed={seed}: MAE={metrics['MAE']:.5f} ({time.time()-t0:.0f}s)")
    return seed_metrics


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    print("===== Including COVID =====")
    full = run_one(config, exclude=False, label='full')

    print("\n===== Excluding COVID =====")
    excl = run_one(config, exclude=True, label='exclude')

    results = {
        'full_sample': {
            'per_seed': full,
            'aggregated': aggregate_seeds(full),
        },
        'excl_covid': {
            'per_seed': excl,
            'aggregated': aggregate_seeds(excl),
        },
    }
    with open(os.path.join(OUT_DIR, 'exp5_covid_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print("\n========== COVID Exclusion Test ==========")
    for label, r in results.items():
        agg = r['aggregated']
        print(f"{label:<15} MAE={agg['MAE_mean']:.5f}±{agg['MAE_std']:.5f}  "
              f"RMSE={agg['RMSE_mean']:.5f}±{agg['RMSE_std']:.5f}  "
              f"Spearman={agg['Spearman_mean']:.4f}")


if __name__ == '__main__':
    main()
