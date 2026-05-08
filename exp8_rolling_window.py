"""
Experiment 8: Rolling-window out-of-sample test.
Retrain every K=60 trading days on preceding W=500 days; evaluate next K=60 days.
"""
import os
import sys
import json
import yaml
import numpy as np
import pandas as pd
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'baselines'))

from data.dataloader import BankRiskDataset
from torch_geometric.data import Batch
from torch.utils.data import DataLoader
from exp_utils import Trainer, compute_metrics, set_seed, get_model

OUT_DIR = '/root/autodl-tmp/第二次交付文件/experiments_v3/results'
CONFIG_PATH = '/root/autodl-tmp/第二次交付文件/experiments_v3/configs/config_v3.yaml'

WINDOW_TRAIN = 500   # ~2 years for training
EVAL_STEP = 60       # ~3 months evaluation per slot
SEED = 42


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    # Determine date range
    full_ds = BankRiskDataset(
        data_root=config['data']['root_dir'],
        stock_file=config['data']['stock_file'],
        financial_file=config['data']['financial_file'],
        window_size=config['data']['window_size'],
        predict_horizon=config['data']['predict_horizon'],
        mode='all',
        train_ratio=1.0,
        val_ratio=0.0,
        correlation_threshold=config['network']['correlation_threshold'],
        rebuild_graph=False,
        graph_cache_suffix='roll_full',
    )
    n_total = len(full_ds)
    print(f"Total samples: {n_total}")

    # Build rolling windows
    windows = []
    start = WINDOW_TRAIN
    while start + EVAL_STEP <= n_total:
        train_idx = list(range(max(0, start - WINDOW_TRAIN), start))
        # Use last 10% of train as val
        val_size = int(0.1 * len(train_idx))
        val_idx = train_idx[-val_size:] if val_size > 0 else train_idx[-10:]
        train_idx = train_idx[:-val_size] if val_size > 0 else train_idx
        test_idx = list(range(start, min(start + EVAL_STEP, n_total)))
        windows.append((train_idx, val_idx, test_idx))
        start += EVAL_STEP

    print(f"Number of rolling windows: {len(windows)}")

    # Subset helper using PyG dataset slicing
    def make_loader(indices, shuffle=False, bs=32):
        sub = torch.utils.data.Subset(full_ds, indices)
        return DataLoader(sub, batch_size=bs, shuffle=shuffle,
                          collate_fn=lambda b: Batch.from_data_list(b))

    sample = next(iter(make_loader([0])))
    model_config = config['model'].copy()
    model_config['node_features'] = sample.x.shape[1] // config['data']['window_size']
    model_config['window_size'] = config['data']['window_size']

    results = []
    for i, (tr, vl, te) in enumerate(windows):
        set_seed(SEED + i)
        t0 = time.time()
        train_loader = make_loader(tr, shuffle=True, bs=config['training']['batch_size'])
        val_loader = make_loader(vl, shuffle=False, bs=config['training']['batch_size'])
        test_loader = make_loader(te, shuffle=False, bs=config['training']['batch_size'])

        model = get_model('Ours', model_config)
        trainer = Trainer(model, config, device='cuda')
        # Use shorter epochs for rolling
        trainer.train(train_loader, val_loader, epochs=20, verbose=False)
        pred, target = trainer.evaluate(test_loader)
        metrics = compute_metrics(pred, target)
        results.append({
            'window': i,
            'train_size': len(tr),
            'val_size': len(vl),
            'test_size': len(te),
            **metrics,
        })
        print(f"  Window {i}: MAE={metrics['MAE']:.5f} RMSE={metrics['RMSE']:.5f} "
              f"Spearman={metrics['Spearman']:.4f} ({time.time()-t0:.0f}s)")

    # Aggregate
    if results:
        agg = {}
        for k in ['MAE', 'RMSE', 'MSE', 'Spearman']:
            vals = [r[k] for r in results]
            agg[k + '_mean'] = float(np.mean(vals))
            agg[k + '_std'] = float(np.std(vals))
        print(f"\n========== Rolling-Window OOS ({len(results)} windows) ==========")
        print(f"MAE:      {agg['MAE_mean']:.5f} ± {agg['MAE_std']:.5f}")
        print(f"RMSE:     {agg['RMSE_mean']:.5f} ± {agg['RMSE_std']:.5f}")
        print(f"Spearman: {agg['Spearman_mean']:.4f} ± {agg['Spearman_std']:.4f}")
    else:
        agg = {}

    out = {'per_window': results, 'aggregated': agg}
    with open(os.path.join(OUT_DIR, 'exp8_rolling_results.json'), 'w') as f:
        json.dump(out, f, indent=2, default=str)


if __name__ == '__main__':
    main()
