"""
Experiment 2: Crisis-window analysis (Table 3).
Uses predictions from exp1 - splits test by crisis vs non-crisis dates.

Crisis periods (defined by major Chinese banking stress episodes):
- 2015 stock market crash: 2015-06-15 to 2015-08-31
- 2016 bond market turbulence: 2016-12-01 to 2017-01-31
- 2018-19 trade war escalation: 2019-05-01 to 2019-08-31
- COVID-19: 2020-02-01 to 2020-04-30
- 2022 lockdown / property crisis: 2022-03-01 to 2022-05-31
- 2024 deflation shock: 2024-01-15 to 2024-03-15
"""
import os
import json
import numpy as np
import pandas as pd
from exp_utils import compute_metrics

OUT_DIR = '/root/autodl-tmp/第二次交付文件/experiments_v3/results'

CRISIS_PERIODS = [
    ('2015-06-15', '2015-08-31'),    # 2015 crash
    ('2016-12-01', '2017-01-31'),    # 2016 bond
    ('2019-05-01', '2019-08-31'),    # trade war
    ('2020-02-01', '2020-04-30'),    # COVID
    ('2022-03-01', '2022-05-31'),    # 2022 lockdown
    ('2024-01-15', '2024-03-15'),    # 2024 deflation
]

NUM_BANKS = 14


def is_crisis(date_str):
    d = pd.to_datetime(date_str)
    for s, e in CRISIS_PERIODS:
        if pd.to_datetime(s) <= d <= pd.to_datetime(e):
            return True
    return False


def main():
    pred_path = os.path.join(OUT_DIR, 'exp1_predictions.npz')
    dates_path = os.path.join(OUT_DIR, 'exp1_test_dates.json')

    if not os.path.exists(pred_path) or not os.path.exists(dates_path):
        print("Predictions not found. Run exp1 first.")
        return

    data = np.load(pred_path)
    targets = data['targets']
    with open(dates_path) as f:
        sample_dates = json.load(f)

    # Each sample produces NUM_BANKS predictions; build per-prediction date array
    n_samples = len(sample_dates)
    if len(targets) != n_samples * NUM_BANKS:
        print(f"WARN: target length {len(targets)} != n_samples*banks {n_samples * NUM_BANKS}")

    # Build crisis mask
    sample_in_crisis = np.array([is_crisis(target_start) for target_start, _ in sample_dates])
    pred_in_crisis = np.repeat(sample_in_crisis, NUM_BANKS)[:len(targets)]

    print(f"Test set: {len(targets)} predictions, {sample_in_crisis.sum()} crisis samples / {len(sample_in_crisis)} total samples")
    print(f"Crisis predictions: {pred_in_crisis.sum()}, Non-crisis: {(~pred_in_crisis).sum()}")

    results = {}
    keys = [k for k in data.files if k != 'targets']
    models_seen = set()
    for k in keys:
        # k = "ModelName__seedN"
        parts = k.split('__seed')
        if len(parts) != 2:
            continue
        model_name = parts[0]
        seed = int(parts[1])
        models_seen.add(model_name)
        pred = data[k]

        # Crisis subset
        if pred_in_crisis.sum() > 0:
            m_crisis = compute_metrics(pred[pred_in_crisis], targets[pred_in_crisis])
        else:
            m_crisis = {}
        m_noncrisis = compute_metrics(pred[~pred_in_crisis], targets[~pred_in_crisis])
        m_full = compute_metrics(pred, targets)

        results.setdefault(model_name, {'full': [], 'crisis': [], 'non_crisis': []})
        results[model_name]['full'].append(m_full)
        results[model_name]['crisis'].append(m_crisis)
        results[model_name]['non_crisis'].append(m_noncrisis)

    # Aggregate
    summary = {}
    for m, sub in results.items():
        s_summary = {}
        for period in ['full', 'crisis', 'non_crisis']:
            mlist = [d for d in sub[period] if d]
            if not mlist:
                continue
            metrics_keys = mlist[0].keys()
            s_summary[period] = {}
            for k in metrics_keys:
                vals = [d[k] for d in mlist]
                s_summary[period][f'{k}_mean'] = float(np.mean(vals))
                s_summary[period][f'{k}_std'] = float(np.std(vals))
        summary[m] = s_summary

    with open(os.path.join(OUT_DIR, 'exp2_crisis_results.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    # Print Table 3
    print("\n========== TABLE 3: Performance by Market Regime ==========")
    print(f"{'Model':<20} {'Full MAE':<18} {'NonCrisis MAE':<18} {'Crisis MAE':<18}")
    print('-' * 75)
    for m in sorted(models_seen):
        if m in summary and 'crisis' in summary[m]:
            full = summary[m]['full']
            nc = summary[m]['non_crisis']
            cr = summary[m]['crisis']
            print(f"{m:<20} "
                  f"{full['MAE_mean']:.5f}±{full['MAE_std']:.5f}   "
                  f"{nc['MAE_mean']:.5f}±{nc['MAE_std']:.5f}   "
                  f"{cr['MAE_mean']:.5f}±{cr['MAE_std']:.5f}")

    # Compute "our advantage" during crisis
    if 'Ours' in summary and 'T-GCN' in summary:
        ours_cr = summary['Ours']['crisis']['MAE_mean']
        ours_nc = summary['Ours']['non_crisis']['MAE_mean']
        tgcn_cr = summary['T-GCN']['crisis']['MAE_mean']
        tgcn_nc = summary['T-GCN']['non_crisis']['MAE_mean']
        print(f"\nOurs vs T-GCN improvement:")
        print(f"  Non-crisis: {(tgcn_nc - ours_nc)/tgcn_nc*100:.1f}%")
        print(f"  Crisis    : {(tgcn_cr - ours_cr)/tgcn_cr*100:.1f}%")


if __name__ == '__main__':
    main()
