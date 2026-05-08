"""
Experiment 9: Generate all figures and final results document.
Reads results from previous experiments and produces:
- Updated comparison plot (Fig 2)
- Crisis vs non-crisis bar chart
- SHAP feature importance plot
- Threshold sensitivity plot
- Rolling-window OOS distribution plot
- Risk decomposition plot
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

OUT_DIR = '/root/autodl-tmp/第二次交付文件/experiments_v3/results'
FIG_DIR = '/root/autodl-tmp/第二次交付文件/experiments_v3/figures'
os.makedirs(FIG_DIR, exist_ok=True)


def safe_load(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def fig_main_comparison(out=None):
    """Bar chart of MAE across models with error bars."""
    data = safe_load(os.path.join(OUT_DIR, 'exp1_multiseed_results.json'))
    econ = safe_load(os.path.join(OUT_DIR, 'exp6_econ_baselines_results.json'))
    if data is None:
        return

    models = []
    mae_means = []
    mae_stds = []
    spearman_means = []
    for m, r in data.items():
        agg = r['aggregated']
        models.append(m)
        mae_means.append(agg['MAE_mean'])
        mae_stds.append(agg['MAE_std'])
        spearman_means.append(agg.get('Spearman_mean', 0))

    if econ:
        for m, met in econ.items():
            models.append(m)
            mae_means.append(met['MAE'])
            mae_stds.append(0.0)
            spearman_means.append(met.get('Spearman', 0))

    # Sort by MAE
    order = np.argsort(mae_means)
    models = [models[i] for i in order]
    mae_means = [mae_means[i] for i in order]
    mae_stds = [mae_stds[i] for i in order]
    spearman_means = [spearman_means[i] for i in order]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = ['#2C7BB6' if m == 'Ours' else '#D7191C' if m == 'Ours' else '#888888'
              for m in models]
    colors = ['#1f77b4' if m == 'Ours' else '#d62728' for m in models]
    colors = []
    for m in models:
        if m == 'Ours':
            colors.append('#d62728')
        elif m in ['DCC-GARCH', 'LASSO']:
            colors.append('#ff7f0e')
        else:
            colors.append('#1f77b4')

    bars = axes[0].bar(range(len(models)), mae_means, yerr=mae_stds, capsize=4, color=colors)
    axes[0].set_xticks(range(len(models)))
    axes[0].set_xticklabels(models, rotation=30, ha='right')
    axes[0].set_ylabel('MAE')
    axes[0].set_title('Test MAE Across Models (mean ± std over 5 seeds)')
    axes[0].grid(axis='y', alpha=0.3)

    axes[1].bar(range(len(models)), spearman_means, color=colors)
    axes[1].set_xticks(range(len(models)))
    axes[1].set_xticklabels(models, rotation=30, ha='right')
    axes[1].set_ylabel('Spearman ρ')
    axes[1].set_title('Spearman Rank Correlation')
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out = out or os.path.join(FIG_DIR, 'fig_main_comparison.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.savefig(out.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved {out}")


def fig_crisis_analysis(out=None):
    data = safe_load(os.path.join(OUT_DIR, 'exp2_crisis_results.json'))
    if data is None:
        return

    models = list(data.keys())
    # Filter to those with crisis data
    models = [m for m in models if 'crisis' in data[m] and 'MAE_mean' in data[m]['crisis']]
    full_mae = [data[m]['full']['MAE_mean'] for m in models]
    nc_mae = [data[m]['non_crisis']['MAE_mean'] for m in models]
    cr_mae = [data[m]['crisis']['MAE_mean'] for m in models]

    # Sort by crisis MAE
    order = np.argsort(cr_mae)
    models = [models[i] for i in order]
    full_mae = [full_mae[i] for i in order]
    nc_mae = [nc_mae[i] for i in order]
    cr_mae = [cr_mae[i] for i in order]

    x = np.arange(len(models))
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w, full_mae, w, label='Full sample', color='#888888')
    ax.bar(x, nc_mae, w, label='Non-crisis', color='#2ca02c')
    ax.bar(x + w, cr_mae, w, label='Crisis', color='#d62728')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha='right')
    ax.set_ylabel('MAE')
    ax.set_title('Performance by Market Regime')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    out = out or os.path.join(FIG_DIR, 'fig_crisis.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.savefig(out.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved {out}")


def fig_threshold(out=None):
    data = safe_load(os.path.join(OUT_DIR, 'exp4_threshold_results.json'))
    if data is None:
        return
    thresholds = sorted([float(k) for k in data.keys()])
    mae_means = [data[str(t)]['aggregated']['MAE_mean'] for t in thresholds]
    mae_stds = [data[str(t)]['aggregated']['MAE_std'] for t in thresholds]
    edges = [data[str(t)]['per_seed'][0]['num_edges'] for t in thresholds]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.errorbar(thresholds, mae_means, yerr=mae_stds, marker='o',
                 markersize=8, color='#d62728', linewidth=2, label='MAE')
    ax1.set_xlabel('Correlation threshold')
    ax1.set_ylabel('Test MAE', color='#d62728')
    ax1.tick_params(axis='y', labelcolor='#d62728')
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(thresholds, edges, marker='s', color='#1f77b4', linewidth=2, label='# edges')
    ax2.set_ylabel('# undirected edges', color='#1f77b4')
    ax2.tick_params(axis='y', labelcolor='#1f77b4')

    plt.title('Sensitivity to Correlation Threshold')
    plt.tight_layout()
    out = out or os.path.join(FIG_DIR, 'fig_threshold.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.savefig(out.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved {out}")


def fig_alt_networks(out=None):
    data = safe_load(os.path.join(OUT_DIR, 'exp3_alt_network_results.json'))
    if data is None:
        return
    methods = list(data.keys())
    labels = {'correlation': 'Pearson', 'dcc': 'DCC-GARCH',
              'partial': 'Partial corr', 'granger': 'Granger'}
    means = [data[m]['aggregated']['MAE_mean'] for m in methods]
    stds = [data[m]['aggregated']['MAE_std'] for m in methods]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(range(len(methods)), means, yerr=stds, color='#1f77b4', capsize=4)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([labels.get(m, m) for m in methods])
    ax.set_ylabel('Test MAE')
    ax.set_title('Robustness to Network Construction')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    out = out or os.path.join(FIG_DIR, 'fig_alt_networks.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.savefig(out.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved {out}")


def fig_rolling(out=None):
    data = safe_load(os.path.join(OUT_DIR, 'exp8_rolling_results.json'))
    if data is None:
        return
    per_window = data.get('per_window', [])
    if not per_window:
        return
    windows = [r['window'] for r in per_window]
    maes = [r['MAE'] for r in per_window]
    spearmans = [r['Spearman'] for r in per_window]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(windows, maes, marker='o', color='#1f77b4')
    axes[0].axhline(np.mean(maes), color='red', linestyle='--', label=f'mean={np.mean(maes):.4f}')
    axes[0].set_xlabel('Rolling window index')
    axes[0].set_ylabel('Test MAE')
    axes[0].set_title('Rolling-Window OOS: MAE per window')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(windows, spearmans, marker='s', color='#2ca02c')
    axes[1].axhline(np.mean(spearmans), color='red', linestyle='--', label=f'mean={np.mean(spearmans):.3f}')
    axes[1].set_xlabel('Rolling window index')
    axes[1].set_ylabel('Spearman')
    axes[1].set_title('Rolling-Window OOS: Spearman per window')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    out = out or os.path.join(FIG_DIR, 'fig_rolling.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.savefig(out.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved {out}")


def fig_shap(out=None):
    data = safe_load(os.path.join(OUT_DIR, 'exp7_shap_results.json'))
    if data is None:
        return
    feature_names = ['close', 'volume', 'return', 'volatility',
                     'sentiment_score', 'news_count', 'pctChg']
    feat_data = {f: data[f] for f in feature_names if f in data}
    overall = [feat_data[f]['overall'] for f in feature_names]
    nc = [feat_data[f]['non_crisis'] for f in feature_names]
    cr = [feat_data[f]['crisis'] for f in feature_names]
    x = np.arange(len(feature_names))
    w = 0.28
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, overall, w, label='Overall', color='#888')
    ax.bar(x, nc, w, label='Non-crisis', color='#2ca02c')
    ax.bar(x + w, cr, w, label='Crisis', color='#d62728')
    ax.set_xticks(x)
    ax.set_xticklabels(feature_names, rotation=30, ha='right')
    ax.set_ylabel('Normalized importance')
    ax.set_title('Feature Importance: Overall, Non-crisis, Crisis')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    out = out or os.path.join(FIG_DIR, 'fig_shap.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.savefig(out.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved {out}")


def fig_covid(out=None):
    data = safe_load(os.path.join(OUT_DIR, 'exp5_covid_results.json'))
    if data is None:
        return
    labels = ['Full sample (incl. COVID)', 'Excluding COVID']
    means = [data['full_sample']['aggregated']['MAE_mean'],
             data['excl_covid']['aggregated']['MAE_mean']]
    stds = [data['full_sample']['aggregated']['MAE_std'],
            data['excl_covid']['aggregated']['MAE_std']]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(labels, means, yerr=stds, color=['#888888', '#2ca02c'], capsize=6)
    ax.set_ylabel('MAE')
    ax.set_title('COVID Exclusion Test (Our model, 3 seeds)')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    out = out or os.path.join(FIG_DIR, 'fig_covid.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.savefig(out.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved {out}")


def main():
    fig_main_comparison()
    fig_crisis_analysis()
    fig_alt_networks()
    fig_threshold()
    fig_rolling()
    fig_shap()
    fig_covid()
    print(f"\nAll figures saved to {FIG_DIR}")


if __name__ == '__main__':
    main()
