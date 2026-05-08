"""
Build comprehensive final results document combining all experiments.
"""
import os
import json
import numpy as np

OUT_DIR = '/root/autodl-tmp/第二次交付文件/experiments_v3/results'
REPORT_PATH = '/root/autodl-tmp/第二次交付文件/experiments_v3/FINAL_RESULTS.md'


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fmt(v, fmt_str='.5f'):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return 'N/A'
    if fmt_str.startswith(':'):
        fmt_str = fmt_str[1:]
    return f"{v:{fmt_str}}"


def section_main_results():
    data = load_json(os.path.join(OUT_DIR, 'exp1_multiseed_results.json'))
    econ = load_json(os.path.join(OUT_DIR, 'exp6_econ_baselines_results.json'))
    if data is None:
        return "## Table 1: Main Results\n\n_Data not available._\n"

    md = "## Table 1: Performance comparison on bank systemic risk prediction\n\n"
    md += "_Mean ± std over 5 random seeds (42, 123, 456, 789, 2024)._\n\n"
    md += "| Method | MAE | RMSE | MSE | Spearman ρ |\n"
    md += "|--------|-----|------|-----|------------|\n"

    rows = []
    for m, r in data.items():
        agg = r['aggregated']
        rows.append((m, agg['MAE_mean'], agg))
    if econ:
        for m, met in econ.items():
            agg = {k+'_mean': v if not isinstance(v, dict) else 0
                   for k, v in met.items()}
            agg['MAE_mean'] = met.get('MAE', 0)
            agg['MAE_std'] = 0
            agg['RMSE_mean'] = met.get('RMSE', 0)
            agg['RMSE_std'] = 0
            agg['MSE_mean'] = met.get('MSE', 0)
            agg['Spearman_mean'] = met.get('Spearman', 0)
            agg['Spearman_std'] = 0
            rows.append((m, agg['MAE_mean'], agg))

    rows.sort(key=lambda x: x[1])

    for m, _, agg in rows:
        bold = '**' if m == 'Ours' else ''
        md += (f"| {bold}{m}{bold} | "
               f"{fmt(agg.get('MAE_mean'))}±{fmt(agg.get('MAE_std',0), ':.5f')} | "
               f"{fmt(agg.get('RMSE_mean'))}±{fmt(agg.get('RMSE_std',0), ':.5f')} | "
               f"{fmt(agg.get('MSE_mean'), ':.2e')} | "
               f"{fmt(agg.get('Spearman_mean'), ':.4f')}±{fmt(agg.get('Spearman_std',0), ':.4f')} |\n")

    return md


def section_crisis():
    data = load_json(os.path.join(OUT_DIR, 'exp2_crisis_results.json'))
    if data is None:
        return "## Table 3: Crisis vs Non-Crisis Performance\n\n_Data not available._\n"
    md = "## Table 3: Performance by Market Regime\n\n"
    md += ("Crisis periods: 2015 stock market crash (Jun-Aug 2015), "
           "2016 bond turbulence (Dec 2016-Jan 2017), trade war "
           "(May-Aug 2019), COVID-19 (Feb-Apr 2020), 2022 lockdowns "
           "(Mar-May 2022), 2024 deflation (Jan-Mar 2024).\n\n")
    md += "| Model | Full sample MAE | Non-crisis MAE | Crisis MAE | Crisis MAE / Non-crisis MAE |\n"
    md += "|-------|-----------------|----------------|------------|----------------------------|\n"

    rows = []
    for m, r in data.items():
        if 'crisis' not in r or 'MAE_mean' not in r['crisis']:
            continue
        full = r['full']['MAE_mean']
        nc = r['non_crisis']['MAE_mean']
        cr = r['crisis']['MAE_mean']
        rows.append((m, full, nc, cr))
    rows.sort(key=lambda x: x[3])  # by crisis MAE
    for m, full, nc, cr in rows:
        bold = '**' if m == 'Ours' else ''
        ratio = cr / max(nc, 1e-10)
        md += f"| {bold}{m}{bold} | {fmt(full)} | {fmt(nc)} | {fmt(cr)} | {ratio:.3f} |\n"

    if 'Ours' in data and 'T-GCN' in data:
        ours_cr = data['Ours']['crisis']['MAE_mean']
        ours_nc = data['Ours']['non_crisis']['MAE_mean']
        tgcn_cr = data['T-GCN']['crisis']['MAE_mean']
        tgcn_nc = data['T-GCN']['non_crisis']['MAE_mean']
        nc_imp = (tgcn_nc - ours_nc) / max(tgcn_nc, 1e-10) * 100
        cr_imp = (tgcn_cr - ours_cr) / max(tgcn_cr, 1e-10) * 100
        md += f"\n**Ours vs T-GCN improvement:**\n"
        md += f"- Non-crisis: {nc_imp:+.1f}%\n"
        md += f"- Crisis    : {cr_imp:+.1f}%\n"

    return md


def section_alt_networks():
    data = load_json(os.path.join(OUT_DIR, 'exp3_alt_network_results.json'))
    if data is None:
        return "## Table 4: Alternative Network Construction\n\n_Data not available._\n"
    md = "## Table 4: Robustness to Alternative Network Construction\n\n"
    md += "_Our model trained with each network type (3 seeds)._\n\n"
    md += "| Network method | # edges (undirected) | MAE | RMSE | Spearman |\n"
    md += "|----------------|---------------------|-----|------|----------|\n"

    label = {'correlation': 'Rolling Pearson', 'dcc': 'DCC-GARCH',
             'partial': 'Partial corr', 'granger': 'Granger causality'}
    for m, r in data.items():
        agg = r['aggregated']
        ne = r['per_seed'][0].get('num_edges', '?')
        md += (f"| {label.get(m, m)} | {ne} | "
               f"{fmt(agg['MAE_mean'])}±{fmt(agg['MAE_std'], ':.5f')} | "
               f"{fmt(agg['RMSE_mean'])}±{fmt(agg['RMSE_std'], ':.5f')} | "
               f"{fmt(agg['Spearman_mean'], ':.4f')}±{fmt(agg['Spearman_std'], ':.4f')} |\n")
    return md


def section_threshold():
    data = load_json(os.path.join(OUT_DIR, 'exp4_threshold_results.json'))
    if data is None:
        return "## Threshold Sensitivity\n\n_Data not available._\n"
    md = "## Table: Correlation Threshold Sensitivity\n\n"
    md += "| Threshold | # edges (undirected) | MAE | RMSE | Spearman |\n"
    md += "|-----------|---------------------|-----|------|----------|\n"
    for thr in sorted(data.keys(), key=float):
        agg = data[thr]['aggregated']
        ne = data[thr]['per_seed'][0].get('num_edges', '?')
        md += (f"| {thr} | {ne} | "
               f"{fmt(agg['MAE_mean'])}±{fmt(agg['MAE_std'], ':.5f')} | "
               f"{fmt(agg['RMSE_mean'])}±{fmt(agg['RMSE_std'], ':.5f')} | "
               f"{fmt(agg['Spearman_mean'], ':.4f')}±{fmt(agg['Spearman_std'], ':.4f')} |\n")
    return md


def section_covid():
    data = load_json(os.path.join(OUT_DIR, 'exp5_covid_results.json'))
    if data is None:
        return "## COVID Exclusion Test\n\n_Data not available._\n"
    md = "## COVID-19 Exclusion Test\n\n"
    md += "_Excluded period: 2020-02-01 to 2020-04-30. 3 seeds._\n\n"
    md += "| Setting | MAE | RMSE | Spearman |\n"
    md += "|---------|-----|------|----------|\n"
    label = {'full_sample': 'Full sample (incl. COVID)', 'excl_covid': 'Excluding COVID'}
    for k, r in data.items():
        agg = r['aggregated']
        md += (f"| {label.get(k, k)} | "
               f"{fmt(agg['MAE_mean'])}±{fmt(agg['MAE_std'], ':.5f')} | "
               f"{fmt(agg['RMSE_mean'])}±{fmt(agg['RMSE_std'], ':.5f')} | "
               f"{fmt(agg['Spearman_mean'], ':.4f')}±{fmt(agg['Spearman_std'], ':.4f')} |\n")
    return md


def section_rolling():
    data = load_json(os.path.join(OUT_DIR, 'exp8_rolling_results.json'))
    if data is None:
        return "## Rolling-Window OOS\n\n_Data not available._\n"
    md = "## Rolling-Window Out-of-Sample Test\n\n"
    md += "_Train on 500 days, evaluate next 60 days, slide forward, retrain. Each window uses different seed._\n\n"
    agg = data.get('aggregated', {})
    n_windows = len(data.get('per_window', []))
    if agg:
        md += f"**Aggregate over {n_windows} rolling windows:**\n\n"
        md += f"- MAE     : {agg['MAE_mean']:.5f} ± {agg['MAE_std']:.5f}\n"
        md += f"- RMSE    : {agg['RMSE_mean']:.5f} ± {agg['RMSE_std']:.5f}\n"
        md += f"- Spearman: {agg['Spearman_mean']:.4f} ± {agg['Spearman_std']:.4f}\n\n"
    md += "**Per-window results:**\n\n"
    md += "| Window | Train | Test | MAE | RMSE | Spearman |\n"
    md += "|--------|-------|------|-----|------|----------|\n"
    for r in data.get('per_window', []):
        md += (f"| {r['window']} | {r['train_size']} | {r['test_size']} | "
               f"{fmt(r['MAE'])} | {fmt(r['RMSE'])} | {fmt(r['Spearman'], ':.4f')} |\n")
    return md


def section_shap():
    data = load_json(os.path.join(OUT_DIR, 'exp7_shap_results.json'))
    if data is None:
        return "## Feature Importance\n\n_Data not available._\n"
    md = "## Feature Importance Analysis (Gradient × Input attribution)\n\n"
    md += "_Per-feature importance, normalized to sum to 1 within each subset._\n\n"
    md += "| Feature | Overall | Non-crisis | Crisis | Crisis/Non-crisis ratio |\n"
    md += "|---------|---------|------------|--------|------------------------|\n"
    feature_names = ['close', 'volume', 'return', 'volatility',
                     'sentiment_score', 'news_count', 'pctChg']
    for f in feature_names:
        if f in data:
            d = data[f]
            md += (f"| {f} | {d['overall']:.4f} | {d['non_crisis']:.4f} | "
                   f"{d['crisis']:.4f} | {d['crisis_ratio']:.3f} |\n")
    md += "\n**Aggregated by feature type:**\n\n"
    for k in ['fundamental_aggregate', 'sentiment_aggregate']:
        if k in data:
            d = data[k]
            label = 'Fundamental (close, volume, return, volatility, pctChg)' \
                    if 'fundamental' in k else 'Sentiment (sentiment_score, news_count)'
            md += (f"- **{label}**: overall={d['overall']:.4f}, "
                   f"non-crisis={d['non_crisis']:.4f}, "
                   f"crisis={d['crisis']:.4f}, "
                   f"crisis/non-crisis ratio={d['crisis_ratio']:.3f}\n")
    return md


def main():
    sections = [
        ("# Final Experimental Results — Manuscript V3 Revision\n\n",
         "Date: " + os.popen('date').read()),
        ("\n## Overview\n\n",
         "This report contains all supplementary experiments addressing reviewer comments:\n"
         "- Multi-seed evaluation (Reviewer #1.4 + #2.3): 5 seeds for main results\n"
         "- Crisis-window analysis (Reviewer #1.4): performance by market regime\n"
         "- Alternative network constructions (Reviewer #1.4): DCC-GARCH, partial corr, Granger\n"
         "- Threshold sensitivity (Reviewer #1.4): correlation threshold 0.3-0.7\n"
         "- COVID exclusion test (Reviewer #1.4): robustness check\n"
         "- Rolling-window OOS (Reviewer #1.4): time-period robustness\n"
         "- Feature attribution (Reviewer #1.1, #2.4): rigorous interpretability\n"
         "- Econometric baselines (Reviewer #1.4): DCC-GARCH, LASSO panel\n\n"),
        ("\n", section_main_results()),
        ("\n", section_crisis()),
        ("\n", section_alt_networks()),
        ("\n", section_threshold()),
        ("\n", section_covid()),
        ("\n", section_rolling()),
        ("\n", section_shap()),
    ]

    with open(REPORT_PATH, 'w') as f:
        for s in sections:
            for part in s:
                f.write(part)

    print(f"Final report saved to: {REPORT_PATH}")


if __name__ == '__main__':
    main()
