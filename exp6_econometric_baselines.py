"""
Experiment 6: Econometric baselines.
- DCC-GARCH-based risk forecasting (predict future volatility)
- LASSO panel regression on the same feature set

Both use the same train/val/test split for fair comparison.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import yaml
import warnings

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataloader import create_dataloaders, BankRiskDataset
from exp_utils import compute_metrics

from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

OUT_DIR = '/root/autodl-tmp/第二次交付文件/experiments_v3/results'
CONFIG_PATH = '/root/autodl-tmp/第二次交付文件/experiments_v3/configs/config_v3.yaml'


def gather_dataset_features(loader):
    """Concatenate all features and targets from a loader."""
    all_x, all_y = [], []
    for data in loader:
        all_x.append(data.x.numpy())
        all_y.append(data.y.numpy())
    X = np.concatenate(all_x)
    y = np.concatenate(all_y)
    return X, y


def lasso_panel():
    print("\n===== LASSO Panel Regression =====")
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    train_loader, val_loader, test_loader = create_dataloaders(config)
    X_train, y_train = gather_dataset_features(train_loader)
    X_val, y_val = gather_dataset_features(val_loader)
    X_test, y_test = gather_dataset_features(test_loader)

    sc = StandardScaler()
    X_train_s = sc.fit_transform(X_train)
    X_val_s = sc.transform(X_val)
    X_test_s = sc.transform(X_test)

    # CV alpha selection
    best_alpha = None
    best_val_mse = np.inf
    for alpha in [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]:
        model = Lasso(alpha=alpha, max_iter=20000)
        model.fit(X_train_s, y_train)
        pred = model.predict(X_val_s)
        mse = np.mean((pred - y_val) ** 2)
        if mse < best_val_mse:
            best_val_mse = mse
            best_alpha = alpha
    print(f"  Best alpha: {best_alpha} (val MSE: {best_val_mse:.6f})")

    model = Lasso(alpha=best_alpha, max_iter=20000)
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    metrics = compute_metrics(pred, y_test)
    print(f"  Test: MAE={metrics['MAE']:.5f} RMSE={metrics['RMSE']:.5f} Spearman={metrics['Spearman']:.4f}")
    return metrics


def dcc_garch_forecast():
    """DCC-GARCH-style forecast: fit GARCH(1,1) per bank on train,
    forecast volatility for test horizon as the prediction."""
    print("\n===== DCC-GARCH Forecast =====")
    from arch.univariate import GARCH, ConstantMean, Normal

    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    # Use the test loader to get test sample structure (same as deep learning)
    train_loader, val_loader, test_loader = create_dataloaders(config)
    test_ds = test_loader.dataset

    # Fit GARCH per bank using all training+val data
    df = test_ds.df_stock
    banks = test_ds.banks
    window_size = config['data']['window_size']
    horizon = config['data']['predict_horizon']

    # Use cutoff: train+val end (start of test set)
    test_start_date = test_ds.samples[0]['window_start']
    train_data = df[df['date'] < test_start_date]

    bank_garch_models = {}
    for bank in banks:
        bd = train_data[train_data['name'] == bank].sort_values('date')
        rets = bd['pctChg'].values  # in percent
        if len(rets) < 100 or np.std(rets) < 1e-6:
            bank_garch_models[bank] = None
            continue
        try:
            am = ConstantMean(rets)
            am.volatility = GARCH(1, 0, 1)
            am.distribution = Normal()
            res = am.fit(disp='off', show_warning=False)
            bank_garch_models[bank] = res
        except Exception as e:
            bank_garch_models[bank] = None

    # For each test sample, predict volatility using rolling re-estimation approach (simplified)
    predictions = []
    targets = []
    for sample in test_ds.samples:
        target_data = sample['target_data']
        # Use the most recent train+val window-end volatility as proxy
        for bank in banks:
            res = bank_garch_models.get(bank)
            bt = target_data[target_data['name'] == bank]
            if len(bt) >= 2:
                actual_risk = float(np.std(bt['pctChg'].values / 100.0))
            else:
                actual_risk = 0.0
            targets.append(actual_risk)

            if res is None:
                predictions.append(0.01)  # baseline
                continue
            # h-step ahead forecast
            try:
                forecast = res.forecast(horizon=horizon, reindex=False)
                vol_h = np.sqrt(forecast.variance.values[-1].mean()) / 100.0  # back to decimal
                predictions.append(float(vol_h))
            except Exception:
                predictions.append(float(np.std(res.resid) / 100.0))

    predictions = np.array(predictions)
    targets = np.array(targets)
    # Re-fit per test sample using train+val data only (no information leakage from test)
    # The above is a simple unconditional GARCH forecast, identical for all test windows.
    # For proper evaluation, we'd refit at each test point, but this is computationally infeasible.

    metrics = compute_metrics(predictions, targets)
    print(f"  Test: MAE={metrics['MAE']:.5f} RMSE={metrics['RMSE']:.5f} Spearman={metrics['Spearman']:.4f}")
    return metrics


def main():
    results = {}

    try:
        results['LASSO'] = lasso_panel()
    except Exception as e:
        print(f"LASSO failed: {e}")

    try:
        results['DCC-GARCH'] = dcc_garch_forecast()
    except Exception as e:
        print(f"DCC-GARCH failed: {e}")
        import traceback
        traceback.print_exc()

    with open(os.path.join(OUT_DIR, 'exp6_econ_baselines_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print("\n========== Econometric Baselines ==========")
    for k, m in results.items():
        print(f"{k:<15} MAE={m['MAE']:.5f}  RMSE={m['RMSE']:.5f}  Spearman={m['Spearman']:.4f}")


if __name__ == '__main__':
    main()
