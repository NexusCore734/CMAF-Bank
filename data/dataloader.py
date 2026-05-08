"""
Data loader - V3 revision: robust to pandas version differences,
supports filtered date ranges, alternative network specs.
"""

import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from torch_geometric.data import Data, Batch
from torch.utils.data import DataLoader
import pickle
import os
from typing import Optional, Tuple


class BankRiskDataset(Dataset):
    """Bank systemic risk dataset (V3 revision)."""

    def __init__(
        self,
        data_root: str,
        stock_file: str,
        financial_file: str,
        window_size: int = 20,
        predict_horizon: int = 10,
        mode: str = 'train',
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        correlation_threshold: float = 0.5,
        rebuild_graph: bool = False,
        date_filter: Optional[Tuple[str, str]] = None,
        excluded_dates: Optional[Tuple[str, str]] = None,
        network_method: str = 'correlation',
        graph_cache_suffix: str = '',
        provided_edges: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        self.data_root = data_root
        self.window_size = window_size
        self.predict_horizon = predict_horizon
        self.mode = mode
        self.correlation_threshold = correlation_threshold
        self.network_method = network_method

        self.df_stock = self._load_stock_data(os.path.join(data_root, stock_file))

        if date_filter is not None:
            start, end = pd.to_datetime(date_filter[0]), pd.to_datetime(date_filter[1])
            self.df_stock = self.df_stock[
                (self.df_stock['date'] >= start) & (self.df_stock['date'] <= end)
            ].reset_index(drop=True)

        if excluded_dates is not None:
            exc_start = pd.to_datetime(excluded_dates[0])
            exc_end = pd.to_datetime(excluded_dates[1])
            mask = (self.df_stock['date'] < exc_start) | (self.df_stock['date'] > exc_end)
            self.df_stock = self.df_stock[mask].reset_index(drop=True)

        self.banks = sorted(self.df_stock['name'].unique())
        self.num_banks = len(self.banks)
        self.bank_to_idx = {bank: idx for idx, bank in enumerate(self.banks)}
        self.idx_to_bank = {idx: bank for bank, idx in self.bank_to_idx.items()}

        if provided_edges is not None:
            self.edge_index, self.edge_weight = provided_edges
        else:
            graph_cache_path = os.path.join(
                data_root, f'graph_cache_{network_method}_{graph_cache_suffix}.pkl'
            )
            if rebuild_graph or not os.path.exists(graph_cache_path):
                self.edge_index, self.edge_weight = self._build_graph()
                with open(graph_cache_path, 'wb') as f:
                    pickle.dump((self.edge_index, self.edge_weight), f)
            else:
                with open(graph_cache_path, 'rb') as f:
                    self.edge_index, self.edge_weight = pickle.load(f)

        self.samples = self._prepare_samples()
        self._split_dataset(train_ratio, val_ratio)

        # Precompute all features and targets once for speed
        self._precompute()

        if len(self.samples) > 0:
            self.feature_dim = self._cached_x[0].shape[1]
        else:
            self.feature_dim = 7 * window_size

    def _load_stock_data(self, filepath):
        df = pd.read_csv(filepath, dtype={
            'open': float, 'high': float, 'low': float, 'close': float,
            'preclose': float, 'volume': float, 'amount': float,
            'turn': float, 'pctChg': float,
            'sentiment_score': float, 'news_count': float,
        })
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(['name', 'date']).reset_index(drop=True)
        df['return'] = df.groupby('name')['close'].pct_change()
        df['volatility'] = df.groupby('name')['return'].transform(
            lambda x: x.rolling(window=20, min_periods=1).std()
        )
        df = df.fillna(0)
        return df

    def _build_graph(self):
        if self.network_method == 'correlation':
            return self._build_correlation_graph()
        elif self.network_method == 'partial':
            return self._build_partial_correlation_graph()
        elif self.network_method == 'granger':
            return self._build_granger_graph()
        elif self.network_method == 'dcc':
            return self._build_dcc_graph()
        else:
            raise ValueError(f"Unknown network method: {self.network_method}")

    def _build_correlation_graph(self):
        returns_pivot = self.df_stock.pivot(index='date', columns='name', values='return')
        returns_pivot = returns_pivot[self.banks]
        corr = returns_pivot.corr().values
        return self._edges_from_matrix(corr, self.correlation_threshold)

    def _build_partial_correlation_graph(self):
        returns_pivot = self.df_stock.pivot(index='date', columns='name', values='return')
        returns_pivot = returns_pivot[self.banks].fillna(0)
        corr = returns_pivot.corr().values
        try:
            precision = np.linalg.inv(corr + 0.01 * np.eye(self.num_banks))
            d = np.sqrt(np.abs(np.diag(precision)))
            partial_corr = -precision / np.outer(d, d)
            np.fill_diagonal(partial_corr, 1.0)
        except Exception:
            partial_corr = corr
        return self._edges_from_matrix(partial_corr, max(0.1, self.correlation_threshold * 0.5))

    def _build_granger_graph(self):
        from statsmodels.tsa.stattools import grangercausalitytests
        import warnings
        warnings.filterwarnings('ignore')

        returns_pivot = self.df_stock.pivot(index='date', columns='name', values='return')
        returns_pivot = returns_pivot[self.banks].fillna(0)
        max_lag = 3
        edges, weights = [], []
        for i in range(self.num_banks):
            for j in range(self.num_banks):
                if i == j:
                    continue
                pair = returns_pivot[[self.banks[j], self.banks[i]]].dropna().values
                if len(pair) < 50:
                    continue
                try:
                    res = grangercausalitytests(pair, maxlag=max_lag, verbose=False)
                    p_value = min(res[lag][0]['ssr_ftest'][1] for lag in range(1, max_lag + 1))
                    if p_value < 0.05:
                        edges.append([i, j]); weights.append(1.0 - p_value)
                except Exception:
                    continue
        if len(edges) == 0:
            return self._build_correlation_graph()
        return (torch.tensor(edges, dtype=torch.long).t(),
                torch.tensor(weights, dtype=torch.float))

    def _build_dcc_graph(self):
        try:
            from arch.univariate import GARCH, ConstantMean, Normal
            returns_pivot = self.df_stock.pivot(index='date', columns='name', values='return')
            returns_pivot = returns_pivot[self.banks].fillna(0) * 100
            standardized = np.zeros_like(returns_pivot.values)
            for i in range(self.num_banks):
                series = returns_pivot.iloc[:, i].values
                if np.std(series) < 1e-6:
                    standardized[:, i] = series
                    continue
                try:
                    am = ConstantMean(series)
                    am.volatility = GARCH(1, 0, 1)
                    am.distribution = Normal()
                    res = am.fit(disp='off', show_warning=False)
                    standardized[:, i] = res.resid / res.conditional_volatility
                except Exception:
                    standardized[:, i] = series / max(np.std(series), 1e-6)
            corr = np.corrcoef(standardized.T)
        except Exception as e:
            print(f"DCC failed ({e}), using correlation")
            return self._build_correlation_graph()
        return self._edges_from_matrix(corr, self.correlation_threshold)

    def _edges_from_matrix(self, matrix, threshold):
        edges, weights = [], []
        for i in range(self.num_banks):
            for j in range(i + 1, self.num_banks):
                c = matrix[i, j]
                if abs(c) > threshold:
                    edges.append([i, j]); weights.append(abs(c))
                    edges.append([j, i]); weights.append(abs(c))
        if len(edges) == 0:
            for i in range(self.num_banks):
                for j in range(self.num_banks):
                    if i != j:
                        edges.append([i, j]); weights.append(0.1)
        return (torch.tensor(edges, dtype=torch.long).t(),
                torch.tensor(weights, dtype=torch.float))

    def _prepare_samples(self):
        samples = []
        dates = sorted(self.df_stock['date'].unique())
        for i in range(len(dates) - self.window_size - self.predict_horizon + 1):
            window_dates = dates[i:i + self.window_size]
            target_dates = dates[i + self.window_size:i + self.window_size + self.predict_horizon]
            window_data = self.df_stock[self.df_stock['date'].isin(window_dates)]
            target_data = self.df_stock[self.df_stock['date'].isin(target_dates)]
            if len(window_data['name'].unique()) < self.num_banks:
                continue
            samples.append({
                'window_start': window_dates[0],
                'window_end': window_dates[-1],
                'target_start': target_dates[0],
                'target_end': target_dates[-1],
                'window_data': window_data,
                'target_data': target_data,
            })
        return samples

    def _split_dataset(self, train_ratio, val_ratio):
        total = len(self.samples)
        train_size = int(total * train_ratio)
        val_size = int(total * val_ratio)
        if self.mode == 'train':
            self.samples = self.samples[:train_size]
        elif self.mode == 'val':
            self.samples = self.samples[train_size:train_size + val_size]
        elif self.mode == 'test':
            self.samples = self.samples[train_size + val_size:]
        elif self.mode == 'all':
            pass

    def _extract_features(self, sample):
        window_data = sample['window_data']
        feats = []
        for bank in self.banks:
            bd = window_data[window_data['name'] == bank].sort_values('date')
            arr = np.zeros((7, self.window_size), dtype=np.float32)
            n = min(len(bd), self.window_size)
            if n > 0:
                arr[0, :n] = bd['close'].values[:n]
                arr[1, :n] = bd['volume'].values[:n]
                arr[2, :n] = bd['return'].values[:n]
                arr[3, :n] = bd['volatility'].values[:n]
                arr[4, :n] = bd['sentiment_score'].values[:n]
                arr[5, :n] = bd['news_count'].values[:n]
                arr[6, :n] = bd['pctChg'].values[:n]
            feats.append(arr)
        node_feats = np.stack(feats, axis=0).reshape(self.num_banks, -1)
        # Normalize each feature column
        node_feats = (node_feats - node_feats.mean(axis=0, keepdims=True)) / (
            node_feats.std(axis=0, keepdims=True) + 1e-6
        )
        return torch.tensor(node_feats, dtype=torch.float32)

    def _extract_target(self, sample):
        target_data = sample['target_data']
        targets = []
        for bank in self.banks:
            bt = target_data[target_data['name'] == bank]
            if len(bt) >= 2:
                rets = bt['pctChg'].values / 100.0
                risk = float(np.std(rets))
            else:
                risk = 0.0
            targets.append(risk)
        return torch.tensor(targets, dtype=torch.float32)

    def _precompute(self):
        """Precompute all features and targets once."""
        self._cached_x = []
        self._cached_y = []
        for sample in self.samples:
            x = self._extract_features(sample)
            y = self._extract_target(sample)
            x = torch.clamp(x, min=-10, max=10)
            self._cached_x.append(x)
            self._cached_y.append(y)

    def get_sample_dates(self):
        return [(s['target_start'], s['target_end']) for s in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return Data(x=self._cached_x[idx],
                    edge_index=self.edge_index,
                    edge_attr=self.edge_weight,
                    y=self._cached_y[idx])


def create_dataloaders(config, **kwargs):
    common = dict(
        data_root=config['data']['root_dir'],
        stock_file=config['data']['stock_file'],
        financial_file=config['data']['financial_file'],
        window_size=config['data']['window_size'],
        predict_horizon=config['data']['predict_horizon'],
        train_ratio=config['data']['train_ratio'],
        val_ratio=config['data']['val_ratio'],
        correlation_threshold=config['network']['correlation_threshold'],
        rebuild_graph=False,
    )
    common.update(kwargs)

    train_ds = BankRiskDataset(mode='train', **common)
    common_no_rebuild = {**common, 'rebuild_graph': False,
                         'provided_edges': (train_ds.edge_index, train_ds.edge_weight)}
    val_ds = BankRiskDataset(mode='val', **common_no_rebuild)
    test_ds = BankRiskDataset(mode='test', **common_no_rebuild)

    bs = config['training']['batch_size']
    nw = config['training'].get('num_workers', 0)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw,
                              collate_fn=lambda b: Batch.from_data_list(b))
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw,
                            collate_fn=lambda b: Batch.from_data_list(b))
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw,
                             collate_fn=lambda b: Batch.from_data_list(b))
    return train_loader, val_loader, test_loader
