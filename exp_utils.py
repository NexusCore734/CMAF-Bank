"""
Unified experiment utilities for V3 revisions.
- Multi-seed training/evaluation
- Comprehensive metrics (MAE, MSE, RMSE, Spearman, Kendall)
- Model factory
"""
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import mean_squared_error, mean_absolute_error
from torch_geometric.data import Data, Batch
from torch.utils.data import DataLoader

# add paths
EXP_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP_ROOT)
sys.path.insert(0, os.path.join(EXP_ROOT, 'baselines'))


def set_seed(seed):
    """Reproducible seed setting."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def compute_metrics(predictions, targets):
    """Compute comprehensive evaluation metrics."""
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    predictions = np.asarray(predictions).ravel()
    targets = np.asarray(targets).ravel()

    mae = mean_absolute_error(targets, predictions)
    mse = mean_squared_error(targets, predictions)
    rmse = float(np.sqrt(mse))

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if np.std(predictions) > 1e-10 and np.std(targets) > 1e-10:
            sc = spearmanr(predictions, targets).correlation
            kt = kendalltau(predictions, targets).correlation
            pc = np.corrcoef(predictions, targets)[0, 1]
            spearman_corr = float(sc) if not np.isnan(sc) else 0.0
            kendall = float(kt) if not np.isnan(kt) else 0.0
            pearson = float(pc) if not np.isnan(pc) else 0.0
        else:
            spearman_corr = kendall = pearson = 0.0

    # MES: mean absolute error in top-5% of true risk
    threshold = np.percentile(targets, 95)
    distress = targets >= threshold
    if distress.sum() > 0:
        mes = float(np.mean(np.abs(predictions[distress] - targets[distress])))
    else:
        mes = float(mae)

    # CoVaR-like metric: RMSE in top-5%
    if distress.sum() > 0:
        covar = float(np.sqrt(np.mean((predictions[distress] - targets[distress]) ** 2)))
    else:
        covar = float(rmse)

    return {
        'MAE': float(mae),
        'MSE': float(mse),
        'RMSE': rmse,
        'Spearman': spearman_corr,
        'Kendall': kendall,
        'Pearson': pearson,
        'MES': mes,
        'CoVaR': covar,
    }


def aggregate_seeds(results_list):
    """Aggregate metrics across seeds: mean, std."""
    if not results_list:
        return {}
    keys = results_list[0].keys()
    out = {}
    for k in keys:
        vals = [r[k] for r in results_list]
        out[f'{k}_mean'] = float(np.mean(vals))
        out[f'{k}_std'] = float(np.std(vals))
    return out


class Trainer:
    """Lightweight trainer for V3 experiments."""

    def __init__(self, model, config, device='cuda'):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config['training']['epochs']
        )

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        n_batches = 0
        for data in train_loader:
            data = data.to(self.device)
            self.optimizer.zero_grad()
            output = self.model(data)
            output = output.squeeze() if output.dim() > 1 else output
            loss = self.criterion(output, data.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        return total_loss / max(n_batches, 1)

    def evaluate(self, loader):
        self.model.eval()
        all_pred = []
        all_target = []
        with torch.no_grad():
            for data in loader:
                data = data.to(self.device)
                output = self.model(data)
                output = output.squeeze() if output.dim() > 1 else output
                all_pred.append(output.cpu().numpy())
                all_target.append(data.y.cpu().numpy())
        predictions = np.concatenate(all_pred)
        targets = np.concatenate(all_target)
        return predictions, targets

    def train(self, train_loader, val_loader, epochs=None, verbose=False):
        epochs = epochs or self.config['training']['epochs']
        best_val_loss = float('inf')
        best_state = None
        patience_counter = 0
        patience = self.config['training'].get('patience', 10)
        history = []

        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_pred, val_target = self.evaluate(val_loader)
            val_metrics = compute_metrics(val_pred, val_target)
            self.scheduler.step()

            history.append({'epoch': epoch, 'train_loss': train_loss, **val_metrics})

            if val_metrics['MSE'] < best_val_loss:
                best_val_loss = val_metrics['MSE']
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
                print(f"  Epoch {epoch:3d}: train_loss={train_loss:.6f} val_MAE={val_metrics['MAE']:.4f} val_MSE={val_metrics['MSE']:.6f}")

            if patience_counter >= patience:
                if verbose:
                    print(f"  Early stop @ epoch {epoch}")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return history


def get_model(name, config):
    """Model factory."""
    from models.simple_model import SimpleBankRiskGNN
    sys.path.insert(0, os.path.join(EXP_ROOT, 'baselines'))
    if name == 'Ours':
        return SimpleBankRiskGNN(config)
    elif name == 'T-GCN':
        from temporal_gcn import TemporalGCN
        return TemporalGCN(config)
    elif name == 'GraphSAGE':
        from graphsage import GraphSAGE
        return GraphSAGE(config)
    elif name == 'GraphTransformer':
        from graph_transformer import GraphTransformer
        return GraphTransformer(config)
    elif name == 'LSTM-Attention':
        from lstm_attention import LSTMAttention
        return LSTMAttention(config)
    elif name == 'GIN':
        from gin import GIN
        return GIN(config)
    elif name == 'STGCN':
        from stgcn import STGCN
        return STGCN(config)
    else:
        raise ValueError(f"Unknown model: {name}")
