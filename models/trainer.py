"""
训练器 - 完整的训练流程
包含：日志、checkpoint、早停、学习率调度、可视化
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
import json
from datetime import datetime
from tqdm import tqdm
import matplotlib.pyplot as plt


class Trainer:
    """训练器"""

    def __init__(self, model, train_loader, val_loader, config):
        """
        初始化训练器

        Args:
            model: 模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            config: 配置字典
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        # 设备
        self.device = torch.device(config['training']['device'] if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # 损失函数
        if config['training']['loss_fn'] == 'MSE':
            self.criterion = nn.MSELoss()
        elif config['training']['loss_fn'] == 'MAE':
            self.criterion = nn.L1Loss()
        elif config['training']['loss_fn'] == 'Huber':
            self.criterion = nn.SmoothL1Loss()

        # 优化器
        if config['training']['optimizer'] == 'Adam':
            self.optimizer = optim.Adam(
                model.parameters(),
                lr=config['training']['learning_rate'],
                weight_decay=config['training']['weight_decay']
            )
        elif config['training']['optimizer'] == 'AdamW':
            self.optimizer = optim.AdamW(
                model.parameters(),
                lr=config['training']['learning_rate'],
                weight_decay=config['training']['weight_decay']
            )
        elif config['training']['optimizer'] == 'SGD':
            self.optimizer = optim.SGD(
                model.parameters(),
                lr=config['training']['learning_rate'],
                momentum=0.9,
                weight_decay=config['training']['weight_decay']
            )

        # 学习率调度器
        if config['training']['scheduler'] == 'StepLR':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1
            )
        elif config['training']['scheduler'] == 'CosineAnnealing':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config['training']['epochs']
            )
        else:
            self.scheduler = None

        # 创建日志目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = config['experiment']['name']
        self.log_dir = os.path.join(config['logging']['log_dir'], f"{exp_name}_{timestamp}")
        os.makedirs(self.log_dir, exist_ok=True)

        # TensorBoard
        if config['logging']['tensorboard']:
            self.writer = SummaryWriter(log_dir=self.log_dir)
        else:
            self.writer = None

        # Checkpoint目录
        self.checkpoint_dir = os.path.join(config['checkpoint']['save_dir'], f"{exp_name}_{timestamp}")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # 早停
        self.early_stopping = config['training']['early_stopping']
        self.patience = config['training']['patience']
        self.best_val_loss = float('inf')
        self.patience_counter = 0

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': {},
            'val_metrics': {},
            'learning_rate': []
        }

        # 保存配置
        self._save_config()

        print(f"Model: {sum(p.numel() for p in model.parameters()):,} params | Device: {self.device}")

    def _save_config(self):
        """保存配置"""
        config_path = os.path.join(self.log_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)

    def _train_epoch_silent(self, epoch):
        """训练一个epoch（无进度条）"""
        self.model.train()
        total_loss = 0
        predictions = []
        targets = []

        for data in self.train_loader:
            data = data.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output.squeeze(), data.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            predictions.append(output.detach().cpu())
            targets.append(data.y.detach().cpu())

        avg_loss = total_loss / len(self.train_loader)
        predictions = torch.cat(predictions, dim=0).squeeze()
        targets = torch.cat(targets, dim=0)
        metrics = self._calculate_metrics(predictions, targets)

        return avg_loss, metrics

    def validate(self):
        """验证"""
        self.model.eval()
        total_loss = 0
        predictions = []
        targets = []

        with torch.no_grad():
            for data in self.val_loader:
                data = data.to(self.device)

                output = self.model(data)
                loss = self.criterion(output.squeeze(), data.y)

                total_loss += loss.item()
                predictions.append(output.cpu())
                targets.append(data.y.cpu())

        avg_loss = total_loss / len(self.val_loader)

        # 计算指标
        predictions = torch.cat(predictions, dim=0).squeeze()
        targets = torch.cat(targets, dim=0)
        metrics = self._calculate_metrics(predictions, targets)

        return avg_loss, metrics

    def _calculate_metrics(self, predictions, targets):
        """
        Calculate systemic risk metrics: MES and CoVaR.

        MES (Marginal Expected Shortfall): Expected loss when system is in distress
        CoVaR (Conditional Value at Risk): VaR conditional on institution distress
        """
        predictions = predictions.numpy()
        targets = targets.numpy()

        metrics = {}

        # MES: Average of predictions in worst 5% of actual outcomes
        threshold = np.percentile(targets, 95)  # 95th percentile (high risk)
        distress_mask = targets >= threshold
        if distress_mask.sum() > 0:
            mes = np.mean(predictions[distress_mask])
            metrics['MES'] = mes
        else:
            metrics['MES'] = 0.0

        # CoVaR: 95% VaR of predictions
        covar = np.percentile(predictions, 95)
        metrics['CoVaR'] = covar

        # MSE for loss function
        mse = np.mean((predictions - targets) ** 2)
        metrics['MSE'] = mse

        return metrics

    def train(self):
        """完整训练流程"""
        print(f"\nTraining started...")

        epochs = self.config['training']['epochs']
        pbar = tqdm(range(1, epochs + 1), desc="Training")

        for epoch in pbar:
            # 训练（不显示内部进度条）
            train_loss, train_metrics = self._train_epoch_silent(epoch)

            # 验证
            val_loss, val_metrics = self.validate()

            # 学习率调度
            if self.scheduler is not None:
                self.scheduler.step()

            # 记录
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['learning_rate'].append(current_lr)

            # TensorBoard
            if self.writer is not None:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('LR', current_lr, epoch)

                for metric_name, metric_value in train_metrics.items():
                    self.writer.add_scalar(f'Metrics/train_{metric_name}', metric_value, epoch)
                for metric_name, metric_value in val_metrics.items():
                    self.writer.add_scalar(f'Metrics/val_{metric_name}', metric_value, epoch)

            # 更新进度条显示
            best_mark = "*" if val_loss < self.best_val_loss else ""
            pbar.set_postfix({
                'loss': f'{train_loss:.4f}',
                'MES': f'{val_metrics["MES"]:.4f}{best_mark}',
                'CoVaR': f'{val_metrics["CoVaR"]:.4f}'
            })

            # 保存checkpoint
            if epoch % self.config['logging']['save_freq'] == 0:
                self._save_checkpoint(epoch, val_loss, val_metrics)

            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                if self.config['checkpoint']['save_best']:
                    self._save_checkpoint(epoch, val_loss, val_metrics, is_best=True)
            else:
                self.patience_counter += 1

            # 早停
            if self.early_stopping and self.patience_counter >= self.patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

        # 训练完成
        print(f"\nTraining finished! Best val loss: {self.best_val_loss:.4f}")

        # 保存最后的模型
        if self.config['checkpoint']['save_last']:
            self._save_checkpoint(epoch, val_loss, val_metrics, is_last=True)

        # 保存训练历史
        self._save_history()

        # 绘制训练曲线
        self._plot_training_curves()

        # 关闭TensorBoard
        if self.writer is not None:
            self.writer.close()

        return self.history

    def _save_checkpoint(self, epoch, val_loss, val_metrics, is_best=False, is_last=False):
        """保存checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'val_metrics': val_metrics,
            'history': self.history
        }

        if is_best:
            path = os.path.join(self.checkpoint_dir, 'best_model.pth')
        elif is_last:
            path = os.path.join(self.checkpoint_dir, 'last_model.pth')
        else:
            path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')

        torch.save(checkpoint, path)

    def _save_history(self):
        """保存训练历史"""
        history_path = os.path.join(self.log_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

    def _plot_training_curves(self):
        """绘制训练曲线"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # 损失曲线
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 学习率曲线
        axes[1].plot(self.history['learning_rate'])
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Learning Rate')
        axes[1].set_title('Learning Rate Schedule')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self.log_dir, 'training_curves.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Training curves saved: {save_path}")

    def load_checkpoint(self, checkpoint_path):
        """加载checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)
        print(f"Loaded checkpoint: {checkpoint_path}")
        print(f"  Epoch: {checkpoint['epoch']}")
        print(f"  Val Loss: {checkpoint['val_loss']:.4f}")
