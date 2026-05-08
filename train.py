"""
主训练脚本
"""

import torch
import yaml
import sys
import os
import json

sys.path.append(os.path.dirname(__file__))

from models.simple_model import SimpleBankRiskGNN
from models.trainer import Trainer
from data.dataloader import create_dataloaders


def main():
    """主函数"""
    # 1. 加载配置
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # 2. 设置随机种子
    seed = config['experiment']['seed']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 3. 创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(config)

    # 4. 创建模型
    sample_data = next(iter(train_loader))
    input_features = sample_data.x.shape[1]

    model_config = config['model'].copy()
    model_config['node_features'] = input_features // config['data']['window_size']
    model_config['window_size'] = config['data']['window_size']

    model = SimpleBankRiskGNN(model_config)

    # 5. 创建训练器并开始训练
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )

    history = trainer.train()

    # 6. 测试集评估
    print("\nEvaluating on test set...")

    best_model_path = os.path.join(trainer.checkpoint_dir, 'best_model.pth')
    if os.path.exists(best_model_path):
        trainer.load_checkpoint(best_model_path)

    model.eval()
    test_loss = 0
    predictions = []
    targets = []

    with torch.no_grad():
        for data in test_loader:
            data = data.to(trainer.device)
            output = model(data)
            loss = trainer.criterion(output.squeeze(), data.y)

            test_loss += loss.item()
            predictions.append(output.cpu())
            targets.append(data.y.cpu())

    test_loss /= len(test_loader)

    predictions = torch.cat(predictions, dim=0).squeeze()
    targets = torch.cat(targets, dim=0)
    test_metrics = trainer._calculate_metrics(predictions, targets)

    print(f"Test: MES={test_metrics['MES']:.4f} | CoVaR={test_metrics['CoVaR']:.4f} | MSE={test_metrics['MSE']:.6f}")

    # 保存测试结果
    test_results = {
        'test_loss': test_loss,
        'test_metrics': {k: float(v) for k, v in test_metrics.items()}
    }

    results_path = os.path.join(trainer.log_dir, 'test_results.json')
    with open(results_path, 'w') as f:
        json.dump(test_results, f, indent=2)

    print(f"\nSaved: {trainer.checkpoint_dir}")


if __name__ == "__main__":
    main()
