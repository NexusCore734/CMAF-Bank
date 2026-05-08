"""
Train ablation studies to analyze component importance
"""

import sys
sys.path.append('..')

import torch
import yaml

from no_attention import NoAttention
from no_graph import NoGraph
from single_head import SingleHead

from models.simple_model import SimpleBankRiskGNN
from models.trainer import Trainer
from data.dataloader import create_dataloaders


MODELS = {
    'Full Model': SimpleBankRiskGNN,
    'No Attention (GCN)': NoAttention,
    'No Graph (MLP)': NoGraph,
    'Single Head': SingleHead
}


def main():
    # Load config
    with open('../configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Use epochs from config.yaml (30 epochs)
    
    results = {}
    
    for model_name, model_class in MODELS.items():
        print(f'\n{"="*70}')
        print(f'Ablation: {model_name}')
        print('='*70)
        
        try:
            # Load data
            train_loader, val_loader, test_loader = create_dataloaders(config)
            
            # Get input dimension
            sample_data = next(iter(train_loader))
            input_features = sample_data.x.shape[1]
            
            # Model config
            model_config = config['model'].copy()
            model_config['node_features'] = input_features // config['data']['window_size']
            model_config['window_size'] = config['data']['window_size']
            
            # Create model
            model = model_class(model_config)
            
            # Update experiment name
            config['experiment']['name'] = f'ablation_{model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")}'
            
            # Create trainer
            trainer = Trainer(model, train_loader, val_loader, config)
            
            # Train
            trainer.train()
            
            # Test
            model.eval()
            predictions = []
            targets = []
            
            with torch.no_grad():
                for data in test_loader:
                    data = data.to(trainer.device)
                    output = model(data)
                    predictions.append(output.cpu())
                    targets.append(data.y.cpu())
            
            predictions = torch.cat(predictions, dim=0).squeeze()
            targets = torch.cat(targets, dim=0)
            test_metrics = trainer._calculate_metrics(predictions, targets)
            
            results[model_name] = test_metrics
            print(f'{model_name}: MES={test_metrics["MES"]:.4f} | CoVaR={test_metrics["CoVaR"]:.4f}')
            
        except Exception as e:
            print(f'ERROR in {model_name}: {e}')
            import traceback
            traceback.print_exc()
            continue
    
    # Comparison table
    print(f'\n{"="*70}')
    print('ABLATION STUDY RESULTS')
    print('='*70)
    print(f'{"Model":<25} {"MES":>12} {"CoVaR":>12} {"MSE":>12}')
    print('-'*70)
    
    for model_name, metrics in results.items():
        print(f'{model_name:<25} {metrics["MES"]:>12.4f} {metrics["CoVaR"]:>12.4f} {metrics["MSE"]:>12.6f}')
    
    print('='*70)
    
    # Analysis
    if 'Full Model' in results:
        full_mes = results['Full Model']['MES']
        full_covar = results['Full Model']['CoVaR']
        
        print('\nComponent Importance Analysis:')
        print(f'{"Component Removed":<25} {"MES Change":>15} {"CoVaR Change":>15}')
        print('-'*70)
        
        for name, metrics in results.items():
            if name == 'Full Model':
                continue
            mes_change = ((metrics['MES'] - full_mes) / full_mes * 100) if full_mes != 0 else 0
            covar_change = ((metrics['CoVaR'] - full_covar) / full_covar * 100) if full_covar != 0 else 0
            print(f'{name:<25} {mes_change:>14.1f}% {covar_change:>14.1f}%')
    
    print('\n' + '='*70)


if __name__ == '__main__':
    main()
