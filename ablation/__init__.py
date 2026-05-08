"""
Ablation studies for SimpleBankRiskGNN
"""

from .no_attention import NoAttention
from .no_graph import NoGraph
from .single_head import SingleHead

__all__ = ['NoAttention', 'NoGraph', 'SingleHead']
