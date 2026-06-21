"""
Multi-modal neural network architecture for subsurface reservoir characterization.
Integrates well logs, seismic, gravity, EM, and lidar data for reservoir property prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class ModalityEncoder(nn.Module):
    """Encoder for a single data modality."""
    
    def __init__(self, input_dim: int,
                 hidden_dim: int = 256,
                 num_layers: int = 3,
                 dropout: float = 0.1,
                 modality_type: str = 'generic'):
        """
        Initialize modality encoder.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension
            num_layers: Number of hidden layers
            dropout: Dropout rate
            modality_type: Type of modality ('well_logs', 'seismic', 'gravity', 'em', 'lidar')
        """
        super(ModalityEncoder, self).__init__()
        
        self.modality_type = modality_type
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Build encoder layers
        layers = []
        current_dim = input_dim
        
        for i in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers)
        
        # Modality-specific adaptations
        if modality_type == 'seismic':
            # 1D convolution for seismic traces
            self.conv1d = nn.Conv1d(1, 64, kernel_size=3, padding=1)
            self.conv1d_bn = nn.BatchNorm1d(64)
        elif modality_type == 'gravity' or modality_type == 'em':
            # 2D convolution for spatial data
            self.conv2d = nn.Conv2d(1, 32, kernel_size=3, padding=1)
            self.conv2d_bn = nn.BatchNorm2d(32)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Encoded tensor
        """
        if self.modality_type == 'seismic':
            # Apply 1D convolution for seismic
            if x.dim() == 2:
                x = x.unsqueeze(1)  # Add channel dimension
            x = self.conv1d(x)
            x = self.conv1d_bn(x)
            x = F.relu(x)
            x = x.view(x.size(0), -1)  # Flatten
        
        elif self.modality_type in ['gravity', 'em']:
            # Apply 2D convolution for spatial data
            if x.dim() == 2:
                x = x.unsqueeze(0).unsqueeze(0)  # Add batch and channel dimensions
            x = self.conv2d(x)
            x = self.conv2d_bn(x)
            x = F.relu(x)
            x = x.view(x.size(0), -1)  # Flatten
        
        # Apply encoder
        encoded = self.encoder(x)
        return encoded


class CrossModalAttention(nn.Module):
    """Cross-modal attention mechanism for fusing different modalities."""
    
    def __init__(self, hidden_dim: int = 256,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        """
        Initialize cross-modal attention.
        
        Args:
            hidden_dim: Hidden dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super(CrossModalAttention, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # Multi-head attention
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            query: Query tensor
            key: Key tensor
            value: Value tensor
            
        Returns:
            Attention output tensor
        """
        # Multi-head attention
        attn_output, _ = self.multihead_attn(query, key, value)
        
        # Add and normalize
        attn_output = self.layer_norm(query + self.dropout(attn_output))
        
        # Feed-forward network
        ffn_output = self.ffn(attn_output)
        
        # Add and normalize
        output = self.layer_norm(attn_output + self.dropout(ffn_output))
        
        return output


class MultiModalFusion(nn.Module):
    """Fusion module for combining multiple modalities."""
    
    def __init__(self, modality_dims: Dict[str, int],
                 hidden_dim: int = 256,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 fusion_type: str = 'attention'):
        """
        Initialize multi-modal fusion.
        
        Args:
            modality_dims: Dictionary mapping modality names to input dimensions
            hidden_dim: Hidden dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
            fusion_type: Type of fusion ('attention', 'concat', 'weighted')
        """
        super(MultiModalFusion, self).__init__()
        
        self.modality_dims = modality_dims
        self.hidden_dim = hidden_dim
        self.fusion_type = fusion_type
        
        # Create encoders for each modality
        self.encoders = nn.ModuleDict()
        for modality, dim in modality_dims.items():
            self.encoders[modality] = ModalityEncoder(
                input_dim=dim,
                hidden_dim=hidden_dim,
                modality_type=modality
            )
        
        # Cross-modal attention
        if fusion_type == 'attention':
            self.cross_attention = CrossModalAttention(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout
            )
        
        # Fusion layers
        if fusion_type == 'concat':
            total_dim = hidden_dim * len(modality_dims)
            self.fusion_layer = nn.Sequential(
                nn.Linear(total_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        elif fusion_type == 'weighted':
            self.modality_weights = nn.Parameter(torch.ones(len(modality_dims)))
            self.fusion_layer = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
    
    def forward(self, modality_inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            modality_inputs: Dictionary mapping modality names to input tensors
            
        Returns:
            Fused tensor
        """
        # Encode each modality
        encoded_modalities = []
        for modality, encoder in self.encoders.items():
            if modality in modality_inputs:
                encoded = encoder(modality_inputs[modality])
                encoded_modalities.append(encoded)
        
        if len(encoded_modalities) == 0:
            raise ValueError("No valid modalities provided")
        
        # Stack encoded modalities
        encoded_stack = torch.stack(encoded_modalities, dim=1)  # (batch, num_modalities, hidden_dim)
        
        # Apply fusion
        if self.fusion_type == 'attention':
            # Self-attention across modalities
            fused = self.cross_attention(encoded_stack, encoded_stack, encoded_stack)
            # Average across modalities
            fused = fused.mean(dim=1)
        
        elif self.fusion_type == 'concat':
            # Concatenate all modalities
            fused = torch.cat(encoded_modalities, dim=-1)
            fused = self.fusion_layer(fused)
        
        elif self.fusion_type == 'weighted':
            # Weighted sum
            weights = F.softmax(self.modality_weights, dim=0)
            fused = sum(w * enc for w, enc in zip(weights, encoded_modalities))
            fused = self.fusion_layer(fused)
        
        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")
        
        return fused


class ReservoirPropertyPredictor(nn.Module):
    """Predict reservoir properties from fused multi-modal features."""
    
    def __init__(self, input_dim: int,
                 output_dims: Dict[str, int],
                 hidden_dim: int = 256,
                 num_layers: int = 4,
                 dropout: float = 0.1):
        """
        Initialize reservoir property predictor.
        
        Args:
            input_dim: Input feature dimension
            output_dims: Dictionary mapping property names to output dimensions
            hidden_dim: Hidden dimension
            num_layers: Number of hidden layers
            dropout: Dropout rate
        """
        super(ReservoirPropertyPredictor, self).__init__()
        
        self.output_dims = output_dims
        
        # Shared hidden layers
        layers = []
        current_dim = input_dim
        
        for i in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        
        self.shared_layers = nn.Sequential(*layers)
        
        # Output heads for each property
        self.output_heads = nn.ModuleDict()
        for property_name, output_dim in output_dims.items():
            self.output_heads[property_name] = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, output_dim)
            )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary of property predictions
        """
        # Apply shared layers
        features = self.shared_layers(x)
        
        # Generate predictions for each property
        predictions = {}
        for property_name, head in self.output_heads.items():
            predictions[property_name] = head(features)
        
        return predictions


class MultiModalReservoirNet(nn.Module):
    """Complete multi-modal neural network for reservoir characterization."""
    
    def __init__(self, modality_dims: Dict[str, int],
                 output_dims: Dict[str, int],
                 hidden_dim: int = 256,
                 num_heads: int = 8,
                 num_layers: int = 4,
                 dropout: float = 0.1,
                 fusion_type: str = 'attention'):
        """
        Initialize multi-modal reservoir network.
        
        Args:
            modality_dims: Dictionary mapping modality names to input dimensions
            output_dims: Dictionary mapping property names to output dimensions
            hidden_dim: Hidden dimension
            num_heads: Number of attention heads
            num_layers: Number of hidden layers
            dropout: Dropout rate
            fusion_type: Type of fusion
        """
        super(MultiModalReservoirNet, self).__init__()
        
        self.modality_dims = modality_dims
        self.output_dims = output_dims
        
        # Multi-modal fusion
        self.fusion = MultiModalFusion(
            modality_dims=modality_dims,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            fusion_type=fusion_type
        )
        
        # Reservoir property predictor
        self.predictor = ReservoirPropertyPredictor(
            input_dim=hidden_dim,
            output_dims=output_dims,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )
    
    def forward(self, modality_inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            modality_inputs: Dictionary mapping modality names to input tensors
            
        Returns:
            Dictionary of property predictions
        """
        # Fuse modalities
        fused_features = self.fusion(modality_inputs)
        
        # Predict reservoir properties
        predictions = self.predictor(fused_features)
        
        return predictions
    
    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(modality_configs: Dict[str, Dict],
                output_configs: Dict[str, Dict],
                **kwargs) -> MultiModalReservoirNet:
    """
    Create a multi-modal reservoir network.
    
    Args:
        modality_configs: Dictionary of modality configurations
        output_configs: Dictionary of output configurations
        **kwargs: Additional model parameters
        
    Returns:
        MultiModalReservoirNet instance
    """
    # Extract input dimensions
    modality_dims = {}
    for modality, config in modality_configs.items():
        modality_dims[modality] = config.get('input_dim', 256)
    
    # Extract output dimensions
    output_dims = {}
    for property_name, config in output_configs.items():
        output_dims[property_name] = config.get('output_dim', 1)
    
    # Create model
    model = MultiModalReservoirNet(
        modality_dims=modality_dims,
        output_dims=output_dims,
        **kwargs
    )
    
    return model
