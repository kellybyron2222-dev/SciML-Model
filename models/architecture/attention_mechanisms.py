"""
Attention mechanism implementations for multi-modal data integration.
Includes self-attention, cross-attention, and spatial attention for subsurface data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import math

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism."""
    
    def __init__(self, embed_dim: int,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        """
        Initialize multi-head attention.
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super(MultiHeadAttention, self).__init__()
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Query, key, value projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            query: Query tensor (batch, seq_len, embed_dim)
            key: Key tensor (batch, seq_len, embed_dim)
            value: Value tensor (batch, seq_len, embed_dim)
            mask: Optional attention mask
            
        Returns:
            Tuple of (output, attention_weights)
        """
        batch_size = query.size(0)
        
        # Project to Q, K, V
        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        # Apply mask if provided
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        # Apply softmax
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        output = torch.matmul(attn_weights, V)
        
        # Reshape and project output
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, -1, self.embed_dim)
        output = self.out_proj(output)
        
        return output, attn_weights


class SelfAttentionLayer(nn.Module):
    """Self-attention layer with residual connection and layer norm."""
    
    def __init__(self, embed_dim: int,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        """
        Initialize self-attention layer.
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super(SelfAttentionLayer, self).__init__()
        
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch, seq_len, embed_dim)
            mask: Optional attention mask
            
        Returns:
            Output tensor
        """
        # Self-attention with residual connection
        attn_output, _ = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward network with residual connection
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        
        return x


class CrossAttentionLayer(nn.Module):
    """Cross-attention layer for fusing different modalities."""
    
    def __init__(self, embed_dim: int,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        """
        Initialize cross-attention layer.
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super(CrossAttentionLayer, self).__init__()
        
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query: torch.Tensor,
                key_value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            query: Query tensor (batch, seq_len_q, embed_dim)
            key_value: Key/value tensor (batch, seq_len_kv, embed_dim)
            mask: Optional attention mask
            
        Returns:
            Output tensor
        """
        # Cross-attention with residual connection
        attn_output, _ = self.attention(query, key_value, key_value, mask)
        output = self.norm(query + self.dropout(attn_output))
        
        return output


class SpatialAttention(nn.Module):
    """Spatial attention mechanism for 2D/3D spatial data."""
    
    def __init__(self, in_channels: int,
                 kernel_size: int = 7):
        """
        Initialize spatial attention.
        
        Args:
            in_channels: Number of input channels
            kernel_size: Kernel size for spatial attention
        """
        super(SpatialAttention, self).__init__()
        
        padding = kernel_size // 2
        
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch, channels, height, width)
            
        Returns:
            Attention map
        """
        # Compute channel-wise mean and max
        mean = torch.mean(x, dim=1, keepdim=True)
        max = torch.max(x, dim=1, keepdim=True)[0]
        
        # Concatenate and apply convolution
        concat = torch.cat([mean, max], dim=1)
        attention = self.conv(concat)
        attention = self.sigmoid(attention)
        
        return attention


class ChannelAttention(nn.Module):
    """Channel attention mechanism."""
    
    def __init__(self, in_channels: int,
                 reduction_ratio: int = 16):
        """
        Initialize channel attention.
        
        Args:
            in_channels: Number of input channels
            reduction_ratio: Reduction ratio for bottleneck
        """
        super(ChannelAttention, self).__init__()
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(in_channels // reduction_ratio, in_channels)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch, channels, height, width)
            
        Returns:
            Channel attention weights
        """
        # Global average pooling
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1))
        
        # Global max pooling
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1))
        
        # Combine and apply sigmoid
        attention = self.sigmoid(avg_out + max_out)
        
        return attention.view(x.size(0), -1, 1, 1)


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (CBAM)."""
    
    def __init__(self, in_channels: int,
                 reduction_ratio: int = 16,
                 kernel_size: int = 7):
        """
        Initialize CBAM block.
        
        Args:
            in_channels: Number of input channels
            reduction_ratio: Reduction ratio for channel attention
            kernel_size: Kernel size for spatial attention
        """
        super(CBAMBlock, self).__init__()
        
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(in_channels, kernel_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch, channels, height, width)
            
        Returns:
            Output tensor with attention applied
        """
        # Apply channel attention
        channel_attn = self.channel_attention(x)
        x = x * channel_attn
        
        # Apply spatial attention
        spatial_attn = self.spatial_attention(x)
        x = x * spatial_attn
        
        return x


class ModalityAttention(nn.Module):
    """Attention mechanism for weighting different modalities."""
    
    def __init__(self, num_modalities: int,
                 embed_dim: int = 256):
        """
        Initialize modality attention.
        
        Args:
            num_modalities: Number of modalities
            embed_dim: Embedding dimension
        """
        super(ModalityAttention, self).__init__()
        
        self.num_modalities = num_modalities
        self.embed_dim = embed_dim
        
        # Modality embeddings
        self.modality_embeddings = nn.Parameter(torch.randn(num_modalities, embed_dim))
        
        # Attention layers
        self.attention = MultiHeadAttention(embed_dim, num_heads=8)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, modality_features: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            modality_features: List of modality feature tensors
            
        Returns:
            Tuple of (fused_features, attention_weights)
        """
        # Stack modality features
        stacked = torch.stack(modality_features, dim=1)  # (batch, num_modalities, embed_dim)
        
        # Add modality embeddings
        stacked = stacked + self.modality_embeddings.unsqueeze(0)
        
        # Apply self-attention across modalities
        attended, attn_weights = self.attention(stacked, stacked, stacked)
        
        # Normalize
        attended = self.norm(attended)
        
        # Average across modalities
        fused = attended.mean(dim=1)
        
        return fused, attn_weights


class TransformerEncoder(nn.Module):
    """Transformer encoder for sequence modeling."""
    
    def __init__(self, embed_dim: int,
                 num_heads: int = 8,
                 num_layers: int = 6,
                 dropout: float = 0.1,
                 max_seq_len: int = 512):
        """
        Initialize transformer encoder.
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            num_layers: Number of encoder layers
            dropout: Dropout rate
            max_seq_len: Maximum sequence length
        """
        super(TransformerEncoder, self).__init__()
        
        self.pos_embedding = nn.Parameter(torch.randn(max_seq_len, embed_dim))
        
        self.layers = nn.ModuleList([
            SelfAttentionLayer(embed_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
    
    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch, seq_len, embed_dim)
            mask: Optional attention mask
            
        Returns:
            Encoded tensor
        """
        seq_len = x.size(1)
        
        # Add positional encoding
        x = x + self.pos_embedding[:seq_len, :]
        
        # Apply encoder layers
        for layer in self.layers:
            x = layer(x, mask)
        
        return x


class AdaptiveAttention(nn.Module):
    """Adaptive attention that adjusts based on input characteristics."""
    
    def __init__(self, embed_dim: int,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        """
        Initialize adaptive attention.
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super(AdaptiveAttention, self).__init__()
        
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.gate = nn.Linear(embed_dim * 2, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                context: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with adaptive gating.
        
        Args:
            query: Query tensor
            key: Key tensor
            value: Value tensor
            context: Context tensor for gating
            
        Returns:
            Output tensor
        """
        # Standard attention
        attn_output, _ = self.attention(query, key, value)
        
        # Adaptive gating based on context
        gate_input = torch.cat([attn_output, context], dim=-1)
        gate = self.sigmoid(self.gate(gate_input))
        
        # Apply gate
        output = gate * attn_output + (1 - gate) * query
        
        return output


class HierarchicalAttention(nn.Module):
    """Hierarchical attention for multi-scale feature fusion."""
    
    def __init__(self, embed_dim: int,
                 num_scales: int = 3,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        """
        Initialize hierarchical attention.
        
        Args:
            embed_dim: Embedding dimension
            num_scales: Number of scales
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super(HierarchicalAttention, self).__init__()
        
        self.num_scales = num_scales
        
        # Attention at each scale
        self.scale_attentions = nn.ModuleList([
            MultiHeadAttention(embed_dim, num_heads, dropout)
            for _ in range(num_scales)
        ])
        
        # Cross-scale attention
        self.cross_attention = MultiHeadAttention(embed_dim, num_heads, dropout)
        
        # Fusion layer
        self.fusion = nn.Linear(embed_dim * num_scales, embed_dim)
    
    def forward(self, multi_scale_features: List[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            multi_scale_features: List of feature tensors at different scales
            
        Returns:
            Fused output tensor
        """
        assert len(multi_scale_features) == self.num_scales
        
        # Apply attention at each scale
        scale_outputs = []
        for i, features in enumerate(multi_scale_features):
            attended, _ = self.scale_attentions[i](features, features, features)
            scale_outputs.append(attended)
        
        # Stack for cross-scale attention
        stacked = torch.stack(scale_outputs, dim=1)
        
        # Cross-scale attention
        cross_attended, _ = self.cross_attention(stacked, stacked, stacked)
        
        # Flatten and fuse
        flattened = cross_attended.view(cross_attended.size(0), -1)
        fused = self.fusion(flattened)
        
        return fused
