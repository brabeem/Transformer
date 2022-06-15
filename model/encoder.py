import torch.nn as nn

from .attention import MultiHeadAttention
from .utils import PositionWiseFeedForward, SublayerConnection


class EncoderLayer(nn.Module):
    """Single encoder layer.

    Each layer has two sub-layers:
    1. Multi-head self-attention
    2. Position-wise feed-forward network

    Both sub-layers use residual connections and layer normalization.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.sublayer1 = SublayerConnection(d_model, dropout)
        self.sublayer2 = SublayerConnection(d_model, dropout)

    def forward(self, x, src_mask=None):
        # Self-attention sub-layer
        x = self.sublayer1(x, lambda x: self.self_attn(x, x, x, src_mask)[0])
        # Feed-forward sub-layer
        x = self.sublayer2(x, self.feed_forward)
        return x


class Encoder(nn.Module):
    """Stack of N encoder layers."""

    def __init__(self, d_model, n_heads, d_ff, n_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, src_mask=None):
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)
