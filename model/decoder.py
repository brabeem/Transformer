import torch.nn as nn

from .attention import MultiHeadAttention
from .utils import PositionWiseFeedForward, SublayerConnection


class DecoderLayer(nn.Module):
    """Single decoder layer.

    Each layer has three sub-layers:
    1. Masked multi-head self-attention (prevents attending to future positions)
    2. Multi-head cross-attention (attends to encoder output)
    3. Position-wise feed-forward network

    All sub-layers use residual connections and layer normalization.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.sublayer1 = SublayerConnection(d_model, dropout)
        self.sublayer2 = SublayerConnection(d_model, dropout)
        self.sublayer3 = SublayerConnection(d_model, dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        # Masked self-attention (causal mask prevents looking ahead)
        x = self.sublayer1(x, lambda x: self.self_attn(x, x, x, tgt_mask)[0])
        # Cross-attention over encoder output
        x = self.sublayer2(x, lambda x: self.cross_attn(x, encoder_output, encoder_output, src_mask)[0])
        # Feed-forward
        x = self.sublayer3(x, self.feed_forward)
        return x


class Decoder(nn.Module):
    """Stack of N decoder layers."""

    def __init__(self, d_model, n_heads, d_ff, n_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)
