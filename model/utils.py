import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Layer normalization."""

    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class PositionWiseFeedForward(nn.Module):
    """Position-wise feed-forward network.

    FFN(x) = max(0, x W_1 + b_1) W_2 + b_2

    Two linear transformations with a ReLU activation in between.
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        return self.linear2(self.dropout(self.relu(self.linear1(x))))


class SublayerConnection(nn.Module):
    """Residual connection followed by layer normalization.

    output = LayerNorm(x + Sublayer(x))
    """

    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, sublayer):
        # Pre-norm variant (slightly different from paper but widely used)
        return x + self.dropout(sublayer(self.norm(x)))
