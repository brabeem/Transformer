import torch
import torch.nn as nn
import math


class ScaledDotProductAttention(nn.Module):
    """Compute scaled dot-product attention.

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    """

    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        d_k = query.size(-1)

        # (batch, heads, seq_len, d_k) x (batch, heads, d_k, seq_len)
        # -> (batch, heads, seq_len, seq_len)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # (batch, heads, seq_len, seq_len) x (batch, heads, seq_len, d_k)
        # -> (batch, heads, seq_len, d_k)
        output = torch.matmul(attn_weights, value)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention mechanism.

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Linear projections for Q, K, V and output
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout=dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        # 1) Linear projections: (batch, seq_len, d_model) -> (batch, seq_len, d_model)
        query = self.w_q(query)
        key = self.w_k(key)
        value = self.w_v(value)

        # 2) Reshape to (batch, n_heads, seq_len, d_k)
        query = query.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        key = key.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        value = value.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # 3) Adjust mask dimensions for multi-head: (batch, 1, ...) -> broadcast over heads
        if mask is not None:
            mask = mask.unsqueeze(1)  # (batch, 1, seq_len) or (batch, 1, seq_len, seq_len)

        # 4) Apply scaled dot-product attention
        attn_output, attn_weights = self.attention(query, key, value, mask=mask)

        # 5) Concatenate heads: (batch, n_heads, seq_len, d_k) -> (batch, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        # 6) Final linear projection
        output = self.w_o(attn_output)
        return output, attn_weights
