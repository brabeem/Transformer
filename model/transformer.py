import torch
import torch.nn as nn
import math

from .encoder import Encoder
from .decoder import Decoder
from .positional_encoding import PositionalEncoding


class Transformer(nn.Module):
    """Full Transformer model (Vaswani et al., 2017).

    Encoder-decoder architecture with:
    - Source and target embeddings with positional encoding
    - N-layer encoder stack
    - N-layer decoder stack  
    - Final linear projection to vocabulary
    """

    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=512,
        n_heads=8,
        n_layers=6,
        d_ff=2048,
        max_len=5000,
        dropout=0.1,
        pad_idx=0,
    ):
        super().__init__()

        self.pad_idx = pad_idx
        self.d_model = d_model

        # Embedding layers
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)

        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)

        # Encoder and decoder stacks
        self.encoder = Encoder(d_model, n_heads, d_ff, n_layers, dropout)
        self.decoder = Decoder(d_model, n_heads, d_ff, n_layers, dropout)

        # Final linear layer to project to vocabulary
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)

        # Initialize parameters with Xavier uniform
        self._init_parameters()

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src, src_mask=None):
        """Encode source sequence."""
        src_emb = self.positional_encoding(
            self.src_embedding(src) * math.sqrt(self.d_model)
        )
        return self.encoder(src_emb, src_mask)

    def decode(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        """Decode target sequence given encoder output."""
        tgt_emb = self.positional_encoding(
            self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        )
        return self.decoder(tgt_emb, encoder_output, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        Args:
            src: Source token indices (batch, src_len)
            tgt: Target token indices (batch, tgt_len)
            src_mask: Source padding mask (batch, 1, src_len)
            tgt_mask: Target causal mask (batch, tgt_len, tgt_len)

        Returns:
            logits: (batch, tgt_len, tgt_vocab_size)
        """
        encoder_output = self.encode(src, src_mask)
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)
        logits = self.output_projection(decoder_output)
        return logits

    @staticmethod
    def make_src_mask(src, pad_idx=0):
        """Create source padding mask.

        Masks out padding tokens so attention doesn't attend to them.
        Shape: (batch, 1, src_len)
        """
        return (src != pad_idx).unsqueeze(1)

    @staticmethod
    def make_tgt_mask(tgt, pad_idx=0):
        """Create target mask combining padding mask and causal (look-ahead) mask.

        The causal mask prevents the decoder from attending to future positions.
        Shape: (batch, tgt_len, tgt_len)
        """
        batch_size, tgt_len = tgt.size()

        # Padding mask: (batch, 1, tgt_len)
        pad_mask = (tgt != pad_idx).unsqueeze(1)

        # Causal mask: lower triangular (1, tgt_len, tgt_len)
        causal_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=tgt.device)).bool()
        causal_mask = causal_mask.unsqueeze(0)

        # Combine: (batch, tgt_len, tgt_len)
        return pad_mask & causal_mask
