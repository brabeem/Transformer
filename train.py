"""Training loop for the Transformer on a toy copy task.

The copy task: given an input sequence [SOS, x1, x2, ..., xn, EOS],
the model must output the same sequence. This is a simple sanity check
that verifies all components of the transformer work correctly.
"""

import torch
import torch.nn as nn
import numpy as np

from model.transformer import Transformer
from config import TransformerConfig as cfg


def generate_copy_data(batch_size, seq_len, vocab_size, pad_idx, sos_idx, eos_idx):
    """Generate a batch of copy-task data.

    Input:  [SOS, x1, x2, ..., xn, EOS, PAD, ...]
    Target: [SOS, x1, x2, ..., xn, EOS, PAD, ...]
    """
    # Random tokens from the non-special vocabulary
    data = torch.randint(eos_idx + 1, vocab_size, (batch_size, seq_len))

    # Build source: [SOS] + data + [EOS]
    sos_col = torch.full((batch_size, 1), sos_idx, dtype=torch.long)
    eos_col = torch.full((batch_size, 1), eos_idx, dtype=torch.long)
    src = torch.cat([sos_col, data, eos_col], dim=1)

    # Target is the same as source for the copy task
    tgt = src.clone()

    return src, tgt


class LabelSmoothingLoss(nn.Module):
    """Cross-entropy loss with label smoothing."""

    def __init__(self, vocab_size, pad_idx, smoothing=0.1):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction='sum')
        self.pad_idx = pad_idx
        self.vocab_size = vocab_size
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, logits, target):
        """
        Args:
            logits: (batch * seq_len, vocab_size) - log probabilities
            target: (batch * seq_len,) - target indices
        """
        logits = logits.log_softmax(dim=-1)

        with torch.no_grad():
            true_dist = torch.zeros_like(logits)
            true_dist.fill_(self.smoothing / (self.vocab_size - 2))  # -2 for pad and true label
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
            true_dist[:, self.pad_idx] = 0

            # Zero out positions where target is padding
            mask = (target == self.pad_idx)
            true_dist[mask] = 0

        return self.criterion(logits, true_dist)


class TransformerLRScheduler:
    """Learning rate schedule from the paper.

    lrate = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))
    """

    def __init__(self, optimizer, d_model, warmup_steps):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = self.d_model ** (-0.5) * min(
            self.step_num ** (-0.5),
            self.step_num * self.warmup_steps ** (-1.5)
        )
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr


def train():
    # Device setup
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create model
    model = Transformer(
        src_vocab_size=cfg.vocab_size,
        tgt_vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        d_ff=cfg.d_ff,
        max_len=cfg.max_len,
        dropout=cfg.dropout,
        pad_idx=cfg.pad_idx,
    ).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # Loss and optimizer
    criterion = LabelSmoothingLoss(cfg.vocab_size, cfg.pad_idx, cfg.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = TransformerLRScheduler(optimizer, cfg.d_model, cfg.warmup_steps)

    # Training loop
    model.train()
    steps_per_epoch = 100

    for epoch in range(1, cfg.num_epochs + 1):
        total_loss = 0

        for step in range(steps_per_epoch):
            # Generate batch
            src, tgt = generate_copy_data(
                cfg.batch_size, cfg.seq_len, cfg.vocab_size,
                cfg.pad_idx, cfg.sos_idx, cfg.eos_idx
            )
            src, tgt = src.to(device), tgt.to(device)

            # Decoder input: all tokens except the last
            tgt_input = tgt[:, :-1]
            # Decoder target: all tokens except the first (shifted right)
            tgt_output = tgt[:, 1:]

            # Create masks
            src_mask = Transformer.make_src_mask(src, cfg.pad_idx)
            tgt_mask = Transformer.make_tgt_mask(tgt_input, cfg.pad_idx)

            # Forward pass
            logits = model(src, tgt_input, src_mask, tgt_mask)

            # Compute loss
            logits_flat = logits.contiguous().view(-1, cfg.vocab_size)
            tgt_flat = tgt_output.contiguous().view(-1)
            loss = criterion(logits_flat, tgt_flat)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            lr = scheduler.step()

            total_loss += loss.item()

        avg_loss = total_loss / steps_per_epoch
        print(f"Epoch {epoch:3d}/{cfg.num_epochs} | Loss: {avg_loss:.4f} | LR: {lr:.6f}")

    # Evaluation: test the copy task
    print("\n--- Evaluation ---")
    model.eval()
    with torch.no_grad():
        src, tgt = generate_copy_data(
            5, cfg.seq_len, cfg.vocab_size,
            cfg.pad_idx, cfg.sos_idx, cfg.eos_idx
        )
        src = src.to(device)

        # Greedy decoding
        src_mask = Transformer.make_src_mask(src, cfg.pad_idx)
        encoder_output = model.encode(src, src_mask)

        # Start with SOS token
        decoder_input = torch.full((5, 1), cfg.sos_idx, dtype=torch.long, device=device)

        for _ in range(cfg.seq_len + 1):  # +1 for EOS
            tgt_mask = Transformer.make_tgt_mask(decoder_input, cfg.pad_idx)
            decoder_output = model.decode(decoder_input, encoder_output, src_mask, tgt_mask)
            logits = model.output_projection(decoder_output)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            decoder_input = torch.cat([decoder_input, next_token], dim=1)

        print("Source sequences:")
        print(src.cpu().numpy())
        print("\nPredicted sequences (greedy decode):")
        print(decoder_input.cpu().numpy())
        print("\nExpected target:")
        print(tgt.cpu().numpy())

        # Compute accuracy
        min_len = min(decoder_input.size(1), tgt.size(1))
        correct = (decoder_input[:, :min_len].cpu() == tgt[:, :min_len]).float().mean()
        print(f"\nCopy accuracy: {correct:.2%}")


if __name__ == "__main__":
    train()
