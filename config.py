"""Hyperparameters for the Transformer model."""


class TransformerConfig:
    # Model architecture
    d_model = 512       # Embedding dimension
    n_heads = 8         # Number of attention heads
    n_layers = 6        # Number of encoder/decoder layers
    d_ff = 2048         # Feed-forward hidden dimension
    max_len = 5000      # Maximum sequence length for positional encoding
    dropout = 0.1       # Dropout rate

    # Training
    batch_size = 32
    num_epochs = 20
    learning_rate = 1e-4
    warmup_steps = 4000
    label_smoothing = 0.1

    # Data (for copy task demo)
    vocab_size = 11     # 0=pad, 1=sos, 2=eos, 3-10 are tokens
    seq_len = 10        # Sequence length for copy task
    pad_idx = 0
    sos_idx = 1
    eos_idx = 2

    # Device
    device = "cuda"     # Will fallback to cpu if cuda not available
