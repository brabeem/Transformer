# Transformer Architecture from Scratch

A clean, from-scratch implementation of the Transformer architecture from ["Attention Is All You Need" (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) using PyTorch.

Built as a self-directed study to gain deep understanding of attention mechanisms, positional encoding, and the encoder-decoder framework — serving as a prerequisite for research on video moment retrieval and cross-modal fusion.

## Architecture

```
Input Embedding + Positional Encoding
            │
    ┌───────▼───────┐
    │   Encoder (Nx) │
    │  ┌───────────┐ │
    │  │ Multi-Head │ │
    │  │ Self-Attn  │ │
    │  ├───────────┤ │
    │  │ Add & Norm │ │
    │  ├───────────┤ │
    │  │ Feed Fwd   │ │
    │  ├───────────┤ │
    │  │ Add & Norm │ │
    │  └───────────┘ │
    └───────┬───────┘
            │
    ┌───────▼───────┐
    │   Decoder (Nx) │
    │  ┌───────────┐ │
    │  │ Masked MH  │ │
    │  │ Self-Attn  │ │
    │  ├───────────┤ │
    │  │ Add & Norm │ │
    │  ├───────────┤ │
    │  │ Multi-Head │ │
    │  │ Cross-Attn │ │
    │  ├───────────┤ │
    │  │ Add & Norm │ │
    │  ├───────────┤ │
    │  │ Feed Fwd   │ │
    │  ├───────────┤ │
    │  │ Add & Norm │ │
    │  └───────────┘ │
    └───────┬───────┘
            │
     Linear + Softmax
            │
         Output
```

## Project Structure

```
transformer/
├── model/
│   ├── attention.py          # Multi-head self-attention
│   ├── positional_encoding.py # Sinusoidal positional encoding
│   ├── encoder.py            # Encoder layer and stack
│   ├── decoder.py            # Decoder layer and stack
│   ├── transformer.py        # Full Transformer model
│   └── utils.py              # Layer norm, feed-forward, etc.
├── train.py                  # Training loop (toy copy task)
├── config.py                 # Hyperparameters
├── requirements.txt
└── README.md
```

## Key Components

- **Scaled Dot-Product Attention**: `Attention(Q, K, V) = softmax(QK^T / √d_k) V`
- **Multi-Head Attention**: Parallel attention heads with learned linear projections
- **Positional Encoding**: Sinusoidal functions to inject sequence order information
- **Encoder**: Stack of N identical layers (self-attention + feed-forward)
- **Decoder**: Stack of N identical layers (masked self-attention + cross-attention + feed-forward)
- **Residual Connections & Layer Normalization**: Applied around each sub-layer

## Usage

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Train on Copy Task
A simple sequence-copying task to verify the architecture works correctly:
```bash
python train.py
```

The model learns to copy an input sequence to the output, demonstrating that all components (attention, encoding, decoding) function properly.

## Hyperparameters (default)

| Parameter | Value |
|-----------|-------|
| d_model   | 512   |
| n_heads   | 8     |
| n_layers  | 6     |
| d_ff      | 2048  |
| dropout   | 0.1   |
| max_len   | 5000  |

## References

- Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
