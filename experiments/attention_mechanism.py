"""
attention_mechanism.py — multi-head self-attention from scratch in PyTorch.
Built this to actually understand the math behind transformers instead of
just importing it from a library.

Based on "Attention Is All You Need" (Vaswani et al. 2017).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    """
    The core attention operation.

    For each query, compute how much to "attend" to each key,
    then use those attention weights to take a weighted average of the values.

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

    Why divide by sqrt(d_k)?
    When d_k is large, the dot products grow in magnitude, which pushes
    softmax into regions with very small gradients. Scaling fixes this.
    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,   # (batch, heads, seq_len, d_k)
        key: torch.Tensor,     # (batch, heads, seq_len, d_k)
        value: torch.Tensor,   # (batch, heads, seq_len, d_v)
        mask: torch.Tensor = None,  # optional causal/padding mask
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_k = query.size(-1)

        # QK^T — shape: (batch, heads, seq_len, seq_len)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        # apply mask before softmax (set masked positions to -inf so they get ~0 after softmax)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        # softmax along last dim — attention weights sum to 1 for each query position
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # weighted sum of values
        output = torch.matmul(attn_weights, value)  # (batch, heads, seq_len, d_v)

        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention = run attention h times in parallel with different learned projections.

    Why multiple heads?
    Each head can attend to different positions for different reasons.
    One head might focus on syntax, another on semantics, etc.
    It's similar to how CNNs have multiple filter banks.

    d_model is split into h heads, each of size d_k = d_model / h.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # dimension per head

        # learned linear projections — one set per head, packed into a single matrix
        self.W_q = nn.Linear(d_model, d_model)  # projects queries
        self.W_k = nn.Linear(d_model, d_model)  # projects keys
        self.W_v = nn.Linear(d_model, d_model)  # projects values
        self.W_o = nn.Linear(d_model, d_model)  # output projection

        self.attention = ScaledDotProductAttention(dropout=dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape from (batch, seq_len, d_model) to (batch, heads, seq_len, d_k).
        This lets us run attention in parallel for all heads.
        """
        batch, seq_len, _ = x.size()
        x = x.view(batch, seq_len, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # (batch, heads, seq_len, d_k)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reverse of _split_heads — (batch, heads, seq_len, d_k) -> (batch, seq_len, d_model)."""
        batch, _, seq_len, _ = x.size()
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq_len, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # project and split into heads
        Q = self._split_heads(self.W_q(query))
        K = self._split_heads(self.W_k(key))
        V = self._split_heads(self.W_v(value))

        # run attention for all heads in parallel
        attn_output, attn_weights = self.attention(Q, K, V, mask)

        # merge heads back and project
        output = self.W_o(self._merge_heads(attn_output))

        return output, attn_weights


class PositionalEncoding(nn.Module):
    """
    Adds positional information to token embeddings.

    Transformers have no recurrence or convolution, so without this
    the model has no idea about word order (position 0 vs position 100 look the same).

    Uses sine and cosine functions at different frequencies:
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Why sinusoids? They let the model generalize to sequences longer than
    what it saw during training, and the relative position PE(pos+k) can be
    expressed as a linear function of PE(pos).
    """

    def __init__(self, d_model: int, max_seq_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # build PE matrix once, register as buffer (not a learned parameter)
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len).unsqueeze(1).float()

        # 10000^(2i/d_model) using log for numerical stability
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)   # even dims: sin
        pe[:, 1::2] = torch.cos(position * div_term)   # odd dims: cos

        pe = pe.unsqueeze(0)  # (1, max_seq_len, d_model) — batch dim
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


def demo():
    """Quick sanity check that shapes work out."""
    batch_size = 2
    seq_len = 16
    d_model = 64
    num_heads = 4

    x = torch.randn(batch_size, seq_len, d_model)

    # positional encoding
    pos_enc = PositionalEncoding(d_model=d_model)
    x_encoded = pos_enc(x)
    print(f"after positional encoding: {x_encoded.shape}")  # (2, 16, 64)

    # multi-head attention (self-attention: Q=K=V=same input)
    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
    output, weights = mha(x_encoded, x_encoded, x_encoded)
    print(f"attention output: {output.shape}")     # (2, 16, 64)
    print(f"attention weights: {weights.shape}")  # (2, 4, 16, 16) — (batch, heads, seq, seq)

    # check that attention weights sum to 1 along last dim (they're a distribution)
    weight_sum = weights.sum(dim=-1)
    print(f"attention weights sum to 1: {torch.allclose(weight_sum, torch.ones_like(weight_sum), atol=1e-5)}")


if __name__ == "__main__":
    demo()
