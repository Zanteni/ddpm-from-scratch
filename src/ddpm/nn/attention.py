import math

import torch
import torch.nn as nn

from ddpm.nn.linear import Linear


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention over the spatial positions of a feature map.
    Each of the H*W pixels becomes a token of dimension C; every token
    attends to every other token, so the cost grows as (H*W)^2.

    The core attention math lives in `attend`, separate from the token
    reshaping in `forward`, so a subclass can swap in a fused kernel
    (see ddpm.nn.backends) without touching anything else.
    """

    def __init__(self, channels, num_heads=4, qkv_bias=True, linear=Linear):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = 1 / math.sqrt(self.head_dim)

        self.q = linear(channels, channels, bias=qkv_bias)
        self.k = linear(channels, channels, bias=qkv_bias)
        self.v = linear(channels, channels, bias=qkv_bias)

        # Output projection: combines the concatenated multi-head outputs
        # back into a single `channels`-sized representation.
        self.proj = linear(channels, channels, bias=qkv_bias)

    def attend(self, q, k, v):
        """softmax(Q K^T / sqrt(d)) V, all tensors shaped (B, heads, N, head_dim)."""
        scores = (q @ k.transpose(-2, -1)) * self.scale   # (B, heads, N, N)
        weights = torch.softmax(scores, dim=-1)
        return weights @ v

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W

        # (B, C, H, W) -> (B, N, C): one token per pixel
        tokens = x.flatten(2).transpose(1, 2)

        # (B, N, C) -> (B, heads, N, head_dim)
        def split_heads(t):
            return t.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        q = split_heads(self.q(tokens))
        k = split_heads(self.k(tokens))
        v = split_heads(self.v(tokens))

        out = self.attend(q, k, v)

        # (B, heads, N, head_dim) -> (B, N, C) -> (B, C, H, W)
        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        return out.transpose(1, 2).reshape(B, C, H, W)
