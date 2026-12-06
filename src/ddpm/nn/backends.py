"""
Layer backends: which implementation of each primitive layer the model uses.

A backend is an abstract factory: blocks call `backend.Conv2d(...)`,
`backend.GroupNorm(...)` and so on, without knowing which implementation
they get. The choice is made once, in the config (`model.backend`).

    scratch  the hand-written layers in ddpm.nn: readable, slow, memory hungry
    torch    torch.nn's own layers (fused CUDA kernels): use this to train

Why the difference matters at 64x64: the scratch Conv2d materializes every
patch with F.unfold, a (B, C*k*k, H*W) tensor per layer, and the scratch
attention materializes the full (B, heads, N, N) score matrix. The torch
layers do neither.

The two backends name their parameters differently (gamma/beta vs
weight/bias, Linear weights transposed), so a checkpoint is tied to the
backend it was trained with.
"""

import torch.nn as nn
import torch.nn.functional as F

from ddpm.nn import attention, conv, dropout, linear, normalization
from ddpm.registry import Registry


class Backend:
    Conv2d: type[nn.Module]
    Linear: type[nn.Module]
    GroupNorm: type[nn.Module]
    Dropout: type[nn.Module]
    Attention: type[nn.Module]


BACKENDS: Registry[type[Backend]] = Registry("layer backend")


@BACKENDS.register("scratch")
class ScratchBackend(Backend):
    Conv2d = conv.Conv2d
    Linear = linear.Linear
    GroupNorm = normalization.GroupNorm
    Dropout = dropout.Dropout
    Attention = attention.MultiHeadAttention


class SDPAttention(attention.MultiHeadAttention):
    """
    torch.nn has no self-attention over image feature maps (nn.MultiheadAttention
    works on token sequences), so this reuses the scratch module's reshaping
    with torch.nn.Linear projections and PyTorch's fused attention kernel.
    """

    def __init__(self, channels, num_heads=4, qkv_bias=True):
        super().__init__(channels, num_heads, qkv_bias, linear=nn.Linear)

    def attend(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v)


@BACKENDS.register("torch")
class TorchBackend(Backend):
    Conv2d = nn.Conv2d
    Linear = nn.Linear
    GroupNorm = nn.GroupNorm
    Dropout = nn.Dropout
    Attention = SDPAttention
