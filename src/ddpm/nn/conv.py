import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv2d(nn.Module):
    """
    2D convolution written as a matrix multiply (im2col): F.unfold extracts
    every k x k patch into a column, and one matmul with the flattened
    kernel computes all output pixels at once.
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        fan_in = in_channels * kernel_size * kernel_size
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size) / math.sqrt(fan_in)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        assert x.ndim in (3, 4), f"the input should be 3D or 4D, got {x.ndim}D."
        x = F.pad(x, (self.padding,) * 4)

        if x.ndim == 3:
            B = 1
            _, H, W = x.shape
        else:
            B, _, H, W = x.shape
        H_out = (H - self.kernel_size) // self.stride + 1
        W_out = (W - self.kernel_size) // self.stride + 1

        patches = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride)  # (B, C*k*k, L)
        weight_flat = self.weight.view(self.out_channels, -1)                   # (C_out, C*k*k)
        out = (weight_flat.unsqueeze(0) @ patches).reshape(B, self.out_channels, H_out, W_out)

        if self.bias is not None:
            out = out + self.bias.reshape(1, self.out_channels, 1, 1)
        return out
