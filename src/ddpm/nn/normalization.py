import torch
import torch.nn as nn


class GroupNorm(nn.Module):
    """
    Group normalization: channels are split into groups, and each group is
    normalized to zero mean / unit variance over (channels-in-group, H, W),
    independently per sample. Unlike BatchNorm it does not depend on the
    batch size, which matters for the small per-GPU batches diffusion uses.
    """

    def __init__(self, num_groups, num_channels, eps=1e-5):
        super().__init__()
        assert num_channels % num_groups == 0, \
            f"num_channels ({num_channels}) must be divisible by num_groups ({num_groups})"

        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_channels))
        self.beta = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        B, C, H, W = x.shape
        assert C == self.num_channels, f"Expected input with {self.num_channels} channels, got {C}"

        x = x.reshape(B, self.num_groups, C // self.num_groups, H, W)
        mean = x.mean(dim=(2, 3, 4), keepdim=True)
        var = x.var(dim=(2, 3, 4), keepdim=True, unbiased=False)
        x = ((x - mean) / torch.sqrt(var + self.eps)).reshape(B, C, H, W)

        return self.gamma.reshape(1, C, 1, 1) * x + self.beta.reshape(1, C, 1, 1)
