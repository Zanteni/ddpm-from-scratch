import torch.nn as nn
import torch.nn.functional as F

from ddpm.nn import Backend, ScratchBackend


class ResidualBlock(nn.Module):
    """
    DDPM residual block: two GroupNorm -> SiLU -> Conv2d stages, with the
    diffusion timestep embedding injected between them (added, broadcast
    across all spatial positions), plus a residual connection. If the
    channel count changes, the residual path uses a 1x1 conv (no spatial
    mixing) to match shapes; otherwise it's a plain identity passthrough.
    """

    def __init__(self, in_channels, out_channels, time_emb_dim, num_groups=32, dropout=0.1,
                 backend: type[Backend] = ScratchBackend):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.norm1 = backend.GroupNorm(num_groups=num_groups, num_channels=in_channels)
        self.conv1 = backend.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.time_proj = backend.Linear(time_emb_dim, out_channels)

        self.norm2 = backend.GroupNorm(num_groups=num_groups, num_channels=out_channels)
        self.dropout = backend.Dropout(dropout)
        self.conv2 = backend.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        self.residual_conv = (
            nn.Identity() if in_channels == out_channels
            else backend.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x, t_emb):
        residual = self.residual_conv(x)

        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(t_emb)[:, :, None, None]   # (B, C) -> (B, C, 1, 1), broadcast over H, W
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))

        return h + residual
