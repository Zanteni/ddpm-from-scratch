import torch.nn as nn

from ddpm.models.blocks.attention_block import AttentionBlock
from ddpm.models.blocks.downsample import Downsample
from ddpm.models.blocks.residual_block import ResidualBlock
from ddpm.nn import Backend, ScratchBackend


class DownBlock(nn.Module):
    """
    One encoder stage of the UNet: a stack of ResidualBlocks (each optionally
    followed by self-attention), then a strided-conv downsample that halves
    spatial resolution. Attention is only enabled at specific resolutions in
    the full UNet (16x16 per the original DDPM paper); elsewhere nn.Identity
    stands in for it, so forward() is the same code path either way.

    Returns both the downsampled output (fed to the next DownBlock) and the
    list of pre-downsample feature maps (skip connections), which the
    corresponding UpBlock later concatenates back in at matching resolution.
    """

    def __init__(self, in_channels, out_channels, time_emb_dim, num_layers=2, use_attention=False,
                 num_groups=32, num_heads=4, dropout=0.1, backend: type[Backend] = ScratchBackend):
        super().__init__()
        self.res_blocks = nn.ModuleList([
            ResidualBlock(
                in_channels=in_channels if i == 0 else out_channels,
                out_channels=out_channels,
                time_emb_dim=time_emb_dim,
                num_groups=num_groups,
                dropout=dropout,
                backend=backend,
            )
            for i in range(num_layers)
        ])
        self.attn_blocks = nn.ModuleList([
            AttentionBlock(out_channels, num_heads=num_heads, num_groups=num_groups, backend=backend)
            if use_attention else nn.Identity()
            for _ in range(num_layers)
        ])
        self.downsample = Downsample(out_channels, backend=backend)

    def forward(self, x, t_emb):
        skip_connections = []
        for res_block, attn_block in zip(self.res_blocks, self.attn_blocks):
            x = attn_block(res_block(x, t_emb))
            skip_connections.append(x)
        return self.downsample(x), skip_connections
