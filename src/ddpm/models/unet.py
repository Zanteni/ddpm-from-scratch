import torch.nn as nn
import torch.nn.functional as F

from ddpm.models.blocks.attention_block import AttentionBlock
from ddpm.models.blocks.down_block import DownBlock
from ddpm.models.blocks.residual_block import ResidualBlock
from ddpm.models.blocks.up_block import UpBlock
from ddpm.models.embeddings.timestep_mlp import TimestepMLP
from ddpm.nn import Backend, ScratchBackend


class UNet(nn.Module):
    """
    Full DDPM UNet (Ho et al., 2020): predicts the noise added to an image
    at a given diffusion timestep.

    Level i works at resolution image_size / 2^i with base_channels *
    channel_mults[i] channels. DownBlock i processes level i and hands a
    half-resolution map to level i+1; UpBlock i mirrors it on the way back.
    Self-attention is enabled in every block whose working resolution is in
    attn_resolutions (16x16 in the paper), and always in the bottleneck,
    where full pairwise attention is both affordable and semantically useful.

    Skip connections from every DownBlock are collected into one flat list
    and consumed (via .pop, LIFO) by the UpBlocks in reverse order, giving
    the decoder direct access to the fine spatial detail lost during
    downsampling.

    `backend` selects the layer implementations (see ddpm.nn.backends); it
    changes speed and memory, never the architecture or the parameters.
    """

    def __init__(self, in_channels=3, image_size=32, base_channels=128, channel_mults=(1, 2, 4),
                 time_emb_dim=512, num_layers=2, num_groups=32, num_heads=4,
                 attn_resolutions=(16,), dropout=0.1, backend: type[Backend] = ScratchBackend):
        super().__init__()
        assert image_size % 2 ** (len(channel_mults) - 1) == 0, \
            "image_size must be divisible by 2^(len(channel_mults) - 1)"

        block_kwargs = dict(time_emb_dim=time_emb_dim, num_groups=num_groups, dropout=dropout, backend=backend)
        stage_kwargs = dict(block_kwargs, num_layers=num_layers, num_heads=num_heads)

        self.time_mlp = TimestepMLP(base_channels, time_emb_dim, time_emb_dim, backend=backend)
        self.init_conv = backend.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        resolutions = [image_size // 2 ** i for i in range(len(channel_mults))]
        channels = [base_channels * mult for mult in channel_mults]
        levels = range(len(channels) - 1)

        self.down_blocks = nn.ModuleList([
            DownBlock(channels[i], channels[i + 1],
                      use_attention=resolutions[i] in attn_resolutions, **stage_kwargs)
            for i in levels
        ])

        mid = channels[-1]
        self.mid_block1 = ResidualBlock(mid, mid, **block_kwargs)
        self.mid_attn = AttentionBlock(mid, num_heads=num_heads, num_groups=num_groups, backend=backend)
        self.mid_block2 = ResidualBlock(mid, mid, **block_kwargs)

        self.up_blocks = nn.ModuleList([
            UpBlock(channels[i + 1], channels[i], skip_channels=channels[i + 1],
                    use_attention=resolutions[i] in attn_resolutions, **stage_kwargs)
            for i in reversed(levels)
        ])

        self.final_norm = backend.GroupNorm(num_groups=num_groups, num_channels=base_channels)
        self.final_conv = backend.Conv2d(base_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        x = self.init_conv(x)

        skip_connections = []
        for down_block in self.down_blocks:
            x, skips = down_block(x, t_emb)
            skip_connections.extend(skips)

        x = self.mid_block1(x, t_emb)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t_emb)

        for up_block in self.up_blocks:
            x = up_block(x, t_emb, skip_connections)

        return self.final_conv(F.silu(self.final_norm(x)))
