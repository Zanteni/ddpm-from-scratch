import torch.nn as nn

from ddpm.nn import Backend, ScratchBackend


class AttentionBlock(nn.Module):
    """
    Wraps raw self-attention with GroupNorm and a residual connection,
    following the DDPM UNet architecture (Ho et al., 2020). Normalizing
    before attention keeps the softmax numerically stable; the residual
    connection lets gradients skip straight past attention if it isn't
    useful at a given resolution, and lets the network fall back to pure
    convolutional features when attention adds nothing.
    """

    def __init__(self, channels, num_heads=4, num_groups=32, backend: type[Backend] = ScratchBackend):
        super().__init__()
        self.norm = backend.GroupNorm(num_channels=channels, num_groups=num_groups)
        self.attn = backend.Attention(channels=channels, num_heads=num_heads)

    def forward(self, x):
        return x + self.attn(self.norm(x))
