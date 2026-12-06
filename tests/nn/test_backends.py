"""
The torch backend must compute exactly what the scratch backend computes:
same weights in, same outputs out. The two name their parameters
differently, so weights are copied across module by module.
"""

import pytest
import torch
import torch.nn as nn

from ddpm.models import UNet
from ddpm.nn import BACKENDS, ScratchBackend, TorchBackend
from ddpm.nn import conv, linear, normalization


@torch.no_grad()
def copy_scratch_to_torch(scratch: nn.Module, torch_module: nn.Module) -> None:
    for src, dst in zip(scratch.modules(), torch_module.modules()):
        if isinstance(src, linear.Linear):
            dst.weight.copy_(src.weight.t())        # scratch stores (in, out)
            if src.bias is not None:
                dst.bias.copy_(src.bias)
        elif isinstance(src, normalization.GroupNorm):
            dst.weight.copy_(src.gamma)
            dst.bias.copy_(src.beta)
        elif isinstance(src, conv.Conv2d):
            dst.weight.copy_(src.weight)
            if src.bias is not None:
                dst.bias.copy_(src.bias)


def make_pair(factory):
    a, b = factory(ScratchBackend), factory(TorchBackend)
    copy_scratch_to_torch(a, b)
    return a.eval(), b.eval()


@pytest.mark.parametrize("factory, shape", [
    (lambda be: be.Conv2d(8, 16, kernel_size=3, stride=2, padding=1), (2, 8, 10, 10)),
    (lambda be: be.Linear(8, 16), (4, 8)),
    (lambda be: be.GroupNorm(num_groups=4, num_channels=16), (2, 16, 6, 6)),
    (lambda be: be.Attention(channels=16, num_heads=4), (2, 16, 4, 4)),
])
def test_layers_match(factory, shape):
    scratch, fast = make_pair(factory)
    x = torch.randn(shape)
    assert torch.allclose(scratch(x), fast(x), atol=1e-5)


def test_full_unet_matches():
    torch.manual_seed(0)
    scratch, fast = make_pair(lambda be: UNet(in_channels=3, image_size=16, base_channels=16,
                                             channel_mults=(1, 2), time_emb_dim=64, num_layers=1,
                                             num_groups=4, attn_resolutions=(8,), backend=be))
    x, t = torch.randn(2, 3, 16, 16), torch.tensor([3, 700])
    assert torch.allclose(scratch(x, t), fast(x, t), atol=1e-4)


def test_parameter_counts_match():
    def build(be):
        return UNet(image_size=16, base_channels=16, channel_mults=(1, 2), time_emb_dim=64,
                    num_layers=1, num_groups=4, attn_resolutions=(8,), backend=be)
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(build(ScratchBackend)) == count(build(TorchBackend))


def test_registry_lookup():
    assert BACKENDS.get("scratch") is ScratchBackend
    assert BACKENDS.get("torch") is TorchBackend
    with pytest.raises(ValueError):
        BACKENDS.get("nonsense")
