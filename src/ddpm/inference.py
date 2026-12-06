"""
Loading a trained model back from a checkpoint and generating images.
The checkpoint carries its own config, so no architecture flags are needed.
"""

from dataclasses import dataclass

import torch

from ddpm.config import Config
from ddpm.datasets import unnormalize_to_zero_to_one
from ddpm.diffusion import GaussianDiffusion, build_diffusion
from ddpm.models import build_model
from ddpm.training.checkpoint import load_checkpoint


@dataclass
class Pretrained:
    model: torch.nn.Module
    diffusion: GaussianDiffusion
    config: Config
    step: int


def load_pretrained(path, device, use_ema=True) -> Pretrained:
    """Rebuilds the trained model (in eval mode, on `device`) from a checkpoint."""
    state = load_checkpoint(path, device)
    cfg = Config.from_dict(state["config"])
    model = build_model(cfg.model, cfg.data)
    model.load_state_dict(state["ema" if use_ema else "model"])
    return Pretrained(model.to(device).eval(), build_diffusion(cfg.diffusion).to(device), cfg, state["step"])


@torch.no_grad()
def generate(model, diffusion: GaussianDiffusion, cfg: Config, num_images: int, batch_size: int):
    """Yields batches of generated images in [0, 1], on the model's device."""
    d = cfg.data
    autocast = torch.autocast("cuda", dtype=torch.float16, enabled=diffusion.betas.is_cuda)
    for start in range(0, num_images, batch_size):
        n = min(batch_size, num_images - start)
        with autocast:
            x = diffusion.sample(model, (n, d.channels, d.image_size, d.image_size))
        yield unnormalize_to_zero_to_one(x.float()).clamp(0, 1)
