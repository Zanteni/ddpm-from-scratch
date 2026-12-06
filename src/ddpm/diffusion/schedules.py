"""
Beta (noise variance) schedules for DDPM.

The forward diffusion process gradually adds Gaussian noise over T
timesteps according to a variance schedule beta_1, ..., beta_T. Every other
quantity the diffusion process needs (alphas, cumulative products,
posterior variances) is derived from these betas in GaussianDiffusion.

Each schedule is a NoiseSchedule subclass registered by name, so the config
picks one with `diffusion.schedule: cosine` and new schedules plug in
without touching any caller.
"""

import math
from abc import ABC, abstractmethod

import torch

from ddpm.registry import Registry


class NoiseSchedule(ABC):
    @abstractmethod
    def betas(self, timesteps: int) -> torch.Tensor:
        """Returns a float64 tensor of shape (timesteps,) with values in (0, 1)."""


SCHEDULES: Registry[type[NoiseSchedule]] = Registry("noise schedule")


@SCHEDULES.register("linear")
class LinearSchedule(NoiseSchedule):
    """
    Original DDPM schedule (Ho et al., 2020): betas increase linearly,
    evenly spaced, from beta_start to beta_end over T steps.
    """

    def __init__(self, beta_start: float = 1e-4, beta_end: float = 0.02):
        self.beta_start = beta_start
        self.beta_end = beta_end

    def betas(self, timesteps):
        return torch.linspace(self.beta_start, self.beta_end, timesteps, dtype=torch.float64)


@SCHEDULES.register("cosine")
class CosineSchedule(NoiseSchedule):
    """
    Cosine schedule from Nichol & Dhariwal, "Improved DDPM" (2021).
    Unlike the linear schedule, betas here are NOT evenly spaced — the
    curve is defined via a cosine shape on alpha_bar directly, keeping
    alpha_bar closer to 1 (less noise) for longer near t=0, then
    transitioning faster later. This avoids destroying image structure
    too early, which the paper found improved sample quality.
    """

    def __init__(self, s: float = 0.008, max_beta: float = 0.999):
        self.s = s
        self.max_beta = max_beta

    def betas(self, timesteps):
        t = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64) / timesteps
        alphas_bar = torch.cos((t + self.s) / (1 + self.s) * math.pi / 2) ** 2
        alphas_bar = alphas_bar / alphas_bar[0]  # normalize so alpha_bar_0 = 1
        betas = 1 - alphas_bar[1:] / alphas_bar[:-1]
        return betas.clamp(min=1e-4, max=self.max_beta)
