from ddpm.config import DiffusionConfig
from ddpm.diffusion.gaussian_diffusion import GaussianDiffusion
from ddpm.diffusion.schedules import SCHEDULES, CosineSchedule, LinearSchedule, NoiseSchedule


def build_diffusion(cfg: DiffusionConfig) -> GaussianDiffusion:
    schedule = SCHEDULES.build(cfg.schedule, **cfg.schedule_kwargs)
    return GaussianDiffusion(schedule, timesteps=cfg.timesteps)


__all__ = [
    "SCHEDULES", "CosineSchedule", "GaussianDiffusion", "LinearSchedule", "NoiseSchedule",
    "build_diffusion",
]
