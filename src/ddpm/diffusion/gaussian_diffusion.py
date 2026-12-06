"""
Gaussian diffusion (Ho et al., 2020): the forward noising process, the
training loss, and ancestral sampling, all sharing one set of precomputed
schedule constants.

The constants are registered as buffers, so `diffusion.to(device)` moves
them all at once and nothing has to pass them around by hand. They are
computed in float64 and stored as float32: the cumulative product over
1000 steps loses visible precision in float32.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ddpm.diffusion.schedules import NoiseSchedule


def _extract(constants: torch.Tensor, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Gathers constants[t] per sample, shaped (B, 1, 1, 1) to broadcast against x."""
    return constants[t].reshape(-1, *([1] * (x.ndim - 1)))


class GaussianDiffusion(nn.Module):
    def __init__(self, schedule: NoiseSchedule, timesteps: int = 1000):
        super().__init__()
        self.timesteps = timesteps

        betas = schedule.betas(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)                       # alpha_bar_t
        alphas_cumprod_prev = torch.cat([alphas_cumprod.new_ones(1), alphas_cumprod[:-1]])

        # Variance of the true posterior q(x_{t-1} | x_t, x_0). At t=0 it is
        # exactly 0 (alpha_bar_{-1} := 1), so the final sampling step adds no
        # noise without any special-casing of t == 0.
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

        buffers = {
            "betas": betas,
            "alphas_cumprod": alphas_cumprod,
            "alphas_cumprod_prev": alphas_cumprod_prev,
            # q(x_t | x_0)
            "sqrt_alphas_cumprod": alphas_cumprod.sqrt(),
            "sqrt_one_minus_alphas_cumprod": (1.0 - alphas_cumprod).sqrt(),
            # p(x_{t-1} | x_t)
            "sqrt_recip_alphas": (1.0 / alphas).sqrt(),
            "eps_coef": betas / (1.0 - alphas_cumprod).sqrt(),
            "posterior_variance": posterior_variance,
            "posterior_std": posterior_variance.sqrt(),
        }
        for name, value in buffers.items():
            self.register_buffer(name, value.float(), persistent=False)

    # ------------------------------------------------------------------
    # Forward process
    # ------------------------------------------------------------------
    def q_sample(self, x_0, t, noise):
        """
        Samples x_t ~ q(x_t | x_0) in closed form, without simulating t
        sequential noising steps:

            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps

        As t increases, alpha_bar_t shrinks from ~1 toward ~0, smoothly
        interpolating x_t from "all signal" to "all noise". t may differ
        across the batch.
        """
        return (_extract(self.sqrt_alphas_cumprod, t, x_0) * x_0
                + _extract(self.sqrt_one_minus_alphas_cumprod, t, x_0) * noise)

    # ------------------------------------------------------------------
    # Training objective
    # ------------------------------------------------------------------
    def training_loss(self, model, x_0):
        """
        Simplified DDPM loss (Eq. 14): pick a random timestep per image,
        noise the image, and regress the model's noise prediction onto the
        noise that was actually added. Plain MSE on the noise works as well
        in practice as the full variational bound.
        """
        t = torch.randint(0, self.timesteps, (x_0.shape[0],), device=x_0.device)
        noise = torch.randn_like(x_0)
        x_t = self.q_sample(x_0, t, noise)
        return F.mse_loss(model(x_t, t), noise)

    # ------------------------------------------------------------------
    # Reverse process
    # ------------------------------------------------------------------
    @torch.no_grad()
    def p_sample(self, model, x_t, t):
        """
        One reverse step x_t -> x_{t-1} (Eq. 11):

            mu_theta = 1/sqrt(alpha_t) * (x_t - beta_t / sqrt(1 - alpha_bar_t) * eps_theta)
            x_{t-1}  = mu_theta + sigma_t * z,   z ~ N(0, I)

        sigma_t is 0 at t=0, which makes the last step deterministic.
        """
        eps = model(x_t, t)
        mean = _extract(self.sqrt_recip_alphas, t, x_t) * (x_t - _extract(self.eps_coef, t, x_t) * eps)
        return mean + _extract(self.posterior_std, t, x_t) * torch.randn_like(x_t)

    @torch.no_grad()
    def sample(self, model, shape, return_trajectory=False):
        """
        Generates images from pure noise by running all T reverse steps
        (Algorithm 2). Returns x_0, or (x_0, [x_T, ..., x_0]) if
        return_trajectory is set.
        """
        device = self.betas.device
        x = torch.randn(shape, device=device)
        trajectory = [x] if return_trajectory else None

        for step in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), step, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t)
            if return_trajectory:
                trajectory.append(x)

        return (x, trajectory) if return_trajectory else x
