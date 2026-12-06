import pytest
import torch

from ddpm.diffusion import SCHEDULES, CosineSchedule, GaussianDiffusion, LinearSchedule


def test_linear_schedule_shape_and_range():
    betas = LinearSchedule().betas(1000)
    assert betas.shape == (1000,)
    assert betas[0] < betas[-1]
    assert torch.all(betas > 0) and torch.all(betas < 1)


def test_cosine_schedule_shape_and_range():
    betas = CosineSchedule().betas(1000)
    assert betas.shape == (1000,)
    assert torch.all(betas > 0) and torch.all(betas < 1)


def test_cosine_betas_are_not_evenly_spaced():
    # The whole point of the cosine schedule: unlike linear, consecutive
    # differences between betas should NOT all be equal.
    diffs = CosineSchedule().betas(1000).diff()
    assert not torch.allclose(diffs, diffs[0].expand_as(diffs), atol=1e-6)


def test_registry_builds_with_kwargs_and_rejects_unknown_names():
    schedule = SCHEDULES.build("linear", beta_start=1e-3, beta_end=0.05)
    assert isinstance(schedule, LinearSchedule) and schedule.beta_end == 0.05
    assert isinstance(SCHEDULES.build("cosine"), CosineSchedule)
    with pytest.raises(ValueError):
        SCHEDULES.build("nonsense")


@pytest.fixture(params=["linear", "cosine"])
def diffusion(request):
    return GaussianDiffusion(SCHEDULES.build(request.param), timesteps=1000)


def test_alphas_cumprod_monotonically_decreasing(diffusion):
    a = diffusion.alphas_cumprod
    assert torch.all(a[1:] <= a[:-1])


def test_alphas_cumprod_boundary_values(diffusion):
    # t=0: almost no noise yet; t=T-1: almost all signal replaced by noise
    assert diffusion.alphas_cumprod[0] > 0.99
    assert diffusion.alphas_cumprod[-1] < 0.05


def test_alphas_cumprod_prev_correctly_shifted(diffusion):
    assert diffusion.alphas_cumprod_prev[0] == 1.0
    assert torch.allclose(diffusion.alphas_cumprod_prev[1:], diffusion.alphas_cumprod[:-1])


def test_sqrt_relations_consistent(diffusion):
    # The buffers were computed in float64; recomputing 1 - alpha_bar from
    # the stored float32 alpha_bar (~0.9999 at small t) loses digits, which
    # is exactly why GaussianDiffusion does the math in float64.
    a = diffusion.alphas_cumprod
    assert torch.allclose(diffusion.sqrt_alphas_cumprod, a.sqrt())
    assert torch.allclose(diffusion.sqrt_one_minus_alphas_cumprod, (1 - a).sqrt(), rtol=1e-3)


def test_posterior_variance_is_non_negative_and_zero_at_t0(diffusion):
    assert torch.all(diffusion.posterior_variance >= 0)
    # This is what makes the final sampling step deterministic.
    assert diffusion.posterior_variance[0] == 0


def test_constants_are_not_saved_in_state_dict(diffusion):
    # They are derived from the config, so checkpoints don't need them.
    assert diffusion.state_dict() == {}
