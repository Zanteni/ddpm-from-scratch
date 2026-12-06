import torch

from ddpm.diffusion import GaussianDiffusion, LinearSchedule
from ddpm.models import UNet


def tiny_unet(size=8):
    return UNet(in_channels=3, image_size=size, base_channels=16, channel_mults=(1, 2), time_emb_dim=64,
                num_layers=1, num_groups=4, attn_resolutions=(size // 2,))


def make_diffusion(T=1000):
    return GaussianDiffusion(LinearSchedule(), timesteps=T)


# ---------------------------------------------------------------- forward
def test_q_sample_at_t0_stays_close_to_x0():
    d = make_diffusion()
    x_0 = torch.randn(2, 3, 16, 16)
    x_t = d.q_sample(x_0, torch.zeros(2, dtype=torch.long), torch.randn_like(x_0))
    assert (x_t - x_0).abs().mean() < 0.1


def test_q_sample_at_last_t_looks_like_noise():
    d = make_diffusion()
    x_0 = torch.full((2, 3, 16, 16), 5.0)  # a very distinctive, non-noise-like signal
    noise = torch.randn_like(x_0)
    x_t = d.q_sample(x_0, torch.full((2,), 999), noise)
    assert (x_t - noise).abs().mean() < (x_t - x_0).abs().mean()


def test_q_sample_supports_different_t_per_sample():
    d = make_diffusion()
    x_0 = torch.randn(2, 3, 16, 16)
    x_t = d.q_sample(x_0, torch.tensor([0, 999]), torch.randn_like(x_0))
    assert (x_t[1] - x_0[1]).abs().mean() > (x_t[0] - x_0[0]).abs().mean()


# ---------------------------------------------------------------- loss
def test_loss_is_positive_scalar_and_backpropagates():
    d, model = make_diffusion(), tiny_unet()
    loss = d.training_loss(model, torch.randn(2, 3, 8, 8))
    assert loss.dim() == 0 and loss.item() > 0
    loss.backward()
    assert model.init_conv.weight.grad is not None
    assert model.final_conv.weight.grad is not None


def test_perfect_noise_prediction_gives_zero_loss():
    d = make_diffusion()
    x_0 = torch.randn(2, 3, 8, 8)

    class Oracle(torch.nn.Module):
        """Recovers the exact noise from x_t, i.e. a perfect denoiser."""
        def forward(self, x_t, t):
            a = d.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
            b = d.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
            return (x_t - a * x_0) / b

    assert d.training_loss(Oracle(), x_0).item() < 1e-6


# ---------------------------------------------------------------- reverse
def test_p_sample_is_deterministic_at_t0_and_stochastic_after():
    d, model = make_diffusion(), tiny_unet().eval()
    x_t = torch.randn(2, 3, 8, 8)

    def step(t, seed):
        torch.manual_seed(seed)
        return d.p_sample(model, x_t, torch.full((2,), t))

    assert torch.allclose(step(0, 1), step(0, 999))
    assert not torch.allclose(step(500, 1), step(500, 999))


def test_sample_shape_reproducibility_and_finiteness():
    d, model = make_diffusion(T=20), tiny_unet().eval()
    torch.manual_seed(1)
    a = d.sample(model, (2, 3, 8, 8))
    torch.manual_seed(1)
    b = d.sample(model, (2, 3, 8, 8))
    assert a.shape == (2, 3, 8, 8)
    assert torch.allclose(a, b)
    assert torch.isfinite(a).all()


def test_sample_returns_full_trajectory():
    d, model = make_diffusion(T=10), tiny_unet().eval()
    x, trajectory = d.sample(model, (1, 3, 8, 8), return_trajectory=True)
    assert len(trajectory) == 11  # x_T plus one entry per step
    assert torch.equal(trajectory[-1], x)
