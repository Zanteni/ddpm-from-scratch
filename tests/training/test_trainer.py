"""End-to-end: the real Trainer on a tiny model and a tiny image folder."""

import numpy as np
import pytest
import torch
from PIL import Image

from ddpm.config import Config
from ddpm.datasets import build_dataloader
from ddpm.diffusion import build_diffusion
from ddpm.distributed import DistributedContext
from ddpm.inference import generate, load_pretrained
from ddpm.models import build_model
from ddpm.training import Trainer


@pytest.fixture
def cfg(tmp_path):
    for i in range(8):
        pixels = np.random.randint(0, 256, (20, 20, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(tmp_path / f"{i}.png")
    return Config.load("configs/smoke.yaml", [
        f"data.root={tmp_path.as_posix()}",
        f"training.output_dir={(tmp_path / 'out').as_posix()}",
        "training.max_steps=6", "training.log_every=2", "training.sample_every=3",
        "training.checkpoint_every=3", "diffusion.timesteps=10",
    ])


def make_trainer(cfg):
    ctx = DistributedContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"))
    return Trainer(cfg, build_model(cfg.model, cfg.data), build_diffusion(cfg.diffusion),
                   build_dataloader(cfg.data, cfg.training.batch_size, ctx), ctx)


def test_fit_saves_checkpoints_and_resumes(cfg):
    trainer = make_trainer(cfg)
    trainer.fit()
    final = trainer.output_dir / "checkpoints" / "final.pt"
    assert trainer.step == 6
    assert final.exists() and (trainer.output_dir / "checkpoints" / "latest.pt").exists()

    cfg.training.resume = str(final)
    cfg.training.max_steps = 8
    resumed = make_trainer(cfg)
    assert resumed.step == 6
    assert torch.equal(resumed.model.init_conv.weight, trainer.model.init_conv.weight)
    resumed.fit()
    assert resumed.step == 8


def test_training_reduces_loss_on_a_fixed_batch(cfg):
    trainer = make_trainer(cfg)
    torch.manual_seed(0)
    x_0 = torch.randn(4, 3, 16, 16)
    losses = [trainer._train_step(x_0)[0].item() for _ in range(60)]
    assert np.mean(losses[-10:]) < np.mean(losses[:10])


def test_checkpoint_rebuilds_model_for_inference(cfg):
    trainer = make_trainer(cfg)
    trainer.fit()
    p = load_pretrained(trainer.output_dir / "checkpoints" / "final.pt", torch.device("cpu"))
    assert p.step == 6
    images = next(generate(p.model, p.diffusion, p.config, num_images=2, batch_size=2))
    assert images.shape == (2, 3, 16, 16)
    assert images.min() >= 0 and images.max() <= 1
