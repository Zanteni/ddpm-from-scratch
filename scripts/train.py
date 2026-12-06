"""
Train a DDPM.

    python scripts/train.py --config configs/celeba64.yaml
    torchrun --nproc_per_node=2 scripts/train.py --config configs/celeba64.yaml

Any config value can be overridden from the command line:

    python scripts/train.py --config configs/celeba64.yaml training.batch_size=32 wandb.mode=offline
"""

import argparse

import torch

from ddpm.config import Config
from ddpm.datasets import build_dataloader
from ddpm.diffusion import build_diffusion
from ddpm.distributed import cleanup_distributed, init_distributed
from ddpm.models import build_model
from ddpm.training import Trainer
from ddpm.utils import set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="path to an experiment YAML in configs/")
    parser.add_argument("overrides", nargs="*", help="dotted overrides, e.g. training.lr=1e-4")
    args = parser.parse_args()

    cfg = Config.load(args.config, args.overrides)
    ctx = init_distributed()
    set_seed(cfg.training.seed + ctx.rank)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    try:
        trainer = Trainer(
            cfg,
            model=build_model(cfg.model, cfg.data),
            diffusion=build_diffusion(cfg.diffusion),
            dataloader=build_dataloader(cfg.data, cfg.training.batch_size, ctx),
            ctx=ctx,
        )
        trainer.fit()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
