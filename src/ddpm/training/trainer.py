"""
DDPM training loop (Algorithm 1, Ho et al., 2020), step-based.

Each step samples a random timestep per image, computes the simplified
noise-prediction loss and updates the model. Around that core the trainer
handles what a real run needs: mixed precision, multi-GPU (DDP), gradient
clipping, EMA weights, periodic sample grids, checkpoints, resuming, and
logging everything to Weights & Biases.

Only rank 0 logs, samples and saves; every rank trains.
"""

import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
import wandb
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm

from ddpm.config import Config
from ddpm.datasets import unnormalize_to_zero_to_one
from ddpm.diffusion import GaussianDiffusion
from ddpm.distributed import DistributedContext
from ddpm.training.checkpoint import load_checkpoint, save_checkpoint
from ddpm.training.ema import EMA

AMP_DTYPES = {"no": None, "fp16": torch.float16, "bf16": torch.bfloat16}


class Trainer:
    def __init__(self, cfg: Config, model: nn.Module, diffusion: GaussianDiffusion,
                 dataloader: DataLoader, ctx: DistributedContext):
        self.cfg = cfg
        self.tcfg = cfg.training
        self.ctx = ctx
        self.dataloader = dataloader
        self.output_dir = Path(self.tcfg.output_dir)
        self.step = 0
        self.wandb_run_id = None

        self.model = model.to(ctx.device)
        self.diffusion = diffusion.to(ctx.device)
        self.ema = EMA(self.model, self.tcfg.ema_decay)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.tcfg.lr,
                                           weight_decay=self.tcfg.weight_decay)
        # Linear warmup, then constant learning rate (as in the DDPM paper).
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: min(1.0, (step + 1) / max(1, self.tcfg.warmup_steps)))

        amp_dtype = AMP_DTYPES[self.tcfg.mixed_precision]
        self.amp_dtype = amp_dtype
        self.use_amp = amp_dtype is not None and ctx.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(ctx.device.type, enabled=self.use_amp and amp_dtype == torch.float16)

        if self.tcfg.resume:
            self._load(self.tcfg.resume)

        # Wrappers for the forward/backward pass only; self.model stays the
        # plain module used for EMA, sampling and checkpoints.
        self.train_model = self.model
        if self.tcfg.compile:
            self.train_model = torch.compile(self.train_model)
        if ctx.is_distributed:
            self.train_model = DistributedDataParallel(self.train_model, device_ids=_device_ids(ctx))

    # ------------------------------------------------------------------
    def fit(self) -> None:
        self._init_wandb()
        progress = tqdm(total=self.tcfg.max_steps, initial=self.step, disable=not self.ctx.is_main,
                        dynamic_ncols=True)
        window_loss = torch.zeros((), device=self.ctx.device)
        window_steps, window_start = 0, time.perf_counter()

        for x_0 in self._batches():
            loss, grad_norm = self._train_step(x_0)
            self.step += 1
            window_loss += loss.detach()
            window_steps += 1
            progress.update()

            if self.step % self.tcfg.log_every == 0:
                elapsed = time.perf_counter() - window_start
                avg_loss = (window_loss / window_steps).item()
                self._log({
                    "train/loss": avg_loss,
                    "train/grad_norm": grad_norm.item(),
                    "train/lr": self.lr_scheduler.get_last_lr()[0],
                    "train/images_per_sec": window_steps * x_0.shape[0] * self.ctx.world_size / elapsed,
                    "train/epoch": self.step / len(self.dataloader),
                })
                progress.set_postfix(loss=f"{avg_loss:.4f}")
                window_loss.zero_()
                window_steps, window_start = 0, time.perf_counter()

            if self.step % self.tcfg.sample_every == 0:
                self._log_samples()
            if self.step % self.tcfg.checkpoint_every == 0:
                self._save(self.output_dir / "checkpoints" / "latest.pt")
            if self.step >= self.tcfg.max_steps:
                break

        progress.close()
        self._finish()

    # ------------------------------------------------------------------
    def _train_step(self, x_0):
        x_0 = x_0.to(self.ctx.device, non_blocking=True)
        with torch.autocast(self.ctx.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            loss = self.diffusion.training_loss(self.train_model, x_0)

        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.lr_scheduler.step()
        self.ema.update(self.model, self.step)
        return loss, grad_norm

    def _batches(self):
        """Endless stream of batches; reshuffles (per rank) every epoch."""
        epoch = self.step // len(self.dataloader)
        while True:
            if self.ctx.is_distributed:
                self.dataloader.sampler.set_epoch(epoch)
            yield from self.dataloader
            epoch += 1

    @torch.no_grad()
    def sample(self, num_samples: int) -> torch.Tensor:
        """Samples from the EMA model, returned in [0, 1]."""
        d = self.cfg.data
        with torch.autocast(self.ctx.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            x = self.diffusion.sample(self.ema.model, (num_samples, d.channels, d.image_size, d.image_size))
        return unnormalize_to_zero_to_one(x.float()).clamp(0, 1)

    # ------------------------------------------------------------------
    # Side effects (rank 0 only)
    # ------------------------------------------------------------------
    def _init_wandb(self) -> None:
        w = self.cfg.wandb
        run = wandb.init(
            project=w.project, entity=w.entity, name=w.name, tags=w.tags,
            mode=w.mode if self.ctx.is_main else "disabled",
            config=self.cfg.to_dict(), dir=str(self.output_dir),
            id=self.wandb_run_id, resume="allow",
        )
        self.wandb_run_id = run.id
        if self.ctx.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            run.summary["model/parameters"] = sum(p.numel() for p in self.model.parameters())
            run.summary["data/train_images"] = len(self.dataloader.dataset)
            run.summary["train/global_batch_size"] = self.tcfg.batch_size * self.ctx.world_size

    def _log(self, metrics: dict) -> None:
        if self.ctx.is_main:
            wandb.log(metrics, step=self.step)

    def _log_samples(self) -> None:
        if not self.ctx.is_main:
            return
        images = self.sample(self.tcfg.num_samples)
        grid = torchvision.utils.make_grid(images, nrow=int(self.tcfg.num_samples ** 0.5))
        wandb.log({"samples": wandb.Image(grid, caption=f"step {self.step} (EMA)")}, step=self.step)

    def _finish(self) -> None:
        if self.ctx.is_main:
            final = self.output_dir / "checkpoints" / "final.pt"
            self._save(final)
            if self.cfg.wandb.log_model and self.cfg.wandb.mode != "disabled":
                artifact = wandb.Artifact(f"ddpm-{wandb.run.id}", type="model",
                                          metadata={"step": self.step})
                artifact.add_file(str(final))
                wandb.log_artifact(artifact, aliases=["latest", f"step_{self.step}"])
        wandb.finish()

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "step": self.step,
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "config": self.cfg.to_dict(),
            "wandb_run_id": self.wandb_run_id,
        }

    def _save(self, path: Path) -> None:
        if self.ctx.is_main:
            save_checkpoint(self.state_dict(), path)

    def _load(self, path: str) -> None:
        state = load_checkpoint(path, self.ctx.device)
        self.model.load_state_dict(state["model"])
        self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.step = state["step"]
        self.wandb_run_id = state.get("wandb_run_id")


def _device_ids(ctx: DistributedContext):
    return [ctx.local_rank] if ctx.device.type == "cuda" else None
