"""
Checkpoint I/O. A checkpoint is a plain dict (see Trainer.state_dict) that
also embeds the run's config, so sampling and evaluation can rebuild the
exact model from the file alone.
"""

import os
from pathlib import Path

import torch


def save_checkpoint(state: dict, path) -> None:
    """Writes to a temp file then renames, so an interrupted save (e.g. a
    Kaggle session timing out) never leaves a corrupt checkpoint behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device="cpu") -> dict:
    return torch.load(path, map_location=device, weights_only=False)
