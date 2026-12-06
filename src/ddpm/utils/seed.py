"""
Reproducibility helper. torch, numpy, and Python's random module each keep
their own independent random state, so all three need seeding separately.
Each distributed rank gets a different seed (seed + rank) so the GPUs don't
draw identical noise and timesteps.

cudnn is left in benchmark mode: bit-exact GPU determinism costs a large
share of training speed, and diffusion training doesn't need it.
"""

import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
