import torch.nn as nn
import torch.nn.functional as F

from ddpm.models.embeddings.sinusoidal_time_embedding import SinusoidalTimeEmbedding
from ddpm.nn import Backend, ScratchBackend


class TimestepMLP(nn.Module):
    """
    Projects the fixed sinusoidal timestep embedding through a small
    learnable MLP (Linear -> SiLU -> Linear). The sinusoidal embedding
    alone is fixed and non-learnable; this MLP lets the network learn
    how to actually use timestep information downstream, and produces
    the final `t_emb` vector shared across every ResidualBlock in the UNet.
    """

    def __init__(self, embedding_dim, hidden_dim, out_dim, backend: type[Backend] = ScratchBackend):
        super().__init__()
        self.sinusoidal = SinusoidalTimeEmbedding(dim=embedding_dim)
        self.linear1 = backend.Linear(embedding_dim, hidden_dim)
        self.linear2 = backend.Linear(hidden_dim, out_dim)

    def forward(self, t):
        return self.linear2(F.silu(self.linear1(self.sinusoidal(t))))
