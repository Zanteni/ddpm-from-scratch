import torch
import torch.nn as nn

from ddpm.training import EMA


def test_ema_tracks_weights_and_is_frozen():
    model = nn.Linear(4, 4)
    ema = EMA(model, decay=0.9)
    assert not any(p.requires_grad for p in ema.model.parameters())

    with torch.no_grad():
        model.weight.fill_(1.0)
        ema.model.weight.fill_(0.0)
    for step in range(1000):
        ema.update(model, step)
    assert torch.allclose(ema.model.weight, model.weight, atol=1e-4)


def test_ema_lags_behind_after_one_update():
    model = nn.Linear(4, 4)
    ema = EMA(model, decay=0.999)
    with torch.no_grad():
        model.weight.add_(1.0)
    ema.update(model, step=10_000)
    assert not torch.allclose(ema.model.weight, model.weight)
