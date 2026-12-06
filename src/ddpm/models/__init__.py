from ddpm.config import DataConfig, ModelConfig
from ddpm.models.unet import UNet
from ddpm.nn import BACKENDS


def build_model(model_cfg: ModelConfig, data_cfg: DataConfig) -> UNet:
    return UNet(
        in_channels=data_cfg.channels,
        image_size=data_cfg.image_size,
        base_channels=model_cfg.base_channels,
        channel_mults=model_cfg.channel_mults,
        time_emb_dim=model_cfg.time_emb_dim,
        num_layers=model_cfg.num_layers,
        num_groups=model_cfg.num_groups,
        num_heads=model_cfg.num_heads,
        attn_resolutions=model_cfg.attn_resolutions,
        dropout=model_cfg.dropout,
        backend=BACKENDS.get(model_cfg.backend),
    )


__all__ = ["UNet", "build_model"]
