import pytest

from ddpm.config import Config


def write(tmp_path, text):
    path = tmp_path / "cfg.yaml"
    path.write_text(text)
    return path


def test_shipped_configs_load():
    for name in ["celeba64", "cifar10", "smoke"]:
        Config.load(f"configs/{name}.yaml")


def test_overrides_are_typed(tmp_path):
    cfg = Config.load(write(tmp_path, "training:\n  lr: 2.0e-4\n"),
                      ["training.lr=1e-4", "training.batch_size=8", "model.channel_mults=[1,2]",
                       "wandb.mode=disabled", "training.compile=true"])
    assert cfg.training.lr == 1e-4 and isinstance(cfg.training.lr, float)
    assert cfg.training.batch_size == 8
    assert cfg.model.channel_mults == (1, 2)
    assert cfg.wandb.mode == "disabled"
    assert cfg.training.compile is True


def test_unknown_keys_fail_loudly(tmp_path):
    with pytest.raises(TypeError):
        Config.load(write(tmp_path, "training:\n  learning_rate: 1.0e-4\n"))
    with pytest.raises(ValueError):
        Config.load(write(tmp_path, "optimizer: {}\n"))


def test_round_trip_through_dict():
    cfg = Config.load("configs/celeba64.yaml")
    assert Config.from_dict(cfg.to_dict()) == cfg
