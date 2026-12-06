import torch

from ddpm.training import load_checkpoint, save_checkpoint


def test_round_trip_and_no_temp_file_left(tmp_path):
    state = {"step": 5, "weights": torch.randn(3, 3)}
    path = tmp_path / "sub" / "ckpt.pt"
    save_checkpoint(state, path)

    loaded = load_checkpoint(path)
    assert loaded["step"] == 5
    assert torch.equal(loaded["weights"], state["weights"])
    assert list(path.parent.iterdir()) == [path]
