import numpy as np
import pytest
import torch
from PIL import Image

from ddpm.datasets import DATASETS, ImageDirectory, WithoutLabels, build_dataloader
from ddpm.config import DataConfig
from ddpm.distributed import DistributedContext


@pytest.fixture
def image_root(tmp_path):
    # Mix of a flat layout and a nested folder: both must be found.
    (tmp_path / "nested").mkdir()
    for i, folder in enumerate([tmp_path, tmp_path, tmp_path / "nested"]):
        pixels = np.random.randint(0, 256, (218, 178, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(folder / f"{i}.jpg")
    (tmp_path / "list_attr.csv").write_text("not an image")
    return tmp_path


@pytest.mark.parametrize("name", ["celeba", "image_folder"])
def test_builders_produce_square_images_in_model_range(image_root, name):
    dataset = DATASETS.build(name, str(image_root), 64)
    assert len(dataset) == 3
    x = dataset[0]
    assert x.shape == (3, 64, 64)
    assert x.min() >= -1 and x.max() <= 1 and x.min() < 0


def test_dataloader_batches(image_root):
    ctx = DistributedContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"))
    cfg = DataConfig(name="image_folder", root=str(image_root), image_size=16, num_workers=0)
    batch = next(iter(build_dataloader(cfg, batch_size=2, ctx=ctx)))
    assert batch.shape == (2, 3, 16, 16)


def test_empty_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ImageDirectory(tmp_path)


def test_without_labels_drops_label():
    wrapped = WithoutLabels([(torch.zeros(3), 7)])
    assert torch.equal(wrapped[0], torch.zeros(3))


@pytest.mark.slow
def test_cifar10_downloads_and_loads(tmp_path):
    x = DATASETS.build("cifar10", str(tmp_path), 32)[0]
    assert x.shape == (3, 32, 32)
