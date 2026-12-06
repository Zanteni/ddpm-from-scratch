"""
Datasets, registered by name. Every builder has the same signature,
(root, image_size) -> Dataset yielding image tensors in [-1, 1], so the
config's `data.name` is the only thing that changes between datasets.
"""

import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from ddpm.config import DataConfig
from ddpm.datasets.image_directory import ImageDirectory, WithoutLabels
from ddpm.datasets.transforms import normalize_to_neg_one_to_one, unnormalize_to_zero_to_one
from ddpm.distributed import DistributedContext
from ddpm.registry import Registry

DATASETS: Registry = Registry("dataset")


def _to_model_range():
    return [T.ToTensor(), normalize_to_neg_one_to_one]


@DATASETS.register("celeba")
def celeba(root: str, image_size: int) -> Dataset:
    """
    CelebA aligned faces (178x218). The 140px center crop keeps the face and
    drops most of the background, as in the DDPM / DDIM CelebA setups.
    Kaggle: jessicali9530/celeba-dataset -> img_align_celeba/img_align_celeba
    """
    return ImageDirectory(root, T.Compose([
        T.CenterCrop(140),
        T.Resize(image_size, antialias=True),
        T.RandomHorizontalFlip(),
        *_to_model_range(),
    ]))


@DATASETS.register("cifar10")
def cifar10(root: str, image_size: int) -> Dataset:
    dataset = torchvision.datasets.CIFAR10(root, train=True, download=True, transform=T.Compose([
        T.Resize(image_size, antialias=True),
        T.RandomHorizontalFlip(),
        *_to_model_range(),
    ]))
    return WithoutLabels(dataset)


@DATASETS.register("image_folder")
def image_folder(root: str, image_size: int) -> Dataset:
    """Any folder of images, resized and center-cropped to a square."""
    return ImageDirectory(root, T.Compose([
        T.Resize(image_size, antialias=True),
        T.CenterCrop(image_size),
        T.RandomHorizontalFlip(),
        *_to_model_range(),
    ]))


def build_dataloader(cfg: DataConfig, batch_size: int, ctx: DistributedContext) -> DataLoader:
    dataset = DATASETS.build(cfg.name, cfg.root, cfg.image_size)
    sampler = DistributedSampler(dataset, ctx.world_size, ctx.rank, shuffle=True) if ctx.is_distributed else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=ctx.device.type == "cuda",
        persistent_workers=cfg.num_workers > 0,
        drop_last=True,
    )


__all__ = [
    "DATASETS", "ImageDirectory", "WithoutLabels", "build_dataloader",
    "normalize_to_neg_one_to_one", "unnormalize_to_zero_to_one",
]
