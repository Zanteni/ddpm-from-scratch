from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ImageDirectory(Dataset):
    """
    Every image found (recursively) under `root`, without labels.

    DDPM is unconditional, so unlike torchvision's ImageFolder this needs no
    root/<class>/ layout: a flat folder such as CelebA's img_align_celeba/
    works as-is.
    """

    def __init__(self, root, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.paths = sorted(p for p in self.root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.paths:
            raise FileNotFoundError(f"No images found under '{self.root}'. See the README for "
                                    "how to download the dataset.")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as image:
            image = image.convert("RGB")
        return self.transform(image) if self.transform else image


class WithoutLabels(Dataset):
    """Drops the label from an (image, label) dataset such as torchvision's CIFAR10."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx][0]
