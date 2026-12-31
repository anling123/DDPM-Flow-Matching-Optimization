"""Fashion-MNIST data loader with optional full-VRAM caching for RTX 5090 speed."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import torch
from torchvision import datasets, transforms


class FashionMNISTDataModule:
    """Load Fashion-MNIST scaled to [-1, 1] with strict train/test separation.

    Because the entire 60,000-image 28x28 dataset is only ~180 MB in float32,
    caching the tensors directly in GPU VRAM eliminates CPU DataLoader bottlenecks
    and provides 3-5x faster training on high-throughput GPUs like the RTX 5090.
    """

    def __init__(
        self,
        data_dir: Union[str, Path] = "./data",
        device: torch.device = torch.device("cpu"),
        gpu_cache: bool = True,
        download: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.device = device
        self.gpu_cache = gpu_cache and device.type == "cuda"

        tfm = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),  # [0, 1] -> [-1, 1]
            ]
        )
        train_ds = datasets.FashionMNIST(
            root=str(self.data_dir), train=True, download=download, transform=tfm
        )
        test_ds = datasets.FashionMNIST(
            root=str(self.data_dir), train=False, download=download, transform=tfm
        )

        # Convert uint8 (N, 28, 28) -> float32 (N, 1, 28, 28) in [-1, 1]
        self.train_images = (train_ds.data.float().unsqueeze(1) / 127.5) - 1.0
        self.train_labels = train_ds.targets.long()
        self.test_images = (test_ds.data.float().unsqueeze(1) / 127.5) - 1.0
        self.test_labels = test_ds.targets.long()

        if self.gpu_cache:
            self.train_images = self.train_images.to(device, non_blocking=True)
            self.train_labels = self.train_labels.to(device, non_blocking=True)
            self.test_images = self.test_images.to(device, non_blocking=True)
            self.test_labels = self.test_labels.to(device, non_blocking=True)

    @property
    def num_train(self) -> int:
        return int(self.train_images.shape[0])

    @property
    def num_test(self) -> int:
        return int(self.test_images.shape[0])

    def iter_train_batches(
        self,
        batch_size: int,
        generator: torch.Generator,
        drop_last: bool = True,
    ):
        """Yield shuffled (images, labels) mini-batches on target device."""
        perm = torch.randperm(self.num_train, generator=generator)
        if self.gpu_cache:
            perm = perm.to(self.device)
        limit = (self.num_train // batch_size) * batch_size if drop_last else self.num_train
        for start in range(0, limit, batch_size):
            idx = perm[start : start + batch_size]
            imgs = self.train_images[idx]
            lbls = self.train_labels[idx]
            if not self.gpu_cache:
                imgs = imgs.to(self.device, non_blocking=True)
                lbls = lbls.to(self.device, non_blocking=True)
            yield imgs, lbls

    def get_test_tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (test_images, test_labels) on CPU or cached device."""
        return self.test_images, self.test_labels
