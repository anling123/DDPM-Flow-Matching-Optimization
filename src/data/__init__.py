from .fashion_mnist import FashionMNISTDataModule
from .toy2d import TOY2D_DATASETS, get_toy2d_splits, sample_toy2d

__all__ = [
    "FashionMNISTDataModule",
    "TOY2D_DATASETS",
    "get_toy2d_splits",
    "sample_toy2d",
]
