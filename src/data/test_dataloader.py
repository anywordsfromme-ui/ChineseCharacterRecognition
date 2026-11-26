
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.gnt_dataset import GNTDataset


ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "datasets" / "processed"


def main():
    dataset = GNTDataset(
        PROCESSED_DIR / "train_index.npz",
        image_size=64,
        content_size=56,
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"Dataset size: {len(dataset):,}")
    print(f"Number of classes: {len(dataset.classes)}")

    images, labels = next(iter(loader))

    print("\nBatch test")
    print(f"Images shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Image dtype: {images.dtype}")
    print(f"Label dtype: {labels.dtype}")
    print(f"Pixel range: {images.min().item():.4f} - {images.max().item():.4f}")
    print(f"Label range: {labels.min().item()} - {labels.max().item()}")

    assert images.shape == (32, 1, 64, 64)
    assert labels.shape == (32,)
    assert images.min() >= 0
    assert images.max() <= 1

    print("\nDataLoader test passed.")


if __name__ == "__main__":
    main()
