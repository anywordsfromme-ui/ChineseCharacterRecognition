
import argparse
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.pahcc import PaHCCDataset, stratified_split
from src.models.resnet import ResNetModel
from src.training.config import TrainingConfig
from src.training.trainer import Trainer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_dataloaders(config):
    dataset = PaHCCDataset(
        domains=("d0", "d1", "d2"),
        image_size=config.image_size,
    )

    config.num_classes = len(dataset.classes)

    train_dataset, val_dataset = stratified_split(
        dataset,
        val_fraction=0.1,
        seed=config.seed,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    pin_memory = config.pin_memory and device.type == "cuda"

    loader_options = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": config.num_workers > 0,
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_options,
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_options,
    )

    print("\nDataset summary")
    print(f"Train samples: {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")
    print(f"Classes: {config.num_classes}")
    print(f"Device: {device}")
    print(f"Pin memory: {pin_memory}")

    return train_loader, val_loader, device


def main():
    parser = argparse.ArgumentParser(
        description="Train ResNet18 on PaHCC"
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)

    args = parser.parse_args()

    config = TrainingConfig(
        image_size=64,
        num_classes=1000,
        batch_size=args.batch_size,
        epochs=args.epochs,
        num_workers=args.workers,
        learning_rate=args.learning_rate,
    )

    set_seed(config.seed)

    train_loader, val_loader, device = create_dataloaders(config)

    model = ResNetModel(
        num_classes=config.num_classes
    )

    trainer = Trainer(
        model=model,
        config=config,
        model_name="pahcc_resnet",
        device=device,
    )

    trainer.fit(train_loader, val_loader)


if __name__ == "__main__":
    main()
