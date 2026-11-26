
import argparse
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from src.data.gnt_dataset import GNTDataset
from src.models.cnn import CNN
from src.models.resnet import ResNetModel

from src.training.config import (
    TrainingConfig,
    TRAIN_INDEX,
    validate_config,
)

from src.training.trainer import Trainer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_dataloaders(config):
    dataset = GNTDataset(
        index_path=TRAIN_INDEX,
        image_size=config.image_size,
    )

    num_classes = len(dataset.classes)

    if num_classes != config.num_classes:
        raise ValueError(
            f"Dataset has {num_classes} classes, "
            f"but config expects {config.num_classes}"
        )

    val_size = int(len(dataset) * 0.1)
    train_size = len(dataset) - val_size

    generator = torch.Generator().manual_seed(config.seed)

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=generator,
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

    print(f"Train samples: {train_size:,}")
    print(f"Validation samples: {val_size:,}")
    print(f"Classes: {num_classes}")
    print(f"Device: {device}")
    print(f"Pin memory: {pin_memory}")

    return train_loader, val_loader, device


def main():
    parser = argparse.ArgumentParser(
        description="Train Chinese character recognition model"
    )

    parser.add_argument(
        "--model",
        choices=["cnn", "resnet"],
        default="cnn",
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--learning-rate", type=float)

    parser.add_argument(
        "--resume",
        nargs="?",
        const="",
        default=None,
        metavar="CHECKPOINT",
        help="Resume from checkpoint; defaults to checkpoints/<model>_last.pth",
    )

    args = parser.parse_args()

    config = TrainingConfig()

    if args.epochs is not None:
        config.epochs = args.epochs

    if args.batch_size is not None:
        config.batch_size = args.batch_size

    if args.workers is not None:
        config.num_workers = args.workers

    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate

    validate_config(config)
    set_seed(config.seed)

    train_loader, val_loader, device = create_dataloaders(config)

    if args.model == "cnn":
        model = CNN(num_classes=config.num_classes)
    else:
        model = ResNetModel(num_classes=config.num_classes)

    trainer = Trainer(
        model=model,
        config=config,
        model_name=args.model,
        device=device,
    )

    if args.resume is not None:
        checkpoint_path = (
            args.resume
            if args.resume
            else trainer.last_checkpoint
        )
        trainer.load_checkpoint(checkpoint_path)

    trainer.fit(train_loader, val_loader)


if __name__ == "__main__":
    main()
