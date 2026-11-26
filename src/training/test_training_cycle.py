from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.data.gnt_dataset import GNTDataset
from src.models.cnn import CNN
from src.training.config import (
    TrainingConfig,
    CHECKPOINT_DIR,
    LOG_DIR,
    TRAIN_INDEX,
)
from src.training.trainer import Trainer


def main():
    config = TrainingConfig(
        batch_size=16,
        epochs=2,
        num_workers=0,
        pin_memory=False,
        early_stopping_patience=2,
        log_interval=2,
    )

    # Загружаем датасет
    dataset = GNTDataset(
        index_path=TRAIN_INDEX,
        image_size=config.image_size,
    )

    assert len(dataset.classes) == config.num_classes

    # Маленькие подмножества для тестирования
    train_dataset = Subset(dataset, range(128))
    val_dataset = Subset(dataset, range(128, 192))

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )

    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    # Создаём модель
    model = CNN(num_classes=config.num_classes)

    # Отдельное имя, чтобы не затронуть основные checkpoints
    trainer = Trainer(
        model=model,
        config=config,
        model_name="cnn_smoke_test",
        device=torch.device("cpu"),
    )

    # Полный цикл обучения
    print("\nStarting training cycle...")
    trainer.fit(train_loader, val_loader)

    print("\nTraining finished.")

    # Проверяем сохранённые файлы
    checkpoint_files = list(
        CHECKPOINT_DIR.rglob("*cnn_smoke_test*")
    )

    log_files = list(
        LOG_DIR.rglob("*cnn_smoke_test*")
    )

    print("\nCheckpoint files:")
    for path in checkpoint_files:
        print(path)

    print("\nLog files:")
    for path in log_files:
        print(path)

    assert checkpoint_files, "Checkpoint files were not created!"

    # Проверяем загрузку checkpoint
    checkpoint_path = next(
        path for path in checkpoint_files
        if "best" in path.name
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    assert "model_state_dict" in checkpoint
    assert "epoch" in checkpoint

    # Загружаем веса в новую модель
    restored_model = CNN(num_classes=config.num_classes)
    restored_model.load_state_dict(checkpoint["model_state_dict"])
    restored_model.eval()

    # Проверяем восстановленную модель
    sample = torch.randn(2, 1, 64, 64)

    with torch.no_grad():
        output = restored_model(sample)

    assert output.shape == (2, config.num_classes)
    assert torch.isfinite(output).all()

    print("\nCheckpoint loading: OK")
    print("Restored model inference: OK")
    print("\nAll training cycle tests passed.")


if __name__ == "__main__":
    main()