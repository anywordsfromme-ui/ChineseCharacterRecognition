import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.config import TrainingConfig
from src.training.trainer import Trainer


def create_config(epochs):
    return TrainingConfig(
        num_classes=3,
        image_size=64,
        batch_size=4,
        epochs=epochs,
        num_workers=0,
        learning_rate=0.001,
        use_amp=False,
        pin_memory=False,
        early_stopping_patience=2,
        log_interval=100,
    )


def create_model():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(64 * 64, 3),
    )


def numpy_rng_equal(a, b):
    return (
        a[0] == b[0]
        and np.array_equal(a[1], b[1])
        and a[2:] == b[2:]
    )


def main():
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    images = torch.randn(12, 1, 64, 64)
    labels = torch.randint(0, 3, (12,))

    dataset = TensorDataset(images, labels)

    train_loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
    )

    val_loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir = Path(temp_dir)

        # 1. Первое обучение: одна эпоха
        print("\nTEST 1: Initial training")

        trainer1 = Trainer(
            create_model(),
            create_config(epochs=1),
            "resume_test",
            device=torch.device("cpu"),
        )

        trainer1.fit(train_loader, val_loader)

        checkpoint_path = temp_dir / "resume_checkpoint.pth"
        trainer1._save_checkpoint(
            checkpoint_path,
            epoch=1,
        )

        assert checkpoint_path.exists()
        assert len(trainer1.history) == 1

        print("PASS: Checkpoint saved")

        # 2. Восстановление и продолжение обучения
        print("\nTEST 2: Resume training")

        trainer2 = Trainer(
            create_model(),
            create_config(epochs=2),
            "resume_test",
            device=torch.device("cpu"),
        )

        trainer2.load_checkpoint(checkpoint_path)

        assert trainer2.start_epoch == 1
        assert len(trainer2.history) == 1

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        assert random.getstate() == checkpoint["python_rng_state"]
        assert numpy_rng_equal(
            np.random.get_state(),
            checkpoint["numpy_rng_state"],
        )
        assert torch.equal(
            torch.get_rng_state(),
            checkpoint["torch_rng_state"],
        )

        assert trainer2.optimizer.state_dict()["state"]
        assert trainer2.scheduler.state_dict()["last_epoch"] == (
            checkpoint["scheduler_state_dict"]["last_epoch"]
        )

        print("PASS: Model and optimizer restored")
        print("PASS: Scheduler restored")
        print("PASS: RNG states restored")

        trainer2.fit(train_loader, val_loader)

        assert len(trainer2.history) == 2
        assert trainer2.history[-1]["epoch"] == 2

        print("PASS: Training continued from epoch 2")

        # 3. Проверка Early Stopping после восстановления
        print("\nTEST 3: Early stopping after resume")

        trainer2.epochs_without_improvement = (
            trainer2.config.early_stopping_patience
        )

        early_checkpoint = temp_dir / "early_stop_checkpoint.pth"

        trainer2._save_checkpoint(
            early_checkpoint,
            epoch=2,
        )

        trainer3 = Trainer(
            create_model(),
            create_config(epochs=4),
            "resume_test",
            device=torch.device("cpu"),
        )

        trainer3.load_checkpoint(early_checkpoint)

        history_before = len(trainer3.history)

        trainer3.fit(train_loader, val_loader)

        assert len(trainer3.history) == history_before
        assert trainer3.start_epoch == 2
        assert (
            trainer3.epochs_without_improvement
            >= trainer3.config.early_stopping_patience
        )

        print("PASS: Early stopping preserved after resume")
        print("PASS: No extra epoch was started")

        print("\n" + "=" * 50)
        print("ALL RESUME TESTS PASSED")
        print("=" * 50)

    # Удаляем тестовые файлы из основной папки проекта
    for path in (
        trainer1.best_checkpoint,
        trainer1.last_checkpoint,
        trainer1.history_path,
    ):
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
