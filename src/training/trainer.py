import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.training.config import (
    TrainingConfig,
    CHECKPOINT_DIR,
    LOG_DIR,
)


class Trainer:
    def __init__(
        self,
        model,
        config: TrainingConfig,
        model_name: str,
        device=None,
    ):
        self.model = model
        self.config = config
        self.model_name = model_name.lower()

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.epochs,
        )

        self.use_amp = config.use_amp and self.device.type == "cuda"

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp,
        )

        self.best_accuracy = float("-inf")
        self.epochs_without_improvement = 0
        self.history = []
        self.start_epoch = 0

        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        LOG_DIR.mkdir(parents=True, exist_ok=True)

        self.best_checkpoint = (
            CHECKPOINT_DIR / f"{self.model_name}_best.pth"
        )

        self.last_checkpoint = (
            CHECKPOINT_DIR / f"{self.model_name}_last.pth"
        )

        self.history_path = (
            LOG_DIR / f"{self.model_name}_history.json"
        )

        print(f"Model: {self.model_name}")
        print(f"Device: {self.device}")
        print(f"Mixed precision: {self.use_amp}")
        print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    def _train_epoch(self, train_loader):
        self.model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        progress = tqdm(
            train_loader,
            desc="Training",
            leave=False,
        )

        for batch_idx, (images, labels) in enumerate(progress):
            images = images.to(
                self.device,
                non_blocking=True,
            )
            labels = labels.to(
                self.device,
                non_blocking=True,
            )

            self.optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.use_amp,
            ):
                outputs = self.model(images)

                if outputs.shape[1] != self.config.num_classes:
                    raise ValueError(
                        f"Model outputs {outputs.shape[1]} classes, "
                        f"expected {self.config.num_classes}"
                    )

                loss = self.criterion(outputs, labels)

            self.scaler.scale(loss).backward()

            if self.config.gradient_clip is not None:
                self.scaler.unscale_(self.optimizer)

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip,
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += batch_size

            if (batch_idx + 1) % self.config.log_interval == 0:
                progress.set_postfix(
                    loss=f"{total_loss / total:.4f}",
                    accuracy=f"{100 * correct / total:.2f}%",
                )

        return {
            "loss": total_loss / total,
            "accuracy": correct / total,
        }

    @torch.no_grad()
    def _validate_epoch(self, val_loader):
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        progress = tqdm(
            val_loader,
            desc="Validation",
            leave=False,
        )

        for images, labels in progress:
            images = images.to(
                self.device,
                non_blocking=True,
            )
            labels = labels.to(
                self.device,
                non_blocking=True,
            )

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.use_amp,
            ):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += batch_size

        return {
            "loss": total_loss / total,
            "accuracy": correct / total,
        }

    def _save_checkpoint(self, path, epoch):
        checkpoint = {
            "epoch": epoch,
            "model_name": self.model_name,

            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),

            "best_accuracy": self.best_accuracy,
            "epochs_without_improvement": self.epochs_without_improvement,

            "config": asdict(self.config),
            "history": self.history,

            # Состояния генераторов случайных чисел
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
        }

        torch.save(checkpoint, path)

    def load_checkpoint(self, path):
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        required_keys = {
            "epoch",
            "model_name",
            "model_state_dict",
            "optimizer_state_dict",
            "scheduler_state_dict",
            "best_accuracy",
            "python_rng_state",
            "numpy_rng_state",
            "torch_rng_state",
        }

        missing_keys = required_keys - checkpoint.keys()

        if missing_keys:
            raise ValueError(
                f"Checkpoint has an outdated format. "
                f"Missing keys: {sorted(missing_keys)}. "
                "Start a new training run to create a compatible checkpoint."
            )

        if checkpoint["model_name"] != self.model_name:
            raise ValueError(
                f"Checkpoint model is {checkpoint['model_name']}, "
                f"but current model is {self.model_name}"
            )

        saved_config = checkpoint.get("config", {})

        if saved_config.get("num_classes") != self.config.num_classes:
            raise ValueError("Checkpoint num_classes does not match config")

        if saved_config.get("image_size") != self.config.image_size:
            raise ValueError("Checkpoint image_size does not match config")

        if saved_config.get("learning_rate") != self.config.learning_rate:
            print(
                "Warning: learning_rate from checkpoint will be restored. "
                "The --learning-rate argument is ignored when resuming."
            )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        # Сохраняем исходное состояние scheduler,
        # но обновляем общую длительность обучения.
        self.scheduler.T_max = self.config.epochs

        # Пересчитываем LR, если общее количество эпох изменилось.
        if self.scheduler.last_epoch < self.scheduler.T_max:
            new_lrs = self.scheduler._get_closed_form_lr()

            for param_group, lr in zip(
                self.optimizer.param_groups,
                new_lrs,
            ):
                param_group["lr"] = lr

            self.scheduler._last_lr = new_lrs

        if checkpoint.get("scaler_state_dict"):
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        self.start_epoch = checkpoint["epoch"]
        self.best_accuracy = checkpoint["best_accuracy"]

        self.epochs_without_improvement = checkpoint.get(
            "epochs_without_improvement", 0
        )

        self.history = checkpoint.get("history", [])

        random.setstate(checkpoint["python_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])

        cuda_rng_state = checkpoint.get("cuda_rng_state")

        if cuda_rng_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_rng_state)

        print(f"\nCheckpoint loaded: {path}")
        print(f"Completed epochs: {self.start_epoch}")
        print(f"Next epoch: {self.start_epoch + 1}")
        print(f"Best validation accuracy: {self.best_accuracy * 100:.2f}%")
        print(
            "Early stopping counter: "
            f"{self.epochs_without_improvement}/"
            f"{self.config.early_stopping_patience}"
        )

    def _save_history(self):
        with open(self.history_path, "w", encoding="utf-8") as file:
            json.dump(
                self.history,
                file,
                ensure_ascii=False,
                indent=4,
            )

    def fit(self, train_loader, val_loader):
        print("\nStarting training")
        print("=" * 60)
        if self.epochs_without_improvement >= self.config.early_stopping_patience:
            print("\nEarly stopping condition was already reached.")
            print("Training will not be resumed.")
            return self.history

        if self.start_epoch >= self.config.epochs:
            print("\nConfigured number of epochs already completed.")
            return self.history
        # self.epochs_without_improvement = 0

        for epoch in range(
            self.start_epoch + 1,
            self.config.epochs + 1,
        ):
            start_time = time.perf_counter()

            print(f"\nEpoch {epoch}/{self.config.epochs}")

            train_metrics = self._train_epoch(train_loader)
            val_metrics = self._validate_epoch(val_loader)

            self.scheduler.step()

            epoch_time = time.perf_counter() - start_time

            current_lr = self.optimizer.param_groups[0]["lr"]

            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "learning_rate": current_lr,
                "epoch_time": epoch_time,
            }

            self.history.append(record)

            print(
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Train Acc: {train_metrics['accuracy'] * 100:.2f}%"
            )

            print(
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics['accuracy'] * 100:.2f}%"
            )

            print(
                f"LR: {current_lr:.6f} | "
                f"Time: {epoch_time:.1f}s"
            )

            if val_metrics["accuracy"] > self.best_accuracy:
                self.best_accuracy = val_metrics["accuracy"]
                self.epochs_without_improvement = 0

                self._save_checkpoint(
                    self.best_checkpoint,
                    epoch,
                )

                print("Best model saved.")
            else:
                self.epochs_without_improvement += 1

            self._save_checkpoint(
                self.last_checkpoint,
                epoch,
            )

            self._save_history()

            if (
                self.epochs_without_improvement
                >= self.config.early_stopping_patience
            ):
                print("\nEarly stopping triggered.")
                break

        print("\nTraining completed.")
        print(f"Best validation accuracy: {self.best_accuracy * 100:.2f}%")
        print(f"Best checkpoint: {self.best_checkpoint}")
        print(f"History: {self.history_path}")

        return self.history
