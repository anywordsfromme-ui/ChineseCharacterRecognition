
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report

from src.data.gnt_dataset import GNTDataset
from src.models.cnn import CNN
from src.models.resnet import ResNetModel
from src.training.config import (
    TEST_INDEX,
    CHECKPOINT_DIR,
    PROJECT_ROOT,
)


RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"


def load_model(model_name, checkpoint_path, num_classes, device):
    if model_name == "cnn":
        model = CNN(num_classes=num_classes)
    else:
        model = ResNetModel(num_classes=num_classes)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint does not contain model_state_dict")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, checkpoint


def create_test_loader(batch_size, num_workers, limit=None):
    dataset = GNTDataset(
        index_path=TEST_INDEX,
        image_size=64,
    )

    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be greater than 0")

        limit = min(limit, len(dataset))
        dataset = torch.utils.data.Subset(dataset, range(limit))

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    return loader, dataset


def evaluate(model, loader, device, num_classes, class_names):
    y_true = []
    y_pred = []

    top5_correct = 0
    total = 0

    total_inference_time = 0.0

    # Confusion matrix: uint32 экономит RAM
    confusion = np.zeros(
        (num_classes, num_classes),
        dtype=np.uint32,
    )

    print("\nStarting evaluation...")

    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            outputs = model(images)

            if device.type == "cuda":
                torch.cuda.synchronize()

            total_inference_time += time.perf_counter() - start

            predictions = outputs.argmax(dim=1)
            top5 = outputs.topk(5, dim=1).indices

            top5_correct += (
                top5 == labels.unsqueeze(1)
            ).any(dim=1).sum().item()

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predictions.cpu().numpy())

            batch_true = labels.cpu().numpy()
            batch_pred = predictions.cpu().numpy()

            batch_counts = np.bincount(
                batch_true * num_classes + batch_pred,
                minlength=num_classes * num_classes,
            )

            confusion += batch_counts.reshape(
                num_classes,
                num_classes,
            ).astype(np.uint32)

            total += labels.size(0)

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(num_classes),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    macro = report["macro avg"]
    weighted = report["weighted avg"]

    metrics = {
        "samples": int(total),
        "accuracy": float(np.mean(y_true == y_pred)),
        "top5_accuracy": float(top5_correct / total),
        "macro_precision": float(macro["precision"]),
        "macro_recall": float(macro["recall"]),
        "macro_f1": float(macro["f1-score"]),
        "weighted_precision": float(weighted["precision"]),
        "weighted_recall": float(weighted["recall"]),
        "weighted_f1": float(weighted["f1-score"]),
        "inference_time_seconds": float(total_inference_time),
        "average_inference_time_ms": float(
            total_inference_time / total * 1000
        ),
        "images_per_second": float(
            total / total_inference_time
        ),
    }

    return metrics, report, confusion


def save_results(model_name, metrics, report, confusion, class_names):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Основные метрики
    metrics_path = METRICS_DIR / f"{model_name}_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=4)

    # Classification report
    report_path = METRICS_DIR / f"{model_name}_classification_report.csv"

    with open(report_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "class",
            "precision",
            "recall",
            "f1-score",
            "support",
        ])

        for name, values in report.items():
            if isinstance(values, dict) and "f1-score" in values:
                writer.writerow([
                    name,
                    values["precision"],
                    values["recall"],
                    values["f1-score"],
                    values["support"],
                ])

    # Полная confusion matrix
    confusion_path = METRICS_DIR / f"{model_name}_confusion_matrix.npy"
    np.save(confusion_path, confusion)

    # Наиболее частые ошибки классификации
    confusion_copy = confusion.copy()
    np.fill_diagonal(confusion_copy, 0)

    top_errors_path = METRICS_DIR / f"{model_name}_top_errors.csv"

    flat_indices = np.argsort(
        confusion_copy.ravel()
    )[::-1][:50]

    with open(top_errors_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "true_class",
            "predicted_class",
            "count",
        ])

        for index in flat_indices:
            count = int(confusion_copy.ravel()[index])

            if count == 0:
                break

            true_id, predicted_id = np.unravel_index(
                index,
                confusion_copy.shape,
            )

            writer.writerow([
                class_names[true_id],
                class_names[predicted_id],
                count,
            ])

    print("\nResults saved:")
    print(metrics_path)
    print(report_path)
    print(confusion_path)
    print(top_errors_path)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Chinese character recognition model"
    )

    parser.add_argument(
        "--model",
        choices=["cnn", "resnet"],
        default="cnn",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only first N test samples",
    )

    args = parser.parse_args()

    if args.batch_size <= 0 or args.workers < 0:
        parser.error("Invalid batch size or worker count")

    checkpoint_path = args.checkpoint or (
        CHECKPOINT_DIR / f"{args.model}_best.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Model:", args.model)
    print("Checkpoint:", checkpoint_path)
    print("Device:", device)

    loader, dataset = create_test_loader(
        batch_size=args.batch_size,
        num_workers=args.workers,
        limit=args.limit,
    )

    # Subset оборачивает исходный Dataset
    base_dataset = (
        dataset.dataset
        if isinstance(dataset, torch.utils.data.Subset)
        else dataset
    )

    class_names = [str(name) for name in base_dataset.classes]
    num_classes = len(class_names)

    print("Test samples:", len(dataset))
    print("Classes:", num_classes)

    model, checkpoint = load_model(
        model_name=args.model,
        checkpoint_path=checkpoint_path,
        num_classes=num_classes,
        device=device,
    )

    print("Checkpoint epoch:", checkpoint.get("epoch", "unknown"))

    metrics, report, confusion = evaluate(
        model=model,
        loader=loader,
        device=device,
        num_classes=num_classes,
        class_names=class_names,
    )

    print("\nEvaluation results")
    print("=" * 50)

    for name, value in metrics.items():
        print(f"{name}: {value:.6f}" if isinstance(value, float)
              else f"{name}: {value}")

    save_results(
        model_name=args.model,
        metrics=metrics,
        report=report,
        confusion=confusion,
        class_names=class_names,
    )

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
