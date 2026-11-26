import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from src.data.gnt_dataset import GNTDataset
from src.models.cnn import CNN
from src.models.resnet import ResNetModel
from src.training.config import PROJECT_ROOT, TRAIN_INDEX


def load_model(model_name, checkpoint_path, num_classes, device):
    if model_name == "cnn":
        model = CNN(num_classes=num_classes)
    elif model_name == "resnet":
        model = ResNetModel(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    epoch = checkpoint.get("epoch", "unknown")

    print(f"Model loaded: {model_name}")
    print(f"Checkpoint epoch: {epoch}")

    return model


def load_image(image_path, dataset):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = Image.open(image_path).convert("RGBA")

    # Прозрачные области заменяем белым фоном.
    background = Image.new("RGBA", image.size, "white")
    background.alpha_composite(image)

    image = background.convert("L")

    # Если изображение имеет тёмный фон, инвертируем его.
    if image.getpixel((0, 0)) < 127:
        image = ImageOps.invert(image)

    import numpy as np

    image_array = np.asarray(image, dtype=np.uint8)

    tensor = dataset._preprocess(image_array)
    tensor = tensor.unsqueeze(0)

    return tensor


def predict(model, image_tensor, classes, device, top_k=5):
    image_tensor = image_tensor.to(device)

    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = F.softmax(logits, dim=1)

        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=min(top_k, len(classes)),
            dim=1,
        )

    results = []

    for probability, index in zip(
        top_probabilities[0],
        top_indices[0],
    ):
        class_name = classes[index.item()]

        results.append({
            "character": class_name,
            "probability": probability.item(),
        })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Chinese handwritten character recognition"
    )
    
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to save predictions as JSON",
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to input image",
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
        "--top-k",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = (
        args.checkpoint
        if args.checkpoint is not None
        else PROJECT_ROOT / "checkpoints" / f"{args.model}_best.pth"
    )

    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path

    # Загружаем классы и используем оригинальную предобработку.
    dataset = GNTDataset(TRAIN_INDEX)

    classes = dataset.classes
    num_classes = len(classes)

    print("=" * 50)
    print("Chinese Character Recognition")
    print("=" * 50)
    print(f"Image: {args.image}")
    print(f"Classes: {num_classes}")
    print(f"Device: {device}")

    model = load_model(
        args.model,
        checkpoint_path,
        num_classes,
        device,
    )

    image_tensor = load_image(args.image, dataset)

    results = predict(
        model,
        image_tensor,
        classes,
        device,
        args.top_k,
    )

    print("\nPredictions")
    print("-" * 40)

    for rank, result in enumerate(results, start=1):
        character = result["character"]
        probability = result["probability"] * 100

        print(
            f"{rank}. {character} "
            f"| {probability:.4f}%"
        )

    print("-" * 40)

    print(
        f"\nBest prediction: {results[0]['character']}"
    )
    if args.output:
        output_path = args.output

        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_data = {
            "image": str(args.image),
            "model": args.model,
            "checkpoint": str(checkpoint_path),
            "device": str(device),
            "predictions": results,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                output_data,
                f,
                ensure_ascii=False,
                indent=4,
            )

        print(f"\nResults saved: {output_path}")

if __name__ == "__main__":
    main()