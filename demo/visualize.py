
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib import font_manager

from src.training.config import PROJECT_ROOT


def configure_font():
    """Find a font that supports Chinese characters."""
    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "WenQuanYi Zen Hei",
        "DejaVu Sans",
    ]

    for name in candidates:
        try:
            font_path = font_manager.findfont(
                name,
                fallback_to_default=False,
            )
            font_manager.fontManager.addfont(font_path)
            font_name = font_manager.FontProperties(
                fname=font_path
            ).get_name()

            plt.rcParams["font.family"] = font_name
            return font_name
        except (ValueError, RuntimeError):
            continue

    print("Warning: CJK font not found. Chinese glyphs may be missing.")
    return "DejaVu Sans"


def resolve_path(path):
    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path


def load_results(json_path):
    if not json_path.exists():
        raise FileNotFoundError(
            f"Prediction JSON not found: {json_path}"
        )

    with open(json_path, encoding="utf-8") as file:
        data = json.load(file)

    if not data.get("predictions"):
        raise ValueError("No predictions found in JSON")

    return data


def visualize(data, output_path):
    image_path = resolve_path(data["image"])

    if not image_path.exists():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    image = Image.open(image_path).convert("L")

    predictions = data["predictions"]

    characters = [
        item["character"] for item in predictions
    ]

    probabilities = np.array([
        item["probability"] * 100
        for item in predictions
    ])

    configure_font()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 6),
        gridspec_kw={"width_ratios": [1, 1.5]},
    )

    fig.suptitle(
        "Chinese Character Recognition",
        fontsize=16,
        fontweight="bold",
    )

    # Original image
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    # Top-K predictions
    y_positions = np.arange(len(characters))

    axes[1].barh(
        y_positions,
        probabilities,
        height=0.6,
    )

    axes[1].set_yticks(y_positions)
    axes[1].set_yticklabels(characters, fontsize=13)
    axes[1].invert_yaxis()

    axes[1].set_xlabel("Probability (%)")
    axes[1].set_title("Top Predictions")
    axes[1].grid(axis="x", alpha=0.3)

    max_probability = max(probabilities.max(), 0.01)
    axes[1].set_xlim(0, max_probability * 1.35)

    for i, probability in enumerate(probabilities):
        axes[1].text(
            probability + max_probability * 0.03,
            i,
            f"{probability:.4f}%",
            va="center",
            fontsize=10,
        )

    model_name = data.get("model", "unknown")
    device = data.get("device", "unknown")

    fig.text(
        0.5,
        0.03,
        f"Model: {model_name} | Device: {device}",
        ha="center",
        fontsize=10,
    )

    plt.tight_layout(rect=[0, 0.07, 1, 0.93])

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Visualization saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize character recognition predictions"
    )

    parser.add_argument(
        "--json",
        type=Path,
        required=True,
        help="Path to prediction JSON",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path",
    )

    args = parser.parse_args()

    json_path = resolve_path(args.json)
    data = load_results(json_path)

    if args.output is None:
        output_path = (
            PROJECT_ROOT
            / "results"
            / "figures"
            / f"{json_path.stem}_visualization.png"
        )
    else:
        output_path = resolve_path(args.output)

    visualize(data, output_path)


if __name__ == "__main__":
    main()
