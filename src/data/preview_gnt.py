
from pathlib import Path
import matplotlib.pyplot as plt

from src.data.gnt_reader import read_gnt

plt.rcParams["font.family"] = [
    "Noto Sans CJK SC",
    "DejaVu Sans"
]

def preview(file_path, count=24):

    samples = read_gnt(file_path)

    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        try:
            image, label = next(samples)
        except StopIteration:
            ax.axis("off")
            continue

        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Label: {label}", fontsize=14)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    files = sorted(
        Path("datasets/raw/train").glob("*.gnt")
    )

    if not files:
        raise FileNotFoundError("No GNT files found")

    preview(files[2])
