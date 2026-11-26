from pathlib import Path
from PIL import Image
import numpy as np

root = Path("datasets/raw/PaHCC")

# 1. Проверяем соответствие классов между доменами
domains = ["d0", "d1", "d2", "test"]

class_sets = {
    domain: {
        p.name for p in (root / domain).iterdir()
        if p.is_dir()
    }
    for domain in domains
}

for domain, classes in class_sets.items():
    print(f"{domain}: {len(classes)} classes")

for domain in domains[1:]:
    print(
        f"d0 == {domain}:",
        class_sets["d0"] == class_sets[domain]
    )

# 2. Проверяем изображения и полярность
samples = [
    root / "d0/B0A1/0JQWpAgc7NtnbCwemaPY.png",
]

for path in samples:
    img = np.array(Image.open(path).convert("L"))

    print(f"\n{path}")
    print("Shape:", img.shape)
    print("Min/max:", img.min(), img.max())
    print("Corners:", img[0, 0], img[0, -1], img[-1, 0], img[-1, -1])
    print("Mean:", img.mean())
    print("Center:", img[32, 32])