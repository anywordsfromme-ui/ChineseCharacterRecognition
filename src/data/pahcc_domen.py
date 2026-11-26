from pathlib import Path
from PIL import Image
import numpy as np

root = Path("datasets/raw/PaHCC")

samples = {
    "d0": root / "d0/B0A1/0JQWpAgc7NtnbCwemaPY.png",
    "d1": next((root / "d1/B0A1").glob("*.png")),
    "d2": next((root / "d2/B0A1").glob("*.png")),
    "test": next((root / "test/B0A1").glob("*.png")),
}

for domain, path in samples.items():
    img = np.array(Image.open(path).convert("L"))

    print(f"\n{domain}: {path.name}")
    print("Size:", img.shape)
    print("Min/max:", img.min(), img.max())
    print("Mean:", round(img.mean(), 2))
    print("Corners:", img[0, 0], img[0, -1], img[-1, 0], img[-1, -1])
    print("Percentiles:", np.percentile(img, [0, 25, 50, 75, 100]))