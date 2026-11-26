from pathlib import Path
import numpy as np
from PIL import Image

segments_dir = Path("results/debug_segments")

for path in sorted(segments_dir.glob("segment_*.png")):
    image = np.array(Image.open(path).convert("L"))

    print(
        path.name,
        "shape:", image.shape,
        "min:", image.min(),
        "max:", image.max(),
        "mean:", round(image.mean(), 2),
        "dark pixels:", round(np.mean(image < 128) * 100, 2), "%"
    )

