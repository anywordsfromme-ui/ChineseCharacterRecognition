
from pathlib import Path
from collections import Counter
from PIL import Image

ROOT = Path("datasets/raw/PaHCC")
DOMAINS = ["d0", "d1", "d2", "test"]

for domain in DOMAINS:
    domain_path = ROOT / domain

    if not domain_path.exists():
        print(f"{domain}: NOT FOUND")
        continue

    class_dirs = sorted(
        p for p in domain_path.iterdir() if p.is_dir()
    )

    total = 0
    sizes = Counter()
    corrupted = 0
    class_counts = []

    for class_dir in class_dirs:
        images = list(class_dir.glob("*.png"))
        class_counts.append(len(images))

        for image_path in images:
            total += 1

            try:
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:
                    sizes[img.size] += 1

            except Exception:
                corrupted += 1

    print(f"\n{'=' * 45}")
    print(f"Domain: {domain}")
    print(f"Classes: {len(class_dirs)}")
    print(f"Images: {total:,}")
    print(f"Average per class: {total / max(len(class_dirs), 1):.2f}")
    print(f"Min per class: {min(class_counts, default=0)}")
    print(f"Max per class: {max(class_counts, default=0)}")
    print(f"Image sizes: {sizes.most_common(10)}")
    print(f"Corrupted: {corrupted}")
