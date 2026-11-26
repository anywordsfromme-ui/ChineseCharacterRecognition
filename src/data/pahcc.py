
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT_ROOT / "datasets" / "raw" / "PaHCC"


class PaHCCDataset(Dataset):
    def __init__(
        self,
        root=DEFAULT_ROOT,
        domains=("d0", "d1", "d2"),
        class_to_idx=None,
        image_size=64,
    ):
        self.root = Path(root)
        self.domains = tuple(domains)
        self.image_size = image_size

        if not self.domains:
            raise ValueError("At least one domain is required")

        domain_classes = {}

        for domain in self.domains:
            domain_path = self.root / domain

            if not domain_path.exists():
                raise FileNotFoundError(domain_path)

            codes = {
                p.name for p in domain_path.iterdir()
                if p.is_dir()
            }

            domain_classes[domain] = codes

        reference = domain_classes[self.domains[0]]

        for domain, codes in domain_classes.items():
            if codes != reference:
                raise ValueError(
                    f"Class mismatch in domain {domain}"
                )

        self.classes = sorted(
            bytes.fromhex(code).decode("gb2312")
            for code in reference
        )

        if class_to_idx is None:
            self.class_to_idx = {
                char: idx
                for idx, char in enumerate(self.classes)
            }
        else:
            if set(class_to_idx) != set(self.classes):
                raise ValueError("Provided class mapping does not match PaHCC")

            self.class_to_idx = class_to_idx

        self.samples = []

        for domain in self.domains:
            domain_path = self.root / domain

            for class_dir in sorted(domain_path.iterdir()):
                if not class_dir.is_dir():
                    continue

                char = bytes.fromhex(class_dir.name).decode("gb2312")
                label = self.class_to_idx[char]

                for image_path in sorted(class_dir.glob("*.png")):
                    self.samples.append(
                        (image_path, label, domain)
                    )

        print(f"Domains: {self.domains}")
        print(f"Classes: {len(self.classes)}")
        print(f"Images: {len(self.samples):,}")

    def __len__(self):
        return len(self.samples)

    def _preprocess(self, image):
        image = image.convert("L")

        width, height = image.size

        scale = min(
            self.image_size / width,
            self.image_size / height,
        )

        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))

        if (new_width, new_height) != image.size:
            image = image.resize(
                (new_width, new_height),
                Image.Resampling.LANCZOS,
            )

        canvas = Image.new(
            "L",
            (self.image_size, self.image_size),
            color=255,
        )

        x = (self.image_size - new_width) // 2
        y = (self.image_size - new_height) // 2

        canvas.paste(image, (x, y))

        array = np.asarray(canvas, dtype=np.uint8).copy()

        tensor = torch.from_numpy(array)
        tensor = tensor.float().unsqueeze(0) / 255.0

        return tensor

    def __getitem__(self, index):
        path, label, _ = self.samples[index]

        with Image.open(path) as image:
            tensor = self._preprocess(image)

        return tensor, torch.tensor(label, dtype=torch.long)


def stratified_split(dataset, val_fraction=0.1, seed=42):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")

    groups = {}

    for index, (_, label, domain) in enumerate(dataset.samples):
        key = (domain, label)
        groups.setdefault(key, []).append(index)

    rng = np.random.default_rng(seed)

    train_indices = []
    val_indices = []

    for indices in groups.values():
        indices = np.asarray(indices)
        rng.shuffle(indices)

        val_count = max(1, round(len(indices) * val_fraction))

        if val_count >= len(indices):
            val_count = len(indices) - 1

        val_indices.extend(indices[:val_count].tolist())
        train_indices.extend(indices[val_count:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    return (
        Subset(dataset, train_indices),
        Subset(dataset, val_indices),
    )
