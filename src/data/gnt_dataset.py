
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class GNTDataset(Dataset):
    def __init__(
        self,
        index_path: str | Path,
        image_size: int = 64,
        content_size: int = 56,
    ):
        self.index_path = Path(index_path)
        self.image_size = image_size
        self.content_size = content_size

        data = np.load(self.index_path, allow_pickle=False)

        self.file_ids = data["file_ids"]
        self.offsets = data["offsets"]
        self.labels = data["labels"]
        self.widths = data["widths"]
        self.heights = data["heights"]
        self.files = [
            str(
                Path(file_path)
                if Path(file_path).is_absolute()
                else PROJECT_ROOT / file_path
            )
            for file_path in data["files"].tolist()
        ]
        self.classes = data["classes"].tolist()

        self._handles = {}

    def __len__(self):
        return len(self.labels)

    def _read_image(self, index: int) -> np.ndarray:
        file_id = int(self.file_ids[index])
        offset = int(self.offsets[index])

        width = int(self.widths[index])
        height = int(self.heights[index])

        if file_id not in self._handles:
            self._handles[file_id] = open(self.files[file_id], "rb")

        f = self._handles[file_id]
        f.seek(offset)

        bitmap = f.read(width * height)

        if len(bitmap) != width * height:
            raise ValueError(
                f"Could not read image at index {index}"
            )

        return np.frombuffer(
            bitmap,
            dtype=np.uint8,
        ).reshape(height, width).copy()

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        height, width = image.shape

        scale = self.content_size / max(height, width)

        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))

        pil_image = Image.fromarray(image, mode="L")

        pil_image = pil_image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS,
        )

        resized = np.asarray(pil_image, dtype=np.uint8)

        canvas = np.full(
            (self.image_size, self.image_size),
            255,
            dtype=np.uint8,
        )

        x = (self.image_size - new_width) // 2
        y = (self.image_size - new_height) // 2

        canvas[
            y:y + new_height,
            x:x + new_width,
        ] = resized

        tensor = torch.from_numpy(canvas.copy())
        tensor = tensor.float().unsqueeze(0) / 255.0

        return tensor

    def __getitem__(self, index: int):
        image = self._read_image(index)
        image = self._preprocess(image)

        label = torch.tensor(
            int(self.labels[index]),
            dtype=torch.long,
        )

        return image, label

    def __del__(self):
        for handle in self._handles.values():
            try:
                handle.close()
            except Exception:
                pass

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._handles = {}