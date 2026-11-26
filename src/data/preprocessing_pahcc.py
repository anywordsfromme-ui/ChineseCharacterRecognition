import numpy as np
import torch
from PIL import Image


def preprocess_character(
    image: np.ndarray,
    image_size: int = 64,
    content_size: int = 56,
) -> torch.Tensor:

    height, width = image.shape

    scale = content_size / max(height, width)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    pil_image = Image.fromarray(image, mode="L")

    pil_image = pil_image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )

    resized = np.asarray(pil_image, dtype=np.uint8)

    canvas = np.full(
        (image_size, image_size),
        255,
        dtype=np.uint8,
    )

    x = (image_size - new_width) // 2
    y = (image_size - new_height) // 2

    canvas[y:y + new_height, x:x + new_width] = resized

    tensor = torch.from_numpy(canvas.copy())
    tensor = tensor.float().unsqueeze(0) / 255.0

    return tensor
