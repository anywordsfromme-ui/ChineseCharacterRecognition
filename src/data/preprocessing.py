
import cv2
import numpy as np


IMAGE_SIZE = 64


def preprocess_image(image, size=IMAGE_SIZE):

    # Grayscale
    image = np.asarray(image, dtype=np.uint8)

    height, width = image.shape

    # Сохраняем пропорции
    scale = (size - 8) / max(height, width)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    image = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Padding до 64x64
    canvas = np.full(
        (size, size),
        255,
        dtype=np.uint8
    )

    x = (size - new_width) // 2
    y = (size - new_height) // 2

    canvas[
        y:y + new_height,
        x:x + new_width
    ] = image

    # Нормализация
    image = canvas.astype(np.float32) / 255.0

    return image
