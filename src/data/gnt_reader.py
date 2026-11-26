
import struct
from pathlib import Path

import numpy as np


def decode_gnt_label(tag_bytes):
    """Декодирование метки GNT через GBK."""

    if len(tag_bytes) != 2:
        raise ValueError(f"Invalid tag bytes: {tag_bytes!r}")

    if tag_bytes[1] == 0:
        return chr(tag_bytes[0])

    return tag_bytes.decode("gbk")


def read_gnt(file_path):
    """Чтение GNT-файла CASIA HWDB."""

    file_path = Path(file_path)

    with file_path.open("rb") as f:
        sample_index = 0

        while True:
            header = f.read(10)

            if not header:
                break

            if len(header) != 10:
                raise ValueError(
                    f"Incomplete header: {file_path}, "
                    f"sample {sample_index}"
                )

            # Размер записи
            sample_size = struct.unpack("<I", header[:4])[0]

            # Метка символа
            tag_bytes = header[4:6]
            label = decode_gnt_label(tag_bytes)

            # Размеры изображения
            width, height = struct.unpack("<HH", header[6:10])

            if width == 0 or height == 0:
                raise ValueError(
                    f"Invalid dimensions: sample {sample_index}"
                )

            expected_size = 10 + width * height

            if sample_size != expected_size:
                raise ValueError(
                    f"Invalid record size: sample {sample_index}, "
                    f"expected {expected_size}, got {sample_size}"
                )

            # Чтение пикселей (ровно один раз)
            bitmap = f.read(width * height)

            if len(bitmap) != width * height:
                raise ValueError(
                    f"Incomplete bitmap: sample {sample_index}"
                )

            image = np.frombuffer(
                bitmap,
                dtype=np.uint8
            ).reshape(height, width).copy()

            yield image, label

            sample_index += 1


def read_gnt_directory(directory):
    """Чтение всех GNT-файлов из директории."""

    directory = Path(directory)
    files = sorted(directory.rglob("*.gnt"))

    if not files:
        raise FileNotFoundError(
            f"No GNT files found in {directory}"
        )

    for file_path in files:
        yield from read_gnt(file_path)
