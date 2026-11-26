
import json
import struct
from pathlib import Path

import numpy as np

from src.data.gnt_reader import decode_gnt_label


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "processed"


def get_gnt_files(directory: Path) -> list[Path]:
    files = sorted(directory.rglob("*.gnt"))

    if not files:
        raise FileNotFoundError(f"No .gnt files found in {directory}")

    return files


def scan_files(files: list[Path]) -> tuple[int, set[str]]:
    total_samples = 0
    classes = set()

    for file_path in files:
        with file_path.open("rb") as f:
            while True:
                record_start = f.tell()
                header = f.read(10)

                if not header:
                    break

                if len(header) != 10:
                    raise ValueError(
                        f"Incomplete header: {file_path}, offset={record_start}"
                    )

                sample_size = struct.unpack("<I", header[:4])[0]
                tag_bytes = header[4:6]
                width, height = struct.unpack("<HH", header[6:10])

                if width == 0 or height == 0:
                    raise ValueError(
                        f"Invalid dimensions: {file_path}, offset={record_start}"
                    )

                expected_size = 10 + width * height

                if sample_size != expected_size:
                    raise ValueError(
                        f"Invalid sample size: {file_path}, offset={record_start}, "
                        f"expected={expected_size}, actual={sample_size}"
                    )

                label = decode_gnt_label(tag_bytes)
                classes.add(label)

                f.seek(width * height, 1)

                if f.tell() != record_start + sample_size:
                    raise ValueError(f"Invalid record boundary: {file_path}")

                total_samples += 1

    return total_samples, classes


def build_index(
    files: list[Path],
    class_to_id: dict[str, int],
    output_path: Path,
) -> None:
    total_samples, _ = scan_files(files)

    file_ids = np.empty(total_samples, dtype=np.uint16)
    offsets = np.empty(total_samples, dtype=np.uint64)
    labels = np.empty(total_samples, dtype=np.uint16)
    widths = np.empty(total_samples, dtype=np.uint16)
    heights = np.empty(total_samples, dtype=np.uint16)

    sample_index = 0

    for file_id, file_path in enumerate(files):
        with file_path.open("rb") as f:
            while True:
                record_start = f.tell()
                header = f.read(10)

                if not header:
                    break

                sample_size = struct.unpack("<I", header[:4])[0]
                tag_bytes = header[4:6]
                width, height = struct.unpack("<HH", header[6:10])

                label = decode_gnt_label(tag_bytes)

                file_ids[sample_index] = file_id
                offsets[sample_index] = record_start + 10
                labels[sample_index] = class_to_id[label]
                widths[sample_index] = width
                heights[sample_index] = height

                f.seek(sample_size - 10, 1)
                sample_index += 1

        print(f"Indexed: {file_path.name}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        file_ids=file_ids,
        offsets=offsets,
        labels=labels,
        widths=widths,
        heights=heights,
        files=np.array([str(p.resolve()) for p in files]),
        classes=np.array(list(class_to_id.keys())),
    )

    print(f"\nSaved: {output_path}")
    print(f"Samples: {total_samples:,}")
    print(f"Classes: {len(class_to_id)}")


def main():
    train_files = get_gnt_files(RAW_DIR / "train")
    test_files = get_gnt_files(RAW_DIR / "test")

    print("Scanning training data...")
    train_count, train_classes = scan_files(train_files)

    print("\nScanning test data...")
    test_count, test_classes = scan_files(test_files)

    if train_classes != test_classes:
        raise ValueError(
            "Train and test contain different classes. "
            f"Train: {len(train_classes)}, Test: {len(test_classes)}"
        )

    classes = sorted(train_classes)
    class_to_id = {label: i for i, label in enumerate(classes)}

    print("\nDataset summary")
    print(f"Train samples: {train_count:,}")
    print(f"Test samples: {test_count:,}")
    print(f"Total classes: {len(classes)}")

    build_index(
        train_files,
        class_to_id,
        OUTPUT_DIR / "train_index.npz",
    )

    build_index(
        test_files,
        class_to_id,
        OUTPUT_DIR / "test_index.npz",
    )

    with (OUTPUT_DIR / "class_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(class_to_id, f, ensure_ascii=False, indent=2)

    print("\nIndex creation completed.")


if __name__ == "__main__":
    main()
