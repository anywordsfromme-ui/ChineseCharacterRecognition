
import csv
import struct
from pathlib import Path
from collections import Counter

DATA_DIRS = {
    "train": Path("datasets/raw/train"),
    "test": Path("datasets/raw/test"),
}

OUTPUT_DIR = Path("datasets/processed")

def decode_label(tag):
    if tag[1] == 0:
        return chr(tag[0])
    return tag.decode("gbk")


def is_chinese(label):
    return any(
        "\u4e00" <= char <= "\u9fff"
        for char in label
    )


def analyze_split(split_name, directory):
    files = sorted(directory.rglob("*.gnt"))

    if not files:
        raise FileNotFoundError(
            f"No GNT files found in {directory}"
        )

    total_samples = 0
    labels = Counter()
    raw_tags = Counter()
    invalid_tags = []

    print(f"\nAnalyzing {split_name}...")
    print("Files:", len(files))

    for file_number, file_path in enumerate(files, 1):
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

                sample_size = struct.unpack(
                    "<I", header[:4]
                )[0]

                tag = header[4:6]
                width, height = struct.unpack(
                    "<HH", header[6:10]
                )

                if width == 0 or height == 0:
                    raise ValueError(
                        f"Invalid dimensions: {file_path}, "
                        f"sample {sample_index}"
                    )

                expected_size = 10 + width * height

                if sample_size != expected_size:
                    raise ValueError(
                        f"Invalid record size: {file_path}, "
                        f"sample {sample_index}"
                    )

                bitmap = f.read(width * height)

                if len(bitmap) != width * height:
                    raise ValueError(
                        f"Incomplete bitmap: {file_path}, "
                        f"sample {sample_index}"
                    )

                total_samples += 1
                raw_tags[tag.hex(" ")] += 1

                try:
                    label = decode_label(tag)
                    labels[label] += 1

                except UnicodeDecodeError:
                    invalid_tags.append({
                        "split": split_name,
                        "file": str(file_path),
                        "index": sample_index,
                        "tag": tag.hex(" "),
                    })

                sample_index += 1

        if file_number % 10 == 0:
            print(
                f"Processed {file_number}/{len(files)} files"
            )

    chinese_classes = {
        label for label in labels
        if is_chinese(label)
    }

    other_classes = set(labels) - chinese_classes

    result = {
        "split": split_name,
        "files": len(files),
        "samples": total_samples,
        "unique_raw_tags": len(raw_tags),
        "unique_classes": len(labels),
        "chinese_classes": len(chinese_classes),
        "other_classes": len(other_classes),
        "invalid_tags": len(invalid_tags),
    }

    return result, labels, invalid_tags


def save_class_counts(name, counter):
    path = OUTPUT_DIR / f"{name}_class_counts.csv"

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["label", "count"])

        for label, count in counter.most_common():
            writer.writerow([label, count])


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    all_labels = Counter()
    all_invalid = []

    for split_name, directory in DATA_DIRS.items():
        result, labels, invalid = analyze_split(
            split_name, directory
        )

        results.append(result)
        all_labels.update(labels)
        all_invalid.extend(invalid)

    total_samples = sum(
        result["samples"] for result in results
    )

    chinese_classes = {
        label for label in all_labels
        if is_chinese(label)
    }

    other_classes = set(all_labels) - chinese_classes

    print("\n" + "=" * 45)
    print("DATASET SUMMARY")
    print("=" * 45)

    for result in results:
        print(f"\n{result['split'].upper()}")
        for key, value in result.items():
            if key != "split":
                print(f"{key}: {value}")

    print("\nCOMBINED DATASET")
    print("Total samples:", total_samples)
    print("Unique classes:", len(all_labels))
    print("Chinese classes:", len(chinese_classes))
    print("Other classes:", len(other_classes))
    print("Invalid tags:", len(all_invalid))

    # Сохранение статистики классов
    save_class_counts("all", all_labels)

    for result in results:
        split = result["split"]
        # Счётчики отдельных частей сохраняются ниже
        pass

    # Сохранение некорректных меток
    invalid_path = OUTPUT_DIR / "invalid_tags.csv"

    with invalid_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "file", "index", "tag"],
        )
        writer.writeheader()
        writer.writerows(all_invalid)

    # Сохранение общей сводки
    summary_path = OUTPUT_DIR / "dataset_summary.csv"

    with summary_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split", "files", "samples",
                "unique_raw_tags", "unique_classes",
                "chinese_classes", "other_classes",
                "invalid_tags",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nReports saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
