
import csv
import random
import struct
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox


# Настройки
DATA_DIRS = [
    Path("datasets/raw/train"),
    Path("datasets/raw/test"),
]

OUTPUT = Path("datasets/processed/random_review.csv")
SAMPLE_COUNT = 250
SEED = 42

matplotlib.rcParams["font.family"] = [
    "Noto Sans CJK SC",
    "sans-serif",
]
matplotlib.rcParams["axes.unicode_minus"] = False

rng = random.Random(SEED)


def decode_tag(tag, reverse=False):
    raw = tag[::-1] if reverse else tag

    if raw[1] == 0:
        return chr(raw[0])

    try:
        return raw.decode("gbk")
    except UnicodeDecodeError:
        return "�"


def collect_samples():
    samples = []
    total = 0
    invalid = []

    for directory in DATA_DIRS:
        files = sorted(directory.rglob("*.gnt"))

        for file_path in files:
            with file_path.open("rb") as f:
                index = 0
                offset = 0

                while True:
                    header = f.read(10)

                    if not header:
                        break

                    if len(header) != 10:
                        raise ValueError(
                            f"Incomplete header: {file_path}"
                        )

                    size = struct.unpack("<I", header[:4])[0]
                    tag = header[4:6]
                    width, height = struct.unpack(
                        "<HH", header[6:10]
                    )

                    bitmap = f.read(width * height)

                    if len(bitmap) != width * height:
                        raise ValueError(
                            f"Incomplete bitmap: {file_path}, {index}"
                        )

                    if size != 10 + width * height:
                        raise ValueError(
                            f"Invalid sample size: {file_path}, {index}"
                        )

                    try:
                        direct = decode_tag(tag)
                    except Exception:
                        direct = "�"

                    if direct == "�":
                        invalid.append(
                            (str(file_path), index, tag.hex(" "))
                        )

                    sample = {
                        "file": str(file_path),
                        "index": index,
                        "offset": offset,
                        "tag": tag.hex(" "),
                        "width": width,
                        "height": height,
                        "image": np.frombuffer(
                            bitmap, dtype=np.uint8
                        ).reshape(height, width).copy(),
                        "direct": direct,
                        "reverse": decode_tag(tag, reverse=True),
                    }

                    total += 1

                    # Reservoir sampling: не загружаем весь датасет в RAM
                    if len(samples) < SAMPLE_COUNT:
                        samples.append(sample)
                    else:
                        position = rng.randrange(total)
                        if position < SAMPLE_COUNT:
                            samples[position] = sample

                    index += 1
                    offset += size

    rng.shuffle(samples)

    return samples, total, invalid


samples, total, invalid = collect_samples()

print("Total records:", total)
print("Random sample:", len(samples))
print("Invalid direct labels:", len(invalid))

if invalid:
    print("First invalid:", invalid[:10])

if not samples:
    raise RuntimeError("No GNT samples found")


OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# Новая проверка начинается с чистого CSV
with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "file", "index", "offset", "tag",
            "original_direct", "original_reverse",
            "corrected_label", "status",
        ],
    )
    writer.writeheader()


current = 0

fig, ax = plt.subplots(figsize=(9, 7))
plt.subplots_adjust(bottom=0.34)

ax_input = plt.axes([0.25, 0.20, 0.5, 0.055])
label_input = TextBox(ax_input, "Correct label: ")

ax_correct = plt.axes([0.06, 0.08, 0.25, 0.075])
ax_edit = plt.axes([0.375, 0.08, 0.25, 0.075])
ax_skip = plt.axes([0.69, 0.08, 0.25, 0.075])

btn_correct = Button(ax_correct, "Correct")
btn_edit = Button(ax_edit, "Edit")
btn_skip = Button(ax_skip, "Skip")


def save_result(sample, corrected, status):
    with OUTPUT.open(
        "a", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            sample["file"],
            sample["index"],
            sample["offset"],
            sample["tag"],
            sample["direct"],
            sample["reverse"],
            corrected,
            status,
        ])


def show_sample():
    ax.clear()

    if current >= len(samples):
        ax.set_title("Review completed!")
        ax.axis("off")
        fig.canvas.draw_idle()
        print("Review saved:", OUTPUT)
        return

    sample = samples[current]

    ax.imshow(
        sample["image"],
        cmap="gray",
        vmin=0,
        vmax=255,
        interpolation="nearest",
    )

    ax.set_title(
        f"Sample {current + 1}/{len(samples)}\n"
        f"File: {Path(sample['file']).name}\n"
        f"Index: {sample['index']} | Tag: {sample['tag']}\n"
        f"Direct: {sample['direct']} | "
        f"Reverse: {sample['reverse']}\n"
        f"Size: {sample['width']}x{sample['height']}",
        fontsize=18,
    )

    ax.axis("off")
    label_input.set_val(sample["direct"])
    fig.canvas.draw_idle()


def advance(status):
    global current

    if current >= len(samples):
        return

    sample = samples[current]

    if status == "correct":
        save_result(sample, sample["direct"], "correct")
    elif status == "edited":
        corrected = label_input.text
        if not corrected:
            print("Enter a character first")
            return
        save_result(sample, corrected, "edited")
    else:
        save_result(sample, "", "skipped")

    current += 1
    show_sample()


btn_correct.on_clicked(lambda event: advance("correct"))
btn_edit.on_clicked(lambda event: advance("edited"))
btn_skip.on_clicked(lambda event: advance("skipped"))

fig.canvas.mpl_connect(
    "key_press_event",
    lambda event: (
        advance("correct") if event.key == "enter"
        else advance("skipped") if event.key == "right"
        else plt.close(fig) if event.key == "escape"
        else None
    ),
)

show_sample()
plt.show()
