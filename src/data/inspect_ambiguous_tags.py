
import csv
import struct
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox

import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["font.family"] = "Noto Sans CJK SC"
matplotlib.rcParams["axes.unicode_minus"] = False

GNT_PATH = Path("datasets/raw/train/1001-f.gnt")
OUTPUT_PATH = Path("datasets/processed/manual_labels.csv")


def decode_tag(tag, reverse=False):
    raw = tag[::-1] if reverse else tag

    if raw[1] == 0:
        return chr(raw[0])

    try:
        return raw.decode("gbk")
    except UnicodeDecodeError:
        return "�"


def read_gnt(path):
    with path.open("rb") as f:
        index = 0
        offset = 0

        while True:
            header = f.read(10)

            if not header:
                break

            if len(header) != 10:
                raise ValueError(f"Invalid header at {offset}")

            sample_size = struct.unpack("<I", header[:4])[0]
            tag = header[4:6]
            width, height = struct.unpack("<HH", header[6:10])

            bitmap = f.read(width * height)

            if len(bitmap) != width * height:
                raise ValueError(f"Invalid bitmap at {index}")

            if sample_size != 10 + width * height:
                raise ValueError(f"Invalid sample size at {index}")

            image = np.frombuffer(
                bitmap, dtype=np.uint8
            ).reshape(height, width).copy()

            yield {
                "index": index,
                "offset": offset,
                "tag": tag.hex(" "),
                "width": width,
                "height": height,
                "image": image,
                "direct": decode_tag(tag),
                "reverse": decode_tag(tag, reverse=True),
            }

            index += 1
            offset += sample_size


samples = list(read_gnt(GNT_PATH))
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

current = 0
fig, ax = plt.subplots(figsize=(9, 7))
plt.subplots_adjust(bottom=0.32)

image_artist = None
info_artist = None

ax.set_axis_off()

# Поле для ручного ввода символа
ax_input = plt.axes([0.25, 0.20, 0.5, 0.055])
label_input = TextBox(ax_input, "Correct label: ")

# Кнопки
ax_correct = plt.axes([0.08, 0.08, 0.22, 0.075])
ax_edit = plt.axes([0.39, 0.08, 0.22, 0.075])
ax_skip = plt.axes([0.70, 0.08, 0.22, 0.075])

btn_correct = Button(ax_correct, "Correct")
btn_edit = Button(ax_edit, "Edit")
btn_skip = Button(ax_skip, "Skip")


def save_result(sample, corrected, status):
    file_exists = OUTPUT_PATH.exists()

    with OUTPUT_PATH.open(
        "a", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "index",
                "offset",
                "tag",
                "width",
                "height",
                "original_direct",
                "original_reverse",
                "corrected_label",
                "status",
            ],
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "index": sample["index"],
            "offset": sample["offset"],
            "tag": sample["tag"],
            "width": sample["width"],
            "height": sample["height"],
            "original_direct": sample["direct"],
            "original_reverse": sample["reverse"],
            "corrected_label": corrected,
            "status": status,
        })


def show_sample():
    global image_artist, info_artist

    if current >= len(samples):
        ax.clear()
        ax.set_title("All samples reviewed!")
        ax.axis("off")
        fig.canvas.draw_idle()
        print("Finished. Results:", OUTPUT_PATH)
        return

    sample = samples[current]

    ax.clear()
    ax.imshow(
        sample["image"],
        cmap="gray",
        vmin=0,
        vmax=255,
        interpolation="nearest",
    )

    ax.set_title(
        f"Sample {current + 1}/{len(samples)}\n"
        f"Index: {sample['index']} | "
        f"Tag: {sample['tag']}\n"
        f"Direct: {sample['direct']} | "
        f"Reverse: {sample['reverse']}\n"
        f"Size: {sample['width']}x{sample['height']}",
        fontsize=12,
    )

    ax.axis("off")
    label_input.set_val(sample["direct"])

    fig.canvas.draw_idle()


def next_sample():
    global current
    current += 1
    show_sample()


def on_correct(event):
    if current >= len(samples):
        return

    sample = samples[current]
    save_result(sample, sample["direct"], "correct")
    next_sample()


def on_edit(event):
    if current >= len(samples):
        return

    corrected = label_input.text

    if not corrected:
        print("Enter a character first.")
        return

    sample = samples[current]
    save_result(sample, corrected, "edited")
    next_sample()


def on_skip(event):
    if current >= len(samples):
        return

    sample = samples[current]
    save_result(sample, "", "skipped")
    next_sample()


def on_key(event):
    if event.key == "right":
        on_skip(None)
    elif event.key == "enter":
        on_correct(None)
    elif event.key == "escape":
        plt.close(fig)


btn_correct.on_clicked(on_correct)
btn_edit.on_clicked(on_edit)
btn_skip.on_clicked(on_skip)

fig.canvas.mpl_connect("key_press_event", on_key)

show_sample()
plt.show()
