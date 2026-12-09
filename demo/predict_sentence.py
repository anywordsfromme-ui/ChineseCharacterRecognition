
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image, ImageDraw, ImageOps

from src.data.gnt_dataset import GNTDataset
from src.models.cnn import CNN
from src.models.resnet import ResNetModel
from src.training.config import PROJECT_ROOT, TRAIN_INDEX


# ============================================================
# MODEL
# ============================================================

def load_model(model_name, checkpoint_path, num_classes, device):

    if model_name == "resnet":
        model = ResNetModel(num_classes=num_classes)
    else:
        model = CNN(num_classes=num_classes)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    print(f"Model: {model_name}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")

    return model


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    image = Image.open(path).convert("RGBA")

    background = Image.new("RGBA", image.size, "white")
    background.alpha_composite(image)

    image = background.convert("L")
    image = ImageOps.autocontrast(image)

    array = np.asarray(image, dtype=np.uint8)

    border = np.concatenate([
        array[0, :],
        array[-1, :],
        array[:, 0],
        array[:, -1],
    ])

    if np.median(border) < 127:
        array = 255 - array

    return array


def create_binary_mask(image):

    _, mask = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    return mask


# ============================================================
# PROJECTION UTILITIES
# ============================================================

def get_runs(projection, min_size=2):

    active = projection > 0

    padded = np.pad(active.astype(np.int8), (1, 1))
    changes = np.diff(padded)

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    return [
        (int(start), int(end))
        for start, end in zip(starts, ends)
        if end - start >= min_size
    ]


def detect_orientation(image, requested):

    if requested != "auto":
        return requested

    mask = create_binary_mask(image)
    row_runs = get_runs(np.sum(mask > 0, axis=1), min_size=4)
    column_runs = get_runs(np.sum(mask > 0, axis=0), min_size=4)

    # The layout of the ink is more reliable than the canvas aspect ratio:
    # vertical text has more occupied row runs, horizontal text more columns.
    if len(row_runs) > len(column_runs):
        return "vertical"

    return "horizontal"


# ============================================================
# IMPROVED VERTICAL SEGMENTATION
# ============================================================

def compare_predictions(model, image, dataset, device):
    import cv2

    # Удаление мелкого шума
    denoised = cv2.fastNlMeansDenoising(
        image,
        None,
        h=10,
        templateWindowSize=7,
        searchWindowSize=21
    )

    # Удаление шума + бинаризация Otsu
    blurred = cv2.GaussianBlur(denoised, (3, 3), 0)
    # Otsu без размытия
    _, otsu_plain = cv2.threshold(
        denoised, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Gaussian Blur 3x3
    blur3 = cv2.GaussianBlur(denoised, (3, 3), 0)
    _, otsu_3 = cv2.threshold(
        blur3, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Gaussian Blur 5x5
    blur5 = cv2.GaussianBlur(denoised, (5, 5), 0)
    _, otsu_5 = cv2.threshold(
        blur5, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    _, otsu = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    variants = {
        "standard": image,
        # "normalized": cv2.normalize(
        #     image, None, 0, 255, cv2.NORM_MINMAX
        # ),
        # "binary": cv2.adaptiveThreshold(
        #     image, 255,
        #     cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        #     cv2.THRESH_BINARY,
        #     21, 10
        # ),
        # "gnt_normalized": normalize_to_gnt(image),
        # "denoised": denoised,
        # "denoised_otsu": otsu,
        # "otsu_plain": otsu_plain,
        # "otsu_3": otsu_3,
        # "otsu_5": otsu_5,
    }

    for name, variant in variants.items():

        tensor = dataset._preprocess(variant)
        tensor = tensor.unsqueeze(0).to(device)

        with torch.inference_mode():
            logits = model(tensor)
            probabilities = F.softmax(logits, dim=1)

            top_probs, top_indices = probabilities.topk(5, dim=1)

        print(f"\n{name.upper()}")

        for probability, index in zip(
            top_probs[0], top_indices[0]
        ):
            character = dataset.classes[index.item()]

            print(
                f"{character}: {probability.item() * 100:.2f}%"
            )

def find_best_vertical_split(
    projection,
    start,
    end,
    char_size,
):
    """
    Ищет вероятную границу между двумя вертикальными
    китайскими иероглифами.
    """

    region_height = end - start

    min_height = max(
        5,
        int(char_size * 0.50),
    )

    if region_height < char_size * 1.45:
        return None

    window = 3

    kernel = np.ones(
        window,
        dtype=np.float32,
    ) / window

    smoothed = np.convolve(
        projection.astype(np.float32),
        kernel,
        mode="same",
    )

    search_start = start + min_height
    search_end = end - min_height

    best_cut = None
    best_score = float("inf")

    for cut in range(search_start, search_end):

        if not (
            smoothed[cut] <= smoothed[cut - 1]
            and smoothed[cut] <= smoothed[cut + 1]
        ):
            continue

        radius = max(
            3,
            int(char_size * 0.7),
        )

        left_start = max(
            start,
            cut - radius,
        )

        right_end = min(
            end,
            cut + radius,
        )

        left_peak = np.max(
            smoothed[left_start:cut]
        )

        right_peak = np.max(
            smoothed[cut + 1:right_end]
        )

        reference = min(
            left_peak,
            right_peak,
        )

        if reference == 0:
            continue

        score = smoothed[cut] / reference

        if score < best_score:
            best_score = score
            best_cut = cut

    if best_cut is None:
        return None

    if best_score > 0.40:
        return None

    return best_cut


def split_vertical_run(
    projection,
    start,
    end,
    char_size,
    depth=0,
):
    """
    Рекурсивно разделяет объединённые области.
    """

    # Защита от чрезмерного разделения.
    if depth >= 5:
        return [(start, end)]

    split = find_best_vertical_split(
        projection,
        start,
        end,
        char_size,
    )

    if split is None:
        return [(start, end)]

    left_parts = split_vertical_run(
        projection,
        start,
        split,
        char_size,
        depth + 1,
    )

    right_parts = split_vertical_run(
        projection,
        split,
        end,
        char_size,
        depth + 1,
    )

    return left_parts + right_parts


def segment_vertical(mask):
    """
    Сегментация вертикального китайского текста.

    Порядок чтения:
    1. Столбцы справа налево.
    2. Символы внутри столбца сверху вниз.
    """

    col_projection = np.sum(mask > 0, axis=0)

    column_runs = get_runs(
        col_projection,
        min_size=4,
    )

    # Справа налево.
    column_runs = sorted(
        column_runs,
        key=lambda item: item[0],
        reverse=True,
    )

    characters = []

    for col_start, col_end in column_runs:

        column = mask[:, col_start:col_end]

        row_projection = np.sum(column > 0, axis=1)

        char_runs = get_runs(
            row_projection,
            min_size=2,
        )

        char_size = max(1, col_end - col_start)

        separated_runs = []

        for char_start, char_end in char_runs:

            parts = split_vertical_run(
                row_projection,
                char_start,
                char_end,
                char_size,
            )

            separated_runs.extend(parts)

        # Сверху вниз.
        separated_runs.sort(key=lambda item: item[0])

        for char_start, char_end in separated_runs:

            crop = column[char_start:char_end, :]

            if np.count_nonzero(crop) < 3:
                continue

            occupied_columns = np.where(
                np.any(crop > 0, axis=0)
            )[0]

            if len(occupied_columns) == 0:
                continue

            x1 = col_start + int(occupied_columns[0])
            x2 = col_start + int(occupied_columns[-1]) + 1

            y1 = char_start
            y2 = char_end

            characters.append((x1, y1, x2, y2))
            print(
                f"Segment: x={x1}:{x2}, y={y1}:{y2}"
            )
    print("\nFINAL SEGMENT ORDER:")

    for i, (x1, y1, x2, y2) in enumerate(characters, 1):
        print(
            f"{i}: x={x1}:{x2}, y={y1}:{y2}"
        )
    return characters


# ============================================================
# HORIZONTAL SEGMENTATION
# ============================================================

def segment_horizontal(mask):

    row_projection = np.sum(
        mask > 0,
        axis=1,
    )

    line_runs = get_runs(
        row_projection,
        min_size=4,
    )

    merged_lines = []
    for line_start, line_end in line_runs:
        occupied_columns = np.where(np.any(mask[line_start:line_end] > 0, axis=0))[0]
        if not len(occupied_columns):
            continue
        current = (line_start, line_end, int(occupied_columns[0]), int(occupied_columns[-1]))
        if merged_lines:
            previous = merged_lines[-1]
            row_gap = current[0] - previous[1] - 1
            column_gap = max(current[2] - previous[3] - 1, previous[2] - current[3] - 1)
            if 0 < row_gap <= 10 and 0 < column_gap <= 10:
                merged_lines[-1] = (previous[0], current[1], min(previous[2], current[2]), max(previous[3], current[3]))
                continue
        merged_lines.append(current)

    characters = []

    for line_start, line_end, _, _ in merged_lines:

        line = mask[
            line_start:line_end,
            :
        ]

        col_projection = np.sum(
            line > 0,
            axis=0,
        )

        char_runs = get_runs(
            col_projection,
            min_size=2,
        )

        # A glyph can contain disconnected diagonal strokes. Merge only
        # runs whose occupied rows are separated; horizontally adjacent
        # glyphs share rows and therefore remain independent.
        merged_runs = []
        for char_start, char_end in char_runs:
            crop = line[:, char_start:char_end]
            occupied_rows = np.where(np.any(crop > 0, axis=1))[0]
            if not len(occupied_rows):
                continue
            current = (char_start, char_end, int(occupied_rows[0]), int(occupied_rows[-1]))
            if merged_runs:
                previous = merged_runs[-1]
                row_gap = max(current[2] - previous[3] - 1, previous[2] - current[3] - 1)
                if row_gap > 0 and row_gap <= 10:
                    merged_runs[-1] = (previous[0], current[1], min(previous[2], current[2]), max(previous[3], current[3]))
                    continue
            merged_runs.append(current)

        for char_start, char_end, _, _ in merged_runs:

            crop = line[
                :,
                char_start:char_end
            ]

            if np.count_nonzero(crop) < 3:
                continue

            x1 = char_start
            x2 = char_end

            y1 = line_start
            y2 = line_end

            characters.append(
                (x1, y1, x2, y2)
            )

    return characters


# ============================================================
# CHARACTER RECOGNITION
# ============================================================

def normalize_to_gnt(image):
    import cv2
    import numpy as np

    # Оценка фона и штрихов
    image = image.astype(np.float32)

    # Приводим яркость к диапазону GNT
    image = cv2.normalize(
        image,
        None,
        alpha=51,
        beta=255,
        norm_type=cv2.NORM_MINMAX
    )

    return image.astype(np.uint8)

def predict_character(
    model,
    image,
    dataset,
    device,
):

    tensor = dataset._preprocess(image)

    debug_dir = PROJECT_ROOT / "results" / "debug_preprocessed"
    debug_dir.mkdir(parents=True, exist_ok=True)

    debug_image = (
        tensor.squeeze(0).numpy() * 255
    ).astype(np.uint8)

    Image.fromarray(debug_image).save(
        debug_dir / "preprocessed.png"
    )

    tensor = tensor.unsqueeze(0).to(device)

    with torch.inference_mode():

        logits = model(tensor)

        probabilities = F.softmax(
            logits,
            dim=1,
        )

        confidence, index = probabilities.max(
            dim=1
        )

    class_index = index.item()

    return {
        "character": dataset.classes[class_index],
        "class_index": class_index,
        "confidence": confidence.item(),
    }


# ============================================================
# RECOGNIZE IMAGE
# ============================================================

def recognize_image(
    image,
    model,
    dataset,
    device,
    orientation,
):

    mask = create_binary_mask(image)

    if orientation == "horizontal":
        boxes = segment_horizontal(mask)
    else:
        boxes = segment_vertical(mask)

    results = []

    debug_dir = (
        PROJECT_ROOT
        / "results"
        / "debug_segments"
    )

    debug_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Удаляем старые сегменты, чтобы не путать результаты.
    for old_file in debug_dir.glob("segment_*.png"):
        old_file.unlink()

    for number, (x1, y1, x2, y2) in enumerate(
        boxes,
        start=1,
    ):

        padding = 2

        left = max(
            0,
            x1 - padding,
        )

        top = max(
            0,
            y1 - padding,
        )

        right = min(
            image.shape[1],
            x2 + padding,
        )

        bottom = min(
            image.shape[0],
            y2 + padding,
        )

        character_image = image[
            top:bottom,
            left:right
        ]

        compare_predictions(
            model,
            character_image,
            dataset,
            device,
        )

        prediction = predict_character(
            model,
            character_image,
            dataset,
            device,
        )

        Image.fromarray(
            character_image
        ).save(
            debug_dir / f"segment_{number}.png"
        )

        print(
            f"Segment {number}: "
            f"{prediction['character']} "
            f"({prediction['confidence'] * 100:.2f}%) "
            f"size={character_image.shape[1]}x"
            f"{character_image.shape[0]}"
        )

        prediction.update({
            "number": number,
            "box": [
                left,
                top,
                right,
                bottom,
            ],
        })

        results.append(prediction)

    return results


# ============================================================
# VISUALIZATION
# ============================================================

def save_visualization(
    image,
    results,
    output_path,
):

    visual = Image.fromarray(
        image
    ).convert("RGB")

    draw = ImageDraw.Draw(visual)

    for result in results:

        x1, y1, x2, y2 = result["box"]

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=(0, 180, 0),
            width=2,
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    visual.save(output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Chinese sentence recognition "
            "using CNN / ResNet18"
        )
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Input image",
    )

    parser.add_argument(
        "--model",
        choices=["cnn", "resnet"],
        default="resnet",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--orientation",
        choices=[
            "auto",
            "horizontal",
            "vertical",
        ],
        default="auto",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/figures/sentence_prediction.png"
        ),
    )

    parser.add_argument(
        "--text-output",
        type=Path,
        default=Path(
            "results/predictions/sentence.txt"
        ),
    )

    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    checkpoint_path = (
        args.checkpoint
        if args.checkpoint is not None
        else PROJECT_ROOT
        / "checkpoints"
        / f"{args.model}_best.pth"
    )

    if not checkpoint_path.is_absolute():
        checkpoint_path = (
            PROJECT_ROOT / checkpoint_path
        )

    image = load_image(args.image)

    orientation = detect_orientation(
        image,
        args.orientation,
    )

    dataset = GNTDataset(TRAIN_INDEX)

    num_classes = len(dataset.classes)

    model = load_model(
        args.model,
        checkpoint_path,
        num_classes,
        device,
    )

    print("=" * 55)
    print("CHINESE SENTENCE RECOGNITION")
    print("=" * 55)

    print(
        f"Image size: "
        f"{image.shape[1]}x{image.shape[0]}"
    )

    print(f"Orientation: {orientation}")
    print(f"Classes: {num_classes}")
    print(f"Device: {device}")

    results = recognize_image(
        image,
        model,
        dataset,
        device,
        orientation,
    )

    recognized_text = "".join(
        item["character"]
        for item in results
    )

    print("\nRecognized text:")
    print("-" * 55)

    print(
        recognized_text
        if recognized_text
        else "[No characters detected]"
    )

    print("-" * 55)

    print(
        f"Detected characters: {len(results)}"
    )

    if results:

        average_confidence = np.mean([
            item["confidence"]
            for item in results
        ])

        print(
            f"Average confidence: "
            f"{average_confidence * 100:.2f}%"
        )

    output_path = args.output

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    save_visualization(
        image,
        results,
        output_path,
    )

    print(
        f"Visualization saved: {output_path}"
    )

    text_path = args.text_output

    if not text_path.is_absolute():
        text_path = PROJECT_ROOT / text_path

    text_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    text_path.write_text(
        recognized_text,
        encoding="utf-8",
    )

    print(f"Text saved: {text_path}")

    if args.json_output:

        json_path = args.json_output

        if not json_path.is_absolute():
            json_path = PROJECT_ROOT / json_path

        json_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        data = {
            "image": str(args.image),
            "model": args.model,
            "orientation": orientation,
            "device": str(device),
            "recognized_text": recognized_text,
            "characters": results,
        }

        json_path.write_text(
            json.dumps(
                data,
                ensure_ascii=False,
                indent=4,
            ),
            encoding="utf-8",
        )

        print(f"JSON saved: {json_path}")


if __name__ == "__main__":
    main()
