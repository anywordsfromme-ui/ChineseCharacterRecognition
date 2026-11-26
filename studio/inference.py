"""Model loading and inference helpers backed by the project's training code."""
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from src.data.gnt_dataset import GNTDataset
from src.models.cnn import CNN
from src.models.resnet import ResNetModel
from src.training.config import PROJECT_ROOT, TRAIN_INDEX

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINTS = {name: PROJECT_ROOT / "checkpoints" / f"{name}_best.pth" for name in ("cnn", "resnet")}


def available_models():
    return [name for name, path in CHECKPOINTS.items() if path.is_file()]


@lru_cache(maxsize=2)
def load_model(name):
    if name not in CHECKPOINTS:
        raise ValueError(f"Неизвестная модель: {name}")
    checkpoint_path = CHECKPOINTS[name]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint не найден: {checkpoint_path}")
    dataset = get_dataset()
    model = (CNN if name == "cnn" else ResNetModel)(num_classes=len(dataset.classes))
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE).eval()
    return model


@lru_cache(maxsize=1)
def get_dataset():
    return GNTDataset(TRAIN_INDEX)


def _prepare_image(image):
    if image is None:
        raise ValueError("Загрузите изображение или нарисуйте иероглиф.")
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    image = ImageOps.exif_transpose(image).convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    white.alpha_composite(image)
    gray = white.convert("L")
    if gray.getpixel((0, 0)) < 127:
        gray = ImageOps.invert(gray)
    return gray


def predict(image, model_name, top_k=5):
    gray = _prepare_image(image)
    arr = np.asarray(gray, dtype=np.uint8)
    dataset = get_dataset()
    tensor = dataset._preprocess(arr).unsqueeze(0)
    model = load_model(model_name)
    start = time.perf_counter()
    with torch.inference_mode():
        probs = F.softmax(model(tensor.to(DEVICE)), dim=1)[0]
        vals, inds = torch.topk(probs, min(top_k, len(dataset.classes)))
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    predictions = [(dataset.classes[i.item()], float(v.item()), i.item()) for v, i in zip(vals, inds)]

    # These are the actual 64x64 values sent to the model, shown as grayscale.
    normalized = tensor[0, 0].cpu().numpy()
    normalized_preview = Image.fromarray(np.uint8(np.clip(normalized * 255, 0, 255)), mode="L")
    # The project preprocessing resizes with LANCZOS into a white padded canvas.
    resized_preview = normalized_preview
    return gray, predictions, elapsed, resized_preview, normalized_preview


def model_info(name):
    ds = get_dataset()
    path = CHECKPOINTS[name]
    return f"{name.upper()} · {len(ds.classes):,} classes · 64×64 · PyTorch · {DEVICE.type.upper()} · {'Checkpoint available' if path.is_file() else 'Not loaded'}"


def predict_crop(crop, model_name):
    """Recognize one segmented crop with the same normalization and model as single mode."""
    _, predictions, elapsed, _, _ = predict(crop, model_name)
    return predictions, elapsed
