"""GUI adapter around the project's established sentence segmentation pipeline."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from demo.predict_sentence import (
    create_binary_mask,
    detect_orientation,
    segment_horizontal,
    segment_vertical,
)


def prepare_sentence_image(image):
    if image is None:
        raise ValueError("Upload an image first")
    image = ImageOps.exif_transpose(image.convert("RGBA"))
    background = Image.new("RGBA", image.size, "white")
    background.alpha_composite(image)
    gray = ImageOps.autocontrast(background.convert("L"))
    array = np.asarray(gray, dtype=np.uint8)
    border = np.concatenate([array[0, :], array[-1, :], array[:, 0], array[:, -1]])
    if np.median(border) < 127:
        array = 255 - array
    return array


def segment_image(image, reading_order="auto"):
    array = prepare_sentence_image(image)
    orientation = detect_orientation(array, reading_order)
    mask = create_binary_mask(array)
    boxes = segment_horizontal(mask) if orientation == "horizontal" else segment_vertical(mask)
    annotated = Image.fromarray(array).convert("RGB")
    draw = ImageDraw.Draw(annotated)
    regions=[]
    for i,(x1,y1,x2,y2) in enumerate(boxes,1):
        # Preserve sentence.py's boxes/order; padding only improves crop context.
        left=max(0,x1-2); top=max(0,y1-2)
        right=min(array.shape[1],x2+2); bottom=min(array.shape[0],y2+2)
        crop=Image.fromarray(array[top:bottom,left:right])
        draw.rectangle((x1,y1,x2,y2),outline=(150,90,255),width=2)
        draw.text((x1,max(0,y1-15)),str(i),fill=(255,100,100))
        regions.append((left,top,right,bottom,crop))
    return annotated, regions, orientation
