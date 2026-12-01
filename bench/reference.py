"""The original Python stage, copied unchanged from age-model-serving/app/preprocess.py."""

import io

import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 224


def to_tensor(img: Image.Image) -> np.ndarray:
    """PIL RGB -> float32 [3, 224, 224], ImageNet-normalised."""
    img = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def from_bytes(b: bytes) -> np.ndarray:
    return to_tensor(Image.open(io.BytesIO(b)))


def from_bytes_batch(images: list[bytes]) -> np.ndarray:
    return np.stack([from_bytes(b) for b in images])
