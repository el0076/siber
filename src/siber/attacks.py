"""Image attacks used by the robustness benchmark."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .io_utils import save_rgb


@dataclass(frozen=True)
class Attack:
    name: str
    family: str
    apply: Callable[[np.ndarray], np.ndarray]
    note: str = ""

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        return self.apply(np.asarray(rgb, dtype=np.uint8))


def _jpeg(rgb: np.ndarray, quality: int) -> np.ndarray:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=0)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("RGB"), dtype=np.uint8)


def _resize(rgb: np.ndarray, scale: float) -> np.ndarray:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    new_size = (max(16, round(image.width * scale)), max(16, round(image.height * scale)))
    return np.asarray(
        image.resize(new_size, Image.Resampling.BICUBIC), dtype=np.uint8
    )


def _crop(rgb: np.ndarray, fraction: float, shift: float = 0.0) -> np.ndarray:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    w, h = image.size
    cut_w = int(round(w * fraction / 2))
    cut_h = int(round(h * fraction / 2))
    left = cut_w + int(round(shift * w))
    top = cut_h + int(round(shift * h))
    right = w - cut_w + int(round(shift * w))
    bottom = h - cut_h + int(round(shift * h))
    left = max(0, min(left, w - 32))
    top = max(0, min(top, h - 32))
    right = max(left + 32, min(right, w))
    bottom = max(top + 32, min(bottom, h))
    return np.asarray(image.crop((left, top, right, bottom)), dtype=np.uint8)


def _brightness(rgb: np.ndarray, factor: float) -> np.ndarray:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    return np.asarray(ImageEnhance.Brightness(image).enhance(factor), dtype=np.uint8)


def _contrast(rgb: np.ndarray, factor: float) -> np.ndarray:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    return np.asarray(ImageEnhance.Contrast(image).enhance(factor), dtype=np.uint8)


def _blur(rgb: np.ndarray, radius: float) -> np.ndarray:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    return np.asarray(image.filter(ImageFilter.GaussianBlur(radius)), dtype=np.uint8)


def _noise(rgb: np.ndarray, sigma: float) -> np.ndarray:
    rng = np.random.default_rng(12345)
    arr = np.asarray(rgb, dtype=np.float32)
    arr = arr + rng.normal(0, sigma, arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _screenshot(rgb: np.ndarray, quality: int = 75) -> np.ndarray:
    cropped = _crop(rgb, 0.06, shift=0.01)
    resized = _resize(cropped, 0.8)
    return _jpeg(resized, quality)


def standard_attacks(quick: bool = False) -> list[Attack]:
    if quick:
        return [
            Attack("jpeg_q75", "compression", lambda x: _jpeg(x, 75)),
            Attack("resize_0.75x", "geometry", lambda x: _resize(x, 0.75)),
            Attack("crop_10pct", "geometry", lambda x: _crop(x, 0.10)),
            Attack("screenshot_pipeline", "combined", _screenshot),
            Attack("brightness_+10pct", "valuemetric", lambda x: _brightness(x, 1.10)),
        ]
    return [
        Attack("jpeg_q90", "compression", lambda x: _jpeg(x, 90)),
        Attack("jpeg_q70", "compression", lambda x: _jpeg(x, 70)),
        Attack("jpeg_q50", "compression", lambda x: _jpeg(x, 50)),
        Attack("jpeg_q30", "compression", lambda x: _jpeg(x, 30)),
        Attack("resize_0.75x", "geometry", lambda x: _resize(x, 0.75)),
        Attack("resize_0.5x", "geometry", lambda x: _resize(x, 0.5)),
        Attack("resize_1.5x", "geometry", lambda x: _resize(x, 1.5)),
        Attack("crop_5pct", "geometry", lambda x: _crop(x, 0.05)),
        Attack("crop_10pct", "geometry", lambda x: _crop(x, 0.10)),
        Attack("crop_10pct_offset", "geometry", lambda x: _crop(x, 0.10, shift=0.035)),
        Attack("crop_20pct", "geometry", lambda x: _crop(x, 0.20)),
        Attack("brightness_+10pct", "valuemetric", lambda x: _brightness(x, 1.10)),
        Attack("contrast_+10pct", "valuemetric", lambda x: _contrast(x, 1.10)),
        Attack("blur_0.6", "valuemetric", lambda x: _blur(x, 0.6)),
        Attack("noise_sigma3", "valuemetric", lambda x: _noise(x, 3.0)),
        Attack("screenshot_pipeline", "combined", _screenshot),
    ]


__all__ = ["Attack", "standard_attacks", "save_rgb"]
