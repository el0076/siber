"""Deterministic synthetic sample images for the benchmark.

Real product photos are always preferable.  Put them in ``samples/`` and the
benchmark will use them; otherwise these textured studio-style images are
generated so the tool is usable out of the box.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .io_utils import SUPPORTED_SUFFIXES


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _grain(array: np.ndarray, amount: float = 3.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, amount, array.shape[:2])[..., None]
    return np.clip(array.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _gradient(size: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> np.ndarray:
    y = np.linspace(0, 1, size, dtype=np.float32)[:, None, None]
    top_arr = np.array(top, dtype=np.float32)
    bottom_arr = np.array(bottom, dtype=np.float32)
    arr = top_arr * (1 - y) + bottom_arr * y
    return np.repeat(arr, size, axis=1).astype(np.uint8)


def _bottle(size: int) -> np.ndarray:
    arr = _gradient(size, (232, 218, 199), (186, 166, 143))
    image = Image.fromarray(arr)
    draw = ImageDraw.Draw(image, "RGBA")
    cx = size // 2
    draw.ellipse((cx - 200, size - 230, cx + 200, size - 90), fill=(60, 45, 35, 55))
    draw.rounded_rectangle(
        (cx - 105, 215, cx + 105, size - 140), radius=38,
        fill=(246, 243, 236, 255), outline=(120, 108, 94, 255), width=3,
    )
    draw.rounded_rectangle((cx - 48, 150, cx + 48, 235), radius=16, fill=(60, 56, 52, 255))
    draw.rounded_rectangle((cx - 62, 128, cx + 62, 168), radius=18, fill=(196, 172, 138, 255))
    draw.rounded_rectangle((cx - 84, 350, cx + 84, 505), radius=10, fill=(212, 190, 158, 255))
    font_big = _font(40)
    font_small = _font(20)
    draw.text((cx - 63, 388), "AURA", font=font_big, fill=(70, 58, 46, 255))
    draw.text((cx - 58, 440), "SERUM 30 ML", font=font_small, fill=(92, 78, 62, 255))
    return _grain(np.asarray(image), amount=4.0, seed=11)


def _sneaker(size: int) -> np.ndarray:
    arr = _gradient(size, (238, 238, 240), (196, 198, 203))
    image = Image.fromarray(arr)
    draw = ImageDraw.Draw(image, "RGBA")
    w = size
    draw.ellipse((w * 0.18, w * 0.70, w * 0.82, w * 0.82), fill=(40, 40, 45, 45))
    points = [
        (w * 0.20, w * 0.67), (w * 0.30, w * 0.62), (w * 0.42, w * 0.56),
        (w * 0.52, w * 0.60), (w * 0.66, w * 0.58), (w * 0.80, w * 0.66),
        (w * 0.78, w * 0.74), (w * 0.24, w * 0.75),
    ]
    draw.polygon(points, fill=(232, 90, 52, 255))
    draw.polygon(
        [(w * 0.20, w * 0.67), (w * 0.26, w * 0.65), (w * 0.34, w * 0.60),
         (w * 0.42, w * 0.56), (w * 0.36, w * 0.62), (w * 0.24, w * 0.72)],
        fill=(250, 248, 244, 255),
    )
    draw.polygon(
        [(w * 0.30, w * 0.62), (w * 0.36, w * 0.55), (w * 0.44, w * 0.57),
         (w * 0.38, w * 0.64)],
        fill=(245, 240, 230, 255),
    )
    draw.line([(w * 0.52, w * 0.62), (w * 0.64, w * 0.60)], fill=(120, 44, 24, 255), width=4)
    draw.rounded_rectangle((w * 0.20, w * 0.74, w * 0.80, w * 0.79), radius=8, fill=(40, 40, 44, 255))
    draw.text((w * 0.24, w * 0.17), "VOLT", font=_font(64), fill=(38, 38, 42, 255))
    draw.text((w * 0.25, w * 0.26), "RUNNER / SS26", font=_font(20), fill=(88, 88, 94, 255))
    return _grain(np.asarray(image), amount=3.0, seed=13)


def _poster(size: int) -> np.ndarray:
    arr = _gradient(size, (22, 28, 46), (58, 40, 74))
    image = Image.fromarray(arr)
    draw = ImageDraw.Draw(image, "RGBA")
    rng = random.Random(19)
    for _ in range(28):
        x = rng.uniform(0, size)
        y = rng.uniform(0, size)
        r = rng.uniform(12, 90)
        color = rng.choice(
            [(235, 196, 82, 190), (214, 74, 98, 180), (65, 170, 160, 170)]
        )
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    draw.rectangle((size * 0.12, size * 0.58, size * 0.88, size * 0.90), fill=(10, 12, 18, 210))
    draw.text((size * 0.15, size * 0.62), "NIGHT", font=_font(88), fill=(245, 238, 220, 255))
    draw.text((size * 0.15, size * 0.75), "MARKET / 07", font=_font(30), fill=(235, 196, 82, 255))
    return _grain(np.asarray(image), amount=5.0, seed=17)


def _textile(size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    base = np.zeros((size, size, 3), dtype=np.float32)
    weave = (np.sin(xx / 5.0) * np.sin(yy / 5.0)) * 12
    base[..., 0] = 80 + 30 * np.sin(xx / 37.0) + weave
    base[..., 1] = 110 + 25 * np.cos(yy / 41.0) + weave
    base[..., 2] = 150 + 20 * np.sin((xx + yy) / 53.0) + weave
    image = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rounded_rectangle(
        (size * 0.30, size * 0.28, size * 0.70, size * 0.72),
        radius=24, fill=(248, 245, 238, 235), outline=(60, 60, 70, 255), width=3,
    )
    draw.text((size * 0.36, size * 0.40), "KAYU", font=_font(52), fill=(50, 48, 55, 255))
    draw.text((size * 0.36, size * 0.50), "TENUN", font=_font(30), fill=(90, 88, 96, 255))
    draw.text((size * 0.36, size * 0.56), "100% COTTON", font=_font(16), fill=(110, 108, 116, 255))
    return _grain(np.asarray(image), amount=3.0, seed=23)


GENERATORS = {
    "product_bottle.jpg": _bottle,
    "product_sneaker.jpg": _sneaker,
    "poster_night.jpg": _poster,
    "textile_tag.jpg": _textile,
}


def generate_samples(out_dir: str | Path, size: int = 800) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, generator in GENERATORS.items():
        path = out / name
        if not path.exists():
            Image.fromarray(generator(size)).save(path, quality=95, subsampling=0)
        paths.append(path)
    return paths


def collect_images(directory: str | Path) -> list[Path]:
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
