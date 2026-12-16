"""Image and file helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def load_rgb(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load an image as RGB uint8 plus optional alpha channel."""
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)
    alpha = None
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
        image = rgba.convert("RGB")
    else:
        image = image.convert("RGB")
    return np.asarray(image, dtype=np.uint8), alpha


def save_rgb(
    rgb: np.ndarray,
    path: str | Path,
    *,
    alpha: np.ndarray | None = None,
    quality: int = 95,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(rgb, dtype=np.uint8)
    if alpha is not None:
        image = Image.fromarray(np.dstack([array[..., :3], alpha]), "RGBA")
    else:
        image = Image.fromarray(array[..., :3], "RGB")
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        image.convert("RGB").save(
            path, format="JPEG", quality=int(quality), subsampling=0, optimize=True
        )
    elif suffix == ".webp":
        image.save(path, format="WEBP", quality=int(quality), method=6)
    elif suffix == ".png":
        image.save(path, format="PNG", optimize=True)
    else:
        image.save(path)
    return path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_array(rgb: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(rgb, dtype=np.uint8).tobytes()).hexdigest()


def is_image(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_SUFFIXES
