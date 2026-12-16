"""Perceptual hashing (pHash) used as a registry fallback."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.fft import dctn

HASH_BITS = 64


def phash(image: np.ndarray | Image.Image, hash_size: int = 8, highfreq: int = 4) -> int:
    """Return a 64-bit DCT perceptual hash of an RGB/RGBA image."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image).astype(np.uint8))
    gray = image.convert("L").resize(
        (hash_size * highfreq, hash_size * highfreq), Image.Resampling.LANCZOS
    )
    matrix = np.asarray(gray, dtype=np.float64)
    coeffs = dctn(matrix, norm="ortho")[:hash_size, :hash_size]
    flat = coeffs.flatten()
    median = np.median(flat[1:])  # exclude DC
    bits = (flat > median).astype(np.uint8)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def phash_hex(image: np.ndarray | Image.Image) -> str:
    return f"{phash(image):016x}"


def hamming_distance(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def similarity(a: int, b: int) -> float:
    """0..1 similarity derived from pHash Hamming distance."""
    return 1.0 - hamming_distance(a, b) / HASH_BITS
