"""Image quality and watermark accuracy metrics."""

from __future__ import annotations

import numpy as np


def psnr(original: np.ndarray, modified: np.ndarray) -> float:
    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(modified, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("dimensi gambar berbeda")
    mse = np.mean((a - b) ** 2)
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10(255.0**2 / mse))


def ssim(original: np.ndarray, modified: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity
    except ImportError:  # pragma: no cover
        return float("nan")
    a = np.asarray(original)
    b = np.asarray(modified)
    channel_axis = 2 if a.ndim == 3 else None
    return float(
        structural_similarity(
            a,
            b,
            channel_axis=channel_axis,
            data_range=255,
        )
    )


def bit_accuracy(original_bits: np.ndarray, decoded_bits: np.ndarray) -> float:
    a = np.asarray(original_bits, dtype=np.uint8).ravel()
    b = np.asarray(decoded_bits, dtype=np.uint8).ravel()
    if a.size != b.size:
        raise ValueError("jumlah bit berbeda")
    if a.size == 0:
        return 0.0
    return float(np.mean(a == b))


def quality_report(original: np.ndarray, modified: np.ndarray) -> dict:
    return {
        "psnr": round(psnr(original, modified), 3),
        "ssim": round(ssim(original, modified), 5),
    }
