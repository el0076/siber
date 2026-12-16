"""Local-feature similarity for visual fallback evidence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .io_utils import load_rgb


def _prepare(rgb: np.ndarray, max_dim: int = 640) -> np.ndarray:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def orb_similarity(rgb_a: np.ndarray, rgb_b: np.ndarray) -> dict:
    """Return ORB keypoint match statistics between two images.

    The score is the fraction of inliers after a RANSAC similarity transform;
    it is supporting evidence, not a watermark proof.
    """
    try:
        from skimage.color import rgb2gray
        from skimage.feature import ORB, match_descriptors
        from skimage.measure import ransac
        from skimage.transform import SimilarityTransform
    except ImportError:  # pragma: no cover
        return {"score": None, "note": "scikit-image tidak tersedia"}

    a = _prepare(rgb_a)
    b = _prepare(rgb_b)
    gray_a = rgb2gray(a)
    gray_b = rgb2gray(b)
    orb = ORB(n_keypoints=700, fast_threshold=0.05)
    try:
        orb.detect_and_extract(gray_a)
        kp_a, desc_a = orb.keypoints, orb.descriptors
        orb.detect_and_extract(gray_b)
        kp_b, desc_b = orb.keypoints, orb.descriptors
    except (RuntimeError, ValueError, IndexError) as exc:
        return {"score": 0.0, "note": f"ORB gagal: {exc}"}

    if desc_a is None or desc_b is None or len(kp_a) < 8 or len(kp_b) < 8:
        return {"score": 0.0, "keypoints": [int(len(kp_a)), int(len(kp_b))]}

    matches = match_descriptors(desc_a, desc_b, cross_check=True, max_ratio=0.8)
    if matches is None or len(matches) < 6:
        return {
            "score": 0.0,
            "keypoints": [int(len(kp_a)), int(len(kp_b))],
            "matches": 0 if matches is None else int(len(matches)),
        }

    src = kp_a[matches[:, 0]][:, ::-1]
    dst = kp_b[matches[:, 1]][:, ::-1]
    inliers = 0
    try:
        model, inlier_mask = ransac(
            (src, dst),
            SimilarityTransform,
            min_samples=2,
            residual_threshold=3.0,
            max_trials=300,
            rng=0,
        )
        if model is not None and inlier_mask is not None:
            inliers = int(np.sum(inlier_mask))
    except Exception:
        inliers = 0
    denom = max(1, min(len(kp_a), len(kp_b)))
    return {
        "score": round(inliers / denom, 4),
        "matches": int(len(matches)),
        "inliers": inliers,
        "keypoints": [int(len(kp_a)), int(len(kp_b))],
    }


def orb_similarity_files(path_a: str | Path, path_b: str | Path) -> dict:
    try:
        rgb_a, _ = load_rgb(path_a)
        rgb_b, _ = load_rgb(path_b)
    except Exception as exc:
        return {"score": None, "note": str(exc)}
    return orb_similarity(rgb_a, rgb_b)
