import io

import numpy as np
import pytest
from PIL import Image

from siber.codec import encode_frame
from siber.metrics import psnr, ssim
from siber.samples import generate_samples
from siber.transforms import embed_classic, extract_classic

CODE = 0x5A17C0DE
KEY = b"test-key-0123456789"


def _jpeg(rgb, quality):
    image = Image.fromarray(rgb)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=0)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("RGB"))


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    path = generate_samples(tmp_path_factory.mktemp("samples"), size=640)[0]
    return np.asarray(Image.open(path).convert("RGB"))


@pytest.fixture(scope="module")
def watermarked(sample):
    bits = encode_frame(CODE)
    image, info = embed_classic(sample, bits, KEY, step=100.0)
    return image, info


def test_quality(watermarked, sample):
    image, _ = watermarked
    assert image.shape == sample.shape
    assert psnr(sample, image) > 40.0
    assert ssim(sample, image) > 0.99


def test_clean_roundtrip(watermarked):
    image, info = watermarked
    best, _ = extract_classic(image, KEY, step=100.0, level=info.level)
    assert best is not None
    assert best.decode.code == CODE


def test_jpeg_roundtrip(watermarked):
    image, info = watermarked
    attacked = _jpeg(image, 70)
    best, _ = extract_classic(attacked, KEY, step=100.0, level=info.level)
    assert best is not None
    assert best.decode.code == CODE


def test_crop_roundtrip(watermarked):
    image, info = watermarked
    h, w = image.shape[:2]
    cut = int(min(h, w) * 0.05)
    attacked = image[cut:-cut, cut:-cut]
    best, _ = extract_classic(attacked, KEY, step=100.0, level=info.level)
    assert best is not None
    assert best.decode.code == CODE


def test_resize_roundtrip(watermarked):
    image, info = watermarked
    resized = np.asarray(
        Image.fromarray(image).resize((480, 480), Image.Resampling.BICUBIC)
    )
    best, _ = extract_classic(
        resized, KEY, step=100.0, level=info.level, target_size=(640, 640)
    )
    assert best is not None
    assert best.decode.code == CODE


def test_sparse_grid_low_contrast():
    """Regression: an 11x11 block grid used to leave 96-bit frame slots empty.

    Every block decoded its own bit correctly, yet the vote produced a garbage
    frame because slots with no block read as constant 0.
    """
    rng = np.random.default_rng(11)
    rgb = rng.integers(60, 220, (360, 360, 3), dtype=np.uint8)
    for code in (0xCFBEC2F8, 0x15ED1A93, 0x3C9F9D05, 0x2DEFD3F5):
        image, info = embed_classic(rgb, encode_frame(code), KEY, step=100.0)
        assert info.block_rows * info.block_cols >= 96
        best, _ = extract_classic(image, KEY, step=100.0, level=info.level)
        assert best is not None, f"frame tidak terbaca untuk kode 0x{code:08X}"
        assert best.decode.code == code
