import numpy as np
import pytest
from PIL import Image

from siber.config import resolve_paths
from siber.engines.wam_engine import WAMEngine
from siber.samples import generate_samples


def _available() -> bool:
    try:
        engine = WAMEngine(resolve_paths())
        return engine.available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="onnxruntime/model WAM tidak tersedia",
)


def test_wam_roundtrip(tmp_path):
    path = generate_samples(tmp_path, size=512)[1]
    rgb = np.asarray(Image.open(path).convert("RGB"))
    engine = WAMEngine(resolve_paths())
    code = 0x12345678
    embedded = engine.embed(rgb, code, strength="medium")
    extracted = engine.extract(embedded.image)
    assert extracted.payload_valid
    assert extracted.code is not None
    assert (extracted.code ^ code).bit_count() <= 2
