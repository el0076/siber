from pathlib import Path

import numpy as np
import pytest

from siber.config import resolve_paths
from siber.phash import phash_hex
from siber.registry import Registry, RegistryError, initialize_project


@pytest.fixture()
def project(tmp_path):
    paths = resolve_paths(tmp_path / ".siber")
    initialize_project(paths)
    return Registry(paths)


def test_owner_and_asset(project):
    owner, created = project.add_owner("Brand A", "a@example.com")
    assert created
    owner2, created2 = project.add_owner("Brand A")
    assert not created2 and owner2.id == owner.id

    asset = project.add_asset(
        owner.id,
        sha256="a" * 64,
        phash=f"{0x1234567890ABCDEF:016x}",
        width=800,
        height=600,
        filename="/tmp/a.jpg",
    )
    assert 0 <= asset.code < 1 << 32
    assert project.verify_signature(asset)

    again = project.get_asset_by_code(asset.code)
    assert again is not None and again.id == asset.id


def test_tampered_signature_invalid(project):
    owner, _ = project.add_owner("Brand B")
    asset = project.add_asset(
        owner.id,
        sha256="b" * 64,
        phash=f"{0x0F0F0F0F0F0F0F0F:016x}",
        width=100,
        height=100,
    )
    object.__setattr__(asset, "code", asset.code ^ 1)
    assert project.verify_signature(asset) is False


def test_nearest_codes(project):
    owner, _ = project.add_owner("Brand C")
    asset = project.add_asset(
        owner.id,
        sha256="c" * 64,
        phash=f"{0xAAAAAAAAAAAAAAAA:016x}",
        width=100,
        height=100,
    )
    near = project.nearest_codes(asset.code ^ 0b11, max_hamming=3)
    assert near and near[0][0].id == asset.id and near[0][1] == 2


def test_phash_similarity():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    from PIL import Image

    resized = np.asarray(
        Image.fromarray(base).resize((128, 128), Image.Resampling.BICUBIC)
    )
    a = int(phash_hex(base), 16)
    b = int(phash_hex(resized), 16)
    assert (a ^ b).bit_count() <= 8
