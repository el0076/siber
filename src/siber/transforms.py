"""Classic DWT–DCT–SVD watermarking primitives.

Design notes
------------
* Watermark bits live in the second singular value of 8×8 DCT blocks of the
  level-1/2 Haar LL subband.  QIM (quantization index modulation) sets that
  value to an even/odd multiple of ``step``.
* The payload mapping is ``(col + row * stride) % payload_len``.  This makes
  the mapping invariant to a global shift caused by cropping: a crop only
  rotates the payload phase, which extraction searches cheaply.
* No per-block random dither is used, because a dither keyed by block index
  would break under cropping.  The project key selects ``stride`` and the
  registry provides the actual ownership proof.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pywt
from PIL import Image
from scipy.fft import dctn, idctn

from .codec import FRAME_BITS, DecodeResult, decode_frame_soft

BLOCK = 8
SVD_INDEX = 0
DEFAULT_STEP = 100.0
DEFAULT_LEVEL = 2


def _rgb_luma(rgb: np.ndarray) -> np.ndarray:
    """BT.601 luma without a lossy YCbCr round-trip."""
    arr = np.asarray(rgb, dtype=np.float32)
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def _apply_luma_delta(
    rgb: np.ndarray, luma_old: np.ndarray, luma_new: np.ndarray
) -> np.ndarray:
    delta = (luma_new - luma_old)[..., None]
    out = np.asarray(rgb, dtype=np.float32) + delta
    return np.clip(out, 0, 255).astype(np.uint8)


class ClassicError(RuntimeError):
    """Raised when the classic engine cannot embed/extract."""


@dataclass
class ClassicEmbedInfo:
    level: int
    step: float
    stride: int
    block_rows: int
    block_cols: int
    frame_bits: int
    redundancy: float


@dataclass
class ClassicExtractInfo:
    level: int
    step: float
    offset: tuple[int, int]
    phase: int
    confidence: float
    decode: DecodeResult
    scales: tuple[float, ...] = (1.0,)
    gain: float = 1.0


def _stride_from_key(key: bytes, nbits: int) -> int:
    digest = hashlib.blake2b(key or b"siber", digest_size=8).digest()
    value = int.from_bytes(digest, "big") % nbits
    for candidate in range(value, value + nbits):
        s = candidate % nbits
        if math.gcd(s, nbits) == 1:
            return s
    return 1


def _payload_index(row: int, col: int, stride: int, nbits: int) -> int:
    """Map a block to a payload slot.

    ``col + row * stride`` keeps the payload a cyclic shift of itself when the
    image is cropped (both the block offset and a smaller grid only move the
    phase), which is what the phase search in :func:`extract_classic` relies on.
    The stride is chosen so that every slot receives at least one block.
    """
    return (col + row * stride) % nbits


def _covers(stride: int, nbits: int, rows: int, cols: int) -> bool:
    """True when the block grid fills every payload slot at least once."""
    if rows * cols < nbits:
        return False
    used = {(col + row * stride) % nbits for row in range(rows) for col in range(cols)}
    return len(used) == nbits


def _stride_candidates(
    key: bytes, nbits: int, rows: int, cols: int, limit: int = 3
) -> list[int]:
    """Key-derived stride first, then fallbacks that cover small grids.

    A sparse grid (for example 11×11 blocks for a 96-bit frame) can leave slots
    empty for some strides; those slots used to read as constant 0 bits, which
    corrupted the frame even though every block decoded correctly.
    """
    base = _stride_from_key(key, nbits)
    out = [base] if _covers(base, nbits, rows, cols) else []
    for stride in range(1, nbits):
        if len(out) >= limit:
            break
        if stride in out or not _covers(stride, nbits, rows, cols):
            continue
        out.append(stride)
    return out or [base]


def _qim_bit(singular_value: float, step: float) -> tuple[int, float]:
    """Decode one QIM sample -> (bit, reliability 0..1)."""
    r = singular_value / step
    k = int(round(r))
    bit = k & 1
    confidence = max(0.0, 1.0 - 2.0 * abs(r - k))
    return bit, float(confidence)


def _qim_set(
    singular_value: float, bit: int, step: float, *, snap: bool = False
) -> float:
    """Return the nearest lattice value whose index parity equals ``bit``.

    With ``snap`` the value is always moved onto the lattice point, even when
    the parity already matches.  Rounding the watermarked image to uint8 moves
    S0 by up to ~0.3·step, so a correction pass needs to pull it back instead
    of leaving a value that only happens to have the right parity.
    """
    r = singular_value / step
    k = int(round(r))
    if (k & 1) != int(bit):
        down = k - 1
        up = k + 1
        k = down if abs(r - down) <= abs(r - up) else up
    elif not snap:
        return max(0.0, singular_value)
    return max(0.0, k * step)


def choose_level(height: int, width: int, nbits: int = FRAME_BITS) -> int:
    """Pick a DWT level with enough 8×8 LL blocks for the payload."""
    for level in (2, 1):
        bh = (height + (1 << level) - 1) // (1 << level)
        bw = (width + (1 << level) - 1) // (1 << level)
        if (bh // BLOCK) * (bw // BLOCK) >= nbits:
            return level
    raise ClassicError(
        "Gambar terlalu kecil untuk watermark klasik. Minimal sekitar 170×170 piksel."
    )


def _wavedec(y: np.ndarray, level: int):
    return pywt.wavedec2(y, "haar", level=level, mode="periodization")


def _qim_blocks(
    ll: np.ndarray,
    bits: np.ndarray,
    stride: int,
    step: float,
    *,
    snap: bool,
) -> np.ndarray:
    """Quantise S0 of every LL block to the lattice slot for its payload bit."""
    out = ll.copy()
    rows = ll.shape[0] // BLOCK
    cols = ll.shape[1] // BLOCK
    nbits = bits.size
    for r in range(rows):
        for c in range(cols):
            bit = int(bits[_payload_index(r, c, stride, nbits)])
            y0, x0 = r * BLOCK, c * BLOCK
            block = out[y0 : y0 + BLOCK, x0 : x0 + BLOCK]
            coeff = dctn(block, norm="ortho")
            u, s, vt = np.linalg.svd(coeff)
            s = s.copy()
            s[SVD_INDEX] = _qim_set(float(s[SVD_INDEX]), bit, step, snap=snap)
            out[y0 : y0 + BLOCK, x0 : x0 + BLOCK] = idctn(
                u @ np.diag(s) @ vt, norm="ortho"
            )
    return out


def _roundtrip(
    base: np.ndarray, ll: np.ndarray, level: int, shape: tuple[int, int]
) -> np.ndarray:
    """Rebuild a uint8 image from modified LL coefficients of ``base``."""
    h, w = shape
    y = _rgb_luma(base)
    coeffs = _wavedec(y, level)
    coeffs[0] = ll
    y_new = pywt.waverec2(coeffs, "haar", mode="periodization")[:h, :w]
    return _apply_luma_delta(base, y, y_new)


def embed_classic(
    rgb: np.ndarray,
    bits: np.ndarray,
    key: bytes,
    *,
    step: float = DEFAULT_STEP,
    level: int | None = None,
    passes: int = 2,
) -> tuple[np.ndarray, ClassicEmbedInfo]:
    """Embed a frame of bits into an RGB uint8 array.

    Rounding the watermarked image back to uint8 shifts each block's largest
    singular value by up to ~0.3·step, which is close to the QIM margin of
    0.5·step on low-contrast images and flips payload bits.  A second
    (``snap``) pass pulls every block back onto its lattice point.
    """
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("gambar harus RGB")
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    h, w = rgb.shape[:2]
    if level is None:
        level = choose_level(h, w, bits.size)

    ll = _wavedec(_rgb_luma(rgb[..., :3]), level)[0]
    rows = ll.shape[0] // BLOCK
    cols = ll.shape[1] // BLOCK
    if rows * cols < bits.size:
        raise ClassicError("blok LL tidak cukup untuk payload")
    stride = _stride_candidates(key, bits.size, rows, cols)[0]

    result = rgb[..., :3]
    for index in range(max(1, passes)):
        ll = _wavedec(_rgb_luma(result), level)[0]
        ll = _qim_blocks(ll, bits, stride, step, snap=index > 0)
        result = _roundtrip(result, ll, level, (h, w))

    info = ClassicEmbedInfo(
        level=level,
        step=float(step),
        stride=stride,
        block_rows=rows,
        block_cols=cols,
        frame_bits=bits.size,
        redundancy=(rows * cols) / bits.size,
    )
    return result, info


def _collect_samples(
    ll: np.ndarray,
    offset: tuple[int, int],
    stride: int,
    nbits: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Collect S0 values and payload indices for every block at an offset."""
    oy, ox = offset
    bh, bw = ll.shape
    rows = (bh - oy) // BLOCK
    cols = (bw - ox) // BLOCK
    if rows <= 0 or cols <= 0:
        return None
    values: list[float] = []
    indices: list[int] = []
    for r in range(rows):
        y0 = oy + r * BLOCK
        for c in range(cols):
            x0 = ox + c * BLOCK
            block = ll[y0 : y0 + BLOCK, x0 : x0 + BLOCK]
            coeff = dctn(block, norm="ortho")
            s = np.linalg.svd(coeff, compute_uv=False)
            values.append(float(s[SVD_INDEX]))
            indices.append(_payload_index(r, c, stride, nbits))
    return (
        np.asarray(values, dtype=np.float64),
        np.asarray(indices, dtype=np.int64),
    )


def _evidence_from_samples(
    values: np.ndarray,
    indices: np.ndarray,
    step: float,
    nbits: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """QIM-decode cached S0 samples for a given effective step."""
    r = values / step
    k = np.rint(r).astype(np.int64)
    bits = k & 1
    conf = np.maximum(0.0, 1.0 - 2.0 * np.abs(r - k))
    sums_one = np.bincount(
        indices[bits == 1], weights=conf[bits == 1], minlength=nbits
    )
    sums_zero = np.bincount(
        indices[bits == 0], weights=conf[bits == 0], minlength=nbits
    )
    return sums_one, sums_zero, float(conf.mean()) if conf.size else 0.0


def _collect_evidence(
    ll: np.ndarray,
    offset: tuple[int, int],
    stride: int,
    nbits: int,
    step: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    samples = _collect_samples(ll, offset, stride, nbits)
    if samples is None:
        return None
    values, indices = samples
    sums_one, sums_zero, _ = _evidence_from_samples(values, indices, step, nbits)
    return sums_one, sums_zero


# Global brightness changes scale every S0, which breaks QIM parity because S0
# is large (mostly the block DC).  The embedded S0 values cluster on multiples
# of ``step``; scanning gain factors on the cached S0 samples finds the
# effective step in a few milliseconds.
_GAIN_GRID = np.arange(0.65, 1.3501, 0.001)


def _estimate_gains(
    values: np.ndarray,
    indices: np.ndarray,
    step: float,
    nbits: int,
    *,
    top_k: int = 5,
    min_sep: float = 0.008,
) -> list[float]:
    scores = np.empty(_GAIN_GRID.size, dtype=np.float64)
    for i, gain in enumerate(_GAIN_GRID):
        _, _, scores[i] = _evidence_from_samples(
            values, indices, step * float(gain), nbits
        )
    order = np.argsort(scores)[::-1]
    selected: list[float] = []
    for i in order:
        gain = float(_GAIN_GRID[i])
        if abs(gain - 1.0) < 0.005:
            continue
        if any(abs(gain - existing) < min_sep for existing in selected):
            continue
        selected.append(gain)
        if len(selected) >= top_k:
            break
    return selected


def _decode_phase(
    sums_one: np.ndarray,
    sums_zero: np.ndarray,
    phase: int,
    max_flips: int = 4,
) -> tuple[DecodeResult, float, np.ndarray, np.ndarray]:
    one = np.roll(sums_one, phase)
    zero = np.roll(sums_zero, phase)
    total = one + zero
    bits = (one > zero).astype(np.uint8)
    conf = np.divide(
        np.abs(one - zero),
        total,
        out=np.zeros_like(total),
        where=total > 1e-9,
    )
    result = decode_frame_soft(bits, conf.astype(np.float32), max_flips=max_flips)
    score = float(conf.mean()) if conf.size else 0.0
    return result, score, bits, conf


def _resize_rgb(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize(
        size, Image.Resampling.LANCZOS
    )
    return np.asarray(image, dtype=np.uint8)


def extract_classic(
    rgb: np.ndarray,
    key: bytes,
    *,
    step: float | Iterable[float] = DEFAULT_STEP,
    level: int | None = None,
    offsets: Iterable[tuple[int, int]] | None = None,
    target_size: tuple[int, int] | None = None,
    try_scales: bool = True,
    max_flips: int = 4,
) -> tuple[ClassicExtractInfo | None, list[ClassicExtractInfo]]:
    """Blind extraction of a classic watermark.

    Returns ``(best_valid, candidates)``.  ``best_valid`` is None if no frame
    passes Reed–Solomon + CRC.
    """
    rgb = np.asarray(rgb, dtype=np.uint8)
    steps = [float(step)] if np.isscalar(step) else [float(s) for s in step]
    native_size = (rgb.shape[1], rgb.shape[0])

    scales: list[tuple[float, tuple[int, int] | None]] = [(1.0, None)]
    if target_size and tuple(target_size) != native_size and try_scales:
        scales.append(
            (
                float(target_size[0]) / native_size[0],
                (int(target_size[0]), int(target_size[1])),
            )
        )
    if try_scales and target_size is None and native_size[0] < 260:
        # small crops might benefit from a gentle upscale; keep it cheap
        scales.append((2.0, (native_size[0] * 2, native_size[1] * 2)))

    levels = [level] if level is not None else [2, 1]
    base_offsets = (
        list(offsets)
        if offsets is not None
        else [(oy, ox) for oy in range(0, BLOCK, 2) for ox in range(0, BLOCK, 2)]
    )

    candidates: list[ClassicExtractInfo] = []
    valid: list[ClassicExtractInfo] = []
    for scale, resize_to in scales:
        work = rgb if resize_to is None else _resize_rgb(rgb, resize_to)
        y = _rgb_luma(work[..., :3])
        for lvl in levels:
            try:
                ll = _wavedec(y, lvl)[0]
            except Exception:
                continue
            rows_l = ll.shape[0] // BLOCK
            cols_l = ll.shape[1] // BLOCK
            # Usually the key stride covers the grid, so this is a single pass;
            # sparse grids get extra candidates so no payload slot stays silent.
            for stride, offset in itertools.product(
                _stride_candidates(key, FRAME_BITS, rows_l, cols_l), base_offsets
            ):
                samples = _collect_samples(ll, offset, stride, FRAME_BITS)
                if samples is None:
                    continue
                values, indices = samples
                sums_one, sums_zero, _ = _evidence_from_samples(
                    values, indices, steps[0], FRAME_BITS
                )

                def hard_phases(one, zero, gain):
                    infos: list[ClassicExtractInfo] = []
                    scores: list[tuple[float, int]] = []
                    for phase in range(FRAME_BITS):
                        result, score, _, _ = _decode_phase(
                            one, zero, phase, max_flips=0
                        )
                        scores.append((score, phase))
                        if result.crc_ok and result.code is not None:
                            infos.append(
                                ClassicExtractInfo(
                                    level=lvl,
                                    step=steps[0],
                                    offset=offset,
                                    phase=phase,
                                    confidence=score,
                                    decode=result,
                                    scales=(scale,),
                                    gain=gain,
                                )
                            )
                            break  # a valid frame is enough; skip 95 phases
                    return infos, scores

                # A crop rotates the payload.  The phase cannot be identified
                # from per-bin confidence alone (every rotation looks
                # coherent), so try hard RS decoding for every phase first.
                found, phase_scores = hard_phases(sums_one, sums_zero, 1.0)
                if found:
                    valid.extend(found)
                    break

                # Brightness change scales S0 and breaks QIM parity.  Retry
                # hard decoding at the gains suggested by the QIM lattice
                # before paying for the flip search.
                gain_evidence: list[
                    tuple[float, np.ndarray, np.ndarray, list[tuple[float, int]]]
                ] = []
                for gain in _estimate_gains(values, indices, steps[0], FRAME_BITS):
                    one_g, zero_g, _ = _evidence_from_samples(
                        values, indices, steps[0] * gain, FRAME_BITS
                    )
                    found_g, scores_g = hard_phases(one_g, zero_g, gain)
                    if found_g:
                        valid.extend(found_g)
                        break
                    gain_evidence.append((gain, one_g, zero_g, scores_g))
                if valid:
                    break

                # If hard decoding failed everywhere, spend flips only on the
                # most coherent phases (and on the best alternate gain when
                # the image brightness clearly shifted).
                phase_scores.sort(reverse=True)
                flip_sets: list[
                    tuple[float, np.ndarray, np.ndarray, list[tuple[float, int]]]
                ] = [(1.0, sums_one, sums_zero, phase_scores)]
                if gain_evidence:
                    gain, one_g, zero_g, scores_g = gain_evidence[0]
                    if abs(gain - 1.0) >= 0.01:
                        scores_g.sort(reverse=True)
                        flip_sets.append((gain, one_g, zero_g, scores_g))
                for gain, one, zero, scores in flip_sets:
                    for score, phase in scores[:8]:
                        result, score2, _, _ = _decode_phase(
                            one, zero, phase, max_flips=max_flips
                        )
                        candidate = ClassicExtractInfo(
                            level=lvl,
                            step=steps[0],
                            offset=offset,
                            phase=phase,
                            confidence=score2,
                            decode=result,
                            scales=(scale,),
                            gain=gain,
                        )
                        candidates.append(candidate)
                        if result.crc_ok and result.code is not None:
                            valid.append(candidate)
                    if valid:
                        break
                if valid:
                    break
            if valid:
                break
        if valid:
            break

    if valid:
        valid.sort(key=lambda c: (c.confidence, -c.decode.attempts), reverse=True)
        return valid[0], candidates

    # No valid frame: try the other strength presets on the native image only.
    if len(steps) > 1:
        for alt in steps[1:]:
            best, extra = extract_classic(
                rgb,
                key,
                step=alt,
                level=level,
                offsets=base_offsets,
                target_size=target_size,
                try_scales=False,
                max_flips=max_flips,
            )
            candidates.extend(extra)
            if best is not None:
                return best, candidates
    return None, candidates
