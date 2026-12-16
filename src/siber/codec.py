"""Payload framing, CRC and Reed–Solomon error correction.

The public payload is a 32-bit asset code.  The classic engine frames it as
``code(4) + crc16(2) + reed-solomon ecc(6)`` = 96 bits.  The WAM engine can
only carry 32 bits and relies on the registry for near-match verification.
"""

from __future__ import annotations

import binascii
import itertools
from dataclasses import dataclass, field

import numpy as np
import reedsolo

PAYLOAD_BITS = 32
CODE_BYTES = 4
CRC_BYTES = 2
ECC_BYTES = 6
DATA_BYTES = CODE_BYTES + CRC_BYTES
FRAME_BYTES = DATA_BYTES + ECC_BYTES
FRAME_BITS = FRAME_BYTES * 8

_RS = reedsolo.RSCodec(ECC_BYTES)


@dataclass
class DecodeResult:
    code: int | None
    crc_ok: bool
    confidence: float
    corrected_bytes: int = 0
    attempts: int = 0
    note: str = ""
    bits: np.ndarray = field(default_factory=lambda: np.zeros(FRAME_BITS, dtype=np.uint8))


def int_to_bits(value: int, nbits: int = 32) -> np.ndarray:
    if value < 0 or value >= 1 << nbits:
        raise ValueError(f"nilai {value} tidak muat dalam {nbits} bit")
    return np.array(
        [(value >> (nbits - 1 - i)) & 1 for i in range(nbits)], dtype=np.uint8
    )


def bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for bit in np.asarray(bits, dtype=np.uint8).ravel():
        value = (value << 1) | int(bit & 1)
    return value


def crc16(payload: bytes) -> int:
    return binascii.crc_hqx(payload, 0xFFFF)


def encode_frame(code: int) -> np.ndarray:
    """Encode a 32-bit asset code into the 96-bit classic frame."""
    header = int(code).to_bytes(CODE_BYTES, "big")
    crc = crc16(header).to_bytes(CRC_BYTES, "big")
    encoded = bytes(_RS.encode(header + crc))
    if len(encoded) != FRAME_BYTES:
        raise RuntimeError("panjang frame Reed–Solomon tidak sesuai")
    return np.unpackbits(np.frombuffer(encoded, dtype=np.uint8)).astype(np.uint8)


def _try_decode(bits: np.ndarray) -> tuple[int | None, bool, int]:
    packed = bytes(np.packbits(bits.astype(np.uint8)).tolist())
    try:
        decoded = _RS.decode(packed)
    except (reedsolo.ReedSolomonError, ValueError):
        return None, False, 0
    full = decoded[1]
    errata = decoded[2] if len(decoded) > 2 else []
    if full is None or len(full) < DATA_BYTES:
        return None, False, 0
    header = bytes(full[:CODE_BYTES])
    received_crc = int.from_bytes(bytes(full[CODE_BYTES:DATA_BYTES]), "big")
    if crc16(header) != received_crc:
        return None, False, len(errata or [])
    return int.from_bytes(header, "big"), True, len(errata or [])


def decode_frame_soft(
    bits: np.ndarray,
    confidence: np.ndarray | None = None,
    *,
    max_flips: int = 4,
    max_candidates: int = 400,
) -> DecodeResult:
    """Decode a 96-bit frame, trying RS and small flips of unreliable bits.

    ``confidence`` is a 0..1 reliability per bit.  When RS fails, combinations
    of the least reliable bits are flipped and decoding is retried.  This is a
    cheap form of soft-decision decoding.
    """
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    if bits.size != FRAME_BITS:
        raise ValueError(f"frame harus {FRAME_BITS} bit, bukan {bits.size}")
    if confidence is None:
        confidence = np.ones(FRAME_BITS, dtype=np.float32)
    confidence = np.clip(np.asarray(confidence, dtype=np.float32), 0.0, 1.0)

    attempts = 0
    code, ok, corrected = _try_decode(bits)
    attempts += 1
    if ok and code is not None:
        return DecodeResult(
            code=code,
            crc_ok=True,
            confidence=float(confidence.mean()),
            corrected_bytes=corrected,
            attempts=attempts,
            bits=bits.copy(),
        )

    order = np.argsort(confidence)  # least reliable first
    pool = order[: max(8, min(16, order.size))]
    for nflips in range(1, max_flips + 1):
        for combo in itertools.combinations(pool.tolist(), nflips):
            candidate = bits.copy()
            candidate[list(combo)] ^= 1
            code, ok, corrected = _try_decode(candidate)
            attempts += 1
            if ok and code is not None:
                return DecodeResult(
                    code=code,
                    crc_ok=True,
                    confidence=float(confidence.mean()),
                    corrected_bytes=corrected + nflips,
                    attempts=attempts,
                    note=f"soft-decode: {nflips} bit dibalik",
                    bits=candidate,
                )
            if attempts >= max_candidates:
                break
        if attempts >= max_candidates:
            break

    return DecodeResult(
        code=None,
        crc_ok=False,
        confidence=float(confidence.mean()),
        attempts=attempts,
        note="Reed–Solomon/CRC gagal",
        bits=bits.copy(),
    )


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    a = np.asarray(a, dtype=np.uint8).ravel()
    b = np.asarray(b, dtype=np.uint8).ravel()
    if a.size != b.size:
        raise ValueError("panjang bit berbeda")
    return int(np.count_nonzero(a != b))
