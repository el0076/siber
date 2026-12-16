import numpy as np

from siber.codec import (
    FRAME_BITS,
    decode_frame_soft,
    encode_frame,
    int_to_bits,
    bits_to_int,
)


def test_int_bits_roundtrip():
    for value in (0, 1, 0x5A17C0DE, 0xFFFFFFFF):
        assert bits_to_int(int_to_bits(value)) == value


def test_frame_roundtrip_clean():
    code = 0x1234ABCD
    bits = encode_frame(code)
    assert bits.size == FRAME_BITS
    result = decode_frame_soft(bits)
    assert result.crc_ok is True
    assert result.code == code


def test_frame_roundtrip_with_bit_errors():
    code = 0x0BADF00D
    bits = encode_frame(code).copy()
    confidence = np.ones(FRAME_BITS)
    for idx in (0, 7, 19, 44, 90):
        bits[idx] ^= 1
        confidence[idx] = 0.01
    result = decode_frame_soft(bits, confidence)
    assert result.crc_ok is True
    assert result.code == code
