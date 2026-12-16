"""Classic DWT–DCT–SVD watermark engine."""

from __future__ import annotations

import numpy as np

from ..codec import FRAME_BITS, encode_frame, int_to_bits
from ..config import STRENGTH_STEPS
from ..transforms import (
    DEFAULT_STEP,
    ClassicError,
    embed_classic,
    extract_classic,
)
from .base import EmbedResult, ExtractResult


class ClassicEngine:
    name = "classic"

    def available(self) -> bool:
        return True

    def embed(
        self,
        rgb: np.ndarray,
        code: int,
        key: bytes | None = None,
        *,
        strength: str | float = "medium",
    ) -> EmbedResult:
        if isinstance(strength, (int, float)):
            step = float(strength)
        else:
            step = STRENGTH_STEPS.get(str(strength), DEFAULT_STEP)
        bits = encode_frame(code)
        image, info = embed_classic(rgb, bits, key or b"siber", step=step)
        return EmbedResult(
            image=image,
            engine=self.name,
            params={
                "level": info.level,
                "step": info.step,
                "stride": info.stride,
                "frame_bits": info.frame_bits,
                "blocks": [info.block_rows, info.block_cols],
                "redundancy": round(info.redundancy, 3),
            },
        )

    def extract(
        self,
        rgb: np.ndarray,
        key: bytes | None = None,
        *,
        params: dict | None = None,
        target_size: tuple[int, int] | None = None,
    ) -> ExtractResult:
        params = params or {}
        level = params.get("level")
        step = params.get("step")
        if step is None:
            steps = [DEFAULT_STEP, *STRENGTH_STEPS.values()]
        else:
            steps = [float(step), *[s for s in STRENGTH_STEPS.values() if s != step]]
        try:
            best, candidates = extract_classic(
                rgb,
                key or b"siber",
                step=steps,
                level=int(level) if level is not None else None,
                target_size=target_size,
            )
        except ClassicError as exc:
            return ExtractResult(
                engine=self.name,
                code=None,
                bits=None,
                bit_confidence=0.0,
                payload_valid=False,
                note=str(exc),
            )

        if best is not None:
            return ExtractResult(
                engine=self.name,
                code=best.decode.code,
                bits=best.decode.bits,
                bit_confidence=best.decode.confidence,
                payload_valid=True,
                note=best.decode.note or "CRC valid",
                details={
                    "level": best.level,
                    "step": best.step,
                    "gain": round(best.gain, 4),
                    "offset": list(best.offset),
                    "phase": best.phase,
                    "scale": best.scales[0],
                    "attempts": best.decode.attempts,
                    "candidates": len(candidates),
                },
            )

        top = sorted(candidates, key=lambda c: c.confidence, reverse=True)[:3]
        details = [
            {
                "level": c.level,
                "step": c.step,
                "gain": round(c.gain, 4),
                "offset": list(c.offset),
                "phase": c.phase,
                "confidence": round(c.confidence, 4),
                "note": c.decode.note,
            }
            for c in top
        ]
        best_bits = top[0].decode.bits if top else None
        return ExtractResult(
            engine=self.name,
            code=None,
            bits=best_bits,
            bit_confidence=top[0].confidence if top else 0.0,
            payload_valid=False,
            note="watermark klasik tidak dapat dipulihkan",
            details={"candidates": details},
        )


def code_bits(code: int) -> np.ndarray:
    return int_to_bits(code, 32)


__all__ = ["ClassicEngine", "FRAME_BITS", "code_bits"]
