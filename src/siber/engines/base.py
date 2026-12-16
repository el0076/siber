"""Common engine interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class EmbedResult:
    image: np.ndarray
    engine: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractResult:
    engine: str
    code: int | None
    bits: np.ndarray | None
    bit_confidence: float
    payload_valid: bool
    note: str = ""
    detection_score: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


class WatermarkEngine(Protocol):
    name: str

    def available(self) -> bool: ...

    def embed(
        self,
        rgb: np.ndarray,
        code: int,
        key: bytes | None = None,
        *,
        strength: str | float = "medium",
    ) -> EmbedResult: ...

    def extract(
        self,
        rgb: np.ndarray,
        key: bytes | None = None,
        *,
        params: dict[str, Any] | None = None,
        target_size: tuple[int, int] | None = None,
    ) -> ExtractResult: ...
