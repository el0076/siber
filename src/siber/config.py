"""Project paths, configuration and key management."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ENGINE = "classic"
DEFAULT_STRENGTH = "medium"
STRENGTH_STEPS = {"low": 64.0, "medium": 100.0, "high": 150.0}

MODEL_FILES = {
    "wam-mit-embedder.onnx": {
        "url": "https://huggingface.co/neptun-org/wam-onnx/resolve/main/wam-mit-embedder.onnx",
        "sha256": "dd5bd74f1e8c02fce8d3bb1d964aec3b314868a31ffdad0daee1885b3da61eb5",
        "size": 4_608_338,
    },
    "wam-mit-detector.onnx": {
        "url": "https://huggingface.co/neptun-org/wam-onnx/resolve/main/wam-mit-detector.onnx",
        "sha256": "022cd9d33b9f8ac1edb1ab22f36299f5aae5811b0303ea581079c85f16927cf0",
        "size": 373_825_798,
    },
}


class ConfigError(RuntimeError):
    """Raised when the project registry has not been initialised."""


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def db(self) -> Path:
        return self.root / "registry.db"

    @property
    def config(self) -> Path:
        return self.root / "config.json"

    @property
    def keys_dir(self) -> Path:
        return self.root / "keys"

    @property
    def private_key(self) -> Path:
        return self.keys_dir / "registry_ed25519.pem"

    @property
    def public_key(self) -> Path:
        return self.keys_dir / "registry_ed25519.pub.pem"

    @property
    def watermark_key(self) -> Path:
        return self.keys_dir / "watermark.key"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def initialized(self) -> bool:
        return self.db.exists() and self.private_key.exists()


def resolve_paths(root: str | Path | None = None) -> ProjectPaths:
    if root is not None:
        return ProjectPaths(Path(root).expanduser().resolve())
    env = os.environ.get("SIBER_HOME")
    if env:
        return ProjectPaths(Path(env).expanduser().resolve())
    return ProjectPaths((Path.cwd() / ".siber").resolve())


def require_project(root: str | Path | None = None) -> ProjectPaths:
    paths = resolve_paths(root)
    if not paths.initialized:
        raise ConfigError(
            f"Proyek belum diinisialisasi di {paths.root}. Jalankan `siber init` dahulu."
        )
    return paths


def load_config(paths: ProjectPaths) -> dict:
    if not paths.config.exists():
        return {"default_engine": DEFAULT_ENGINE, "default_strength": DEFAULT_STRENGTH}
    try:
        data = json.loads(paths.config.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"default_engine": DEFAULT_ENGINE, "default_strength": DEFAULT_STRENGTH}
    data.setdefault("default_engine", DEFAULT_ENGINE)
    data.setdefault("default_strength", DEFAULT_STRENGTH)
    return data


def save_config(paths: ProjectPaths, config: dict) -> None:
    paths.config.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def watermark_key_bytes(paths: ProjectPaths, passphrase: str | None = None) -> bytes:
    """Return the project watermark key, or derive one from a passphrase."""
    if passphrase:
        return hashlib.blake2b(passphrase.encode("utf-8"), digest_size=32).digest()
    try:
        key = paths.watermark_key.read_bytes()
        if len(key) >= 16:
            return key[:32]
    except OSError:
        pass
    raise ConfigError(
        "Kunci watermark tidak ditemukan. Jalankan `siber init` atau gunakan `--key`."
    )
