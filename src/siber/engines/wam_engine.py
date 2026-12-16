"""WAM (Watermark Anything Model) engine using ONNX Runtime.

The MIT-licensed WAM checkpoint is run through the ONNX export published by
neptun-org.  WAM embeds 32 bits and is particularly robust to crops and
geometric transformations, which complements the classic block watermark.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve

from ..codec import int_to_bits
from ..config import MODEL_FILES, ProjectPaths, resolve_paths
from .base import EmbedResult, ExtractResult

WAM_RES = 256
WAM_BITS = 32

# WAM is trained on ImageNet-normalized inputs (see
# watermark_anything/data/transforms.py).  This is *not* [-1, 1].
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# The official JND attenuation (configs/attenuation.yaml: jnd_1_3_blue).
# scipy.ndimage.convolve flips the kernel, but all three kernels are
# symmetric or used through a squared norm, so the result matches Conv2d.
_KERNEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
_KERNEL_Y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)
_KERNEL_LUM = np.array(
    [
        [1, 1, 1, 1, 1],
        [1, 2, 2, 2, 1],
        [1, 2, 0, 2, 1],
        [1, 2, 2, 2, 1],
        [1, 1, 1, 1, 1],
    ],
    dtype=np.float32,
)

# Scaling of the JND-weighted signal.  The official default is 2.0, but the
# ONNX embedder emits a near-binary delta; with the JND attenuation, 0.35 keeps
# PSNR around 42 dB / SSIM around 0.99 on typical product photos while
# remaining robust to JPEG, resize, and light crops.  Strength can be overridden.
WAM_STRENGTH = {"low": 0.25, "medium": 0.35, "high": 0.50}
DEFAULT_SCALING = 0.35

# The detector resizes every input to 256x256.  A crop or resize changes the
# resampling phase and can flip several message bits.  Reflected paddings give
# phase diversity; a single "most confident" variant is not reliable because a
# wrong phase can still look confident.  Instead the three most confident
# variants vote per bit (majority).  Sixteen even paddings up to 30 px cover
# the phases seen on combined crop+resize+JPEG attacks.
WAM_TTA_PADS = tuple(range(0, 32, 2))
WAM_TTA_VOTES = 3


def _to_model_input(rgb: np.ndarray, resample=Image.Resampling.BILINEAR) -> np.ndarray:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    image = image.resize((WAM_RES, WAM_RES), resample)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))[None, ...]


def _from_normalized(work: np.ndarray) -> np.ndarray:
    out = (work * IMAGENET_STD + IMAGENET_MEAN) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _jnd_heatmap(rgb: np.ndarray) -> np.ndarray:
    """Just-noticeable-difference map, shape H×W×3, values in 0..1."""
    pixels = np.asarray(rgb, dtype=np.float32)[..., :3]
    luminance = 0.299 * pixels[..., 0] + 0.587 * pixels[..., 1] + 0.114 * pixels[..., 2]
    la = convolve(luminance, _KERNEL_LUM, mode="constant", cval=0.0) / 32.0
    low = la <= 127.0
    la = np.where(
        low,
        17.0 * (1.0 - np.sqrt(np.maximum(la, 0.0) / 127.0 + 1e-5)),
        3.0 / 128.0 * (la - 127.0) + 3.0,
    )
    grad_x = convolve(luminance, _KERNEL_X, mode="constant", cval=0.0)
    grad_y = convolve(luminance, _KERNEL_Y, mode="constant", cval=0.0)
    cm = np.sqrt(grad_x**2 + grad_y**2)
    cm = 16.0 * cm**2.4 / (cm**2 + 26.0**2)
    heat = np.clip(la + cm - 0.3 * np.minimum(la, cm), 0.0, None) / 255.0
    return np.stack([heat * 0.5, heat * 0.5, heat], axis=-1)


def _attenuate(rgb: np.ndarray, watermarked_normalized: np.ndarray) -> np.ndarray:
    """Apply the official JND attenuation in normalized model space."""
    original = np.asarray(rgb, dtype=np.float32)[..., :3] / 255.0
    candidate = watermarked_normalized * IMAGENET_STD + IMAGENET_MEAN
    heat = _jnd_heatmap(rgb)
    attenuated = original + heat * (candidate - original)
    return (attenuated - IMAGENET_MEAN) / IMAGENET_STD


def _pad_for_tta(rgb: np.ndarray, pad: int) -> np.ndarray:
    if pad <= 0:
        return rgb
    limit = min(rgb.shape[0], rgb.shape[1]) - 1
    pad = min(int(pad), max(0, limit))
    if pad <= 0:
        return rgb
    return np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")


def _decode_preds(preds: np.ndarray) -> dict:
    """Decode the 33-channel detector output into a 32-bit message."""
    if preds.ndim != 4 or preds.shape[1] != WAM_BITS + 1:
        raise RuntimeError(f"output detector WAM tidak dikenal: {preds.shape}")
    mask_logits = preds[0, 0].astype(np.float64)
    # Stable sigmoid (avoids overflow on saturated mask logits).
    mask = 0.5 * (1.0 + np.tanh(0.5 * mask_logits))
    bit_logits = preds[0, 1:].astype(np.float64)

    selected = mask > 0.5
    selected_fraction = float(selected.mean())
    if selected.sum() >= 64:
        # Official WAM "semihard" decoding: average logits over the
        # confidently detected region, then threshold.
        msg_logits = bit_logits[:, selected].mean(axis=1)
        pos = (bit_logits[:, selected] > 0.0).mean(axis=1)
    else:
        weights = mask
        total = float(weights.sum())
        if total < 1e-6:
            weights = np.ones_like(mask)
            total = float(weights.sum())
        msg_logits = (bit_logits * weights[None, ...]).sum(axis=(1, 2)) / total
        pos = ((bit_logits > 0) * weights[None, ...]).sum(axis=(1, 2)) / total

    agreement = np.maximum(pos, 1.0 - pos)  # 0.5 .. 1.0
    bit_confidence = float(np.clip((agreement.mean() - 0.5) * 2.0, 0.0, 1.0))
    bits = (msg_logits > 0.0).astype(np.uint8)
    return {
        "mask": float(mask.mean()),
        "selected_fraction": selected_fraction,
        "msg_logits": msg_logits,
        "pos": pos,
        "bits": bits,
        "code": int("".join(str(int(bit)) for bit in bits), 2),
        "bit_confidence": bit_confidence,
        # Mean absolute logit is a robust "is this variant in sync?" score.
        "confidence": float(np.abs(msg_logits).mean()),
    }


class WAMUnavailable(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_status(paths: ProjectPaths) -> dict[str, dict]:
    status = {}
    for name, meta in MODEL_FILES.items():
        path = paths.models_dir / name
        info = {
            "path": str(path),
            "exists": path.exists(),
            "size_ok": path.exists() and path.stat().st_size == meta["size"],
            "sha_ok": False,
            "installed": False,
        }
        if path.exists() and info["size_ok"]:
            try:
                info["sha_ok"] = _sha256(path) == meta["sha256"]
            except OSError:
                info["sha_ok"] = False
        info["installed"] = bool(info["size_ok"] and info["sha_ok"])
        status[name] = info
    return status


def models_installed(paths: ProjectPaths, *, verify_hashes: bool = False) -> bool:
    """Check that both model files are present.

    Hash verification is intentionally not repeated on every call because the
    detector is ~374 MB.  ``siber models install`` verifies the SHA-256 once.
    """
    for name, meta in MODEL_FILES.items():
        path = paths.models_dir / name
        if not path.exists() or path.stat().st_size != meta["size"]:
            return False
        if verify_hashes and _sha256(path) != meta["sha256"]:
            return False
    return True


def install_models(
    paths: ProjectPaths | None = None,
    *,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, dict]:
    paths = paths or resolve_paths()
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    for name, meta in MODEL_FILES.items():
        dest = paths.models_dir / name
        if (
            not force
            and dest.exists()
            and dest.stat().st_size == meta["size"]
            and _sha256(dest) == meta["sha256"]
        ):
            if verbose:
                print(f"[wam] {name}: sudah terpasang")
            continue
        part = dest.with_suffix(dest.suffix + ".part")
        if part.exists():
            part.unlink()
        if verbose:
            print(f"[wam] mengunduh {name} ({meta['size'] / 1e6:.1f} MB)...")
        try:
            _download(meta["url"], part, meta["size"], verbose=verbose)
            if part.stat().st_size != meta["size"]:
                raise RuntimeError("ukuran file tidak sesuai")
            digest = _sha256(part)
            if digest != meta["sha256"]:
                raise RuntimeError(
                    f"sha256 tidak cocok: {digest} != {meta['sha256']}"
                )
            part.replace(dest)
        except Exception:
            if part.exists():
                part.unlink()
            raise
        if verbose:
            print(f"[wam] {name}: OK")
    return model_status(paths)


def _download(url: str, dest: Path, expected: int, verbose: bool = True) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "siber/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response, open(dest, "wb") as out:
        total = int(response.headers.get("Content-Length") or expected)
        done = 0
        last_reported = -1
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if verbose:
                percent = int(done * 100 / max(1, total))
                if percent >= last_reported + 5:
                    last_reported = percent
                    print(f"  {percent:3d}%  {done / 1e6:6.1f}/{total / 1e6:.1f} MB")
                    sys.stdout.flush()


class WAMEngine:
    name = "wam"

    def __init__(self, paths: ProjectPaths | None = None):
        self.paths = paths or resolve_paths()
        self._embed = None
        self._detect = None

    def available(self) -> bool:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return False
        return models_installed(self.paths)

    def _session(self, kind: str):
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise WAMUnavailable(
                "onnxruntime tidak terpasang. Jalankan `pip install siber[wam]`."
            ) from exc
        if kind == "embed":
            if self._embed is None:
                path = self.paths.models_dir / "wam-mit-embedder.onnx"
                if not path.exists():
                    raise WAMUnavailable(
                        "model WAM belum ada. Jalankan `siber models install`."
                    )
                options = ort.SessionOptions()
                options.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) - 1))
                self._embed = ort.InferenceSession(
                    str(path), sess_options=options, providers=["CPUExecutionProvider"]
                )
            return self._embed
        if self._detect is None:
            path = self.paths.models_dir / "wam-mit-detector.onnx"
            if not path.exists():
                raise WAMUnavailable(
                    "model WAM belum ada. Jalankan `siber models install`."
                )
            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) - 1))
            self._detect = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        return self._detect

    def embed(
        self,
        rgb: np.ndarray,
        code: int,
        key: bytes | None = None,
        *,
        strength: str | float = "medium",
    ) -> EmbedResult:
        if isinstance(strength, (int, float)):
            scaling = float(strength)
        else:
            scaling = WAM_STRENGTH.get(str(strength), DEFAULT_SCALING)
        bits = int_to_bits(code, WAM_BITS).astype(np.float32)[None, :]
        session = self._session("embed")
        input_names = [item.name for item in session.get_inputs()]
        feeds = {}
        for name in input_names:
            if "message" in name.lower() or "msg" in name.lower():
                feeds[name] = bits
            else:
                feeds[name] = _to_model_input(rgb)
        delta = session.run(None, feeds)[0]
        if delta.ndim != 4 or delta.shape[1] != 3:
            raise RuntimeError(f"output embedder WAM tidak dikenal: {delta.shape}")
        delta = np.transpose(delta[0], (1, 2, 0))  # H,W,3 in normalized units

        h, w = rgb.shape[:2]
        if (h, w) != (WAM_RES, WAM_RES):
            delta = np.stack(
                [
                    np.asarray(
                        Image.fromarray(delta[..., c].astype(np.float32), mode="F").resize(
                            (w, h), Image.Resampling.BILINEAR
                        )
                    )
                    for c in range(3)
                ],
                axis=-1,
            )
        base = (np.asarray(rgb, dtype=np.float32)[..., :3] / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        work = _attenuate(rgb, base + scaling * delta)
        out = _from_normalized(work)
        return EmbedResult(
            image=out,
            engine=self.name,
            params={
                "resolution": WAM_RES,
                "message_bits": WAM_BITS,
                "scaling_w": scaling,
                "normalization": "imagenet",
                "attenuation": "jnd_1_3_blue",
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
        session = self._session("detect")
        input_name = session.get_inputs()[0].name
        variants = []
        for pad in WAM_TTA_PADS:
            candidate = _pad_for_tta(rgb, pad)
            preds = session.run(None, {input_name: _to_model_input(candidate)})[0]
            decoded = _decode_preds(preds)
            decoded["pad"] = pad
            variants.append(decoded)

        # Majority vote over the three most confident phase variants.  A wrong
        # resampling phase can produce a confident but wrong 32-bit code, so
        # one variant is not enough; three independent phases agree reliably.
        ranked = sorted(variants, key=lambda item: item["confidence"], reverse=True)
        top = ranked[:WAM_TTA_VOTES]
        votes = np.stack([item["bits"] for item in top]).astype(np.float64).mean(axis=0)
        bits = (votes > 0.5).astype(np.uint8)
        msg_logits = np.mean([item["msg_logits"] for item in top], axis=0)
        detection_score = float(np.mean([item["mask"] for item in top]))
        selected_fraction = float(np.mean([item["selected_fraction"] for item in top]))

        agreement = np.maximum(votes, 1.0 - votes)  # 0.5 .. 1.0
        bit_confidence = float(np.clip((agreement.mean() - 0.5) * 2.0, 0.0, 1.0))

        # 0.0 is the decision boundary of the trained BCE logits.  The
        # official demo thresholds at 0.5; 0.0 is slightly more robust to
        # compression while keeping clean images stable.
        bits_official = (msg_logits > 0.5).astype(np.uint8)
        code = int("".join(str(int(b)) for b in bits), 2)
        code_official = int("".join(str(int(b)) for b in bits_official), 2)

        return ExtractResult(
            engine=self.name,
            code=code,
            bits=bits,
            bit_confidence=bit_confidence,
            payload_valid=bool(
                detection_score >= 0.10
                and selected_fraction >= 0.01
                and bits.size == WAM_BITS
            ),
            note=(
                f"deteksi={detection_score:.3f}, area={selected_fraction:.3f}, "
                f"konsistensi bit={bit_confidence:.3f}, "
                f"vote_pad={','.join(str(item['pad']) for item in top)}"
            ),
            detection_score=detection_score,
            details={
                "message_logits": [round(float(v), 4) for v in msg_logits],
                "mask_mean": detection_score,
                "selected_fraction": selected_fraction,
                "code_threshold_0.5": f"0x{code_official:08X}",
                "tta_vote_pads": [item["pad"] for item in top],
                "tta": [
                    {
                        "pad": item["pad"],
                        "code": f"0x{item['code']:08X}",
                        "detection": round(item["mask"], 4),
                        "confidence": round(item["confidence"], 3),
                    }
                    for item in variants
                ],
                "resolution": WAM_RES,
            },
        )
