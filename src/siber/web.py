"""Local web UI for siber: register assets, embed, extract and verify.

Run with ``siber web`` (or ``python -m siber.web``).  Nothing is exposed to the
network by default: the server binds to 127.0.0.1 and reads/writes the same
``.siber`` project directory as the CLI.
"""

from __future__ import annotations

import secrets
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from .config import (
    ConfigError,
    ProjectPaths,
    STRENGTH_STEPS,
    DEFAULT_ENGINE,
    DEFAULT_STRENGTH,
    resolve_paths,
    watermark_key_bytes,
)
from .io_utils import load_rgb, save_rgb, sha256_file
from .metrics import psnr, ssim
from .phash import phash_hex
from .registry import Registry, RegistryError
from .verify import get_engine, verify_rgb

TEMPLATE_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ENGINE_CHOICES = (("classic", "classic"), ("wam", "wam"), ("both", "both"))

app = FastAPI(title="siber", docs_url=None, redoc_url=None, openapi_url=None)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _paths() -> ProjectPaths:
    return resolve_paths()


def _registry() -> Registry:
    paths = _paths()
    if not paths.initialized:
        raise RegistryError("Proyek belum diinisialisasi. Jalankan `siber init`.")
    return Registry(paths)


def _work_dir(name: str) -> Path:
    directory = _paths().root / "web" / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _key_bytes(paths: ProjectPaths) -> bytes:
    try:
        return watermark_key_bytes(paths)
    except ConfigError:
        return b"siber"


def _safe_suffix(upload: UploadFile) -> str:
    suffix = Path(upload.filename or "").suffix.lower()
    return suffix if suffix in ALLOWED_SUFFIXES else ".png"


def _read_upload(upload: UploadFile) -> tuple[Path, "object"]:
    """Persist an upload to the project's web/in directory and load it."""
    data = upload.file.read()
    if not data:
        raise ValueError("berkas kosong")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("berkas terlalu besar (maks 25 MB)")
    stem = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(4)}"
    path = _work_dir("in") / f"{stem}{_safe_suffix(upload)}"
    path.write_bytes(data)
    rgb, alpha = load_rgb(path)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("gambar harus RGB")
    return path, alpha, rgb  # type: ignore[return-value]


def _render(request: Request, name: str, **context) -> HTMLResponse:
    paths = _paths()
    base = {
        "request": request,
        "engine_choices": ENGINE_CHOICES,
        "strength_choices": tuple(STRENGTH_STEPS),
        "default_engine": DEFAULT_ENGINE,
        "default_strength": DEFAULT_STRENGTH,
        "initialized": paths.initialized,
        "project_root": str(paths.root),
    }
    base.update(context)
    return templates.TemplateResponse(request, name, base)


def _dashboard_context(notice: str | None = None, error: str | None = None) -> dict:
    paths = _paths()
    if not paths.initialized:
        return {"notice": notice, "error": error}
    registry = Registry(paths)
    return {
        "notice": notice,
        "error": error,
        "stats": registry.stats(),
        "owners": registry.list_owners(),
        "assets": registry.list_assets(),
    }


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return _render(request, "index.html", **_dashboard_context())


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True, "root": str(_paths().root)}


@app.get("/files/{folder}/{name}")
def files(folder: str, name: str) -> FileResponse:
    if folder not in ("in", "out"):
        raise FileNotFoundError(name)
    path = (_work_dir(folder) / Path(name).name).resolve()
    if not path.is_file():
        raise FileNotFoundError(name)
    return FileResponse(path, filename=path.name)


# ---------------------------------------------------------------------------
# actions
# ---------------------------------------------------------------------------
@app.post("/init")
def init_project() -> RedirectResponse:
    paths = _paths()
    if paths.initialized:
        return RedirectResponse(
            f"/?notice=Proyek+sudah+diinisialisasi+di+{paths.root}", status_code=303
        )
    from .registry import initialize_project

    initialize_project(paths)
    return RedirectResponse("/?notice=Proyek+berhasil+diinisialisasi", status_code=303)


@app.post("/owners", response_class=HTMLResponse)
def add_owner(
    request: Request,
    name: str = Form(...),
    contact: str | None = Form(None),
) -> HTMLResponse:
    registry = _registry()
    try:
        owner, created = registry.add_owner(name, (contact or "").strip() or None)
    except RegistryError as exc:
        return _render(request, "index.html", **_dashboard_context(error=str(exc)))
    notice = (
        f"Pemilik #{owner.id} {owner.name} ditambahkan"
        if created
        else f"Pemilik {owner.name} sudah ada (#{owner.id})"
    )
    return _render(request, "index.html", **_dashboard_context(notice=notice))


@app.post("/assets", response_class=HTMLResponse)
def add_asset(
    request: Request,
    owner: str = Form(...),
    upload: UploadFile = File(...),
) -> HTMLResponse:
    registry = _registry()
    try:
        owner_obj = registry.get_owner(int(owner)) if owner.strip().isdigit() else None
        if owner_obj is None:
            raise RegistryError(f"pemilik '{owner}' tidak ditemukan")
        path, _alpha, rgb = _read_upload(upload)
        asset = registry.add_asset(
            owner_obj.id,
            sha256=sha256_file(path),
            phash=phash_hex(rgb),
            width=int(rgb.shape[1]),
            height=int(rgb.shape[0]),
            filename=path.name,
        )
    except (RegistryError, ValueError, OSError) as exc:
        return _render(request, "index.html", **_dashboard_context(error=str(exc)))
    return _render(
        request,
        "index.html",
        **_dashboard_context(
            notice=f"Aset terdaftar: 0x{asset.code:08X} ({asset.id[:8]})"
        ),
    )


@app.post("/embed", response_class=HTMLResponse)
def embed(
    request: Request,
    asset: str = Form(...),
    engine: str = Form(DEFAULT_ENGINE),
    strength: str = Form(DEFAULT_STRENGTH),
    quality: int = Form(95),
    upload: UploadFile = File(...),
) -> HTMLResponse:
    registry = _registry()
    paths = registry.paths
    started = datetime.now()
    try:
        asset_obj = registry.get_asset(asset.strip())
        if asset_obj is None:
            raise RegistryError(f"aset '{asset}' tidak ditemukan")
        names = ["classic", "wam"] if engine.lower() == "both" else [engine.lower()]
        if any(name not in ("classic", "wam") for name in names):
            raise ValueError("engine harus classic, wam, atau both")
        strength_value: str | float = (
            float(strength) if _is_number(strength) else strength
        )
        quality_value = max(1, min(100, int(quality)))
        path, alpha, rgb = _read_upload(upload)
        key = _key_bytes(paths)
        results = []
        for name in names:
            impl = get_engine(name, paths)
            if not impl.available():
                raise ValueError(f"engine {name} tidak tersedia")
            embedded = impl.embed(rgb, asset_obj.code, key, strength=strength_value)
            out = _work_dir("out") / (
                f"{path.stem}-{name}-{secrets.token_hex(3)}{path.suffix}"
            )
            save_rgb(embedded.image, out, alpha=alpha, quality=quality_value)
            registry.record_embed(
                asset_obj.id,
                name,
                output=str(out),
                output_sha256=sha256_file(out),
                params={**embedded.params, "strength": strength_value},
            )
            results.append(
                {
                    "engine": name,
                    "url": f"/files/out/{out.name}",
                    "input_url": f"/files/in/{path.name}",
                    "filename": out.name,
                    "psnr": round(psnr(rgb, embedded.image), 2),
                    "ssim": round(ssim(rgb, embedded.image), 5),
                    "params": embedded.params,
                }
            )
    except (RegistryError, ValueError, OSError) as exc:
        return _render(request, "index.html", **_dashboard_context(error=str(exc)))
    except Exception as exc:  # engine errors (model missing, too small, ...)
        return _render(
            request, "index.html", **_dashboard_context(error=f"embed gagal: {exc}")
        )
    return _render(
        request,
        "result.html",
        title="Watermark disisipkan",
        kind="embed",
        asset=asset_obj,
        code=f"0x{asset_obj.code:08X}",
        results=results,
        elapsed=round((datetime.now() - started).total_seconds(), 2),
        **_dashboard_context(),
    )


@app.post("/extract", response_class=HTMLResponse)
def extract(
    request: Request,
    engine: str = Form("auto"),
    upload: UploadFile = File(...),
) -> HTMLResponse:
    paths = _paths()
    started = datetime.now()
    try:
        names = ["classic", "wam"] if engine.lower() == "auto" else [engine.lower()]
        path, _alpha, rgb = _read_upload(upload)
        key = _key_bytes(paths)
        results = []
        for name in names:
            impl = get_engine(name, paths)
            if not impl.available():
                results.append({"engine": name, "available": False})
                continue
            result = impl.extract(rgb, key)
            results.append(
                {
                    "engine": name,
                    "available": True,
                    "code": None if result.code is None else f"0x{result.code:08X}",
                    "payload_valid": result.payload_valid,
                    "confidence": round(result.bit_confidence, 4),
                    "note": result.note,
                }
            )
    except (ValueError, OSError) as exc:
        return _render(request, "index.html", **_dashboard_context(error=str(exc)))
    except Exception as exc:
        return _render(
            request, "index.html", **_dashboard_context(error=f"ekstraksi gagal: {exc}")
        )
    found = any(r.get("payload_valid") for r in results)
    return _render(
        request,
        "result.html",
        title="Hasil ekstraksi",
        kind="extract",
        found=found,
        input_url=f"/files/in/{path.name}",
        results=results,
        elapsed=round((datetime.now() - started).total_seconds(), 2),
        **_dashboard_context(),
    )


@app.post("/verify", response_class=HTMLResponse)
def verify(
    request: Request,
    engines: str = Form("classic,wam"),
    upload: UploadFile = File(...),
) -> HTMLResponse:
    registry = _registry()
    started = datetime.now()
    try:
        names = tuple(n.strip().lower() for n in engines.split(",") if n.strip())
        path, _alpha, rgb = _read_upload(upload)
        report = verify_rgb(
            rgb,
            registry,
            engines=names or ("classic", "wam"),
            key=_key_bytes(registry.paths),
            max_hamming=3,
            # the ORB fallback is slow; the web UI stays on the fast path
            deep_fallback=False,
            source_path=str(path),
        )
    except (RegistryError, ValueError, OSError) as exc:
        return _render(request, "index.html", **_dashboard_context(error=str(exc)))
    except Exception as exc:
        return _render(
            request, "index.html", **_dashboard_context(error=f"verifikasi gagal: {exc}")
        )
    return _render(
        request,
        "result.html",
        title="Hasil verifikasi",
        kind="verify",
        verdict=report.get("verdict"),
        match=report.get("match"),
        engines_report=report.get("engines", []),
        notes=report.get("notes", []),
        input_url=f"/files/in/{path.name}",
        elapsed=round((datetime.now() - started).total_seconds(), 2),
        **_dashboard_context(),
    )


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def main() -> None:
    """Entry point for ``siber web`` / ``python -m siber.web``."""
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)


if __name__ == "__main__":
    main()
