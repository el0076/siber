"""siber command line interface."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .bench import BenchOptions, run_benchmark
from .config import (
    DEFAULT_ENGINE,
    DEFAULT_STRENGTH,
    STRENGTH_STEPS,
    ConfigError,
    load_config,
    require_project,
    resolve_paths,
    watermark_key_bytes,
)
from .engines.wam_engine import install_models, model_status
from .io_utils import load_rgb, save_rgb, sha256_file, sha256_array
from .metrics import psnr, ssim
from .phash import phash_hex
from .registry import Registry, RegistryError, initialize_project
from .samples import collect_images, generate_samples
from .verify import get_engine, verify_file, write_report

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Watermark tak terlihat untuk membuktikan kepemilikan citra.",
)
owner_app = typer.Typer(no_args_is_help=True, help="Kelola pemilik aset.")
asset_app = typer.Typer(no_args_is_help=True, help="Kelola aset dan kode watermark.")
models_app = typer.Typer(no_args_is_help=True, help="Unduh dan cek model WAM.")
app.add_typer(owner_app, name="owner")
app.add_typer(asset_app, name="asset")
app.add_typer(models_app, name="models")

console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"siber {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version_callback, is_eager=True,
        help="Tampilkan versi.",
    ),
) -> None:
    """siber — invisible robust image watermarking."""


def _paths_or_fail(root: str | None = None):
    try:
        return require_project(root)
    except ConfigError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)


def _registry_or_fail(root: str | None = None) -> Registry:
    paths = _paths_or_fail(root)
    try:
        return Registry(paths)
    except RegistryError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)


def _parse_code(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        code = int(value, 0)
    except ValueError:
        console.print("[red]Kode harus angka desimal atau hex (contoh: 0x1A2B3C4D).[/red]")
        raise typer.Exit(1)
    if not 0 <= code < 1 << 32:
        console.print("[red]Kode harus 32-bit (0 .. 4294967295).[/red]")
        raise typer.Exit(1)
    return code


def _resolve_owner(registry: Registry, ref: str):
    if ref.isdigit():
        owner = registry.get_owner(int(ref))
        if owner:
            return owner
    for owner in registry.list_owners():
        if owner.name.lower() == ref.lower():
            return owner
    console.print(f"[red]Pemilik '{ref}' tidak ditemukan. Tambahkan dengan `siber owner add`.[/red]")
    raise typer.Exit(1)


# ---------------------------------------------------------------------------
# project
# ---------------------------------------------------------------------------
@app.command()
def init(
    root: str | None = typer.Option(None, "--root", help="Direktori data (default: ./.siber)."),
) -> None:
    """Inisialisasi registry, kunci Ed25519, dan kunci watermark."""
    paths = resolve_paths(root)
    if paths.initialized:
        console.print(f"[yellow]Proyek sudah diinisialisasi:[/yellow] {paths.root}")
        raise typer.Exit(0)
    try:
        initialize_project(paths)
    except Exception as exc:
        console.print(f"[red]Gagal inisialisasi: {exc}[/red]")
        raise typer.Exit(1)
    console.print(
        Panel(
            f"Registry: [bold]{paths.db}[/bold]\n"
            f"Kunci   : [bold]{paths.keys_dir}[/bold]\n"
            f"Model   : [bold]{paths.models_dir}[/bold]\n\n"
            "Langkah berikutnya:\n"
            "  siber owner add \"Nama Brand\"\n"
            "  siber asset add foto.jpg --owner 1\n"
            "  siber models install   (untuk engine WAM)",
            title="siber siap",
            border_style="green",
        )
    )


@app.command()
def doctor() -> None:
    """Periksa instalasi, dependensi, model, dan registry."""
    paths = resolve_paths()
    table = Table(title="siber doctor", show_lines=False)
    table.add_column("Komponen", style="bold")
    table.add_column("Status")
    table.add_column("Detail")
    table.add_row("Python", "OK", f"{sys.version.split()[0]} · {platform.platform()}")
    table.add_row("Project", "OK" if paths.initialized else "BELUM", str(paths.root))
    if paths.initialized:
        try:
            stats = Registry(paths).stats()
            table.add_row(
                "Registry",
                "OK",
                f"{stats['owners']} pemilik · {stats['assets']} aset · "
                f"{stats['embeds']} embed",
            )
        except Exception as exc:
            table.add_row("Registry", "ERROR", str(exc))

    deps = {
        "numpy": "numpy",
        "Pillow": "PIL",
        "PyWavelets": "pywt",
        "scipy": "scipy",
        "reedsolo": "reedsolo",
        "cryptography": "cryptography",
        "scikit-image": "skimage",
        "onnxruntime": "onnxruntime",
    }
    for label, module in deps.items():
        spec = importlib.util.find_spec(module)
        table.add_row("Dependensi " + label, "OK" if spec else "TIDAK ADA", module)

    if importlib.util.find_spec("onnxruntime"):
        try:
            status = model_status(paths)
            for name, info in status.items():
                state = "SIAP" if info["installed"] else (
                    "UKURAN SALAH" if info["exists"] and not info["size_ok"] else "BELUM"
                )
                table.add_row(f"Model {name}", state, info["path"])
        except Exception as exc:
            table.add_row("Model WAM", "ERROR", str(exc))
    else:
        table.add_row(
            "Model WAM",
            "TIDAK TERSEDIA",
            "onnxruntime belum terpasang; gunakan Python 3.11 di macOS Intel",
        )
    console.print(table)


# ---------------------------------------------------------------------------
# owners
# ---------------------------------------------------------------------------
@owner_app.command("add")
def owner_add(
    name: str = typer.Argument(..., help="Nama pemilik/brand."),
    contact: str | None = typer.Option(None, "--contact", help="Kontak (opsional)."),
    root: str | None = typer.Option(None, "--root"),
) -> None:
    """Tambahkan pemilik aset."""
    registry = _registry_or_fail(root)
    try:
        owner, created = registry.add_owner(name, contact)
    except RegistryError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    if created:
        console.print(f"[green]Pemilik ditambahkan:[/green] #{owner.id} {owner.name}")
    else:
        console.print(f"[yellow]Pemilik sudah ada:[/yellow] #{owner.id} {owner.name}")


@owner_app.command("list")
def owner_list(root: str | None = typer.Option(None, "--root")) -> None:
    """Daftar pemilik aset."""
    registry = _registry_or_fail(root)
    owners = registry.list_owners()
    if not owners:
        console.print("Belum ada pemilik. Jalankan `siber owner add`.")
        return
    table = Table(title="Pemilik")
    table.add_column("ID", justify="right")
    table.add_column("Nama")
    table.add_column("Kontak")
    table.add_column("Dibuat")
    for owner in owners:
        table.add_row(str(owner.id), owner.name, owner.contact or "-", owner.created_at)
    console.print(table)


# ---------------------------------------------------------------------------
# assets
# ---------------------------------------------------------------------------
@asset_app.command("add")
def asset_add(
    file: Path = typer.Argument(..., exists=True, readable=True, help="Gambar asli."),
    owner: str = typer.Option(..., "--owner", help="ID atau nama pemilik."),
    code: str | None = typer.Option(None, "--code", help="Kode 32-bit (default acak)."),
    root: str | None = typer.Option(None, "--root"),
) -> None:
    """Daftarkan gambar asli dan alokasikan kode watermark 32-bit."""
    registry = _registry_or_fail(root)
    owner_obj = _resolve_owner(registry, owner)
    try:
        rgb, _ = load_rgb(file)
    except Exception as exc:
        console.print(f"[red]Gagal membaca gambar: {exc}[/red]")
        raise typer.Exit(1)
    try:
        asset = registry.add_asset(
            owner_obj.id,
            sha256=sha256_file(file),
            phash=phash_hex(rgb),
            width=int(rgb.shape[1]),
            height=int(rgb.shape[0]),
            filename=str(file.resolve()),
            code=_parse_code(code),
        )
    except RegistryError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    console.print(
        Panel(
            f"ID aset : [bold]{asset.id}[/bold]\n"
            f"Kode    : [bold]0x{asset.code:08X}[/bold] ({asset.code})\n"
            f"Pemilik : #{owner_obj.id} {owner_obj.name}\n"
            f"Ukuran  : {asset.width}×{asset.height}\n"
            f"pHash   : {asset.phash}\n\n"
            f"Embed: siber embed {file} --asset {asset.id[:8]} -o hasil.jpg",
            title="Aset terdaftar",
            border_style="green",
        )
    )


@asset_app.command("list")
def asset_list(
    engine: str | None = typer.Option(None, "--engine", help="Filter engine."),
    root: str | None = typer.Option(None, "--root"),
) -> None:
    """Daftar aset terdaftar."""
    registry = _registry_or_fail(root)
    assets = registry.assets_by_engine(engine)
    if not assets:
        console.print("Belum ada aset.")
        return
    table = Table(title="Aset")
    table.add_column("ID", no_wrap=True)
    table.add_column("Pemilik")
    table.add_column("Kode")
    table.add_column("Ukuran")
    table.add_column("File")
    for asset in assets:
        table.add_row(
            asset.id[:8] + "…",
            asset.owner_name or str(asset.owner_id),
            f"0x{asset.code:08X}",
            f"{asset.width}×{asset.height}",
            Path(asset.filename).name if asset.filename else "-",
        )
    console.print(table)


# ---------------------------------------------------------------------------
# embed / extract / verify
# ---------------------------------------------------------------------------
@app.command()
def embed(
    file: Path = typer.Argument(..., exists=True, readable=True),
    asset: str = typer.Option(..., "--asset", help="ID aset (boleh prefix)."),
    output: Path | None = typer.Option(None, "--output", "-o", help="File hasil."),
    engine: str = typer.Option(
        DEFAULT_ENGINE, "--engine", help="classic | wam | both"
    ),
    strength: str = typer.Option(
        DEFAULT_STRENGTH, "--strength", help="low | medium | high | angka"
    ),
    key: str | None = typer.Option(None, "--key", help="Passphrase (default kunci proyek)."),
    quality: int = typer.Option(95, "--quality", min=1, max=100, help="Kualitas JPEG/WebP."),
    json_output: bool = typer.Option(False, "--json", help="Keluaran JSON."),
    root: str | None = typer.Option(None, "--root"),
) -> None:
    """Sisipkan watermark tak terlihat ke gambar."""
    registry = _registry_or_fail(root)
    paths = registry.paths
    try:
        asset_obj = registry.get_asset(asset)
    except RegistryError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    if asset_obj is None:
        console.print(f"[red]Aset '{asset}' tidak ditemukan.[/red]")
        raise typer.Exit(1)
    try:
        rgb, alpha = load_rgb(file)
        key_bytes = watermark_key_bytes(paths, key)
    except (ConfigError, OSError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    if isinstance(strength, str) and strength not in STRENGTH_STEPS and not _is_number(strength):
        console.print("[red]Strength harus low/medium/high atau angka.[/red]")
        raise typer.Exit(1)
    strength_value: str | float = float(strength) if _is_number(strength) else strength

    engine_names = ["classic", "wam"] if engine.lower() == "both" else [engine.lower()]
    if any(name not in ("classic", "wam") for name in engine_names):
        console.print("[red]Engine harus classic, wam, atau both.[/red]")
        raise typer.Exit(1)

    out_base = output
    if out_base is None:
        out_base = file.with_name(f"{file.stem}_wm{file.suffix}")
    results = []
    for name in engine_names:
        impl = get_engine(name, paths)
        if not impl.available():
            console.print(
                f"[red]Engine {name} tidak tersedia.[/red] "
                + ("Jalankan `siber models install`." if name == "wam" else "")
            )
            raise typer.Exit(1)
        out_path = out_base
        if len(engine_names) > 1:
            out_path = out_base.with_name(
                f"{out_base.stem}_{name}{out_base.suffix}"
            )
        start = datetime.now()
        try:
            embedded = impl.embed(rgb, asset_obj.code, key_bytes, strength=strength_value)
            save_rgb(embedded.image, out_path, alpha=alpha, quality=quality)
        except Exception as exc:
            console.print(f"[red]Embed {name} gagal: {exc}[/red]")
            raise typer.Exit(1)
        quality_metrics = {
            "psnr": round(psnr(rgb, embedded.image), 3),
            "ssim": round(ssim(rgb, embedded.image), 5),
        }
        registry.record_embed(
            asset_obj.id,
            name,
            output=str(out_path.resolve()),
            output_sha256=sha256_file(out_path),
            params={**embedded.params, "strength": strength_value},
        )
        results.append(
            {
                "engine": name,
                "output": str(out_path),
                "code": f"0x{asset_obj.code:08X}",
                "asset_id": asset_obj.id,
                "params": embedded.params,
                "quality": quality_metrics,
                "elapsed_seconds": round((datetime.now() - start).total_seconds(), 3),
            }
        )
        if not json_output:
            console.print(
                Panel(
                    f"Engine  : [bold]{name}[/bold]\n"
                    f"Output  : [bold]{out_path}[/bold]\n"
                    f"Kode    : 0x{asset_obj.code:08X}\n"
                    f"PSNR    : {quality_metrics['psnr']} dB\n"
                    f"SSIM    : {quality_metrics['ssim']}",
                    title=f"Watermark {name}",
                    border_style="green",
                )
            )
    if json_output:
        console.print(json.dumps(results, indent=2, ensure_ascii=False))


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


@app.command()
def extract(
    file: Path = typer.Argument(..., exists=True, readable=True),
    engine: str = typer.Option("auto", "--engine", help="auto | classic | wam"),
    key: str | None = typer.Option(None, "--key"),
    json_output: bool = typer.Option(False, "--json"),
    root: str | None = typer.Option(None, "--root"),
) -> None:
    """Baca watermark dari gambar (tanpa perlu registry)."""
    paths = resolve_paths(root)
    try:
        rgb, _ = load_rgb(file)
        key_bytes = watermark_key_bytes(paths, key) if paths.initialized else (key or "").encode()
    except Exception as exc:
        console.print(f"[red]Gagal membaca: {exc}[/red]")
        raise typer.Exit(1)
    names = [engine.lower()] if engine.lower() != "auto" else ["classic", "wam"]
    results = []
    for name in names:
        if name not in ("classic", "wam"):
            console.print("[red]Engine harus auto, classic, atau wam.[/red]")
            raise typer.Exit(1)
        impl = get_engine(name, paths)
        if not impl.available():
            console.print(f"[yellow]Engine {name} tidak tersedia, dilewati.[/yellow]")
            continue
        try:
            result = impl.extract(rgb, key_bytes)
        except Exception as exc:
            console.print(f"[red]Ekstraksi {name} gagal: {exc}[/red]")
            continue
        item = {
            "engine": name,
            "code": None if result.code is None else f"0x{result.code:08X}",
            "payload_valid": result.payload_valid,
            "bit_confidence": round(result.bit_confidence, 4),
            "detection_score": result.detection_score,
            "note": result.note,
            "details": result.details,
        }
        results.append(item)
        if not json_output:
            console.print(
                Panel(
                    f"Kode          : [bold]{item['code']}[/bold]\n"
                    f"Payload valid : {item['payload_valid']}\n"
                    f"Keyakinan bit : {item['bit_confidence']}\n"
                    f"Deteksi       : {item['detection_score']}\n"
                    f"Catatan       : {item['note']}",
                    title=f"Ekstraksi {name}",
                    border_style="green" if result.payload_valid else "yellow",
                )
            )
    if json_output:
        console.print(json.dumps(results, indent=2, ensure_ascii=False))
    if not any(item["payload_valid"] for item in results):
        raise typer.Exit(2)


@app.command()
def verify(
    file: Path = typer.Argument(..., exists=True, readable=True),
    engines: str = typer.Option("classic,wam", "--engines", help="Daftar engine."),
    max_hamming: int = typer.Option(3, "--max-hamming", min=0, max=8),
    report: Path | None = typer.Option(None, "--report", help="Tulis laporan .html/.json."),
    fast: bool = typer.Option(False, "--fast", help="Lewati fallback ORB yang lambat."),
    json_output: bool = typer.Option(False, "--json"),
    root: str | None = typer.Option(None, "--root"),
) -> None:
    """Verifikasi kepemilikan gambar terhadap registry."""
    registry = _registry_or_fail(root)
    try:
        key_bytes = watermark_key_bytes(registry.paths)
    except ConfigError:
        key_bytes = None
    names = tuple(name.strip().lower() for name in engines.split(",") if name.strip())
    try:
        rgb, _ = load_rgb(file)
        report_data = verify_file(
            file,
            registry,
            engines=names,
            key=key_bytes,
            max_hamming=max_hamming,
            deep_fallback=not fast,
        )
    except Exception as exc:
        console.print(f"[red]Verifikasi gagal: {exc}[/red]")
        raise typer.Exit(1)

    if report is not None:
        write_report(report_data, report, rgb)
    elif not json_output:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        default_report = registry.paths.reports_dir / f"verify-{stamp}.html"
        write_report(report_data, default_report, rgb)
        report = default_report

    if json_output:
        console.print(json.dumps(report_data, indent=2, ensure_ascii=False))
    else:
        match = report_data.get("match") or {}
        verdict = report_data["verdict"]
        color = {
            "WATERMARK_MATCH": "green",
            "WATERMARK_PROBABLE": "yellow",
            "VISUAL_SIMILARITY": "magenta",
            "NO_MATCH": "red",
        }.get(verdict, "white")
        lines = [f"Verdict: [{color}]{verdict}[/{color}]"]
        if match:
            lines.extend(
                [
                    f"Pemilik : {match.get('owner')}",
                    f"Aset    : {match.get('asset_id')}",
                    f"Kode    : 0x{int(match.get('code', 0)):08X}",
                    f"Engine  : {match.get('engine')}",
                    f"Hamming : {match.get('hamming')}",
                    f"Tanda tangan registry: {'valid' if match.get('signature_valid') else 'TIDAK VALID'}",
                ]
            )
        for engine_result in report_data.get("engines", []):
            lines.append(
                f"Engine {engine_result.get('engine')}: "
                f"valid={engine_result.get('payload_valid')} "
                f"kode={engine_result.get('code')} "
                f"({engine_result.get('note') or '-'})"
            )
        for note in report_data.get("notes", []):
            lines.append(f"• {note}")
        if report:
            lines.append(f"Laporan: {report}")
        console.print(
            Panel("\n".join(lines), title="Hasil verifikasi", border_style=color)
        )

    if report_data["verdict"] in ("WATERMARK_MATCH", "WATERMARK_PROBABLE"):
        raise typer.Exit(0)
    if report_data["verdict"] == "VISUAL_SIMILARITY":
        raise typer.Exit(3)
    raise typer.Exit(2)


# ---------------------------------------------------------------------------
# models / benchmark
# ---------------------------------------------------------------------------
@models_app.command("install")
def models_install(
    force: bool = typer.Option(False, "--force", help="Unduh ulang."),
    root: str | None = typer.Option(None, "--root"),
) -> None:
    """Unduh model WAM (MIT) dan verifikasi SHA-256."""
    paths = resolve_paths(root)
    try:
        status = install_models(paths, force=force, verbose=True)
    except Exception as exc:
        console.print(f"[red]Gagal mengunduh model: {exc}[/red]")
        raise typer.Exit(1)
    table = Table(title="Model WAM")
    table.add_column("File")
    table.add_column("Status")
    table.add_column("Ukuran")
    for name, info in status.items():
        table.add_row(
            name,
            "SIAP" if info["installed"] else "GAGAL",
            f"{Path(info['path']).stat().st_size / 1e6:.1f} MB"
            if Path(info["path"]).exists()
            else "-",
        )
    console.print(table)


@models_app.command("status")
def models_status(root: str | None = typer.Option(None, "--root")) -> None:
    """Cek status model WAM."""
    paths = resolve_paths(root)
    status = model_status(paths)
    table = Table(title="Model WAM")
    table.add_column("File")
    table.add_column("Ada")
    table.add_column("Ukuran")
    table.add_column("SHA-256")
    for name, info in status.items():
        table.add_row(
            name,
            "ya" if info["exists"] else "tidak",
            "OK" if info["size_ok"] else "salah",
            "OK" if info["sha_ok"] else "belum/salah",
        )
    console.print(table)


@app.command()
def bench(
    images: Path | None = typer.Option(None, "--images", help="Folder gambar uji."),
    engines: str = typer.Option("classic,wam", "--engines"),
    quick: bool = typer.Option(False, "--quick", help="Suite serangan singkat."),
    out: Path = typer.Option(Path("bench-out"), "--out", help="Folder laporan."),
    max_dim: int = typer.Option(900, "--max-dim", help="Sisi terpanjang gambar uji."),
    root: str | None = typer.Option(None, "--root"),
) -> None:
    """Benchmark robustness dan kualitas kedua engine."""
    paths = resolve_paths(root)
    if images is not None:
        image_paths = collect_images(images)
        if not image_paths:
            console.print(f"[red]Tidak ada gambar di {images}.[/red]")
            raise typer.Exit(1)
    else:
        image_paths = collect_images(Path("samples"))
        if not image_paths:
            sample_dir = Path(out) / "samples"
            console.print(
                f"[yellow]samples/ kosong; membuat gambar sintetis di {sample_dir}.[/yellow]"
            )
            image_paths = generate_samples(sample_dir)
    engine_names = tuple(name.strip().lower() for name in engines.split(",") if name.strip())
    console.print(
        f"Benchmark {len(image_paths)} gambar · engine {', '.join(engine_names)} · "
        f"quick={quick}"
    )
    try:
        result = run_benchmark(
            BenchOptions(
                images=image_paths,
                engines=engine_names,
                quick=quick,
                max_dim=max_dim,
                out_dir=out,
                paths=paths,
            )
        )
    except Exception as exc:
        console.print(f"[red]Benchmark gagal: {exc}[/red]")
        raise typer.Exit(1)

    table = Table(title="Ringkasan benchmark")
    table.add_column("Engine")
    table.add_column("Serangan")
    table.add_column("Pulih")
    table.add_column("Rate")
    table.add_column("Cocok≤3")
    table.add_column("Rate cocok")
    table.add_column("Hamming")
    table.add_column("Bit acc")
    for item in result["summary"]:
        bit_acc = item["avg_bit_accuracy"]
        table.add_row(
            item["engine"],
            item["attack"],
            f"{item['recovered']}/{item['n']}",
            f"{item['rate'] * 100:.0f}%",
            f"{item.get('matched', item['recovered'])}/{item['n']}",
            f"{item.get('match_rate', item['rate']) * 100:.0f}%",
            str(item["avg_hamming"]),
            "-" if bit_acc is None else f"{bit_acc * 100:.1f}%",
        )
    console.print(table)
    console.print(
        Panel(
            f"HTML : [bold]{result['html']}[/bold]\nCSV  : {result['csv']}",
            title="Laporan benchmark selesai",
            border_style="green",
        )
    )


@app.command()
def web(
    host: str = typer.Option("127.0.0.1", "--host", help="Alamat bind."),
    port: int = typer.Option(8765, "--port", min=1, max=65535, help="Port HTTP."),
    root: str | None = typer.Option(None, "--root"),
) -> None:
    """Jalankan web UI lokal (butuh extra `web`)."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        console.print(
            f"[yellow]Peringatan: UI ini tanpa autentikasi; bind ke {host} "
            "membuatnya terbuka di jaringan.[/yellow]"
        )
    try:
        import uvicorn  # noqa: F401
    except ModuleNotFoundError:
        console.print(
            '[red]uvicorn belum terpasang.[/red] Jalankan: pip install -e ".[web]"'
        )
        raise typer.Exit(1)
    paths = resolve_paths(root)
    os.environ["SIBER_HOME"] = str(paths.root)
    if not paths.initialized:
        console.print(
            f"[yellow]Proyek belum diinisialisasi di {paths.root} — "
            "buka UI dan klik “Inisialisasi proyek”."
        )
    from .web import app as web_app

    console.print(f"siber web → [bold]http://{host}:{port}[/bold] (root {paths.root})")
    uvicorn.run(web_app, host=host, port=port)


if __name__ == "__main__":  # pragma: no cover
    app()
