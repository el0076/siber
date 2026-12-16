"""Robustness and imperceptibility benchmark for both engines."""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__
from .attacks import Attack, standard_attacks
from .codec import int_to_bits
from .config import ProjectPaths, resolve_paths
from .engines.base import ExtractResult
from .io_utils import load_rgb
from .metrics import psnr, ssim
from .registry import utcnow
from .verify import get_engine

BENCH_CODE = 0x5A17C0DE
BENCH_KEY = b"siber-benchmark-key-000000000000"


@dataclass
class BenchOptions:
    images: list[Path]
    engines: tuple[str, ...] = ("classic", "wam")
    quick: bool = False
    max_dim: int = 900
    out_dir: Path = Path("bench-out")
    paths: ProjectPaths | None = None


def _prepare_image(path: Path, max_dim: int) -> np.ndarray:
    rgb, _ = load_rgb(path)
    image = Image.fromarray(rgb)
    image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _extract(
    engine,
    attacked: np.ndarray,
    attack: Attack,
    params: dict,
    original_size: tuple[int, int],
) -> ExtractResult:
    target = None
    if attack.name.startswith("resize_"):
        target = original_size
    return engine.extract(
        attacked,
        BENCH_KEY,
        params=params,
        target_size=target,
    )


def _bench_one(
    rgb: np.ndarray,
    engine_name: str,
    attacks: list[Attack],
    paths: ProjectPaths,
) -> list[dict]:
    engine = get_engine(engine_name, paths)
    if not engine.available():
        return [
            {
                "engine": engine_name,
                "attack": "unavailable",
                "note": "engine tidak tersedia",
            }
        ]
    h, w = rgb.shape[:2]
    start = time.perf_counter()
    embed = engine.embed(rgb, BENCH_CODE, BENCH_KEY, strength="medium")
    embed_time = time.perf_counter() - start
    watermarked = embed.image
    quality = {
        "psnr": psnr(rgb, watermarked),
        "ssim": ssim(rgb, watermarked),
    }
    expected_bits = int_to_bits(BENCH_CODE, 32)
    rows = []

    scenarios = [("clean", None), *[(a.name, a) for a in attacks]]
    for name, attack in scenarios:
        if attack is None:
            attacked = watermarked
            family = "none"
        else:
            attacked = attack(watermarked)
            family = attack.family
        start = time.perf_counter()
        try:
            result = _extract(engine, attacked, attack, embed.params, (w, h)) if attack else engine.extract(
                watermarked, BENCH_KEY, params=embed.params
            )
            elapsed = time.perf_counter() - start
            code = result.code
            hamming = 32 if code is None else (int(code) ^ BENCH_CODE).bit_count()
            bit_acc = None
            if engine_name == "wam" and result.bits is not None:
                bit_acc = float(np.mean(np.asarray(result.bits) == expected_bits))
            rows.append(
                {
                    "engine": engine_name,
                    "attack": name,
                    "family": family,
                    "recovered": bool(hamming == 0),
                    "match": bool(result.payload_valid and hamming <= 3),
                    "hamming": hamming,
                    "bit_accuracy": bit_acc,
                    "payload_valid": bool(result.payload_valid),
                    "detection": result.detection_score,
                    "embed_time": embed_time,
                    "extract_time": elapsed,
                    "psnr": quality["psnr"],
                    "ssim": quality["ssim"],
                    "note": result.note,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "engine": engine_name,
                    "attack": name,
                    "family": family,
                    "recovered": False,
                    "match": False,
                    "hamming": 32,
                    "bit_accuracy": None,
                    "payload_valid": False,
                    "detection": None,
                    "embed_time": embed_time,
                    "extract_time": time.perf_counter() - start,
                    "psnr": quality["psnr"],
                    "ssim": quality["ssim"],
                    "note": f"error: {exc}",
                }
            )
    return rows


def _thumb(rgb: np.ndarray, max_dim: int = 420) -> str:
    image = Image.fromarray(rgb)
    image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def run_benchmark(options: BenchOptions) -> dict:
    paths = options.paths or resolve_paths()
    out_dir = Path(options.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    attacks = standard_attacks(quick=options.quick)

    images = []
    for path in options.images:
        try:
            images.append((Path(path), _prepare_image(Path(path), options.max_dim)))
        except Exception:
            continue
    if not images:
        raise RuntimeError("tidak ada gambar benchmark yang bisa dibaca")

    all_rows: list[dict] = []
    per_image: list[dict] = []
    started = time.perf_counter()
    for path, rgb in images:
        for engine_name in options.engines:
            rows = _bench_one(rgb, engine_name, attacks, paths)
            for row in rows:
                row["image"] = path.name
                all_rows.append(row)
            per_image.append(
                {
                    "image": path.name,
                    "engine": engine_name,
                    "width": int(rgb.shape[1]),
                    "height": int(rgb.shape[0]),
                    "thumb": _thumb(rgb),
                    "rows": rows,
                }
            )

    csv_path = out_dir / "results.csv"
    fieldnames = [
        "image", "engine", "attack", "family", "recovered", "match", "hamming",
        "bit_accuracy", "payload_valid", "detection", "embed_time",
        "extract_time", "psnr", "ssim", "note",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    summary = _summarize(all_rows)
    config = {
        "tool": "siber",
        "version": __version__,
        "created_at": utcnow(),
        "images": [str(p) for p, _ in images],
        "engines": list(options.engines),
        "attacks": [a.name for a in attacks],
        "payload_code": f"0x{BENCH_CODE:08x}",
        "max_dim": options.max_dim,
        "quick": options.quick,
        "duration_seconds": round(time.perf_counter() - started, 2),
        "registry": str(paths.db),
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "report.html").write_text(
        _render_html(summary, per_image, config), encoding="utf-8"
    )
    return {
        "config": config,
        "rows": all_rows,
        "summary": summary,
        "csv": str(csv_path),
        "html": str(out_dir / "report.html"),
    }


def _summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["engine"], row["attack"]), []).append(row)
    summary = []
    for (engine, attack), items in sorted(groups.items()):
        recovered = sum(1 for item in items if item.get("recovered"))
        matched = sum(1 for item in items if item.get("match"))
        bit_values = [
            item["bit_accuracy"]
            for item in items
            if item.get("bit_accuracy") is not None
        ]
        summary.append(
            {
                "engine": engine,
                "attack": attack,
                "n": len(items),
                "recovered": recovered,
                "rate": recovered / max(1, len(items)),
                "matched": matched,
                "match_rate": matched / max(1, len(items)),
                "avg_hamming": round(
                    float(np.mean([item.get("hamming", 32) for item in items])), 2
                ),
                "avg_bit_accuracy": (
                    round(float(np.mean(bit_values)), 4) if bit_values else None
                ),
                "avg_extract_time": round(
                    float(np.mean([item.get("extract_time") or 0 for item in items])), 3
                ),
            }
        )
    return summary


def _render_html(summary: list[dict], per_image: list[dict], config: dict) -> str:
    esc = html.escape
    summary_rows = []
    for item in summary:
        rate = item["rate"] * 100
        color = "#0a7d32" if rate >= 90 else ("#b26a00" if rate >= 50 else "#8a1f1f")
        match_rate = item.get("match_rate", item["rate"]) * 100
        match_color = "#0a7d32" if match_rate >= 90 else ("#b26a00" if match_rate >= 50 else "#8a1f1f")
        bit_acc = item["avg_bit_accuracy"]
        summary_rows.append(
            "<tr>"
            f"<td>{esc(item['engine'])}</td>"
            f"<td>{esc(item['attack'])}</td>"
            f"<td>{item['recovered']}/{item['n']}</td>"
            f"<td style=\"color:{color};font-weight:700\">{rate:.0f}%</td>"
            f"<td>{item.get('matched', item['recovered'])}/{item['n']}</td>"
            f"<td style=\"color:{match_color};font-weight:700\">{match_rate:.0f}%</td>"
            f"<td>{item['avg_hamming']}</td>"
            f"<td>{'-' if bit_acc is None else f'{bit_acc * 100:.1f}%'}</td>"
            f"<td>{item['avg_extract_time']:.2f}s</td>"
            "</tr>"
        )

    quality_by_engine: dict[str, list[dict]] = {}
    for item in per_image:
        quality_by_engine.setdefault(item["engine"], []).append(item["rows"][0])
    quality_rows = []
    for engine, rows in quality_by_engine.items():
        psnrs = [row.get("psnr") for row in rows if row.get("psnr") is not None]
        ssims = [row.get("ssim") for row in rows if row.get("ssim") is not None]
        if psnrs:
            quality_rows.append(
                f"<tr><td>{esc(engine)}</td><td>{np.mean(psnrs):.2f} dB</td>"
                f"<td>{np.mean(ssims):.4f}</td></tr>"
            )
        else:
            quality_rows.append(
                f"<tr><td>{esc(engine)}</td><td colspan=\"2\">tidak tersedia</td></tr>"
            )

    detail_sections = []
    for item in per_image:
        rows = []
        for row in item["rows"]:
            recovered = "✅" if row.get("recovered") else "❌"
            matched = "✅" if row.get("match") else "❌"
            bit_acc = row.get("bit_accuracy")
            detection = row.get("detection")
            rows.append(
                "<tr>"
                f"<td>{esc(str(row.get('attack')))}</td>"
                f"<td>{recovered}</td>"
                f"<td>{matched}</td>"
                f"<td>{esc(str(row.get('hamming')))}</td>"
                f"<td>{'-' if bit_acc is None else f'{bit_acc * 100:.1f}%'}</td>"
                f"<td>{'-' if detection is None else f'{detection:.3f}'}</td>"
                f"<td>{esc(str(row.get('note') or ''))}</td>"
                "</tr>"
            )
        detail_sections.append(
            f"""
            <div class="card">
              <h2>{esc(item['image'])} · {esc(item['engine'])}</h2>
              <img class="thumb" src="data:image/jpeg;base64,{item['thumb']}" alt="">
              <table><thead><tr><th>Serangan</th><th>Pulih</th><th>Cocok</th><th>Hamming</th>
              <th>Bit acc</th><th>Deteksi</th><th>Catatan</th></tr></thead>
              <tbody>{''.join(rows)}</tbody></table>
            </div>
            """
        )

    return f"""<!doctype html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Benchmark siber</title>
<style>
 body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        background:#f5f6f8; color:#1f2430; margin:0; }}
 main {{ max-width: 1040px; margin: 30px auto 60px; padding: 0 20px; }}
 h1 {{ font-size: 24px; margin: 0 0 4px; }}
 h2 {{ font-size: 16px; margin: 0 0 10px; }}
 .card {{ background:#fff; border-radius:14px; padding:20px 22px; margin-bottom:18px;
          box-shadow:0 8px 28px rgba(20,30,50,.08); overflow-x:auto; }}
 .sub {{ color:#687080; font-size:13px; }}
 table {{ width:100%; border-collapse:collapse; font-size:13px; }}
 th,td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #e7e9ee; }}
 th {{ color:#687080; font-weight:600; white-space:nowrap; }}
 .thumb {{ width:100%; max-height:260px; object-fit:contain; background:#eef0f3;
           border-radius:10px; margin:8px 0 14px; }}
 .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; }}
 .grid div {{ background:#f7f8fa; border-radius:9px; padding:10px 12px; }}
 .grid span {{ display:block; color:#687080; font-size:12px; }}
 footer {{ color:#8b92a1; font-size:12px; }}
</style></head><body><main>
 <div class="card">
   <h1>Benchmark robustness &amp; imperceptibility</h1>
   <div class="sub">siber {esc(config['version'])} · {esc(config['created_at'])} ·
   payload {esc(config['payload_code'])} · durasi {config['duration_seconds']} s</div>
   <div class="grid" style="margin-top:14px">
     <div><span>Engine</span><b>{esc(', '.join(config['engines']))}</b></div>
     <div><span>Jumlah gambar</span><b>{len(config['images'])}</b></div>
     <div><span>Quick mode</span><b>{'ya' if config['quick'] else 'tidak'}</b></div>
     <div><span>Serangan</span><b>{len(config['attacks'])}</b></div>
   </div>
 </div>
 <div class="card">
   <h1>Imperceptibility</h1>
   <table><thead><tr><th>Engine</th><th>PSNR rata-rata</th><th>SSIM rata-rata</th></tr></thead>
   <tbody>{''.join(quality_rows)}</tbody></table>
 </div>
 <div class="card">
   <h1>Ringkasan per serangan</h1>
   <table><thead><tr><th>Engine</th><th>Serangan</th><th>Pulih</th><th>Rate</th>
   <th>Cocok ≤3</th><th>Rate cocok</th><th>Hamming</th><th>Bit acc</th><th>Waktu extract</th></tr></thead>
   <tbody>{''.join(summary_rows)}</tbody></table>
 </div>
 <div class="card">
   <h1>Metodologi</h1>
   <p class="sub">Kode 32-bit yang sama disisipkan oleh kedua engine. Setiap serangan
   diterapkan pada gambar terwatermark, lalu ekstraksi dilakukan tanpa gambar asli
   (blind). Untuk serangan resize, engine klasik menerima dimensi asli dari registry
   sebagai kandidat skala — skenario verifikasi yang realistis. Kolom "Pulih" berarti
   kode 32-bit kembali tepat (Hamming 0); kolom "Cocok ≤3" berarti payload valid dan
   Hamming ≤3, toleransi yang dipakai `siber verify` untuk WAM. Metrik kualitas
   dihitung terhadap gambar asli.</p>
 </div>
 {''.join(detail_sections)}
 <footer>Laporan benchmark · registry {esc(config['registry'])}</footer>
</main></body></html>
"""
