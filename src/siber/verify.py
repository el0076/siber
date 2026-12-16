"""Ownership verification pipeline: watermark -> registry -> visual fallback."""

from __future__ import annotations

import base64
import html
import io
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__
from .codec import hamming
from .config import ProjectPaths
from .engines.base import ExtractResult
from .engines.classic_engine import ClassicEngine
from .io_utils import load_rgb, sha256_array
from .phash import hamming_distance, phash_hex
from .registry import Asset, Registry, utcnow
from .similarity import orb_similarity


def get_engine(name: str, paths: ProjectPaths | None = None):
    name = name.lower()
    if name == "classic":
        return ClassicEngine()
    if name == "wam":
        from .engines.wam_engine import WAMEngine

        return WAMEngine(paths)
    raise ValueError(f"engine tidak dikenal: {name}")


def _result_dict(result: ExtractResult) -> dict:
    data = asdict(result)
    data.pop("bits", None)
    data["details"] = data.get("details") or {}
    return data


def _match_record(
    asset: Asset,
    registry: Registry,
    *,
    engine: str,
    distance: int,
    confidence: float,
    assisted: bool = False,
    note: str = "",
) -> dict:
    return {
        "asset_id": asset.id,
        "owner": asset.owner_name,
        "owner_id": asset.owner_id,
        "code": asset.code,
        "filename": asset.filename,
        "created_at": asset.created_at,
        "engine": engine,
        "hamming": distance,
        "confidence": round(float(confidence), 4),
        "signature_valid": registry.verify_signature(asset),
        "registry_assisted": assisted,
        "note": note,
    }


def verify_rgb(
    rgb: np.ndarray,
    registry: Registry,
    *,
    engines: tuple[str, ...] = ("classic", "wam"),
    key: bytes | None = None,
    max_hamming: int = 3,
    deep_fallback: bool = True,
    source_path: str | None = None,
) -> dict:
    suspect_phash = phash_hex(rgb)
    suspect_sha = sha256_array(rgb)
    h, w = rgb.shape[:2]
    engine_results: list[dict] = []
    matches: list[dict] = []
    notes: list[str] = []

    for name in engines:
        engine = get_engine(name, registry.paths)
        if not engine.available():
            engine_results.append(
                {
                    "engine": name,
                    "available": False,
                    "payload_valid": False,
                    "note": "engine tidak tersedia (dependensi/model belum dipasang)",
                }
            )
            notes.append(f"engine {name} tidak tersedia")
            continue
        try:
            result = engine.extract(rgb, key)
        except Exception as exc:  # keep verification robust
            engine_results.append(
                {
                    "engine": name,
                    "available": True,
                    "payload_valid": False,
                    "note": f"error: {exc}",
                }
            )
            notes.append(f"engine {name} error: {exc}")
            continue
        item = _result_dict(result)
        item["available"] = True
        engine_results.append(item)

        if not result.payload_valid or result.code is None:
            continue

        if name == "classic":
            asset = registry.get_asset_by_code(result.code)
            if asset is not None:
                matches.append(
                    _match_record(
                        asset,
                        registry,
                        engine=name,
                        distance=0,
                        confidence=max(0.55, result.bit_confidence),
                        note="kode + CRC cocok langsung",
                    )
                )
            else:
                notes.append(
                    f"watermark klasik valid (kode {result.code}) tetapi tidak ada di registry"
                )
        else:
            near = registry.nearest_codes(
                result.code, max_hamming=max_hamming, engine="wam"
            )
            for asset, distance in near:
                matches.append(
                    _match_record(
                        asset,
                        registry,
                        engine=name,
                        distance=distance,
                        confidence=(1.0 - distance / 32.0)
                        * max(0.3, result.bit_confidence),
                        note=f"WAM 32-bit, Hamming {distance}",
                    )
                )

    fallback: dict = {"phash_candidates": [], "orb": []}
    if not matches:
        # Registry-assisted second attempt: resize suspects to the original
        # aspect and use stored classic parameters.  This is how resize is
        # handled when the asset is already known to the registry.
        classic = ClassicEngine()
        tried_assisted = False
        for asset, distance in registry.nearest_phash(suspect_phash, limit=3):
            embed_params = None
            for embed in reversed(registry.embeds_for(asset.id)):
                if embed["engine"] == "classic":
                    embed_params = embed.get("params") or {}
                    break
            if embed_params and classic.available():
                try:
                    assisted = classic.extract(
                        rgb,
                        key,
                        params=embed_params,
                        target_size=(asset.width, asset.height),
                    )
                except Exception:
                    assisted = None
                tried_assisted = True
                if (
                    assisted is not None
                    and assisted.payload_valid
                    and assisted.code == asset.code
                ):
                    matches.append(
                        _match_record(
                            asset,
                            registry,
                            engine="classic",
                            distance=0,
                            confidence=max(0.5, assisted.bit_confidence),
                            assisted=True,
                            note="pulih setelah resize ke dimensi asli",
                        )
                    )
                    break

        # Visual fallback is deliberately reported as supporting evidence only.
        for asset, phash_dist in registry.nearest_phash(suspect_phash, limit=3):
            candidate = {
                "asset_id": asset.id,
                "owner": asset.owner_name,
                "code": asset.code,
                "phash_distance": int(phash_dist),
                "phash_similarity": round(1.0 - phash_dist / 64.0, 4),
                "signature_valid": registry.verify_signature(asset),
                "orb": None,
            }
            if deep_fallback and asset.filename and Path(asset.filename).exists():
                try:
                    original, _ = load_rgb(asset.filename)
                    orb = orb_similarity(original, rgb)
                    candidate["orb"] = orb
                except Exception as exc:
                    candidate["orb"] = {"score": None, "note": str(exc)}
            fallback["phash_candidates"].append(candidate)

        strong_visual = False
        if fallback["phash_candidates"]:
            first = fallback["phash_candidates"][0]
            orb_score = (first.get("orb") or {}).get("score") or 0.0
            if first["phash_distance"] <= 10 or orb_score >= 0.12:
                strong_visual = True
                asset = registry.get_asset(first["asset_id"])
                if asset is not None:
                    matches.append(
                        _match_record(
                            asset,
                            registry,
                            engine="visual",
                            distance=int(first["phash_distance"]),
                            confidence=min(
                                0.7,
                                max(
                                    0.25,
                                    first["phash_similarity"],
                                    float(orb_score) * 2.0,
                                ),
                            ),
                            assisted=tried_assisted,
                            note="kemiripan visual, watermark tidak terbaca",
                        )
                    )

        if not strong_visual and not tried_assisted:
            notes.append("tidak ada bukti watermark maupun kemiripan visual yang kuat")

    verdict = "NO_MATCH"
    best = None
    if matches:
        matches.sort(
            key=lambda m: (
                m["engine"] == "visual",
                m["hamming"],
                not m["signature_valid"],
                -m["confidence"],
            )
        )
        best = matches[0]
        if best["engine"] == "classic":
            verdict = "WATERMARK_MATCH"
        elif best["engine"] == "wam":
            verdict = "WATERMARK_PROBABLE"
        else:
            verdict = "VISUAL_SIMILARITY"

    if best and not best["signature_valid"]:
        notes.append("PERINGATAN: tanda tangan registry tidak valid")

    if any(r.get("engine") == "classic" and r.get("payload_valid") for r in engine_results):
        notes.append("watermark klasik terdeteksi")
    if any(r.get("engine") == "wam" and r.get("payload_valid") for r in engine_results):
        notes.append("watermark WAM terdeteksi")

    return {
        "tool": "siber",
        "version": __version__,
        "created_at": utcnow(),
        "suspect": {
            "file": str(source_path) if source_path else None,
            "sha256": suspect_sha,
            "phash": suspect_phash,
            "width": int(w),
            "height": int(h),
        },
        "registry": {
            "path": str(registry.paths.db),
            "assets": len(registry.list_assets()),
        },
        "engines": engine_results,
        "match": best,
        "all_matches": matches,
        "fallback": fallback,
        "verdict": verdict,
        "notes": notes,
    }


def verify_file(
    path: str | Path,
    registry: Registry,
    **kwargs,
) -> dict:
    rgb, _ = load_rgb(path)
    return verify_rgb(rgb, registry, source_path=str(path), **kwargs)


def _thumb_b64(rgb: np.ndarray, max_dim: int = 640) -> str:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def render_report_html(report: dict, suspect_rgb: np.ndarray | None = None) -> str:
    esc = html.escape
    match = report.get("match") or {}
    verdict = report.get("verdict", "NO_MATCH")
    badge = {
        "WATERMARK_MATCH": ("#0a7d32", "Watermark cocok"),
        "WATERMARK_PROBABLE": ("#b26a00", "Watermark kemungkinan cocok"),
        "VISUAL_SIMILARITY": ("#7a4bbd", "Kemiripan visual"),
        "NO_MATCH": ("#8a1f1f", "Tidak cocok"),
    }.get(verdict, ("#444", verdict))

    thumb = ""
    if suspect_rgb is not None:
        thumb = (
            f'<img class="thumb" src="data:image/jpeg;base64,{_thumb_b64(suspect_rgb)}" '
            f'alt="suspect">'
        )

    engine_rows = []
    for item in report.get("engines", []):
        status = "valid" if item.get("payload_valid") else "tidak valid"
        engine_rows.append(
            "<tr>"
            f"<td>{esc(str(item.get('engine')))}</td>"
            f"<td>{esc(str(item.get('code')))}</td>"
            f"<td>{esc(status)}</td>"
            f"<td>{esc(str(item.get('bit_confidence')))}</td>"
            f"<td>{esc(str(item.get('note') or ''))}</td>"
            "</tr>"
        )

    fallback_rows = []
    for item in report.get("fallback", {}).get("phash_candidates", []):
        orb = (item.get("orb") or {}).get("score")
        fallback_rows.append(
            "<tr>"
            f"<td>{esc(str(item.get('owner')))}</td>"
            f"<td>{esc(str(item.get('code')))}</td>"
            f"<td>{esc(str(item.get('phash_distance')))}</td>"
            f"<td>{esc(str(orb))}</td>"
            "</tr>"
        )

    signature = (
        "valid" if match.get("signature_valid") else ("tidak valid" if match else "-")
    )
    match_html = ""
    if match:
        match_html = f"""
        <div class="grid">
          <div><span>Aset</span><b>{esc(str(match.get('asset_id')))}</b></div>
          <div><span>Pemilik</span><b>{esc(str(match.get('owner')))}</b></div>
          <div><span>Kode</span><b>{esc(str(match.get('code')))}</b></div>
          <div><span>Engine</span><b>{esc(str(match.get('engine')))}</b></div>
          <div><span>Hamming</span><b>{esc(str(match.get('hamming')))}</b></div>
          <div><span>Keyakinan</span><b>{esc(str(match.get('confidence')))}</b></div>
          <div><span>Tanda tangan</span><b>{esc(signature)}</b></div>
          <div><span>Terdaftar</span><b>{esc(str(match.get('created_at')))}</b></div>
        </div>
        """

    notes = "".join(f"<li>{esc(str(n))}</li>" for n in report.get("notes", []))
    suspect = report.get("suspect", {})
    return f"""<!doctype html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Laporan verifikasi siber</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         margin: 0; background: #f5f6f8; color: #1f2430; }}
  main {{ max-width: 920px; margin: 32px auto; padding: 0 20px 60px; }}
  .card {{ background: #fff; border-radius: 14px; padding: 22px 24px;
           box-shadow: 0 8px 28px rgba(20,30,50,.08); margin-bottom: 18px; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; }}
  .sub {{ color: #687080; font-size: 13px; }}
  .badge {{ display: inline-block; margin: 14px 0 4px; padding: 8px 14px;
            border-radius: 999px; color: #fff; font-weight: 700;
            background: {badge[0]}; }}
  .thumb {{ width: 100%; max-height: 380px; object-fit: contain;
            background: #eef0f3; border-radius: 10px; margin-top: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e7e9ee; }}
  th {{ color: #687080; font-weight: 600; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit,minmax(200px,1fr));
           gap: 12px; margin-top: 10px; }}
  .grid div {{ background: #f7f8fa; border-radius: 9px; padding: 10px 12px; }}
  .grid span {{ display: block; color: #687080; font-size: 12px; margin-bottom: 3px; }}
  code {{ background: #f1f2f5; padding: 2px 5px; border-radius: 4px; }}
  ul {{ margin: 8px 0 0; padding-left: 20px; }}
  footer {{ color: #8b92a1; font-size: 12px; margin-top: 8px; }}
</style></head><body><main>
  <div class="card">
    <h1>Laporan verifikasi kepemilikan</h1>
    <div class="sub">siber {esc(__version__)} · {esc(str(report.get('created_at')))}</div>
    <div class="badge">{esc(badge[1])}</div>
    {thumb}
    <div class="grid">
      <div><span>File</span><b>{esc(str(suspect.get('file')))}</b></div>
      <div><span>Dimensi</span><b>{esc(str(suspect.get('width')))} × {esc(str(suspect.get('height')))}</b></div>
      <div><span>SHA-256</span><b style="word-break:break-all">{esc(str(suspect.get('sha256')))}</b></div>
      <div><span>pHash</span><b>{esc(str(suspect.get('phash')))}</b></div>
    </div>
  </div>
  <div class="card">
    <h1>Hasil pencocokan</h1>
    {match_html or '<p>Tidak ada aset registry yang cocok.</p>'}
  </div>
  <div class="card">
    <h1>Ekstraksi watermark</h1>
    <table><thead><tr><th>Engine</th><th>Kode</th><th>Status</th><th>Keyakinan</th><th>Catatan</th></tr></thead>
    <tbody>{''.join(engine_rows) or '<tr><td colspan="5">-</td></tr>'}</tbody></table>
  </div>
  <div class="card">
    <h1>Kandidat visual (fallback)</h1>
    <table><thead><tr><th>Pemilik</th><th>Kode</th><th>pHash distance</th><th>ORB score</th></tr></thead>
    <tbody>{''.join(fallback_rows) or '<tr><td colspan="4">-</td></tr>'}</tbody></table>
  </div>
  <div class="card">
    <h1>Catatan</h1>
    <ul>{notes or '<li>Tidak ada catatan.</li>'}</ul>
  </div>
  <footer>Laporan ini adalah alat bantu bukti, bukan jaminan hukum. Registry:
  {esc(str(report.get('registry', {}).get('path')))}</footer>
</main></body></html>
"""


def write_report(report: dict, path: str | Path, suspect_rgb: np.ndarray | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".html", ".htm"):
        path.write_text(render_report_html(report, suspect_rgb), encoding="utf-8")
    else:
        import json

        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


__all__ = ["get_engine", "verify_rgb", "verify_file", "write_report"]
