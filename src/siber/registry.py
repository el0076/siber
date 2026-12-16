"""SQLite ownership registry with Ed25519-signed asset records."""

from __future__ import annotations

import base64
import json
import secrets
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .config import ProjectPaths, save_config
from .phash import hamming_distance


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Owner:
    id: int
    name: str
    contact: str | None
    created_at: str


@dataclass
class Asset:
    id: str
    owner_id: int
    code: int
    sha256: str
    phash: str
    width: int
    height: int
    filename: str | None
    created_at: str
    signature: str
    owner_name: str | None = None

    @property
    def code_bits(self) -> list[int]:
        return [(self.code >> (31 - i)) & 1 for i in range(32)]


class RegistryError(RuntimeError):
    pass


def asset_message(
    asset_id: str,
    owner_id: int,
    code: int,
    sha256: str,
    phash: str,
    width: int,
    height: int,
    created_at: str,
) -> bytes:
    return (
        f"siber-asset-v1|{asset_id}|{owner_id}|{code}|{sha256}|{phash}|"
        f"{width}x{height}|{created_at}"
    ).encode("utf-8")


def initialize_project(paths: ProjectPaths) -> None:
    if paths.initialized:
        raise RegistryError(f"Proyek sudah diinisialisasi di {paths.root}")
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.keys_dir.mkdir(parents=True, exist_ok=True)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    private = Ed25519PrivateKey.generate()
    paths.private_key.write_bytes(
        private.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    paths.private_key.chmod(0o600)
    paths.public_key.write_bytes(
        private.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    paths.watermark_key.write_bytes(secrets.token_bytes(32))
    paths.watermark_key.chmod(0o600)

    conn = sqlite3.connect(paths.db)
    try:
        conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS owners (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                contact TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS assets (
                id TEXT PRIMARY KEY,
                owner_id INTEGER NOT NULL REFERENCES owners(id),
                code INTEGER NOT NULL UNIQUE,
                sha256 TEXT NOT NULL,
                phash TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                filename TEXT,
                created_at TEXT NOT NULL,
                signature TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS embeds (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                asset_id TEXT NOT NULL REFERENCES assets(id),
                engine TEXT NOT NULL,
                output TEXT,
                output_sha256 TEXT,
                params TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_assets_code ON assets(code);
            CREATE INDEX IF NOT EXISTS idx_embeds_asset ON embeds(asset_id);
            CREATE INDEX IF NOT EXISTS idx_embeds_engine ON embeds(engine);
            """
        )
        conn.commit()
    finally:
        conn.close()

    save_config(
        paths,
        {"default_engine": "classic", "default_strength": "medium", "version": 1},
    )


class Registry:
    def __init__(self, paths: ProjectPaths):
        self.paths = paths
        if not paths.initialized:
            raise RegistryError("registry belum diinisialisasi")
        self._private: Ed25519PrivateKey | None = None
        self._public: Ed25519PublicKey | None = None

    # -- keys ---------------------------------------------------------
    def _private_key(self) -> Ed25519PrivateKey:
        if self._private is None:
            key = serialization.load_pem_private_key(
                self.paths.private_key.read_bytes(), password=None
            )
            if not isinstance(key, Ed25519PrivateKey):
                raise RegistryError("private key bukan Ed25519")
            self._private = key
        return self._private

    def _public_key(self) -> Ed25519PublicKey:
        if self._public is None:
            key = serialization.load_pem_public_key(self.paths.public_key.read_bytes())
            if not isinstance(key, Ed25519PublicKey):
                raise RegistryError("public key bukan Ed25519")
            self._public = key
        return self._public

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.paths.db)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    # -- owners -------------------------------------------------------
    def add_owner(self, name: str, contact: str | None = None) -> tuple[Owner, bool]:
        name = name.strip()
        if not name:
            raise RegistryError("nama pemilik tidak boleh kosong")
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM owners WHERE name = ?", (name,)).fetchone()
            if row:
                return _owner(row), False
            created = utcnow()
            cur = conn.execute(
                "INSERT INTO owners(name, contact, created_at) VALUES (?, ?, ?)",
                (name, contact, created),
            )
            owner_id = int(cur.lastrowid)
            conn.commit()
            return Owner(owner_id, name, contact, created), True

    def list_owners(self) -> list[Owner]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM owners ORDER BY id").fetchall()
        return [_owner(r) for r in rows]

    def get_owner(self, owner_id: int) -> Owner | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM owners WHERE id = ?", (owner_id,)).fetchone()
        return _owner(row) if row else None

    # -- assets -------------------------------------------------------
    def add_asset(
        self,
        owner_id: int,
        *,
        sha256: str,
        phash: str,
        width: int,
        height: int,
        filename: str | None = None,
        code: int | None = None,
    ) -> Asset:
        if self.get_owner(owner_id) is None:
            raise RegistryError(f"pemilik id={owner_id} tidak ditemukan")
        with self._connect() as conn:
            if code is None:
                code = self._allocate_code(conn)
            else:
                if not (0 <= code < 1 << 32):
                    raise RegistryError("kode harus 32-bit")
                exists = conn.execute(
                    "SELECT 1 FROM assets WHERE code = ?", (code,)
                ).fetchone()
                if exists:
                    raise RegistryError(f"kode {code} sudah dipakai")
            asset_id = str(uuid.uuid4())
            created = utcnow()
            message = asset_message(
                asset_id, owner_id, code, sha256, phash, width, height, created
            )
            signature = base64.b64encode(self._private_key().sign(message)).decode("ascii")
            conn.execute(
                """
                INSERT INTO assets
                (id, owner_id, code, sha256, phash, width, height, filename,
                 created_at, signature)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asset_id,
                    owner_id,
                    code,
                    sha256,
                    phash,
                    width,
                    height,
                    filename,
                    created,
                    signature,
                ),
            )
            conn.commit()
            row = conn.execute(
                """
                SELECT a.*, o.name AS owner_name
                FROM assets a JOIN owners o ON o.id = a.owner_id
                WHERE a.id = ?
                """,
                (asset_id,),
            ).fetchone()
            return _asset(row)

    @staticmethod
    def _allocate_code(conn: sqlite3.Connection) -> int:
        for _ in range(1000):
            code = secrets.randbits(32)
            if code == 0:
                continue
            if conn.execute("SELECT 1 FROM assets WHERE code = ?", (code,)).fetchone():
                continue
            return code
        raise RegistryError("gagal mengalokasikan kode aset unik")

    def get_asset(self, asset_or_prefix: str) -> Asset | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT a.*, o.name AS owner_name
                FROM assets a JOIN owners o ON o.id = a.owner_id
                WHERE a.id = ?
                """,
                (asset_or_prefix,),
            ).fetchone()
            if row:
                return _asset(row)
            rows = conn.execute(
                """
                SELECT a.*, o.name AS owner_name
                FROM assets a JOIN owners o ON o.id = a.owner_id
                WHERE a.id LIKE ?
                ORDER BY a.created_at
                """,
                (asset_or_prefix + "%",),
            ).fetchall()
        if len(rows) == 1:
            return _asset(rows[0])
        if len(rows) > 1:
            raise RegistryError(f"ID aset '{asset_or_prefix}' ambigu ({len(rows)} kandidat)")
        return None

    def get_asset_by_code(self, code: int) -> Asset | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT a.*, o.name AS owner_name
                FROM assets a JOIN owners o ON o.id = a.owner_id
                WHERE a.code = ?
                """,
                (code,),
            ).fetchone()
        return _asset(row) if row else None

    def list_assets(self) -> list[Asset]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.*, o.name AS owner_name
                FROM assets a JOIN owners o ON o.id = a.owner_id
                ORDER BY a.created_at DESC
                """
            ).fetchall()
        return [_asset(r) for r in rows]

    def asset_engines(self, asset_id: str) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT engine FROM embeds WHERE asset_id = ?", (asset_id,)
            ).fetchall()
        return [r["engine"] for r in rows]

    def assets_by_engine(self, engine: str | None = None) -> list[Asset]:
        sql = """
            SELECT a.*, o.name AS owner_name
            FROM assets a JOIN owners o ON o.id = a.owner_id
        """
        params: tuple = ()
        if engine:
            sql += " WHERE EXISTS (SELECT 1 FROM embeds e WHERE e.asset_id = a.id AND e.engine = ?)"
            params = (engine,)
        sql += " ORDER BY a.created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_asset(r) for r in rows]

    def record_embed(
        self,
        asset_id: str,
        engine: str,
        *,
        output: str | None,
        output_sha256: str | None,
        params: dict | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO embeds(asset_id, engine, output, output_sha256, params, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    asset_id,
                    engine,
                    output,
                    output_sha256,
                    json.dumps(params or {}, sort_keys=True),
                    utcnow(),
                ),
            )
            conn.commit()

    def embeds_for(self, asset_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM embeds WHERE asset_id = ? ORDER BY created_at", (asset_id,)
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            try:
                item["params"] = json.loads(item["params"] or "{}")
            except json.JSONDecodeError:
                item["params"] = {}
            result.append(item)
        return result

    # -- verification helpers ----------------------------------------
    def verify_signature(self, asset: Asset) -> bool:
        message = asset_message(
            asset.id,
            asset.owner_id,
            asset.code,
            asset.sha256,
            asset.phash,
            asset.width,
            asset.height,
            asset.created_at,
        )
        try:
            self._public_key().verify(base64.b64decode(asset.signature), message)
            return True
        except Exception:
            return False

    def nearest_codes(
        self, code: int, max_hamming: int = 3, engine: str | None = None
    ) -> list[tuple[Asset, int]]:
        candidates = self.assets_by_engine(engine)
        result = [(asset, hamming_distance(code, asset.code)) for asset in candidates]
        result = [(asset, dist) for asset, dist in result if dist <= max_hamming]
        result.sort(key=lambda item: item[1])
        return result

    def nearest_phash(self, phash: str, limit: int = 5) -> list[tuple[Asset, int]]:
        target = int(phash, 16)
        scored = []
        for asset in self.assets_by_engine():
            try:
                value = int(asset.phash, 16)
            except (TypeError, ValueError):
                continue
            scored.append((asset, hamming_distance(target, value)))
        scored.sort(key=lambda item: item[1])
        return scored[:limit]

    def stats(self) -> dict:
        with self._connect() as conn:
            owners = conn.execute("SELECT COUNT(*) FROM owners").fetchone()[0]
            assets = conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
            embeds = conn.execute("SELECT COUNT(*) FROM embeds").fetchone()[0]
            engines = conn.execute(
                "SELECT engine, COUNT(*) FROM embeds GROUP BY engine"
            ).fetchall()
        return {
            "owners": owners,
            "assets": assets,
            "embeds": embeds,
            "engines": {row[0]: row[1] for row in engines},
        }


def _owner(row: sqlite3.Row) -> Owner:
    return Owner(
        id=int(row["id"]),
        name=row["name"],
        contact=row["contact"],
        created_at=row["created_at"],
    )


def _asset(row: sqlite3.Row) -> Asset:
    return Asset(
        id=row["id"],
        owner_id=int(row["owner_id"]),
        code=int(row["code"]),
        sha256=row["sha256"],
        phash=row["phash"],
        width=int(row["width"]),
        height=int(row["height"]),
        filename=row["filename"],
        created_at=row["created_at"],
        signature=row["signature"],
        owner_name=row["owner_name"] if "owner_name" in row.keys() else None,
    )
