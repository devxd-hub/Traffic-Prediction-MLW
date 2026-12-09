"""Cross-Platform Backup & Isolated Recovery Tool for ROADGUARD (C50).

Supports:
- SQLite online backup & restore (used cleanly in local/dev/test verification)
- PostgreSQL `pg_dump -Fc` & `pg_restore` (when PostgreSQL CLI + DSN are configured)
- Knowledge corpus (`data/knowledge`), model artifact metadata (`models`), and sanitized manifest + SHA256 verification.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sqlite_path_from_url(database_url: str) -> Path:
    raw = database_url.strip()
    if raw.startswith("sqlite:///"):
        raw = raw[len("sqlite:///"):]
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def backup_sqlite_db(source_url: str, target_file: Path) -> Path:
    src_path = _sqlite_path_from_url(source_url)
    if not src_path.exists():
        raise FileNotFoundError(f"SQLite source database not found: {src_path}")
    target_file.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(src_path)) as src_conn, sqlite3.connect(str(target_file)) as dst_conn:
        src_conn.backup(dst_conn)
    return target_file


def restore_sqlite_db(backup_file: Path, target_url: str) -> Path:
    if not backup_file.exists():
        raise FileNotFoundError(f"Backup SQLite file not found: {backup_file}")
    dst_path = _sqlite_path_from_url(target_url)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(backup_file)) as src_conn, sqlite3.connect(str(dst_path)) as dst_conn:
        src_conn.backup(dst_conn)
    return dst_path


def create_backup_bundle(
    *,
    database_url: str,
    backup_root: Path = PROJECT_ROOT / "backups",
    knowledge_dir: Optional[Path] = PROJECT_ROOT / "data" / "knowledge",
    models_dir: Optional[Path] = PROJECT_ROOT / "models",
    include_artifacts: bool = True,
) -> Dict[str, Any]:
    """Create timestamped ROADGUARD backup bundle with SHA256 integrity manifest."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bundle_dir = Path(backup_root) / f"roadguard_backup_{stamp}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    checksums: Dict[str, str] = {}
    url = database_url.strip()

    if url.startswith("sqlite:///"):
        db_dump_path = bundle_dir / "database.sqlite"
        backup_sqlite_db(url, db_dump_path)
        db_mode = "sqlite"
    elif url.startswith("postgresql"):
        db_dump_path = bundle_dir / "database.dump"
        pg_url = url.replace("postgresql+psycopg2://", "postgresql://").replace("postgresql+psycopg://", "postgresql://")
        subprocess.run(
            ["pg_dump", "--format=custom", f"--dbname={pg_url}", f"--file={db_dump_path}"],
            check=True,
        )
        db_mode = "postgresql"
    else:
        raise ValueError(f"Unsupported database scheme for backup: {url.split('://', 1)[0]}")

    checksums[db_dump_path.name] = sha256_file(db_dump_path)

    knowledge_archived = False
    if include_artifacts and knowledge_dir and Path(knowledge_dir).exists():
        arch_base = bundle_dir / "knowledge_store"
        shutil.make_archive(str(arch_base), "zip", root_dir=str(knowledge_dir))
        zip_path = bundle_dir / "knowledge_store.zip"
        checksums[zip_path.name] = sha256_file(zip_path)
        knowledge_archived = True

    models_manifest: Dict[str, str] = {}
    if include_artifacts and models_dir and Path(models_dir).exists():
        for p in sorted(Path(models_dir).rglob("*")):
            if p.is_file():
                rel = p.relative_to(Path(models_dir)).as_posix()
                models_manifest[rel] = sha256_file(p)
        (bundle_dir / "models_sha256_manifest.json").write_text(
            json.dumps(models_manifest, indent=2),
            encoding="utf-8",
        )
        checksums["models_sha256_manifest.json"] = sha256_file(bundle_dir / "models_sha256_manifest.json")

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "database_mode": db_mode,
        "database_backup_file": db_dump_path.name,
        "knowledge_archived": knowledge_archived,
        "models_hashed_count": len(models_manifest),
        "sha256": checksums,
        "note": "Secrets and .env files are intentionally excluded from backup archives.",
    }
    (bundle_dir / "backup_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"bundle_dir": str(bundle_dir), **manifest}


def restore_backup_bundle(
    *,
    bundle_dir: Path,
    target_database_url: str,
    target_knowledge_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify SHA256 checksums and restore database (+ optional knowledge archive) into target location."""
    manifest_path = Path(bundle_dir) / "backup_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"backup_manifest.json missing in {bundle_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for fname, expected_hash in manifest["sha256"].items():
        fpath = Path(bundle_dir) / fname
        actual_hash = sha256_file(fpath)
        if actual_hash != expected_hash:
            raise ValueError(f"Checksum mismatch for {fname}: expected {expected_hash}, got {actual_hash}")

    db_file = Path(bundle_dir) / manifest["database_backup_file"]
    mode = manifest["database_mode"]
    dst_url = target_database_url.strip()

    if mode == "sqlite" and dst_url.startswith("sqlite:///"):
        restored_db = str(restore_sqlite_db(db_file, dst_url))
    elif mode == "postgresql" and dst_url.startswith("postgresql"):
        pg_url = dst_url.replace("postgresql+psycopg2://", "postgresql://").replace("postgresql+psycopg://", "postgresql://")
        subprocess.run(
            ["pg_restore", "--clean", "--if-exists", f"--dbname={pg_url}", str(db_file)],
            check=True,
        )
        restored_db = "postgresql_target"
    else:
        raise ValueError(f"Incompatible backup mode '{mode}' vs target URL scheme.")

    if target_knowledge_dir is not None and manifest.get("knowledge_archived"):
        zip_path = Path(bundle_dir) / "knowledge_store.zip"
        Path(target_knowledge_dir).mkdir(parents=True, exist_ok=True)
        shutil.unpack_archive(str(zip_path), str(target_knowledge_dir), "zip")

    return {"status": "RESTORED", "restored_database": restored_db, "checksums_verified": len(manifest["sha256"])}


def main() -> int:
    parser = argparse.ArgumentParser(description="ROADGUARD Backup & Recovery CLI (C50)")
    sub = parser.add_subparsers(dest="action", required=True)

    p_bak = sub.add_parser("backup", help="Create verified backup bundle")
    p_bak.add_argument("--database-url", default=os.environ.get("ROADGUARD_DATABASE_URL", "sqlite:///./roadguard_backend.db"))
    p_bak.add_argument("--backup-root", default=str(PROJECT_ROOT / "backups"))
    p_bak.add_argument("--skip-artifacts", action="store_true")

    p_res = sub.add_parser("restore", help="Verify checksums & restore bundle")
    p_res.add_argument("--bundle-dir", required=True)
    p_res.add_argument("--target-database-url", required=True)
    p_res.add_argument("--target-knowledge-dir", default=None)

    args = parser.parse_args()
    if args.action == "backup":
        out = create_backup_bundle(
            database_url=args.database_url,
            backup_root=Path(args.backup_root),
            include_artifacts=not args.skip_artifacts,
        )
        print(json.dumps(out, indent=2))
    else:
        out = restore_backup_bundle(
            bundle_dir=Path(args.bundle_dir),
            target_database_url=args.target_database_url,
            target_knowledge_dir=Path(args.target_knowledge_dir) if args.target_knowledge_dir else None,
        )
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
