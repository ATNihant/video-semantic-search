"""
registry.py — SQLite-backed registry that tracks which files have been indexed.

Each file's path, mtime, and size are stored so that the ingest pipeline
can skip work that is already up-to-date.
"""

import os
import sqlite3
import time

from src.config import DB_PATH


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

def get_db() -> sqlite3.Connection:
    """Open (or create) the registry database and ensure the schema exists."""
    db = sqlite3.connect(DB_PATH, check_same_thread=False)
    db.execute("""
        CREATE TABLE IF NOT EXISTS processed_files (
            path        TEXT PRIMARY KEY,
            file_type   TEXT,
            mtime       REAL,
            size_bytes  INTEGER,
            frame_count INTEGER,
            indexed_at  REAL
        )
    """)
    db.commit()
    return db


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------

def is_processed(db: sqlite3.Connection, path: str) -> bool:
    """Return True if *path* is in the registry and its mtime/size match disk."""
    row = db.execute(
        "SELECT mtime, size_bytes FROM processed_files WHERE path = ?", (path,)
    ).fetchone()
    if not row:
        return False
    return (row[0] == os.path.getmtime(path) and
            row[1] == os.path.getsize(path))


def mark_processed(
    db: sqlite3.Connection,
    path: str,
    file_type: str,
    frame_count: int | None = None,
) -> None:
    """Insert or replace the registry entry for *path*."""
    db.execute("""
        INSERT OR REPLACE INTO processed_files
            (path, file_type, mtime, size_bytes, frame_count, indexed_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (path, file_type, os.path.getmtime(path),
          os.path.getsize(path), frame_count, time.time()))
    db.commit()


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def registry_summary(db: sqlite3.Connection) -> None:
    """Print a one-line summary per media type stored in the registry."""
    rows = db.execute("""
        SELECT file_type, COUNT(*), SUM(frame_count)
        FROM processed_files GROUP BY file_type
    """).fetchall()
    for ftype, count, frames in rows:
        if ftype == "video":
            print(f"  Registry: {count} videos  ({int(frames or 0)} frames)")
        else:
            print(f"  Registry: {count} images")
