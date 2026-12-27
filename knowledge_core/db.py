"""Standalone pure-stdlib SQLite WAL connection helper for knowledge_core."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any


def apply_pragmas(conn: sqlite3.Connection) -> None:
    """Apply WAL durability, NORMAL sync, busy timeout, and FK constraints."""
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
    except sqlite3.OperationalError:
        pass
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA foreign_keys=ON;")


def connect(db_path: str | Path = ":memory:", *, row_factory: Any = sqlite3.Row) -> sqlite3.Connection:
    """Open a thread-safe SQLite connection for knowledge_graph.db."""
    is_mem = str(db_path) == ":memory:"
    if not is_mem:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0, check_same_thread=False)
    conn.row_factory = row_factory
    apply_pragmas(conn)
    return conn
