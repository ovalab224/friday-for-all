"""experiment_manager.py - Pure-stdlib Phase telemetry and A/B regression tracker."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Optional

from .db import apply_pragmas, connect as db_connect

_EXPERIMENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiment_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    phase TEXT NOT NULL,
    run_name TEXT NOT NULL,
    task_completion_rate REAL,
    retrieval_precision REAL,
    avg_latency_ms REAL,
    peak_rss_mb REAL,
    notes TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_experiment_phase_created
    ON experiment_runs(phase, created_at DESC);
"""


def _delta(curr: Optional[float], prev: Optional[float]) -> Optional[float]:
    if curr is None or prev is None:
        return None
    return round(float(curr) - float(prev), 4)


class ExperimentManager:
    """WAL SQLite telemetry tracker storing benchmarks across assistant phases."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        conn: sqlite3.Connection | None = None,
        lock: threading.RLock | None = None,
    ) -> None:
        self.db_path: str | Path = ":memory:" if str(db_path) == ":memory:" else Path(db_path)
        self._owns_conn = conn is None
        self._lock = lock if lock is not None else threading.RLock()
        if conn is not None:
            self.conn = conn
            if self.conn.row_factory is None:
                self.conn.row_factory = sqlite3.Row
            apply_pragmas(self.conn)
        else:
            self.conn = db_connect(self.db_path, row_factory=sqlite3.Row)
        with self._lock:
            self.conn.executescript(_EXPERIMENT_SCHEMA)
            self.conn.commit()

    def record_run(
        self,
        phase: str,
        run_name: str,
        *,
        task_completion_rate: Optional[float] = None,
        retrieval_precision: Optional[float] = None,
        avg_latency_ms: Optional[float] = None,
        peak_rss_mb: Optional[float] = None,
        notes: str = "",
    ) -> dict[str, Any]:
        clean_phase = str(phase or "unknown").strip()
        clean_name = str(run_name or "unnamed").strip()
        now = time.time()
        with self._lock:
            cur = self.conn.execute(
                """
                INSERT INTO experiment_runs
                    (phase, run_name, task_completion_rate, retrieval_precision, avg_latency_ms, peak_rss_mb, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_phase,
                    clean_name,
                    float(task_completion_rate) if task_completion_rate is not None else None,
                    float(retrieval_precision) if retrieval_precision is not None else None,
                    float(avg_latency_ms) if avg_latency_ms is not None else None,
                    float(peak_rss_mb) if peak_rss_mb is not None else None,
                    str(notes or "").strip(),
                    now,
                ),
            )
            row_id = int(cur.lastrowid)
            self.conn.commit()
            row = self.conn.execute("SELECT * FROM experiment_runs WHERE id = ?", (row_id,)).fetchone()
            return dict(row) if row is not None else {"id": row_id}

    def list_runs(self, *, phase: Optional[str] = None, limit: int = 20) -> list[dict[str, Any]]:
        lim = max(1, int(limit))
        with self._lock:
            if phase:
                rows = self.conn.execute(
                    "SELECT * FROM experiment_runs WHERE phase = ? ORDER BY created_at DESC, id DESC LIMIT ?",
                    (phase.strip(), lim),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT * FROM experiment_runs ORDER BY created_at DESC, id DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            return [dict(r) for r in rows]

    def compare_latest(self, phase: Optional[str] = None) -> dict[str, Any]:
        """Compare the two most recent experiment runs and return signed metric deltas."""
        runs = self.list_runs(phase=phase, limit=2)
        if not runs:
            return {"ok": False, "count": 0, "latest": None, "previous": None, "deltas": {}}
        if len(runs) == 1:
            return {"ok": True, "count": 1, "latest": runs[0], "previous": None, "deltas": {}}

        latest, previous = runs[0], runs[1]
        deltas = {
            "task_completion_delta": _delta(latest["task_completion_rate"], previous["task_completion_rate"]),
            "retrieval_precision_delta": _delta(latest["retrieval_precision"], previous["retrieval_precision"]),
            "avg_latency_delta_ms": _delta(latest["avg_latency_ms"], previous["avg_latency_ms"]),
            "peak_rss_delta_mb": _delta(latest["peak_rss_mb"], previous["peak_rss_mb"]),
        }
        return {
            "ok": True,
            "count": 2,
            "latest": latest,
            "previous": previous,
            "deltas": deltas,
        }

    def close(self) -> None:
        if self._owns_conn and self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
