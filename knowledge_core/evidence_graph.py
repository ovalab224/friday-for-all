"""Phase 6A: Hybrid editable knowledge graph with staging quarantine and skill health."""

from __future__ import annotations

import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import db as schema

VALID_PAYLOAD_TYPES = frozenset({"explanation", "formula", "evidence", "rule"})
SINGLETON_PAYLOAD_TYPES = frozenset({"explanation", "formula", "rule"})
VALID_PROVENANCES = frozenset(
    {"user_taught", "verified_code", "distilled_doc", "unverified_research"}
)
VALID_PAYLOAD_STATUSES = frozenset({"trusted", "unverified_research", "archived"})
VALID_SKILL_STATUSES = frozenset({"active", "quarantined"})

SKILL_FAILURE_PENALTY = 0.35
SKILL_RECOVERY_BOOST = 0.10
SKILL_QUARANTINE_THRESHOLD = 0.85

_UNSET = object()

_PHASE6A_SCHEMA = """
CREATE TABLE IF NOT EXISTS node_payloads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_key TEXT NOT NULL COLLATE NOCASE,
    payload_type TEXT NOT NULL CHECK(payload_type IN ('explanation', 'formula', 'evidence', 'rule')),
    content TEXT NOT NULL,
    formula TEXT,
    source_url TEXT,
    provenance TEXT NOT NULL CHECK(provenance IN ('user_taught', 'verified_code', 'distilled_doc', 'unverified_research')),
    status TEXT NOT NULL CHECK(status IN ('trusted', 'unverified_research', 'archived')),
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_node_payloads_lookup
    ON node_payloads(node_key, status, payload_type);

CREATE INDEX IF NOT EXISTS idx_node_payloads_slot
    ON node_payloads(node_key, payload_type, status);

CREATE TABLE IF NOT EXISTS skill_nodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    signature TEXT NOT NULL,
    docstring TEXT NOT NULL,
    source_code TEXT NOT NULL,
    test_code TEXT NOT NULL,
    health_score REAL NOT NULL DEFAULT 1.0 CHECK(health_score >= 0.0 AND health_score <= 1.0),
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'quarantined')),
    run_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_skill_nodes_status
    ON skill_nodes(status, name);
"""


def _clean_text(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _normalize_optional(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}


class EvidenceGraph:
    """WAL-mode SQLite companion store for editable node payloads and crystallized skills."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        self.db_path: str | Path = (
            ":memory:" if str(db_path) == ":memory:" else Path(db_path)
        )
        self._owns_conn = conn is None
        if conn is not None:
            self.conn = conn
            if self.conn.row_factory is None:
                self.conn.row_factory = sqlite3.Row
            schema.apply_pragmas(self.conn)
        else:
            self.conn = schema.connect(self.db_path, row_factory=sqlite3.Row)
        self._closed = False
        self._sp_counter = 0
        self.conn.executescript(_PHASE6A_SCHEMA)

    def _ensure_open(self) -> None:
        if self._closed:
            raise sqlite3.ProgrammingError("Cannot operate on a closed EvidenceGraph")

    def close(self) -> None:
        """Close the owned SQLite connection deterministically (idempotent)."""
        if not self._closed:
            try:
                if self._owns_conn:
                    self.conn.close()
            finally:
                self._closed = True

    def __enter__(self) -> "EvidenceGraph":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[None]:
        """Run multi-statement mutations atomically with savepoint safety."""
        self._ensure_open()
        if self.conn.in_transaction:
            self._sp_counter += 1
            sp_name = f"p6a_sp_{self._sp_counter}"
            self.conn.execute(f"SAVEPOINT {sp_name}")
            try:
                yield
            except BaseException:
                self.conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                self.conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                raise
            else:
                self.conn.execute(f"RELEASE SAVEPOINT {sp_name}")
        else:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self.conn.rollback()
                raise
            else:
                self.conn.commit()

    def _assert_can_replace_singleton(
        self,
        node_key: str,
        payload_type: str,
        *,
        exclude_id: int | None = None,
        incoming_provenance: str,
        force: bool,
    ) -> list[int]:
        if payload_type not in SINGLETON_PAYLOAD_TYPES:
            return []
        rows = self.conn.execute(
            "SELECT id, provenance FROM node_payloads "
            "WHERE node_key = ? AND payload_type = ? AND status = 'trusted'",
            (node_key, payload_type),
        ).fetchall()
        archive_ids: list[int] = []
        for row in rows:
            if exclude_id is not None and row["id"] == exclude_id:
                continue
            if (
                row["provenance"] == "user_taught"
                and incoming_provenance != "user_taught"
                and not force
            ):
                raise ValueError(
                    f"Cannot overwrite trusted user_taught payload ({node_key}, {payload_type}) "
                    "without force=True"
                )
            archive_ids.append(int(row["id"]))
        return archive_ids

    def _archive_ids(self, payload_ids: list[int], now: float) -> None:
        if not payload_ids:
            return
        placeholders = ", ".join("?" for _ in payload_ids)
        self.conn.execute(
            f"UPDATE node_payloads SET status = 'archived', updated_at = ? "
            f"WHERE id IN ({placeholders})",
            (now, *payload_ids),
        )

    def upsert_payload(
        self,
        node_key: str,
        payload_type: str,
        content: str,
        *,
        formula: str | None = None,
        source_url: str | None = None,
        provenance: str = "user_taught",
        status: str | None = None,
        force: bool = False,
    ) -> int:
        """Insert or update a node payload while enforcing staging quarantine."""
        clean_key = _clean_text(node_key, "node_key")
        if payload_type not in VALID_PAYLOAD_TYPES:
            raise ValueError(f"Invalid payload_type: {payload_type!r}")
        if provenance not in VALID_PROVENANCES:
            raise ValueError(f"Invalid provenance: {provenance!r}")
        clean_content = _clean_text(content, "content")
        clean_formula = _normalize_optional(formula)
        clean_url = _normalize_optional(source_url)
        now = time.time()

        if provenance == "unverified_research":
            effective_status = "unverified_research"
        else:
            effective_status = "trusted" if status is None else status
            if effective_status not in VALID_PAYLOAD_STATUSES:
                raise ValueError(f"Invalid status: {effective_status!r}")

        with self._tx():
            if effective_status == "unverified_research":
                if clean_url is not None:
                    existing = self.conn.execute(
                        "SELECT id FROM node_payloads "
                        "WHERE node_key = ? AND payload_type = ? "
                        "AND status = 'unverified_research' AND source_url = ?",
                        (clean_key, payload_type, clean_url),
                    ).fetchone()
                    if existing is not None:
                        self.conn.execute(
                            "UPDATE node_payloads SET content = ?, formula = ?, updated_at = ? "
                            "WHERE id = ?",
                            (clean_content, clean_formula, now, existing["id"]),
                        )
                        return int(existing["id"])
                cur = self.conn.execute(
                    "INSERT INTO node_payloads "
                    "(node_key, payload_type, content, formula, source_url, provenance, status, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'unverified_research', ?, ?)",
                    (clean_key, payload_type, clean_content, clean_formula, clean_url, provenance, now, now),
                )
                return int(cur.lastrowid)

            if effective_status == "trusted":
                if payload_type == "evidence" and clean_url is not None:
                    existing = self.conn.execute(
                        "SELECT id FROM node_payloads "
                        "WHERE node_key = ? AND payload_type = 'evidence' "
                        "AND status = 'trusted' AND source_url = ?",
                        (clean_key, clean_url),
                    ).fetchone()
                    if existing is not None:
                        self.conn.execute(
                            "UPDATE node_payloads "
                            "SET content = ?, formula = ?, provenance = ?, updated_at = ? "
                            "WHERE id = ?",
                            (clean_content, clean_formula, provenance, now, existing["id"]),
                        )
                        return int(existing["id"])

                archive_ids = self._assert_can_replace_singleton(
                    clean_key,
                    payload_type,
                    incoming_provenance=provenance,
                    force=force,
                )
                self._archive_ids(archive_ids, now)

            cur = self.conn.execute(
                "INSERT INTO node_payloads "
                "(node_key, payload_type, content, formula, source_url, provenance, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (clean_key, payload_type, clean_content, clean_formula, clean_url, provenance, effective_status, now, now),
            )
            return int(cur.lastrowid)

    def get_payload(self, payload_id: int) -> dict[str, Any] | None:
        self._ensure_open()
        row = self.conn.execute(
            "SELECT * FROM node_payloads WHERE id = ?",
            (payload_id,),
        ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def promote_payload(self, payload_id: int, *, force: bool = False) -> dict[str, Any]:
        """Explicitly promote a staged payload to trusted, guarding user_taught slots."""
        now = time.time()
        with self._tx():
            row = self.conn.execute(
                "SELECT * FROM node_payloads WHERE id = ?",
                (payload_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Payload id={payload_id} not found")
            archive_ids = self._assert_can_replace_singleton(
                row["node_key"],
                row["payload_type"],
                exclude_id=payload_id,
                incoming_provenance=row["provenance"],
                force=force,
            )
            self._archive_ids(archive_ids, now)
            self.conn.execute(
                "UPDATE node_payloads SET status = 'trusted', updated_at = ? WHERE id = ?",
                (now, payload_id),
            )
        promoted = self.get_payload(payload_id)
        assert promoted is not None
        return promoted

    def edit_payload(
        self,
        payload_id: int,
        *,
        content: str | object = _UNSET,
        formula: str | None | object = _UNSET,
        source_url: str | None | object = _UNSET,
        provenance: str | object = _UNSET,
        status: str | object = _UNSET,
        force: bool = False,
    ) -> dict[str, Any]:
        """Edit fields of an existing payload row inside an explicit transaction."""
        now = time.time()
        with self._tx():
            row = self.conn.execute(
                "SELECT * FROM node_payloads WHERE id = ?",
                (payload_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Payload id={payload_id} not found")

            new_content = (
                row["content"] if content is _UNSET else _clean_text(str(content), "content")
            )
            new_formula = (
                row["formula"]
                if formula is _UNSET
                else _normalize_optional(None if formula is None else str(formula))
            )
            new_url = (
                row["source_url"]
                if source_url is _UNSET
                else _normalize_optional(None if source_url is None else str(source_url))
            )
            new_prov = row["provenance"] if provenance is _UNSET else str(provenance)
            if new_prov not in VALID_PROVENANCES:
                raise ValueError(f"Invalid provenance: {new_prov!r}")
            new_status = row["status"] if status is _UNSET else str(status)
            if new_status not in VALID_PAYLOAD_STATUSES:
                raise ValueError(f"Invalid status: {new_status!r}")
            if new_prov == "unverified_research" and new_status == "trusted":
                raise ValueError(
                    "unverified_research payload cannot become trusted without changing provenance"
                )

            if new_status == "trusted" and row["status"] != "trusted":
                archive_ids = self._assert_can_replace_singleton(
                    row["node_key"],
                    row["payload_type"],
                    exclude_id=payload_id,
                    incoming_provenance=new_prov,
                    force=force,
                )
                self._archive_ids(archive_ids, now)

            self.conn.execute(
                "UPDATE node_payloads "
                "SET content = ?, formula = ?, source_url = ?, provenance = ?, status = ?, updated_at = ? "
                "WHERE id = ?",
                (new_content, new_formula, new_url, new_prov, new_status, now, payload_id),
            )
        updated = self.get_payload(payload_id)
        assert updated is not None
        return updated

    def delete_payload(self, payload_id: int) -> bool:
        """Delete a payload row by id; returns True when removed."""
        with self._tx():
            cur = self.conn.execute(
                "DELETE FROM node_payloads WHERE id = ?",
                (payload_id,),
            )
            return cur.rowcount > 0

    def query_node(
        self,
        node_key: str,
        *,
        include_unverified: bool = False,
        payload_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return indexed non-archived payloads for node_key (trusted only by default)."""
        self._ensure_open()
        clean_key = _clean_text(node_key, "node_key")
        statuses = ("trusted", "unverified_research") if include_unverified else ("trusted",)
        status_placeholders = ", ".join("?" for _ in statuses)
        params: list[Any] = [clean_key, *statuses]
        type_clause = ""
        if payload_type is not None:
            if payload_type not in VALID_PAYLOAD_TYPES:
                raise ValueError(f"Invalid payload_type: {payload_type!r}")
            type_clause = " AND payload_type = ?"
            params.append(payload_type)

        rows = self.conn.execute(
            f"SELECT * FROM node_payloads "
            f"WHERE node_key = ? AND status IN ({status_placeholders}){type_clause} "
            f"ORDER BY CASE status WHEN 'trusted' THEN 0 ELSE 1 END, updated_at DESC, id DESC",
            tuple(params),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def search_payloads(
        self,
        query: str,
        *,
        limit: int = 5,
        include_unverified: bool = False,
    ) -> list[dict[str, Any]]:
        """Token-ranked keyword lookup over active payloads."""
        self._ensure_open()
        if limit <= 0 or not isinstance(query, str) or not query.strip():
            return []
        q_lower = query.strip().lower()
        tokens = re.findall(r"[a-z0-9_]+", q_lower)
        statuses = ("trusted", "unverified_research") if include_unverified else ("trusted",)
        placeholders = ", ".join("?" for _ in statuses)
        rows = self.conn.execute(
            f"SELECT * FROM node_payloads WHERE status IN ({placeholders})",
            statuses,
        ).fetchall()

        scored: list[tuple[tuple[int, int, float, int], dict[str, Any]]] = []
        for row in rows:
            item = _row_to_dict(row)
            key_l = item["node_key"].lower()
            content_l = item["content"].lower()
            formula_l = (item["formula"] or "").lower()
            haystack = f"{key_l} {content_l} {formula_l}"

            if tokens:
                hits = sum(1 for tok in tokens if tok in haystack)
                if hits == 0:
                    continue
                exact_key_bonus = 2 if q_lower == key_l or any(t == key_l for t in tokens) else 0
                score = hits + exact_key_bonus
            else:
                if q_lower not in haystack:
                    continue
                score = 1

            is_trusted = 1 if item["status"] == "trusted" else 0
            scored.append(((score, is_trusted, item["updated_at"], item["id"]), item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def upsert_skill(
        self,
        name: str,
        signature: str,
        docstring: str,
        source_code: str,
        test_code: str,
        *,
        health_score: float = 1.0,
        status: str = "active",
    ) -> dict[str, Any]:
        """Insert or replace a crystallized Python skill node."""
        clean_name = _clean_text(name, "name")
        clean_sig = _clean_text(signature, "signature")
        clean_src = _clean_text(source_code, "source_code")
        clean_tests = _clean_text(test_code, "test_code")
        if status not in VALID_SKILL_STATUSES:
            raise ValueError(f"Invalid skill status: {status!r}")
        clamped_health = max(0.0, min(1.0, float(health_score)))
        now = time.time()

        with self._tx():
            self.conn.execute(
                """
                INSERT INTO skill_nodes
                    (name, signature, docstring, source_code, test_code, health_score, status, run_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    signature = excluded.signature,
                    docstring = excluded.docstring,
                    source_code = excluded.source_code,
                    test_code = excluded.test_code,
                    health_score = excluded.health_score,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_name,
                    clean_sig,
                    docstring.strip(),
                    clean_src,
                    clean_tests,
                    clamped_health,
                    status,
                    now,
                    now,
                ),
            )
        skill = self.get_skill(clean_name)
        assert skill is not None
        return skill

    def get_skill(self, name: str) -> dict[str, Any] | None:
        self._ensure_open()
        clean_name = _clean_text(name, "name")
        row = self.conn.execute(
            "SELECT * FROM skill_nodes WHERE name = ?",
            (clean_name,),
        ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def list_skills(self, *, active_only: bool = True) -> list[dict[str, Any]]:
        """List skill nodes, excluding quarantined skills by default."""
        self._ensure_open()
        if active_only:
            rows = self.conn.execute(
                "SELECT * FROM skill_nodes WHERE status = 'active' ORDER BY name ASC"
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM skill_nodes ORDER BY status ASC, name ASC"
            ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def record_skill_outcome(self, name: str, success: bool) -> dict[str, Any]:
        """Update skill health_score and auto-quarantine below 0.85."""
        clean_name = _clean_text(name, "name")
        now = time.time()
        with self._tx():
            row = self.conn.execute(
                "SELECT * FROM skill_nodes WHERE name = ?",
                (clean_name,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unknown skill: {clean_name!r}")

            run_count = int(row["run_count"]) + 1
            health = float(row["health_score"])
            status = str(row["status"])

            if not success:
                health = max(0.0, round(health - SKILL_FAILURE_PENALTY, 6))
                if health < SKILL_QUARANTINE_THRESHOLD:
                    status = "quarantined"
            elif status == "active":
                health = min(1.0, round(health + SKILL_RECOVERY_BOOST, 6))

            self.conn.execute(
                "UPDATE skill_nodes "
                "SET health_score = ?, status = ?, run_count = ?, updated_at = ? "
                "WHERE id = ?",
                (health, status, run_count, now, row["id"]),
            )
        updated = self.get_skill(clean_name)
        assert updated is not None
        return updated
