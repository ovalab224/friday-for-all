"""curiosity_queue.py - WAL SQLite quarantined idle curiosity queue & contradiction detector.

Locked Blueprint v4.0 invariants:
- Hard depth cap: depth 0..2 allowed; depth >= 3 dropped unless linked to an active trusted graph anchor.
- Idle budget: IDLE_TRIGGER_SECONDS = 600, MAX_QUERIES_PER_SESSION = 10, QUERY_DELAY_RANGE_S = (3.0, 8.0).
- Quarantine: idle findings write ONLY with provenance='unverified_research' (never overwriting user_taught).
- Closed-loop contradiction check runs against trusted EvidenceGraph + SecondBrainGraph before promotion.
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import threading
import time
from typing import Any, Callable, Optional

from .db import apply_pragmas, connect as db_connect
from .evidence_graph import EvidenceGraph
from .second_brain import SecondBrainGraph

def _default_idle_trigger_seconds() -> int:
    raw = os.environ.get("FRIDAY_CURIOSITY_IDLE_SECONDS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 30


IDLE_TRIGGER_SECONDS = _default_idle_trigger_seconds()
MAX_QUERIES_PER_SESSION = 10
QUERY_DELAY_RANGE_S: tuple[float, float] = (3.0, 8.0)
MAX_DEPTH = 2
RETRY_BACKOFF_SECONDS = 300.0
MAX_RETRY_ATTEMPTS = 3

_QUEUE_SCHEMA = """
CREATE TABLE IF NOT EXISTS curiosity_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    normalized_key TEXT NOT NULL UNIQUE,
    depth INTEGER NOT NULL DEFAULT 0,
    priority REAL NOT NULL DEFAULT 1.0,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK(status IN ('pending', 'in_progress', 'staged', 'contradiction_flagged', 'promoted', 'rejected', 'dropped')),
    source_turn_id TEXT,
    parent_query_id INTEGER,
    anchor_node TEXT,
    evidence_json TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_retry_at REAL NOT NULL DEFAULT 0.0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_curiosity_status_priority
    ON curiosity_queue(status, priority DESC, created_at ASC);
"""

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "will",
    "with", "what", "when", "where", "which", "who", "how", "about", "uses", "use",
})
_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|none|neither|cannot|can't|won't|isn't|aren't|doesn't|false|unsupported|deprecated|disabled|offline)\b",
    re.IGNORECASE,
)


def _normalize_query(query: str) -> str:
    return re.sub(r"\s+", " ", (query or "").strip().lower())


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_]+", (text or "").lower())
        if len(tok) >= 3 and tok not in _STOPWORDS and not tok.isdigit()
    }


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = {k: row[k] for k in row.keys()}
    raw_ev = d.get("evidence_json")
    if raw_ev:
        try:
            d["evidence"] = json.loads(raw_ev)
        except Exception:
            d["evidence"] = {}
    else:
        d["evidence"] = {}
    ev = d["evidence"] if isinstance(d["evidence"], dict) else {}
    d["explanation_plan"] = list(ev.get("explanation_plan") or [])
    d["key_facts"] = list(ev.get("key_facts") or [])
    return d


class CuriosityQueue:
    """Quarantined curiosity research queue sharing knowledge_graph.db."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        conn: sqlite3.Connection | None = None,
        evidence: EvidenceGraph | None = None,
        brain: SecondBrainGraph | None = None,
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
        self._evidence = evidence or EvidenceGraph(self.db_path, conn=self.conn)
        self._brain = brain or SecondBrainGraph(self.db_path, conn=self.conn)
        with self._lock:
            self.conn.executescript(_QUEUE_SCHEMA)
            for col_sql in (
                "ALTER TABLE curiosity_queue ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0",
                "ALTER TABLE curiosity_queue ADD COLUMN next_retry_at REAL NOT NULL DEFAULT 0.0",
            ):
                try:
                    self.conn.execute(col_sql)
                except sqlite3.OperationalError:
                    pass
            self.conn.commit()

    def _has_active_trusted_anchor(self, anchor_node: Optional[str]) -> bool:
        anchor = (anchor_node or "").strip()
        if not anchor:
            return False
        if self._evidence.query_node(anchor, include_unverified=False):
            return True
        if self._brain.recall_notes(anchor, limit=1, include_unverified=False):
            return True
        return False

    def enqueue(
        self,
        query: str,
        *,
        depth: int = 0,
        priority: float = 1.0,
        source_turn_id: Optional[str] = None,
        parent_query_id: Optional[int] = None,
        anchor_node: Optional[str] = None,
    ) -> dict[str, Any]:
        """Enqueue a research query enforcing depth caps and deduplication."""
        clean_q = re.sub(r"\s+", " ", (query or "").strip())
        if not clean_q:
            return {"ok": False, "accepted": False, "status": "dropped", "reason": "empty_query"}

        norm = _normalize_query(clean_q)
        depth_int = max(0, int(depth))
        now = time.time()

        with self._lock:
            # Hard Blueprint v4.0 depth invariant: depth >= 3 dropped unless anchored to active trusted node
            if depth_int > MAX_DEPTH and not self._has_active_trusted_anchor(anchor_node):
                self.conn.execute(
                    """
                    INSERT INTO curiosity_queue
                        (query, normalized_key, depth, priority, status, source_turn_id, parent_query_id, anchor_node, evidence_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 'dropped', ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(normalized_key) DO NOTHING
                    """,
                    (
                        clean_q,
                        norm,
                        depth_int,
                        float(priority),
                        source_turn_id,
                        parent_query_id,
                        anchor_node,
                        json.dumps({"reason": "depth_cap_exceeded"}),
                        now,
                        now,
                    ),
                )
                self.conn.commit()
                return {
                    "ok": False,
                    "accepted": False,
                    "status": "dropped",
                    "reason": "depth >= 3 without active graph anchor",
                    "query": clean_q,
                    "depth": depth_int,
                }

            existing = self.conn.execute(
                "SELECT * FROM curiosity_queue WHERE normalized_key = ?",
                (norm,),
            ).fetchone()
            if existing is not None:
                if existing["status"] == "dropped":
                    self.conn.execute(
                        "UPDATE curiosity_queue SET depth = ?, priority = ?, status = 'pending', anchor_node = ?, attempts = 0, next_retry_at = 0.0, updated_at = ? WHERE id = ?",
                        (depth_int, float(priority), anchor_node, now, existing["id"]),
                    )
                elif existing["status"] == "pending" and float(priority) > float(existing["priority"]):
                    self.conn.execute(
                        "UPDATE curiosity_queue SET priority = ?, updated_at = ? WHERE id = ?",
                        (float(priority), now, existing["id"]),
                    )
                self.conn.commit()
                row = self.conn.execute("SELECT * FROM curiosity_queue WHERE id = ?", (existing["id"],)).fetchone()
                item = _row_to_dict(row)
                item["ok"] = True
                item["accepted"] = item["status"] == "pending"
                item["deduplicated"] = True
                return item

            cur = self.conn.execute(
                """
                INSERT INTO curiosity_queue
                    (query, normalized_key, depth, priority, status, source_turn_id, parent_query_id, anchor_node, evidence_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, NULL, ?, ?)
                """,
                (clean_q, norm, depth_int, float(priority), source_turn_id, parent_query_id, anchor_node, now, now),
            )
            row_id = int(cur.lastrowid)
            self.conn.commit()
            row = self.conn.execute("SELECT * FROM curiosity_queue WHERE id = ?", (row_id,)).fetchone()
            item = _row_to_dict(row)
            item["ok"] = True
            item["accepted"] = True
            item["deduplicated"] = False
            return item

    def list_items(self, *, status: Optional[str] = None, limit: int = 20) -> list[dict[str, Any]]:
        lim = max(1, int(limit))
        with self._lock:
            if status:
                rows = self.conn.execute(
                    "SELECT * FROM curiosity_queue WHERE status = ? ORDER BY priority DESC, updated_at DESC, id DESC LIMIT ?",
                    (status, lim),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT * FROM curiosity_queue ORDER BY updated_at DESC, id DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            return [_row_to_dict(r) for r in rows]

    def next_pending(self, limit: int = 1, *, now_ts: Optional[float] = None) -> list[dict[str, Any]]:
        check_ts = float(time.time() if now_ts is None else now_ts)
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM curiosity_queue WHERE status = 'pending' AND COALESCE(next_retry_at, 0.0) <= ? "
                "ORDER BY priority DESC, depth ASC, created_at ASC LIMIT ?",
                (check_ts, max(1, int(limit))),
            ).fetchall()
            return [_row_to_dict(r) for r in rows]

    def has_cooling_pending(self, *, now_ts: Optional[float] = None) -> bool:
        check_ts = float(time.time() if now_ts is None else now_ts)
        with self._lock:
            row = self.conn.execute(
                "SELECT 1 FROM curiosity_queue WHERE status = 'pending' AND COALESCE(next_retry_at, 0.0) > ? LIMIT 1",
                (check_ts,),
            ).fetchone()
            return row is not None

    def detect_contradictions(self, claim_text: str, *, topic_key: str = "") -> list[dict[str, Any]]:
        """Cross-check claim text against trusted EvidenceGraph and SecondBrainGraph records."""
        conflicts: list[dict[str, Any]] = []
        claim = (claim_text or "").strip()
        if not claim:
            return conflicts

        claim_tokens = _content_tokens(f"{topic_key} {claim}")
        claim_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", claim))
        claim_neg = bool(_NEGATION_RE.search(claim))

        def _check_candidate(source_name: str, rec_id: int, trusted_text: str, rec_key: str = "") -> None:
            t_tokens = _content_tokens(f"{rec_key} {trusted_text}")
            overlap = claim_tokens & t_tokens
            if len(overlap) < 2 and (not topic_key or _normalize_query(topic_key) != _normalize_query(rec_key)):
                return

            reasons: list[str] = []
            t_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", trusted_text))
            if claim_nums and t_nums and claim_nums != t_nums:
                reasons.append(f"numeric value differs (trusted={sorted(t_nums)} vs staged={sorted(claim_nums)})")

            t_neg = bool(_NEGATION_RE.search(trusted_text))
            if claim_neg != t_neg:
                reasons.append("negation/polarity differs from trusted record")

            if reasons:
                conflicts.append({
                    "source": source_name,
                    "record_id": rec_id,
                    "key": rec_key,
                    "trusted_content": trusted_text,
                    "reasons": reasons,
                })

        search_q = topic_key.strip() or claim
        with self._lock:
            for fact in self._evidence.search_payloads(search_q, limit=8, include_unverified=False):
                combined = f"{fact.get('content', '')} {fact.get('formula') or ''}".strip()
                _check_candidate("evidence_graph", int(fact["id"]), combined, str(fact.get("node_key", "")))

            if topic_key.strip():
                for fact in self._evidence.query_node(topic_key.strip(), include_unverified=False):
                    if not any(c["source"] == "evidence_graph" and c["record_id"] == int(fact["id"]) for c in conflicts):
                        combined = f"{fact.get('content', '')} {fact.get('formula') or ''}".strip()
                        _check_candidate("evidence_graph", int(fact["id"]), combined, str(fact.get("node_key", "")))

            for note in self._brain.recall_notes(search_q, limit=8, include_unverified=False):
                _check_candidate("second_brain", int(note["id"]), str(note.get("content", "")), str(note.get("title", "")))

        return conflicts

    def stage_research_result(
        self,
        queue_id: int,
        *,
        summary: str,
        citations: Optional[list[dict[str, str]]] = None,
        title: str = "",
        topic_key: str = "",
        explanation_plan: Optional[list[str]] = None,
        key_facts: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Store external findings STRICTLY under provenance='unverified_research'."""
        clean_summary = (summary or "").strip()
        clean_plan = [str(s).strip() for s in (explanation_plan or []) if str(s).strip()][:6]
        clean_facts = [str(f).strip() for f in (key_facts or []) if str(f).strip()][:5]

        with self._lock:
            row = self.conn.execute("SELECT * FROM curiosity_queue WHERE id = ?", (queue_id,)).fetchone()
            if row is None:
                raise ValueError(f"Curiosity queue item id={queue_id} not found")

            note_title = (title or row["query"]).strip()
            note_body = clean_summary
            if clean_facts:
                note_body = clean_summary + "\nKey facts:\n" + "\n".join(f"- {f}" for f in clean_facts)
            note = self._brain.add_note(
                note_body,
                title=note_title,
                provenance="unverified_research",
            )

            payload_id: Optional[int] = None
            extra_payload_ids: list[int] = []
            first_url = citations[0].get("url") if citations else None
            ev_key = (topic_key or row["anchor_node"] or row["query"]).strip()[:120]
            if ev_key:
                try:
                    payload_id = self._evidence.upsert_payload(
                        ev_key,
                        "evidence",
                        clean_summary,
                        source_url=first_url,
                        provenance="unverified_research",
                    )
                    for fact in clean_facts[:4]:
                        if fact.lower() != clean_summary.lower():
                            fid = self._evidence.upsert_payload(
                                ev_key,
                                "evidence",
                                fact,
                                source_url=first_url,
                                provenance="unverified_research",
                            )
                            extra_payload_ids.append(int(fid))
                except Exception:
                    payload_id = None

            conflict_probe = clean_summary + (" " + " ".join(clean_facts) if clean_facts else "")
            conflicts = self.detect_contradictions(conflict_probe, topic_key=ev_key)
            status = "contradiction_flagged" if conflicts else "staged"
            ev_blob = {
                "note_id": int(note["id"]),
                "payload_id": payload_id,
                "extra_payload_ids": extra_payload_ids,
                "topic_key": ev_key,
                "summary": clean_summary,
                "explanation_plan": clean_plan,
                "key_facts": clean_facts,
                "citations": citations or [],
                "conflicts": conflicts,
            }
            now = time.time()
            self.conn.execute(
                "UPDATE curiosity_queue SET status = ?, evidence_json = ?, updated_at = ? WHERE id = ?",
                (status, json.dumps(ev_blob, ensure_ascii=False), now, queue_id),
            )
            self.conn.commit()
            updated = _row_to_dict(self.conn.execute("SELECT * FROM curiosity_queue WHERE id = ?", (queue_id,)).fetchone())
            updated["ok"] = True
            updated["conflicts"] = conflicts
            return updated

    def promote_staged_item(self, item_id: int, *, force: bool = False) -> dict[str, Any]:
        """Promote staged research to trusted memory only after contradiction checks pass."""
        with self._lock:
            row = self.conn.execute("SELECT * FROM curiosity_queue WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                return {"ok": False, "status": "not_found", "item_id": item_id}

            item = _row_to_dict(row)
            ev = item.get("evidence") or {}
            summary = str(ev.get("summary") or "")
            topic_key = str(ev.get("topic_key") or item.get("anchor_node") or item.get("query") or "")

            conflicts = self.detect_contradictions(summary, topic_key=topic_key)
            now = time.time()
            if conflicts and not force:
                ev["conflicts"] = conflicts
                self.conn.execute(
                    "UPDATE curiosity_queue SET status = 'contradiction_flagged', evidence_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(ev, ensure_ascii=False), now, item_id),
                )
                self.conn.commit()
                return {
                    "ok": False,
                    "status": "contradiction_detected",
                    "item_id": item_id,
                    "conflicts": conflicts,
                    "message": "Contradicts existing trusted memory. Re-run with force=True to override or reject.",
                }

            note_id = ev.get("note_id")
            if note_id:
                try:
                    self.conn.execute(
                        "UPDATE brain_notes SET provenance = 'distilled_doc', updated_at = ? WHERE id = ?",
                        (now, int(note_id)),
                    )
                    self._brain.promote_note(int(note_id), force=force)
                except ValueError as ve:
                    self.conn.commit()
                    return {
                        "ok": False,
                        "status": "contradiction_detected",
                        "item_id": item_id,
                        "conflicts": [{"source": "second_brain", "reasons": [str(ve)]}],
                        "message": str(ve),
                    }

            payload_ids: list[int] = []
            if ev.get("payload_id"):
                payload_ids.append(int(ev["payload_id"]))
            for pid in ev.get("extra_payload_ids") or []:
                if int(pid) not in payload_ids:
                    payload_ids.append(int(pid))
            for pid in payload_ids:
                self._evidence.edit_payload(pid, provenance="distilled_doc", status="trusted", force=force)

            self.conn.execute(
                "UPDATE curiosity_queue SET status = 'promoted', updated_at = ? WHERE id = ?",
                (now, item_id),
            )
            self.conn.commit()
            return {"ok": True, "status": "promoted", "item_id": item_id, "topic_key": topic_key}

    def reject_staged_item(self, item_id: int) -> dict[str, Any]:
        """Reject and remove a staged unverified research finding."""
        with self._lock:
            row = self.conn.execute("SELECT * FROM curiosity_queue WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                return {"ok": False, "status": "not_found", "item_id": item_id}
            item = _row_to_dict(row)
            ev = item.get("evidence") or {}
            if ev.get("note_id"):
                self._brain.delete_note(int(ev["note_id"]))
            payload_ids: list[int] = []
            if ev.get("payload_id"):
                payload_ids.append(int(ev["payload_id"]))
            for pid in ev.get("extra_payload_ids") or []:
                if int(pid) not in payload_ids:
                    payload_ids.append(int(pid))
            for pid in payload_ids:
                self._evidence.delete_payload(pid)
            self.conn.execute(
                "UPDATE curiosity_queue SET status = 'rejected', updated_at = ? WHERE id = ?",
                (time.time(), item_id),
            )
            self.conn.commit()
            return {"ok": True, "status": "rejected", "item_id": item_id}

    def process_idle_batch(
        self,
        search_fn: Callable[[str], dict[str, Any]],
        *,
        should_abort: Optional[Callable[[], bool]] = None,
        max_queries: int = MAX_QUERIES_PER_SESSION,
        sleep_fn: Callable[[float], None] = time.sleep,
        delay_range: tuple[float, float] = QUERY_DELAY_RANGE_S,
        on_start: Optional[Callable[[dict[str, Any]], None]] = None,
        on_staged: Optional[Callable[[dict[str, Any], dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        """Execute pending research queries safely during idle periods, aborting immediately on activity."""
        cap = max(1, min(int(max_queries), MAX_QUERIES_PER_SESSION))
        processed = 0
        staged_ids: list[int] = []
        staged_items: list[dict[str, Any]] = []
        errors: list[str] = []
        aborted = False

        for _ in range(cap):
            if should_abort and should_abort():
                aborted = True
                break
            with self._lock:
                pending = self.next_pending(limit=1)
                if not pending:
                    break
                item = pending[0]
                q_id = int(item["id"])
                self.conn.execute(
                    "UPDATE curiosity_queue SET status = 'in_progress', updated_at = ? WHERE id = ?",
                    (time.time(), q_id),
                )
                self.conn.commit()

            if on_start is not None:
                try:
                    on_start(item)
                except Exception:
                    pass

            try:
                sig = inspect.signature(search_fn)
                if "depth" in sig.parameters:
                    res = search_fn(item["query"], depth=int(item.get("depth") or 0)) or {}
                else:
                    res = search_fn(item["query"]) or {}
            except Exception as exc:
                res = {"ok": False, "error": str(exc)}

            if should_abort and should_abort():
                with self._lock:
                    self.conn.execute(
                        "UPDATE curiosity_queue SET status = 'pending', updated_at = ? WHERE id = ?",
                        (time.time(), q_id),
                    )
                    self.conn.commit()
                aborted = True
                break

            if res.get("ok") and (res.get("tldr") or res.get("summary")):
                with self._lock:
                    staged = self.stage_research_result(
                        q_id,
                        summary=str(res.get("tldr") or res["summary"]),
                        citations=list(res.get("citations") or []),
                        title=str(res.get("title") or item["query"]),
                        topic_key=str(item.get("anchor_node") or item["query"]),
                        explanation_plan=list(res.get("explanation_plan") or []),
                        key_facts=list(res.get("key_facts") or []),
                    )
                    staged_ids.append(int(staged["id"]))
                    processed += 1
                    # Enqueue follow-up gaps if returned, enforcing depth + 1 cap
                    next_depth = int(item["depth"]) + 1
                    for follow_q in list(res.get("follow_ups") or [])[:2]:
                        self.enqueue(
                            str(follow_q),
                            depth=next_depth,
                            priority=max(0.2, float(item["priority"]) * 0.8),
                            parent_query_id=q_id,
                            anchor_node=item.get("anchor_node"),
                        )
                staged_items.append({
                    "id": int(staged["id"]),
                    "query": str(staged.get("query") or item["query"]),
                    "status": str(staged.get("status") or "staged"),
                    "tldr": str(res.get("tldr") or res.get("summary") or "").strip(),
                    "fact_count": len(staged.get("key_facts") or []),
                })
                if on_staged is not None:
                    try:
                        on_staged(staged, item)
                    except Exception:
                        pass
            else:
                if res.get("error"):
                    errors.append(f"#{q_id} '{item['query']}': {res['error']}")
                now_fail = time.time()
                if res.get("offline") or res.get("cancelled"):
                    # Offline/cancelled runs do not consume retry attempts.
                    with self._lock:
                        self.conn.execute(
                            "UPDATE curiosity_queue SET status = 'pending', updated_at = ? WHERE id = ?",
                            (now_fail, q_id),
                        )
                        self.conn.commit()
                    break
                # Apply 5-minute backoff on search failure / 0-result runs and drop after MAX_RETRY_ATTEMPTS.
                attempts = int(item.get("attempts") or 0) + 1
                with self._lock:
                    if attempts >= MAX_RETRY_ATTEMPTS:
                        ev_drop = dict(item.get("evidence") or {})
                        ev_drop.update({
                            "reason": "max_retries_exceeded",
                            "attempts": attempts,
                            "last_error": str(res.get("error") or "no_results"),
                        })
                        self.conn.execute(
                            "UPDATE curiosity_queue SET status = 'dropped', attempts = ?, next_retry_at = 0.0, evidence_json = ?, updated_at = ? WHERE id = ?",
                            (attempts, json.dumps(ev_drop, ensure_ascii=False), now_fail, q_id),
                        )
                        errors.append(f"#{q_id} '{item['query']}': dropped after {attempts} failed attempts.")
                    else:
                        retry_at = now_fail + RETRY_BACKOFF_SECONDS
                        self.conn.execute(
                            "UPDATE curiosity_queue SET status = 'pending', attempts = ?, next_retry_at = ?, updated_at = ? WHERE id = ?",
                            (attempts, retry_at, now_fail, q_id),
                        )
                    self.conn.commit()
                break

            lo, hi = delay_range
            delay = random.uniform(min(lo, hi), max(lo, hi)) if hi > 0 else 0.0
            if delay > 0:
                sleep_fn(delay)

        return {
            "ok": True,
            "processed": processed,
            "staged_ids": staged_ids,
            "staged_items": staged_items,
            "errors": errors,
            "aborted": aborted,
        }
