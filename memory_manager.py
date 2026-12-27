"""memory_manager.py - Persistent SQLite Memory & Proactive Reminder Store.

Implements:
- Structured schema for active reminders, passive long-term memories, chat history, and user profile
- Permanent local SQLite storage with Needle 3 vector BLOB caching
- Relative and absolute event tracking
- Thread-safe querying and state mutation
"""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import difflib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple, Union

ROOT_DIR = Path(__file__).parent.resolve()
MEMORY_DIR = ROOT_DIR / "model" / "memory"
DEFAULT_DB_PATH = MEMORY_DIR / "memory.db"

_SOURCE_PRIORITY: Dict[str, int] = {
    "inferred": 0,
    "explicit": 1,
    "user_taught": 2,
}

_GARBAGE_FACT_TOKENS = frozenset({
    "today", "tomorrow", "tommarow", "yesterday", "tonight", "now", "later",
    "others", "other", "it", "this", "that", "them", "those", "something",
    "anything", "nothing", "none", "unknown", "what", "who", "where", "when", "why", "how",
})


def is_valid_extracted_fact(value: str, *, kind: str = "fact") -> bool:
    """Reject empty tokens, pronouns, STT 'others' leaks, and time words mistaken for facts/names."""
    clean = " ".join((value or "").strip(" .,!?;:\"'").split())
    if len(clean) < 2:
        return False
    low = clean.lower()
    if low in _GARBAGE_FACT_TOKENS:
        return False
    if kind == "name" and re.search(r"\bothers\b", low):
        return False
    m_fav = re.search(r"\bmy\s+favou?rite\s+[\w\s]{1,30}?\s+(?:is|are)\s+(.+)$", low)
    if m_fav:
        tail = " ".join(m_fav.group(1).strip(" .,!?\"'").split())
        if not tail or tail in _GARBAGE_FACT_TOKENS:
            return False
    return True


class MemoryManager:
    """Thread-safe SQLite store for personal memories, preferences, chat history, and reminders."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embed_fn = None
        self._init_db()

    def set_embed_fn(self, fn: Any):
        """Attach an embedding function globally for semantic memory retrieval."""
        self.embed_fn = fn

    @contextmanager
    def _get_connection(self):
        """Create a connection with row factory enabled, managing transaction and closing connection."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        needs_init = not self.db_path.exists() or self.db_path.stat().st_size == 0
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.row_factory = sqlite3.Row
        try:
            if needs_init:
                self._init_db(conn=conn)
            with conn:
                yield conn
        finally:
            conn.close()

    _get_conn = _get_connection

    def _init_db(self, conn: Optional[sqlite3.Connection] = None):
        """Create memories, chat_turns, and user_profile tables and indexes if they do not exist."""
        def apply_schema(c):
            # 1. Memories & Reminders Table
            c.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    event_time_absolute TEXT,
                    reminder_enabled INTEGER NOT NULL DEFAULT 0,
                    fired INTEGER NOT NULL DEFAULT 0,
                    completed INTEGER NOT NULL DEFAULT 0,
                    completed_at TEXT,
                    time_mode TEXT,
                    requires_completion INTEGER NOT NULL DEFAULT 1,
                    source_persona TEXT NOT NULL DEFAULT 'jarvis',
                    embedding BLOB
                );
            """)
            try:
                c.execute("ALTER TABLE memories ADD COLUMN embedding BLOB;")
            except sqlite3.OperationalError:
                pass  # Column already exists
            try:
                c.execute("ALTER TABLE memories ADD COLUMN completed INTEGER NOT NULL DEFAULT 0;")
                # One-time backfill for historical already-fired reminders on legacy DBs
                c.execute("UPDATE memories SET completed = 1 WHERE fired = 1 AND completed = 0;")
            except sqlite3.OperationalError:
                pass  # Column already exists
            try:
                c.execute("ALTER TABLE memories ADD COLUMN completed_at TEXT;")
            except sqlite3.OperationalError:
                pass  # Column already exists
            try:
                c.execute("ALTER TABLE memories ADD COLUMN time_mode TEXT;")
            except sqlite3.OperationalError:
                pass  # Column already exists
            try:
                c.execute("ALTER TABLE memories ADD COLUMN requires_completion INTEGER NOT NULL DEFAULT 1;")
            except sqlite3.OperationalError:
                pass  # Column already exists
            c.execute("CREATE INDEX IF NOT EXISTS idx_due_reminders ON memories (reminder_enabled, fired, event_time_absolute);")
            c.execute("CREATE INDEX IF NOT EXISTS idx_reminder_lifecycle ON memories (category, completed, reminder_enabled, fired, event_time_absolute);")
            c.execute("CREATE INDEX IF NOT EXISTS idx_category ON memories (category);")
            # Purge any accidental question-inquiry rows saved as preferences
            c.execute("DELETE FROM memories WHERE content LIKE 'telling me my%' OR content LIKE 'tell me my%' OR content LIKE '%telling me my favorite%';")
            c.execute("DELETE FROM memories WHERE content = 'what is python?' OR content LIKE '%what is python?%';")

            # 2. Permanent Chat Turns History Table
            c.execute("""
                CREATE TABLE IF NOT EXISTS chat_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    persona TEXT NOT NULL DEFAULT 'jarvis',
                    emotion TEXT,
                    tool_used TEXT,
                    embedding BLOB,
                    reply_to_turn_id INTEGER,
                    thread_id TEXT,
                    intent_type TEXT
                );
            """)
            for col_name, col_type in [
                ("reply_to_turn_id", "INTEGER"),
                ("thread_id", "TEXT"),
                ("intent_type", "TEXT"),
            ]:
                try:
                    c.execute(f"ALTER TABLE chat_turns ADD COLUMN {col_name} {col_type};")
                except sqlite3.OperationalError:
                    pass  # Column already exists
            c.execute("CREATE INDEX IF NOT EXISTS idx_chat_session_time ON chat_turns (session_id, created_at);")
            c.execute("CREATE INDEX IF NOT EXISTS idx_chat_created ON chat_turns (created_at);")
            c.execute("CREATE INDEX IF NOT EXISTS idx_chat_role_time ON chat_turns (role, created_at DESC);")
            c.execute("CREATE INDEX IF NOT EXISTS idx_chat_thread ON chat_turns (thread_id, created_at);")
            c.execute("CREATE INDEX IF NOT EXISTS idx_chat_reply ON chat_turns (reply_to_turn_id);")
            c.execute("DROP INDEX IF EXISTS idx_chat_covering;")
            c.execute("CREATE INDEX IF NOT EXISTS idx_chat_covering ON chat_turns (session_id, id, created_at, role);")
            # Purge accidental test rows
            c.execute("DELETE FROM chat_turns WHERE content = 'what is python?' OR content LIKE '%what is python?%';")

            # 3. Permanent User Profile Table
            c.execute("""
                CREATE TABLE IF NOT EXISTS user_profile (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    category TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    source TEXT NOT NULL DEFAULT 'inferred',
                    embedding BLOB
                );
            """)
            c.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_profile_cat_key ON user_profile (category, key);")
            c.execute("CREATE INDEX IF NOT EXISTS idx_profile_category ON user_profile (category);")

            # 4. Continuous Adaptive Intent Learning: learned_patterns
            c.execute("""
                CREATE TABLE IF NOT EXISTS learned_patterns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    raw_query TEXT NOT NULL,
                    normalized_query TEXT NOT NULL,
                    pattern_template TEXT,
                    target_tool TEXT NOT NULL,
                    target_args_json TEXT NOT NULL,
                    required_last_tool TEXT,
                    embedding BLOB,
                    frequency INTEGER NOT NULL DEFAULT 1,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    verified INTEGER NOT NULL DEFAULT 0,
                    source TEXT NOT NULL DEFAULT 'universal_llm',
                    last_used_at REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1
                );
            """)
            c.execute("CREATE INDEX IF NOT EXISTS idx_learned_raw ON learned_patterns (raw_query);")
            c.execute("CREATE INDEX IF NOT EXISTS idx_learned_norm ON learned_patterns (normalized_query);")
            c.execute("CREATE INDEX IF NOT EXISTS idx_learned_template ON learned_patterns (pattern_template);")
            c.execute("CREATE INDEX IF NOT EXISTS idx_learned_lookup ON learned_patterns (is_active, confidence, frequency);")
            c.execute("CREATE INDEX IF NOT EXISTS idx_learned_lru ON learned_patterns (last_used_at);")

            # 5. Milestone Distilled Rules: distilled_rules
            c.execute("""
                CREATE TABLE IF NOT EXISTS distilled_rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    regex_pattern TEXT NOT NULL UNIQUE,
                    target_tool TEXT NOT NULL,
                    arg_mapping_json TEXT NOT NULL,
                    support_count INTEGER NOT NULL DEFAULT 3,
                    precision_score REAL NOT NULL DEFAULT 1.0,
                    created_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1
                );
            """)
            c.execute("CREATE INDEX IF NOT EXISTS idx_distilled_active ON distilled_rules (is_active);")

            # 6. Consensus Council "Real Jarvis" Episodic Memory: daily_episodes
            c.execute("""
                CREATE TABLE IF NOT EXISTS daily_episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL UNIQUE,
                    summary TEXT NOT NULL,
                    open_threads TEXT NOT NULL,
                    mood_inferred TEXT DEFAULT 'neutral',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
            """)
            c.execute("CREATE INDEX IF NOT EXISTS idx_episodes_date ON daily_episodes (date DESC);")

            # Purge corrupted / hallucinated test rows
            c.execute("DELETE FROM user_profile WHERE value LIKE '%Arderge%' OR value LIKE '%encoder present%';")
            c.execute("DELETE FROM memories WHERE content LIKE '%Arderge%' OR content LIKE '%encoder present%';")

        if conn is not None:
            apply_schema(conn)
        else:
            with self._get_connection() as c:
                apply_schema(c)

    def _compute_embedding_blob(self, text: str, embed_fn: Optional[Any] = None) -> Optional[bytes]:
        """Helper to compute float32 vector embedding and serialize to SQLite BLOB bytes."""
        clean = (text or "").strip()
        if not clean:
            return None
        fn = embed_fn or self.embed_fn
        if fn is not None and callable(fn):
            try:
                import numpy as np
                vec = np.array(fn(clean), dtype=np.float32)
                return vec.tobytes()
            except Exception:
                return None
        return None

    def _semantic_scan(
        self,
        *,
        table: str,
        select_cols: str,
        text_fn: Any,
        query: str,
        where_sql: str = "",
        params: Tuple[Any, ...] = (),
        limit: int = 5,
        embed_fn: Optional[Any] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Shared cosine-similarity table scan with lazy legacy BLOB re-embedding."""
        clean_q = (query or "").strip()
        if not clean_q:
            return []
        effective_embed = embed_fn or self.embed_fn
        if effective_embed is None or not callable(effective_embed):
            return None
        try:
            import numpy as np

            sql = f"SELECT {select_cols}, embedding FROM {table}"
            if where_sql:
                sql += f" {where_sql}"
            with self._get_connection() as conn:
                rows = conn.execute(sql, params).fetchall()
            if not rows:
                return []

            q_vec = np.array(effective_embed(clean_q), dtype=np.float32)
            q_norm = np.linalg.norm(q_vec)
            if q_norm <= 1e-9:
                return []

            # Enforce strict >= 0.35 cosine floor for 384-dim MiniLM while preserving 0.15 for 128-dim/mock hashes
            min_sim = 0.35 if q_vec.shape[0] >= 256 else 0.15
            scored: List[Tuple[float, Dict[str, Any]]] = []
            for r in rows:
                blob = r["embedding"]
                row_text = text_fn(r)
                if blob:
                    c_vec = np.frombuffer(blob, dtype=np.float32)
                    if c_vec.shape != q_vec.shape:
                        c_vec = np.array(effective_embed(row_text), dtype=np.float32)
                        try:
                            with self._get_connection() as uconn:
                                uconn.execute(f"UPDATE {table} SET embedding = ? WHERE id = ?", (c_vec.tobytes(), r["id"]))
                        except Exception:
                            pass
                else:
                    c_vec = np.array(effective_embed(row_text), dtype=np.float32)

                c_norm = np.linalg.norm(c_vec)
                sim = float(np.dot(q_vec, c_vec) / (q_norm * c_norm)) if c_norm > 1e-9 else 0.0
                if sim >= min_sim:
                    item = dict(r)
                    item.pop("embedding", None)
                    scored.append((sim, item))

            scored.sort(key=lambda x: x[0], reverse=True)
            return [m for _, m in scored[:limit]]
        except Exception:
            return None

    def add_memory(
        self,
        content: str,
        category: str = "general",
        event_time_absolute: Optional[str] = None,
        reminder_enabled: bool = False,
        persona: str = "jarvis",
        embed_fn: Optional[Any] = None,
        time_mode: Optional[str] = None,
        requires_completion: Optional[int] = None,
    ) -> int:
        """Store a new memory or reminder row in SQLite with deduplication and pre-computed embedding BLOB.

        Returns:
            The inserted or existing row ID.
        """
        clean_content = " ".join((content or "").split())
        if not clean_content:
            return 0
        clean_cat = (category or "general").strip().lower()
        created_at = datetime.now().isoformat()
        emb_blob = self._compute_embedding_blob(clean_content, embed_fn=embed_fn)
        eff_time_mode = time_mode or ("explicit" if reminder_enabled else "none")
        eff_req_comp = int(requires_completion) if requires_completion is not None else (1 if reminder_enabled else 0)

        with self._get_connection() as conn:
            if reminder_enabled:
                dup = conn.execute(
                    """
                    SELECT id FROM memories
                    WHERE reminder_enabled = 1 AND fired = 0 AND completed = 0 AND LOWER(TRIM(content)) = LOWER(?)
                    ORDER BY id DESC LIMIT 1
                    """,
                    (clean_content,),
                ).fetchone()
            else:
                dup = conn.execute(
                    """
                    SELECT id, embedding FROM memories
                    WHERE reminder_enabled = 0 AND LOWER(TRIM(content)) = LOWER(?)
                    ORDER BY id DESC LIMIT 1
                    """,
                    (clean_content,),
                ).fetchone()
            if dup is not None:
                return int(dup["id"])

            cur = conn.execute(
                """
                INSERT INTO memories (
                    created_at, category, content, event_time_absolute,
                    reminder_enabled, fired, time_mode, requires_completion, source_persona, embedding
                ) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    clean_cat,
                    clean_content,
                    event_time_absolute,
                    1 if reminder_enabled else 0,
                    eff_time_mode,
                    eff_req_comp,
                    persona.lower(),
                    emb_blob,
                ),
            )
            return cur.lastrowid

    def get_due_reminders(self, now_iso: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve all unfired, incomplete reminders whose event_time_absolute is at or before current time."""
        target_now = now_iso or datetime.now().isoformat()
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, category, content, event_time_absolute, reminder_enabled, fired, completed, completed_at, time_mode, requires_completion, source_persona
                FROM memories
                WHERE reminder_enabled = 1
                  AND fired = 0
                  AND completed = 0
                  AND event_time_absolute IS NOT NULL
                  AND event_time_absolute <= ?
                ORDER BY event_time_absolute ASC
                """,
                (target_now,),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_reminder_fired(self, memory_id: int) -> bool:
        """Mark a reminder as fired so it is not re-triggered."""
        with self._get_connection() as conn:
            cur = conn.execute("UPDATE memories SET fired = 1 WHERE id = ?", (memory_id,))
            return cur.rowcount > 0

    def get_active_reminders(self) -> List[Dict[str, Any]]:
        """List all upcoming reminders that have not yet fired or been completed."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, category, content, event_time_absolute, reminder_enabled, fired, completed, completed_at, time_mode, requires_completion, source_persona
                FROM memories
                WHERE reminder_enabled = 1
                  AND fired = 0
                  AND completed = 0
                ORDER BY event_time_absolute ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_upcoming_reminders(self, hours: int = 24) -> List[Dict[str, Any]]:
        """Retrieve active upcoming incomplete reminders scheduled within the next N hours."""
        now = datetime.now()
        now_iso = now.isoformat()
        end_iso = (now + timedelta(hours=hours)).isoformat()
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, category, content, event_time_absolute, reminder_enabled, fired, completed, completed_at, time_mode, requires_completion, source_persona
                FROM memories
                WHERE reminder_enabled = 1
                  AND fired = 0
                  AND completed = 0
                  AND event_time_absolute IS NOT NULL
                  AND event_time_absolute >= ?
                  AND event_time_absolute <= ?
                ORDER BY event_time_absolute ASC
                """,
                (now_iso, end_iso),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_due_or_overdue_uncompleted_reminders(self, now_iso: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve incomplete due or overdue long-term reminders (even if an earlier alert already set fired=1)."""
        target_now = now_iso or datetime.now().isoformat()
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, category, content, event_time_absolute, reminder_enabled, fired, completed, completed_at, time_mode, requires_completion, source_persona
                FROM memories
                WHERE (category = 'reminder' OR reminder_enabled = 1)
                  AND completed = 0
                  AND COALESCE(requires_completion, 1) = 1
                  AND event_time_absolute IS NOT NULL
                  AND event_time_absolute <= ?
                ORDER BY event_time_absolute ASC, id ASC
                """,
                (target_now,),
            ).fetchall()
            return [dict(r) for r in rows]

    def complete_or_remove_reminder(
        self,
        query: str = "",
        reminder_id: Optional[int] = None,
        reminder_ids: Optional[List[int]] = None,
        **_ignored: Any,
    ) -> Dict[str, Any]:
        """Mark exact reminder ID(s) or uniquely matched active reminder completed so it never fires again."""
        completed_at = datetime.now(timezone.utc).isoformat()

        def _mark_ids(conn: sqlite3.Connection, ids: List[int]) -> List[Dict[str, Any]]:
            clean_ids = sorted({int(i) for i in ids if i is not None})
            if not clean_ids:
                return []
            ph = ", ".join("?" for _ in clean_ids)
            rows = conn.execute(
                f"SELECT id, content, event_time_absolute FROM memories WHERE id IN ({ph}) AND completed = 0",
                tuple(clean_ids),
            ).fetchall()
            if not rows:
                return []
            conn.execute(
                f"UPDATE memories SET completed = 1, reminder_enabled = 0, fired = 1, completed_at = ? "
                f"WHERE id IN ({ph}) AND completed = 0",
                (completed_at, *clean_ids),
            )
            return [dict(r) for r in rows]

        with self._get_connection() as conn:
            if reminder_ids:
                marked = _mark_ids(conn, list(reminder_ids))
                if not marked:
                    return {"ok": False, "completed": False, "not_found": True, "matches": []}
                tasks = [m["content"] for m in marked]
                label = tasks[0] if len(tasks) == 1 else ", ".join(tasks)
                return {
                    "ok": True,
                    "completed": True,
                    "action": "complete_reminder",
                    "ids": [m["id"] for m in marked],
                    "id": marked[0]["id"],
                    "task": label,
                    "tasks": tasks,
                    "completed_at": completed_at,
                    "matches": marked,
                    "summary": f"Marked '{label}' as complete. I will not remind you about it again.",
                }

            if reminder_id is not None:
                marked = _mark_ids(conn, [int(reminder_id)])
                if not marked:
                    return {"ok": False, "completed": False, "not_found": True, "matches": []}
                m = marked[0]
                return {
                    "ok": True,
                    "completed": True,
                    "action": "complete_reminder",
                    "ids": [m["id"]],
                    "id": m["id"],
                    "task": m["content"],
                    "tasks": [m["content"]],
                    "completed_at": completed_at,
                    "matches": marked,
                    "summary": f"Marked '{m['content']}' as complete. I will not remind you about it again.",
                }

            rows = conn.execute(
                """
                SELECT id, category, content, event_time_absolute, reminder_enabled, fired
                FROM memories
                WHERE (category = 'reminder' OR reminder_enabled = 1)
                  AND completed = 0
                ORDER BY event_time_absolute ASC, id ASC
                """
            ).fetchall()
            if not rows:
                return {"ok": False, "completed": False, "not_found": True, "matches": []}

            fillers = {
                "mark", "my", "the", "a", "an", "for", "to", "as", "is", "was", "have", "i",
                "complete", "completed", "done", "finished", "cleared", "paid", "remove",
                "delete", "erase", "cancel", "clear", "reminder", "reminders", "please",
                "bhar", "diya", "hata", "do", "kar", "ho", "gaya", "karo", "mera", "meri", "mere",
                "this", "that", "it",
            }
            raw_tokens = re.findall(r"[a-z0-9]+", (query or "").lower())
            core_tokens = [t for t in raw_tokens if t not in fillers and len(t) >= 2]
            core_q = " ".join(core_tokens).strip()
            clean_q = " ".join((query or "").lower().split())

            all_dicts = [dict(r) for r in rows]
            if not core_q:
                if len(all_dicts) == 1:
                    marked = _mark_ids(conn, [all_dicts[0]["id"]])
                    m = marked[0]
                    return {
                        "ok": True,
                        "completed": True,
                        "action": "complete_reminder",
                        "ids": [m["id"]],
                        "id": m["id"],
                        "task": m["content"],
                        "tasks": [m["content"]],
                        "completed_at": completed_at,
                        "matches": marked,
                        "summary": f"Marked '{m['content']}' as complete. I will not remind you about it again.",
                    }
                return {
                    "ok": False,
                    "completed": False,
                    "ambiguous": True,
                    "matches": [{"id": d["id"], "task": d["content"], "due": d["event_time_absolute"]} for d in all_dicts],
                }

            exact_matches: List[Dict[str, Any]] = []
            scored_matches: List[Tuple[float, float, Dict[str, Any]]] = []
            for d in all_dicts:
                content_clean = " ".join((d["content"] or "").lower().split())
                c_tokens = [t for t in re.findall(r"[a-z0-9]+", content_clean) if len(t) >= 2]
                if content_clean == core_q or (clean_q and content_clean == clean_q):
                    exact_matches.append(d)
                    continue

                ratio = difflib.SequenceMatcher(None, core_q, content_clean).ratio()
                if core_q in content_clean or content_clean in core_q:
                    scored_matches.append((2.0 + ratio, 1.0, d))
                    continue

                hits = 0
                for qt in core_tokens:
                    if any(
                        qt == ct or (len(qt) >= 4 and len(ct) >= 4 and (qt in ct or ct in qt))
                        for ct in c_tokens
                    ):
                        hits += 1
                if hits > 0:
                    coverage = hits / max(len(core_tokens), 1)
                    scored_matches.append((coverage + 0.25 * ratio, coverage, d))
                elif ratio >= 0.65:
                    scored_matches.append((ratio, 0.0, d))

            if len(exact_matches) == 1:
                chosen = exact_matches[0]
            elif len(exact_matches) > 1:
                return {
                    "ok": False,
                    "completed": False,
                    "ambiguous": True,
                    "matches": [{"id": d["id"], "task": d["content"], "due": d["event_time_absolute"]} for d in exact_matches],
                }
            elif len(scored_matches) == 1:
                chosen = scored_matches[0][2]
            elif len(scored_matches) > 1:
                scored_matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
                top_score, top_cov, top_row = scored_matches[0]
                sec_score, sec_cov, _ = scored_matches[1]
                # Unambiguous winner if top is a full substring match (>1.8) while runner-up isn't,
                # OR multi-token query matched 100% of query tokens on #1 and missed on #2.
                if (top_score >= 1.8 and sec_score < 1.8) or (len(core_tokens) >= 2 and top_cov == 1.0 and sec_cov < 1.0):
                    chosen = top_row
                else:
                    return {
                        "ok": False,
                        "completed": False,
                        "ambiguous": True,
                        "matches": [
                            {"id": d["id"], "task": d["content"], "due": d["event_time_absolute"]}
                            for _, _, d in scored_matches
                        ],
                    }
            else:
                return {"ok": False, "completed": False, "not_found": True, "matches": []}

            marked = _mark_ids(conn, [chosen["id"]])
            m = marked[0]
            return {
                "ok": True,
                "completed": True,
                "action": "complete_reminder",
                "ids": [m["id"]],
                "id": m["id"],
                "task": m["content"],
                "tasks": [m["content"]],
                "completed_at": completed_at,
                "matches": marked,
                "summary": f"Marked '{m['content']}' as complete. I will not remind you about it again.",
            }

    def semantic_search_memories(
        self,
        query: str,
        embed_fn: Optional[Any] = None,
        limit: int = 5,
        include_reminders: bool = False,
    ) -> List[Dict[str, Any]]:
        """Retrieve stored memories and preferences using vector cosine similarity with keyword token fallback."""
        clean_q = (query or "").strip()
        if not clean_q:
            return []

        where_clause = "WHERE (reminder_enabled = 0 OR completed = 0) ORDER BY id DESC" if include_reminders else "WHERE reminder_enabled = 0 ORDER BY id DESC"
        scanned = self._semantic_scan(
            table="memories",
            select_cols="id, created_at, category, content, event_time_absolute, reminder_enabled, fired, completed, time_mode, requires_completion, source_persona",
            text_fn=lambda r: r["content"],
            query=clean_q,
            where_sql=where_clause,
            limit=limit,
            embed_fn=embed_fn,
        )
        if scanned is not None:
            return scanned

        return self.search_memories(clean_q, limit=limit, include_reminders=include_reminders)

    def search_memories(self, query: str, limit: int = 5, include_reminders: bool = True) -> List[Dict[str, Any]]:
        """Search memories and events by exact substring first, then meaningful keyword token overlap."""
        clean_q = query.strip()
        pattern = f"%{clean_q}%"
        filter_sql = "(reminder_enabled = 0 OR completed = 0)" if include_reminders else "reminder_enabled = 0"
        with self._get_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT id, created_at, category, content, event_time_absolute, reminder_enabled, fired, completed, time_mode, requires_completion, source_persona
                FROM memories
                WHERE {filter_sql} AND (content LIKE ? OR category LIKE ?)
                ORDER BY id DESC
                LIMIT ?
                """,
                (pattern, pattern, limit),
            ).fetchall()
            if rows:
                return [dict(r) for r in rows]

            stop = {
                "tell", "me", "the", "date", "when", "where", "what", "which", "who", "how",
                "my", "mine", "i", "is", "are", "was", "were", "do", "does", "did", "have",
                "has", "about", "for", "of", "in", "on", "to", "a", "an", "and", "or",
                "remember", "recall", "show", "give", "know", "scheduled", "schedule",
            }
            tokens = [t for t in re.findall(r"[a-z0-9]+", clean_q.lower()) if len(t) >= 3 and t not in stop]
            if not tokens:
                return []
            cand_rows = conn.execute(
                f"""
                SELECT id, created_at, category, content, event_time_absolute, reminder_enabled, fired, completed, time_mode, requires_completion, source_persona
                FROM memories
                WHERE {filter_sql}
                ORDER BY id DESC LIMIT 100
                """
            ).fetchall()
            scored: List[Tuple[int, Dict[str, Any]]] = []
            for r in cand_rows:
                hay = f"{r['category']} {r['content']}".lower()
                hits = sum(1 for tok in tokens if tok in hay)
                if hits > 0:
                    scored.append((hits, dict(r)))
            scored.sort(key=lambda item: (item[0], item[1]["id"]), reverse=True)
            return [row for _, row in scored[:limit]]

    def delete_memory(self, memory_id: int) -> bool:
        """Delete a memory entry by ID."""
        with self._get_connection() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cur.rowcount > 0

    def clear_all_memories(self) -> int:
        """Clear all stored memories and reminders."""
        with self._get_connection() as conn:
            cur = conn.execute("DELETE FROM memories")
            return cur.rowcount

    # -------------------------------------------------------------------------
    # Permanent Chat History Management
    # -------------------------------------------------------------------------

    def save_chat_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        persona: str = "jarvis",
        emotion: Optional[str] = None,
        tool_used: Optional[str] = None,
        embed_fn: Optional[Any] = None,
        reply_to_turn_id: Optional[int] = None,
        thread_id: Optional[str] = None,
        intent_type: Optional[str] = None,
    ) -> int:
        """Persist a conversation turn permanently in SQLite with Needle 3 BLOB embedding and threading."""
        clean_content = (content or "").strip()
        if not clean_content:
            return 0
        created_at = datetime.now().isoformat()
        emb_blob = self._compute_embedding_blob(clean_content, embed_fn=embed_fn)

        # Automatic threading resolution if not explicitly specified
        resolved_reply_id = reply_to_turn_id
        resolved_thread_id = thread_id

        if resolved_reply_id is None and role.lower() == "user":
            auto_reply_id, auto_thread_id = self.link_incoming_message(clean_content, session_id=session_id)
            resolved_reply_id = auto_reply_id
            if resolved_thread_id is None:
                resolved_thread_id = auto_thread_id
        elif resolved_reply_id is None and role.lower() == "assistant":
            # Assistant replies directly to the most recent user turn in this session
            with self._get_connection() as conn:
                last_u = conn.execute(
                    "SELECT id, thread_id FROM chat_turns WHERE session_id = ? AND role = 'user' ORDER BY id DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
                if last_u:
                    resolved_reply_id = last_u["id"]
                    if resolved_thread_id is None:
                        resolved_thread_id = last_u["thread_id"]

        with self._get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_turns (
                    session_id, created_at, role, content, persona, emotion, tool_used, embedding,
                    reply_to_turn_id, thread_id, intent_type
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    created_at,
                    role.lower(),
                    clean_content,
                    persona.lower(),
                    emotion,
                    tool_used,
                    emb_blob,
                    resolved_reply_id,
                    resolved_thread_id,
                    intent_type,
                ),
            )
            return cur.lastrowid

    def link_incoming_message(
        self,
        text: str,
        session_id: str,
        is_followup: bool = False,
        embed_fn: Optional[Any] = None,
    ) -> Tuple[Optional[int], Optional[str]]:
        """Link incoming user message to the exact previous turn id and thread it continues.

        Uses active interaction state, pronoun/elliptical reply heuristics, and Needle embedding
        cosine similarity (>= 0.55).
        """
        clean = (text or "").strip().lower()
        if not clean:
            return None, None

        import uuid
        now_ts = time.time()

        with self._get_connection() as conn:
            recent = conn.execute(
                """
                SELECT id, role, content, thread_id, created_at, embedding
                FROM chat_turns
                WHERE session_id = ?
                ORDER BY id DESC LIMIT 5
                """,
                (session_id,),
            ).fetchall()

        if not recent:
            new_thread = f"th_{int(now_ts)}_{uuid.uuid4().hex[:6]}"
            return None, new_thread

        last_turn = recent[0]
        last_id = last_turn["id"]
        last_thread = last_turn["thread_id"] or f"th_{int(now_ts)}_{uuid.uuid4().hex[:6]}"

        # 1. Direct follow-up flag (from interaction state or explicit continuation)
        if is_followup:
            return last_id, last_thread

        # 2. Pronouns, short affirmative/negative, or elliptical replies
        elliptical_pattern = re.compile(
            r"^(yes|yeah|yep|sure|ok|okay|no|nope|cancel|why|what|how|it|that|this|open\s+it|open\s+all|tell\s+more|elaborate)\b"
            r"|\b(it|that|this|them|those|previous|last\s+one)\b",
            re.IGNORECASE,
        )
        if elliptical_pattern.search(clean):
            return last_id, last_thread

        # 3. Needle Semantic Cosine Similarity against recent turns
        effective_embed = embed_fn or self.embed_fn
        if effective_embed is not None and callable(effective_embed):
            try:
                import numpy as np
                q_vec = np.array(effective_embed(clean), dtype=np.float32)
                q_norm = np.linalg.norm(q_vec)
                if q_norm > 1e-9:
                    best_sim = 0.0
                    best_turn = None
                    for r in recent:
                        blob = r["embedding"]
                        if blob:
                            c_vec = np.frombuffer(blob, dtype=np.float32)
                            if c_vec.shape == q_vec.shape:
                                c_norm = np.linalg.norm(c_vec)
                                if c_norm > 1e-9:
                                    sim = float(np.dot(q_vec, c_vec) / (q_norm * c_norm))
                                    if sim > best_sim:
                                        best_sim = sim
                                        best_turn = r
                    if best_turn is not None and best_sim >= 0.55:
                        target_thread = best_turn["thread_id"] or last_thread
                        return best_turn["id"], target_thread
            except Exception:
                pass

        # 4. Check time elapsed since last turn (<60s continues thread)
        try:
            last_dt = datetime.fromisoformat(last_turn["created_at"])
            delta_sec = (datetime.now() - last_dt).total_seconds()
            if delta_sec < 60.0:
                return last_id, last_thread
        except Exception:
            pass

        # 5. New independent conversation thread
        new_thread = f"th_{int(now_ts)}_{uuid.uuid4().hex[:6]}"
        return None, new_thread

    def get_core_dossier(self) -> str:
        """Return a compact (<60 tokens) summary of key user profile facts plus local time."""
        now = datetime.now()
        time_str = now.strftime("%A, %b %d, %I:%M %p")

        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT category, key, value
                FROM user_profile
                WHERE category IN ('identity', 'preference', 'goal', 'project', 'habit', 'mood', 'education', 'workplace')
                ORDER BY confidence DESC, updated_at DESC LIMIT 12
                """
            ).fetchall()

        if not rows:
            return f"[Core User Dossier | {time_str} | No saved profile facts yet]"

        lines = [f"[Core User Dossier | {time_str}]"]
        seen_keys = set()
        for r in rows:
            cat = r["category"].capitalize()
            k = r["key"].capitalize()
            v = r["value"].strip()
            item_id = f"{cat}:{k}"
            if item_id in seen_keys:
                continue
            seen_keys.add(item_id)
            lines.append(f"- {k} ({cat}): {v}")

        return "\n".join(lines[:8])

    def get_upcoming_events(self, days: int = 7) -> List[Dict[str, Any]]:
        """Retrieve upcoming reminders and events scheduled within the next N days."""
        now = datetime.now()
        horizon = now + timedelta(days=days)
        events: List[Dict[str, Any]] = []

        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, category, content, event_time_absolute, reminder_enabled, fired, time_mode, requires_completion
                FROM memories
                WHERE event_time_absolute IS NOT NULL
                  AND event_time_absolute != ''
                  AND fired = 0
                  AND completed = 0
                ORDER BY event_time_absolute ASC
                """
            ).fetchall()

        for r in rows:
            raw_time = r["event_time_absolute"]
            try:
                evt_dt = datetime.fromisoformat(raw_time)
                if now <= evt_dt <= horizon:
                    t_mode = r["time_mode"] or "explicit"
                    events.append({
                        "id": r["id"],
                        "category": r["category"],
                        "content": r["content"],
                        "task": r["content"],
                        "event_time_absolute": raw_time,
                        "time": raw_time,
                        "time_mode": t_mode,
                        "friendly": evt_dt.strftime("%A, %d/%m/%Y") if t_mode == "date_only" else evt_dt.strftime("%A at %I:%M %p"),
                    })
            except Exception:
                continue

        return events

    def get_unified_context_package(
        self,
        query: str,
        session_id: str,
        limit_history: int = 5,
        limit_preferences: int = 3,
        event_days: int = 7,
    ) -> Dict[str, Any]:
        """Assembles the 4-Domain Semantic Index into a structured context package."""
        return {
            "core_dossier": self.get_core_dossier(),
            "relevant_history": self.get_relevant_history_turns(query, limit=limit_history, exclude_session=session_id),
            "relevant_preferences": self.search_profile(query, limit=limit_preferences),
            "upcoming_events": self.get_upcoming_events(days=event_days),
        }

    def get_recent_chat_turns(
        self,
        limit: int = 5,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve the last N turns in chronological order."""
        with self._get_connection() as conn:
            if session_id:
                rows = conn.execute(
                    """
                    SELECT id, session_id, created_at, role, content, persona, emotion, tool_used
                    FROM chat_turns
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, session_id, created_at, role, content, persona, emotion, tool_used
                    FROM chat_turns
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

            # Reverse to return in chronological order
            return [dict(r) for r in reversed(rows)]

    def get_relevant_history_turns(
        self,
        query: str,
        limit: int = 5,
        exclude_session: Optional[str] = None,
        embed_fn: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve top N most semantically relevant conversation turns from permanent history
        using vector cosine similarity against cached Needle 3 BLOB embeddings.
        """
        clean_q = (query or "").strip()
        if not clean_q:
            return []

        where_sql = (
            "WHERE session_id != ? AND role IN ('user', 'assistant') ORDER BY id DESC LIMIT 500"
            if exclude_session
            else "WHERE role IN ('user', 'assistant') ORDER BY id DESC LIMIT 500"
        )
        params: Tuple[Any, ...] = (exclude_session,) if exclude_session else ()
        scanned = self._semantic_scan(
            table="chat_turns",
            select_cols="id, session_id, created_at, role, content, persona, emotion, tool_used",
            text_fn=lambda r: r["content"],
            query=clean_q,
            where_sql=where_sql,
            params=params,
            limit=limit,
            embed_fn=embed_fn,
        )
        if scanned is not None:
            return scanned

        # Keyword fallback
        pattern = f"%{clean_q}%"
        with self._get_connection() as conn:
            if exclude_session:
                rows = conn.execute(
                    """
                    SELECT id, session_id, created_at, role, content, persona, emotion, tool_used
                    FROM chat_turns
                    WHERE session_id != ? AND role IN ('user', 'assistant') AND content LIKE ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (exclude_session, pattern, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, session_id, created_at, role, content, persona, emotion, tool_used
                    FROM chat_turns
                    WHERE role IN ('user', 'assistant') AND content LIKE ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (pattern, limit),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_session_turns(self, session_id: str) -> List[Dict[str, Any]]:
        """Retrieve all turns from a specific session in chronological order."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, created_at, role, content, persona, emotion, tool_used
                FROM chat_turns
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_last_session_summary(self, exclude_session: Optional[str] = None) -> Optional[str]:
        """Retrieve the summary of the most recent previous session."""
        with self._get_connection() as conn:
            if exclude_session:
                row = conn.execute(
                    """
                    SELECT content FROM chat_turns
                    WHERE role = 'system' AND session_id != ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (exclude_session,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT content FROM chat_turns
                    WHERE role = 'system'
                    ORDER BY id DESC LIMIT 1
                    """
                ).fetchone()
            return row["content"] if row else None

    def clear_chat_history(self) -> int:
        """Clear all chat turns permanently on user voice command."""
        with self._get_connection() as conn:
            cur = conn.execute("DELETE FROM chat_turns")
            return cur.rowcount

    # -------------------------------------------------------------------------
    # Permanent User Profile Management
    # -------------------------------------------------------------------------

    def upsert_profile(
        self,
        category: str,
        key: str,
        value: str,
        confidence: float = 1.0,
        source: str = "inferred",
        embed_fn: Optional[Any] = None,
    ) -> int:
        """Insert or update a user profile fact permanently enforcing inferred < explicit <= user_taught authority."""
        now_iso = datetime.now().isoformat()
        clean_cat = category.strip().lower()
        clean_key = key.strip().lower()
        clean_val = " ".join(value.strip().split())
        clean_source = (source or "inferred").strip().lower()
        if clean_source not in _SOURCE_PRIORITY:
            clean_source = "inferred"
        emb_blob = self._compute_embedding_blob(f"{clean_key}: {clean_val}", embed_fn=embed_fn)

        with self._get_connection() as conn:
            existing = conn.execute(
                "SELECT id, source FROM user_profile WHERE category = ? AND key = ?",
                (clean_cat, clean_key),
            ).fetchone()
            if existing is not None:
                existing_rank = _SOURCE_PRIORITY.get(str(existing["source"]).lower(), 0)
                incoming_rank = _SOURCE_PRIORITY.get(clean_source, 0)
                if incoming_rank < existing_rank:
                    return int(existing["id"])

            cur = conn.execute(
                """
                INSERT INTO user_profile (created_at, updated_at, category, key, value, confidence, source, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(category, key) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    value = excluded.value,
                    confidence = excluded.confidence,
                    source = excluded.source,
                    embedding = excluded.embedding
                """,
                (now_iso, now_iso, clean_cat, clean_key, clean_val, confidence, clean_source, emb_blob),
            )
            return cur.lastrowid

    def record_user_fact(
        self,
        *,
        fact_text: str,
        category: str = "preference",
        profile_category: Optional[str] = None,
        profile_key: Optional[str] = None,
        profile_value: Optional[str] = None,
        source: str = "user_taught",
        persona: str = "jarvis",
    ) -> Dict[str, Any]:
        """Single authoritative writer syncing user_profile and deduplicated memories after STT validation."""
        kind = "name" if (profile_key == "name" and profile_category == "identity") else "preference_statement"
        if not is_valid_extracted_fact(fact_text, kind="preference_statement"):
            return {"ok": False, "rejected": True, "reason": "invalid_or_stt_noise"}

        if profile_category and profile_key and profile_value is not None:
            if not is_valid_extracted_fact(profile_value, kind=kind):
                return {"ok": False, "rejected": True, "reason": "invalid_profile_value"}
            self.upsert_profile(
                category=profile_category,
                key=profile_key,
                value=profile_value,
                source=source,
            )

        mem_id = self.add_memory(
            content=fact_text,
            category=category,
            reminder_enabled=False,
            persona=persona,
        )
        return {"ok": True, "id": mem_id}

    def get_profile(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve user profile entries, optionally filtered by category."""
        with self._get_connection() as conn:
            if category:
                rows = conn.execute(
                    "SELECT id, created_at, updated_at, category, key, value, confidence, source "
                    "FROM user_profile WHERE category = ? ORDER BY key ASC",
                    (category.strip().lower(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, created_at, updated_at, category, key, value, confidence, source "
                    "FROM user_profile ORDER BY category ASC, key ASC"
                ).fetchall()
            return [dict(r) for r in rows]

    def get_profile_value(self, category: str, key: str) -> Optional[str]:
        """Get a specific profile value by category and key."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT value FROM user_profile WHERE category = ? AND key = ?",
                (category.strip().lower(), key.strip().lower()),
            ).fetchone()
            return row["value"] if row else None

    def search_profile(
        self,
        query: str,
        limit: int = 3,
        embed_fn: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Semantic search across user profile entries using Needle 3 embeddings."""
        clean_q = (query or "").strip()
        if not clean_q:
            return []

        scanned = self._semantic_scan(
            table="user_profile",
            select_cols="id, created_at, updated_at, category, key, value, confidence, source",
            text_fn=lambda r: f"{r['key']}: {r['value']}",
            query=clean_q,
            limit=limit,
            embed_fn=embed_fn,
        )
        if scanned is not None:
            return scanned

        # Keyword fallback
        pattern = f"%{clean_q}%"
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT id, created_at, updated_at, category, key, value, confidence, source "
                "FROM user_profile WHERE key LIKE ? OR value LIKE ? LIMIT ?",
                (pattern, pattern, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def clear_profile(self) -> int:
        """Clear all stored user profile facts."""
        with self._get_connection() as conn:
            cur = conn.execute("DELETE FROM user_profile")
            return cur.rowcount

    # -------------------------------------------------------------------------
    # Continuous Adaptive Intent Learning & Distilled Rules (Phase 11)
    # -------------------------------------------------------------------------

    def record_learned_pattern(
        self,
        raw_query: str,
        normalized_query: str,
        target_tool: str,
        target_args: Dict[str, Any],
        pattern_template: Optional[str] = None,
        required_last_tool: Optional[str] = None,
        embedding: Optional[bytes] = None,
        verified: bool = False,
        source: str = "universal_llm",
        embed_fn: Optional[Any] = None,
        confidence: float = 1.0,
        is_active: int = 1,
    ) -> int:
        """Store or update a learned intent pattern with frequency counting and LRU enforcement."""
        clean_raw = (raw_query or "").strip()
        clean_norm = (normalized_query or clean_raw).strip()
        now_ts = time.time()
        now_iso = datetime.now().isoformat()
        args_json = json.dumps(target_args or {})
        emb_blob = embedding if embedding is not None else self._compute_embedding_blob(clean_raw, embed_fn=embed_fn)

        with self._get_connection() as conn:
            # Check for existing match on identical raw query and target tool
            row = conn.execute(
                """
                SELECT id, frequency, verified, embedding FROM learned_patterns
                WHERE raw_query = ? AND target_tool = ? AND (required_last_tool = ? OR (required_last_tool IS NULL AND ? IS NULL))
                LIMIT 1
                """,
                (clean_raw, target_tool, required_last_tool, required_last_tool),
            ).fetchone()

            if row:
                row_id = row["id"]
                new_freq = row["frequency"] + 1
                new_ver = 1 if (row["verified"] or verified) else 0
                final_emb = emb_blob if emb_blob is not None else row["embedding"]
                # Repeating an inactive candidate (frequency >= 2) or verifying promotes it to active
                final_conf = 1.0 if (new_freq >= 2 or new_ver) else float(confidence)
                final_active = 1 if (new_freq >= 2 or new_ver or is_active) else 0
                conn.execute(
                    """
                    UPDATE learned_patterns
                    SET frequency = ?,
                        last_used_at = ?,
                        target_args_json = ?,
                        pattern_template = COALESCE(?, pattern_template),
                        required_last_tool = ?,
                        embedding = ?,
                        is_active = ?,
                        confidence = ?,
                        verified = ?
                    WHERE id = ?
                    """,
                    (new_freq, now_ts, args_json, pattern_template, required_last_tool, final_emb, final_active, final_conf, new_ver, row_id),
                )
                return row_id
            else:
                cur = conn.execute(
                    """
                    INSERT INTO learned_patterns (
                        raw_query, normalized_query, pattern_template, target_tool,
                        target_args_json, required_last_tool, embedding, frequency,
                        confidence, verified, source, last_used_at, created_at, is_active
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_raw,
                        clean_norm,
                        pattern_template,
                        target_tool,
                        args_json,
                        required_last_tool,
                        emb_blob,
                        float(confidence),
                        1 if verified else 0,
                        source,
                        now_ts,
                        now_iso,
                        1 if is_active else 0,
                    ),
                )
                new_id = cur.lastrowid
                self.enforce_learned_patterns_lru(max_rows=2000, conn=conn)
                return new_id

    def apply_learned_pattern_penalty(self, pattern_id: int, delta: float = -0.5) -> float:
        """Apply a penalty to a learned pattern's confidence; deactivates if confidence < 0.5."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT id, confidence FROM learned_patterns WHERE id = ?", (pattern_id,)).fetchone()
            if not row:
                return 0.0
            new_conf = max(0.0, float(row["confidence"]) + delta)
            is_act = 1 if new_conf >= 0.5 else 0
            now_ts = time.time()
            conn.execute(
                "UPDATE learned_patterns SET confidence = ?, is_active = ?, last_used_at = ? WHERE id = ?",
                (new_conf, is_act, now_ts, pattern_id),
            )
            return new_conf

    def get_active_learned_patterns(self) -> List[Dict[str, Any]]:
        """Retrieve all active learned patterns ordered by confidence and frequency."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, raw_query, normalized_query, pattern_template, target_tool,
                       target_args_json, required_last_tool, embedding, frequency,
                       confidence, verified, source, last_used_at, created_at
                FROM learned_patterns
                WHERE is_active = 1
                ORDER BY confidence DESC, frequency DESC
                """
            ).fetchall()
            results = []
            for r in rows:
                d = dict(r)
                try:
                    d["target_args"] = json.loads(d.get("target_args_json") or "{}")
                except Exception:
                    d["target_args"] = {}
                results.append(d)
            return results

    def get_active_distilled_rules(self) -> List[Dict[str, Any]]:
        """Retrieve all active compiled regex rules ordered by precision and support count."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, regex_pattern, target_tool, arg_mapping_json, support_count, precision_score, created_at
                FROM distilled_rules
                WHERE is_active = 1
                ORDER BY precision_score DESC, support_count DESC
                """
            ).fetchall()
            results = []
            for r in rows:
                d = dict(r)
                try:
                    d["arg_mapping"] = json.loads(d.get("arg_mapping_json") or "{}")
                except Exception:
                    d["arg_mapping"] = {}
                results.append(d)
            return results

    def insert_distilled_rule(
        self,
        regex_pattern: str,
        target_tool: str,
        arg_mapping: Dict[str, Any],
        support_count: int = 3,
        precision_score: float = 1.0,
    ) -> int:
        """Insert or replace a distilled regex rule."""
        now_iso = datetime.now().isoformat()
        mapping_json = json.dumps(arg_mapping or {})
        with self._get_connection() as conn:
            cur = conn.execute(
                """
                INSERT OR REPLACE INTO distilled_rules (
                    regex_pattern, target_tool, arg_mapping_json,
                    support_count, precision_score, created_at, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, 1)
                """,
                (regex_pattern, target_tool, mapping_json, support_count, precision_score, now_iso),
            )
            return cur.lastrowid

    def enforce_learned_patterns_lru(self, max_rows: int = 2000, conn: Optional[sqlite3.Connection] = None) -> int:
        """Evict oldest low-frequency unverified patterns when row count exceeds max_rows."""
        def _enforce(c):
            cnt_row = c.execute("SELECT COUNT(*) AS cnt FROM learned_patterns").fetchone()
            cnt = cnt_row["cnt"] if cnt_row else 0
            if cnt > max_rows:
                to_delete = max(100, cnt - max_rows)
                cur = c.execute(
                    """
                    DELETE FROM learned_patterns
                    WHERE id IN (
                        SELECT id FROM learned_patterns
                        ORDER BY verified ASC, frequency ASC, last_used_at ASC
                        LIMIT ?
                    )
                    """,
                    (to_delete,),
                )
                return cur.rowcount
            return 0

        if conn is not None:
            return _enforce(conn)
        with self._get_connection() as c:
            return _enforce(c)

    # -------------------------------------------------------------------------
    # Consensus Council "Real Jarvis" Episodic Memory Methods
    # -------------------------------------------------------------------------

    def upsert_daily_episode(
        self,
        date: str,
        summary: str,
        open_threads: Union[List[str], str],
        mood_inferred: str = "neutral",
        conn: Optional[sqlite3.Connection] = None,
    ) -> int:
        """Insert or update a daily episodic narrative and open task threads."""
        threads_json = json.dumps(open_threads) if isinstance(open_threads, list) else str(open_threads)
        now_iso = datetime.now(timezone.utc).isoformat()

        def _upsert(c):
            existing = c.execute("SELECT id FROM daily_episodes WHERE date = ?", (date,)).fetchone()
            if existing:
                c.execute(
                    """
                    UPDATE daily_episodes
                    SET summary = ?, open_threads = ?, mood_inferred = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (summary, threads_json, mood_inferred, now_iso, existing["id"]),
                )
                return int(existing["id"])
            else:
                cur = c.execute(
                    """
                    INSERT INTO daily_episodes (date, summary, open_threads, mood_inferred, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (date, summary, threads_json, mood_inferred, now_iso, now_iso),
                )
                return int(cur.lastrowid)

        if conn is not None:
            return _upsert(conn)
        with self._get_connection() as c:
            return _upsert(c)

    def get_latest_episode(self, conn: Optional[sqlite3.Connection] = None) -> Optional[Dict[str, Any]]:
        """Retrieve the most recent daily episodic summary and open threads."""
        def _get(c):
            row = c.execute("SELECT * FROM daily_episodes ORDER BY date DESC, id DESC LIMIT 1").fetchone()
            if not row:
                return None
            res = dict(row)
            try:
                res["open_threads"] = json.loads(res.get("open_threads") or "[]")
            except Exception:
                res["open_threads"] = [res.get("open_threads")]
            return res

        if conn is not None:
            return _get(conn)
        with self._get_connection() as c:
            return _get(c)

    def get_episode_by_date(self, date: str, conn: Optional[sqlite3.Connection] = None) -> Optional[Dict[str, Any]]:
        """Retrieve an episodic entry for a specific date (YYYY-MM-DD)."""
        def _get(c):
            row = c.execute("SELECT * FROM daily_episodes WHERE date = ?", (date,)).fetchone()
            if not row:
                return None
            res = dict(row)
            try:
                res["open_threads"] = json.loads(res.get("open_threads") or "[]")
            except Exception:
                res["open_threads"] = [res.get("open_threads")]
            return res

        if conn is not None:
            return _get(conn)
        with self._get_connection() as c:
            return _get(c)


# Singleton instance
_global_memory_manager: Optional[MemoryManager] = None


def get_memory_manager(db_path: Optional[Path] = None) -> MemoryManager:
    """Retrieve or initialize the global memory manager instance."""
    global _global_memory_manager
    if db_path is not None:
        _global_memory_manager = MemoryManager(db_path=db_path)
    elif _global_memory_manager is None or not _global_memory_manager.db_path.exists():
        _global_memory_manager = MemoryManager(db_path=DEFAULT_DB_PATH)
    return _global_memory_manager

