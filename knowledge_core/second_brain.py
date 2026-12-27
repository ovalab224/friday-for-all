"""Phase 6 Second-Brain associative notes graph (pure Python stdlib + SQLite FTS5)."""

from __future__ import annotations

import difflib
import json
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from . import db as schema

VALID_PROVENANCES = frozenset(
    {"user_taught", "verified_code", "distilled_doc", "unverified_research"}
)
VALID_STATUSES = frozenset({"trusted", "unverified_research", "archived"})

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "define",
        "did",
        "do",
        "does",
        "done",
        "explain",
        "find",
        "for",
        "from",
        "get",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "how",
        "i",
        "if",
        "important",
        "in",
        "into",
        "is",
        "it",
        "its",
        "know",
        "like",
        "me",
        "mean",
        "my",
        "note",
        "notes",
        "of",
        "on",
        "or",
        "our",
        "please",
        "she",
        "should",
        "show",
        "some",
        "tell",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "use",
        "using",
        "was",
        "we",
        "were",
        "what",
        "what's",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_HASHTAG_RE = re.compile(r"#([A-Za-z0-9][A-Za-z0-9_\-]*)")
_TRAILING_TAGS_RE = re.compile(r"(?:\s+#[A-Za-z0-9][A-Za-z0-9_\-]*)+\s*$")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-]*")
_SECOND_BRAIN_SCHEMA = """
CREATE TABLE IF NOT EXISTS brain_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL DEFAULT '' COLLATE NOCASE,
    content TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    provenance TEXT NOT NULL CHECK(provenance IN ('user_taught', 'verified_code', 'distilled_doc', 'unverified_research')),
    status TEXT NOT NULL CHECK(status IN ('trusted', 'unverified_research', 'archived')),
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_brain_notes_status
    ON brain_notes(status, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_brain_notes_title
    ON brain_notes(title, status);

CREATE TABLE IF NOT EXISTS brain_links (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_tag TEXT NOT NULL COLLATE NOCASE,
    target_tag TEXT NOT NULL COLLATE NOCASE,
    weight INTEGER NOT NULL DEFAULT 1,
    updated_at REAL NOT NULL,
    UNIQUE(source_tag, target_tag)
);

CREATE INDEX IF NOT EXISTS idx_brain_links_src
    ON brain_links(source_tag, weight DESC);

CREATE INDEX IF NOT EXISTS idx_brain_links_tgt
    ON brain_links(target_tag, weight DESC);
"""


def extract_tags_and_clean_content(
    raw_content: str,
    explicit_tags: Sequence[str] | None = None,
    *,
    max_auto_tags: int = 6,
) -> tuple[str, list[str]]:
    """Extract #tags (or auto keywords if none) and return cleaned content + normalized tags."""
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise ValueError("content must be a non-empty string")

    inline_tags = [m.group(1).lower() for m in _HASHTAG_RE.finditer(raw_content)]
    without_trailing = _TRAILING_TAGS_RE.sub("", raw_content).strip()
    cleaned = _HASHTAG_RE.sub(lambda m: m.group(1), without_trailing).strip()
    if not cleaned:
        cleaned = _HASHTAG_RE.sub(lambda m: m.group(1), raw_content).strip()

    tags: list[str] = []
    seen: set[str] = set()
    for tag in [*(explicit_tags or ()), *inline_tags]:
        norm = tag.strip().lstrip("#").lower()
        if norm and norm not in seen:
            seen.add(norm)
            tags.append(norm)

    if not tags:
        for tok in _TOKEN_RE.findall(cleaned.lower()):
            if len(tok) >= 3 and tok not in _STOPWORDS and tok not in seen:
                seen.add(tok)
                tags.append(tok)
                if len(tags) >= max_auto_tags:
                    break
    return cleaned, tags


def _expand_fts_tag_text(tags: Sequence[str]) -> str:
    parts: list[str] = []
    for tag in tags:
        parts.append(tag)
        for sub in re.split(r"[_\-]+", tag):
            if sub and sub != tag:
                parts.append(sub)
    return " ".join(parts)


def _expand_query_tokens(query: str) -> list[str]:
    raw_tokens = _TOKEN_RE.findall(query.lower())
    out: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        for sub in (tok, *re.split(r"[_\-]+", tok)):
            if len(sub) >= 2 and sub not in _STOPWORDS and sub not in seen:
                seen.add(sub)
                out.append(sub)
            if sub == "colour" and "color" not in seen:
                seen.add("color")
                out.append("color")
            elif sub == "color" and "colour" not in seen:
                seen.add("colour")
                out.append("colour")
    return out


def _sanitize_fts_terms(tokens: Sequence[str]) -> str:
    clauses: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        clean = re.sub(r"[^a-z0-9_]", "", tok.lower())
        if not clean or clean in _STOPWORDS:
            continue
        exact = f'"{clean}"'
        if exact not in seen:
            seen.add(exact)
            clauses.append(exact)
        if len(clean) >= 4:
            pref = f"{clean}*"
            if pref not in seen:
                seen.add(pref)
                clauses.append(pref)
    return " OR ".join(clauses)


def _is_local_only_tags(tags_raw: Any) -> bool:
    if isinstance(tags_raw, str):
        try:
            tags = json.loads(tags_raw) if tags_raw else []
        except json.JSONDecodeError:
            tags = []
    else:
        tags = list(tags_raw or ())
    return any(str(t).strip().lower() == "local_only" for t in tags)


def _row_to_note(row: sqlite3.Row, **extra: Any) -> dict[str, Any]:
    tags_raw = row["tags_json"]
    try:
        tags = json.loads(tags_raw) if tags_raw else []
    except json.JSONDecodeError:
        tags = []
    note: dict[str, Any] = {
        "id": int(row["id"]),
        "title": str(row["title"]),
        "content": str(row["content"]),
        "tags": [str(t) for t in tags],
        "provenance": str(row["provenance"]),
        "status": str(row["status"]),
        "created_at": float(row["created_at"]),
        "updated_at": float(row["updated_at"]),
    }
    note.update(extra)
    return note


class SecondBrainGraph:
    """Relation-free associative notes store with FTS5 BM25, difflib recovery, and co-occurrence links."""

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
        self.conn.executescript(_SECOND_BRAIN_SCHEMA)
        try:
            self.conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS brain_notes_fts "
                "USING fts5(title, content, tags, tokenize='porter unicode61')"
            )
            self._has_fts5 = True
        except sqlite3.OperationalError:
            self._has_fts5 = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise sqlite3.ProgrammingError("Cannot operate on a closed SecondBrainGraph")

    def close(self) -> None:
        if not self._closed:
            try:
                if self._owns_conn:
                    self.conn.close()
            finally:
                self._closed = True

    def __enter__(self) -> "SecondBrainGraph":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[None]:
        self._ensure_open()
        if self.conn.in_transaction:
            self._sp_counter += 1
            sp_name = f"p6sb_sp_{self._sp_counter}"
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

    def _fts_upsert(self, note_id: int, title: str, content: str, tags: Sequence[str], status: str) -> None:
        if not self._has_fts5:
            return
        self.conn.execute("DELETE FROM brain_notes_fts WHERE rowid = ?", (note_id,))
        if status != "archived":
            self.conn.execute(
                "INSERT INTO brain_notes_fts(rowid, title, content, tags) VALUES (?, ?, ?, ?)",
                (note_id, title, content, _expand_fts_tag_text(tags)),
            )

    def _fts_delete(self, note_id: int) -> None:
        if self._has_fts5:
            self.conn.execute("DELETE FROM brain_notes_fts WHERE rowid = ?", (note_id,))

    def _update_links(self, tags: Sequence[str], delta: int, now: float) -> None:
        unique = sorted({t.strip().lower() for t in tags if t and t.strip()})
        if len(unique) < 2 or delta == 0:
            return
        for i in range(len(unique)):
            src = unique[i]
            for j in range(i + 1, len(unique)):
                tgt = unique[j]
                if delta > 0:
                    self.conn.execute(
                        "INSERT INTO brain_links (source_tag, target_tag, weight, updated_at) "
                        "VALUES (?, ?, ?, ?) "
                        "ON CONFLICT(source_tag, target_tag) DO UPDATE SET "
                        "weight = weight + excluded.weight, updated_at = excluded.updated_at",
                        (src, tgt, delta, now),
                    )
                else:
                    self.conn.execute(
                        "UPDATE brain_links SET weight = weight + ?, updated_at = ? "
                        "WHERE source_tag = ? AND target_tag = ?",
                        (delta, now, src, tgt),
                    )
                    self.conn.execute(
                        "DELETE FROM brain_links "
                        "WHERE source_tag = ? AND target_tag = ? AND weight <= 0",
                        (src, tgt),
                    )

    def add_note(
        self,
        content: str,
        *,
        title: str = "",
        tags: Sequence[str] | None = None,
        provenance: str = "user_taught",
        status: str | None = None,
    ) -> dict[str, Any]:
        """Store an arbitrary note and update associative co-occurrence links when trusted."""
        if provenance not in VALID_PROVENANCES:
            raise ValueError(f"Invalid provenance: {provenance!r}")
        clean_title = title.strip()
        cleaned, extracted_tags = extract_tags_and_clean_content(content, tags)
        effective_status = (
            "unverified_research"
            if provenance == "unverified_research"
            else ("trusted" if status is None else status)
        )
        if effective_status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {effective_status!r}")
        now = time.time()

        with self._tx():
            cur = self.conn.execute(
                "INSERT INTO brain_notes "
                "(title, content, tags_json, provenance, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    clean_title,
                    cleaned,
                    json.dumps(extracted_tags, ensure_ascii=False),
                    provenance,
                    effective_status,
                    now,
                    now,
                ),
            )
            note_id = int(cur.lastrowid)
            self._fts_upsert(note_id, clean_title, cleaned, extracted_tags, effective_status)
            if effective_status == "trusted":
                self._update_links(extracted_tags, 1, now)
        saved = self.get_note(note_id)
        assert saved is not None
        return saved

    def get_note(self, note_id: int) -> dict[str, Any] | None:
        self._ensure_open()
        row = self.conn.execute(
            "SELECT * FROM brain_notes WHERE id = ?",
            (note_id,),
        ).fetchone()
        return _row_to_note(row) if row is not None else None

    def list_notes(
        self,
        *,
        limit: int = 20,
        include_unverified: bool = False,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        if limit <= 0:
            return []
        statuses = ("trusted", "unverified_research") if include_unverified else ("trusted",)
        ph = ", ".join("?" for _ in statuses)
        rows = self.conn.execute(
            f"SELECT * FROM brain_notes WHERE status IN ({ph}) "
            f"ORDER BY updated_at DESC, id DESC LIMIT ?",
            (*statuses, limit),
        ).fetchall()
        return [_row_to_note(r) for r in rows]

    def edit_note(
        self,
        note_id: int,
        content: str,
        *,
        title: str | None = None,
        tags: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Update note text/tags and keep FTS5 + brain_links weights synchronized."""
        now = time.time()
        with self._tx():
            row = self.conn.execute(
                "SELECT * FROM brain_notes WHERE id = ?",
                (note_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Note id={note_id} not found")
            old_tags = json.loads(row["tags_json"]) if row["tags_json"] else []
            new_title = str(row["title"]) if title is None else title.strip()
            cleaned, new_tags = extract_tags_and_clean_content(content, tags)
            status = str(row["status"])

            self.conn.execute(
                "UPDATE brain_notes SET title = ?, content = ?, tags_json = ?, updated_at = ? "
                "WHERE id = ?",
                (new_title, cleaned, json.dumps(new_tags, ensure_ascii=False), now, note_id),
            )
            self._fts_upsert(note_id, new_title, cleaned, new_tags, status)
            if status == "trusted":
                self._update_links(old_tags, -1, now)
                self._update_links(new_tags, 1, now)
        updated = self.get_note(note_id)
        assert updated is not None
        return updated

    def delete_note(self, note_id: int) -> bool:
        """Delete a note and cleanly decrement its co-occurrence links."""
        now = time.time()
        with self._tx():
            row = self.conn.execute(
                "SELECT tags_json, status FROM brain_notes WHERE id = ?",
                (note_id,),
            ).fetchone()
            if row is None:
                return False
            if row["status"] == "trusted":
                old_tags = json.loads(row["tags_json"]) if row["tags_json"] else []
                self._update_links(old_tags, -1, now)
            self._fts_delete(note_id)
            self.conn.execute("DELETE FROM brain_notes WHERE id = ?", (note_id,))
            return True

    def promote_note(self, note_id: int, *, force: bool = False) -> dict[str, Any]:
        """Promote a staged note to trusted, updating FTS5 + brain_links atomically."""
        now = time.time()
        with self._tx():
            row = self.conn.execute(
                "SELECT * FROM brain_notes WHERE id = ?",
                (note_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Note id={note_id} not found")

            title = str(row["title"]).strip()
            if title:
                conflicts = self.conn.execute(
                    "SELECT id, provenance, tags_json FROM brain_notes "
                    "WHERE title = ? AND status = 'trusted' AND id != ?",
                    (title, note_id),
                ).fetchall()
                for c in conflicts:
                    if c["provenance"] == "user_taught" and not force:
                        raise ValueError(
                            f"Cannot overwrite trusted user_taught note titled {title!r} without force=True"
                        )
                    old_tags = json.loads(c["tags_json"]) if c["tags_json"] else []
                    self._update_links(old_tags, -1, now)
                    self._fts_delete(int(c["id"]))
                    self.conn.execute(
                        "UPDATE brain_notes SET status = 'archived', updated_at = ? WHERE id = ?",
                        (now, c["id"]),
                    )

            note_tags = json.loads(row["tags_json"]) if row["tags_json"] else []
            was_trusted = row["status"] == "trusted"
            self.conn.execute(
                "UPDATE brain_notes SET status = 'trusted', updated_at = ? WHERE id = ?",
                (now, note_id),
            )
            self._fts_upsert(note_id, str(row["title"]), str(row["content"]), note_tags, "trusted")
            if not was_trusted:
                self._update_links(note_tags, 1, now)
        promoted = self.get_note(note_id)
        assert promoted is not None
        return promoted

    def query_links(self, tag: str) -> list[dict[str, Any]]:
        """Return co-occurring associative neighbor tags ordered by descending weight."""
        self._ensure_open()
        clean_tag = tag.strip().lstrip("#").lower()
        if not clean_tag:
            return []
        rows = self.conn.execute(
            "SELECT source_tag, target_tag, weight, updated_at "
            "FROM brain_links "
            "WHERE source_tag = ? OR target_tag = ? "
            "ORDER BY weight DESC, updated_at DESC",
            (clean_tag, clean_tag),
        ).fetchall()
        links: list[dict[str, Any]] = []
        for r in rows:
            neighbor = (
                str(r["target_tag"])
                if str(r["source_tag"]).lower() == clean_tag
                else str(r["source_tag"])
            )
            links.append(
                {
                    "tag": neighbor,
                    "weight": int(r["weight"]),
                    "updated_at": float(r["updated_at"]),
                }
            )
        return links

    def _collect_eligible_notes(
        self, statuses: tuple[str, ...], *, exclude_local_only: bool = False
    ) -> list[sqlite3.Row]:
        ph = ", ".join("?" for _ in statuses)
        rows = self.conn.execute(
            f"SELECT * FROM brain_notes WHERE status IN ({ph}) ORDER BY updated_at DESC, id DESC",
            statuses,
        ).fetchall()
        if exclude_local_only:
            return [r for r in rows if not _is_local_only_tags(r["tags_json"])]
        return rows

    def _run_fts_or_fallback(
        self,
        terms: Sequence[str],
        statuses: tuple[str, ...],
        eligible_rows: list[sqlite3.Row],
        *,
        reason: str,
        limit: int,
        exclude_local_only: bool = False,
    ) -> list[dict[str, Any]]:
        if not terms:
            return []
        if self._has_fts5:
            match_expr = _sanitize_fts_terms(terms)
            if not match_expr:
                return []
            ph = ", ".join("?" for _ in statuses)
            privacy_clause = " AND LOWER(n.tags_json) NOT LIKE '%\"local_only\"%'" if exclude_local_only else ""
            rows = self.conn.execute(
                f"SELECT n.*, (-bm25(brain_notes_fts)) AS rank_score "
                f"FROM brain_notes_fts "
                f"JOIN brain_notes n ON n.id = brain_notes_fts.rowid "
                f"WHERE brain_notes_fts MATCH ? AND n.status IN ({ph}){privacy_clause} "
                f"ORDER BY rank_score DESC, n.updated_at DESC, n.id DESC LIMIT ?",
                (match_expr, *statuses, limit),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                if exclude_local_only and _is_local_only_tags(r["tags_json"]):
                    continue
                out.append(_row_to_note(r, score=float(r["rank_score"]), match_reason=reason))
            return out

        scored: list[tuple[float, sqlite3.Row]] = []
        for row in eligible_rows:
            if exclude_local_only and _is_local_only_tags(row["tags_json"]):
                continue
            hay = " ".join(
                (
                    str(row["title"]).lower(),
                    str(row["content"]).lower(),
                    _expand_fts_tag_text(json.loads(row["tags_json"] or "[]")).lower(),
                )
            )
            hits = sum(
                1.0 if re.search(rf"\b{re.escape(t)}\b", hay) else (0.6 if t in hay else 0.0)
                for t in terms
            )
            if hits > 0:
                scored.append((hits, row))
        scored.sort(key=lambda pair: (pair[0], float(pair[1]["updated_at"]), int(pair[1]["id"])), reverse=True)
        return [
            _row_to_note(r, score=sc, match_reason=reason)
            for sc, r in scored[:limit]
        ]

    def recall_notes(
        self,
        query: str,
        *,
        limit: int = 3,
        include_unverified: bool = False,
        exclude_local_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Hybrid note recall: FTS5 BM25 + difflib fuzzy/prefix recovery + 1-hop brain_links."""
        self._ensure_open()
        if limit <= 0 or not isinstance(query, str) or not query.strip():
            return []

        q_tokens = _expand_query_tokens(query)
        if not q_tokens:
            return []

        statuses = ("trusted", "unverified_research") if include_unverified else ("trusted",)
        eligible_rows = self._collect_eligible_notes(statuses, exclude_local_only=exclude_local_only)
        if not eligible_rows:
            return []

        results: dict[int, dict[str, Any]] = {}

        # Tier 1: Direct FTS5 BM25 (or token fallback)
        fts_hits = self._run_fts_or_fallback(
            q_tokens,
            statuses,
            eligible_rows,
            reason="fts",
            limit=limit * 2,
            exclude_local_only=exclude_local_only,
        )
        for item in fts_hits:
            results[item["id"]] = item

        # Tier 2: Stopword-filtered fuzzy & prefix recovery (e.g. 'flaming' -> 'flamingo')
        vocab_set: set[str] = set()
        for row in eligible_rows:
            row_tags = json.loads(row["tags_json"]) if row["tags_json"] else []
            for t in row_tags:
                tl = str(t).lower()
                if tl and tl not in _STOPWORDS:
                    vocab_set.add(tl)
            for w in _TOKEN_RE.findall(f"{row['title']} {row['content']}".lower()):
                if len(w) >= 3 and w not in _STOPWORDS:
                    vocab_set.add(w)
        vocab = sorted(vocab_set)

        fuzzy_terms: list[str] = []
        for tok in q_tokens:
            if len(tok) < 3:
                continue
            for v in vocab:
                if v != tok and v.startswith(tok) and v not in fuzzy_terms:
                    fuzzy_terms.append(v)
            for match in difflib.get_close_matches(tok, vocab, n=3, cutoff=0.72):
                if match != tok and match not in fuzzy_terms:
                    fuzzy_terms.append(match)

        if fuzzy_terms:
            fuzzy_hits = self._run_fts_or_fallback(
                fuzzy_terms,
                statuses,
                eligible_rows,
                reason="fuzzy",
                limit=limit * 2,
                exclude_local_only=exclude_local_only,
            )
            for item in fuzzy_hits:
                if item["id"] not in results:
                    results[item["id"]] = item

        # Tier 3: 1-hop associative expansion via brain_links (stopword-filtered seeds only)
        if len(results) < limit:
            seed_tags: list[str] = []
            for tok in [*q_tokens, *fuzzy_terms]:
                if tok not in _STOPWORDS and tok in vocab_set and tok not in seed_tags:
                    seed_tags.append(tok)
            for item in results.values():
                for t in item["tags"]:
                    tl = t.lower()
                    if tl not in _STOPWORDS and tl not in seed_tags:
                        seed_tags.append(tl)

            linked_weights: dict[str, int] = {}
            for seed in seed_tags:
                linked_weights[seed] = max(linked_weights.get(seed, 0), 1)
                for link in self.query_links(seed):
                    nb = link["tag"].lower()
                    if nb not in _STOPWORDS:
                        linked_weights[nb] = max(linked_weights.get(nb, 0), link["weight"])

            if linked_weights:
                linked_scored: list[tuple[int, float, sqlite3.Row]] = []
                for row in eligible_rows:
                    nid = int(row["id"])
                    if nid in results:
                        continue
                    row_tags = [str(t).lower() for t in json.loads(row["tags_json"] or "[]")]
                    shared_score = sum(linked_weights.get(rt, 0) for rt in row_tags)
                    if shared_score > 0:
                        linked_scored.append((shared_score, float(row["updated_at"]), row))
                linked_scored.sort(key=lambda tup: (tup[0], tup[1], int(tup[2]["id"])), reverse=True)
                for sc, _, row in linked_scored[: max(0, limit - len(results))]:
                    results[int(row["id"])] = _row_to_note(
                        row, score=float(sc), match_reason="linked"
                    )

        reason_rank = {"fts": 3, "fuzzy": 2, "linked": 1}
        ordered = sorted(
            results.values(),
            key=lambda item: (
                reason_rank.get(item.get("match_reason", ""), 0),
                float(item.get("score", 0.0)),
                float(item["updated_at"]),
                int(item["id"]),
            ),
            reverse=True,
        )
        return ordered[:limit]
