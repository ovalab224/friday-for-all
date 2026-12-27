"""Thread-safe facade managing companion knowledge_graph.db and pure-stdlib verifiers."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import threading
from typing import Any, Sequence

from . import db
from .code_firewall import CodeFirewall
from .code_graph import CodeGraph
from .curiosity_queue import CuriosityQueue
from .evidence_graph import EvidenceGraph
from .experiment_manager import ExperimentManager
from .math_verifier import LinearSystemResult, MathCheckResult, MathQueryResult, MathResult, MathVerifier
from .rlm_slicer import RLMSlicer
from .sandbox_repl import SandboxREPL, SandboxResult
from .second_brain import SecondBrainGraph

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_KNOWLEDGE_DB_PATH = ROOT_DIR / "model" / "memory" / "knowledge_graph.db"

_BRIDGE_LOCK = threading.Lock()
_GLOBAL_BRIDGE: "KnowledgeBridge | None" = None


class KnowledgeBridge:
    """Thread-safe lazy singleton facade for SecondBrain, EvidenceGraph, CodeGraph, MathVerifier, and SandboxREPL."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path: str | Path = (
            ":memory:"
            if str(db_path) == ":memory:"
            else (Path(db_path) if db_path is not None else DEFAULT_KNOWLEDGE_DB_PATH)
        )
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._brain: SecondBrainGraph | None = None
        self._evidence: EvidenceGraph | None = None
        self._code_graph: CodeGraph | None = None
        self._curiosity: CuriosityQueue | None = None
        self._experiments: ExperimentManager | None = None
        self._math = MathVerifier()
        self._firewall = CodeFirewall()
        self._sandbox = SandboxREPL(firewall=self._firewall)
        self._rlm = RLMSlicer()

    def _ensure_graphs(self) -> None:
        if self._conn is None:
            self._conn = db.connect(self.db_path)
            self._brain = SecondBrainGraph(self.db_path, conn=self._conn)
            self._evidence = EvidenceGraph(self.db_path, conn=self._conn)
            self._code_graph = CodeGraph(self.db_path, conn=self._conn)
            self._curiosity = CuriosityQueue(
                self.db_path, conn=self._conn, evidence=self._evidence, brain=self._brain, lock=self._lock
            )
            self._experiments = ExperimentManager(self.db_path, conn=self._conn, lock=self._lock)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    try:
                        self._conn.commit()
                    except Exception:
                        pass
                    self._conn.close()
                finally:
                    self._conn = None
                    self._brain = None
                    self._evidence = None
                    self._code_graph = None
                    self._curiosity = None
                    self._experiments = None

    @property
    def brain(self) -> SecondBrainGraph:
        with self._lock:
            self._ensure_graphs()
            assert self._brain is not None
            return self._brain

    @property
    def evidence(self) -> EvidenceGraph:
        with self._lock:
            self._ensure_graphs()
            assert self._evidence is not None
            return self._evidence

    @property
    def code_graph(self) -> CodeGraph:
        with self._lock:
            self._ensure_graphs()
            assert self._code_graph is not None
            return self._code_graph

    @property
    def curiosity(self) -> CuriosityQueue:
        with self._lock:
            self._ensure_graphs()
            assert self._curiosity is not None
            return self._curiosity

    @property
    def experiments(self) -> ExperimentManager:
        with self._lock:
            self._ensure_graphs()
            assert self._experiments is not None
            return self._experiments

    @property
    def rlm_slicer(self) -> RLMSlicer:
        return self._rlm

    def slice_document(
        self,
        text: str,
        question: str = "",
        *,
        llm_fn: Any = None,
        redact_fn: Any = None,
    ) -> dict[str, Any]:
        return RLMSlicer(redact_fn=redact_fn).summarize(text, question=question, llm_fn=llm_fn)

    @property
    def math_verifier(self) -> MathVerifier:
        return self._math

    def evaluate_math(self, expression: str) -> MathResult:
        return self._math.evaluate_expression(expression)

    def solve_linear_system(self, equations: list[str]) -> LinearSystemResult:
        return self._math.solve_linear_system(equations)

    def solve_math_query(self, text: str) -> MathQueryResult:
        return self._math.solve_math_query(text)

    def verify_reply_math(self, text: str) -> MathCheckResult:
        return self._math.verify_reasoning_text(text)

    def save_note(
        self,
        content: str,
        *,
        title: str = "",
        tags: Sequence[str] | None = None,
        provenance: str = "user_taught",
    ) -> dict[str, Any]:
        with self._lock:
            self._ensure_graphs()
            assert self._brain is not None
            return self._brain.add_note(
                content, title=title, tags=tags, provenance=provenance
            )

    def recall_notes(
        self,
        query: str,
        *,
        limit: int = 3,
        include_unverified: bool = False,
        exclude_local_only: bool = False,
    ) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_graphs()
            assert self._brain is not None
            return self._brain.recall_notes(
                query,
                limit=limit,
                include_unverified=include_unverified,
                exclude_local_only=exclude_local_only,
            )

    def save_verified_fact(
        self,
        topic: str,
        slot_type: str,
        content: str,
        *,
        formula: str | None = None,
        provenance: str = "user_taught",
        force: bool = False,
    ) -> int:
        with self._lock:
            self._ensure_graphs()
            assert self._evidence is not None
            return self._evidence.upsert_payload(
                topic,
                slot_type,
                content,
                formula=formula,
                provenance=provenance,
                force=force,
            )

    def query_verified_facts(
        self,
        query: str,
        *,
        limit: int = 3,
        include_unverified: bool = False,
    ) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_graphs()
            assert self._evidence is not None
            exact = self._evidence.query_node(
                query, include_unverified=include_unverified
            )
            searched = self._evidence.search_payloads(
                query, limit=limit, include_unverified=include_unverified
            )
            seen_ids = {item["id"] for item in exact}
            merged = list(exact)
            for item in searched:
                if item["id"] not in seen_ids:
                    merged.append(item)
                    seen_ids.add(item["id"])
            return merged[:limit]

    def _local_only_node_keys(self) -> set[str]:
        """Collect lowercase tags/title prefixes belonging to trusted 'local_only' notes."""
        if self._conn is None:
            return set()
        rows = self._conn.execute(
            "SELECT title, tags_json FROM brain_notes "
            "WHERE status = 'trusted' AND LOWER(tags_json) LIKE '%\"local_only\"%'"
        ).fetchall()
        keys: set[str] = set()
        for r in rows:
            title_s = str(r["title"] or "").strip().lower()
            if title_s:
                keys.add(title_s.split(" (", 1)[0].strip())
            try:
                import json as _json
                for t in _json.loads(r["tags_json"] or "[]"):
                    tl = str(t).strip().lower()
                    if tl and tl != "local_only":
                        keys.add(tl)
            except Exception:
                pass
        return keys

    def recall_trusted_context(
        self,
        query: str,
        *,
        limit: int = 3,
        exclude_local_only: bool = False,
    ) -> list[str]:
        """Return up to `limit` concise trusted snippets (never unverified_research; skips local_only when requested)."""
        if limit <= 0 or not isinstance(query, str) or not query.strip():
            return []
        snippets: list[str] = []
        seen: set[str] = set()
        notes = self.recall_notes(
            query,
            limit=limit,
            include_unverified=False,
            exclude_local_only=exclude_local_only,
        )
        for note in notes:
            title = f"[{note['title']}] " if note.get("title") else ""
            text = f"{title}{note['content']}".strip()
            if text and text not in seen:
                seen.add(text)
                snippets.append(text)
        local_keys = self._local_only_node_keys() if exclude_local_only else set()
        facts = self.query_verified_facts(query, limit=limit, include_unverified=False)
        for fact in facts:
            if exclude_local_only and str(fact.get("node_key", "")).strip().lower() in local_keys:
                continue
            formula = f" (formula: {fact['formula']})" if fact.get("formula") else ""
            text = f"{fact['node_key']} [{fact['payload_type']}]: {fact['content']}{formula}".strip()
            if text and text not in seen:
                seen.add(text)
                snippets.append(text)
        return snippets[:limit]

    def recall_context_snippets(
        self,
        query: str,
        *,
        limit: int = 3,
        exclude_local_only: bool = False,
    ) -> list[str]:
        """Alias for recall_trusted_context() preserving cloud-privacy exclusion support."""
        return self.recall_trusted_context(
            query,
            limit=limit,
            exclude_local_only=exclude_local_only,
        )

    def index_codebase(self, path: str | Path, *, pattern: str = "*.py") -> dict[str, int]:
        target = Path(path)
        with self._lock:
            self._ensure_graphs()
            assert self._code_graph is not None
            if target.is_file():
                edges = self._code_graph.index_file(target, root=target.parent)
                return {target.name: edges}
            return self._code_graph.index_directory(target, pattern=pattern)

    def query_code_symbol(self, symbol: str) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_graphs()
            assert self._code_graph is not None
            return self._code_graph.query_symbol(symbol)

    def format_code_symbol(self, symbol: str) -> str:
        with self._lock:
            self._ensure_graphs()
            assert self._code_graph is not None
            return self._code_graph.format_symbol_for_prompt(symbol)

    def run_restricted_python(self, code: str, *, test_code: str = "") -> SandboxResult:
        return self._sandbox.run(code, test_code=test_code)


def get_knowledge_bridge(
    db_path: str | Path | None = None,
    *,
    reset: bool = False,
) -> KnowledgeBridge:
    """Return the shared singleton KnowledgeBridge (or re-bind when db_path/reset supplied)."""
    global _GLOBAL_BRIDGE
    with _BRIDGE_LOCK:
        if reset or _GLOBAL_BRIDGE is None or (
            db_path is not None and str(_GLOBAL_BRIDGE.db_path) != str(Path(db_path) if str(db_path) != ":memory:" else ":memory:")
        ):
            if _GLOBAL_BRIDGE is not None:
                _GLOBAL_BRIDGE.close()
            _GLOBAL_BRIDGE = KnowledgeBridge(db_path=db_path)
        return _GLOBAL_BRIDGE
