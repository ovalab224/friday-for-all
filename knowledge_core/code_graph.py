"""Phase 6B.2 Layer 3: AST-indexed SQLite code knowledge graph for grounded API retrieval."""

from __future__ import annotations

import ast
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import db as schema

SKIP_DIRS = frozenset({".venv", "venv", ".git", "__pycache__", "node_modules", "model"})

_CODE_GRAPH_SCHEMA = """
CREATE TABLE IF NOT EXISTS code_graph_edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file TEXT NOT NULL,
    symbol TEXT NOT NULL,
    relation TEXT NOT NULL,
    target TEXT NOT NULL,
    detail_json TEXT NOT NULL DEFAULT '{}',
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_code_graph_file
    ON code_graph_edges(source_file);

CREATE INDEX IF NOT EXISTS idx_code_graph_symbol
    ON code_graph_edges(symbol, relation);

CREATE INDEX IF NOT EXISTS idx_code_graph_target
    ON code_graph_edges(target, relation);
"""


def _normalize_path(path: str | Path, root: str | Path | None = None) -> str:
    p = Path(path)
    if root is not None:
        try:
            return p.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _format_args(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[tuple[str, dict[str, Any]]]:
    args = fn_node.args
    positional = [*args.posonlyargs, *args.args]
    num_pos = len(positional)
    num_defaults = len(args.defaults)
    items: list[tuple[str, dict[str, Any]]] = []

    for idx, arg in enumerate(positional):
        ann = ast.unparse(arg.annotation) if arg.annotation is not None else None
        has_default = idx >= (num_pos - num_defaults)
        target = f"{arg.arg}:{ann}" if ann else arg.arg
        items.append((target, {"name": arg.arg, "annotation": ann, "has_default": has_default, "kind": "pos"}))

    if args.vararg is not None:
        ann = ast.unparse(args.vararg.annotation) if args.vararg.annotation is not None else None
        target = f"*{args.vararg.arg}:{ann}" if ann else f"*{args.vararg.arg}"
        items.append((target, {"name": f"*{args.vararg.arg}", "annotation": ann, "has_default": False, "kind": "vararg"}))

    for arg, dflt in zip(args.kwonlyargs, args.kw_defaults):
        ann = ast.unparse(arg.annotation) if arg.annotation is not None else None
        target = f"{arg.arg}:{ann}" if ann else arg.arg
        items.append((target, {"name": arg.arg, "annotation": ann, "has_default": dflt is not None, "kind": "kwonly"}))

    if args.kwarg is not None:
        ann = ast.unparse(args.kwarg.annotation) if args.kwarg.annotation is not None else None
        target = f"**{args.kwarg.arg}:{ann}" if ann else f"**{args.kwarg.arg}"
        items.append((target, {"name": f"**{args.kwarg.arg}", "annotation": ann, "has_default": False, "kind": "kwarg"}))

    return items


class CodeGraph:
    """AST indexer storing symbol definitions, signatures, inheritance, and docstrings in SQLite."""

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
        self.conn.executescript(_CODE_GRAPH_SCHEMA)

    def _ensure_open(self) -> None:
        if self._closed:
            raise sqlite3.ProgrammingError("Cannot operate on a closed CodeGraph")

    def close(self) -> None:
        if not self._closed:
            try:
                if self._owns_conn:
                    self.conn.close()
            finally:
                self._closed = True

    def __enter__(self) -> "CodeGraph":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[None]:
        self._ensure_open()
        if self.conn.in_transaction:
            self._sp_counter += 1
            sp_name = f"p6b_cg_sp_{self._sp_counter}"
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

    def _extract_fn_edges(
        self,
        edges: list[tuple[str, str, str, str, str, float]],
        *,
        source_file: str,
        fn_symbol: str,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        now: float,
    ) -> None:
        for idx, (arg_target, meta) in enumerate(_format_args(fn_node)):
            meta_with_pos = {**meta, "position": idx}
            edges.append(
                (source_file, fn_symbol, "takes", arg_target, json.dumps(meta_with_pos), now)
            )
        if fn_node.returns is not None:
            ret_str = ast.unparse(fn_node.returns)
            edges.append((source_file, fn_symbol, "returns", ret_str, "{}", now))

    def index_file(self, path: str | Path, *, root: str | Path | None = None) -> int:
        """Parse a Python source file and replace its typed AST edges atomically."""
        file_path = Path(path)
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
        norm_file = _normalize_path(file_path, root=root)
        module_symbol = norm_file[:-3].replace("/", ".") if norm_file.endswith(".py") else norm_file
        now = time.time()

        edges: list[tuple[str, str, str, str, str, float]] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node) or ""
                detail = {"kind": "function", "line": node.lineno, "docstring": doc.splitlines()[0] if doc else ""}
                edges.append((norm_file, module_symbol, "defines", node.name, json.dumps(detail), now))
                self._extract_fn_edges(
                    edges,
                    source_file=norm_file,
                    fn_symbol=node.name,
                    fn_node=node,
                    now=now,
                )
            elif isinstance(node, ast.ClassDef):
                doc = ast.get_docstring(node) or ""
                detail = {"kind": "class", "line": node.lineno, "docstring": doc.splitlines()[0] if doc else ""}
                edges.append((norm_file, module_symbol, "defines", node.name, json.dumps(detail), now))
                for base in node.bases:
                    edges.append((norm_file, node.name, "inherits", ast.unparse(base), "{}", now))
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        qual_method = f"{node.name}.{item.name}"
                        m_doc = ast.get_docstring(item) or ""
                        m_detail = {
                            "kind": "method",
                            "method": item.name,
                            "line": item.lineno,
                            "docstring": m_doc.splitlines()[0] if m_doc else "",
                        }
                        edges.append(
                            (norm_file, node.name, "has-method", qual_method, json.dumps(m_detail), now)
                        )
                        self._extract_fn_edges(
                            edges,
                            source_file=norm_file,
                            fn_symbol=qual_method,
                            fn_node=item,
                            now=now,
                        )

        with self._tx():
            self.conn.execute(
                "DELETE FROM code_graph_edges WHERE source_file = ?",
                (norm_file,),
            )
            if edges:
                self.conn.executemany(
                    "INSERT INTO code_graph_edges "
                    "(source_file, symbol, relation, target, detail_json, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    edges,
                )
        return len(edges)

    def index_directory(self, dir_path: str | Path, *, pattern: str = "*.py") -> dict[str, int]:
        """Recursively index Python modules in dir_path (excluding SKIP_DIRS)."""
        base = Path(dir_path)
        counts: dict[str, int] = {}
        for py_file in sorted(base.rglob(pattern)):
            try:
                rel_parts = py_file.relative_to(base).parts[:-1]
            except ValueError:
                rel_parts = py_file.parts[:-1]
            if any(part in SKIP_DIRS for part in rel_parts):
                continue
            norm = _normalize_path(py_file, root=base)
            counts[norm] = self.index_file(py_file, root=base)
        return counts

    def query_symbol(self, symbol: str) -> list[dict[str, Any]]:
        """Retrieve exact signatures, args, return types, methods, bases, and docstrings for symbol."""
        self._ensure_open()
        clean = symbol.strip()
        if not clean:
            return []

        def_rows = self.conn.execute(
            "SELECT source_file, symbol, relation, target, detail_json "
            "FROM code_graph_edges "
            "WHERE relation IN ('defines', 'has-method') "
            "AND (target = ? OR target LIKE ?)",
            (clean, f"%.{clean}"),
        ).fetchall()

        results: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        for row in def_rows:
            src_file = str(row["source_file"])
            sym_name = str(row["target"])
            if (src_file, sym_name) in seen_keys:
                continue
            seen_keys.add((src_file, sym_name))

            detail = json.loads(row["detail_json"]) if row["detail_json"] else {}
            kind = str(detail.get("kind", "symbol"))
            out_rows = self.conn.execute(
                "SELECT relation, target, detail_json FROM code_graph_edges "
                "WHERE source_file = ? AND symbol = ? ORDER BY id ASC",
                (src_file, sym_name),
            ).fetchall()

            args: list[str] = []
            returns: str | None = None
            bases: list[str] = []
            methods: list[str] = []
            edges_list: list[dict[str, Any]] = [
                {
                    "symbol": str(row["symbol"]),
                    "relation": str(row["relation"]),
                    "target": sym_name,
                    "detail": detail,
                }
            ]
            for out in out_rows:
                rel = str(out["relation"])
                tgt = str(out["target"])
                out_detail = json.loads(out["detail_json"]) if out["detail_json"] else {}
                edges_list.append(
                    {"symbol": sym_name, "relation": rel, "target": tgt, "detail": out_detail}
                )
                if rel == "takes":
                    args.append(tgt)
                elif rel == "returns":
                    returns = tgt
                elif rel == "inherits":
                    bases.append(tgt)
                elif rel == "has-method":
                    methods.append(tgt)

            if kind in ("function", "method"):
                ret_suffix = f" -> {returns}" if returns else ""
                signature = f"def {sym_name}({', '.join(args)}){ret_suffix}"
            else:
                base_suffix = f"({', '.join(bases)})" if bases else ""
                signature = f"class {sym_name}{base_suffix}"

            results.append(
                {
                    "symbol": sym_name,
                    "source_file": src_file,
                    "kind": kind,
                    "line": detail.get("line"),
                    "docstring": detail.get("docstring", ""),
                    "args": args,
                    "returns": returns,
                    "bases": bases,
                    "methods": methods,
                    "signature": signature,
                    "edges": edges_list,
                }
            )
        return results

    def format_symbol_for_prompt(self, symbol: str) -> str:
        """Render matching symbol API signatures concisely for prompt injection."""
        entries = self.query_symbol(symbol)
        lines: list[str] = []
        for entry in entries:
            doc = f" — {entry['docstring']}" if entry["docstring"] else ""
            lines.append(f"[{entry['source_file']}] {entry['signature']}{doc}")
        return "\n".join(lines)
