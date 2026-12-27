"""scripts/import_second_brain.py - Idempotent read-only NodeGraph -> KnowledgeBridge importer."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Iterable, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from knowledge_core.bridge import DEFAULT_KNOWLEDGE_DB_PATH, KnowledgeBridge
from knowledge_core.second_brain import extract_tags_and_clean_content
from security_core.redactor import looks_secret, redact

DEFAULT_SOURCE_DB: Optional[Path] = (
    Path(os.environ["SECOND_BRAIN_SOURCE_PATH"]) if os.environ.get("SECOND_BRAIN_SOURCE_PATH") else None
)
LEGACY_SKIP_TABLES = ("raw_events", "entities", "claims", "evidence_links", "lexicon", "experiment_ledger")


def _parse_csv_set(raw: Optional[str | Iterable[str]]) -> set[str]:
    if not raw:
        return set()
    if isinstance(raw, str):
        return {item.strip().lower() for item in raw.split(",") if item.strip()}
    return {str(item).strip().lower() for item in raw if str(item).strip()}


def _backup_target_db(target_path: Path) -> Optional[Path]:
    if not target_path.exists():
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = target_path.with_name(f"{target_path.name}.bak.{ts}")
    src_conn = sqlite3.connect(str(target_path), timeout=10.0)
    dst_conn = sqlite3.connect(str(backup_path), timeout=10.0)
    try:
        src_conn.backup(dst_conn)
        check = dst_conn.execute("PRAGMA quick_check").fetchone()
        if not check or check[0] != "ok":
            raise RuntimeError(f"Backup verification failed: {check}")
    finally:
        dst_conn.close()
        src_conn.close()
    return backup_path


def _load_existing_state(target_path: Path) -> tuple[set[tuple[str, str]], set[tuple[str, str, str]], dict[tuple[str, str], int]]:
    note_keys: set[tuple[str, str]] = set()
    payload_keys: set[tuple[str, str, str]] = set()
    link_weights: dict[tuple[str, str], int] = {}

    if not target_path.exists():
        return note_keys, payload_keys, link_weights

    conn = sqlite3.connect(f"file:{target_path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "brain_notes" in tables:
            for r in conn.execute("SELECT title, content FROM brain_notes WHERE status='trusted'").fetchall():
                note_keys.add(((r["title"] or "").strip().lower(), (r["content"] or "").strip()))
        if "node_payloads" in tables:
            for r in conn.execute("SELECT node_key, payload_type, content FROM node_payloads WHERE status='trusted'").fetchall():
                payload_keys.add(((r["node_key"] or "").strip().lower(), str(r["payload_type"]), (r["content"] or "").strip()))
        if "brain_links" in tables:
            for r in conn.execute("SELECT source_tag, target_tag, weight FROM brain_links").fetchall():
                pair = tuple(sorted(((r["source_tag"] or "").strip().lower(), (r["target_tag"] or "").strip().lower())))
                link_weights[pair] = max(link_weights.get(pair, 0), int(r["weight"] or 1))
    finally:
        conn.close()
    return note_keys, payload_keys, link_weights


def import_second_brain(
    source_path: str | Path,
    target_path: str | Path = DEFAULT_KNOWLEDGE_DB_PATH,
    *,
    dry_run: bool = False,
    local_only_kinds: Optional[str | Iterable[str]] = None,
    local_only_nodes: Optional[str | Iterable[str]] = None,
) -> dict[str, Any]:
    """Import active topic_nodes, node_entries, and topic_links from source_path into target_path."""
    src = Path(source_path)
    tgt = Path(target_path)
    if not src.exists():
        raise FileNotFoundError(f"Source Second-Brain DB not found: {src}")

    lo_kinds = _parse_csv_set(local_only_kinds)
    lo_nodes = _parse_csv_set(local_only_nodes)

    # Read strictly in SQLite read-only mode so source is never modified
    src_conn = sqlite3.connect(f"file:{src.resolve()}?mode=ro", uri=True)
    src_conn.row_factory = sqlite3.Row
    try:
        topic_nodes = [
            dict(r)
            for r in src_conn.execute(
                "SELECT node_id, name, kind, summary FROM topic_nodes WHERE status='active' ORDER BY node_id ASC"
            ).fetchall()
        ]
        node_entries = [
            dict(r)
            for r in src_conn.execute(
                "SELECT entry_id, node_name, title, content, entry_type, source "
                "FROM node_entries WHERE status='active' ORDER BY entry_id ASC"
            ).fetchall()
        ]
        topic_links = [
            dict(r)
            for r in src_conn.execute(
                "SELECT link_id, src_node, dst_node, kind, weight "
                "FROM topic_links WHERE status='active' ORDER BY link_id ASC"
            ).fetchall()
        ]
        skipped_legacy_counts: dict[str, int] = {}
        existing_tables = {r[0] for r in src_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        for tbl in LEGACY_SKIP_TABLES:
            if tbl in existing_tables:
                skipped_legacy_counts[tbl] = int(src_conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
    finally:
        src_conn.close()

    node_kind_map: dict[str, str] = {}
    neighbors_map: dict[str, list[str]] = {}
    for n in topic_nodes:
        node_kind_map[n["name"].strip().lower()] = str(n.get("kind") or "concept").strip().lower()
    for lnk in topic_links:
        a = str(lnk["src_node"]).strip().lower()
        b = str(lnk["dst_node"]).strip().lower()
        if a and b:
            neighbors_map.setdefault(a, [])
            if b not in neighbors_map[a]:
                neighbors_map[a].append(b)
            neighbors_map.setdefault(b, [])
            if a not in neighbors_map[b]:
                neighbors_map[b].append(a)

    existing_notes, existing_payloads, existing_links = _load_existing_state(tgt)

    flagged_secrets: list[dict[str, Any]] = []
    sample_titles: list[str] = []

    planned_node_payloads = 0
    planned_node_notes = 0
    planned_entry_notes = 0
    planned_fact_payloads = 0
    planned_links = 0

    backup_path: Optional[Path] = None
    bridge: Optional[KnowledgeBridge] = None

    if not dry_run:
        backup_path = _backup_target_db(tgt)
        bridge = KnowledgeBridge(db_path=tgt)

    try:
        # 1. Active topic_nodes -> EvidenceGraph(explanation) + SecondBrainGraph(summary note)
        for node in topic_nodes:
            name = str(node["name"]).strip()
            name_l = name.lower()
            kind = str(node.get("kind") or "concept").strip().lower()
            raw_summary = str(node.get("summary") or "").strip()
            if not raw_summary:
                continue

            is_secret = looks_secret(name) or looks_secret(raw_summary)
            if is_secret:
                flagged_secrets.append({"source": "topic_nodes", "id": node["node_id"], "title": name})
            safe_summary = redact(raw_summary) if is_secret else raw_summary
            is_local_only = is_secret or (kind in lo_kinds) or (name_l in lo_nodes)

            note_title = f"{name} ({kind})"
            note_tags = [name_l, kind, *neighbors_map.get(name_l, ())]
            if is_local_only:
                note_tags.append("local_only")
            cleaned_sum, _ = extract_tags_and_clean_content(safe_summary, note_tags)

            # Mirror non-secret explanation into EvidenceGraph
            if not is_secret and (name_l, "explanation", safe_summary) not in existing_payloads:
                planned_node_payloads += 1
                existing_payloads.add((name_l, "explanation", safe_summary))
                if bridge is not None:
                    bridge.save_verified_fact(
                        name,
                        "explanation",
                        safe_summary,
                        provenance="user_taught",
                        force=False,
                    )

            if (note_title.lower(), cleaned_sum) not in existing_notes:
                planned_node_notes += 1
                existing_notes.add((note_title.lower(), cleaned_sum))
                if len(sample_titles) < 10:
                    sample_titles.append(note_title)
                if bridge is not None:
                    bridge.save_note(
                        safe_summary,
                        title=note_title,
                        tags=note_tags,
                        provenance="user_taught",
                    )

        # 2. Active node_entries -> SecondBrainGraph notes + mirror 'fact' into EvidenceGraph(evidence)
        for entry in node_entries:
            node_name = str(entry["node_name"]).strip()
            node_l = node_name.lower()
            entry_type = str(entry.get("entry_type") or "note").strip().lower()
            node_kind = node_kind_map.get(node_l, "concept")
            raw_title = str(entry.get("title") or "").strip() or f"{node_name} {entry_type}"
            raw_content = str(entry.get("content") or "").strip()
            if not raw_content:
                continue

            is_secret = looks_secret(raw_title) or looks_secret(raw_content)
            if is_secret:
                flagged_secrets.append({
                    "source": "node_entries",
                    "id": entry["entry_id"],
                    "title": f"{node_name} | [flagged_title]" if looks_secret(raw_title) else f"{node_name} | {raw_title}",
                })
            safe_title = redact(raw_title) if is_secret else raw_title
            safe_content = redact(raw_content) if is_secret else raw_content
            is_local_only = is_secret or (node_kind in lo_kinds) or (node_l in lo_nodes)

            entry_tags = [node_l, entry_type, node_kind, *neighbors_map.get(node_l, ())]
            if is_local_only:
                entry_tags.append("local_only")
            cleaned_content, _ = extract_tags_and_clean_content(safe_content, entry_tags)

            if (safe_title.lower(), cleaned_content) not in existing_notes:
                planned_entry_notes += 1
                existing_notes.add((safe_title.lower(), cleaned_content))
                if len(sample_titles) < 10:
                    sample_titles.append(safe_title)
                if bridge is not None:
                    bridge.save_note(
                        safe_content,
                        title=safe_title,
                        tags=entry_tags,
                        provenance="user_taught",
                    )

            if entry_type == "fact" and not is_secret:
                if (node_l, "evidence", safe_content) not in existing_payloads:
                    planned_fact_payloads += 1
                    existing_payloads.add((node_l, "evidence", safe_content))
                    if bridge is not None:
                        bridge.evidence.upsert_payload(
                            node_name,
                            "evidence",
                            safe_content,
                            source_url=f"my_memory://node_entries/{entry['entry_id']}",
                            provenance="user_taught",
                        )

        # 3. Active topic_links -> materialize into brain_links cleanly
        now = time.time()
        for lnk in topic_links:
            src_t = str(lnk["src_node"]).strip().lower()
            dst_t = str(lnk["dst_node"]).strip().lower()
            if not src_t or not dst_t or src_t == dst_t:
                continue
            pair = tuple(sorted((src_t, dst_t)))
            target_w = max(1, int(round(float(lnk.get("weight") or 1.0))))
            curr_w = existing_links.get(pair, 0)
            if curr_w < target_w:
                planned_links += 1
                existing_links[pair] = target_w
                if bridge is not None:
                    assert bridge.brain.conn is not None
                    bridge.brain.conn.execute(
                        "INSERT INTO brain_links (source_tag, target_tag, weight, updated_at) "
                        "VALUES (?, ?, ?, ?) "
                        "ON CONFLICT(source_tag, target_tag) DO UPDATE SET "
                        "weight = MAX(brain_links.weight, excluded.weight), updated_at = excluded.updated_at",
                        (pair[0], pair[1], target_w, now),
                    )

        if bridge is not None and bridge._conn is not None:
            bridge._conn.commit()
            chk = bridge._conn.execute("PRAGMA quick_check").fetchone()
            if not chk or chk[0] != "ok":
                raise RuntimeError(f"Post-import quick_check failed: {chk}")
    finally:
        if bridge is not None:
            bridge.close()

    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "source": str(src),
        "target": str(tgt),
        "backup_path": str(backup_path) if backup_path else None,
        "active_source_counts": {
            "topic_nodes": len(topic_nodes),
            "node_entries": len(node_entries),
            "topic_links": len(topic_links),
        },
        "skipped_legacy_tables": skipped_legacy_counts,
        "pending_or_applied": {
            "topic_node_payloads": planned_node_payloads,
            "topic_node_notes": planned_node_notes,
            "node_entry_notes": planned_entry_notes,
            "fact_evidence_payloads": planned_fact_payloads,
            "topic_links": planned_links,
        },
        "flagged_secrets_count": len(flagged_secrets),
        "flagged_secrets": flagged_secrets,
        "sample_titles": sample_titles,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Import active Second-Brain tables from a compatible SQLite DB into knowledge_graph.db")
    parser.add_argument(
        "--source",
        default=str(DEFAULT_SOURCE_DB) if DEFAULT_SOURCE_DB else None,
        required=(DEFAULT_SOURCE_DB is None),
        help="Path to source SQLite DB (opened read-only; or set SECOND_BRAIN_SOURCE_PATH)",
    )
    parser.add_argument("--target", default=str(DEFAULT_KNOWLEDGE_DB_PATH), help="Path to target knowledge_graph.db")
    parser.add_argument("--dry-run", action="store_true", help="Inspect and report planned counts without modifying target DB")
    parser.add_argument("--local-only-kinds", default="", help="Comma-separated topic_nodes.kind values to tag local_only")
    parser.add_argument("--local-only-nodes", default="", help="Comma-separated topic_nodes.name values to tag local_only")
    args = parser.parse_args(argv)

    res = import_second_brain(
        source_path=args.source,
        target_path=args.target,
        dry_run=args.dry_run,
        local_only_kinds=args.local_only_kinds,
        local_only_nodes=args.local_only_nodes,
    )
    mode_tag = "DRY-RUN" if res["dry_run"] else "IMPORT COMPLETE"
    print(f"\n[{mode_tag}] Source: {res['source']} -> Target: {res['target']}")
    if res["backup_path"]:
        print(f"  Backup created & verified: {res['backup_path']}")
    print(f"  Active source rows : {res['active_source_counts']}")
    print(f"  Pending/applied    : {res['pending_or_applied']}")
    print(f"  Skipped legacy     : {res['skipped_legacy_tables']}")
    print(f"  Secret-flagged rows: {res['flagged_secrets_count']}")
    for f_item in res["flagged_secrets"]:
        print(f"    - Flagged [{f_item['source']} #{f_item['id']}]: {f_item['title']}")
    if res["sample_titles"]:
        print(f"  Sample titles      : {res['sample_titles'][:8]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
