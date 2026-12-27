"""skills/second_brain_skill.py - Associative Second-Brain Notes & EvidenceGraph Facts Skill."""

from pathlib import Path
import re
import sys

ROOT_DIR = Path(__file__).parent.parent.resolve()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import needle
from knowledge_core.bridge import get_knowledge_bridge
from knowledge_core.evidence_graph import VALID_PAYLOAD_TYPES


@needle.tool
def save_second_brain_note(content: str, tags: str = "", title: str = "") -> dict:
    """Save a study note, architectural insight, or project note into the associative Second Brain graph.

    Args:
        content: full note content (may include #hashtags)
        tags: optional comma- or space-separated tags
        title: optional short title for the note
    """
    clean_content = (content or "").strip()
    if not clean_content:
        return {
            "ok": False,
            "action": "save_second_brain_note",
            "error": "Note content cannot be empty.",
        }

    tag_list = [t.strip().lstrip("#") for t in re.split(r"[\s,]+", tags or "") if t.strip()]
    bridge = get_knowledge_bridge()
    try:
        saved = bridge.save_note(
            clean_content,
            title=title or "",
            tags=tag_list or None,
            provenance="user_taught",
        )
    except Exception as exc:
        return {
            "ok": False,
            "action": "save_second_brain_note",
            "error": str(exc),
        }

    tags_str = ", ".join(saved.get("tags") or [])
    summary = (
        f"Saved note to Second Brain with tags: {tags_str}."
        if tags_str
        else "Saved note to Second Brain."
    )
    return {
        "ok": True,
        "action": "save_second_brain_note",
        "id": saved["id"],
        "tags": saved["tags"],
        "title": saved["title"],
        "summary": summary,
    }


@needle.tool
def recall_second_brain(query: str) -> dict:
    """Search trusted Second Brain notes and verified technical facts (strictly excludes unverified research).

    Args:
        query: search keywords, topic, or question
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return {
            "ok": False,
            "action": "recall_second_brain",
            "error": "Query cannot be empty.",
        }

    bridge = get_knowledge_bridge()
    notes = bridge.recall_notes(clean_q, limit=3, include_unverified=False)
    facts = bridge.query_verified_facts(clean_q, limit=3, include_unverified=False)
    snippets = bridge.recall_trusted_context(clean_q, limit=3)

    if not snippets:
        return {
            "ok": True,
            "action": "recall_second_brain",
            "recalled": False,
            "notes": [],
            "facts": [],
            "summary": "No trusted Second Brain notes or verified facts matched that query.",
        }

    return {
        "ok": True,
        "action": "recall_second_brain",
        "recalled": True,
        "notes": notes,
        "facts": facts,
        "summary": f"From your trusted Second Brain: {'; '.join(snippets)}",
    }


@needle.tool
def save_verified_fact(topic: str, slot_type: str = "explanation", content: str = "", formula: str = "") -> dict:
    """Store a verified technical formula, rule, explanation, or evidence slot on a knowledge topic node.

    Args:
        topic: canonical topic name (e.g. 'ohms_law', 'wal_mode')
        slot_type: one of explanation, formula, rule, or evidence
        content: concise factual description
        formula: optional symbolic formula expression
    """
    clean_topic = (topic or "").strip()
    clean_formula = (formula or "").strip()
    clean_content = (content or clean_formula).strip()
    norm_slot = (slot_type or "").strip().lower()
    if norm_slot not in VALID_PAYLOAD_TYPES:
        norm_slot = "formula" if clean_formula else "explanation"

    if not clean_topic or not clean_content:
        return {
            "ok": False,
            "action": "save_verified_fact",
            "error": "Both topic and content are required.",
        }

    bridge = get_knowledge_bridge()
    try:
        fact_id = bridge.save_verified_fact(
            clean_topic,
            norm_slot,
            clean_content,
            formula=clean_formula or None,
            provenance="user_taught",
        )
    except Exception as exc:
        return {
            "ok": False,
            "action": "save_verified_fact",
            "error": str(exc),
        }

    return {
        "ok": True,
        "action": "save_verified_fact",
        "id": fact_id,
        "topic": clean_topic,
        "slot_type": norm_slot,
        "summary": f"Saved verified {norm_slot} for {clean_topic}.",
    }
