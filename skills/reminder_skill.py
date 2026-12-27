"""skills/reminder_skill.py - Needle Skill for Reminders and Personal Memory.

Decorated with @needle.tool for autonomous discovery by Needle agent.
"""

from pathlib import Path
import re
import sys

# Ensure project root is available for imports
ROOT_DIR = Path(__file__).parent.parent.resolve()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import needle
from date_parser import (
    LONG_REMINDER_THRESHOLD_SECONDS,
    extract_reminder_details,
    format_event_schedule,
    parse_smart_datetime,
    parse_time_expression,
)
from memory_manager import get_memory_manager, is_valid_extracted_fact


@needle.tool
def set_reminder(task: str = "", time: str = "", time_expression: str = "", query: str = "", **kwargs) -> dict:
    """Set a reminder or alert for a task at a specified time or relative delay.

    Args:
        task: what to be reminded of
        time: when to trigger the reminder (e.g. in 30 seconds, tomorrow at 9am)
    """
    time_val = (time or time_expression or kwargs.get("time_expression") or kwargs.get("time") or "").strip()
    query_val = (query or kwargs.get("query") or "").strip()
    combined = f"{query_val} {task} {time_val}".strip()
    clean_task = task.strip()

    # If task or time is missing, or task contains time expressions, extract deterministically
    if not (clean_task and time_val) or parse_time_expression(clean_task) is not None:
        extracted = extract_reminder_details(combined)
        if extracted:
            clean_task, target_dt, friendly_time = extracted
        else:
            parsed = parse_time_expression(time_val or combined)
            if not parsed:
                return {
                    "error": "Could not understand when to set the reminder. Please specify a time like 'in 15 minutes' or 'tomorrow at 9 am'.",
                    "ok": False,
                }
            target_dt, friendly_time = parsed
            clean_task = clean_task or query_val or "your reminder"
    else:
        parsed = parse_time_expression(time_val)
        if not parsed:
            extracted = extract_reminder_details(combined)
            if extracted:
                clean_task, target_dt, friendly_time = extracted
            else:
                return {
                    "error": f"Could not understand the time expression: '{time_val}'.",
                    "ok": False,
                }
        else:
            target_dt, friendly_time = parsed

    parsed_meta = parse_smart_datetime(time_val or combined) if not (clean_task and time_val) else parse_smart_datetime(time_val)
    if (not parsed_meta or parsed_meta["target_dt"] is None) and combined:
        parsed_meta = parse_smart_datetime(combined)
    time_mode = parsed_meta.get("time_mode", "explicit") if parsed_meta else "explicit"
    duration_seconds = parsed_meta.get("duration_seconds") if parsed_meta else None
    is_short_timer = (
        time_mode == "explicit"
        and duration_seconds is not None
        and duration_seconds < LONG_REMINDER_THRESHOLD_SECONDS
    )
    req_completion = 0 if is_short_timer else 1

    mgr = get_memory_manager()

    # Deduplication guard: check if active reminder with identical task already exists
    try:
        with mgr._get_connection() as conn:
            existing = conn.execute(
                """
                SELECT id, event_time_absolute, time_mode, requires_completion FROM memories
                WHERE category = 'reminder' AND reminder_enabled = 1 AND fired = 0 AND completed = 0
                  AND LOWER(TRIM(content)) = LOWER(?)
                """,
                (clean_task.strip(),),
            ).fetchone()
            if existing:
                return {
                    "reminder": True,
                    "id": existing["id"],
                    "task": clean_task,
                    "time": friendly_time,
                    "iso_time": existing["event_time_absolute"],
                    "resolved_date": parsed_meta.get("resolved_date") if parsed_meta else None,
                    "display_date": parsed_meta.get("display_date") if parsed_meta else None,
                    "time_mode": existing["time_mode"] or time_mode,
                    "requires_completion": existing["requires_completion"],
                    "ok": True,
                    "duplicate": True,
                }
    except Exception:
        pass

    mem_id = mgr.add_memory(
        content=clean_task,
        category="reminder",
        event_time_absolute=target_dt.isoformat(),
        reminder_enabled=True,
        time_mode=time_mode,
        requires_completion=req_completion,
    )

    return {
        "reminder": True,
        "id": mem_id,
        "task": clean_task,
        "time": friendly_time,
        "iso_time": target_dt.isoformat(),
        "resolved_date": parsed_meta.get("resolved_date") if parsed_meta else None,
        "display_date": parsed_meta.get("display_date") if parsed_meta else None,
        "time_mode": time_mode,
        "predicted_window": parsed_meta.get("predicted_window") if parsed_meta else None,
        "requires_completion": req_completion,
        "ok": True,
    }


@needle.tool
def list_reminders() -> dict:
    """List all upcoming active reminders that have not yet fired."""
    mgr = get_memory_manager()
    rows = mgr.get_active_reminders()
    summary = []
    for r in rows:
        due_iso = r.get("event_time_absolute")
        t_mode = r.get("time_mode") or "explicit"
        summary.append({
            "id": r["id"],
            "task": r["content"],
            "due": due_iso,
            "due_display": format_event_schedule(due_iso, t_mode, r.get("content", "")),
            "time_mode": t_mode,
            "requires_completion": r.get("requires_completion", 1),
        })

    return {
        "count": len(summary),
        "reminders": summary,
        "ok": True,
    }


@needle.tool
def complete_reminder(task: str = "", query: str = "") -> dict:
    """Mark an active or overdue reminder complete or remove it anytime (before or after due date).
    Call this when the user says they finished, paid, cleared, or want to remove/delete a reminder.

    Args:
        task: reminder description or keywords to complete/remove (e.g. 'electricity bill', 'dentist', 'chemistry viva')
        query: full spoken request if task is empty
    """
    search_text = (task or query or "").strip()
    if not search_text:
        return {
            "ok": True,
            "action": "complete_reminder",
            "completed": False,
            "not_found": True,
            "summary": "Which reminder would you like me to mark complete or remove?",
        }

    mgr = get_memory_manager()
    res = mgr.complete_or_remove_reminder(query=search_text)

    if res.get("completed"):
        task_label = res.get("task", search_text)
        return {
            "ok": True,
            "action": "complete_reminder",
            "completed": True,
            "id": res.get("id"),
            "ids": res.get("ids"),
            "task": task_label,
            "completed_at": res.get("completed_at"),
            "summary": f"Marked '{task_label}' as complete. I will not remind you about it again.",
        }

    if res.get("ambiguous"):
        matches = res.get("matches") or []
        names = ", ".join(m["task"] for m in matches[:4])
        return {
            "ok": True,
            "action": "complete_reminder",
            "completed": False,
            "ambiguous": True,
            "matches": matches,
            "summary": f"I found multiple active reminders: {names}. Which one should I mark complete?",
        }

    return {
        "ok": True,
        "action": "complete_reminder",
        "completed": False,
        "not_found": True,
        "summary": "I could not find any active incomplete reminder matching that.",
    }


@needle.tool
def remember_fact(fact: str, category: str = "preference") -> dict:
    """Store or record a personal preference, like, dislike, habit, or fact for long-term memory recall.
    Call this tool whenever the user tells you what they like, dislike, hate, love, or prefer (e.g. 'my favorite programming language is Python', 'I hate books', 'I prefer dark mode').

    Args:
        fact: the fact, preference, like, or dislike to remember
        category: category of the memory (e.g. "preference", "personal", "study", "work")
    """
    clean_fact = " ".join((fact or "").split())
    if not is_valid_extracted_fact(clean_fact, kind="preference_statement"):
        return {
            "remembered": False,
            "ok": False,
            "error": "Rejected incomplete or noisy fact.",
        }

    mgr = get_memory_manager()

    # Sync explicit identity / user name declarations into user_profile
    cat_lower = (category or "").strip().lower()
    name_m = re.search(r"\b(?:name\s+is|call\s+me|i\s+am)\s+([A-Za-z]+)\b", clean_fact, re.IGNORECASE)
    if not name_m:
        name_m = re.search(r"\b([A-Za-z]+)\s+is\s+my\s+user'?s?\s+name\b", clean_fact, re.IGNORECASE)

    extracted_name = None
    if name_m:
        extracted_name = name_m.group(1).capitalize()
    elif cat_lower == "identity" and clean_fact:
        tokens = [t for t in re.findall(r"[A-Za-z]+", clean_fact) if t.lower() not in ("my", "name", "is", "user", "others")]
        if tokens:
            extracted_name = tokens[-1].capitalize()

    if extracted_name and not is_valid_extracted_fact(extracted_name, kind="name"):
        extracted_name = None

    saved = mgr.record_user_fact(
        fact_text=clean_fact,
        category=category,
        profile_category="identity" if extracted_name else None,
        profile_key="name" if extracted_name else None,
        profile_value=extracted_name,
        source="user_taught",
    )
    if not saved.get("ok"):
        return {
            "remembered": False,
            "ok": False,
            "error": "Rejected invalid personal fact.",
        }

    return {
        "remembered": True,
        "id": saved["id"],
        "fact": clean_fact,
        "category": category,
        "ok": True,
    }


@needle.tool
def recall_memory(query: str) -> dict:
    """Recall or search for stored personal facts, user preferences, or memories in response to an explicit question.
    Do NOT call this tool when the user is telling, declaring, or sharing a new preference or fact (e.g. 'my favorite X is Y', 'I hate Z'); use remember_fact instead.

    Args:
        query: natural language question to search stored memory (e.g. 'what coffee do I like', 'where is my office', 'what is my favorite movie')
    """
    clean_q = query.strip()
    if not clean_q:
        return {"ok": False, "error": "Query cannot be empty."}

    mgr = get_memory_manager()
    is_event_or_date_q = bool(
        re.search(r"\b(date|when|exam|test|quiz|viva|bill|schedule|meeting|appointment|deadline|reminder)\b", clean_q.lower())
    )
    sem_results = mgr.semantic_search_memories(clean_q, limit=3, include_reminders=True)
    if is_event_or_date_q or not sem_results:
        kw_results = mgr.search_memories(clean_q, limit=3, include_reminders=True)
        seen_ids = {r.get("id") for r in kw_results if r.get("id") is not None}
        results = list(kw_results) + [r for r in sem_results if r.get("id") not in seen_ids]
        results = results[:3]
    else:
        results = sem_results
    if not results:
        return {
            "ok": True,
            "recalled": False,
            "query": clean_q,
            "summary": "No stored memories found matching that query.",
        }

    facts = []
    for r in results:
        content = (r.get("content") or "").strip()
        if not content:
            continue
        ev_iso = r.get("event_time_absolute")
        if ev_iso:
            sched = format_event_schedule(ev_iso, r.get("time_mode"), content)
            facts.append(f"{content} — Scheduled for {sched}" if sched else content)
        else:
            facts.append(content)
    summary = "; ".join(facts)
    return {
        "ok": True,
        "recalled": True,
        "query": clean_q,
        "facts": facts,
        "summary": f"According to your saved memory: {summary}",
    }


@needle.tool
def show_chat_history(limit: int = 5) -> dict:
    """Show, read, display, or review recent conversation turns and chat history.
    Do NOT call this tool to delete or erase history; use clear_chat_history instead.

    Args:
        limit: number of recent turns to retrieve (default: 5)
    """
    mgr = get_memory_manager()
    turns = mgr.get_recent_chat_turns(limit=max(1, int(limit)))
    if not turns:
        return {
            "ok": True,
            "action": "show_chat_history",
            "count": 0,
            "history": [],
            "summary": "You have no recorded conversation history yet, sir.",
        }

    lines = []
    for t in turns:
        role = "User" if t.get("role") == "user" else "Assistant"
        content = (t.get("content") or "").strip()
        lines.append(f"{role}: {content}")

    summary = " | ".join(lines)
    return {
        "ok": True,
        "action": "show_chat_history",
        "count": len(turns),
        "history": turns,
        "summary": f"Recent conversation history: {summary}",
    }


@needle.tool
def clear_chat_history(confirmed: bool = False) -> dict:
    """Permanently delete and erase all stored chat history and conversational logs. Requires explicit user confirmation.
    Do NOT call this tool when the user only wants to see, show, read, review, or view past history; use recall_memory or list_memories instead.

    Args:
        confirmed: safety confirmation flag (default: False)
    """
    if not confirmed:
        return {
            "ok": False,
            "requires_confirmation": True,
            "action": "clear_chat_history",
            "warning": "Clearing chat history is permanent and will delete all past conversations. Are you sure you want to proceed?",
        }

    mgr = get_memory_manager()
    deleted = mgr.clear_chat_history()
    # Also clear in-memory rolling buffer in active conversation engine
    try:
        from skills.shell_skill import get_conversation_engine
        conv_engine = get_conversation_engine()
        if conv_engine is not None and hasattr(conv_engine, "buffer"):
            conv_engine.buffer.clear()
    except Exception:
        pass

    return {
        "ok": True,
        "cleared": True,
        "deleted_turns": deleted,
        "summary": "I have permanently cleared your chat history as requested, sir.",
    }


@needle.tool
def list_memories() -> dict:
    """List all saved personal facts, user preferences, profile details, and memories across sessions."""
    mgr = get_memory_manager()
    profile_rows = mgr.get_profile()
    with mgr._get_connection() as conn:
        mem_rows = conn.execute(
            "SELECT id, category, content FROM memories WHERE reminder_enabled = 0 ORDER BY id DESC"
        ).fetchall()

    facts = []
    for p in profile_rows:
        facts.append(f"{p['key'].capitalize()}: {p['value']}")
    for m in mem_rows:
        c = (m["content"] or "").strip()
        if c and c not in facts:
            facts.append(c)

    if not facts:
        return {
            "ok": True,
            "count": 0,
            "memories": [],
            "summary": "You have no saved personal memories or preferences yet.",
        }

    summary_items = facts[:4]
    summary_str = "; ".join(summary_items)
    if len(facts) > 4:
        summary_str += f" and {len(facts) - 4} more"

    return {
        "ok": True,
        "count": len(facts),
        "memories": facts,
        "summary": f"According to your saved profile and memory: {summary_str}.",
    }

