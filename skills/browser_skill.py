"""skills/browser_skill.py - Unified Safe Edge Browser Agent Skill (Phase 13.2c).

Exposes 1 compact @needle.tool (browser_agent_action) keeping MiniLM/Needle
routing sharp while enforcing:
- Strict URL/SSRF gating (http/https only; post-redirect re-check in browser_agent)
- DOM + AXTree hard-block on password / OTP / CVV / card / PIN inputs
- Loop-free HITL confirmation on high-impact clicks (pay/buy/delete/send/submit)
- DisambiguationManager reuse on multi-match element labels
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

import needle

from browser_agent import _unwrap_url_brackets, get_browser_agent, is_sensitive_ax_or_dom

_RISKY_CLICK_RE = re.compile(
    r"\b(?:buy|pay|purchase|order|checkout|place\s+order|book|donate|subscribe|send|post|publish|"
    r"submit|delete|remove|transfer|confirm(?:\s+order)?|accept|agree|sign\s+out|log\s?out|"
    r"unsubscribe|withdraw|deposit)\b",
    re.IGNORECASE,
)

_URL_LIKE_RE = re.compile(
    r"^(?:[a-zA-Z][a-zA-Z0-9+.\-]*://\S+|(?:file|javascript|data|chrome|edge|about):\S+|localhost(?::\d+)?(?:/\S*)?|(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/\S*)?|[a-zA-Z0-9\-]+(?:\.[a-zA-Z0-9\-]+)+(?::\d+)?(?:/\S*)?)$",
    re.IGNORECASE,
)


def _strip_leads(text: str) -> str:
    try:
        from chrome_profiles import _strip_polite_leads
        return _strip_polite_leads(text)
    except Exception:
        return re.sub(r"^please\s+", "", (text or "").strip(), flags=re.IGNORECASE).strip()


def _execute_click_ref(ref_entry: Dict[str, Any], *, confirmed: bool = False) -> Dict[str, Any]:
    label = str(ref_entry.get("safe_name") or ref_entry.get("name") or f"element {ref_entry.get('ref')}")
    if not confirmed and _RISKY_CLICK_RE.search(label):
        return {
            "ok": False,
            "action": "browser_agent_action",
            "requires_confirmation": True,
            "warning": f"Clicking '{label}' may buy, pay, send, delete, or submit something in the browser agent. Say yes to proceed, or cancel.",
            "_call_fn": browser_agent_action,
            "_call_kwargs": {
                "action": "click",
                "target": str(ref_entry["ref"]),
                "confirmed": True,
            },
        }
    return get_browser_agent().click_ref(ref_entry)


def _browser_element_disambig_executor(candidate: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    payload = candidate.get("payload") or {}
    ref_entry = payload.get("ref_entry")
    if not isinstance(ref_entry, dict):
        return {"ok": False, "action": "browser_agent_action", "error": "Missing browser element payload."}
    return _execute_click_ref(ref_entry, confirmed=bool(context.get("confirmed", False)))


try:
    from disambiguation_manager import register_executor
    register_executor("browser_element", _browser_element_disambig_executor)
except Exception:
    pass


def _normalize_click_target(raw_target: str) -> str:
    """Convert spoken/digit click targets ('element five', 'five', '#5') to canonical ref string when numeric."""
    clean = (raw_target or "").strip()
    try:
        from disambiguation_manager import parse_spoken_number
        idx = parse_spoken_number(clean)
        if idx is not None:
            return str(idx)
    except Exception:
        pass
    return clean


def parse_browser_agent_intent(command: str, *, active_session: Optional[bool] = None) -> Optional[Dict[str, Any]]:
    """Parse explicit or active-session browser-agent commands without hijacking Chrome profiles or web search."""
    raw = _strip_leads((command or "").strip().rstrip(".!?"))
    if not raw:
        return None
    low = raw.lower()

    # Never steal personal Chrome profile launcher or fast web search commands.
    if re.search(r"\bsearch\s+(?:the\s+)?(?:web|online|google|for)\b|^google\b", low):
        return None
    if re.search(r"\bchrome\b", low) and "browser agent" not in low:
        return None

    sess_on = bool(get_browser_agent().is_running) if active_session is None else bool(active_session)

    if re.match(r"^(?:close|quit|exit|stop)\s+(?:the\s+)?(?:edge\s+)?browser(?:\s+agent)?$", low):
        return {"action": "close", "target": "", "value": "", "press_enter": False}

    m_task = re.match(r"^browser\s+task\s*[:\-]\s*(.+)$|^in\s+(?:the\s+)?browser\s+agent\s*,\s*(.+)$", raw, re.IGNORECASE)
    if m_task:
        goal = (m_task.group(1) or m_task.group(2) or "").strip()
        if goal:
            return {"action": "run_task", "target": goal, "value": "", "press_enter": False}

    if re.match(r"^(?:list|show)\s+(?:the\s+)?(?:browser\s+(?:agent\s+)?)?tabs$", low):
        return {"action": "tabs", "target": "", "value": "", "press_enter": False}

    if re.match(r"^(?:open\s+)?(?:a\s+)?new\s+(?:browser(?:\s+agent)?\s+)?tab\s+in\s+(?:the\s+)?browser(?:\s+agent)?$|^(?:new\s+browser\s+tab|open\s+new\s+browser\s+tab)$", low):
        return {"action": "new_tab", "target": "", "value": "", "press_enter": False}

    m_sw = re.match(r"^switch\s+(?:to\s+)?(?:browser\s+)?tab\s+(.+)$", raw, re.IGNORECASE)
    if m_sw:
        return {"action": "switch_tab", "target": _normalize_click_target(m_sw.group(1)), "value": "", "press_enter": False}

    if re.match(r"^(?:go\s+back\s+in\s+(?:the\s+)?browser(?:\s+agent)?|browser\s+back)$", low) or (sess_on and re.match(r"^go\s+back$", low)):
        return {"action": "back", "target": "", "value": "", "press_enter": False}

    m_scroll = re.match(r"^scroll\s+(down|up)(?:\s+(?:on\s+)?(?:this|the)\s+page)?$", low)
    if m_scroll:
        return {"action": "scroll", "target": m_scroll.group(1).lower(), "value": "", "press_enter": False}
    if sess_on:
        if re.match(r"^(?:scroll\s+(?:more|down\s+more|further|further\s+down|again)|keep\s+scrolling|page\s+down|go\s+down)$", low):
            return {"action": "scroll", "target": "down", "value": "", "press_enter": False}
        if re.match(r"^(?:scroll\s+(?:up\s+more|back\s+up)|page\s+up|go\s+up)$", low):
            return {"action": "scroll", "target": "up", "value": "", "press_enter": False}

    if re.match(r"^(?:read|snapshot|inspect|summarize)\s+(?:(?:this|the)\s+)?(?:web\s*)?page$|^(?:list|show)\s+(?:the\s+)?(?:clickable\s+)?elements(?:\s+on\s+(?:(?:this|the)\s+)?page)?$|^browser\s+snapshot$", low):
        return {"action": "read", "target": "", "value": "", "press_enter": False}

    m_open_in_ba = re.match(r"^(?:open|load)\s+(\S+)\s+in\s+(?:the\s+)?(?:edge\s+)?browser(?:\s+agent)?$", raw, re.IGNORECASE)
    if m_open_in_ba:
        return {"action": "open", "target": _unwrap_url_brackets(m_open_in_ba.group(1)), "value": "", "press_enter": False}

    m_browse = re.match(r"^(?:browse|navigate)(?:\s+to)?\s+(\S+)$", raw, re.IGNORECASE)
    if m_browse:
        dest = _unwrap_url_brackets(m_browse.group(1))
        if _URL_LIKE_RE.match(dest) or ":" in dest or "." in dest:
            return {"action": "open", "target": dest, "value": "", "press_enter": False}

    m_click_ref = re.match(r"^click\s+(?:the\s+)?(?:element|ref|#)\s*(.+)$", raw, re.IGNORECASE)
    if m_click_ref:
        tgt_raw = re.sub(r"\s+on\s+(?:this|the)\s+page$", "", m_click_ref.group(1).strip(), flags=re.IGNORECASE).strip()
        return {"action": "click", "target": _normalize_click_target(f"element {tgt_raw}"), "value": "", "press_enter": False}

    m_click_lbl = re.match(r"^click\s+(?:the\s+)?(.+?)\s+on\s+(?:this|the)\s+page$", raw, re.IGNORECASE)
    if m_click_lbl:
        return {"action": "click", "target": _normalize_click_target(m_click_lbl.group(1)), "value": "", "press_enter": False}

    if sess_on:
        m_click_short = re.match(r"^click\s+(?:the\s+)?(.+)$", raw, re.IGNORECASE)
        if m_click_short:
            return {"action": "click", "target": _normalize_click_target(m_click_short.group(1)), "value": "", "press_enter": False}
        # Explicit numeric/spoken ref verbs only — never hijack bare "3" from math/chat replies.
        m_ref_verb = re.match(r"^(?:press|select)\s+(?:the\s+)?(?:(?:element|ref|#)\s*)?(.+)$", raw, re.IGNORECASE)
        if m_ref_verb:
            norm_ref = _normalize_click_target(m_ref_verb.group(1).strip())
            if norm_ref.isdigit():
                return {"action": "click", "target": norm_ref, "value": "", "press_enter": False}

    m_fill = re.match(r"^fill\s+(?:the\s+)?(.+?)\s+with\s+(.+)$", raw, re.IGNORECASE)
    if m_fill:
        val = m_fill.group(2).strip()
        press_enter = False
        m_ent = re.search(r"\s+and\s+(?:press|hit)\s+enter$", val, re.IGNORECASE)
        if m_ent:
            press_enter = True
            val = val[: m_ent.start()].rstrip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        return {"action": "fill", "target": _normalize_click_target(m_fill.group(1)), "value": val, "press_enter": press_enter}

    return None


def _find_targets_with_refresh(agent: Any, target: str) -> tuple[list, Optional[Dict[str, Any]]]:
    matches = agent.find_targets(target)
    if matches:
        return matches, None
    refresh_res = agent.read_page()
    if isinstance(refresh_res, dict) and not refresh_res.get("ok"):
        return [], refresh_res
    return agent.find_targets(target), None


@needle.tool
def browser_agent_action(
    action: str,
    target: str = "",
    value: str = "",
    press_enter: bool = False,
    confirmed: bool = False,
) -> Dict[str, Any]:
    """Control Friday's isolated Edge browser agent (open, read, click, fill, tabs, new_tab, switch_tab, back, scroll, close).

    Args:
        action: browser operation (open, read, click, fill, tabs, new_tab, switch_tab, back, scroll, close).
        target: URL for open, element ref/label for click/fill, tab number for switch_tab, or up/down for scroll.
        value: text to enter for fill actions (password/OTP/CVV fields are hard-blocked).
        press_enter: press Enter after filling a field (default False).
        confirmed: internal confirmation flag set only after explicit user approval of risky clicks.
    """
    op = (action or "").strip().lower()
    agent = get_browser_agent()

    try:
        if op in ("open", "navigate", "browse"):
            return agent.open_url(target)
        if op in ("read", "snapshot", "elements"):
            return agent.read_page()
        if op == "click":
            matches, err_res = _find_targets_with_refresh(agent, target)
            if err_res:
                return err_res
            if not matches:
                return {"ok": False, "action": "browser_agent_action", "error": f"No interactive element matched '{target}'."}
            if len(matches) >= 2:
                candidates = [
                    {
                        "id": str(m["ref"]),
                        "label": f"[{m['ref']}] {m['safe_name']}",
                        "display_hint": m["role"],
                        "aliases": [m["safe_name"], m["name"], str(m["ref"])],
                        "payload": {"ref_entry": m},
                    }
                    for m in matches
                ]
                return {
                    "ok": True,
                    "needs_disambiguation": True,
                    "domain": "browser_element",
                    "executor": "browser_element",
                    "prompt_title": f"Multiple elements matched '{target}'. Which one should I click, sir?",
                    "candidates": candidates,
                }
            return _execute_click_ref(matches[0], confirmed=bool(confirmed))
        if op in ("fill", "type"):
            is_sens_early, sens_reason = is_sensitive_ax_or_dom({"role": "textbox", "name": target})
            if is_sens_early:
                return {
                    "ok": False,
                    "action": "browser_agent_action",
                    "blocked_sensitive": True,
                    "error": f"Refused to type into '{target}' ({sens_reason}). Please enter sensitive details manually in Edge.",
                }
            matches, err_res = _find_targets_with_refresh(agent, target)
            if err_res:
                return err_res
            if not matches:
                return {"ok": False, "action": "browser_agent_action", "error": f"No input element matched '{target}'."}
            if len(matches) >= 2:
                return {"ok": False, "action": "browser_agent_action", "error": f"Multiple inputs matched '{target}'. Please specify an element number (e.g. 'fill 3 with ...')."}
            return agent.fill_ref(matches[0], value, press_enter=bool(press_enter))
        if op == "tabs":
            return agent.list_tabs()
        if op == "new_tab":
            return agent.new_tab(target)
        if op == "switch_tab":
            return agent.switch_tab(target)
        if op == "back":
            return agent.go_back()
        if op == "scroll":
            return agent.scroll_page(target or "down")
        if op == "close":
            return agent.close()
        if op == "run_task":
            from browser_task_runner import run_browser_task
            return run_browser_task(target, agent, confirm_fn=browser_agent_action)
        return {"ok": False, "action": "browser_agent_action", "error": f"Unsupported browser action '{action}'."}
    except Exception as exc:
        return {"ok": False, "action": "browser_agent_action", "error": str(exc)}
