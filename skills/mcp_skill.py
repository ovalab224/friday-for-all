"""skills/mcp_skill.py - Unified Safe MCP Client Hub Tool (Phase 13.2d).

Exposes 1 compact @needle.tool (mcp_hub_action) keeping MiniLM + Needle routing sharp
while enforcing:
- Mutating tool classification via MCP annotations + mutating verb heuristic
- Loop-free HITL confirmation via ConfirmationManager for mutating calls
- Strict output truncation + secret redaction + prompt-injection tagging (via mcp_client)
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

import needle

from mcp_client import get_mcp_hub

_MUTATING_VERBS_RE = re.compile(
    r"(?:^|[_\-\s])(?:create|write|edit|update|patch|delete|remove|drop|send|post|publish|"
    r"exec|run|shell|eval|evaluate|click|fill|type|press|set|clear|reset|upload|"
    r"pay|buy|transfer|submit|push|commit|deploy|close|kill|restart)(?:$|[_\-\s])",
    re.IGNORECASE,
)


def _split_camel(name: str) -> str:
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name or "")


def is_mutating_mcp_tool(tool_name: str, annotations: Optional[Dict[str, Any]] = None) -> bool:
    """Return True if MCP annotations or tool naming mark the tool as mutating/high-impact."""
    ann = annotations if isinstance(annotations, dict) else {}
    if ann.get("destructiveHint") is True:
        return True
    if ann.get("readOnlyHint") is False:
        return True
    normalized = _split_camel(str(tool_name or "")).lower()
    return bool(_MUTATING_VERBS_RE.search(normalized))


def parse_mcp_intent(command: str) -> Optional[Dict[str, Any]]:
    """Deterministic Pre-Needle parser for explicit MCP hub + personal Gmail/Calendar commands (needle=0.0ms)."""
    raw = re.sub(r"^please\s+", "", (command or "").strip().rstrip(".!?"), flags=re.IGNORECASE).strip()
    if not raw:
        return None
    low = raw.lower()

    if "mcp" in low:
        if re.match(r"^(?:list|show)\s+(?:configured\s+)?mcp\s+servers$|^mcp\s+servers$", low):
            return {"action": "list_servers", "server": "", "tool_name": "", "arguments_json": ""}

        if re.match(r"^(?:show\s+)?mcp\s+status$|^status\s+of\s+mcp$", low):
            return {"action": "status", "server": "", "tool_name": "", "arguments_json": ""}

        m_disc = re.match(r"^disconnect\s+(?:from\s+)?mcp(?:\s+([A-Za-z0-9_.\-]+))?$", raw, re.IGNORECASE)
        if m_disc:
            return {"action": "disconnect", "server": (m_disc.group(1) or "").strip(), "tool_name": "", "arguments_json": ""}

        m_tools_on = re.match(r"^(?:list|show)\s+tools\s+(?:on|from|for)\s+mcp\s+([A-Za-z0-9_.\-]+)$", raw, re.IGNORECASE)
        if m_tools_on:
            return {"action": "list_tools", "server": m_tools_on.group(1).strip(), "tool_name": "", "arguments_json": ""}

        if re.match(r"^(?:list|show)\s+mcp\s+tools$", low):
            return {"action": "list_tools", "server": "", "tool_name": "", "arguments_json": ""}

        m_call = re.match(r"^call\s+mcp\s+([A-Za-z0-9_.\-]+)\s+([A-Za-z0-9_.\-]+)(?:\s+(\{.*\}))?$", raw, re.IGNORECASE)
        if m_call:
            return {
                "action": "call_tool",
                "server": m_call.group(1).strip(),
                "tool_name": m_call.group(2).strip(),
                "arguments_json": (m_call.group(3) or "").strip(),
            }

    # Explicit personal Gmail & Calendar shortcuts (never hijack general Q&A like "how does gmail work").
    if re.match(r"^(?:(?:check|show|list|read)\s+(?:my\s+)?(?:unread\s+)?(?:emails?|gmail|inbox)|show\s+unread\s+emails?|unread\s+emails?)$", low):
        return {"action": "call_tool", "server": "google", "tool_name": "gmail_list_unread", "arguments_json": "{}"}

    m_gmail_search = re.match(r"^(?:search|check|find)\s+(?:my\s+)?(?:gmail|emails?)\s+(?:for|about)\s+(.+)$", raw, re.IGNORECASE)
    if m_gmail_search:
        q = m_gmail_search.group(1).strip()
        if q:
            return {"action": "call_tool", "server": "google", "tool_name": "gmail_search", "arguments_json": json.dumps({"query": q})}

    if re.match(r"^(?:what(?:'s|\s+is)\s+on\s+my\s+calendar\s+today|(?:check|show|list)\s+(?:my\s+)?calendar\s+today|today(?:'s)?\s+calendar|my\s+calendar\s+today)$", low):
        return {"action": "call_tool", "server": "google", "tool_name": "calendar_list_today", "arguments_json": "{}"}

    if re.match(r"^(?:(?:check|show|list)\s+(?:my\s+)?(?:upcoming\s+)?(?:calendar(?:\s+events)?|schedule(?:\s+this\s+week)?)|upcoming\s+calendar\s+events?|my\s+schedule\s+this\s+week)$", low):
        return {"action": "call_tool", "server": "google", "tool_name": "calendar_list_upcoming", "arguments_json": "{}"}

    return None


@needle.tool
def mcp_hub_action(
    action: str,
    server: str = "",
    tool_name: str = "",
    arguments_json: str = "",
    confirmed: bool = False,
) -> Dict[str, Any]:
    """Manage external MCP servers (list_servers, list_tools, call_tool, status, disconnect).

    Args:
        action: MCP hub operation (list_servers, list_tools, call_tool, status, disconnect).
        server: configured MCP server name (optional for list_tools/disconnect).
        tool_name: target MCP tool name for call_tool.
        arguments_json: JSON object string of arguments for call_tool.
        confirmed: internal flag set only after explicit user confirmation on mutating tools.
    """
    op = (action or "").strip().lower()
    hub = get_mcp_hub()

    try:
        if op == "list_servers":
            servers = hub.list_servers()
            if not servers:
                msg = "No MCP servers are configured in model/memory/mcp_servers.json."
                return {"ok": True, "action": "mcp_hub_action", "mcp_op": op, "servers": [], "header_summary": msg, "summary": msg}
            lines = [
                f"- {s['name']} ({s['transport']}, {'connected' if s['connected'] else 'idle'})"
                for s in servers
            ]
            lead = f"{len(servers)} configured MCP server{'s' if len(servers) != 1 else ''}."
            return {"ok": True, "action": "mcp_hub_action", "mcp_op": op, "servers": servers, "header_summary": lead, "summary": f"{lead}\n" + "\n".join(lines)}

        if op == "status":
            st = hub.status()
            lead = f"MCP Hub: {len(st['connected'])} connected of {st['configured']} configured."
            lines = [
                f"- {s['name']}: {'connected' if s['connected'] else 'idle'} ({s['transport']}, {s['cached_tools']} cached tools)"
                for s in st["servers"]
            ]
            summary = f"{lead}\n" + "\n".join(lines) if lines else lead
            return {"ok": True, "action": "mcp_hub_action", "mcp_op": op, **st, "header_summary": lead, "summary": summary}

        if op == "disconnect":
            closed = hub.disconnect(server.strip())
            if server.strip():
                msg = f"Disconnected MCP server '{server.strip()}'." if closed else f"MCP server '{server.strip()}' was not connected."
            else:
                msg = f"Disconnected {len(closed)} MCP server{'s' if len(closed) != 1 else ''}."
            return {"ok": True, "action": "mcp_hub_action", "mcp_op": op, "disconnected": closed, "header_summary": msg, "summary": msg}

        if op == "list_tools":
            res = hub.list_tools(server.strip())
            by_server = res.get("servers") or {}
            errors = res.get("errors") or {}
            total = sum(len(v) for v in by_server.values())
            lines = []
            for sname, tlist in by_server.items():
                lines.append(f"[{sname}] ({len(tlist)} tools)")
                for t in tlist[:25]:
                    tag = "mutating" if is_mutating_mcp_tool(t["name"], t.get("annotations")) else "read-only"
                    desc = f" — {t['description'][:90]}" if t.get("description") else ""
                    lines.append(f"  - {t['name']} [{tag}]{desc}")
            for sname, err_msg in errors.items():
                lines.append(f"[{sname}] error: {err_msg}")
            if not lines:
                lead = res.get("message") or "No MCP tools available."
                return {"ok": True, "action": "mcp_hub_action", "mcp_op": op, "servers": by_server, "header_summary": lead, "summary": lead}
            lead = f"Discovered {total} MCP tool{'s' if total != 1 else ''} across {len(by_server)} server{'s' if len(by_server) != 1 else ''}."
            return {"ok": bool(res.get("ok")), "action": "mcp_hub_action", "mcp_op": op, "servers": by_server, "errors": errors, "header_summary": lead, "summary": f"{lead}\n" + "\n".join(lines)}

        if op == "call_tool":
            srv = server.strip()
            tname = tool_name.strip()
            if not srv or not tname:
                return {"ok": False, "action": "mcp_hub_action", "error": "Both server and tool_name are required for call_tool."}
            parsed_args: Dict[str, Any] = {}
            if arguments_json.strip():
                try:
                    loaded = json.loads(arguments_json)
                    if not isinstance(loaded, dict):
                        return {"ok": False, "action": "mcp_hub_action", "error": "arguments_json must be a JSON object."}
                    parsed_args = loaded
                except ValueError as exc:
                    return {"ok": False, "action": "mcp_hub_action", "error": f"Invalid arguments_json: {exc}"}

            schema = hub.get_tool_schema(srv, tname)
            annotations = schema.get("annotations") if isinstance(schema, dict) else {}
            if not confirmed and is_mutating_mcp_tool(tname, annotations):
                return {
                    "ok": False,
                    "action": "mcp_hub_action",
                    "requires_confirmation": True,
                    "warning": f"MCP tool '{tname}' on server '{srv}' may modify data or trigger external actions. Say yes to proceed, or cancel.",
                    "_call_fn": mcp_hub_action,
                    "_call_kwargs": {
                        "action": "call_tool",
                        "server": srv,
                        "tool_name": tname,
                        "arguments_json": json.dumps(parsed_args),
                        "confirmed": True,
                    },
                }

            res = hub.call_tool(srv, tname, parsed_args)
            if not res.get("ok") and res.get("error"):
                return {"ok": False, "action": "mcp_hub_action", "mcp_op": op, "error": res["error"]}
            lead = f"MCP tool '{tname}' on '{srv}' {'completed' if res.get('ok') else 'returned an error'}."
            return {
                "ok": bool(res.get("ok")),
                "action": "mcp_hub_action",
                "mcp_op": op,
                "server": srv,
                "tool_name": tname,
                "injection_flagged": bool(res.get("injection_flagged")),
                "header_summary": lead,
                "summary": f"{lead}\n{res.get('text', '')}",
            }

        return {"ok": False, "action": "mcp_hub_action", "error": f"Unsupported MCP action '{action}'."}
    except Exception as exc:
        return {"ok": False, "action": "mcp_hub_action", "error": str(exc)}
