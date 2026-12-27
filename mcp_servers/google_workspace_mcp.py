"""google_workspace_mcp.py - Pure-Python Local Google Workspace stdio MCP Server (Phase 13.2e).

Zero new pip dependencies (Python stdlib + already-installed httpx).
- Strict stdout hygiene: stdout carries ONLY newline-delimited JSON-RPC 2.0 messages;
  all diagnostics/errors go to stderr.
- Outbound HTTPS host allowlist: gmail.googleapis.com, www.googleapis.com, oauth2.googleapis.com.
- One-time local desktop OAuth helper via `python mcp_servers/google_workspace_mcp.py --auth`
  (loopback 127.0.0.1 + state + PKCE S256). MCP tool calls NEVER open a browser unexpectedly.
- Atomic token writes (temp file + os.replace) with zero raw token leakage in errors or logs.
"""

from __future__ import annotations

import argparse
import base64
import email.message
import hashlib
import html
import http.server
import json
import os
import re
import secrets
import sys
import tempfile
import time
import urllib.parse
import webbrowser
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import httpx

PROTOCOL_VERSION = "2025-03-26"
_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CREDENTIALS_PATH = _REPO_ROOT / "model" / "memory" / "google_credentials.json"
DEFAULT_TOKEN_PATH = _REPO_ROOT / "model" / "memory" / "google_oauth_token.json"

_ALLOWED_GOOGLE_HOSTS = frozenset({
    "gmail.googleapis.com",
    "www.googleapis.com",
    "oauth2.googleapis.com",
})
_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
_GMAIL_API = "https://gmail.googleapis.com/gmail/v1/users/me"
_CALENDAR_API = "https://www.googleapis.com/calendar/v3/calendars/primary"

_SCOPES = (
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/calendar.events",
)

_MAX_BODY_CHARS = 2400
_READONLY_ANN = {"readOnlyHint": True, "destructiveHint": False}
_MUTATING_ANN = {"readOnlyHint": False, "destructiveHint": True}


def _log_err(msg: str) -> None:
    """Emit diagnostics strictly to stderr so stdout stays pure JSON-RPC."""
    sys.stderr.write(f"[google_workspace_mcp] {msg}\n")
    sys.stderr.flush()


def _validate_google_url(url: str) -> str:
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme.lower() != "https" or (parsed.hostname or "").lower() not in _ALLOWED_GOOGLE_HOSTS:
        raise ValueError(f"Blocked non-Google API URL: {parsed.scheme}://{parsed.hostname}")
    return url


def _strip_crlf(value: str) -> str:
    return re.sub(r"[\r\n]+", " ", str(value or "")).strip()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_google_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class _HTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        t = tag.lower()
        if t in ("script", "style", "head"):
            self._skip += 1
        elif t in ("p", "br", "div", "li", "tr"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "head") and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", raw)).strip()


_INVISIBLE_PAD_RE = re.compile(
    r"[\u034f\u00ad\u115f\u1160\u17b4\u17b5\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\u2800\u3164\ufeff\uffa0]"
)


def _strip_html(html_text: str) -> str:
    stripper = _HTMLStripper()
    stripper.feed(html_text or "")
    return stripper.get_text()


def _clean_api_text(text: str, *, multiline: bool = False, max_len: int = 0) -> str:
    """Unescape HTML entities (up to 2x), strip invisible email padding, normalize whitespace, and truncate cleanly."""
    s = str(text or "")
    for _ in range(2):
        unescaped = html.unescape(s)
        if unescaped == s:
            break
        s = unescaped
    s = s.replace("\u00a0", " ")
    s = _INVISIBLE_PAD_RE.sub("", s)
    if multiline:
        s = s.replace("\r\n", "\n").replace("\r", "\n")
        s = "\n".join(line.rstrip() for line in s.split("\n"))
        s = re.sub(r"\n{3,}", "\n\n", s).strip()
    else:
        s = re.sub(r"\s+", " ", s).strip()
    if max_len > 0 and len(s) > max_len:
        limit = max(1, max_len - 1)
        cut = s[:limit].rstrip()
        if " " in cut and len(cut) > limit // 2:
            cut = cut.rsplit(" ", 1)[0].rstrip(" ,;:-")
        s = cut + "…"
    return s


def _b64url_decode(data: str) -> str:
    if not data:
        return ""
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode((data + pad).encode("ascii")).decode("utf-8", errors="replace")


def _extract_gmail_body(payload: Dict[str, Any]) -> str:
    if not isinstance(payload, dict):
        return ""
    mime = str(payload.get("mimeType") or "").lower()
    body_data = str((payload.get("body") or {}).get("data") or "")
    if mime == "text/plain" and body_data:
        return _b64url_decode(body_data).strip()
    html_fallback = ""
    plain_found = ""
    for part in payload.get("parts") or []:
        if not isinstance(part, dict):
            continue
        pmime = str(part.get("mimeType") or "").lower()
        pdata = str((part.get("body") or {}).get("data") or "")
        if pmime == "text/plain" and pdata:
            plain_found = _b64url_decode(pdata).strip()
            break
        if pmime == "text/html" and pdata and not html_fallback:
            html_fallback = _strip_html(_b64url_decode(pdata))
        elif part.get("parts"):
            nested = _extract_gmail_body(part)
            if nested and not plain_found:
                plain_found = nested
    if plain_found:
        return plain_found
    if html_fallback:
        return html_fallback
    if body_data:
        decoded = _b64url_decode(body_data)
        return _strip_html(decoded) if "html" in mime or "<html" in decoded[:200].lower() else decoded.strip()
    return ""


def _header_map(headers: List[Dict[str, Any]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for h in headers or []:
        if isinstance(h, dict) and h.get("name"):
            out[str(h["name"]).lower()] = str(h.get("value") or "")
    return out


_OAUTH_CALLBACK_TIMEOUT_S = 300
_TOKEN_HTTP_TIMEOUT = httpx.Timeout(30.0, connect=15.0)
_MANUAL_REDIRECT_URI = "http://127.0.0.1:8789/callback"


def _load_client_meta(credentials_path: Path) -> Tuple[str, str, str, List[str]]:
    if not credentials_path.exists():
        raise RuntimeError(
            f"Google OAuth credentials not found at {credentials_path}. "
            "Place your Google Cloud Desktop OAuth client JSON there (or set GOOGLE_CREDENTIALS_PATH), "
            "then run: python mcp_servers/google_workspace_mcp.py --auth"
        )
    data = json.loads(credentials_path.read_text(encoding="utf-8-sig"))
    if isinstance(data.get("installed"), dict):
        kind, block = "installed", data["installed"]
    elif isinstance(data.get("web"), dict):
        kind, block = "web", data["web"]
    else:
        kind, block = "unknown", data
    cid = str(block.get("client_id") or "").strip()
    csec = str(block.get("client_secret") or "").strip()
    if not cid or not csec:
        raise RuntimeError("Invalid Google OAuth credentials JSON: missing client_id or client_secret.")
    raw_uris = block.get("redirect_uris")
    uris = [str(u) for u in raw_uris if u] if isinstance(raw_uris, list) else []
    return cid, csec, kind, uris


def _load_client_config(credentials_path: Path) -> Tuple[str, str]:
    cid, csec, _kind, _uris = _load_client_meta(credentials_path)
    return cid, csec


def _parse_callback_query(path: str) -> Optional[Dict[str, str]]:
    """Return {code, state, error} only if path carries 'code' or 'error' (ignores /favicon.ico)."""
    parsed = urllib.parse.urlparse(path or "")
    qs = urllib.parse.parse_qs(parsed.query)
    code = (qs.get("code") or [""])[0]
    error = (qs.get("error") or [""])[0]
    if not code and not error:
        return None
    return {
        "code": code,
        "state": (qs.get("state") or [""])[0],
        "error": error,
    }


def extract_oauth_code_from_url(pasted_url: str, *, expected_state: Optional[str] = None) -> str:
    """Extract OAuth authorization code from a pasted redirect URL (for --manual fallback)."""
    raw = (pasted_url or "").strip().strip("\"'")
    if not raw:
        raise RuntimeError("No redirect URL pasted.")
    parsed = _parse_callback_query(raw)
    if parsed is None:
        raise RuntimeError("Pasted URL does not contain a 'code' or 'error' query parameter.")
    if parsed["error"]:
        raise RuntimeError(f"OAuth authorization denied: {parsed['error']}")
    if expected_state is not None and not secrets.compare_digest(parsed["state"], expected_state):
        raise RuntimeError("OAuth state mismatch — aborting.")
    if not parsed["code"]:
        raise RuntimeError("Pasted URL omitted authorization code.")
    return parsed["code"]


def _build_rfc2822_raw(to_addr: str, subject: str, body: str) -> str:
    clean_to = _strip_crlf(to_addr)
    clean_subj = _strip_crlf(subject)
    if not clean_to or "@" not in clean_to:
        raise ValueError("Invalid recipient email address.")
    msg = email.message.EmailMessage()
    msg["To"] = clean_to
    msg["Subject"] = clean_subj
    msg.set_content(str(body or ""))
    return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")


def _tool_spec(name: str, description: str, properties: Dict[str, Any], required: List[str], annotations: Dict[str, bool]) -> Dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": properties, "required": required},
        "annotations": dict(annotations),
    }


TOOLS_CATALOG: List[Dict[str, Any]] = [
    _tool_spec("gmail_list_unread", "List unread Gmail inbox messages (subject, sender, date, snippet).", {
        "max_results": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
    }, [], _READONLY_ANN),
    _tool_spec("gmail_search", "Search Gmail using standard Gmail query syntax.", {
        "query": {"type": "string"},
        "max_results": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
    }, ["query"], _READONLY_ANN),
    _tool_spec("gmail_read_message", "Read a single Gmail message decoded as plain text.", {
        "message_id": {"type": "string"},
    }, ["message_id"], _READONLY_ANN),
    _tool_spec("calendar_list_today", "List today's Google Calendar events with local times and links.", {
        "timezone": {"type": "string", "default": "Asia/Kolkata"},
    }, [], _READONLY_ANN),
    _tool_spec("calendar_list_upcoming", "List upcoming Google Calendar events over the next N days.", {
        "days": {"type": "integer", "default": 7, "minimum": 1, "maximum": 60},
        "max_results": {"type": "integer", "default": 10, "minimum": 1, "maximum": 25},
    }, [], _READONLY_ANN),
    _tool_spec("gmail_create_draft", "Create a Gmail draft (mutating; requires user confirmation).", {
        "to": {"type": "string"},
        "subject": {"type": "string"},
        "body": {"type": "string"},
    }, ["to", "subject", "body"], _MUTATING_ANN),
    _tool_spec("gmail_send_email", "Send an email via Gmail (mutating; requires user confirmation).", {
        "to": {"type": "string"},
        "subject": {"type": "string"},
        "body": {"type": "string"},
    }, ["to", "subject", "body"], _MUTATING_ANN),
    _tool_spec("calendar_create_event", "Create a Google Calendar event (mutating; requires user confirmation).", {
        "summary": {"type": "string"},
        "start_iso": {"type": "string"},
        "end_iso": {"type": "string"},
        "description": {"type": "string", "default": ""},
    }, ["summary", "start_iso", "end_iso"], _MUTATING_ANN),
    _tool_spec("calendar_delete_event", "Delete a Google Calendar event by ID (mutating; requires user confirmation).", {
        "event_id": {"type": "string"},
    }, ["event_id"], _MUTATING_ANN),
]


class GoogleWorkspaceClient:
    """Minimal httpx-backed Gmail + Calendar client with automatic OAuth refresh."""

    def __init__(
        self,
        *,
        credentials_path: Optional[Path] = None,
        token_path: Optional[Path] = None,
        http_client: Optional[Any] = None,
        now_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.credentials_path = Path(
            credentials_path
            if credentials_path is not None
            else (os.environ.get("GOOGLE_CREDENTIALS_PATH") or DEFAULT_CREDENTIALS_PATH)
        )
        self.token_path = Path(
            token_path
            if token_path is not None
            else (os.environ.get("GOOGLE_TOKEN_PATH") or DEFAULT_TOKEN_PATH)
        )
        self._owns_client = http_client is None
        self._http = http_client if http_client is not None else httpx.Client(follow_redirects=False, timeout=15.0)
        self._now = now_fn or time.time

    def close(self) -> None:
        if self._owns_client:
            try:
                self._http.close()
            except Exception:
                pass

    def _load_token(self) -> Dict[str, Any]:
        if not self.token_path.exists():
            raise RuntimeError(
                f"Google OAuth token not found at {self.token_path}. "
                "Run: python mcp_servers/google_workspace_mcp.py --auth"
            )
        data = json.loads(self.token_path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or (not data.get("access_token") and not data.get("refresh_token")):
            raise RuntimeError("Invalid Google OAuth token file. Re-run --auth to authorize.")
        return data

    def _refresh_access_token(self, token: Dict[str, Any]) -> Dict[str, Any]:
        refresh_tok = str(token.get("refresh_token") or "").strip()
        if not refresh_tok:
            raise RuntimeError("Google OAuth access token expired and no refresh_token is saved. Re-run --auth.")
        cid, csec = _load_client_config(self.credentials_path)
        _validate_google_url(_TOKEN_ENDPOINT)
        resp = self._http.post(
            _TOKEN_ENDPOINT,
            data={
                "client_id": cid,
                "client_secret": csec,
                "refresh_token": refresh_tok,
                "grant_type": "refresh_token",
            },
            timeout=_TOKEN_HTTP_TIMEOUT,
        )
        if int(resp.status_code) >= 400:
            raise RuntimeError(f"Google OAuth token refresh failed (HTTP {resp.status_code}). Re-run --auth.")
        new_data = resp.json()
        if not new_data.get("access_token"):
            raise RuntimeError("Google OAuth token refresh response omitted access_token.")
        updated = dict(token)
        updated["access_token"] = str(new_data["access_token"])
        if new_data.get("refresh_token"):
            updated["refresh_token"] = str(new_data["refresh_token"])
        expires_in = float(new_data.get("expires_in") or 3600)
        updated["expires_at"] = self._now() + expires_in
        _atomic_write_json(self.token_path, updated)
        return updated

    def _get_valid_token(self) -> Dict[str, Any]:
        token = self._load_token()
        expires_at = float(token.get("expires_at") or 0)
        if not token.get("access_token") or (expires_at and self._now() >= expires_at - 60):
            token = self._refresh_access_token(token)
        return token

    def _request(self, method: str, url: str, *, params: Optional[Dict[str, Any]] = None, json_body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        _validate_google_url(url)
        token = self._get_valid_token()
        for attempt in range(2):
            headers = {"Authorization": f"Bearer {token['access_token']}"}
            resp = self._http.request(method, url, params=params, json=json_body, headers=headers)
            status = int(resp.status_code)
            if status == 401 and attempt == 0:
                token = self._refresh_access_token(token)
                continue
            if 300 <= status < 400:
                raise RuntimeError(f"Unexpected redirect from Google API (HTTP {status}).")
            if status >= 400:
                raise RuntimeError(f"Google API returned HTTP {status} for {method} request.")
            if status == 204 or not (resp.text or "").strip():
                return {}
            return resp.json()
        raise RuntimeError("Google API authentication failed after token refresh.")

    def _format_message_summary(self, msg_id: str) -> str:
        detail = self._request(
            "GET",
            f"{_GMAIL_API}/messages/{urllib.parse.quote(str(msg_id), safe='')}",
            params={"format": "metadata", "metadataHeaders": ["Subject", "From", "Date"]},
        )
        hm = _header_map((detail.get("payload") or {}).get("headers") or [])
        subj = _clean_api_text(hm.get("subject") or "") or "(no subject)"
        sender = _clean_api_text(hm.get("from") or "") or "unknown"
        date = _clean_api_text(hm.get("date") or "")
        snippet = _clean_api_text(detail.get("snippet") or "", max_len=160)
        return f"- [{msg_id}] {subj} | From: {sender} | {date}\n  {snippet}"

    def gmail_list_unread(self, max_results: int = 5) -> str:
        cap = max(1, min(int(max_results or 5), 20))
        data = self._request("GET", f"{_GMAIL_API}/messages", params={"q": "is:unread in:inbox", "maxResults": cap})
        items = list(data.get("messages") or [])
        if not items:
            return "No unread emails in your inbox."
        lines = [self._format_message_summary(str(m["id"])) for m in items if m.get("id")]
        return f"Unread inbox messages ({len(lines)}):\n" + "\n".join(lines)

    def gmail_search(self, query: str, max_results: int = 5) -> str:
        q = str(query or "").strip()
        if not q:
            raise ValueError("Search query cannot be empty.")
        cap = max(1, min(int(max_results or 5), 20))
        data = self._request("GET", f"{_GMAIL_API}/messages", params={"q": q, "maxResults": cap})
        items = list(data.get("messages") or [])
        if not items:
            return f"No Gmail messages matched '{q}'."
        lines = [self._format_message_summary(str(m["id"])) for m in items if m.get("id")]
        return f"Gmail matches for '{q}' ({len(lines)}):\n" + "\n".join(lines)

    def gmail_read_message(self, message_id: str) -> str:
        mid = str(message_id or "").strip()
        if not mid:
            raise ValueError("message_id is required.")
        data = self._request("GET", f"{_GMAIL_API}/messages/{urllib.parse.quote(mid, safe='')}", params={"format": "full"})
        hm = _header_map((data.get("payload") or {}).get("headers") or [])
        body_raw = _extract_gmail_body(data.get("payload") or {}) or str(data.get("snippet") or "")
        body = _clean_api_text(body_raw, multiline=True, max_len=_MAX_BODY_CHARS)
        subj = _clean_api_text(hm.get("subject") or "") or "(no subject)"
        sender = _clean_api_text(hm.get("from") or "") or "unknown"
        date = _clean_api_text(hm.get("date") or "")
        return f"Subject: {subj}\nFrom: {sender}\nDate: {date}\n\n{body}"

    def gmail_create_draft(self, to: str, subject: str, body: str) -> str:
        raw = _build_rfc2822_raw(to, subject, body)
        data = self._request("POST", f"{_GMAIL_API}/drafts", json_body={"message": {"raw": raw}})
        draft_id = str(data.get("id") or "created")
        return f"Draft created (id: {draft_id}) to {_strip_crlf(to)} with subject '{_strip_crlf(subject)}'."

    def gmail_send_email(self, to: str, subject: str, body: str) -> str:
        raw = _build_rfc2822_raw(to, subject, body)
        data = self._request("POST", f"{_GMAIL_API}/messages/send", json_body={"raw": raw})
        msg_id = str(data.get("id") or "sent")
        return f"Email sent (id: {msg_id}) to {_strip_crlf(to)}."

    def _format_event(self, ev: Dict[str, Any], tz: ZoneInfo) -> str:
        summary = _clean_api_text(ev.get("summary") or "") or "(untitled event)"
        ev_id = str(ev.get("id") or "")
        start = ev.get("start") or {}
        end = ev.get("end") or {}
        s_raw = str(start.get("dateTime") or start.get("date") or "")
        e_raw = str(end.get("dateTime") or end.get("date") or "")
        if "T" in s_raw:
            try:
                s_dt = datetime.fromisoformat(s_raw.replace("Z", "+00:00")).astimezone(tz)
                e_dt = datetime.fromisoformat(e_raw.replace("Z", "+00:00")).astimezone(tz) if "T" in e_raw else None
                when = f"{s_dt.strftime('%Y-%m-%d %H:%M')}" + (f"–{e_dt.strftime('%H:%M')}" if e_dt else "")
            except ValueError:
                when = s_raw
        else:
            when = f"{s_raw} (all day)"
        loc = _clean_api_text(ev.get("location") or ev.get("hangoutLink") or "")
        raw_desc = str(ev.get("description") or "")
        if "<" in raw_desc and ">" in raw_desc:
            raw_desc = _strip_html(raw_desc)
        desc = _clean_api_text(raw_desc, max_len=160)
        parts = [f"- [{ev_id}] {when}: {summary}"]
        if loc:
            parts.append(f" | {loc}")
        if desc:
            parts.append(f"\n  {desc}")
        return "".join(parts)

    def calendar_list_today(self, timezone_name: str = "Asia/Kolkata") -> str:
        tz = ZoneInfo(timezone_name or "Asia/Kolkata")
        now_local = datetime.fromtimestamp(self._now(), tz=tz)
        start_day = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        end_day = start_day + timedelta(days=1)
        data = self._request("GET", f"{_CALENDAR_API}/events", params={
            "timeMin": start_day.isoformat(),
            "timeMax": end_day.isoformat(),
            "singleEvents": "true",
            "orderBy": "startTime",
            "maxResults": 20,
        })
        items = list(data.get("items") or [])
        if not items:
            return f"No calendar events scheduled for today ({start_day.strftime('%Y-%m-%d')})."
        lines = [self._format_event(ev, tz) for ev in items if isinstance(ev, dict)]
        return f"Today's calendar ({start_day.strftime('%Y-%m-%d')}, {len(lines)} event(s)):\n" + "\n".join(lines)

    def calendar_list_upcoming(self, days: int = 7, max_results: int = 10, timezone_name: str = "Asia/Kolkata") -> str:
        d = max(1, min(int(days or 7), 60))
        cap = max(1, min(int(max_results or 10), 25))
        tz = ZoneInfo(timezone_name or "Asia/Kolkata")
        now_utc = datetime.fromtimestamp(self._now(), tz=timezone.utc)
        end_utc = now_utc + timedelta(days=d)
        data = self._request("GET", f"{_CALENDAR_API}/events", params={
            "timeMin": now_utc.isoformat(),
            "timeMax": end_utc.isoformat(),
            "singleEvents": "true",
            "orderBy": "startTime",
            "maxResults": cap,
        })
        items = list(data.get("items") or [])
        if not items:
            return f"No upcoming calendar events in the next {d} day(s)."
        lines = [self._format_event(ev, tz) for ev in items if isinstance(ev, dict)]
        return f"Upcoming calendar events (next {d} day(s), {len(lines)} event(s)):\n" + "\n".join(lines)

    def calendar_create_event(self, summary: str, start_iso: str, end_iso: str, description: str = "") -> str:
        title = str(summary or "").strip()
        if not title or not start_iso or not end_iso:
            raise ValueError("summary, start_iso, and end_iso are required.")
        body: Dict[str, Any] = {
            "summary": title,
            "start": {"dateTime": str(start_iso).strip()},
            "end": {"dateTime": str(end_iso).strip()},
        }
        if description:
            body["description"] = str(description)
        data = self._request("POST", f"{_CALENDAR_API}/events", json_body=body)
        return f"Calendar event created (id: {data.get('id') or 'created'}): {title} ({start_iso})."

    def calendar_delete_event(self, event_id: str) -> str:
        eid = str(event_id or "").strip()
        if not eid:
            raise ValueError("event_id is required.")
        self._request("DELETE", f"{_CALENDAR_API}/events/{urllib.parse.quote(eid, safe='')}")
        return f"Deleted calendar event '{eid}'."

    def dispatch_tool(self, name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
        a = args if isinstance(args, dict) else {}
        try:
            if name == "gmail_list_unread":
                return self.gmail_list_unread(int(a.get("max_results", 5))), False
            if name == "gmail_search":
                return self.gmail_search(str(a.get("query", "")), int(a.get("max_results", 5))), False
            if name == "gmail_read_message":
                return self.gmail_read_message(str(a.get("message_id", ""))), False
            if name == "calendar_list_today":
                return self.calendar_list_today(str(a.get("timezone", "Asia/Kolkata"))), False
            if name == "calendar_list_upcoming":
                return self.calendar_list_upcoming(int(a.get("days", 7)), int(a.get("max_results", 10))), False
            if name == "gmail_create_draft":
                return self.gmail_create_draft(str(a.get("to", "")), str(a.get("subject", "")), str(a.get("body", ""))), False
            if name == "gmail_send_email":
                return self.gmail_send_email(str(a.get("to", "")), str(a.get("subject", "")), str(a.get("body", ""))), False
            if name == "calendar_create_event":
                return self.calendar_create_event(str(a.get("summary", "")), str(a.get("start_iso", "")), str(a.get("end_iso", "")), str(a.get("description", ""))), False
            if name == "calendar_delete_event":
                return self.calendar_delete_event(str(a.get("event_id", ""))), False
            return f"Unknown Google Workspace tool: {name}", True
        except Exception as exc:
            return str(exc), True


def handle_jsonrpc_message(msg: Dict[str, Any], client: GoogleWorkspaceClient) -> Optional[Dict[str, Any]]:
    """Handle a single JSON-RPC 2.0 MCP message (returns None for notifications)."""
    method = str(msg.get("method") or "")
    msg_id = msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

    if msg_id is None:
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "friday-google-workspace", "version": "1.0.0"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS_CATALOG}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        text, is_err = client.dispatch_tool(tname, targs)
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"content": [{"type": "text", "text": text}], "isError": is_err},
        }
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def run_stdio_server(client: GoogleWorkspaceClient) -> int:
    try:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except ValueError as exc:
                err_resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
                sys.stdout.write(json.dumps(err_resp) + "\n")
                sys.stdout.flush()
                continue
            if not isinstance(msg, dict):
                continue
            resp = handle_jsonrpc_message(msg, client)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        _log_err(f"Fatal stdio loop error: {exc}")
        return 1
    finally:
        client.close()
    return 0


def _build_auth_url(cid: str, redirect_uri: str, state: str, challenge: str) -> str:
    return _AUTH_ENDPOINT + "?" + urllib.parse.urlencode({
        "client_id": cid,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(_SCOPES),
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    })


def _exchange_auth_code(
    *,
    cid: str,
    csec: str,
    code: str,
    verifier: str,
    redirect_uri: str,
    token_path: Path,
) -> None:
    _validate_google_url(_TOKEN_ENDPOINT)
    with httpx.Client(follow_redirects=False, timeout=_TOKEN_HTTP_TIMEOUT) as http_cli:
        resp = http_cli.post(_TOKEN_ENDPOINT, data={
            "client_id": cid,
            "client_secret": csec,
            "code": code,
            "code_verifier": verifier,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        })
    if int(resp.status_code) >= 400:
        raise RuntimeError(f"OAuth token exchange failed (HTTP {resp.status_code}).")
    tok = resp.json()
    saved = {
        "access_token": str(tok.get("access_token") or ""),
        "refresh_token": str(tok.get("refresh_token") or ""),
        "token_type": str(tok.get("token_type") or "Bearer"),
        "scope": str(tok.get("scope") or " ".join(_SCOPES)),
        "expires_at": time.time() + float(tok.get("expires_in") or 3600),
    }
    if not saved["access_token"]:
        raise RuntimeError("OAuth token exchange returned no access_token.")
    _atomic_write_json(token_path, saved)
    _log_err(f"[3/3] Saved OAuth token atomically to {token_path}")


def _wait_for_oauth_callback(
    server: http.server.HTTPServer,
    received: Dict[str, str],
    timeout_s: float = _OAUTH_CALLBACK_TIMEOUT_S,
) -> Dict[str, str]:
    """Poll handle_request() with 1s slices until 'code' or 'error' arrives (ignores /favicon.ico)."""
    server.timeout = 1.0
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        if received.get("code") or received.get("error"):
            return dict(received)
        server.handle_request()
    if received.get("code") or received.get("error"):
        return dict(received)
    raise RuntimeError(f"Timed out after {int(timeout_s)}s waiting for Google OAuth browser callback.")


def run_oauth_auth_flow(credentials_path: Path, token_path: Path, *, manual: bool = False) -> int:
    """One-time interactive desktop OAuth 2.0 consent flow with state + PKCE S256."""
    cid, csec, kind, uris = _load_client_meta(credentials_path)
    if kind == "web":
        _log_err(
            "WARNING: google_credentials.json is a 'web' OAuth client instead of 'installed' (Desktop App). "
            f"Dynamic 127.0.0.1 loopback ports require a Desktop App client JSON (configured redirect_uris: {uris})."
        )
    state = secrets.token_urlsafe(24)
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")

    if manual:
        redirect_uri = _MANUAL_REDIRECT_URI
        auth_url = _build_auth_url(cid, redirect_uri, state, challenge)
        _log_err("[1/3] Manual OAuth mode (no loopback listener). Open this URL in your browser:")
        _log_err(auth_url)
        webbrowser.open(auth_url)
        _log_err("After approving, copy the full redirected http://127.0.0.1:.../?code=... URL from your browser bar and paste it below:")
        pasted = sys.stdin.readline()
        code = extract_oauth_code_from_url(pasted, expected_state=state)
        _log_err("[2/3] Received callback from Google, exchanging authorization code at oauth2.googleapis.com...")
        _exchange_auth_code(cid=cid, csec=csec, code=code, verifier=verifier, redirect_uri=redirect_uri, token_path=token_path)
        return 0

    received: Dict[str, str] = {}

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = _parse_callback_query(self.path)
            if parsed is None:
                # Ignore /favicon.ico or preflight probes without terminating the auth flow.
                self.send_response(204)
                self.end_headers()
                return
            received.update(parsed)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"<html><body><h3>Authorization complete. You may close this window.</h3></body></html>")

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _CallbackHandler)
    port = int(server.server_address[1])
    redirect_uri = f"http://127.0.0.1:{port}/callback"
    try:
        auth_url = _build_auth_url(cid, redirect_uri, state, challenge)
        _log_err(f"[1/3] Listening on http://127.0.0.1:{port} (waiting up to {_OAUTH_CALLBACK_TIMEOUT_S}s for Google redirect...)")
        _log_err(f"If your browser does not open automatically, copy/open this URL:\n{auth_url}")
        webbrowser.open(auth_url)
        result = _wait_for_oauth_callback(server, received, timeout_s=_OAUTH_CALLBACK_TIMEOUT_S)
        if result.get("error"):
            raise RuntimeError(f"OAuth authorization denied: {result['error']}")
        if not secrets.compare_digest(result.get("state") or "", state):
            raise RuntimeError("OAuth state mismatch — aborting.")
        code = result.get("code") or ""
        if not code:
            raise RuntimeError("OAuth callback omitted authorization code.")
        _log_err("[2/3] Received callback from Google, exchanging authorization code at oauth2.googleapis.com...")
        _exchange_auth_code(cid=cid, csec=csec, code=code, verifier=verifier, redirect_uri=redirect_uri, token_path=token_path)
        return 0
    finally:
        server.server_close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Local Google Workspace stdio MCP server for Friday")
    parser.add_argument("--auth", action="store_true", help="Run one-time loopback OAuth 2.0 consent flow")
    parser.add_argument("--manual", action="store_true", help="Paste redirected localhost/?code=... URL manually (use with --auth)")
    args = parser.parse_args(argv)
    cred_path = Path(os.environ.get("GOOGLE_CREDENTIALS_PATH") or DEFAULT_CREDENTIALS_PATH)
    tok_path = Path(os.environ.get("GOOGLE_TOKEN_PATH") or DEFAULT_TOKEN_PATH)
    if args.auth or args.manual:
        try:
            return run_oauth_auth_flow(cred_path, tok_path, manual=bool(args.manual))
        except KeyboardInterrupt:
            _log_err("OAuth setup cancelled by user.")
            return 130
        except Exception as exc:
            _log_err(str(exc))
            return 1
    return run_stdio_server(GoogleWorkspaceClient(credentials_path=cred_path, token_path=tok_path))


if __name__ == "__main__":
    raise SystemExit(main())
