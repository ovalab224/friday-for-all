"""redactor.py - Pure-stdlib secret/OTP/Luhn-card redactor and bounded SQLite audit log.

Adapted from OpenUltron's ultron_safety.py (Apache License 2.0).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

HIDDEN = "[hidden]"
AUDIT_MAX_ROWS = 5000

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Private keys / certificates
    (
        re.compile(
            r"-----BEGIN[A-Z ]*PRIVATE KEY-----[\s\S]*?-----END[A-Z ]*PRIVATE KEY-----"
        ),
        HIDDEN,
    ),
    # Well-known API / service token formats
    (re.compile(r"\b(?:sk|rk|pk)-(?:proj-|ant-|or-v1-|live-|test-)?[A-Za-z0-9_\-]{12,}\b"), HIDDEN),
    (re.compile(r"\bnvapi-[A-Za-z0-9_\-]{12,}\b"), HIDDEN),
    (re.compile(r"\bgsk_[A-Za-z0-9_\-]{12,}\b"), HIDDEN),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), HIDDEN),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), HIDDEN),
    (re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"), HIDDEN),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), HIDDEN),
    (re.compile(r"\bAQ\.[A-Za-z0-9_\-]{20,}\b"), HIDDEN),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"), HIDDEN),
    # Telegram bot token: <digits>:<30+ base64/url chars>
    (re.compile(r"\b\d{8,12}:[A-Za-z0-9_\-]{30,}\b"), HIDDEN),
    # JWTs (three base64url segments)
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"), HIDDEN),
)

_LABELLED = re.compile(
    r"(?i)(password|passwd|pwd|pin|cvv|secret|api[_\s]?key|access[_\s]?token|auth[_\s]?token)"
    r"(\s*[:=]\s*|\s+is\s+)([\"']?)([^\s,;\"']{3,})\3"
)

_OTP = re.compile(
    r"(?is)\b(?:otp|verification code|security code|2fa(?: code)?|one[- ]time(?: password)?|login code|auth code|passcode)"
    r"\b[^0-9\n]{0,36}\b(\d{4,8})\b"
)

_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")

_ENV_IGNORE_KEYS = frozenset({
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "COMSPEC",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMFILES",
    "PSMODULEPATH",
    "VIRTUAL_ENV",
    "PYTHONPATH",
})
_ENV_KEY_SUFFIX = re.compile(r"(?:KEY|TOKEN|PASSWORD|PASSWD|SECRET|CREDENTIAL|AUTH)$", re.IGNORECASE)


def _luhn_ok(digits: str) -> bool:
    if len(digits) < 13 or len(digits) > 19 or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _scrub_card(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = re.sub(r"[ -]", "", raw)
    if _luhn_ok(digits):
        return HIDDEN
    return raw


def _live_env_secrets() -> list[str]:
    secrets: list[str] = []
    for k, v in os.environ.items():
        if not v or len(v) < 8:
            continue
        if k.upper() in _ENV_IGNORE_KEYS:
            continue
        if _ENV_KEY_SUFFIX.search(k):
            secrets.append(v)
    # Longest first to avoid partial prefix masking
    secrets.sort(key=len, reverse=True)
    return secrets


def redact(text: str) -> str:
    """Scrub API keys, tokens, labelled secrets, OTPs, Luhn-valid cards, and env secrets."""
    if not text:
        return "" if text is None else text

    out = str(text)
    for pat, repl in _PATTERNS:
        out = pat.sub(repl, out)

    out = _LABELLED.sub(lambda m: f"{m.group(1)}{m.group(2)}{HIDDEN}", out)
    out = _OTP.sub(
        lambda m: m.group(0)[: m.start(1) - m.start(0)] + HIDDEN + m.group(0)[m.end(1) - m.start(0) :],
        out,
    )
    out = _CARD.sub(_scrub_card, out)

    for sec in _live_env_secrets():
        if sec in out:
            out = out.replace(sec, HIDDEN)
    return out


def looks_secret(text: str) -> bool:
    """Return True if redact() modifies text (meaning a secret-like pattern matched)."""
    if not text:
        return False
    return redact(text) != str(text)


def redact_messages(messages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Return shallow-copied message dicts with text content scrubbed via redact()."""
    if not messages:
        return []
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            copy_msg = dict(msg)
            copy_msg["content"] = redact(msg["content"])
            cleaned.append(copy_msg)
        else:
            cleaned.append(msg)
    return cleaned


_AUDIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS action_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    ok INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_action_audit_created ON action_audit_log(created_at);
"""


class ActionAuditLog:
    """Bounded WAL SQLite action log that always scrubs args and results before persistence."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        conn: sqlite3.Connection | None = None,
        max_rows: int = AUDIT_MAX_ROWS,
    ) -> None:
        from knowledge_core.db import apply_pragmas, connect as db_connect

        self.db_path: str | Path = ":memory:" if str(db_path) == ":memory:" else Path(db_path)
        self._owns_conn = conn is None
        self.max_rows = max(1, int(max_rows))
        if conn is not None:
            self.conn = conn
            apply_pragmas(self.conn)
        else:
            self.conn = db_connect(self.db_path, row_factory=sqlite3.Row)
        self.conn.executescript(_AUDIT_SCHEMA)

    def record(self, tool_name: str, args: Any = None, result: Any = None, *, ok: bool = True) -> int:
        """Persist a redacted action entry and enforce the max_rows cap."""
        try:
            args_raw = json.dumps(args, ensure_ascii=False, default=str)
        except Exception:
            args_raw = str(args)
        try:
            res_raw = json.dumps(result, ensure_ascii=False, default=str)
        except Exception:
            res_raw = str(result)

        redacted_args = redact(args_raw)[:4000]
        redacted_res = redact(res_raw)[:4000]
        now = time.time()

        cur = self.conn.execute(
            "INSERT INTO action_audit_log (tool_name, args_json, result_json, ok, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (str(tool_name), redacted_args, redacted_res, 1 if ok else 0, now),
        )
        row_id = int(cur.lastrowid)
        # Keep strictly <= max_rows entries
        self.conn.execute(
            "DELETE FROM action_audit_log WHERE id NOT IN "
            "(SELECT id FROM action_audit_log ORDER BY id DESC LIMIT ?)",
            (self.max_rows,),
        )
        if self._owns_conn:
            self.conn.commit()
        return row_id

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM action_audit_log ORDER BY id DESC LIMIT ?",
            (max(1, int(limit)),),
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        if self._owns_conn and self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
