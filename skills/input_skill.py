"""skills/input_skill.py - Global Pure-Stdlib Unicode Typing Skill (Phase 13.2b).

Uses Win32 SendInput with KEYEVENTF_UNICODE (complete INPUT union matching
40-byte 64-bit / 28-byte 32-bit Windows ABI) and UTF-16LE code units so
dictated text types reliably without touching the user's clipboard.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as w
import platform
import re
from typing import Any, Callable, Dict, List, Optional

import needle

from window_focus_tracker import friendly_window_label, get_window_focus_tracker, is_sensitive_window_title


INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
VK_TAB = 0x09
VK_RETURN = 0x0D
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_ESCAPE = 0x1B
VK_DELETE = 0x2E
VK_LWIN = 0x5B
VK_F4 = 0x73
MAX_TYPE_CHARS = 4000

_MOD_MAP = {
    "ctrl": ("Ctrl", VK_CONTROL),
    "control": ("Ctrl", VK_CONTROL),
    "shift": ("Shift", VK_SHIFT),
    "alt": ("Alt", VK_MENU),
    "win": ("Win", VK_LWIN),
    "windows": ("Win", VK_LWIN),
}

_KEY_VK_MAP = {
    "tab": ("Tab", VK_TAB),
    "enter": ("Enter", VK_RETURN),
    "return": ("Enter", VK_RETURN),
    "esc": ("Esc", VK_ESCAPE),
    "escape": ("Esc", VK_ESCAPE),
    "del": ("Del", VK_DELETE),
    "delete": ("Del", VK_DELETE),
    **{f"f{i}": (f"F{i}", 0x6F + i) for i in range(1, 13)},
    **{chr(c).lower(): (chr(c).upper(), c) for c in range(ord("A"), ord("Z") + 1)},
    **{chr(c): (chr(c), c) for c in range(ord("0"), ord("9") + 1)},
}

_SAFE_HOTKEYS = frozenset({
    "Ctrl+T", "Ctrl+W", "Ctrl+L", "Ctrl+C", "Ctrl+V", "Ctrl+A", "Ctrl+Z",
    "Ctrl+Y", "Ctrl+S", "Ctrl+F", "Ctrl+N", "Ctrl+R", "Ctrl+Tab",
    "Ctrl+Shift+T", "Enter", "Esc", "Tab",
})

_DANGEROUS_HOTKEYS = frozenset({
    "Alt+F4", "Ctrl+Alt+Del", "Win+L", "Win+R", "Alt+Tab",
})

_AHK_CARET_RE = re.compile(r"^\^(\+?)([a-zA-Z])$")
_MOD_CHORD_RE = re.compile(
    r"^(?:ctrl|control|alt|shift|win|windows)(?:\s*\+\s*(?:ctrl|control|alt|shift|win|windows))*\s*\+\s*"
    r"(?:[a-zA-Z0-9]|tab|enter|return|esc|escape|del|delete|f(?:[1-9]|1[0-2]))$",
    re.IGNORECASE,
)

_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", w.LONG),
        ("dy", w.LONG),
        ("mouseData", w.DWORD),
        ("dwFlags", w.DWORD),
        ("time", w.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", w.WORD),
        ("wScan", w.WORD),
        ("dwFlags", w.DWORD),
        ("time", w.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", w.DWORD),
        ("wParamL", w.WORD),
        ("wParamH", w.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    """Exact Win32 INPUT struct (40 bytes on 64-bit Python, 28 bytes on 32-bit)."""

    _fields_ = [
        ("type", w.DWORD),
        ("u", _INPUT_UNION),
    ]


def build_key_events(text: str, *, press_enter: bool = False) -> List[INPUT]:
    """Encode text into paired Win32 KEYBDINPUT down/up events using UTF-16LE code units."""
    events: List[INPUT] = []
    for ch in text or "":
        if ch == "\r":
            continue
        if ch == "\n":
            for fl in (0, KEYEVENTF_KEYUP):
                events.append(INPUT(type=INPUT_KEYBOARD, u=_INPUT_UNION(ki=KEYBDINPUT(VK_RETURN, 0, fl, 0, 0))))
            continue
        if ch == "\t":
            for fl in (0, KEYEVENTF_KEYUP):
                events.append(INPUT(type=INPUT_KEYBOARD, u=_INPUT_UNION(ki=KEYBDINPUT(VK_TAB, 0, fl, 0, 0))))
            continue
        raw_u16 = ch.encode("utf-16-le")
        for idx in range(0, len(raw_u16), 2):
            unit = int.from_bytes(raw_u16[idx : idx + 2], "little")
            events.append(INPUT(type=INPUT_KEYBOARD, u=_INPUT_UNION(ki=KEYBDINPUT(0, unit, KEYEVENTF_UNICODE, 0, 0))))
            events.append(
                INPUT(
                    type=INPUT_KEYBOARD,
                    u=_INPUT_UNION(ki=KEYBDINPUT(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, 0)),
                )
            )
    if press_enter:
        for fl in (0, KEYEVENTF_KEYUP):
            events.append(INPUT(type=INPUT_KEYBOARD, u=_INPUT_UNION(ki=KEYBDINPUT(VK_RETURN, 0, fl, 0, 0))))
    return events


def _canonicalize_hotkey(raw: str) -> Optional[str]:
    """Normalize 'ctrl + shift + t' or '^+t' into canonical 'Ctrl+Shift+T' format."""
    s = (raw or "").strip()
    if not s:
        return None
    m_ahk = _AHK_CARET_RE.match(s)
    if m_ahk:
        shift_flag, key_ch = m_ahk.group(1), m_ahk.group(2).upper()
        return f"Ctrl+Shift+{key_ch}" if shift_flag else f"Ctrl+{key_ch}"
    low = s.lower()
    if low in _KEY_VK_MAP and low in ("enter", "return", "esc", "escape", "tab"):
        return _KEY_VK_MAP[low][0]
    if not _MOD_CHORD_RE.match(s):
        return None
    parts = [p.strip().lower() for p in s.split("+") if p.strip()]
    if len(parts) < 2:
        return None
    mods: List[str] = []
    for p in parts[:-1]:
        if p not in _MOD_MAP:
            return None
        name = _MOD_MAP[p][0]
        if name not in mods:
            mods.append(name)
    key_tok = parts[-1]
    if key_tok not in _KEY_VK_MAP:
        return None
    order = {"Ctrl": 0, "Alt": 1, "Shift": 2, "Win": 3}
    mods.sort(key=lambda m: order[m])
    return "+".join([*mods, _KEY_VK_MAP[key_tok][0]])


def detect_shortcut_notation(text: str) -> Optional[str]:
    """Detect strict AutoHotkey caret chords (^t, ^+t) or explicit modifier chords (Ctrl+T)."""
    clean = (text or "").strip()
    if not clean:
        return None
    if _AHK_CARET_RE.match(clean) or _MOD_CHORD_RE.match(clean):
        return _canonicalize_hotkey(clean)
    return None


def build_hotkey_events(combo: str) -> List[INPUT]:
    """Build Win32 virtual-key press/release chord events for a canonical hotkey string."""
    canon = _canonicalize_hotkey(combo)
    if not canon:
        return []
    parts = canon.split("+")
    vks: List[int] = []
    for p in parts[:-1]:
        entry = _MOD_MAP.get(p.lower())
        if not entry:
            return []
        vks.append(entry[1])
    key_entry = _KEY_VK_MAP.get(parts[-1].lower())
    if not key_entry:
        return []
    vks.append(key_entry[1])

    events: List[INPUT] = []
    for vk in vks:
        events.append(INPUT(type=INPUT_KEYBOARD, u=_INPUT_UNION(ki=KEYBDINPUT(vk, 0, 0, 0, 0))))
    for vk in reversed(vks):
        events.append(INPUT(type=INPUT_KEYBOARD, u=_INPUT_UNION(ki=KEYBDINPUT(vk, 0, KEYEVENTF_KEYUP, 0, 0))))
    return events


def _send_input_events(
    events: List[INPUT],
    *,
    send_input_fn: Optional[Callable[[int, Any, int], int]] = None,
) -> Dict[str, Any]:
    """Send encoded keystroke events via Win32 SendInput and validate injected event count."""
    if not events:
        return {"ok": False, "error": "No typeable text provided."}

    if send_input_fn is None:
        if platform.system() != "Windows":
            return {"ok": False, "error": "Direct keyboard typing is supported on Windows only."}
        send_input_fn = ctypes.windll.user32.SendInput

    total_sent = 0
    chunk_size = 64
    item_size = ctypes.sizeof(INPUT)
    for start in range(0, len(events), chunk_size):
        chunk = events[start : start + chunk_size]
        arr_type = INPUT * len(chunk)
        arr = arr_type(*chunk)
        sent = int(send_input_fn(len(chunk), ctypes.byref(arr), item_size))
        total_sent += sent
        if sent != len(chunk):
            return {
                "ok": False,
                "error": f"Keystroke injection blocked or incomplete ({total_sent}/{len(events)} events sent). Target window may be elevated.",
            }
    return {"ok": True, "events_sent": total_sent}


def _send_unicode_text(
    text: str,
    *,
    press_enter: bool = False,
    send_input_fn: Optional[Callable[[int, Any, int], int]] = None,
) -> Dict[str, Any]:
    """Send encoded UTF-16LE Unicode events via Win32 SendInput."""
    return _send_input_events(build_key_events(text, press_enter=press_enter), send_input_fn=send_input_fn)


def _send_hotkey_events(
    combo: str,
    *,
    send_input_fn: Optional[Callable[[int, Any, int], int]] = None,
) -> Dict[str, Any]:
    """Send virtual-key chord events via Win32 SendInput."""
    return _send_input_events(build_hotkey_events(combo), send_input_fn=send_input_fn)


def _type_into_specific_hwnd(
    hwnd: int,
    text: str,
    *,
    press_enter: bool = False,
    send_input_fn: Optional[Callable[[int, Any, int], int]] = None,
    allow_fallback: bool = False,
) -> Dict[str, Any]:
    tracker = get_window_focus_tracker()
    focus_res = tracker.focus_and_verify(hwnd, allow_fallback=allow_fallback)
    if not focus_res.get("ok"):
        return {
            "ok": False,
            "action": "type_text_into_window",
            "typed": False,
            "error": focus_res.get("error", "Could not safely focus target window."),
        }
    send_res = _send_unicode_text(text, press_enter=press_enter, send_input_fn=send_input_fn)
    if not send_res.get("ok"):
        return {
            "ok": False,
            "action": "type_text_into_window",
            "typed": False,
            "error": send_res.get("error", "Failed to send keystrokes."),
        }
    label = friendly_window_label(focus_res.get("title", ""), focus_res.get("process_name", ""))
    return {
        "ok": True,
        "action": "type_text_into_window",
        "typed": True,
        "target_window": label,
        "window_title": focus_res.get("title", ""),
        "chars": len(text),
        "press_enter": bool(press_enter),
        "summary": f"Typed that into {label}.",
    }


def _target_window_disambig_executor(candidate: Dict[str, Any], _context: Dict[str, Any]) -> Dict[str, Any]:
    payload = candidate.get("payload") or {}
    hwnd = int(payload.get("hwnd") or 0)
    text = str(payload.get("text") or "")
    press_enter = bool(payload.get("press_enter", False))
    if not hwnd or not text:
        return {"ok": False, "action": "type_text_into_window", "error": "Missing target window or text payload."}
    return _type_into_specific_hwnd(hwnd, text, press_enter=press_enter)


try:
    from disambiguation_manager import register_executor
    register_executor("target_window", _target_window_disambig_executor)
except Exception:
    pass


_KNOWN_WRITE_APPS = (
    "microsoft word",
    "google chrome",
    "microsoft edge",
    "visual studio code",
    "vs code",
    "notepad",
    "word",
    "chrome",
    "edge",
    "vscode",
    "code",
    "terminal",
    "powershell",
    "cmd",
    "whatsapp",
)

_WRITE_APP_ALT = "|".join(re.escape(a) for a in _KNOWN_WRITE_APPS)

_WRITE_EXCLUDED_RE = re.compile(
    r"\b(?:clipboard|second\s+brain|verified\s+fact|memory|memories|reminder|reminders|staged\s+research)\b"
    r"|^(?:write|type|dictate)\s+of\b"
    r"|^(?:write|type)\s+(?:about|how|why|what|when|where|who)\b"
    r"|^(?:write|type)\s+(?:a|an)\s+(?:[a-z]+\s+){0,2}"
    r"(?:python|javascript|typescript|java|c\+\+|rust|go|html|css|sql|bash|powershell|script|code|"
    r"function|class|program|poem|story|essay|email|letter|message|summary|blog|article|report|"
    r"query|regex|note|document|plan|list|joke|song|tweet|paragraph|bio|resume|caption|review|"
    r"draft|reply|response|outline|headline|slogan|haiku|speech)\b"
    r"|^(?:write|type)\s+me\s+(?:a|an|some|the)\b"
    r"|^(?:write|type)\s+some\s+(?:code|python|javascript|sql|notes|ideas|examples|text|poems|stories)\b"
    r"|^(?:write|type)\s+(?:python|javascript|typescript|sql|html|css|bash|powershell|code|script|"
    r"poetry|notes|regex|json|yaml|xml|markdown)\b",
    re.IGNORECASE,
)

_WRITE_PROMPT_RE = re.compile(
    rf"^(?:write|type|dictate)(?:\s+something)?"
    rf"(?:\s+(?:in|into)\s+(?P<app>{_WRITE_APP_ALT}))?"
    rf"(?P<enter>\s+and\s+(?:press|hit)\s+enter)?[.!?]*$",
    re.IGNORECASE,
)

_WRITE_DIRECT_RE = re.compile(
    r"^(?:write|type|dictate)(?:\s+(?:this|that)\s*:|\s*:|\s+)(?P<body>.+)$",
    re.IGNORECASE | re.DOTALL,
)

_TRAILING_ENTER_RE = re.compile(r"\s+and\s+(?:press|hit)\s+enter[.!?]*$", re.IGNORECASE)
_TRAILING_APP_RE = re.compile(rf"\s+(?:in|into)\s+(?P<app>{_WRITE_APP_ALT})[.!?]*$", re.IGNORECASE)


def _strip_input_leads(command: str) -> str:
    try:
        from chrome_profiles import _strip_polite_leads
        return _strip_polite_leads(command)
    except Exception:
        return re.sub(r"^please\s+", "", (command or "").strip(), flags=re.IGNORECASE).strip()


def parse_hotkey_intent(command: str) -> Optional[Dict[str, Any]]:
    """Parse common safe browser/desktop hotkey commands without matching arbitrary prose."""
    stripped = _strip_input_leads((command or "").strip().rstrip(".!?"))
    if not stripped:
        return None
    target_app = ""
    m_app = _TRAILING_APP_RE.search(stripped)
    if m_app and m_app.start() > 0:
        target_app = m_app.group("app").strip().lower()
        stripped = stripped[: m_app.start()].rstrip()
    low = stripped.lower()
    if re.match(r"^(?:open\s+(?:a\s+)?new\s+tab|new\s+tab)$", low):
        return {"hotkey": "Ctrl+T", "target_app": target_app}
    if re.match(r"^close\s+(?:this\s+|the\s+|current\s+)?tab$", low):
        return {"hotkey": "Ctrl+W", "target_app": target_app}
    if re.match(r"^reopen\s+(?:the\s+)?(?:last\s+|closed\s+)?tab$", low):
        return {"hotkey": "Ctrl+Shift+T", "target_app": target_app}
    if re.match(r"^(?:focus|select|go\s+to)\s+(?:the\s+)?(?:address|url|search)\s+bar$", low):
        return {"hotkey": "Ctrl+L", "target_app": target_app}
    m_press = re.match(r"^(?:press|hit)\s+(.+)$", stripped, re.IGNORECASE)
    if m_press:
        raw_combo = m_press.group(1).strip()
        # Normalize space-separated chords like "ctrl t" or "ctrl shift t" or "alt f4"
        if "+" not in raw_combo:
            toks = raw_combo.split()
            if len(toks) >= 2 and all(t.lower() in _MOD_MAP for t in toks[:-1]):
                raw_combo = "+".join(toks)
        canon = _canonicalize_hotkey(raw_combo)
        if canon:
            return {"hotkey": canon, "target_app": target_app}
    return None


def send_hotkey_into_window(
    hotkey: str,
    target_app: str = "",
    *,
    preferred_hwnd: Optional[int] = None,
    send_input_fn: Optional[Callable[[int, Any, int], int]] = None,
) -> Dict[str, Any]:
    """Send an allowlisted virtual-key chord into the target window with safety checks."""
    canon = _canonicalize_hotkey(hotkey)
    if not canon:
        return {"ok": False, "action": "send_hotkey_into_window", "hotkey_sent": False, "error": f"Unsupported shortcut '{hotkey}'."}
    if canon in _DANGEROUS_HOTKEYS:
        return {
            "ok": False,
            "action": "send_hotkey_into_window",
            "hotkey_sent": False,
            "blocked_hotkey": True,
            "error": f"Blocked dangerous shortcut '{canon}' without explicit confirmation.",
        }
    if canon not in _SAFE_HOTKEYS:
        return {
            "ok": False,
            "action": "send_hotkey_into_window",
            "hotkey_sent": False,
            "blocked_hotkey": True,
            "error": f"Shortcut '{canon}' is not in the safe hotkey allowlist.",
        }

    tracker = get_window_focus_tracker()
    resolved = tracker.resolve_target_window(target_app=target_app, preferred_hwnd=preferred_hwnd)
    if not resolved.get("ok"):
        return {
            "ok": False,
            "action": "send_hotkey_into_window",
            "hotkey_sent": False,
            "error": resolved.get("error", "No valid target window found."),
        }
    if resolved.get("multiple"):
        win = resolved["matches"][0]
    else:
        win = resolved["window"]

    if tracker.is_self_window(win["hwnd"], win.get("title"), win.get("pid")):
        return {
            "ok": False,
            "action": "send_hotkey_into_window",
            "hotkey_sent": False,
            "error": "Blocked sending shortcut to Friday's own window. Please focus another app first.",
        }
    if is_sensitive_window_title(win.get("title", "")):
        return {
            "ok": False,
            "action": "send_hotkey_into_window",
            "hotkey_sent": False,
            "error": "Blocked sending shortcut to a sensitive security or password window.",
        }

    focus_res = tracker.focus_and_verify(int(win["hwnd"]), allow_fallback=not bool((target_app or "").strip()))
    if not focus_res.get("ok"):
        return {
            "ok": False,
            "action": "send_hotkey_into_window",
            "hotkey_sent": False,
            "error": focus_res.get("error", "Could not safely focus target window."),
        }
    send_res = _send_hotkey_events(canon, send_input_fn=send_input_fn)
    if not send_res.get("ok"):
        return {
            "ok": False,
            "action": "send_hotkey_into_window",
            "hotkey_sent": False,
            "error": send_res.get("error", "Failed to send shortcut."),
        }
    label = friendly_window_label(focus_res.get("title", ""), focus_res.get("process_name", ""))
    return {
        "ok": True,
        "action": "send_hotkey_into_window",
        "hotkey_sent": True,
        "hotkey": canon,
        "target_window": label,
        "window_title": focus_res.get("title", ""),
        "summary": f"Pressed {canon} in {label}.",
    }


def parse_write_text_intent(command: str) -> Optional[Dict[str, Any]]:
    """Parse explicit literal write/type/dictate requests without hijacking generative prompts."""
    raw = (command or "").strip()
    if not raw:
        return None
    stripped = _strip_input_leads(raw)
    if not stripped:
        return None
    if not re.match(r"^(?:write|type|dictate)(?:\b|$)", stripped, re.IGNORECASE):
        return None
    if _WRITE_EXCLUDED_RE.search(stripped):
        return None

    m_prompt = _WRITE_PROMPT_RE.match(stripped)
    if m_prompt:
        return {
            "mode": "prompt",
            "target_app": (m_prompt.group("app") or "").strip().lower(),
            "press_enter": bool(m_prompt.group("enter")),
        }

    m_direct = _WRITE_DIRECT_RE.match(stripped)
    if not m_direct:
        return None

    body = m_direct.group("body").strip()
    if not body:
        return None

    press_enter = False
    target_app = ""

    # Peel trailing "and press/hit enter" and "in/into <known_app>" only outside wrapping quotes.
    def _is_quoted(s: str) -> bool:
        return len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'")

    if not _is_quoted(body):
        m_enter = _TRAILING_ENTER_RE.search(body)
        if m_enter:
            press_enter = True
            body = body[: m_enter.start()].rstrip()
        if body and not _is_quoted(body):
            m_app = _TRAILING_APP_RE.search(body)
            if m_app and m_app.start() > 0:
                target_app = m_app.group("app").strip().lower()
                body = body[: m_app.start()].rstrip()

    if _is_quoted(body):
        body = body[1:-1]
    if not body:
        return None

    return {
        "mode": "direct",
        "text": body,
        "target_app": target_app,
        "press_enter": press_enter,
    }


def type_text_into_window_with_hwnd(
    text: str,
    target_app: str = "",
    press_enter: bool = False,
    preferred_hwnd: Optional[int] = None,
) -> Dict[str, Any]:
    """Internal helper honoring a pinned WRITE_TEXT HWND with graceful stale-HWND fallback."""
    raw_text = "" if text is None else str(text)
    if not raw_text:
        return {"ok": False, "action": "type_text_into_window", "typed": False, "error": "Text to type cannot be empty."}
    if len(raw_text) > MAX_TYPE_CHARS:
        return {
            "ok": False,
            "action": "type_text_into_window",
            "typed": False,
            "error": f"Text exceeds the {MAX_TYPE_CHARS}-character safety limit.",
        }

    # Intercept literal AutoHotkey (^t, ^+t) or modifier chord strings (Ctrl+T) rather than typing them.
    shortcut_combo = detect_shortcut_notation(raw_text)
    if shortcut_combo is not None:
        return send_hotkey_into_window(shortcut_combo, target_app=target_app, preferred_hwnd=preferred_hwnd)

    tracker = get_window_focus_tracker()
    resolved = tracker.resolve_target_window(target_app=target_app, preferred_hwnd=preferred_hwnd)
    if not resolved.get("ok"):
        return {
            "ok": False,
            "action": "type_text_into_window",
            "typed": False,
            "error": resolved.get("error", "No valid target window found."),
        }

    if resolved.get("multiple"):
        matches = list(resolved.get("matches") or [])
        candidates = [
            {
                "id": str(m["hwnd"]),
                "label": m["title"],
                "display_hint": friendly_window_label(m["title"], m.get("process_name", "")),
                "aliases": [m["title"], friendly_window_label(m["title"], m.get("process_name", ""))],
                "payload": {
                    "hwnd": m["hwnd"],
                    "title": m["title"],
                    "text": raw_text,
                    "press_enter": bool(press_enter),
                },
            }
            for m in matches
        ]
        return {
            "ok": True,
            "needs_disambiguation": True,
            "domain": "target_window",
            "executor": "target_window",
            "prompt_title": "Which window would you like me to type into, sir?",
            "candidates": candidates,
        }

    win = resolved["window"]
    if tracker.is_self_window(win["hwnd"], win.get("title"), win.get("pid")):
        return {
            "ok": False,
            "action": "type_text_into_window",
            "typed": False,
            "error": "Blocked typing into Friday's own window. Please focus another app first.",
        }
    if is_sensitive_window_title(win.get("title", "")):
        return {
            "ok": False,
            "action": "type_text_into_window",
            "typed": False,
            "error": "Blocked typing into a sensitive security or password window.",
        }

    return _type_into_specific_hwnd(
        int(win["hwnd"]),
        raw_text,
        press_enter=bool(press_enter),
        allow_fallback=not bool((target_app or "").strip()),
    )


@needle.tool
def type_text_into_window(text: str, target_app: str = "", press_enter: bool = False) -> Dict[str, Any]:
    """Type literal text into the active or named desktop window without using the clipboard.

    Args:
        text: literal text to type verbatim.
        target_app: optional target window name (e.g. notepad, word, chrome, vscode).
        press_enter: press Enter after typing (default False).
    """
    return type_text_into_window_with_hwnd(text=text, target_app=target_app, press_enter=press_enter)
