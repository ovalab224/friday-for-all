"""chrome_profiles.py - Privacy-Safe Multi-Profile Chrome Discovery & Launcher (Phase 13.2a).

Reads %LOCALAPPDATA%/Google/Chrome/User Data/Local State (strictly test-isolated
when running under unittest/pytest unless an explicit path is passed), tracks
Friday's own Chrome launch recency under model/memory/chrome_recency.json,
and delegates disambiguation & narrowing cleanly to DisambiguationManager.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from disambiguation_manager import (
    extract_email_first_word,
    format_candidate_lines,
    match_candidates,
    normalize_candidate,
)
from urllib.parse import urlparse

try:
    import winreg
except ImportError:
    winreg = None  # type: ignore[assignment]


PROJECT_ROOT = Path(__file__).parent.resolve()
DEFAULT_RECENCY_PATH = PROJECT_ROOT / "model" / "memory" / "chrome_recency.json"
DEFAULT_LOCAL_STATE_PATH = (
    Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "User Data" / "Local State"
)

_RECENCY_LOCK = threading.RLock()
CHROME_CHAIN_WAIT_S = 0.8

_CHROME_UNSAFE_SCHEME_RE = re.compile(
    r"^(?:file|javascript|data|chrome|edge|about|vbscript|blob|view-source):",
    re.IGNORECASE,
)


def _unwrap_url_token(raw_url: str) -> str:
    clean = (raw_url or "").strip().rstrip(".,;!?")
    while len(clean) >= 2 and (
        (clean[0] == "[" and clean[-1] == "]")
        or (clean[0] == "<" and clean[-1] == ">")
        or (clean[0] == "(" and clean[-1] == ")")
        or (clean[0] == clean[-1] and clean[0] in ('"', "'"))
    ):
        clean = clean[1:-1].strip()
    return clean


def validate_chrome_url(raw_url: str) -> tuple[Optional[str], Optional[str]]:
    """Allow http/https URLs and normalize bare domains; block javascript:/file:/unsafe schemes."""
    clean = _unwrap_url_token(raw_url)
    if not clean:
        return None, "URL cannot be empty."
    if any(ch.isspace() for ch in clean):
        return None, "URL cannot contain spaces."

    if "://" in clean:
        candidate = clean
    elif _CHROME_UNSAFE_SCHEME_RE.match(clean):
        scheme = clean.split(":", 1)[0].lower()
        return None, f"Blocked unsafe URL scheme '{scheme}' (only http/https allowed)."
    elif ":" in clean and not re.match(r"^[a-zA-Z0-9.\-]+:\d+(?:/.*)?$", clean):
        scheme = clean.split(":", 1)[0].lower()
        return None, f"Blocked unsafe URL scheme '{scheme}' (only http/https allowed)."
    else:
        candidate = f"https://{clean}"

    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return None, f"Blocked unsafe URL scheme '{parsed.scheme or 'missing'}' (only http/https allowed)."
    return candidate, None


def _is_test_env() -> bool:
    return ("unittest" in sys.modules) or bool(os.environ.get("PYTEST_CURRENT_TEST"))


def _resolve_local_state_path(local_state_path: Optional[str | Path] = None) -> Optional[Path]:
    if local_state_path is not None:
        return Path(local_state_path)
    if _is_test_env():
        return None
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if not local_app:
        return None
    return Path(local_app) / "Google" / "Chrome" / "User Data" / "Local State"


def _resolve_recency_path(recency_path: Optional[str | Path] = None) -> Optional[Path]:
    if recency_path is not None:
        return Path(recency_path)
    if _is_test_env():
        return None
    return DEFAULT_RECENCY_PATH


def _load_recency_state(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_recency_state(path: Optional[Path], state: Dict[str, Any]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def update_chrome_recency(
    profile_dir: str,
    *,
    recency_path: Optional[str | Path] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Update Friday's local Chrome recency log while preserving default_profile_dir."""
    target = _resolve_recency_path(recency_path)
    if target is None or not profile_dir:
        return {}
    with _RECENCY_LOCK:
        state = _load_recency_state(target)
        old_last = str(state.get("last_opened_dir") or "").strip()
        old_prev = str(state.get("previous_opened_dir") or "").strip()
        default_dir = str(state.get("default_profile_dir") or "").strip()
        profiles = dict(state.get("profiles") or {})

        ts = float(now_ts if now_ts is not None else time.time())
        new_prev = old_last if (old_last and old_last != profile_dir) else old_prev
        profiles[profile_dir] = ts
        new_state: Dict[str, Any] = {
            "last_opened_dir": profile_dir,
            "previous_opened_dir": new_prev,
            "profiles": profiles,
        }
        if default_dir:
            new_state["default_profile_dir"] = default_dir
        _save_recency_state(target, new_state)
        return new_state


def apply_default_chrome_profile(
    candidate: Dict[str, Any] | str,
    *,
    recency_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Persist default_profile_dir inside chrome_recency.json without altering recency counters."""
    if isinstance(candidate, dict):
        payload = candidate.get("payload") or {}
        profile_dir = str(payload.get("profile_dir") or candidate.get("id") or "").strip()
        profile_name = str(payload.get("profile_name") or candidate.get("label") or profile_dir).strip()
    else:
        profile_dir = str(candidate or "").strip()
        profile_name = profile_dir

    if not profile_dir:
        return {"ok": False, "handled": True, "action": "set_default_chrome_profile", "error": "Invalid Chrome profile."}

    target = _resolve_recency_path(recency_path)
    with _RECENCY_LOCK:
        if target is not None:
            state = _load_recency_state(target)
            state["default_profile_dir"] = profile_dir
            if "profiles" not in state or not isinstance(state.get("profiles"), dict):
                state["profiles"] = {}
            _save_recency_state(target, state)

    return {
        "ok": True,
        "handled": True,
        "action": "set_default_chrome_profile",
        "profile_dir": profile_dir,
        "profile_name": profile_name,
        "summary": f"Set {profile_name} as your default Chrome profile.",
    }


def set_default_chrome_profile(
    query: str = "",
    *,
    local_state_path: Optional[str | Path] = None,
    recency_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Set Friday's default Chrome profile locally via existing matcher or narrowed disambiguation."""
    profiles = discover_chrome_profiles(local_state_path=local_state_path, recency_path=recency_path)
    if not profiles:
        return {"ok": False, "handled": False, "error": "No Chrome profiles found on this device."}

    ctx = {"recency_path": str(recency_path) if recency_path is not None else None}
    q = (query or "").strip()
    if not q:
        prompt_title = "Which Chrome profile should I set as your default, sir?"
        listed = format_candidate_lines(profiles)
        return {
            "ok": True,
            "handled": True,
            "needs_disambiguation": True,
            "domain": "chrome_set_default",
            "executor": "chrome_set_default",
            "candidates": profiles,
            "context": ctx,
            "prompt_title": prompt_title,
            "summary": f"{listed}\n{prompt_title}",
        }

    match = match_candidates(q, profiles)
    kind = match.get("kind")
    if kind == "selected":
        return apply_default_chrome_profile(match["candidate"], recency_path=recency_path)

    if kind == "multiple":
        narrowed = list(match["matches"])
        prompt_title = "Which Chrome profile should I set as your default, sir?"
        intro = f"Multiple Chrome profiles matched '{q}':"
        listed = format_candidate_lines(narrowed)
        return {
            "ok": True,
            "handled": True,
            "needs_disambiguation": True,
            "domain": "chrome_set_default",
            "executor": "chrome_set_default",
            "candidates": narrowed,
            "context": ctx,
            "intro": intro,
            "prompt_title": prompt_title,
            "summary": f"{intro}\n{listed}\n{prompt_title}",
        }

    prompt_title = "Which Chrome profile should I set as your default, sir?"
    intro = f"No Chrome profile matched '{q}'. Here are your available profiles:"
    listed = format_candidate_lines(profiles)
    return {
        "ok": True,
        "handled": True,
        "needs_disambiguation": True,
        "domain": "chrome_set_default",
        "executor": "chrome_set_default",
        "candidates": profiles,
        "context": ctx,
        "intro": intro,
        "prompt_title": prompt_title,
        "summary": f"{intro}\n{listed}\n{prompt_title}",
    }


def clear_default_chrome_profile(
    *,
    recency_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Clear the configured default Chrome profile in chrome_recency.json."""
    target = _resolve_recency_path(recency_path)
    with _RECENCY_LOCK:
        if target is not None and target.exists():
            state = _load_recency_state(target)
            state.pop("default_profile_dir", None)
            _save_recency_state(target, state)
    return {
        "ok": True,
        "handled": True,
        "action": "clear_default_chrome_profile",
        "summary": "Cleared your default Chrome profile.",
    }


def _day1_recency_order(
    prof_block: Dict[str, Any],
    info_cache: Dict[str, Any],
    valid_dirs: set[str],
) -> tuple[str, str]:
    """Infer (most_recent_dir, previous_dir) from Chrome Local State when recency.json is empty."""
    ordered: List[str] = []
    last_used = str(prof_block.get("last_used") or "").strip()
    if last_used and last_used in valid_dirs:
        ordered.append(last_used)

    # Active profiles in Chrome Local State plus descending active_time fallback
    active_list = prof_block.get("last_active_profiles") or []
    if isinstance(active_list, list):
        for pdir in reversed(active_list):
            pstr = str(pdir or "").strip()
            if pstr in valid_dirs and pstr not in ordered:
                ordered.append(pstr)

    by_time = sorted(
        (
            (float((info_cache.get(d) or {}).get("active_time") or 0.0), d)
            for d in valid_dirs
            if d not in ordered
        ),
        key=lambda item: (-item[0], item[1]),
    )
    for _ts, d in by_time:
        ordered.append(d)

    most_recent = ordered[0] if ordered else ""
    previous = ordered[1] if len(ordered) >= 2 else most_recent
    return most_recent, previous


def discover_chrome_profiles(
    *,
    local_state_path: Optional[str | Path] = None,
    recency_path: Optional[str | Path] = None,
) -> List[Dict[str, Any]]:
    """Read Chrome Local State safely and return normalized disambiguation candidates."""
    state_file = _resolve_local_state_path(local_state_path)
    if state_file is None or not state_file.exists():
        return []
    try:
        raw = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, dict):
        return []

    prof_block = raw.get("profile") or {}
    info_cache = prof_block.get("info_cache") or {}
    if not isinstance(info_cache, dict) or not info_cache:
        return []

    # Filter out virtual/ephemeral profiles
    valid_entries: Dict[str, Dict[str, Any]] = {}
    for pdir, entry in info_cache.items():
        if not isinstance(entry, dict):
            continue
        if pdir in ("System Profile", "Guest Profile") or entry.get("is_ephemeral"):
            continue
        valid_entries[str(pdir)] = entry
    if not valid_entries:
        return []

    # Ordering: profile.profiles_order first, then remaining dirs sorted
    raw_order = prof_block.get("profiles_order") or []
    ordered_dirs: List[str] = []
    if isinstance(raw_order, list):
        for d in raw_order:
            ds = str(d)
            if ds in valid_entries and ds not in ordered_dirs:
                ordered_dirs.append(ds)
    for d in sorted(valid_entries.keys(), key=lambda x: (0 if x == "Default" else 1, x)):
        if d not in ordered_dirs:
            ordered_dirs.append(d)

    rec_state = _load_recency_state(_resolve_recency_path(recency_path))
    rec_times = rec_state.get("profiles") or {}
    default_dir = str(rec_state.get("default_profile_dir") or "").strip()
    last_dir = str(rec_state.get("last_opened_dir") or "").strip()
    prev_dir = str(rec_state.get("previous_opened_dir") or "").strip()
    if not last_dir or last_dir not in valid_entries:
        last_dir, day1_prev = _day1_recency_order(prof_block, valid_entries, set(valid_entries.keys()))
        if not prev_dir or prev_dir not in valid_entries or prev_dir == last_dir:
            prev_dir = day1_prev
    elif not prev_dir or prev_dir not in valid_entries or prev_dir == last_dir:
        _, day1_prev = _day1_recency_order(prof_block, valid_entries, set(valid_entries.keys()))
        prev_dir = day1_prev if day1_prev != last_dir else last_dir

    # Count raw labels so duplicate display labels always show distinguishing hint
    label_counts: Dict[str, int] = {}
    for d in ordered_dirs:
        e = valid_entries[d]
        lbl = str(e.get("name") or e.get("gaia_name") or d).strip().lower()
        label_counts[lbl] = label_counts.get(lbl, 0) + 1

    candidates: List[Dict[str, Any]] = []
    for pdir in ordered_dirs:
        entry = valid_entries[pdir]
        disp_name = str(entry.get("name") or entry.get("gaia_name") or entry.get("gaia_given_name") or pdir).strip()
        gaia_name = str(entry.get("gaia_name") or "").strip()
        gaia_given = str(entry.get("gaia_given_name") or "").strip()
        shortcut_name = str(entry.get("shortcut_name") or "").strip()
        email_raw = str(entry.get("user_name") or "").strip()
        email_local = email_raw.split("@", 1)[0].strip() if "@" in email_raw else email_raw
        email_fw = extract_email_first_word(email_local)

        # Privacy-clean hint: local-part before '@' (never raw email domain), else directory fallback on duplicate labels
        if email_local and email_local.lower() != disp_name.lower():
            hint = email_local
        elif gaia_name and gaia_name.lower() != disp_name.lower():
            hint = gaia_name
        elif label_counts.get(disp_name.lower(), 0) > 1 or disp_name == pdir:
            hint = pdir
        else:
            hint = email_local or ""

        aliases = []
        for tok in (pdir, disp_name, gaia_name, gaia_given, shortcut_name, email_local, email_fw):
            t_clean = str(tok or "").strip()
            if t_clean and t_clean not in aliases:
                aliases.append(t_clean)

        chrome_active = float(entry.get("active_time") or 0.0)
        raw_rec = rec_times.get(pdir)
        if isinstance(raw_rec, dict):
            rec_ts = float(raw_rec.get("last_used_at") or raw_rec.get("timestamp") or 0.0)
        else:
            rec_ts = float(raw_rec or 0.0)
        effective_ts = rec_ts if rec_ts > 0 else chrome_active
        if pdir == last_dir:
            effective_ts = max(effective_ts, time.time() if rec_ts == 0 else rec_ts, 1.0)

        candidates.append(
            normalize_candidate({
                "id": pdir,
                "label": disp_name,
                "display_hint": hint,
                "aliases": aliases,
                "email_first_word": email_fw,
                "last_used_at": effective_ts,
                "is_previous": (pdir == prev_dir and len(ordered_dirs) >= 2) or (len(ordered_dirs) == 1 and pdir == last_dir),
                "payload": {
                    "profile_dir": pdir,
                    "profile_name": disp_name,
                    "email_local": email_local,
                    "is_most_recent": pdir == last_dir,
                    "is_default": bool(default_dir and pdir == default_dir),
                },
            })
        )
    return candidates


def find_chrome_executable() -> Optional[str]:
    """Locate Google Chrome executable across PATH, App Paths registry, and standard folders."""
    for cmd_name in ("chrome", "chrome.exe", "google-chrome"):
        w = shutil.which(cmd_name)
        if w:
            return w

    if platform.system() == "Windows":
        if winreg:
            for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                try:
                    with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe") as key:
                        val, _ = winreg.QueryValueEx(key, "")
                        if val and os.path.exists(str(val).strip('"')):
                            return str(val).strip('"')
                except OSError:
                    pass
        for candidate in (
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        ):
            if candidate.exists():
                return str(candidate)
    return None


def launch_chrome_profile(
    candidate: Dict[str, Any] | str,
    *,
    chrome_exe: Optional[str] = None,
    popen_fn: Optional[Callable[..., Any]] = None,
    recency_path: Optional[str | Path] = None,
    url: str = "",
) -> Dict[str, Any]:
    """Launch Chrome with --profile-directory=<dir> (and optional http/https URL) and update recency."""
    if isinstance(candidate, dict):
        payload = candidate.get("payload") or {}
        profile_dir = str(payload.get("profile_dir") or candidate.get("id") or "Default").strip()
        profile_name = str(payload.get("profile_name") or candidate.get("label") or profile_dir).strip()
    else:
        profile_dir = str(candidate or "Default").strip()
        profile_name = profile_dir

    safe_url = ""
    if (url or "").strip():
        safe_url, err = validate_chrome_url(url)
        if err or not safe_url:
            return {
                "ok": False,
                "action": "open_chrome_profile",
                "opened": f"Chrome ({profile_name})",
                "error": err or "Unsafe URL.",
            }

    exe = chrome_exe or find_chrome_executable()
    if not exe:
        return {"ok": False, "opened": f"Chrome ({profile_name})", "error": "Google Chrome executable not found."}

    cmd = [exe, f"--profile-directory={profile_dir}"]
    if safe_url:
        cmd.append(safe_url)
    launcher = popen_fn or subprocess.Popen
    launcher(cmd)
    update_chrome_recency(profile_dir, recency_path=recency_path)
    try:
        from window_focus_tracker import get_window_focus_tracker
        get_window_focus_tracker().record_app_launch("chrome")
    except Exception:
        pass
    summary = f"Opening {safe_url} in Chrome ({profile_name})." if safe_url else f"Opening Chrome ({profile_name})."
    out: Dict[str, Any] = {
        "ok": True,
        "action": "open_chrome_profile",
        "opened": f"Chrome ({profile_name})",
        "profile_dir": profile_dir,
        "profile_name": profile_name,
        "summary": summary,
    }
    if safe_url:
        out["url"] = safe_url
    return out


_POLITE_LEAD_RE = re.compile(
    r"^(?:(?:hey|hi|hello)\s+)?(?:jarvis|friday)[,:\s]+|^(?:please|now|can\s+you(?:\s+please)?|could\s+you(?:\s+please)?|would\s+you(?:\s+please)?)[,:\s]+",
    re.IGNORECASE,
)


def _strip_polite_leads(text: str) -> str:
    s = (text or "").strip()
    for _ in range(3):
        ns = _POLITE_LEAD_RE.sub("", s, count=1).strip()
        if ns == s:
            break
        s = ns
    return s


_CHROME_CHAIN_LEAD_RE = re.compile(
    r"^(?:,\s*(?:and\s+|then\s+)?|(?:and\s+then|and|then)\s+|(?=(?:go|navigate)\s+to\b|visit\b))(.+)$",
    re.IGNORECASE,
)

_CHROME_CHAIN_SPLIT_RE = re.compile(
    r"^(.*?)(?:\s*,\s*(?:and\s+|then\s+)?|\s+(?:and\s+then|and|then)\s+|\s+(?=(?:go|navigate)\s+to\b|visit\b))(.+)$",
    re.IGNORECASE,
)


def _split_chrome_followup_url(followup: str) -> tuple[str, str]:
    """Classify a right-hand Chrome clause into either (direct_url, '') or ('', followup_command)."""
    clause = (followup or "").strip()
    if not clause:
        return "", ""
    m_go = re.match(r"^(?:go\s+to|navigate\s+to|visit|load|browse\s+to)\s+(.+)$", clause, re.IGNORECASE)
    if m_go:
        return m_go.group(1).strip(), ""
    m_open_url = re.match(r"^open\s+(\S+)$", clause, re.IGNORECASE)
    if m_open_url:
        dest = _unwrap_url_token(m_open_url.group(1))
        if (
            "://" in dest
            or _CHROME_UNSAFE_SCHEME_RE.match(dest)
            or "." in dest
            or re.match(r"^localhost(?::\d+)?(?:/.*)?$", dest, re.IGNORECASE)
        ):
            return m_open_url.group(1).strip(), ""
    return "", clause


def parse_chrome_action(command: str) -> Optional[Dict[str, Any]]:
    """Parse local Chrome profile/default/URL/chaining commands using maxsplit=1 for follow-ups."""
    raw = _strip_polite_leads((command or "").strip().rstrip(".!?"))
    if not raw or not re.search(r"\bchrome\b", raw, re.IGNORECASE):
        return None
    low = raw.lower()

    if re.match(r"^(?:clear|remove|unset|reset)\s+(?:the\s+|my\s+)?default\s+(?:google\s+)?chrome\s+profile$", low):
        return {"mode": "clear_default", "query": "", "url": "", "followup_command": ""}

    m_set1 = re.match(
        r"^(?:set|make)\s+(?:the\s+|my\s+)?default\s+(?:google\s+)?chrome\s+profile(?:\s+(?:to|as))?\s+(.+)$",
        raw,
        re.IGNORECASE,
    )
    if m_set1:
        q = re.sub(r"\s+(?:profile|account)$", "", m_set1.group(1).strip(), flags=re.IGNORECASE).strip()
        return {"mode": "set_default", "query": q, "url": "", "followup_command": ""}

    m_set2 = re.match(
        r"^(?:set|make)\s+(.+?)\s+(?:as\s+)?(?:the\s+|my\s+)?default\s+(?:google\s+)?chrome\s+profile$",
        raw,
        re.IGNORECASE,
    )
    if m_set2:
        q = re.sub(r"^(?:the|my)\s+|\s+(?:profile|account)$", "", m_set2.group(1).strip(), flags=re.IGNORECASE).strip()
        return {"mode": "set_default", "query": q, "url": "", "followup_command": ""}

    if re.match(r"^set\s+(?:the\s+|my\s+)?default\s+(?:google\s+)?chrome\s+profile$", low):
        return {"mode": "set_default", "query": "", "url": "", "followup_command": ""}

    if re.match(r"^(?:choose|list|show|switch|pick|select|open)\s+(?:a\s+|the\s+|my\s+)?(?:google\s+)?chrome\s+profiles?$", low):
        return {"mode": "choose", "query": "", "url": "", "followup_command": ""}

    # Locate leading open/launch/start/use ... chrome clause cleanly before first follow-up connector.
    m_open_chr = re.match(
        r"^(?:open|launch|start|run|use)\s+(?:(?:the|my)\s+)?(.*?)\b(?:google\s+)?chrome\b(.*)$",
        raw,
        re.IGNORECASE,
    )
    if not m_open_chr:
        return None

    before_part = (m_open_chr.group(1) or "").strip()
    after_part = (m_open_chr.group(2) or "").strip()
    if re.search(r"\b(?:close|kill|exit|quit|update|install|uninstall|search|google|bookmark|history|folder|file|browser\s+agent)\b|\bin$", before_part, re.IGNORECASE):
        return None

    # First-split (maxsplit=1 via leading/non-greedy regex) preserves compound follow-ups like "type incoder.in and press enter".
    after_clean = re.sub(r"^(?:browser|profiles?|accounts?)\b", "", after_part, flags=re.IGNORECASE).strip()
    m_lead = _CHROME_CHAIN_LEAD_RE.match(after_clean)
    if m_lead:
        after_prof = ""
        right_clause = m_lead.group(1).strip()
    else:
        m_split = _CHROME_CHAIN_SPLIT_RE.match(after_clean)
        if m_split:
            after_prof = m_split.group(1).strip()
            right_clause = m_split.group(2).strip()
        else:
            after_prof = after_clean
            right_clause = ""

    if not right_clause and re.search(r"\b(?:folder|file|bookmark|history|settings|extensions|browser\s+agent)\b", after_prof, re.IGNORECASE):
        return None

    url_raw, followup_cmd = _split_chrome_followup_url(right_clause)
    if url_raw:
        norm_url, url_err = validate_chrome_url(url_raw)
        if norm_url and not url_err:
            url_raw = norm_url
    raw_query = " ".join(p for p in (before_part, after_prof) if p).strip()
    raw_query = re.sub(r"\b(?:with|profile|for|account)\b", " ", raw_query, flags=re.IGNORECASE)
    profile_query = " ".join(raw_query.split()).strip()
    return {
        "mode": "open",
        "query": profile_query,
        "url": url_raw,
        "followup_command": followup_cmd,
    }


def extract_chrome_profile_intent(command: str) -> Optional[str]:
    """Return profile query string ('' for bare 'open chrome') if single-step Chrome open, else None."""
    parsed = parse_chrome_action(command)
    if not parsed or parsed.get("mode") != "open":
        return None
    if parsed.get("url") or parsed.get("followup_command"):
        return None
    return str(parsed.get("query") or "")


def resolve_chrome_command(
    profile_query: str = "",
    *,
    local_state_path: Optional[str | Path] = None,
    recency_path: Optional[str | Path] = None,
    chrome_exe: Optional[str] = None,
    popen_fn: Optional[Callable[..., Any]] = None,
    explicit_chooser: bool = False,
    url: str = "",
    followup_command: str = "",
) -> Dict[str, Any]:
    """Resolve bare, default, chooser, targeted, direct-URL, or chained Chrome commands locally."""
    safe_url = ""
    if (url or "").strip():
        safe_url, err = validate_chrome_url(url)
        if err or not safe_url:
            return {"ok": False, "handled": True, "action": "open_chrome_profile", "error": err or "Unsafe URL."}

    profiles = discover_chrome_profiles(local_state_path=local_state_path, recency_path=recency_path)
    q = (profile_query or "").strip()
    clean_followup = (followup_command or "").strip()

    disambig_ctx: Dict[str, Any] = {}
    if safe_url:
        disambig_ctx["url"] = safe_url
    if clean_followup:
        disambig_ctx["followup_command"] = clean_followup
    if recency_path is not None:
        disambig_ctx["recency_path"] = str(recency_path)

    if explicit_chooser:
        if not profiles:
            return {"ok": False, "handled": False}
        prompt_title = "Which Chrome profile would you like to open, sir?"
        listed = format_candidate_lines(profiles)
        out: Dict[str, Any] = {
            "ok": True,
            "handled": True,
            "needs_disambiguation": True,
            "domain": "chrome_profile",
            "executor": "chrome_profile",
            "candidates": profiles,
            "prompt_title": prompt_title,
            "summary": f"{listed}\n{prompt_title}",
        }
        if disambig_ctx:
            out["context"] = disambig_ctx
        return out

    if len(profiles) == 0:
        return {"ok": False, "handled": False}

    if len(profiles) == 1 and not q and not safe_url and not clean_followup:
        return {"ok": False, "handled": False}

    if not q:
        rec_state = _load_recency_state(_resolve_recency_path(recency_path))
        default_dir = str(rec_state.get("default_profile_dir") or "").strip()
        default_cand = next((p for p in profiles if p["id"] == default_dir), None)
        if default_cand is None and len(profiles) == 1 and (safe_url or clean_followup):
            default_cand = profiles[0]
        if default_cand is not None:
            launched = launch_chrome_profile(
                default_cand,
                chrome_exe=chrome_exe,
                popen_fn=popen_fn,
                recency_path=recency_path,
                url=safe_url,
            )
            launched["handled"] = True
            if clean_followup:
                launched["followup_command"] = clean_followup
            return launched

        prompt_title = "Which Chrome profile would you like to open, sir?"
        listed = format_candidate_lines(profiles)
        out = {
            "ok": True,
            "handled": True,
            "needs_disambiguation": True,
            "domain": "chrome_profile",
            "executor": "chrome_profile",
            "candidates": profiles,
            "prompt_title": prompt_title,
            "summary": f"{listed}\n{prompt_title}",
        }
        if disambig_ctx:
            out["context"] = disambig_ctx
        return out

    match = match_candidates(q, profiles)
    kind = match.get("kind")

    if kind == "selected":
        chosen = match["candidate"]
        launched = launch_chrome_profile(
            chosen,
            chrome_exe=chrome_exe,
            popen_fn=popen_fn,
            recency_path=recency_path,
            url=safe_url,
        )
        launched["handled"] = True
        if clean_followup:
            launched["followup_command"] = clean_followup
        return launched

    if kind == "multiple":
        narrowed = list(match["matches"])
        prompt_title = "Which Chrome profile would you like to open, sir?"
        intro = f"Multiple Chrome profiles matched '{q}':"
        listed = format_candidate_lines(narrowed)
        out = {
            "ok": True,
            "handled": True,
            "needs_disambiguation": True,
            "domain": "chrome_profile",
            "executor": "chrome_profile",
            "candidates": narrowed,
            "intro": intro,
            "prompt_title": prompt_title,
            "summary": f"{intro}\n{listed}\n{prompt_title}",
        }
        if disambig_ctx:
            out["context"] = disambig_ctx
        return out

    # 0 matches or out of range: politely list available profiles
    prompt_title = "Which Chrome profile would you like to open, sir?"
    intro = f"No Chrome profile matched '{q}'. Here are your available profiles:"
    listed = format_candidate_lines(profiles)
    out = {
        "ok": True,
        "handled": True,
        "needs_disambiguation": True,
        "domain": "chrome_profile",
        "executor": "chrome_profile",
        "candidates": profiles,
        "intro": intro,
        "prompt_title": prompt_title,
        "summary": f"{intro}\n{listed}\n{prompt_title}",
    }
    if disambig_ctx:
        out["context"] = disambig_ctx
    return out
