"""window_focus_tracker.py - Pure-Stdlib Win32 Focus Tracker & Focus-Steal Guard (Phase 13.2b).

Tracks the last non-Friday foreground window and recently launched applications
so 'write ...' / 'dictate ...' works identically from Voice and Web Chat
(http://127.0.0.1:8765/). Never touches real Win32 windows under unittest/pytest
unless a mock adapter is explicitly injected.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as w
import os
import platform
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional


SW_RESTORE = 9
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
DWMWA_CLOAKED = 14
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
LAUNCH_MATCH_WINDOW_S = 30.0

_SELF_TITLE_RE = re.compile(
    r"(?:f\.r\.i\.d\.a\.y\.|j\.a\.r\.v\.i\.s\.|friday\s+local\s+chat|127\.0\.0\.1:8765|localhost:8765)",
    re.IGNORECASE,
)

_SENSITIVE_TITLE_RE = re.compile(
    r"(?:windows\s+security|user\s+account\s+control|\buac\b|credential|sign[\s\-]?in|log[\s\-]?in|"
    r"password|passcode|bitwarden|1password|keepass|lastpass|keychain|windows\s+hello|\bpin\b)",
    re.IGNORECASE,
)

_APP_ALIASES: Dict[str, tuple[str, ...]] = {
    "notepad": ("notepad",),
    "word": ("word", "winword"),
    "microsoft word": ("word", "winword"),
    "chrome": ("chrome",),
    "google chrome": ("chrome",),
    "edge": ("edge", "msedge"),
    "microsoft edge": ("edge", "msedge"),
    "code": ("visual studio code", "code"),
    "vscode": ("visual studio code", "code"),
    "vs code": ("visual studio code", "code"),
    "visual studio code": ("visual studio code", "code"),
    "terminal": ("terminal", "powershell", "cmd"),
    "powershell": ("powershell", "terminal"),
    "cmd": ("cmd", "command prompt"),
    "whatsapp": ("whatsapp",),
    "explorer": ("explorer", "file explorer"),
}


def _is_test_env() -> bool:
    return ("unittest" in sys.modules) or bool(os.environ.get("PYTEST_CURRENT_TEST"))


def is_sensitive_window_title(title: str) -> bool:
    """Return True if window title indicates a UAC, auth, credential, or password-manager prompt."""
    return bool(_SENSITIVE_TITLE_RE.search(title or ""))


def friendly_window_label(title: str, process_name: str = "") -> str:
    """Derive a concise spoken app name from a window title and process executable name."""
    proc = os.path.splitext(os.path.basename(process_name or ""))[0].lower()
    t = (title or "").strip()
    if proc == "notepad" or "notepad" in t.lower():
        return "Notepad"
    if proc == "code" or "visual studio code" in t.lower():
        return "VS Code"
    if proc == "chrome" or "google chrome" in t.lower():
        return "Chrome"
    if proc == "msedge" or "microsoft edge" in t.lower():
        return "Edge"
    if proc == "winword" or t.lower().endswith("word"):
        return "Word"
    if proc in ("windowsterminal", "wt"):
        return "Terminal"
    if t:
        tail = t.split(" - ")[-1].strip()
        return tail[:40] if tail else t[:40]
    return proc.capitalize() if proc else "the active window"


class _RealWin32Adapter:
    """Thin stdlib ctypes wrapper around user32/kernel32/dwmapi (Windows only)."""

    def __init__(self) -> None:
        self._user32 = ctypes.windll.user32
        self._kernel32 = ctypes.windll.kernel32
        try:
            self._dwmapi = ctypes.windll.dwmapi
        except Exception:
            self._dwmapi = None

    def get_foreground_window(self) -> int:
        return int(self._user32.GetForegroundWindow() or 0)

    def get_console_window(self) -> int:
        try:
            return int(self._kernel32.GetConsoleWindow() or 0)
        except Exception:
            return 0

    def get_current_pid(self) -> int:
        return os.getpid()

    def get_window_title(self, hwnd: int) -> str:
        if not hwnd:
            return ""
        length = int(self._user32.GetWindowTextLengthW(hwnd) or 0)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        self._user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value or ""

    def get_window_pid(self, hwnd: int) -> int:
        if not hwnd:
            return 0
        pid = w.DWORD(0)
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)

    def get_process_name(self, pid: int) -> str:
        if not pid:
            return ""
        handle = self._kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ""
        try:
            size = w.DWORD(512)
            buf = ctypes.create_unicode_buffer(512)
            if self._kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return os.path.basename(buf.value or "")
            return ""
        finally:
            self._kernel32.CloseHandle(handle)

    def is_window_valid(self, hwnd: int) -> bool:
        return bool(hwnd and self._user32.IsWindow(hwnd) and self._user32.IsWindowVisible(hwnd))

    def is_window_iconic(self, hwnd: int) -> bool:
        return bool(hwnd and self._user32.IsIconic(hwnd))

    def is_tool_window(self, hwnd: int) -> bool:
        return bool(self._user32.GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_TOOLWINDOW)

    def is_cloaked(self, hwnd: int) -> bool:
        if self._dwmapi is None or not hwnd:
            return False
        try:
            cloaked = ctypes.c_int(0)
            hr = self._dwmapi.DwmGetWindowAttribute(
                w.HWND(hwnd),
                w.DWORD(DWMWA_CLOAKED),
                ctypes.byref(cloaked),
                ctypes.sizeof(cloaked),
            )
            return hr == 0 and cloaked.value != 0
        except Exception:
            return False

    def enum_top_windows(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []

        @ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        def _cb(hwnd: int, _lp: int) -> bool:
            h = int(hwnd or 0)
            if not h or not self._user32.IsWindowVisible(h):
                return True
            if self.is_tool_window(h) or self.is_cloaked(h):
                return True
            title = self.get_window_title(h).strip()
            if not title:
                return True
            pid = self.get_window_pid(h)
            results.append({
                "hwnd": h,
                "title": title,
                "pid": pid,
                "process_name": self.get_process_name(pid),
                "iconic": self.is_window_iconic(h),
            })
            return True

        self._user32.EnumWindows(_cb, 0)
        return results

    def focus_window(self, hwnd: int) -> bool:
        """Restore and bring hwnd to foreground using AttachThreadInput (retries once after ~80ms, no Alt-tap)."""
        if not hwnd or not self._user32.IsWindow(hwnd):
            return False
        me = int(self._kernel32.GetCurrentThreadId())
        for attempt in range(2):
            if self.is_window_iconic(hwnd):
                self._user32.ShowWindow(hwnd, SW_RESTORE)
            fg = self.get_foreground_window()
            if fg == hwnd:
                return True
            fg_thread = int(self._user32.GetWindowThreadProcessId(fg, None)) if fg else 0
            target_thread = int(self._user32.GetWindowThreadProcessId(hwnd, None))
            attached: List[int] = []
            for t_id in {fg_thread, target_thread} - {me, 0}:
                if self._user32.AttachThreadInput(me, t_id, True):
                    attached.append(t_id)
            try:
                self._user32.BringWindowToTop(hwnd)
                self._user32.SetForegroundWindow(hwnd)
                self._user32.SetFocus(hwnd)
            finally:
                for t_id in attached:
                    self._user32.AttachThreadInput(me, t_id, False)
            time.sleep(0.08)
            if self.get_foreground_window() == hwnd:
                return True
            if attempt == 0:
                time.sleep(0.02)
        return self.get_foreground_window() == hwnd


class WindowFocusTracker:
    """Thread-safe tracker preserving the last non-Friday target window for dictation."""

    def __init__(self, win32: Optional[Any] = None) -> None:
        self._win32_override = win32
        self._real_win32: Optional[_RealWin32Adapter] = None
        self._lock = threading.RLock()
        self._last_target: Optional[Dict[str, Any]] = None
        self._last_launched_app: str = ""
        self._last_launched_ts: float = 0.0

    def _api(self) -> Optional[Any]:
        if self._win32_override is not None:
            return self._win32_override
        if _is_test_env() or platform.system() != "Windows":
            return None
        if self._real_win32 is None:
            self._real_win32 = _RealWin32Adapter()
        return self._real_win32

    def is_self_window(self, hwnd: int, title: Optional[str] = None, pid: Optional[int] = None) -> bool:
        api = self._api()
        if not hwnd:
            return False
        if api is not None:
            if hwnd == api.get_console_window() and hwnd != 0:
                return True
            win_pid = pid if pid is not None else api.get_window_pid(hwnd)
            if win_pid and win_pid == api.get_current_pid():
                return True
            win_title = title if title is not None else api.get_window_title(hwnd)
        else:
            win_title = title or ""
        return bool(_SELF_TITLE_RE.search(win_title or ""))

    def is_sensitive_window(self, hwnd: int, title: Optional[str] = None) -> bool:
        api = self._api()
        win_title = title if title is not None else (api.get_window_title(hwnd) if api else "")
        return is_sensitive_window_title(win_title)

    def _describe_hwnd(self, hwnd: int) -> Optional[Dict[str, Any]]:
        api = self._api()
        if api is None or not hwnd or not api.is_window_valid(hwnd):
            return None
        title = (api.get_window_title(hwnd) or "").strip()
        if not title:
            return None
        pid = api.get_window_pid(hwnd)
        return {
            "hwnd": hwnd,
            "title": title,
            "pid": pid,
            "process_name": api.get_process_name(pid),
            "iconic": api.is_window_iconic(hwnd),
            "ts": time.time(),
        }

    def snapshot_foreground(self) -> Optional[Dict[str, Any]]:
        """Capture current foreground window if it is a valid non-Friday target."""
        api = self._api()
        if api is None:
            return None
        fg = api.get_foreground_window()
        info = self._describe_hwnd(fg)
        if not info or self.is_self_window(fg, info["title"], info["pid"]):
            return None
        with self._lock:
            self._last_target = info
        return dict(info)

    def record_target_window(self, hwnd: int, title: str = "", process_name: str = "") -> None:
        with self._lock:
            self._last_target = {
                "hwnd": int(hwnd),
                "title": title,
                "pid": 0,
                "process_name": process_name,
                "iconic": False,
                "ts": time.time(),
            }

    def record_app_launch(self, app_name: str) -> None:
        """Record recently launched app so typing right after open_application locates its HWND."""
        clean = (app_name or "").strip().lower()
        if not clean:
            return
        with self._lock:
            self._last_launched_app = clean
            self._last_launched_ts = time.time()

    def find_windows_for_app(self, target_app: str) -> List[Dict[str, Any]]:
        """Return matching visible non-Friday top-level windows in Z-order."""
        api = self._api()
        if api is None:
            return []
        q = (target_app or "").strip().lower().removesuffix(".exe")
        if not q:
            return []
        tokens = _APP_ALIASES.get(q, (q,))
        matches: List[Dict[str, Any]] = []
        for win in api.enum_top_windows():
            if self.is_self_window(win["hwnd"], win["title"], win["pid"]):
                continue
            t_low = (win.get("title") or "").lower()
            p_low = os.path.splitext(os.path.basename(win.get("process_name") or ""))[0].lower()
            if any(tok == p_low or tok in p_low or tok in t_low for tok in tokens):
                matches.append(win)
        return matches

    def resolve_target_window(self, target_app: str = "", preferred_hwnd: Optional[int] = None) -> Dict[str, Any]:
        """Resolve typing destination with pinned-HWND support and 4-tier Web Chat focus-steal recovery."""
        api = self._api()
        if api is None:
            return {
                "ok": False,
                "error": "I couldn't find an active window to type into, sir. Please click or open the app you want me to write in.",
            }

        clean_app = (target_app or "").strip()
        if clean_app:
            matches = self.find_windows_for_app(clean_app)
            if not matches:
                return {"ok": False, "error": f"I couldn't find an open window matching '{clean_app}', sir."}
            if len(matches) >= 2:
                return {"ok": True, "multiple": True, "matches": matches}
            return {"ok": True, "window": matches[0]}

        # Priority 0: Pinned HWND captured at bare 'write' prompt time (falls through cleanly if closed/stale)
        if preferred_hwnd:
            pinned_info = self._describe_hwnd(int(preferred_hwnd))
            if pinned_info and not self.is_self_window(pinned_info["hwnd"], pinned_info["title"], pinned_info["pid"]):
                return {"ok": True, "window": pinned_info}

        # Priority 1: Current foreground window if already non-Friday (Voice mode)
        fg = api.get_foreground_window()
        fg_info = self._describe_hwnd(fg)
        if fg_info and not self.is_self_window(fg, fg_info["title"], fg_info["pid"]):
            with self._lock:
                self._last_target = fg_info
            return {"ok": True, "window": fg_info}

        # Priority 2: Most recently recorded non-Friday HWND
        with self._lock:
            cached = dict(self._last_target) if self._last_target else None
            launched_app = self._last_launched_app
            launched_ts = self._last_launched_ts

        if cached and cached.get("hwnd"):
            live_info = self._describe_hwnd(int(cached["hwnd"]))
            if live_info and not self.is_self_window(live_info["hwnd"], live_info["title"], live_info["pid"]):
                return {"ok": True, "window": live_info}

        # Priority 3: Newly created window for a recently launched app (handles Popen startup lag)
        if launched_app and (time.time() - launched_ts) <= LAUNCH_MATCH_WINDOW_S:
            launched_matches = self.find_windows_for_app(launched_app)
            if len(launched_matches) == 1:
                return {"ok": True, "window": launched_matches[0]}
            if len(launched_matches) >= 2:
                return {"ok": True, "multiple": True, "matches": launched_matches}

        # Priority 4: Z-order fallback — first visible, non-minimized, non-tool, non-cloaked, non-Friday window
        for win in api.enum_top_windows():
            if win.get("iconic"):
                continue
            if self.is_self_window(win["hwnd"], win["title"], win["pid"]):
                continue
            return {"ok": True, "window": win}

        return {
            "ok": False,
            "error": "I couldn't find an active window to type into, sir. Please click or open the app you want me to write in.",
        }

    def focus_and_verify(self, hwnd: int, *, allow_fallback: bool = False) -> Dict[str, Any]:
        """Restore focus to hwnd (with optional non-Friday Z-order fallback) and verify safety before input."""
        api = self._api()
        if api is None:
            return {"ok": False, "error": "Window focus control unavailable."}
        cur_fg = api.get_foreground_window()
        if cur_fg != hwnd:
            api.focus_window(hwnd)
            cur_fg = api.get_foreground_window()

        if allow_fallback and (not cur_fg or self.is_self_window(cur_fg, api.get_window_title(cur_fg), api.get_window_pid(cur_fg))):
            for win in api.enum_top_windows():
                cand_h = int(win.get("hwnd") or 0)
                if not cand_h or cand_h == hwnd or win.get("iconic"):
                    continue
                if self.is_self_window(cand_h, win.get("title"), win.get("pid")):
                    continue
                if is_sensitive_window_title(win.get("title", "")):
                    continue
                api.focus_window(cand_h)
                cur_fg = api.get_foreground_window()
                if cur_fg and not self.is_self_window(cur_fg, api.get_window_title(cur_fg), api.get_window_pid(cur_fg)):
                    break

        if not cur_fg:
            return {"ok": False, "error": "No active foreground window after focus restore."}
        cur_title = api.get_window_title(cur_fg)
        cur_pid = api.get_window_pid(cur_fg)
        if self.is_self_window(cur_fg, cur_title, cur_pid):
            return {"ok": False, "error": "Blocked typing into Friday's own window. Please focus another app first."}
        if is_sensitive_window_title(cur_title):
            return {"ok": False, "error": "Blocked typing into a sensitive security or password window."}
        proc_name = api.get_process_name(cur_pid)
        return {
            "ok": True,
            "hwnd": cur_fg,
            "title": cur_title,
            "pid": cur_pid,
            "process_name": proc_name,
        }


_TRACKER: Optional[WindowFocusTracker] = None
_TRACKER_LOCK = threading.Lock()


def get_window_focus_tracker() -> WindowFocusTracker:
    """Singleton getter for WindowFocusTracker."""
    global _TRACKER
    if _TRACKER is None:
        with _TRACKER_LOCK:
            if _TRACKER is None:
                _TRACKER = WindowFocusTracker()
    return _TRACKER
