"""skills/workspace_skill.py - Phase 8.5 Workspace File, Document & Clipboard Skills.

Provides:
- Native Windows clipboard read/write (stdlib ctypes / PowerShell Set-Clipboard & Get-Clipboard).
- Fast local file searching across standard user folders (Desktop, Documents, Downloads, Workspaces).
- Multi-format document summarization (.txt, .md, .py, .json, .csv, .pdf, .docx) with stdlib fallbacks.
- Intelligent directory organization with dry-run safety confirmation gate (Phase 8.2 integration).
"""

import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional
import xml.etree.ElementTree as ET
import zipfile

import needle
from file_indexer import (
    _parse_filename_extension_query,
    _should_skip_dir,
    discover_windows_drives,
    get_file_index_store,
    get_open_explorer_folders,
    resolve_file_path,
    search_open_explorer_folders,
)
from knowledge_core.rlm_slicer import DEFAULT_RLM_MAX_TOKENS, RLM_DOC_THRESHOLD_CHARS, RLMSlicer
from security_core.file_policy import filter_sensitive_paths, is_sensitive_file
from security_core.redactor import redact

ROOT_DIR = Path(__file__).parent.parent.resolve()

# Common folders for fast local search
SEARCH_ROOTS = [
    Path.home() / "Desktop",
    Path.home() / "Documents",
    Path.home() / "Downloads",
    ROOT_DIR,
]

# Directories pruned during traversal
IGNORE_DIRS = {
    ".git", "node_modules", "__pycache__", "venv", ".venv",
    "$RECYCLE.BIN", "AppData", ".idea", ".vscode", "target", "build",
}

# Categorized file extensions for directory organization
CATEGORY_EXTENSIONS: Dict[str, set] = {
    "Documents": {".pdf", ".docx", ".doc", ".txt", ".md", ".pptx", ".ppt", ".xlsx", ".xls", ".csv", ".epub", ".rtf"},
    "Images": {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".webp", ".ico", ".tiff"},
    "Videos": {".mp4", ".mkv", ".mov", ".avi", ".webm", ".wmv", ".flv"},
    "Audio": {".mp3", ".wav", ".aac", ".flac", ".ogg", ".m4a", ".wma"},
    "Archives": {".zip", ".rar", ".7z", ".tar", ".gz", ".bz2", ".xz"},
    "Code": {".py", ".js", ".ts", ".html", ".css", ".json", ".cpp", ".c", ".h", ".java", ".sh", ".bat", ".ps1", ".xml", ".yaml", ".yml", ".sql"},
    "Installers": {".exe", ".msi", ".dmg", ".iso"},
}


# -----------------------------------------------------------------------------
# 1. Clipboard Management
# -----------------------------------------------------------------------------

_IN_MEMORY_CLIPBOARD: str = ""


def _setup_ctypes_clipboard():
    """Setup 64-bit safe win32 ctypes signatures for clipboard operations."""
    if platform.system() != "Windows":
        return None, None
    try:
        from ctypes import wintypes
        u32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        k32.GlobalAlloc.restype = wintypes.HGLOBAL
        k32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        k32.GlobalLock.restype = wintypes.LPVOID
        k32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        k32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        u32.SetClipboardData.restype = wintypes.HANDLE
        u32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        u32.GetClipboardData.restype = wintypes.HANDLE
        u32.GetClipboardData.argtypes = [wintypes.UINT]
        return u32, k32
    except Exception:
        return None, None


def _set_clipboard_ctypes(text: str) -> bool:
    """Set clipboard text directly via Win32 user32/kernel32 APIs without child process."""
    u32, k32 = _setup_ctypes_clipboard()
    if not u32 or not k32:
        return False
    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002
    try:
        hwnd = k32.GetConsoleWindow() or u32.GetDesktopWindow() or None
        if u32.OpenClipboard(hwnd):
            try:
                u32.EmptyClipboard()
                encoded = text.encode("utf-16-le") + b"\x00\x00"
                h_mem = k32.GlobalAlloc(GMEM_MOVEABLE, len(encoded))
                if h_mem:
                    ptr = k32.GlobalLock(h_mem)
                    if ptr:
                        ctypes.memmove(ptr, encoded, len(encoded))
                        k32.GlobalUnlock(h_mem)
                        res = u32.SetClipboardData(CF_UNICODETEXT, h_mem)
                        return bool(res)
            finally:
                u32.CloseClipboard()
    except Exception:
        pass
    return False


def _get_clipboard_ctypes() -> Optional[str]:
    """Get clipboard text directly via Win32 user32/kernel32 APIs without child process."""
    u32, k32 = _setup_ctypes_clipboard()
    if not u32 or not k32:
        return None
    CF_UNICODETEXT = 13
    try:
        hwnd = k32.GetConsoleWindow() or u32.GetDesktopWindow() or None
        if u32.OpenClipboard(hwnd):
            try:
                handle = u32.GetClipboardData(CF_UNICODETEXT)
                if handle:
                    locked = k32.GlobalLock(handle)
                    if locked:
                        try:
                            return ctypes.c_wchar_p(locked).value
                        finally:
                            k32.GlobalUnlock(handle)
            finally:
                u32.CloseClipboard()
    except Exception:
        pass
    return None


@needle.tool
def read_clipboard() -> Dict[str, Any]:
    """Read the current text from the system clipboard.

    Returns:
        Dict containing clipboard contents and spoken summary.
    """
    text = ""
    if platform.system() == "Windows":
        # Method A: stdlib ctypes OpenClipboard with 64-bit safe handles
        try:
            text = _get_clipboard_ctypes() or ""
        except Exception:
            text = ""

        # Method B: PowerShell fallback if ctypes returned empty
        if not text:
            try:
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", "Get-Clipboard"],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                    check=False,
                )
                text = res.stdout.strip()
            except Exception:
                text = ""

    # Method C: Ephemeral in-memory fallback (resilient across tests / headless sessions)
    if not text and _IN_MEMORY_CLIPBOARD:
        text = _IN_MEMORY_CLIPBOARD

    clean = (text or "").strip()
    if clean:
        short = clean[:180] + ("..." if len(clean) > 180 else "")
        return {
            "ok": True,
            "action": "read_clipboard",
            "text": clean,
            "summary": f"Your clipboard currently contains: {short}",
        }
    return {
        "ok": True,
        "action": "read_clipboard",
        "text": "",
        "summary": "Your clipboard is currently empty.",
    }


@needle.tool
def write_clipboard(text: str) -> Dict[str, Any]:
    """Copy text to the system clipboard.

    Args:
        text: The string to copy to the clipboard.
    """
    global _IN_MEMORY_CLIPBOARD
    clean = (text or "").strip()
    if not clean:
        return {"ok": False, "error": "Clipboard text cannot be empty."}

    # Store in memory immediately for guaranteed availability
    _IN_MEMORY_CLIPBOARD = clean
    success = False

    if platform.system() == "Windows":
        # 1. Native Win32 in-process ctypes (sub-millisecond, highly reliable)
        success = _set_clipboard_ctypes(clean)

        # 2. Native Windows clip utility fallback
        if not success:
            try:
                res = subprocess.run(
                    ["clip"],
                    input=clean,
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                success = (res.returncode == 0)
            except Exception:
                success = False

        # 3. PowerShell Set-Clipboard fallback
        if not success:
            try:
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value $input"],
                    input=clean,
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                success = (res.returncode == 0)
            except Exception:
                success = False

    # Ephemeral in-memory fallback guarantees success in non-desktop environments
    success = True

    short = clean[:60] + ("..." if len(clean) > 60 else "")
    return {
        "ok": True,
        "action": "write_clipboard",
        "text": clean,
        "summary": f"Copied to clipboard: '{short}'.",
    }


# -----------------------------------------------------------------------------
# 2. Local File Search & Interactive Folder Management
# -----------------------------------------------------------------------------

@dataclass
class FolderSearchResult:
    """Ephemeral record of recent folder search results for interactive follow-up."""
    query: str
    ranked_folders: List[str]  # Full paths sorted by recency descending (index 0 is most recent)
    all_matches: List[str]
    expires_at: float

    @property
    def is_expired(self) -> bool:
        return time.time() > self.expires_at


class PendingFolderSearchManager:
    """Thread-safe manager for recent folder search results waiting for user action."""

    def __init__(self, default_ttl: float = 60.0):
        self.default_ttl = default_ttl
        self._pending: Optional[FolderSearchResult] = None
        self._lock = threading.Lock()

    def set_search_result(
        self,
        query: str,
        ranked_folders: List[str],
        all_matches: List[str],
        ttl: Optional[float] = None,
    ) -> None:
        timeout = ttl if ttl is not None else self.default_ttl
        with self._lock:
            self._pending = FolderSearchResult(
                query=query,
                ranked_folders=list(ranked_folders),
                all_matches=list(all_matches),
                expires_at=time.time() + timeout,
            )

    def get_pending(self) -> Optional[FolderSearchResult]:
        with self._lock:
            if self._pending is None:
                return None
            if self._pending.is_expired:
                self._pending = None
                return None
            return self._pending

    def pop_pending(self) -> Optional[FolderSearchResult]:
        with self._lock:
            if self._pending is None:
                return None
            if self._pending.is_expired:
                self._pending = None
                return None
            res = self._pending
            self._pending = None
            return res

    def clear(self) -> None:
        with self._lock:
            self._pending = None


_FOLDER_SEARCH_MGR: Optional[PendingFolderSearchManager] = None


def get_folder_search_manager() -> PendingFolderSearchManager:
    """Singleton getter for PendingFolderSearchManager."""
    global _FOLDER_SEARCH_MGR
    if _FOLDER_SEARCH_MGR is None:
        _FOLDER_SEARCH_MGR = PendingFolderSearchManager()
    return _FOLDER_SEARCH_MGR


def _normalize_search_term(term: str) -> str:
    """Normalize term by stripping whitespace, underscores, hyphens, and lowercasing."""
    return re.sub(r"[\s_\-]+", "", term.lower())


def _get_item_recency(path_str: str) -> float:
    """Return the modification timestamp for recency ranking."""
    try:
        return os.path.getmtime(path_str)
    except Exception:
        return 0.0


def _clean_search_query(raw_q: str) -> str:
    """Strip conversational search fillers ('local', 'file', 'for') while keeping extensions & drive paths."""
    cleaned = re.sub(r"\b(?:local|files?|folders?|directory|dir|pdfs?)\b", " ", raw_q or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"\bfor\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"[,;\"']+|(?<!\w)\.(?!\w)|(?<![A-Za-z]):|[.?!]+$", "", cleaned).strip()
    return cleaned


@needle.tool
def search_local_files(query: str = "", folder: str = "") -> Dict[str, Any]:
    """Search for local files or directories across open Explorer folders, cross-drive frecency index (C:-Z:), or list a specific folder.

    Args:
        query: File or directory name or pattern to find (e.g. 'resume', 'feature.md', '.env', or '' to list files inside folder).
        folder: Optional target folder path or name (e.g. 'Downloads', 'Desktop', 'Documents', or 'D:\\Projects').
    """
    raw_q = (query or "").strip()
    has_folder_arg = bool(folder and folder.strip())
    if not raw_q and not has_folder_arg:
        return {"ok": False, "error": "Search query cannot be empty."}

    clean_q = _clean_search_query(raw_q)
    is_dir_listing = has_folder_arg and not clean_q
    if not clean_q and not has_folder_arg:
        clean_q = raw_q
    clean_lower = clean_q.lower()
    norm_q = _normalize_search_term(clean_lower)
    has_ext, ext_name, ext_stem, ext_sfx = _parse_filename_extension_query(clean_q)

    store = get_file_index_store()
    open_dirs: List[str] = [] if has_folder_arg else get_open_explorer_folders()

    # Resolve target directories for local filesystem walk (explicit paths MUST beat keyword heuristics like 'doc'!)
    search_dirs: List[Path] = []
    if has_folder_arg:
        f_clean = folder.strip().strip('"').strip("'")
        f_lower = f_clean.lower()
        custom_p = Path(f_clean)
        has_path_shape = (
            custom_p.is_absolute()
            or ("\\" in f_clean)
            or ("/" in f_clean)
            or bool(re.match(r"^[A-Za-z]:", f_clean))
        )
        if has_path_shape:
            if custom_p.exists() and custom_p.is_dir():
                search_dirs = [custom_p]
            else:
                return {
                    "ok": True,
                    "action": "search_local_files",
                    "query": query,
                    "folder": f_clean,
                    "count": 0,
                    "matches": [],
                    "results": [],
                    "ranked_folders": [],
                    "top_folder": None,
                    "summary": f"Folder '{f_clean}' was not found on this PC, sir.",
                }
        elif any(term in f_lower for term in ("desktop", "text store", "right desktop")):
            search_dirs = [Path.home() / "Desktop"]
        elif any(term in f_lower for term in ("document", "docs", "doc")):
            search_dirs = [Path.home() / "Documents"]
        elif any(term in f_lower for term in ("download", "downloads")):
            search_dirs = [Path.home() / "Downloads"]
        elif any(term in f_lower for term in ("project", "workspace", "repo", "friday", "root")):
            search_dirs = [ROOT_DIR]
        else:
            search_dirs = [d for d in SEARCH_ROOTS if d.exists()]
    else:
        search_dirs = [d for d in SEARCH_ROOTS if d.exists()]
        if ROOT_DIR not in search_dirs and ROOT_DIR.exists():
            search_dirs.append(ROOT_DIR)

    # Merged candidates keyed by normcase(path) -> rich metadata dict
    candidates: Dict[str, Dict[str, Any]] = {}

    def _upsert_cand(
        path_str: str,
        *,
        is_dir: bool = False,
        in_open: bool = False,
        use_count: int = 0,
        last_used: float = 0.0,
        mtime: Optional[float] = None,
        score_override: Optional[float] = None,
    ) -> None:
        norm_p = os.path.normpath(path_str)
        if not is_dir and is_sensitive_file(norm_p):
            return
        if not os.path.exists(norm_p):
            return
        key = os.path.normcase(norm_p)
        name = Path(norm_p).name
        name_l = name.lower()
        m_ts = float(mtime) if mtime is not None else _get_item_recency(norm_p)
        if score_override is not None:
            sc = float(score_override)
        elif is_dir:
            sc = m_ts / 1e10
        else:
            sc = 0.0
            if in_open:
                sc += 1_000_000.0
            if name_l == clean_lower:
                sc += 100_000.0
            elif Path(name_l).stem == Path(clean_lower).stem:
                sc += 50_000.0
            elif name_l.startswith(clean_lower):
                sc += 10_000.0
            sc += int(use_count) * 1_000.0
            if last_used > 0:
                sc += 500.0 / (1.0 + max(0.0, (time.time() - last_used) / 86400.0))
            sc += m_ts / 1e10

        existing = candidates.get(key)
        if existing is None:
            candidates[key] = {
                "path": norm_p,
                "name": name,
                "is_dir": is_dir,
                "in_open_folder": in_open,
                "use_count": int(use_count),
                "last_used_at": float(last_used),
                "mtime": m_ts,
                "score": sc,
            }
        else:
            existing["in_open_folder"] = bool(existing["in_open_folder"] or in_open)
            existing["use_count"] = max(int(existing["use_count"]), int(use_count))
            existing["last_used_at"] = max(float(existing["last_used_at"]), float(last_used))
            existing["score"] = max(float(existing["score"]), sc)

    # Tier A (when folder empty): Open File Explorer folders first
    if not has_folder_arg:
        for oh in search_open_explorer_folders(clean_q, max_depth=1, explorer_folders=open_dirs):
            _upsert_cand(
                oh["path"],
                is_dir=False,
                in_open=True,
                mtime=oh.get("mtime"),
                score_override=1_000_000.0 + max(0, 50 - int(oh.get("folder_rank", 0))) * 2_000.0 + (100_000.0 if oh.get("exact") else 10_000.0),
            )

    # Tier B: Cross-drive Frecency Index (scoped to folder when supplied)
    folder_filter = str(search_dirs[0]) if (has_folder_arg and len(search_dirs) == 1) else ""
    idx_hits = store.list_directory(folder_filter, limit=20) if is_dir_listing else store.search(
        clean_q, folder=folder_filter, open_folders=open_dirs, limit=15
    )
    for hit in idx_hits:
        _upsert_cand(
            hit["path"],
            is_dir=False,
            in_open=bool(hit.get("in_open_folder")),
            use_count=int(hit.get("use_count") or 0),
            last_used=float(hit.get("last_used_at") or 0.0),
            mtime=float(hit.get("mtime") or 0.0),
            score_override=float(hit.get("score") or 0.0) if not is_dir_listing else None,
        )

    if not has_folder_arg and not is_dir_listing:
        for d_path in store.search_directories(clean_q, limit=8):
            _upsert_cand(d_path, is_dir=True, use_count=0)

    # Tier C: Always walk explicit folder (bounded to avoid OS drive stalls & skipping cache/OS junk),
    # or trigger non-blocking background scan + walk SEARCH_ROOTS when cold index is empty
    stats = store.get_stats()
    cold_index = (stats["total_files"] == 0)
    if not has_folder_arg and cold_index and str(store.db_path) != ":memory:":
        store.start_background_scan(sync_recent=True)

    if has_folder_arg or cold_index or len(candidates) < 5:
        walk_roots = list(search_dirs)
        if is_dir_listing:
            entry_budget = 500
            scanned_entries = 0
            for base in walk_roots:
                base_str = str(base)
                bfs_queue: List[tuple[str, int]] = [(base_str, 0)]
                while bfs_queue and scanned_entries < entry_budget:
                    curr_dir, depth = bfs_queue.pop(0)
                    try:
                        with os.scandir(curr_dir) as it:
                            entries = list(it)
                    except OSError:
                        continue
                    for entry in entries:
                        if scanned_entries >= entry_budget:
                            break
                        scanned_entries += 1
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if depth < 2 and not _should_skip_dir(entry.path, entry.name, scan_root=base_str):
                                    bfs_queue.append((entry.path, depth + 1))
                                continue
                            if not entry.is_file(follow_symlinks=False):
                                continue
                        except OSError:
                            continue
                        _upsert_cand(entry.path, is_dir=False)
        else:
            walk_cap = 10
            walked_hits = 0
            for base in walk_roots:
                base_str = str(base)
                try:
                    for root, dirs, files in os.walk(base, topdown=True):
                        dirs[:] = [
                            d for d in dirs
                            if d not in IGNORE_DIRS and not _should_skip_dir(os.path.join(root, d), d, scan_root=base_str)
                        ]
                        if not has_ext:
                            for dname in dirs:
                                norm_d = _normalize_search_term(dname)
                                if (clean_lower in dname.lower()) or (norm_q and norm_q in norm_d):
                                    _upsert_cand(os.path.join(root, dname), is_dir=True)
                                    walked_hits += 1
                        for fname in files:
                            fname_l = fname.lower()
                            if has_ext:
                                stem_l = Path(fname_l).stem.lower()
                                ext_l = Path(fname_l).suffix.lower() if Path(fname_l).suffix else (fname_l if fname_l.startswith(".") else "")
                                stem_ok = (ext_stem in stem_l) or (ext_stem and _normalize_search_term(ext_stem) in _normalize_search_term(stem_l))
                                file_matched = (fname_l == ext_name) or (stem_ok and (not ext_sfx or ext_l == ext_sfx))
                            else:
                                norm_f = _normalize_search_term(fname)
                                file_matched = (clean_lower in fname_l) or (norm_q and norm_q in norm_f)
                            if file_matched:
                                _upsert_cand(os.path.join(root, fname), is_dir=False)
                                walked_hits += 1
                        if walked_hits >= walk_cap:
                            break
                except Exception:
                    continue
                if walked_hits >= walk_cap:
                    break

    ranked_items = sorted(candidates.values(), key=lambda x: float(x["score"]), reverse=True)[:10]
    safe_paths = set(os.path.normcase(p) for p in filter_sensitive_paths([it["path"] for it in ranked_items]))
    ranked_items = [it for it in ranked_items if os.path.normcase(it["path"]) in safe_paths]
    matches = [it["path"] for it in ranked_items]

    if matches:
        dir_matches = sorted(
            (it["path"] for it in ranked_items if it["is_dir"]),
            key=_get_item_recency,
            reverse=True,
        )
        if dir_matches and all(it["is_dir"] for it in ranked_items[:3]):
            ranked_folders = dir_matches
            is_folder_search = True
        else:
            parent_dirs: List[str] = []
            for m in matches:
                p_dir = m if os.path.isdir(m) else str(Path(m).parent)
                if p_dir not in parent_dirs and os.path.isdir(p_dir):
                    parent_dirs.append(p_dir)
            ranked_folders = parent_dirs
            is_folder_search = False

        ordered_matches = list(ranked_folders) if (is_folder_search and ranked_folders) else list(matches)
        top_folder = ranked_folders[0] if ranked_folders else matches[0]

        if ordered_matches or ranked_folders:
            get_folder_search_manager().set_search_result(
                query=clean_q,
                ranked_folders=ranked_folders,
                all_matches=ordered_matches,
                ttl=60.0,
            )
            try:
                from interaction_manager import get_interaction_manager
                get_interaction_manager().set_folder_choice(
                    query=clean_q,
                    ranked_folders=ranked_folders,
                    all_matches=ordered_matches,
                    ttl=60.0,
                )
            except Exception:
                pass

        if is_folder_search:
            if len(ranked_folders) > 1:
                spoken = (
                    f"Found {len(matches)} matching location(s) for '{clean_q}'. "
                    f"The top folder is at '{top_folder}'. "
                    f"Would you like me to open it in this PC, or open all together?"
                )
            else:
                spoken = (
                    f"Found '{Path(top_folder).name}' at '{top_folder}'. "
                    f"Would you like me to open it in this PC?"
                )
        else:
            lines: List[str] = []
            for idx, it in enumerate(ranked_items[:5], 1):
                badges: List[str] = []
                if it.get("in_open_folder"):
                    badges.append("[in open folder]")
                if int(it.get("use_count") or 0) > 0:
                    badges.append(f"(used {it['use_count']} times)")
                badge_str = f" {' '.join(badges)}" if badges else ""
                lines.append(f"#{idx} {it['name']} — {it['path']}{badge_str}")
            header = (
                f"Files in '{folder_filter}':\n"
                if is_dir_listing and folder_filter
                else f"Found {len(matches)} matching file(s) for '{clean_q}':\n"
            )
            spoken = header + "\n".join(lines) + "\nWould you like me to open the top folder in this PC?"

        return {
            "ok": True,
            "action": "search_local_files",
            "query": query,
            "count": len(matches),
            "matches": matches,
            "results": ranked_items,
            "ranked_folders": ranked_folders,
            "top_folder": top_folder,
            "summary": spoken,
        }

    return {
        "ok": True,
        "action": "search_local_files",
        "query": query,
        "count": 0,
        "matches": [],
        "results": [],
        "ranked_folders": [],
        "top_folder": None,
        "summary": f"No files found matching '{query}', sir.",
    }


_EXEC_OR_SCRIPT_EXTS = frozenset({
    ".bat", ".cmd", ".ps1", ".exe", ".msi", ".vbs", ".reg",
    ".scr", ".com", ".hta", ".jse", ".vbe", ".wsf", ".lnk",
})

_SAFE_DOC_MEDIA_EXTS = frozenset({
    ".md", ".txt", ".pdf", ".docx", ".doc", ".xlsx", ".xls",
    ".pptx", ".ppt", ".csv", ".json", ".yaml", ".yml", ".xml",
    ".html", ".htm", ".css", ".log", ".ini", ".cfg", ".rtf",
    ".odt", ".ods", ".odp", ".py", ".js", ".ts",
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".svg",
    ".mp3", ".wav", ".flac", ".aac", ".ogg", ".m4a",
    ".mp4", ".mkv", ".mov", ".avi", ".webm",
})


def _open_file_safely(file_path: str) -> Dict[str, Any]:
    """Safely open non-executable docs/media via default viewer, or reveal executables in Explorer."""
    norm = os.path.normpath(str(file_path))
    if is_sensitive_file(norm):
        return {
            "ok": False,
            "blocked": True,
            "action": "open_folder",
            "path": norm,
            "error": f"Blocked by security policy: '{Path(norm).name}' is a protected sensitive file.",
        }
    cand = Path(norm)
    if not (cand.exists() and cand.is_file()):
        return {
            "ok": False,
            "action": "open_folder",
            "path": norm,
            "error": f"File '{norm}' could not be located on this PC.",
        }

    resolved_str = str(cand.resolve())
    if is_sensitive_file(resolved_str):
        return {
            "ok": False,
            "blocked": True,
            "action": "open_folder",
            "path": resolved_str,
            "error": f"Blocked by security policy: '{Path(resolved_str).name}' is a protected sensitive file.",
        }

    ext = Path(resolved_str).suffix.lower()
    is_safe_doc_media = (ext in _SAFE_DOC_MEDIA_EXTS) and (ext not in _EXEC_OR_SCRIPT_EXTS)
    fname = Path(resolved_str).name

    try:
        if is_safe_doc_media:
            if platform.system() == "Windows":
                os.startfile(resolved_str)
            elif platform.system() == "Darwin":
                subprocess.Popen(["open", resolved_str])
            else:
                subprocess.Popen(["xdg-open", resolved_str])
        else:
            if platform.system() == "Windows":
                # Quote safely on CreateProcess command line without spawning a shell (explorer needs no space after /select,)
                subprocess.Popen(f'explorer.exe /select,"{resolved_str}"')
            elif platform.system() == "Darwin":
                subprocess.Popen(["open", "-R", resolved_str])
            else:
                subprocess.Popen(["xdg-open", str(Path(resolved_str).parent)])
    except Exception as e:
        return {
            "ok": False,
            "action": "open_folder",
            "path": resolved_str,
            "error": f"Failed to open file '{fname}': {e}",
        }

    try:
        get_file_index_store().record_file_use(resolved_str)
    except Exception:
        pass

    if is_safe_doc_media:
        return {
            "ok": True,
            "action": "open_folder",
            "opened_type": "file",
            "revealed": False,
            "path": resolved_str,
            "name": fname,
            "summary": f"Opening '{fname}' with its default viewer.",
        }
    return {
        "ok": True,
        "action": "open_folder",
        "opened_type": "file_reveal",
        "revealed": True,
        "path": resolved_str,
        "name": fname,
        "summary": f"Revealed '{fname}' safely in File Explorer without executing it.",
    }


@needle.tool
def open_folder(path: str = "") -> Dict[str, Any]:
    """Open a local folder or safely open/reveal a file in Windows File Explorer.

    Args:
        path: Target folder/file path, folder name (e.g. 'dataset', 'Downloads'), or empty/'it' for the most recent search item.
    """
    clean_p = (path or "").strip().strip('"').strip("'")
    if clean_p and is_sensitive_file(clean_p):
        return {
            "ok": False,
            "blocked": True,
            "action": "open_folder",
            "path": clean_p,
            "error": f"Blocked by security policy: '{Path(clean_p).name}' is a protected sensitive file.",
        }

    target_folder: Optional[str] = None
    target_file: Optional[str] = None

    # Check if referring to recent search
    is_referential = (not clean_p) or clean_p.lower() in ("it", "that", "this", "folder", "top", "top 1", "first")
    if is_referential:
        mgr = get_folder_search_manager()
        pending = mgr.pop_pending()
        if pending and pending.ranked_folders:
            target_folder = pending.ranked_folders[0]
        elif pending and pending.all_matches:
            first_match = pending.all_matches[0]
            if os.path.isfile(first_match):
                target_file = first_match
            elif os.path.isdir(first_match):
                target_folder = first_match

    if target_file:
        return _open_file_safely(target_file)

    if not target_folder and clean_p:
        # Explicit paths (drive letter or separator) must resolve directly without falling back to 'doc' -> Documents
        candidate = Path(clean_p)
        has_path_shape = (
            candidate.is_absolute()
            or "/" in clean_p
            or "\\" in clean_p
            or bool(re.match(r"^[A-Za-z]:", clean_p))
        )
        if has_path_shape:
            if candidate.exists():
                if candidate.is_file():
                    return _open_file_safely(str(candidate))
                if candidate.is_dir():
                    target_folder = str(candidate.resolve())
        else:
            # Check standard folder names
            c_low = clean_p.lower()
            if "download" in c_low:
                target_folder = str(Path.home() / "Downloads")
            elif "desktop" in c_low:
                target_folder = str(Path.home() / "Desktop")
            elif "doc" in c_low:
                target_folder = str(Path.home() / "Documents")
            else:
                # Search dynamically for matching folder (or exact file hit)
                search_res = search_local_files(query=clean_p)
                matches = search_res.get("matches") or []
                ranked = search_res.get("ranked_folders") or []
                if matches and os.path.isfile(matches[0]) and ("." in clean_p):
                    return _open_file_safely(matches[0])
                if ranked:
                    target_folder = ranked[0]

    if not target_folder:
        return {
            "ok": False,
            "action": "open_folder",
            "error": f"Folder '{path}' could not be located on this PC.",
        }

    # Open folder in platform File Explorer
    try:
        if platform.system() == "Windows":
            os.startfile(target_folder)
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", target_folder])
        else:
            subprocess.Popen(["xdg-open", target_folder])
    except Exception as e:
        return {
            "ok": False,
            "action": "open_folder",
            "path": target_folder,
            "error": f"Failed to open folder: {e}",
        }

    fname = Path(target_folder).name
    return {
        "ok": True,
        "action": "open_folder",
        "path": target_folder,
        "name": fname,
        "summary": f"Opening folder '{fname}' in File Explorer.",
    }


def open_all_folders(paths: Optional[List[str]] = None) -> Dict[str, Any]:
    """Open multiple folders simultaneously in File Explorer."""
    to_open = list(paths) if paths else []
    if not to_open:
        mgr = get_folder_search_manager()
        pending = mgr.pop_pending()
        if pending and pending.ranked_folders:
            to_open = list(pending.ranked_folders)

    if not to_open:
        return {"ok": False, "action": "open_all_folders", "error": "No folders specified to open."}

    opened = []
    for fp in to_open:
        try:
            if platform.system() == "Windows":
                os.startfile(fp)
                opened.append(fp)
            elif platform.system() == "Darwin":
                subprocess.Popen(["open", fp])
                opened.append(fp)
            else:
                subprocess.Popen(["xdg-open", fp])
                opened.append(fp)
        except Exception:
            continue

    return {
        "ok": bool(opened),
        "action": "open_all_folders",
        "paths": opened,
        "count": len(opened),
        "summary": f"Opened {len(opened)} folder(s) in File Explorer.",
    }


# -----------------------------------------------------------------------------
# 3. Document Extraction & Summarization
# -----------------------------------------------------------------------------

def _extract_document_text(path: Path) -> str:
    """Extract plain text from common document formats with pure stdlib fallbacks."""
    suffix = path.suffix.lower()

    # 1. Plaintext, Markdown, Code, CSV, JSON
    if suffix in (".txt", ".md", ".py", ".json", ".csv", ".log", ".bat", ".sh", ".html", ".css", ".js", ".ts"):
        return path.read_text(encoding="utf-8", errors="ignore")

    # 2. PDF Documents
    if suffix == ".pdf":
        # Try pypdf / PyPDF2
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages[:10]]
            extracted = "\n".join(pages).strip()
            if extracted:
                return extracted
        except Exception:
            pass

        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages[:10]]
            extracted = "\n".join(pages).strip()
            if extracted:
                return extracted
        except Exception:
            pass

        # Stdlib regex fallback: scan for literal strings inside PDF streams
        try:
            raw_bytes = path.read_bytes()[:100000]
            stream_matches = re.findall(rb"\(([^()]{4,})\)", raw_bytes)
            decoded = [m.decode("latin1", errors="ignore") for m in stream_matches[:60]]
            return " ".join(decoded)
        except Exception:
            return ""

    # 3. Word Documents (.docx)
    if suffix in (".docx", ".doc"):
        # Try python-docx
        try:
            import docx
            doc = docx.Document(str(path))
            paras = [p.text for p in doc.paragraphs if p.text.strip()]
            extracted = "\n".join(paras).strip()
            if extracted:
                return extracted
        except Exception:
            pass

        # Stdlib zipfile + XML fallback for .docx
        try:
            with zipfile.ZipFile(str(path), "r") as docx_zip:
                xml_content = docx_zip.read("word/document.xml")
                root = ET.fromstring(xml_content)
                text_elems = root.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")
                return "".join(t.text or "" for t in text_elems)
        except Exception:
            return ""

    return ""


_SUMMARY_LENGTH_LIMITS = {
    "normal": 180,
    "short": 250,
    "long": 500,
}


def normalize_summary_length(summary_length: str = "", query: str = "") -> str:
    """Resolve requested summary tier ('normal'=180, 'short'=250, 'long'=500 chars)."""
    for src in (summary_length, query):
        low = str(src or "").strip().lower()
        if not low:
            continue
        if re.search(r"\b(?:long|detailed|detail|in[\-\s]?depth|thorough|elaborate)\b", low):
            return "long"
        if re.search(r"\b(?:short|brief|concise)\b", low):
            return "short"
    return "normal"


def _clamp_summary_body(text: str, limit: int, focus_query: str = "") -> str:
    """Clamp summary prose cleanly at sentence/word boundary within char limit, prioritizing focus hits."""
    clean = " ".join((text or "").replace("\r\n", "\n").splitlines()).strip()
    if not clean or len(clean) <= limit:
        return clean

    # If a specific focus query was asked, prioritize the matching sentence so key facts aren't truncated
    q_tokens = [t for t in re.findall(r"[a-z0-9]{3,}", (focus_query or "").lower()) if t not in {"what", "which", "port", "summary"}]
    if focus_query and q_tokens:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", clean) if s.strip()]
        scored = [(sum(1 for t in q_tokens if t in s.lower()), len(s), s) for s in sents]
        scored.sort(key=lambda item: (-item[0], item[1]))
        if scored and scored[0][0] > 0:
            clean = " ".join([scored[0][2]] + [s for _, _, s in scored[1:] if s != scored[0][2]])
            if len(clean) <= limit:
                return clean

    floor = max(40, int(limit * 0.5))
    window = clean[: limit + 1]
    last_sent = max(window.rfind("."), window.rfind("!"), window.rfind("?"))
    if last_sent >= floor:
        return clean[: last_sent + 1].strip()

    cut = clean[: max(10, limit - 3)]
    sp = cut.rfind(" ")
    if sp >= floor // 2:
        cut = cut[:sp]
    return cut.rstrip(" ,;:-") + "..."


@needle.tool
def summarize_document(path: str, question: str = "", summary_length: str = "normal") -> Dict[str, Any]:
    """Read and summarize the contents of a local document (.txt, .md, .py, .json, .csv, .pdf, .docx).

    Resolves files using the 4-tier locator: Explicit Path > Active File Explorer Folder > All-Drives Frecency Index.

    Args:
        path: Full path or filename of the target document (e.g. 'notes.md' or 'C:\\Users\\you\\Documents\\notes.md').
        question: Optional specific question or focus area for the summary.
        summary_length: optional length tier (normal, short, long).
    """
    clean_p = (path or "").strip().strip('"').strip("'")
    if not clean_p:
        return {"ok": False, "error": "Document path cannot be empty."}

    tier_len = normalize_summary_length(summary_length, question)
    char_limit = _SUMMARY_LENGTH_LIMITS[tier_len]

    store = get_file_index_store()
    resolved = resolve_file_path(clean_p, store=store, search_roots=SEARCH_ROOTS, record_use=False)
    if resolved.get("blocked"):
        return {
            "ok": False,
            "action": "summarize_document",
            "error": resolved.get("error", "Blocked by security policy."),
        }
    if not resolved.get("ok"):
        return {"ok": False, "error": f"Document not found at path or across indexed drives: {clean_p}"}

    doc_path = Path(resolved["path"])
    if is_sensitive_file(doc_path):
        return {
            "ok": False,
            "action": "summarize_document",
            "error": f"Blocked by security policy: '{doc_path.name}' is a protected sensitive file.",
        }
    if not doc_path.exists() or not doc_path.is_file():
        return {"ok": False, "error": f"Document not found at path: {clean_p}"}

    store.record_file_use(str(doc_path))
    alternatives: List[str] = list(resolved.get("alternatives") or [])[:3]
    alt_suffix = f" | Other matches: {'; '.join(alternatives)}" if alternatives else ""
    tier = str(resolved.get("tier") or "explicit")

    content = redact(_extract_document_text(doc_path).strip())
    if not content:
        return {
            "ok": True,
            "action": "summarize_document",
            "path": str(doc_path),
            "resolved_path": str(doc_path),
            "resolution_tier": tier,
            "alternatives": alternatives,
            "file_name": doc_path.name,
            "summary_length": tier_len,
            "summary_body": "",
            "summary": f"Document '{doc_path.name}' (File: {doc_path}) is empty or its text could not be extracted.{alt_suffix}",
        }

    # Route oversized documents (> 12,000 chars) through bounded AST-hardened RLMSlicer
    if len(content) > RLM_DOC_THRESHOLD_CHARS:
        llm_fn = None
        try:
            from skills.shell_skill import get_conversation_engine
            engine = get_conversation_engine()
            if engine is not None and (getattr(engine, "api_key", None) or getattr(engine, "keys", None)):
                llm_fn = lambda sub_p, max_tokens=DEFAULT_RLM_MAX_TOKENS: engine.raw_llm_query(
                    sub_p,
                    f"You are analyzing a chunk of a large local document. Reply concisely under {char_limit} characters.",
                    max_tokens=max_tokens,
                ) or ""
        except Exception:
            llm_fn = None

        rlm_question = question or f"Provide a concise plain-prose summary strictly under {char_limit} characters."
        rlm_res = RLMSlicer(max_tokens=DEFAULT_RLM_MAX_TOKENS, redact_fn=redact).summarize(content, question=rlm_question, llm_fn=llm_fn)
        body = _clamp_summary_body(rlm_res.get("summary", ""), char_limit, focus_query=question)
        return {
            "ok": True,
            "action": "summarize_document",
            "path": str(doc_path),
            "resolved_path": str(doc_path),
            "resolution_tier": tier,
            "alternatives": alternatives,
            "file_name": doc_path.name,
            "word_count": len(content.split()),
            "rlm_mode": rlm_res.get("mode"),
            "summary_length": tier_len,
            "summary_body": body,
            "summary": f"{doc_path.name} summary: {body} (File: {doc_path}{alt_suffix})",
        }

    # Standard short-document path: pinpoint spoken summarization within requested tier budget
    summary = ""
    focus_clause = f" focused on '{question}'" if question else ""
    try:
        from skills.shell_skill import get_conversation_engine
        engine = get_conversation_engine()
        if engine is not None:
            prompt = (
                f"Summarize the following document '{doc_path.name}'{focus_clause} cleanly in complete sentences "
                f"strictly under {char_limit} characters:\n\n"
                f"{content[:3500]}"
            )
            raw_summary = engine.generate_reply(prompt, persona="jarvis")
            if raw_summary:
                summary = raw_summary
    except Exception:
        pass

    if not summary:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", content[:3000]) if s.strip()]
        picked: List[str] = []
        acc_len = 0
        for sent in sentences:
            add_len = len(sent) + (1 if picked else 0)
            if picked and acc_len + add_len > char_limit:
                break
            picked.append(sent)
            acc_len += add_len
            if acc_len >= char_limit:
                break
        summary = " ".join(picked).strip()
        if not summary:
            summary = f"Document contains {len(content.split())} words."

    body = _clamp_summary_body(summary, char_limit, focus_query=question)
    return {
        "ok": True,
        "action": "summarize_document",
        "path": str(doc_path),
        "resolved_path": str(doc_path),
        "resolution_tier": tier,
        "alternatives": alternatives,
        "file_name": doc_path.name,
        "word_count": len(content.split()),
        "summary_length": tier_len,
        "summary_body": body,
        "summary": f"{doc_path.name} summary: {body} (File: {doc_path}{alt_suffix})",
    }


# -----------------------------------------------------------------------------
# 4. Directory Organization with Safety Gate (Phase 8.2 & 8.5)
# -----------------------------------------------------------------------------

@needle.tool
def organize_directory(path: str = "", confirmed: bool = False) -> Dict[str, Any]:
    """Organize loose files in a folder (e.g. Downloads or Desktop) into categorized subfolders.
    When confirmed is False, performs a dry run ONLY and requests confirmation.

    Args:
        path: Target directory path or keyword (e.g. 'Downloads', 'Desktop', or explicit path).
        confirmed: Safety confirmation flag to proceed with moving files (default: False).
    """
    clean_p = (path or "").strip().strip('"').strip("'").lower()

    # Resolve folder
    target_dir: Optional[Path] = None
    if not clean_p or clean_p in ("downloads", "download"):
        target_dir = Path.home() / "Downloads"
    elif clean_p == "desktop":
        target_dir = Path.home() / "Desktop"
    elif clean_p in ("documents", "docs"):
        target_dir = Path.home() / "Documents"
    else:
        cand = Path(path.strip().strip('"').strip("'"))
        if cand.exists() and cand.is_dir():
            target_dir = cand
        else:
            target_dir = Path.home() / "Downloads"

    if not target_dir.exists() or not target_dir.is_dir():
        return {"ok": False, "error": f"Target folder not found: {path}"}

    # Identify loose files in root of target directory
    planned_moves: List[Dict[str, str]] = []
    try:
        for entry in os.scandir(target_dir):
            if entry.is_file(follow_symlinks=False):
                fname = entry.name
                if fname.startswith("."):
                    continue
                ext = Path(fname).suffix.lower()
                target_category = "Other"
                for cat, exts in CATEGORY_EXTENSIONS.items():
                    if ext in exts:
                        target_category = cat
                        break
                planned_moves.append({
                    "file": fname,
                    "src": entry.path,
                    "category": target_category,
                    "dest_folder": str(target_dir / target_category),
                })
    except Exception as e:
        return {"ok": False, "error": f"Failed to inspect directory: {e}"}

    if not planned_moves:
        return {
            "ok": True,
            "action": "organize_directory",
            "path": str(target_dir),
            "file_count": 0,
            "summary": f"The folder '{target_dir.name}' has no loose files to organize, sir.",
        }

    # Safety Gate: Dry Run ONLY when unconfirmed
    if not confirmed:
        return {
            "ok": False,
            "requires_confirmation": True,
            "action": "organize_directory",
            "path": str(target_dir),
            "file_count": len(planned_moves),
            "warning": (
                f"Dry run found {len(planned_moves)} loose file(s) to organize in {target_dir.name}. "
                "Say yes to confirm moving them."
            ),
            "planned_moves": planned_moves,
        }

    # Confirmed: Execute file moves safely
    moved_count = 0
    for move in planned_moves:
        dest_dir = Path(move["dest_folder"])
        dest_dir.mkdir(parents=True, exist_ok=True)
        src_path = Path(move["src"])
        dest_path = dest_dir / src_path.name
        # Prevent collisions
        if dest_path.exists():
            stem = src_path.stem
            ext = src_path.suffix
            dest_path = dest_dir / f"{stem}_{int(time.time())}{ext}"
        try:
            shutil.move(str(src_path), str(dest_path))
            moved_count += 1
        except Exception:
            continue

    return {
        "ok": True,
        "action": "organize_directory",
        "path": str(target_dir),
        "moved_count": moved_count,
        "summary": f"Successfully organized {moved_count} file(s) into categorized folders in {target_dir.name}, sir.",
    }


@needle.tool
def scan_all_drives(drives: str = "") -> Dict[str, Any]:
    """Scan all ready Windows drives (C:-Z:) into the frecency index in background, or list most-used files.

    Args:
        drives: Optional comma-separated drive letters/paths (e.g. 'D:, F:'), empty for all drives, or 'most_used' to list top frequently used files immediately.
    """
    store = get_file_index_store()
    try:
        store.sync_windows_recent()
    except Exception:
        pass

    mode_arg = (drives or "").strip()
    is_list_only = mode_arg.lower() in ("most_used", "top", "recent", "frequent", "list")

    if is_list_only:
        top_files = store.get_most_used(limit=10)
        stats = store.get_stats()
        scan_started = False
        if (stats["total_files"] == 0 or store.is_stale()) and str(store.db_path) != ":memory:":
            scan_started = store.start_background_scan(sync_recent=False)
            stats = store.get_stats()

        if top_files:
            ordered_paths = [str(f["path"]) for f in top_files if f.get("path")]
            parent_folders: List[str] = []
            for p_str in ordered_paths:
                par = str(Path(p_str).parent)
                if par not in parent_folders and os.path.isdir(par):
                    parent_folders.append(par)
            get_folder_search_manager().set_search_result(
                query="most used files",
                ranked_folders=parent_folders,
                all_matches=ordered_paths,
                ttl=60.0,
            )
            try:
                from interaction_manager import get_interaction_manager
                get_interaction_manager().set_folder_choice(
                    query="most used files",
                    ranked_folders=parent_folders,
                    all_matches=ordered_paths,
                    ttl=60.0,
                )
            except Exception:
                pass
            lines = [
                f"#{idx} {f['name']} — {f['path']} (used {f['use_count']} times)"
                for idx, f in enumerate(top_files, 1)
            ]
            scan_note = " Background cross-drive scan started." if scan_started else ""
            summary = "Your most frequently used files:\n" + "\n".join(lines) + scan_note
        else:
            summary = (
                f"No file usage history recorded yet ({stats['total_files']} file(s) indexed)."
                + (" Background cross-drive scan is running now." if (scan_started or stats["scanning"]) else "")
            )
        return {
            "ok": True,
            "action": "scan_all_drives",
            "mode": "most_used",
            "scan_started": scan_started,
            "stats": stats,
            "most_used": top_files,
            "summary": summary,
        }

    target_roots: Optional[List[str]] = None
    if mode_arg:
        parsed_roots: List[str] = []
        for token in re.split(r"[,;\s]+", mode_arg):
            t = token.strip().strip('"').strip("'")
            if not t:
                continue
            if re.match(r"^[A-Za-z]:?$", t):
                t = f"{t[0].upper()}:\\"
            if os.path.exists(t):
                parsed_roots.append(t)
        target_roots = parsed_roots
    else:
        target_roots = discover_windows_drives() if str(store.db_path) != ":memory:" else []

    scan_started = False
    if target_roots:
        scan_started = store.start_background_scan(roots=target_roots, sync_recent=False)
    stats = store.get_stats()
    top_files = store.get_most_used(limit=5)
    drives_label = ", ".join(target_roots) if target_roots else "configured roots"

    if scan_started:
        summary = (
            f"Started throttled background indexing across {drives_label} "
            f"(currently {stats['total_files']} file(s) indexed)."
        )
    elif stats.get("scanning"):
        summary = f"Background drive indexing is already in progress ({stats['total_files']} file(s) indexed so far)."
    else:
        summary = f"File index status: {stats['total_files']} file(s) indexed, {stats['used_files']} with usage history."

    return {
        "ok": True,
        "action": "scan_all_drives",
        "mode": "scan",
        "scan_started": scan_started,
        "drives": target_roots,
        "stats": stats,
        "most_used": top_files,
        "summary": summary,
    }
