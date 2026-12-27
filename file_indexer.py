"""file_indexer.py - All-Drives Frecency File Indexer & Active Windows Explorer Resolver.

Pure Python stdlib (optional win32com in-process COM when installed, with PowerShell/ctypes fallback).
Stores its WAL SQLite + FTS5 index in model/memory/file_index.db cleanly separated from memory.db
and knowledge_graph.db.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import re
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional
from urllib.parse import unquote, urlparse

from security_core.file_policy import is_sensitive_file

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_FILE_INDEX_DB_PATH = ROOT_DIR / "model" / "memory" / "file_index.db"
DEFAULT_SEARCH_ROOTS = [
    Path.home() / "Desktop",
    Path.home() / "Documents",
    Path.home() / "Downloads",
    ROOT_DIR,
]

INDEX_STALE_SECONDS = 6 * 3600.0
SKIP_RULES_VERSION = "2"
BATCH_SIZE = 500
COOPERATIVE_YIELD_S = 0.005

SKIP_DIR_NAMES = frozenset({
    "$recycle.bin",
    "system volume information",
    "node_modules",
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
    ".idea",
    ".vscode",
    "recovery",
    "windows.old",
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    "appdata",
    "cacheddata",
    "code cache",
    "gpucache",
    "indexeddb",
    "local storage",
    "session storage",
    "crashdumps",
    "logs",
    "site-packages",
    "dist-packages",
})

SKIP_SUBPATH_FRAGMENTS = (
    "/windows/winsxs",
    "/windows/installer",
    "/windows/servicing",
    "/windows/softwaredistribution",
    "/programdata/package cache",
    "/appdata/local/temp",
    "/appdata/local/packages",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    name_lower TEXT NOT NULL,
    ext TEXT NOT NULL DEFAULT '',
    drive TEXT NOT NULL DEFAULT '',
    parent_dir TEXT NOT NULL DEFAULT '',
    size_bytes INTEGER NOT NULL DEFAULT 0,
    mtime REAL NOT NULL DEFAULT 0.0,
    use_count INTEGER NOT NULL DEFAULT 0,
    last_used_at REAL NOT NULL DEFAULT 0.0,
    indexed_at REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_files_name_lower ON files(name_lower);
CREATE INDEX IF NOT EXISTS idx_files_use_count ON files(use_count DESC, last_used_at DESC);
CREATE INDEX IF NOT EXISTS idx_files_drive ON files(drive);

CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
    name,
    parent_dir,
    path,
    content='files',
    content_rowid='rowid',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS files_ai AFTER INSERT ON files BEGIN
    INSERT INTO files_fts(rowid, name, parent_dir, path)
    VALUES (new.rowid, new.name, new.parent_dir, new.path);
END;

CREATE TRIGGER IF NOT EXISTS files_ad AFTER DELETE ON files BEGIN
    INSERT INTO files_fts(files_fts, rowid, name, parent_dir, path)
    VALUES ('delete', old.rowid, old.name, old.parent_dir, old.path);
END;

CREATE TRIGGER IF NOT EXISTS files_au AFTER UPDATE ON files
WHEN old.name != new.name OR old.parent_dir != new.parent_dir OR old.path != new.path
BEGIN
    INSERT INTO files_fts(files_fts, rowid, name, parent_dir, path)
    VALUES ('delete', old.rowid, old.name, old.parent_dir, old.path);
    INSERT INTO files_fts(rowid, name, parent_dir, path)
    VALUES (new.rowid, new.name, new.parent_dir, new.path);
END;

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_UPSERT_FILE_SQL = """
INSERT INTO files (
    path, name, name_lower, ext, drive, parent_dir,
    size_bytes, mtime, use_count, last_used_at, indexed_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0.0, ?)
ON CONFLICT(path) DO UPDATE SET
    name = excluded.name,
    name_lower = excluded.name_lower,
    ext = excluded.ext,
    drive = excluded.drive,
    parent_dir = excluded.parent_dir,
    size_bytes = excluded.size_bytes,
    mtime = excluded.mtime,
    indexed_at = excluded.indexed_at
"""


def _norm_path(path_str: str) -> str:
    return os.path.normpath(str(path_str or "").strip())


def _extract_drive(path_str: str) -> str:
    drive, _ = os.path.splitdrive(path_str)
    return drive.upper()


def _should_skip_dir(full_dir_path: str, dir_name: str, *, scan_root: str = "") -> bool:
    name_l = dir_name.lower()
    if name_l in SKIP_DIR_NAMES or (name_l.startswith(".") and name_l != "."):
        return True
    if scan_root:
        try:
            rel = os.path.relpath(full_dir_path, scan_root)
            slash_path = "/" + rel.replace("\\", "/").lstrip("/").lower()
        except ValueError:
            slash_path = full_dir_path.replace("\\", "/").lower()
    else:
        slash_path = full_dir_path.replace("\\", "/").lower()
    return any(frag in slash_path for frag in SKIP_SUBPATH_FRAGMENTS)


def _is_path_in_skipped_dir(file_path: str, *, scan_root: str = "") -> bool:
    """Return True if any directory segment under scan_root (or drive) belongs to skipped OS/cache dirs."""
    parent = Path(file_path).parent
    if scan_root:
        try:
            rel = os.path.relpath(str(parent), str(scan_root))
            if rel.startswith(".."):
                return False
            parts = [p for p in Path(rel).parts if p not in ("", ".", "\\", "/")]
        except ValueError:
            return False
        slash_rel = "/" + rel.replace("\\", "/").lstrip("/").lower()
    else:
        parts = [p for p in parent.parts if not p.endswith(":\\") and p not in ("", ".", "\\", "/")]
        slash_rel = str(parent).replace("\\", "/").lower()

    for seg in parts:
        seg_l = seg.lower()
        if seg_l in SKIP_DIR_NAMES or (seg_l.startswith(".") and seg_l != "."):
            return True
    return any(frag in slash_rel for frag in SKIP_SUBPATH_FRAGMENTS)


def _parse_filename_extension_query(clean_q: str) -> tuple[bool, str, str, str]:
    """Return (has_ext, q_name_lower, q_stem_lower, q_ext_lower) for filename-with-extension queries."""
    if not clean_q or "\\" in clean_q or "/" in clean_q:
        return (False, "", "", "")
    name_l = Path(clean_q).name.lower()
    if not re.match(r"^(?:\.[A-Za-z0-9]{1,8}|[A-Za-z0-9_\-. ]+\.[A-Za-z0-9]{1,8})$", name_l):
        return (False, "", "", "")
    p = Path(name_l)
    ext_l = p.suffix.lower() if p.suffix else (name_l if name_l.startswith(".") else "")
    stem_l = p.stem.lower()
    return (True, name_l, stem_l, ext_l)


def _normalize_search_term(term: str) -> str:
    return re.sub(r"[\s_\-]+", "", (term or "").lower())


def _fts_query(query: str) -> Optional[str]:
    tokens = [tok for tok in re.findall(r"[A-Za-z0-9]+", query or "") if len(tok) >= 1]
    if not tokens:
        return None
    return " ".join(f'"{tok}"*' for tok in tokens[:6])


def _file_url_to_path(location_url: str) -> Optional[str]:
    """Decode a Shell.Application file:// URL into a local normalized directory path."""
    url = (location_url or "").strip()
    if not url.lower().startswith("file://"):
        return None
    parsed = urlparse(url)
    path_part = unquote(parsed.path or "")
    if parsed.netloc:
        candidate = f"\\\\{parsed.netloc}{path_part.replace('/', '\\')}"
    else:
        if re.match(r"^/[A-Za-z]:", path_part):
            path_part = path_part[1:]
        candidate = path_part
    norm = _norm_path(candidate)
    if norm and os.path.isdir(norm):
        return norm
    return None


def _get_hwnd_z_order() -> Dict[int, int]:
    """Map visible top-level window HWNDs to Z-order rank (0 = foreground/topmost)."""
    if platform.system() != "Windows":
        return {}
    order: Dict[int, int] = {}
    try:
        user32 = ctypes.windll.user32
        fg = int(user32.GetForegroundWindow() or 0)
        if fg:
            order[fg] = 0
        hwnd = int(user32.GetTopWindow(None) or 0)
        rank = 1
        seen: set[int] = set()
        while hwnd and hwnd not in seen and rank < 512:
            seen.add(hwnd)
            if hwnd not in order:
                order[hwnd] = rank
                rank += 1
            hwnd = int(user32.GetWindow(hwnd, 2) or 0)  # GW_HWNDNEXT = 2
    except Exception:
        pass
    return order


def _get_explorer_windows_com() -> Optional[List[tuple[int, str]]]:
    try:
        import pythoncom  # type: ignore
        import win32com.client  # type: ignore
    except ImportError:
        return None

    results: List[tuple[int, str]] = []
    pythoncom.CoInitialize()
    try:
        shell_app = win32com.client.Dispatch("Shell.Application")
        windows = shell_app.Windows()
        for win in windows:
            try:
                loc = str(getattr(win, "LocationURL", "") or "")
                folder = _file_url_to_path(loc)
                if not folder:
                    continue
                hwnd = int(getattr(win, "HWND", 0) or 0)
                results.append((hwnd, folder))
            except Exception:
                continue
        return results
    except Exception:
        return None
    finally:
        try:
            pythoncom.CoUninitialize()
        except Exception:
            pass


def _get_explorer_windows_powershell(timeout_s: float = 2.0) -> List[tuple[int, str]]:
    if platform.system() != "Windows":
        return []
    ps_cmd = (
        "$s = New-Object -ComObject Shell.Application; "
        "foreach ($w in $s.Windows()) { "
        "if ($w.LocationURL) { Write-Output ($w.HWND.ToString() + '|' + $w.LocationURL) } "
        "}"
    )
    results: List[tuple[int, str]] = []
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            creationflags=flags,
        )
        if proc.returncode != 0 or not proc.stdout:
            return []
        for line in proc.stdout.splitlines():
            if "|" not in line:
                continue
            hwnd_raw, url_raw = line.split("|", 1)
            folder = _file_url_to_path(url_raw)
            if not folder:
                continue
            try:
                hwnd = int(hwnd_raw.strip() or 0)
            except ValueError:
                hwnd = 0
            results.append((hwnd, folder))
    except Exception:
        return []
    return results


def get_open_explorer_folders() -> List[str]:
    """Return currently open File Explorer directory paths ordered by active/Z-order."""
    if platform.system() != "Windows":
        return []

    raw_windows = _get_explorer_windows_com()
    if raw_windows is None:
        raw_windows = _get_explorer_windows_powershell()
    if not raw_windows:
        return []

    z_order = _get_hwnd_z_order()
    scored = sorted(
        enumerate(raw_windows),
        key=lambda item: (z_order.get(item[1][0], 999999), item[0]),
    )
    folders: List[str] = []
    seen_lower: set[str] = set()
    for _, (_, folder) in scored:
        norm = _norm_path(folder)
        key = norm.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            folders.append(norm)
    return folders


def search_open_explorer_folders(
    query: str,
    max_depth: int = 1,
    *,
    explorer_folders: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Search active File Explorer folders (foreground-first) up to max_depth."""
    clean_q = (query or "").strip()
    if not clean_q:
        return []
    folders = list(explorer_folders) if explorer_folders is not None else get_open_explorer_folders()
    if not folders:
        return []

    q_name = Path(clean_q).name.lower()
    q_stem = Path(q_name).stem.lower()
    q_norm = _normalize_search_term(clean_q)
    has_ext, _, ext_stem, ext_sfx = _parse_filename_extension_query(clean_q)
    depth_limit = max(0, int(max_depth))

    hits: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for f_idx, base_dir in enumerate(folders):
        if not base_dir or not os.path.isdir(base_dir):
            continue
        stack: List[tuple[str, int]] = [(base_dir, 0)]
        while stack:
            curr_dir, depth = stack.pop(0)
            try:
                with os.scandir(curr_dir) as it:
                    entries = list(it)
            except OSError:
                continue

            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if depth < depth_limit and not _should_skip_dir(entry.path, entry.name, scan_root=base_dir):
                            stack.append((entry.path, depth + 1))
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                except OSError:
                    continue

                fname = entry.name
                fname_l = fname.lower()
                stem_l = Path(fname_l).stem.lower()
                ext_l = Path(fname_l).suffix.lower() if Path(fname_l).suffix else (fname_l if fname_l.startswith(".") else "")
                norm_f = _normalize_search_term(fname)

                if has_ext:
                    stem_match = (ext_stem in stem_l) or (ext_stem and _normalize_search_term(ext_stem) in _normalize_search_term(stem_l))
                    matched = (fname_l == q_name) or (stem_match and (not ext_sfx or ext_l == ext_sfx))
                else:
                    matched = (q_name in fname_l) or (q_norm and q_norm in norm_f)
                if not matched:
                    continue

                full_p = _norm_path(entry.path)
                if is_sensitive_file(full_p):
                    continue
                low_key = full_p.lower()
                if low_key in seen:
                    continue
                seen.add(low_key)

                if fname_l == q_name:
                    tier = 0
                elif stem_l == q_name or (q_stem and stem_l == q_stem):
                    tier = 1
                elif fname_l.startswith(q_name):
                    tier = 2
                else:
                    tier = 3

                try:
                    mtime = float(entry.stat(follow_symlinks=False).st_mtime)
                except OSError:
                    mtime = 0.0

                hits.append({
                    "path": full_p,
                    "name": fname,
                    "parent_dir": _norm_path(curr_dir),
                    "open_folder": _norm_path(base_dir),
                    "folder_rank": f_idx,
                    "match_tier": tier,
                    "exact": tier == 0,
                    "mtime": mtime,
                    "in_open_folder": True,
                })

    hits.sort(key=lambda h: (h["folder_rank"], h["match_tier"], -h["mtime"]))
    return hits


def _is_system_drive_root(root_path: str) -> bool:
    sys_drv = (os.environ.get("SystemDrive") or "C:").rstrip("\\/").upper() + "\\"
    norm = os.path.normcase(_norm_path(root_path)).rstrip("\\/") + "\\"
    return norm == os.path.normcase(sys_drv)


def discover_windows_drives(include_removable: bool = True) -> List[str]:
    """Return ready Windows drives with non-system data drives (F:, D:, ...) ordered before C:\\."""
    if platform.system() != "Windows":
        return []
    discovered: List[tuple[int, str]] = []
    DRIVE_REMOVABLE = 2
    DRIVE_FIXED = 3
    repo_drive = _extract_drive(str(ROOT_DIR))
    try:
        k32 = ctypes.windll.kernel32
        prev_mode = k32.SetErrorMode(0x0001)  # SEM_FAILCRITICALERRORS suppresses empty-drive dialogs
        try:
            mask = int(k32.GetLogicalDrives() or 0)
            for idx in range(2, 26):  # C: (2) through Z: (25)
                if not (mask & (1 << idx)):
                    continue
                root = f"{chr(ord('A') + idx)}:\\"
                dtype = int(k32.GetDriveTypeW(ctypes.c_wchar_p(root)))
                if dtype == DRIVE_FIXED or (include_removable and dtype == DRIVE_REMOVABLE):
                    if os.path.exists(root):
                        if _is_system_drive_root(root):
                            prio = 2
                        elif _extract_drive(root) == repo_drive:
                            prio = 0
                        else:
                            prio = 1
                        discovered.append((prio, root))
        finally:
            k32.SetErrorMode(prev_mode)
    except Exception:
        candidates = [d for d in ("F:\\", "D:\\", "E:\\", "C:\\") if os.path.exists(d)]
        return candidates
    discovered.sort(key=lambda item: (item[0], item[1]))
    return [root for _, root in discovered]


def _resolve_lnk_batch_com(lnk_paths: List[Path]) -> Dict[str, tuple[str, float]]:
    try:
        import pythoncom  # type: ignore
        import win32com.client  # type: ignore
    except ImportError:
        return {}

    resolved: Dict[str, tuple[str, float]] = {}
    pythoncom.CoInitialize()
    try:
        shell = win32com.client.Dispatch("WScript.Shell")
        for lnk in lnk_paths:
            try:
                target = str(shell.CreateShortCut(str(lnk)).Targetpath or "").strip()
                if target and os.path.isfile(target):
                    resolved[str(lnk)] = (_norm_path(target), float(lnk.stat().st_mtime))
            except Exception:
                continue
    except Exception:
        return {}
    finally:
        try:
            pythoncom.CoUninitialize()
        except Exception:
            pass
    return resolved


def _resolve_lnk_batch_powershell(lnk_paths: List[Path], timeout_s: float = 3.0) -> Dict[str, tuple[str, float]]:
    if platform.system() != "Windows" or not lnk_paths:
        return {}
    resolved: Dict[str, tuple[str, float]] = {}
    recent_dir = str(lnk_paths[0].parent).replace("'", "''")
    limit = len(lnk_paths)
    ps_cmd = (
        "$sh = New-Object -ComObject WScript.Shell; "
        f"Get-ChildItem -LiteralPath '{recent_dir}' -Filter '*.lnk' -ErrorAction SilentlyContinue "
        "| Sort-Object LastWriteTime -Descending "
        f"| Select-Object -First {limit} "
        "| ForEach-Object { "
        "$t = $sh.CreateShortcut($_.FullName).TargetPath; "
        "if ($t) { "
        "$ts = ([DateTimeOffset]$_.LastWriteTimeUtc).ToUnixTimeSeconds(); "
        "Write-Output ($_.FullName + '|' + $ts + '|' + $t) "
        "} }"
    )
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            creationflags=flags,
        )
        if proc.returncode == 0 and proc.stdout:
            for line in proc.stdout.splitlines():
                parts = line.split("|", 2)
                if len(parts) != 3:
                    continue
                lnk_s, ts_s, tgt = parts
                if os.path.isfile(tgt):
                    try:
                        ts_val = float(ts_s)
                    except ValueError:
                        ts_val = time.time()
                    resolved[lnk_s] = (_norm_path(tgt), ts_val)
    except Exception:
        pass
    return resolved


class FileIndexStore:
    """Thread-safe WAL SQLite + FTS5 cross-drive index with usage frequency ranking."""

    def __init__(self, db_path: str | Path = DEFAULT_FILE_INDEX_DB_PATH) -> None:
        self.db_path: str | Path = ":memory:" if str(db_path) == ":memory:" else Path(db_path)
        if isinstance(self.db_path, Path):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn_target = str(self.db_path)
        else:
            conn_target = ":memory:"

        self._lock = threading.RLock()
        self._closed = False
        self.conn = sqlite3.connect(conn_target, timeout=5.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")
            self.conn.execute("PRAGMA busy_timeout=5000;")
            self.conn.execute("PRAGMA temp_store=MEMORY;")
            self.conn.executescript(_SCHEMA)
            self.conn.commit()

        self._scan_lock = threading.Lock()
        self._scan_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._scanning = False

    def close(self) -> None:
        self._closed = True
        self.stop_background_scan(timeout=3.0)
        with self._lock:
            try:
                self.conn.commit()
            except Exception:
                pass
            try:
                self.conn.close()
            except Exception:
                pass

    def _set_meta(self, key: str, value: str) -> None:
        with self._lock:
            if self._closed:
                return
            self.conn.execute(
                "INSERT INTO index_meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )
            self.conn.commit()

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock:
            row = self.conn.execute("SELECT value FROM index_meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row is not None else default

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            total = int(self.conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
            used = int(self.conn.execute("SELECT COUNT(*) FROM files WHERE use_count > 0").fetchone()[0])
            rows = self.conn.execute("SELECT key, value FROM index_meta").fetchall()
            meta = {str(r["key"]): str(r["value"]) for r in rows}
        last_scan = float(meta.get("last_scan_at") or 0.0) if meta.get("last_scan_at") else 0.0
        return {
            "total_files": total,
            "used_files": used,
            "last_scan_at": last_scan,
            "age_seconds": (time.time() - last_scan) if last_scan > 0 else None,
            "scanned_drives": meta.get("scanned_drives", ""),
            "skip_rules_version": meta.get("skip_rules_version", ""),
            "scanning": bool(self._scanning),
        }

    def is_stale(self, max_age_seconds: float = INDEX_STALE_SECONDS) -> bool:
        stats = self.get_stats()
        if stats["total_files"] == 0 or not stats["last_scan_at"]:
            return True
        if stats.get("skip_rules_version") != SKIP_RULES_VERSION:
            return True
        return (time.time() - float(stats["last_scan_at"])) >= float(max_age_seconds)

    def _build_skipped_sql_where(self, norm_roots: List[str]) -> tuple[str, List[Any]]:
        """Build parameterized SQL WHERE clause matching skipped OS/cache dir segments and sensitive names."""
        skip_segs = sorted(SKIP_DIR_NAMES)
        sub_frags = [f.rstrip("/") for f in SKIP_SUBPATH_FRAGMENTS]
        seg_likes = [f"%\\{seg}\\%" for seg in skip_segs] + [f"%{frag.replace('/', '\\')}\\%" for frag in sub_frags] + ["%\\.%"]
        sens_clauses = [
            "name_lower = '.env'",
            "name_lower LIKE '.env.%'",
            "ext IN ('.pem', '.key', '.p12', '.pfx', '.kdbx', '.jks', '.keystore')",
        ]

        if norm_roots:
            root_clauses: List[str] = []
            params: List[Any] = []
            for rc in norm_roots:
                base = rc.rstrip("\\/").lower()
                if not base:
                    continue
                pref_l = base + "\\"
                rel_expr = f"(SUBSTR(REPLACE(LOWER(parent_dir), '/', '\\'), {len(base) + 1}) || '\\')"
                like_group = " OR ".join(f"{rel_expr} LIKE ?" for _ in seg_likes)
                root_clauses.append(f"(REPLACE(LOWER(path), '/', '\\') LIKE ? AND ({like_group}))")
                params.append(f"{pref_l}%")
                params.extend(seg_likes)
            if root_clauses:
                where_sql = "(" + " OR ".join(root_clauses + sens_clauses) + ")"
                return where_sql, params

        dir_expr = "('\\' || REPLACE(LOWER(parent_dir), '/', '\\') || '\\')"
        dir_clauses = [f"{dir_expr} LIKE ?" for _ in seg_likes]
        return "(" + " OR ".join(dir_clauses + sens_clauses) + ")", list(seg_likes)

    def cleanup_skipped_rows(
        self,
        *,
        roots: Optional[Iterable[str | Path]] = None,
        stop_event: Optional[threading.Event] = None,
        chunk_size: int = 1000,
        yield_seconds: float = COOPERATIVE_YIELD_S,
    ) -> int:
        """Delete already-indexed rows inside skipped OS/cache folders using chunked yield-friendly SQL."""
        ev = stop_event or self._stop_event
        norm_roots = [os.path.normcase(_norm_path(str(r))) for r in roots if str(r).strip()] if roots is not None else []
        where_sql, params = self._build_skipped_sql_where(norm_roots)
        lim = max(100, int(chunk_size))
        delete_sql = (
            f"DELETE FROM files WHERE rowid IN ("
            f"SELECT rowid FROM files WHERE {where_sql} LIMIT ?"
            f")"
        )
        deleted = 0
        completed = False
        while not (ev is not None and ev.is_set()) and not self._closed:
            with self._lock:
                if self._closed:
                    break
                cur = self.conn.execute(delete_sql, (*params, lim))
                rc = int(cur.rowcount or 0)
                if rc > 0:
                    self.conn.commit()
            if rc <= 0:
                completed = True
                break
            deleted += rc
            if yield_seconds > 0:
                if ev is not None:
                    if ev.wait(yield_seconds):
                        break
                else:
                    time.sleep(yield_seconds)

        if completed and not self._closed and not (ev is not None and ev.is_set()):
            self._set_meta("skip_rules_version", SKIP_RULES_VERSION)
        return deleted

    def _flush_batch(self, batch: List[tuple[Any, ...]]) -> None:
        if not batch or self._closed:
            return
        with self._lock:
            if self._closed:
                return
            self.conn.executemany(_UPSERT_FILE_SQL, batch)
            self.conn.commit()

    def _prune_deleted(
        self,
        scanned_roots: List[str],
        seen_paths: set[str],
        stop_event: threading.Event,
        yield_seconds: float = COOPERATIVE_YIELD_S,
    ) -> int:
        deleted = 0
        norm_roots = [os.path.normcase(_norm_path(r)) for r in scanned_roots]
        with self._lock:
            if self._closed:
                return 0
            rows = self.conn.execute("SELECT path FROM files").fetchall()
        stale: List[tuple[str,]] = []
        for row in rows:
            if stop_event.is_set() or self._closed:
                return deleted
            p = str(row["path"])
            p_case = os.path.normcase(_norm_path(p))
            in_scanned_scope = any(
                p_case == root_c or p_case.startswith(root_c.rstrip("\\/") + os.sep) or (root_c.endswith(":\\") and p_case.startswith(root_c))
                for root_c in norm_roots
            )
            if in_scanned_scope and p_case not in seen_paths and not os.path.exists(p):
                stale.append((p,))
        for idx in range(0, len(stale), 1000):
            if stop_event.is_set() or self._closed:
                break
            chunk = stale[idx : idx + 1000]
            with self._lock:
                if self._closed:
                    break
                self.conn.executemany("DELETE FROM files WHERE path = ?", chunk)
                self.conn.commit()
            deleted += len(chunk)
            if yield_seconds > 0 and stop_event.wait(yield_seconds):
                break
        return deleted

    def scan_roots(
        self,
        roots: Optional[Iterable[str | Path]] = None,
        *,
        stop_event: Optional[threading.Event] = None,
        yield_seconds: float = COOPERATIVE_YIELD_S,
        prune_deleted: bool = True,
    ) -> Dict[str, Any]:
        """Scan directories incrementally without holding the SQLite lock during filesystem walks."""
        ev = stop_event or self._stop_event
        target_roots = (
            [_norm_path(str(r)) for r in roots if str(r).strip()]
            if roots is not None
            else discover_windows_drives()
        )
        target_roots = [r for r in target_roots if os.path.exists(r)]
        target_roots.sort(key=lambda r: 1 if _is_system_drive_root(r) else 0)
        seen_paths_case: set[str] = set()
        batch: List[tuple[Any, ...]] = []
        indexed_count = 0
        now_ts = time.time()

        self._scanning = True
        try:
            self.cleanup_skipped_rows(roots=target_roots, stop_event=ev, yield_seconds=yield_seconds)
            for root_dir in target_roots:
                if ev.is_set() or self._closed:
                    break
                stack: List[str] = [root_dir]
                while stack:
                    if ev.is_set():
                        break
                    curr_dir = stack.pop()
                    try:
                        with os.scandir(curr_dir) as it:
                            entries = list(it)
                    except OSError:
                        continue

                    pending_dirs: List[str] = []
                    for entry in entries:
                        if ev.is_set():
                            break
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if not _should_skip_dir(entry.path, entry.name, scan_root=root_dir):
                                    pending_dirs.append(entry.path)
                                continue
                            if not entry.is_file(follow_symlinks=False):
                                continue
                        except OSError:
                            continue

                        full_p = _norm_path(entry.path)
                        if is_sensitive_file(full_p):
                            continue

                        try:
                            st = entry.stat(follow_symlinks=False)
                            size_b = int(st.st_size)
                            mtime = float(st.st_mtime)
                        except OSError:
                            size_b = 0
                            mtime = 0.0

                        name = entry.name
                        ext = Path(name).suffix.lower()
                        drive = _extract_drive(full_p)
                        parent = _norm_path(curr_dir)
                        seen_paths_case.add(os.path.normcase(full_p))
                        batch.append((full_p, name, name.lower(), ext, drive, parent, size_b, mtime, now_ts))

                        if len(batch) >= BATCH_SIZE:
                            self._flush_batch(batch)
                            indexed_count += len(batch)
                            batch.clear()
                            if yield_seconds > 0:
                                ev.wait(yield_seconds)

                    # Prioritize Users subtree first on root scan (LIFO stack -> push Users last)
                    if pending_dirs:
                        if _norm_path(curr_dir).lower() == _norm_path(root_dir).lower():
                            users_dirs = [d for d in pending_dirs if Path(d).name.lower() == "users"]
                            other_dirs = [d for d in pending_dirs if Path(d).name.lower() != "users"]
                            stack.extend(other_dirs)
                            stack.extend(users_dirs)
                        else:
                            stack.extend(pending_dirs)

            if batch and not ev.is_set():
                self._flush_batch(batch)
                indexed_count += len(batch)
                batch.clear()
            elif batch:
                # Commit accumulated batch before returning on partial abort
                self._flush_batch(batch)
                indexed_count += len(batch)
                batch.clear()

            pruned = 0
            if prune_deleted and not ev.is_set() and not self._closed and target_roots:
                pruned = self._prune_deleted(target_roots, seen_paths_case, ev, yield_seconds=yield_seconds)

            if not ev.is_set() and not self._closed:
                self._set_meta("last_scan_at", str(time.time()))
                self._set_meta("last_scan_count", str(indexed_count))
                self._set_meta("scanned_drives", ",".join(target_roots))
                self._set_meta("skip_rules_version", SKIP_RULES_VERSION)

            return {
                "ok": True,
                "aborted": bool(ev.is_set() or self._closed),
                "roots": target_roots,
                "indexed": indexed_count,
                "pruned": pruned,
            }
        finally:
            self._scanning = False

    def start_background_scan(
        self,
        roots: Optional[Iterable[str | Path]] = None,
        *,
        sync_recent: bool = True,
        on_complete: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> bool:
        """Start a non-blocking daemon background scan if one is not already active."""
        if roots is None and _is_test_env() and self.db_path != DEFAULT_FILE_INDEX_DB_PATH:
            return False
        with self._scan_lock:
            if self._closed or (self._scan_thread is not None and self._scan_thread.is_alive()):
                return False
            self._stop_event.clear()

            def _runner() -> None:
                try:
                    if sync_recent and not (self._stop_event.is_set() or self._closed):
                        try:
                            self.sync_windows_recent()
                        except sqlite3.ProgrammingError:
                            if self._closed or self._stop_event.is_set():
                                return
                            raise
                        except Exception:
                            pass
                    if self._stop_event.is_set() or self._closed:
                        return
                    res = self.scan_roots(roots=roots, stop_event=self._stop_event)
                    if on_complete is not None and not self._closed:
                        try:
                            on_complete(res)
                        except Exception:
                            pass
                except sqlite3.ProgrammingError:
                    if not self._closed and not self._stop_event.is_set():
                        raise
                except Exception:
                    if not self._closed and not self._stop_event.is_set():
                        raise

            self._scan_thread = threading.Thread(target=_runner, name="FileIndexScanner", daemon=True)
            self._scan_thread.start()
            return True

    def stop_background_scan(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        t = self._scan_thread
        if t is not None and t.is_alive() and threading.current_thread() is not t:
            t.join(timeout=timeout)

    def record_file_use(self, path: str, weight: int = 1, used_at: Optional[float] = None) -> bool:
        """Increment file use_count and update last_used_at (never tracks sensitive files)."""
        raw = str(path or "").strip().strip('"').strip("'")
        if not raw:
            return False
        norm = _norm_path(raw)
        if is_sensitive_file(norm):
            return False

        w = max(1, int(weight))
        ts = float(used_at) if used_at is not None else time.time()
        p_obj = Path(norm)
        name = p_obj.name or norm
        parent = _norm_path(str(p_obj.parent))
        ext = p_obj.suffix.lower()
        drive = _extract_drive(norm)
        try:
            st = os.stat(norm)
            size_b = int(st.st_size)
            mtime = float(st.st_mtime)
        except OSError:
            size_b = 0
            mtime = ts

        with self._lock:
            if self._closed:
                return False
            self.conn.execute(
                """
                INSERT INTO files (
                    path, name, name_lower, ext, drive, parent_dir,
                    size_bytes, mtime, use_count, last_used_at, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    name = excluded.name,
                    name_lower = excluded.name_lower,
                    ext = excluded.ext,
                    drive = excluded.drive,
                    parent_dir = excluded.parent_dir,
                    size_bytes = CASE WHEN excluded.size_bytes > 0 THEN excluded.size_bytes ELSE files.size_bytes END,
                    mtime = CASE WHEN excluded.mtime > 0 THEN excluded.mtime ELSE files.mtime END,
                    use_count = files.use_count + ?,
                    last_used_at = MAX(files.last_used_at, ?),
                    indexed_at = excluded.indexed_at
                """,
                (norm, name, name.lower(), ext, drive, parent, size_b, mtime, w, ts, time.time(), w, ts),
            )
            self.conn.commit()
        return True

    def sync_windows_recent(self, recent_dir: Optional[str | Path] = None, limit: int = 80) -> int:
        """Seed initial frecency counts from Windows Recent *.lnk shortcuts."""
        if recent_dir is None:
            if platform.system() != "Windows":
                return 0
            appdata = os.environ.get("APPDATA", "").strip()
            if not appdata:
                return 0
            r_path = Path(appdata) / "Microsoft" / "Windows" / "Recent"
        else:
            r_path = Path(recent_dir)

        if not r_path.is_dir():
            return 0

        try:
            lnk_files = sorted(
                r_path.glob("*.lnk"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[: max(1, int(limit))]
        except OSError:
            return 0

        if not lnk_files:
            return 0

        resolved = _resolve_lnk_batch_com(lnk_files)
        if not resolved:
            resolved = _resolve_lnk_batch_powershell(lnk_files)

        seeded = 0
        for _, (target_path, lnk_mtime) in resolved.items():
            if self._stop_event.is_set() or self._closed:
                break
            if is_sensitive_file(target_path) or not os.path.isfile(target_path):
                continue
            with self._lock:
                if self._closed:
                    break
                existing = self.conn.execute(
                    "SELECT use_count, last_used_at FROM files WHERE path = ?",
                    (target_path,),
                ).fetchone()
            # Only bump once per newer Recent timestamp so restarts do not endlessly inflate counts
            if existing is None or float(existing["last_used_at"] or 0.0) < (lnk_mtime - 1.0):
                if self.record_file_use(target_path, weight=1, used_at=lnk_mtime):
                    seeded += 1

        if seeded:
            self._set_meta("last_recent_sync_at", str(time.time()))
        return seeded

    def get_most_used(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Return top most-used non-sensitive files currently stored in the index."""
        lim = max(1, int(limit))
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM files WHERE use_count > 0 ORDER BY use_count DESC, last_used_at DESC, mtime DESC LIMIT ?",
                (lim * 2,),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            p = str(r["path"])
            if is_sensitive_file(p):
                continue
            if os.path.exists(p):
                item = dict(r)
                item["in_open_folder"] = False
                out.append(item)
                if len(out) >= lim:
                    break
        return out

    def search_directories(self, query: str, *, limit: int = 10) -> List[str]:
        """Return distinct existing parent directories matching query across indexed drives."""
        clean_q = (query or "").strip().lower()
        if not clean_q:
            return []
        q_norm = _normalize_search_term(clean_q)
        lim = max(1, int(limit))
        with self._lock:
            rows = self.conn.execute(
                "SELECT DISTINCT parent_dir FROM files WHERE LOWER(parent_dir) LIKE ? ORDER BY use_count DESC, last_used_at DESC LIMIT ?",
                (f"%{clean_q}%", lim * 3),
            ).fetchall()
        matched: List[str] = []
        seen: set[str] = set()
        for r in rows:
            d = str(r["parent_dir"] or "")
            if not d:
                continue
            dname = Path(d).name.lower()
            if (clean_q in dname or (q_norm and q_norm in _normalize_search_term(dname))) and os.path.isdir(d):
                k = os.path.normcase(d)
                if k not in seen:
                    seen.add(k)
                    matched.append(d)
                    if len(matched) >= lim:
                        break
        return matched

    def list_directory(self, folder: str, *, limit: int = 20) -> List[Dict[str, Any]]:
        """List non-sensitive indexed files directly under folder sorted by frecency then recency."""
        clean_f = (folder or "").strip()
        if not clean_f:
            return []
        f_norm = _norm_path(clean_f)
        f_lower = f_norm.rstrip("\\/").lower()
        lim = max(1, int(limit))
        pref = f_lower + os.sep if not f_lower.endswith(":") else f_lower + "\\"
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT * FROM files
                WHERE LOWER(parent_dir) = ? OR LOWER(parent_dir) LIKE ?
                ORDER BY use_count DESC, last_used_at DESC, mtime DESC
                LIMIT ?
                """,
                (f_lower, f"{pref}%", lim * 3),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            p = str(r["path"])
            if is_sensitive_file(p) or _is_path_in_skipped_dir(p, scan_root=f_norm) or not os.path.exists(p):
                continue
            item = dict(r)
            item["in_open_folder"] = False
            out.append(item)
            if len(out) >= lim:
                break
        return out

    def search(
        self,
        query: str,
        *,
        folder: str = "",
        open_folders: Optional[List[str]] = None,
        limit: int = 15,
    ) -> List[Dict[str, Any]]:
        """Search indexed files/paths ranked by Open Explorer > Exact Match > Frecency."""
        clean_q = (query or "").strip()
        if not clean_q:
            return []

        q_lower = clean_q.lower()
        q_name = Path(q_lower).name
        q_stem = Path(q_name).stem
        q_norm = _normalize_search_term(clean_q)
        has_ext, ext_name, ext_stem, ext_sfx = _parse_filename_extension_query(clean_q)
        lim = max(1, int(limit))
        folder_norm = os.path.normcase(_norm_path(folder)) if (folder or "").strip() else ""

        fts_q = _fts_query(clean_q)
        like_pat = f"%{q_lower}%"
        rows_by_path: Dict[str, Dict[str, Any]] = {}

        with self._lock:
            candidates: List[sqlite3.Row] = []
            if has_ext:
                # Exact filename hits first so common extensions never drown in partial hits
                candidates.extend(
                    self.conn.execute(
                        "SELECT * FROM files WHERE name_lower = ? ORDER BY use_count DESC, last_used_at DESC, mtime DESC LIMIT 60",
                        (ext_name,),
                    ).fetchall()
                )
                candidates.extend(
                    self.conn.execute(
                        "SELECT * FROM files WHERE name_lower LIKE ? ORDER BY use_count DESC, last_used_at DESC, mtime DESC LIMIT 120",
                        (f"%{ext_stem}%",),
                    ).fetchall()
                )
            else:
                if fts_q:
                    try:
                        candidates.extend(
                            self.conn.execute(
                                """
                                SELECT f.* FROM files_fts
                                JOIN files f ON files_fts.rowid = f.rowid
                                WHERE files_fts MATCH ?
                                LIMIT 120
                                """,
                                (fts_q,),
                            ).fetchall()
                        )
                    except sqlite3.OperationalError:
                        pass
                candidates.extend(
                    self.conn.execute(
                        """
                        SELECT * FROM files
                        WHERE name_lower LIKE ? OR LOWER(path) LIKE ?
                        ORDER BY use_count DESC, last_used_at DESC, mtime DESC
                        LIMIT 120
                        """,
                        (like_pat, like_pat),
                    ).fetchall()
                )
            if not candidates and q_norm and q_norm != q_lower:
                candidates.extend(
                    self.conn.execute(
                        "SELECT * FROM files WHERE REPLACE(REPLACE(REPLACE(name_lower, ' ', ''), '_', ''), '-', '') LIKE ? LIMIT 80",
                        (f"%{q_norm}%",),
                    ).fetchall()
                )

        open_list = [os.path.normcase(_norm_path(f)) for f in (open_folders or []) if f]
        now_ts = time.time()

        for row in candidates:
            p = str(row["path"])
            if is_sensitive_file(p) or not os.path.exists(p):
                continue
            p_case = os.path.normcase(_norm_path(p))
            if folder_norm:
                dir_prefix = folder_norm if folder_norm.endswith(os.sep) else folder_norm + os.sep
                if not (p_case.startswith(dir_prefix) or p_case == folder_norm):
                    continue
            if p_case in rows_by_path:
                continue

            item = dict(row)
            name_l = str(item.get("name_lower") or "").lower()
            stem_l = Path(name_l).stem.lower()
            ext_l = Path(name_l).suffix.lower() if Path(name_l).suffix else (name_l if name_l.startswith(".") else "")
            if has_ext:
                stem_match = (ext_stem in stem_l) or (ext_stem and _normalize_search_term(ext_stem) in _normalize_search_term(stem_l))
                if not ((name_l == ext_name) or (stem_match and (not ext_sfx or ext_l == ext_sfx))):
                    continue
            parent_case = os.path.normcase(_norm_path(item.get("parent_dir") or ""))
            open_rank = next(
                (idx for idx, op in enumerate(open_list) if parent_case == op or parent_case.startswith(op.rstrip(os.sep) + os.sep)),
                None,
            )
            in_open = open_rank is not None
            item["in_open_folder"] = in_open

            use_cnt = int(item.get("use_count") or 0)
            last_used = float(item.get("last_used_at") or 0.0)
            mtime = float(item.get("mtime") or 0.0)

            score = 0.0
            if in_open:
                score += 1_000_000.0 + max(0, 50 - int(open_rank or 0)) * 2_000.0
            if name_l == q_name:
                score += 100_000.0
            elif stem_l == q_name or (q_stem and stem_l == q_stem):
                score += 50_000.0
            elif name_l.startswith(q_name):
                score += 10_000.0
            elif q_norm and q_norm in _normalize_search_term(name_l):
                score += 5_000.0

            score += use_cnt * 1_000.0
            if last_used > 0:
                age_days = max(0.0, (now_ts - last_used) / 86400.0)
                score += 500.0 / (1.0 + age_days)
            score += mtime / 1e10

            item["score"] = score
            item["exact"] = name_l == q_name
            rows_by_path[p_case] = item

        ranked = sorted(rows_by_path.values(), key=lambda r: float(r["score"]), reverse=True)
        return ranked[:lim]


_STORE_LOCK = threading.Lock()
_GLOBAL_FILE_INDEX_STORE: Optional[FileIndexStore] = None


def _is_test_env() -> bool:
    return ("unittest" in sys.modules) or bool(os.environ.get("PYTEST_CURRENT_TEST"))


def reset_file_index_store() -> None:
    """Close and clear the cached singleton store (keeps isolated tests from leaking paths)."""
    global _GLOBAL_FILE_INDEX_STORE
    with _STORE_LOCK:
        if _GLOBAL_FILE_INDEX_STORE is not None:
            _GLOBAL_FILE_INDEX_STORE.close()
            _GLOBAL_FILE_INDEX_STORE = None


def get_file_index_store(
    db_path: str | Path | None = None,
    *,
    reset: bool = False,
) -> FileIndexStore:
    """Return shared singleton FileIndexStore (uses isolated :memory: under unconfigured test runners)."""
    global _GLOBAL_FILE_INDEX_STORE
    with _STORE_LOCK:
        if db_path is None:
            if _GLOBAL_FILE_INDEX_STORE is not None and not reset:
                return _GLOBAL_FILE_INDEX_STORE
            target: str | Path = ":memory:" if _is_test_env() else DEFAULT_FILE_INDEX_DB_PATH
        else:
            target = ":memory:" if str(db_path) == ":memory:" else Path(db_path)

        if reset or _GLOBAL_FILE_INDEX_STORE is None or (
            db_path is not None and str(_GLOBAL_FILE_INDEX_STORE.db_path) != str(target)
        ):
            if _GLOBAL_FILE_INDEX_STORE is not None:
                _GLOBAL_FILE_INDEX_STORE.close()
            _GLOBAL_FILE_INDEX_STORE = FileIndexStore(db_path=target)
        return _GLOBAL_FILE_INDEX_STORE


def resolve_file_path(
    path_or_name: str,
    *,
    store: Optional[FileIndexStore] = None,
    search_roots: Optional[Iterable[Path]] = None,
    explorer_folders: Optional[List[str]] = None,
    record_use: bool = False,
) -> Dict[str, Any]:
    """Unified 4-tier file resolver: Explicit > Open File Explorer > All-Drives Frecency > Missing."""
    clean_p = str(path_or_name or "").strip().strip('"').strip("'")
    if not clean_p:
        return {"ok": False, "error": "Path or filename cannot be empty."}

    if is_sensitive_file(clean_p):
        return {
            "ok": False,
            "blocked": True,
            "error": f"Blocked by security policy: '{Path(clean_p).name}' is a protected sensitive file.",
        }

    # Tier 1: Explicit path (absolute, drive-prefixed, slash-separated, or direct under CWD / standard roots)
    cand = Path(clean_p)
    has_explicit_shape = cand.is_absolute() or bool(re.match(r"^[A-Za-z]:", clean_p)) or ("\\" in clean_p) or ("/" in clean_p)
    if cand.exists() and cand.is_file():
        resolved_str = _norm_path(str(cand.resolve()))
        if is_sensitive_file(resolved_str):
            return {
                "ok": False,
                "blocked": True,
                "error": f"Blocked by security policy: '{Path(resolved_str).name}' is a protected sensitive file.",
            }
        if record_use:
            (store or get_file_index_store()).record_file_use(resolved_str)
        return {"ok": True, "tier": "explicit", "path": resolved_str, "alternatives": []}

    if not has_explicit_shape:
        roots = list(search_roots) if search_roots is not None else list(DEFAULT_SEARCH_ROOTS)
        for base in roots:
            root_cand = Path(base) / clean_p
            if root_cand.exists() and root_cand.is_file():
                resolved_str = _norm_path(str(root_cand.resolve()))
                if is_sensitive_file(resolved_str):
                    return {
                        "ok": False,
                        "blocked": True,
                        "error": f"Blocked by security policy: '{Path(resolved_str).name}' is a protected sensitive file.",
                    }
                if record_use:
                    (store or get_file_index_store()).record_file_use(resolved_str)
                return {"ok": True, "tier": "explicit", "path": resolved_str, "alternatives": []}

    idx_store = store or get_file_index_store()
    open_dirs = list(explorer_folders) if explorer_folders is not None else get_open_explorer_folders()

    # Tier 2: Active File Explorer ("This PC") open folders (foreground-first, max_depth=1)
    open_hits = search_open_explorer_folders(clean_p, max_depth=1, explorer_folders=open_dirs)
    index_hits = idx_store.search(clean_p, open_folders=open_dirs, limit=8)

    if open_hits:
        best = open_hits[0]
        best_path = best["path"]
        seen_alts = {os.path.normcase(best_path)}
        alts: List[str] = []
        for cand_hit in open_hits[1:] + index_hits:
            cp = _norm_path(cand_hit["path"])
            ck = os.path.normcase(cp)
            if ck not in seen_alts:
                seen_alts.add(ck)
                alts.append(cp)
            if len(alts) >= 3:
                break
        if record_use:
            idx_store.record_file_use(best_path)
        return {
            "ok": True,
            "tier": "open_explorer",
            "path": best_path,
            "open_folder": best.get("open_folder", ""),
            "alternatives": alts,
        }

    # Tier 3: Cross-drive Frecency Index
    if index_hits:
        # Prefer exact filename match over substring if multiple exist (still preserving frecency order within exact)
        exact_hits = [h for h in index_hits if h.get("exact")]
        ordered = exact_hits + [h for h in index_hits if not h.get("exact")]
        best = ordered[0]
        best_path = _norm_path(best["path"])
        seen_alts = {os.path.normcase(best_path)}
        alts = []
        for cand_hit in ordered[1:]:
            cp = _norm_path(cand_hit["path"])
            ck = os.path.normcase(cp)
            if ck not in seen_alts:
                seen_alts.add(ck)
                alts.append(cp)
            if len(alts) >= 3:
                break
        if record_use:
            idx_store.record_file_use(best_path)
        return {
            "ok": True,
            "tier": "frecency_index",
            "path": best_path,
            "use_count": int(best.get("use_count") or 0),
            "alternatives": alts,
        }

    return {"ok": False, "error": f"Document not found at path or across indexed drives: {clean_p}"}
