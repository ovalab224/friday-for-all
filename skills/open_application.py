import functools
import os
import platform
import shutil
import subprocess

import needle

WINDOWS_APP_ALIASES = {
    "notepad": "notepad.exe",
    "calc": "calc.exe",
    "calculator": "calc.exe",
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "edge": "msedge.exe",
    "microsoft edge": "msedge.exe",
    "code": "code",
    "vs code": "code",
    "vscode": "code",
    "visual studio code": "code",
    "ide": "code",
    "code editor": "code",
    "coding app": "code",
    "coding application": "code",
    "terminal": "wt.exe",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "powershell": "powershell.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "files": "explorer.exe",
    "task manager": "taskmgr.exe",
    "taskmgr": "taskmgr.exe",
    "paint": "mspaint.exe",
    "mspaint": "mspaint.exe",
    "wordpad": "write.exe",
    "settings": "ms-settings:",
}


try:
    import winreg
except ImportError:
    winreg = None


VAGUE_APP_TERMS = {
    "it", "that", "this", "something", "app", "application", "program", "tool", "thing", "them",
}


@functools.lru_cache(maxsize=256)
def find_windows_installed_app(query: str) -> str | None:
    """Scan Windows Start Menu shortcuts and user program directories to locate an installed application.
    
    This ensures that ANY application downloaded in the future (Discord, Telegram,
    Blender, Spotify, Steam games, etc.) will be dynamically located and launched.
    """
    q = query.strip().lower()
    if not q or q in VAGUE_APP_TERMS:
        return None

    dirs = [
        os.path.join(os.environ.get("APPDATA", ""), "Microsoft", "Windows", "Start Menu", "Programs"),
        os.path.join(os.environ.get("PROGRAMDATA", "C:\\ProgramData"), "Microsoft", "Windows", "Start Menu", "Programs"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs"),
    ]

    candidates = []
    for base_dir in dirs:
        if not base_dir or not os.path.exists(base_dir):
            continue
        for root, subdirs, files in os.walk(base_dir):
            # Prune slow or irrelevant deep directories
            subdirs[:] = [
                d for d in subdirs
                if d.lower() not in {"site-packages", "node_modules", "__pycache__", ".git", "lib", "include", "doc", "docs", "test", "tests"}
            ]
            for f in files:
                low = f.lower()
                if not (low.endswith(".lnk") or low.endswith(".exe")):
                    continue
                # Skip uninstallers, setup wizards, and documentation files
                if any(bad in low for bad in ["uninstall", "unins", "remove", "setup", "helper", "readme", "website", "documentation"]):
                    continue

                name_without_ext = os.path.splitext(low)[0]
                full_path = os.path.join(root, f)

                # Priority 1: Exact match
                if name_without_ext == q:
                    return full_path

                candidates.append((name_without_ext, full_path))

    # Priority 2: Word-boundary / exact prefix match
    for name_w, path in candidates:
        if q in name_w.split() or name_w.startswith(q):
            return path

    # Priority 3: Substring match (only for specific names with length >= 3)
    if len(q) >= 3 and q not in VAGUE_APP_TERMS:
        for name_w, path in candidates:
            if q in name_w:
                return path

    return None


def find_windows_registry_app(query: str) -> str | None:
    """Check Windows 'App Paths' registry keys for registered application binaries."""
    if not winreg:
        return None
    q = query.strip().lower()
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(root, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths") as key:
                num_subkeys = winreg.QueryInfoKey(key)[0]
                for i in range(num_subkeys):
                    subkey_name = winreg.EnumKey(key, i)
                    sub_clean = os.path.splitext(subkey_name.lower())[0]
                    if sub_clean == q or sub_clean.startswith(q):
                        with winreg.OpenKey(key, subkey_name) as subkey:
                            val, _ = winreg.QueryValueEx(subkey, "")
                            if val and os.path.exists(val.strip('"')):
                                return val.strip('"')
        except OSError:
            pass
    return None


@needle.tool
def open_application(name: str):
    """Open an application by name.

    Args:
        name: the application to open, e.g. notepad, chrome, calculator
    """
    clean_name = name.strip().lower()
    if not clean_name or clean_name in VAGUE_APP_TERMS:
        return {"opened": name, "ok": False, "error": f"'{name}' is an ambiguous reference or pronoun, not an application name."}

    # -1. Multi-profile Chrome resolution (100% local, privacy-preserving)
    if clean_name in ("chrome", "google chrome") or "chrome" in clean_name.split():
        try:
            from chrome_profiles import extract_chrome_profile_intent, resolve_chrome_command
            prof_query = extract_chrome_profile_intent(f"open {clean_name}") or ""
            chrome_res = resolve_chrome_command(prof_query)
            if chrome_res.get("handled"):
                return chrome_res
        except Exception:
            pass

    # 0. Specialized cloud web IDE: InCoder
    if clean_name in ("incoder", "in coder", "incoder ide", "incoder app", "in-coder"):
        import webbrowser
        try:
            webbrowser.open("https://incoder.in")
            return {"opened": "InCoder", "ok": True}
        except Exception as e:
            return {"opened": "InCoder", "ok": False, "error": str(e)}

    is_generic_coding_alias = clean_name in ("ide", "code editor", "coding app", "coding application")

    system = platform.system()

    def _record_launch(app_label: str) -> None:
        try:
            from window_focus_tracker import get_window_focus_tracker
            get_window_focus_tracker().record_app_launch(app_label)
        except Exception:
            pass

    try:
        if system == "Windows":
            target = WINDOWS_APP_ALIASES.get(clean_name, clean_name)

            # 1. Try native os.startfile (handles protocol URIs like ms-settings: or well-known system apps)
            try:
                os.startfile(target)
                _record_launch(clean_name)
                return {"opened": name, "ok": True}
            except OSError:
                pass

            # 2. Dynamic Start Menu & User Programs scanner (.lnk / .exe)
            # This discovers any app installed currently or downloaded in the future
            installed_path = find_windows_installed_app(clean_name)
            if installed_path:
                try:
                    os.startfile(installed_path)
                    _record_launch(os.path.splitext(os.path.basename(installed_path))[0].lower() or clean_name)
                    return {"opened": name, "ok": True, "path": installed_path}
                except OSError:
                    pass

            # 3. Windows Registry App Paths lookup
            reg_path = find_windows_registry_app(clean_name)
            if reg_path:
                try:
                    os.startfile(reg_path)
                    _record_launch(os.path.splitext(os.path.basename(reg_path))[0].lower() or clean_name)
                    return {"opened": name, "ok": True, "path": reg_path}
                except OSError:
                    pass

            # 4. Try with .exe extension if not already present
            if not target.endswith(".exe") and not target.endswith(":"):
                try:
                    os.startfile(f"{target}.exe")
                    _record_launch(clean_name)
                    return {"opened": name, "ok": True}
                except OSError:
                    pass

            # 5. Try resolving executable path via PATH
            which_path = shutil.which(target) or shutil.which(f"{target}.exe")
            if which_path:
                subprocess.Popen([which_path])
                _record_launch(os.path.splitext(os.path.basename(which_path))[0].lower() or clean_name)
                return {"opened": name, "ok": True}

            # 5.5 If generic coding app was requested and VS Code not installed, fall back to notepad
            if is_generic_coding_alias:
                try:
                    os.startfile("notepad.exe")
                    _record_launch("notepad")
                    return {"opened": "notepad", "ok": True, "fallback": True}
                except Exception:
                    pass

            # 6. If target is not found anywhere on system, return not found error
            return {"opened": name, "ok": False, "error": f"Application '{name}' not found on system."}

        elif system == "Darwin":
            subprocess.Popen(["open", "-a", name])
            return {"opened": name, "ok": True}
        else:  # Linux
            subprocess.Popen([clean_name])
            return {"opened": name, "ok": True}

    except Exception as e:
        return {"opened": name, "ok": False, "error": str(e)}
