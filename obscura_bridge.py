"""obscura_bridge.py - Local Obscura Rust JS-to-Markdown fetcher & MCP config helper.

Uses the locally installed Apache-2.0 Obscura v0.2.9 stealth binary without Python SDKs,
cloud APIs, or --allow-private-network (so SSRF stays blocked in both Friday and Obscura).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from security_core.injection_scanner import scan_prompt_injection
from security_core.redactor import redact
from security_core.ssrf import SSRFError, check_ssrf

DEFAULT_OBSCURA_LOCAL_BIN = Path(__file__).parent.resolve() / "tools" / "obscura" / "obscura.exe"
MIN_OBSCURA_OUTPUT_CHARS = 80
DEFAULT_FETCH_TIMEOUT_S = 15


def _is_test_env() -> bool:
    return ("unittest" in sys.modules) or bool(os.environ.get("PYTEST_CURRENT_TEST"))


def find_obscura_executable() -> Optional[str]:
    """Locate local obscura.exe via OBSCURA_BIN, tools/obscura, or PATH."""
    env_bin = os.environ.get("OBSCURA_BIN", "").strip()
    candidates = []
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.append(DEFAULT_OBSCURA_LOCAL_BIN)
    for cand in candidates:
        if cand and cand.is_file():
            return str(cand)
    hit = shutil.which("obscura")
    return hit if hit else None


def fetch_markdown_via_obscura(
    url: str,
    *,
    timeout_s: int = DEFAULT_FETCH_TIMEOUT_S,
    max_chars: int = 1800,
    bin_path: Optional[str] = None,
    run_fn: Optional[Callable[..., Any]] = None,
    ssrf_checker: Optional[Callable[[str], Optional[str]]] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch public page markdown via local `obscura.exe fetch --stealth --dump markdown`.

    Returns sanitized dict on success, or None so callers fall back silently to safe_fetch_url().
    """
    checker = ssrf_checker or check_ssrf
    reason = checker(url)
    if reason is not None:
        raise SSRFError(reason)

    if run_fn is None and _is_test_env():
        return None

    exe = bin_path or find_obscura_executable()
    if not exe:
        return None

    # Verified via obscura v0.2.9 README/CLI: --timeout is in SECONDS (default 30).
    sec = max(3, min(int(timeout_s), 60))
    cmd = [
        str(exe),
        "fetch",
        url,
        "--stealth",
        "--dump",
        "markdown",
        "--wait-until",
        "networkidle0",
        "--timeout",
        str(sec),
        "--quiet",
    ]
    runner = run_fn or subprocess.run
    cwd = os.path.dirname(str(exe)) or None
    try:
        proc = runner(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=sec + 5,
            cwd=cwd,
        )
    except Exception:
        return None

    if int(getattr(proc, "returncode", 1)) != 0:
        return None
    raw_out = str(getattr(proc, "stdout", "") or "").strip()
    if len(raw_out) < MIN_OBSCURA_OUTPUT_CHARS:
        return None

    trimmed = raw_out[:max_chars].strip()
    scan = scan_prompt_injection(trimmed)
    safe_text = redact(scan.sanitized_text if scan.flagged else trimmed)
    return {
        "url": url,
        "text": safe_text,
        "injection_flagged": bool(scan.flagged),
        "injection_matches": list(scan.matches),
        "source": "obscura",
    }


def build_obscura_mcp_config(*, stealth: bool = True, slim: bool = False, bin_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Build a local stdio MCP server config entry for `obscura.exe mcp` (zero cloud/API keys)."""
    exe = bin_path or find_obscura_executable()
    if not exe:
        return None
    args = ["mcp"]
    if stealth:
        args.append("--stealth")
    if slim:
        args.append("--slim")
    return {"name": "obscura", "command": str(exe), "args": args}
