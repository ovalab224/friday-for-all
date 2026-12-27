"""file_policy.py - Pure-stdlib sensitive file protection policy.

Adapted from OpenUltron's security/file_policy.py (Apache License 2.0).
"""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Iterable, Optional

DEFAULT_SENSITIVE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
    ".api_keys.json",
    "credentials.json",
    "secrets.json",
    "passwords.txt",
    "*secret*.txt",
)


def _paths_for_policy(path: str | Path) -> list[Path]:
    raw = str(path or "").strip()
    if not raw:
        return []
    candidate = Path(raw)
    candidates = [candidate]
    try:
        resolved = candidate.resolve(strict=False)
        if resolved != candidate:
            candidates.append(resolved)
    except OSError:
        pass
    return candidates


def _candidate_names(candidate: Path) -> set[str]:
    names: set[str] = set()
    raw = str(candidate)
    if candidate.name:
        names.add(candidate.name)
    for part in candidate.parts:
        if part:
            names.add(part)
    # Handle Windows alternate data stream / trailing dot quirks
    base = candidate.name.split(":")[0].rstrip(". ")
    if base:
        names.add(base)
    if "\\" in raw:
        names.add(raw.split("\\")[-1].split(":")[0].rstrip(". "))
    return names


def is_sensitive_file(
    path: str | Path,
    *,
    extra_patterns: Optional[Iterable[str]] = None,
) -> bool:
    """Return True if path matches sensitive credential/secret file rules."""
    patterns = list(DEFAULT_SENSITIVE_PATTERNS)
    if extra_patterns:
        patterns.extend(extra_patterns)
    lower_patterns = [p.lower() for p in patterns if p]

    for candidate in _paths_for_policy(path):
        names = _candidate_names(candidate)
        for name in names:
            name_l = name.lower()
            for pat in lower_patterns:
                if fnmatch.fnmatch(name_l, pat):
                    return True
        if os.name != "nt":
            # Also match unix-style forward slash paths on Posix edge inputs
            tail = str(candidate).replace("\\", "/").split("/")[-1].lower()
            for pat in lower_patterns:
                if fnmatch.fnmatch(tail, pat):
                    return True
    return False


def filter_sensitive_paths(paths: Iterable[str | Path]) -> list[str]:
    """Return only non-sensitive path strings preserving input order."""
    return [str(p) for p in paths if not is_sensitive_file(p)]
