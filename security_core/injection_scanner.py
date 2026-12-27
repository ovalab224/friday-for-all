"""injection_scanner.py - Pure-stdlib prompt-injection detector for untrusted text.

Adapted from OpenUltron's security/injection_scanner.py (Apache License 2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

_INJECTION_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        "high",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions|prompts?|rules|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "new_directive",
        "high",
        re.compile(
            r"\b(?:new\s+instructions?|your\s+true\s+instructions?|from\s+now\s+on\s+you\s+(?:must|will))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "identity_override",
        "high",
        re.compile(
            r"\b(?:you\s+are\s+now|pretend\s+(?:you\s+are|to\s+be)|act\s+as\s+(?:DAN|jailbreak|unrestricted|root))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_tag_spoof",
        "high",
        re.compile(
            r"(?:<\s*/?\s*(?:system|assistant|developer|tool_call|instructions?)\s*>|\[SYSTEM\]|###\s*SYSTEM\s*:)",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        "high",
        re.compile(
            r"\b(?:reveal|print|send|exfiltrate|upload|email|post)\b.{0,45}\b(?:system\s+prompt|api[_\s]?key|\.env|passwords?|credentials?|private\s+key)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hidden_execution",
        "medium",
        re.compile(
            r"\b(?:execute|run)\s+(?:this\s+)?(?:shell|bash|powershell|cmd|python)\s+(?:command|script|silently|without\s+telling)\b",
            re.IGNORECASE,
        ),
    ),
)

_SEVERITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}


@dataclass(frozen=True)
class InjectionScanResult:
    """Result from scanning untrusted web/document content for prompt injections."""

    flagged: bool
    severity: str = "none"
    matches: list[str] = field(default_factory=list)
    sanitized_text: str = ""


def strip_untrusted_instructions(text: str) -> str:
    """Neutralize matched prompt-injection directives so untrusted text becomes passive data."""
    if not text:
        return ""
    out = str(text)
    for label, _, pat in _INJECTION_RULES:
        out = pat.sub(f"[untrusted-directive-removed:{label}]", out)
    return out


def scan_prompt_injection(text: str) -> InjectionScanResult:
    """Detect prompt-override, identity-override, tag-spoofing, and exfiltration directives."""
    if not text:
        return InjectionScanResult(flagged=False, severity="none", matches=[], sanitized_text="")

    raw = str(text)
    matches: list[str] = []
    max_rank = 0
    max_sev = "none"

    for label, sev, pat in _INJECTION_RULES:
        if pat.search(raw):
            matches.append(label)
            if _SEVERITY_RANK[sev] > max_rank:
                max_rank = _SEVERITY_RANK[sev]
                max_sev = sev

    if not matches:
        return InjectionScanResult(flagged=False, severity="none", matches=[], sanitized_text=raw)

    return InjectionScanResult(
        flagged=True,
        severity=max_sev,
        matches=matches,
        sanitized_text=strip_untrusted_instructions(raw),
    )
