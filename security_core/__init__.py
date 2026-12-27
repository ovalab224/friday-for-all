"""security_core - Pure-stdlib security filters for redaction, injection scanning, SSRF, and file policies."""

from security_core.file_policy import DEFAULT_SENSITIVE_PATTERNS, filter_sensitive_paths, is_sensitive_file
from security_core.injection_scanner import (
    InjectionScanResult,
    scan_prompt_injection,
    strip_untrusted_instructions,
)
from security_core.redactor import (
    AUDIT_MAX_ROWS,
    HIDDEN,
    ActionAuditLog,
    looks_secret,
    redact,
    redact_messages,
)
from security_core.ssrf import SSRFError, check_ssrf, is_private_ip, safe_fetch_url

__all__ = [
    "AUDIT_MAX_ROWS",
    "ActionAuditLog",
    "DEFAULT_SENSITIVE_PATTERNS",
    "HIDDEN",
    "InjectionScanResult",
    "SSRFError",
    "check_ssrf",
    "filter_sensitive_paths",
    "is_private_ip",
    "is_sensitive_file",
    "looks_secret",
    "redact",
    "redact_messages",
    "safe_fetch_url",
    "scan_prompt_injection",
    "strip_untrusted_instructions",
]
