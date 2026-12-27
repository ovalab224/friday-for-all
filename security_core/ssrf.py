"""ssrf.py - Pure-stdlib SSRF blocker with strict HTTP(S) scheme & redirect validation.

Adapted from OpenUltron's security/ssrf.py (Apache License 2.0).
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import unicodedata
from typing import Optional
from urllib.parse import unquote, urljoin, urlparse
import urllib.error
import urllib.request

_C0_AND_SPACE = "".join(map(chr, range(0x21)))
_DOUBLE_DOT_SEGMENTS = frozenset({"..", ".%2e", "%2e.", "%2e%2e"})

_BLOCKED_HOSTS = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "169.254.169.254",
    "fd00:ec2::254",
    "100.100.100.200",
    "localhost",
})

_BLOCKED_CIDR = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("ff00::/8"),
)

_PUBLIC_PROTOCOL_IPS = frozenset({
    ipaddress.ip_address("192.0.0.170"),
    ipaddress.ip_address("192.0.0.171"),
})


class SSRFError(ValueError):
    """Raised when a URL or HTTP redirect violates SSRF policy."""


def _embedded_ipv4(addr: ipaddress.IPv6Address) -> Optional[ipaddress.IPv4Address]:
    if addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    packed = addr.packed
    if packed[:12] == b"\x00" * 12:
        return ipaddress.IPv4Address(packed[12:])
    return None


def _disguised_ipv4(host: str) -> Optional[ipaddress.IPv4Address]:
    try:
        packed = socket.inet_aton(host)
    except OSError:
        return None
    addr = ipaddress.IPv4Address(packed)
    if str(addr) == host:
        return None
    return addr


def is_private_ip(ip_str: str) -> bool:
    """Return True if ip_str belongs to a private, loopback, link-local, or CGNAT range."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address):
        embedded = _embedded_ipv4(addr)
        if embedded is not None:
            addr = embedded
    return addr not in _PUBLIC_PROTOCOL_IPS and any(addr in net for net in _BLOCKED_CIDR)


def _normalize_url_for_ssrf(raw: str) -> str:
    """WHATWG-style pre-normalization adapted from browser-use/domains.py (MIT)."""
    cleaned = re.sub(r"[\t\n\r]", "", (raw or "").strip(_C0_AND_SPACE))
    if cleaned.split(":", 1)[0].lower() in ("http", "https"):
        cleaned = cleaned.replace("\\", "/")
    return cleaned


def _canonicalize_hostname(hostname: str) -> tuple[Optional[str], Optional[str]]:
    """Normalize percent-encoding, full-width chars, trailing dot, and IDNA punycode."""
    host = unquote(hostname or "").strip().strip("[]").lower()
    if not host:
        return None, "No hostname in URL"
    if not host.isascii():
        host = unicodedata.normalize("NFKC", host).lower()
    host = host.rstrip(".")
    if not host:
        return None, "No hostname in URL"
    if not host.isascii():
        try:
            host = host.encode("idna").decode("ascii").rstrip(".")
        except UnicodeError:
            return None, f"Invalid internationalized hostname: {hostname}"
    return host, None


def resolve_dot_segments(path: str) -> str:
    """Resolve '.' / '..' / '%2e' path segments consistently with browser URL parsing."""
    if not path.startswith("/"):
        return path
    out: list[str] = []
    segments = path[1:].split("/")
    for i, seg in enumerate(segments):
        is_last = i == len(segments) - 1
        low = seg.lower()
        if low in _DOUBLE_DOT_SEGMENTS:
            if out:
                out.pop()
            if is_last:
                out.append("")
        elif low in (".", "%2e"):
            if is_last:
                out.append("")
        else:
            out.append(seg)
    return "/" + "/".join(out)


def check_ssrf(url: str) -> Optional[str]:
    """Validate URL scheme (http/https only) and block private/metadata IP destinations."""
    raw = _normalize_url_for_ssrf(url)
    if not raw:
        return "Empty URL"
    try:
        parsed = urlparse(raw)
        # Trigger port validation early (rejects malformed ports like :99999 or :abc).
        _ = parsed.port
    except ValueError:
        return "Malformed URL or port"
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return f"Blocked scheme: {scheme or 'missing'} (only http/https allowed)"

    hostname, host_err = _canonicalize_hostname(parsed.hostname or "")
    if host_err or not hostname:
        return host_err or "No hostname in URL"
    if hostname in _BLOCKED_HOSTS:
        return f"Blocked host: {hostname}"

    # 1. Standard IPv4 / IPv6 literal check
    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        literal = None
    if literal is not None:
        if isinstance(literal, ipaddress.IPv6Address):
            embedded = _embedded_ipv4(literal)
            if embedded is not None and str(embedded) in _BLOCKED_HOSTS:
                return f"Blocked host: {embedded} (cloud metadata endpoint)"
        if is_private_ip(str(literal)):
            return f"URL resolves to private IP: {hostname}"
        return None

    # 2. Disguised IPv4 literal check (decimal, hex, octal, short dotted)
    disguised = _disguised_ipv4(hostname)
    if disguised is not None:
        disguised_str = str(disguised)
        if disguised_str in _BLOCKED_HOSTS:
            return f"Blocked host: {disguised_str} (cloud metadata endpoint)"
        if is_private_ip(disguised_str):
            return f"URL resolves to private IP: {disguised_str}"
        return None

    # 3. DNS resolution check (fail-closed by default)
    try:
        resolved = socket.getaddrinfo(hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
    except socket.gaierror:
        if os.environ.get("FRIDAY_SSRF_FAIL_OPEN", os.environ.get("OPENJARVIS_SSRF_FAIL_OPEN", "")).lower() in (
            "1",
            "true",
            "yes",
        ):
            return None
        return f"Could not resolve host (blocked, fail-closed): {hostname}"

    for _, _, _, _, sockaddr in resolved:
        ip = sockaddr[0]
        if is_private_ip(ip):
            return f"URL resolves to private IP: {ip}"

    return None


class _SSRFBlockingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validates every HTTP redirect location against check_ssrf() up to max_redirects."""

    def __init__(self, max_redirects: int = 3) -> None:
        self.max_redirects = max(0, int(max_redirects))
        self.redirect_count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if self.redirect_count >= self.max_redirects:
            raise SSRFError(f"Exceeded max redirects ({self.max_redirects})")
        resolved_url = urljoin(req.full_url, str(newurl))
        reason = check_ssrf(resolved_url)
        if reason is not None:
            raise SSRFError(f"Redirect blocked by SSRF policy: {reason}")
        self.redirect_count += 1
        return super().redirect_request(req, fp, code, msg, headers, resolved_url)


def safe_fetch_url(
    url: str,
    *,
    timeout: float = 8.0,
    max_bytes: int = 262_144,
    max_redirects: int = 3,
    headers: Optional[dict[str, str]] = None,
) -> tuple[str, bytes, str]:
    """Fetch public HTTP(S) URL with SSRF validation on initial URL + every redirect hop."""
    reason = check_ssrf(url)
    if reason is not None:
        raise SSRFError(reason)

    req_headers = {
        "User-Agent": "FridayResearchBot/1.0 (+local-assistant)",
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
    }
    if headers:
        req_headers.update(headers)

    handler = _SSRFBlockingRedirectHandler(max_redirects=max_redirects)
    opener = urllib.request.build_opener(handler)
    req = urllib.request.Request(url, headers=req_headers, method="GET")

    with opener.open(req, timeout=timeout) as resp:
        final_url = resp.geturl() or url
        post_reason = check_ssrf(final_url)
        if post_reason is not None:
            raise SSRFError(f"Final URL blocked by SSRF policy: {post_reason}")
        raw = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raw = raw[:max_bytes]
        content_type = resp.headers.get("Content-Type", "") if resp.headers else ""
        return final_url, raw, content_type
