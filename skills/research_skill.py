"""skills/research_skill.py - Fast zero-browser web research, quarantine & staged review tools."""

from __future__ import annotations

from contextlib import contextmanager
from html.parser import HTMLParser
import inspect
import json
import re
import threading
import time
from typing import Any, Dict, List, Optional
import urllib.error
from urllib.parse import parse_qs, quote, quote_plus, unquote, urlparse

try:
    from bs4 import BeautifulSoup  # type: ignore
except ImportError:
    BeautifulSoup = None  # type: ignore

import needle
from knowledge_core.bridge import get_knowledge_bridge
from security_core.injection_scanner import scan_prompt_injection
from security_core.redactor import redact
from security_core.ssrf import SSRFError, check_ssrf, safe_fetch_url

PUBLIC_API_HEADERS = {
    "User-Agent": "FridayLocalAssistant/1.0 (local-research)",
    "Accept": "application/json",
}
_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
_DDG_LITE_LINK_RE = re.compile(
    r'<a[^>]+href="([^"]+)"[^>]*class=[\'"]?result-link[\'"]?[^>]*>([\s\S]*?)</a>|<a[^>]+class=[\'"]?result-link[\'"]?[^>]+href="([^"]+)"[^>]*>([\s\S]*?)</a>',
    re.IGNORECASE,
)
_DDG_LITE_SNIP_RE = re.compile(r'<td[^>]+class=[\'"]?result-snippet[\'"]?[^>]*>([\s\S]*?)</td>', re.IGNORECASE)

_DDG_HTML_LINK_RE = re.compile(
    r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>([\s\S]*?)</a>',
    re.IGNORECASE,
)
_DDG_HTML_SNIP_RE = re.compile(
    r'<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)</a>|<div[^>]+class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)</div>',
    re.IGNORECASE,
)
_BLOCKED_TAGS = frozenset({"script", "style", "noscript", "svg", "iframe", "nav", "header", "footer", "aside", "form"})
_BOILERPLATE_RE = re.compile(
    r"\b(?:jump to content|skip to main content|cookie(?:s| policy| settings)?|sign in|log in|create account|accept all cookies|main menu|toggle navigation)\b",
    re.IGNORECASE,
)

_ENGINE_LOCK = threading.Lock()
_ACTIVE_CONV_ENGINE: Optional[Any] = None
_CANCEL_TLS = threading.local()
_GITHUB_LOCK = threading.Lock()
_GITHUB_COOLDOWN_UNTIL = 0.0
GITHUB_COOLDOWN_SECONDS = 300.0


@contextmanager
def research_cancel_context(cancel_event: Optional[Any]):
    """Bind a per-thread cancel_event around research tool calls without polluting @needle.tool schemas."""
    prev = getattr(_CANCEL_TLS, "event", None)
    _CANCEL_TLS.event = cancel_event
    try:
        yield
    finally:
        _CANCEL_TLS.event = prev


def _current_cancel_event() -> Optional[Any]:
    return getattr(_CANCEL_TLS, "event", None)


def set_active_conv_engine(engine: Any) -> None:
    """Register shared ConversationEngine so research skills use PRIMARY_BRAIN/OFFLINE_BRAIN cleanly."""
    global _ACTIVE_CONV_ENGINE
    with _ENGINE_LOCK:
        _ACTIVE_CONV_ENGINE = engine


def _get_research_engine() -> Any:
    """Return active ConversationEngine or construct a fallback instance using active KnowledgeBridge."""
    with _ENGINE_LOCK:
        if _ACTIVE_CONV_ENGINE is not None:
            return _ACTIVE_CONV_ENGINE
    from conversation_engine import ConversationEngine
    return ConversationEngine(knowledge_bridge=get_knowledge_bridge())


class _MarkdownHTMLParser(HTMLParser):
    """Lightweight pure-stdlib HTML -> clean text/Markdown extractor."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _BLOCKED_TAGS:
            self._skip_depth += 1
        elif t in {"h1", "h2", "h3", "h4"} and self._skip_depth == 0:
            self._parts.append("\n## ")
        elif t in {"p", "li", "tr", "div", "section", "br"} and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _BLOCKED_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        joined = "".join(self._parts)
        joined = re.sub(r"[ \t]+", " ", joined)
        joined = re.sub(r"\n{3,}", "\n\n", joined)
        return joined.strip()


def html_to_markdown(html_text: str, *, max_chars: int = 3500) -> str:
    """Convert raw HTML to compact clean readable text/Markdown."""
    parser = _MarkdownHTMLParser()
    parser.feed(html_text or "")
    parser.close()
    text = parser.get_text()
    return text[:max_chars].strip()


def extract_clean_article_text(html_text: str, *, max_chars: int = 1500) -> str:
    """Strip chrome/nav/boilerplate and extract clean prose paragraphs from article/main HTML."""
    raw_html = html_text or ""
    if not raw_html.strip():
        return ""

    paragraphs: List[str] = []
    if BeautifulSoup is not None:
        try:
            soup = BeautifulSoup(raw_html, "html.parser")
            for bad in soup(list(_BLOCKED_TAGS)):
                bad.decompose()
            root = soup.find("article") or soup.find("main") or soup.body or soup
            for p_tag in root.find_all("p"):
                txt = re.sub(r"\s+", " ", p_tag.get_text(" ", strip=True)).strip()
                if len(txt) >= 40 and not _BOILERPLATE_RE.search(txt):
                    paragraphs.append(txt)
            if not paragraphs:
                for line in root.get_text("\n", strip=True).splitlines():
                    clean_l = re.sub(r"\s+", " ", line).strip()
                    if len(clean_l) >= 40 and not _BOILERPLATE_RE.search(clean_l):
                        paragraphs.append(clean_l)
        except Exception:
            paragraphs = []

    if not paragraphs:
        fallback_txt = html_to_markdown(raw_html, max_chars=max(max_chars * 2, 3000))
        long_lines: List[str] = []
        all_lines: List[str] = []
        for raw_line in fallback_txt.splitlines():
            clean_l = raw_line.lstrip("# ").strip()
            if not clean_l or _BOILERPLATE_RE.search(clean_l):
                continue
            all_lines.append(clean_l)
            if len(clean_l) >= 40:
                long_lines.append(clean_l)
        paragraphs = long_lines or all_lines

    joined = "\n\n".join(paragraphs)
    return joined[:max_chars].strip()


def _parse_wikipedia_url(url: str) -> Optional[tuple[str, str]]:
    """Return (lang, article_title) if URL targets a Wikipedia wiki article, else None."""
    parsed = urlparse((url or "").strip())
    host = (parsed.netloc or "").lower()
    if not host.endswith("wikipedia.org") or not parsed.path.startswith("/wiki/"):
        return None
    raw_title = unquote(parsed.path[len("/wiki/"):].split("/", 1)[0]).strip()
    if not raw_title or ":" in raw_title and raw_title.split(":", 1)[0].lower() in {"special", "file", "help", "talk", "category"}:
        return None
    lang_cand = host.split(".", 1)[0]
    lang = lang_cand if re.fullmatch(r"[a-z]{2,3}(?:-[a-z]{2,4})?", lang_cand) else "en"
    return lang, raw_title


def _fetch_wikipedia_summary(url: str) -> Optional[tuple[str, str]]:
    """Fetch clean plain-text Wikipedia intro via REST summary API, falling back to Action extracts API."""
    info = _parse_wikipedia_url(url)
    if not info:
        return None
    lang, title = info
    rest_url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote(title, safe='()_')}"
    try:
        if check_ssrf(rest_url) is None:
            final_u, raw_b, ctype = safe_fetch_url(
                rest_url, timeout=6.0, max_bytes=262_144, max_redirects=3, headers=PUBLIC_API_HEADERS
            )
            if "json" in (ctype or "").lower() or raw_b.lstrip().startswith(b"{"):
                data = json.loads(raw_b.decode("utf-8", errors="replace"))
                extract = (data.get("extract") or "").strip()
                if extract:
                    return final_u, extract[:1500]
    except Exception:
        pass

    action_url = (
        f"https://{lang}.wikipedia.org/w/api.php"
        f"?action=query&prop=extracts&exintro=1&explaintext=1&exsentences=5&redirects=1"
        f"&titles={quote(title, safe='()_')}&format=json"
    )
    try:
        if check_ssrf(action_url) is None:
            _, raw_b, _ = safe_fetch_url(
                action_url, timeout=6.0, max_bytes=262_144, max_redirects=3, headers=PUBLIC_API_HEADERS
            )
            data = json.loads(raw_b.decode("utf-8", errors="replace"))
            pages = (data.get("query") or {}).get("pages") or {}
            for page in pages.values():
                if isinstance(page, dict) and page.get("extract"):
                    return url, str(page["extract"]).strip()[:1500]
    except Exception:
        pass
    return None


def _unwrap_ddg_href(href: str) -> str:
    raw = (href or "").strip()
    if raw.startswith("//"):
        raw = "https:" + raw
    parsed = urlparse(raw)
    if "duckduckgo.com" in (parsed.netloc or "") and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg:
            return unquote(uddg[0])
    return raw


def _ddgs_search(query: str, max_results: int) -> List[Dict[str, str]]:
    """Query optional ddgs library cleanly when installed."""
    from ddgs import DDGS  # type: ignore

    hits: List[Dict[str, str]] = []
    with DDGS() as ddgs:
        for row in ddgs.text(query, backend="auto", max_results=max_results):
            url = (row.get("href") or row.get("link") or "").strip()
            if not url or check_ssrf(url) is not None:
                continue
            hits.append({
                "title": (row.get("title") or "Untitled").strip(),
                "url": url,
                "snippet": (row.get("body") or row.get("snippet") or "").strip(),
            })
    return hits


def _ddg_html_fallback_search(query: str, max_results: int) -> List[Dict[str, str]]:
    """Pure-stdlib DuckDuckGo HTML fallback when ddgs package is absent."""
    url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
    _, raw_bytes, _ = safe_fetch_url(
        url, timeout=6.0, max_bytes=262_144, max_redirects=3, headers=_BROWSER_HEADERS
    )
    html_str = raw_bytes.decode("utf-8", errors="replace")

    links = _DDG_HTML_LINK_RE.findall(html_str)
    snips = _DDG_HTML_SNIP_RE.findall(html_str)
    hits: List[Dict[str, str]] = []
    for idx, (href, raw_title) in enumerate(links):
        target = _unwrap_ddg_href(href)
        if not target or check_ssrf(target) is not None:
            continue
        title = re.sub(r"<[^>]+>", "", raw_title).strip() or "Untitled"
        snippet = ""
        if idx < len(snips):
            raw_s = snips[idx][0] or snips[idx][1]
            snippet = re.sub(r"<[^>]+>", "", raw_s).strip()
        hits.append({"title": title, "url": target, "snippet": snippet})
        if len(hits) >= max_results:
            break
    if not hits:
        print("  -> [Research Warning] DuckDuckGo HTML returned 0 parsable results (possible challenge page).")
    return hits


def _ddg_lite_fallback_search(query: str, max_results: int) -> List[Dict[str, str]]:
    """Secondary pure-stdlib DuckDuckGo Lite HTML search."""
    url = f"https://lite.duckduckgo.com/lite/?q={quote_plus(query)}"
    _, raw_bytes, _ = safe_fetch_url(
        url, timeout=6.0, max_bytes=262_144, max_redirects=3, headers=_BROWSER_HEADERS
    )
    html_str = raw_bytes.decode("utf-8", errors="replace")
    links = _DDG_LITE_LINK_RE.findall(html_str)
    snips = _DDG_LITE_SNIP_RE.findall(html_str)
    hits: List[Dict[str, str]] = []
    for idx, tup in enumerate(links):
        href = tup[0] or tup[2]
        raw_title = tup[1] or tup[3]
        target = _unwrap_ddg_href(href)
        if not target or check_ssrf(target) is not None:
            continue
        title = re.sub(r"<[^>]+>", "", raw_title).strip() or "Untitled"
        snippet = re.sub(r"<[^>]+>", "", snips[idx]).strip() if idx < len(snips) else ""
        hits.append({"title": title, "url": target, "snippet": snippet})
        if len(hits) >= max_results:
            break
    if not hits:
        print("  -> [Research Warning] DuckDuckGo Lite returned 0 parsable results.")
    return hits


def _github_search_fallback(query: str, max_results: int) -> List[Dict[str, str]]:
    """Public GitHub Search Repositories API fallback (SSRF-checked JSON with 403/429 cooldown)."""
    global _GITHUB_COOLDOWN_UNTIL
    with _GITHUB_LOCK:
        if time.time() < _GITHUB_COOLDOWN_UNTIL:
            return []

    cleaned_q = re.sub(r"\b(github|repo|repository|repos)\b", "", query, flags=re.IGNORECASE).strip() or query
    url = f"https://api.github.com/search/repositories?q={quote_plus(cleaned_q)}&per_page={max_results}"
    try:
        _, raw_bytes, _ = safe_fetch_url(
            url, timeout=6.0, max_bytes=262_144, max_redirects=3, headers=PUBLIC_API_HEADERS
        )
    except urllib.error.HTTPError as err:
        if err.code in (403, 429):
            with _GITHUB_LOCK:
                _GITHUB_COOLDOWN_UNTIL = time.time() + GITHUB_COOLDOWN_SECONDS
            print(f"  -> [Research Warning] GitHub Search API rate-limited (HTTP {err.code}); cooling down {int(GITHUB_COOLDOWN_SECONDS)}s.")
            return []
        raise
    payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    hits: List[Dict[str, str]] = []
    for item in (payload.get("items") or [])[:max_results]:
        html_url = (item.get("html_url") or "").strip()
        if not html_url or check_ssrf(html_url) is not None:
            continue
        desc = (item.get("description") or "").strip()
        stars = item.get("stargazers_count", 0)
        hits.append({
            "title": str(item.get("full_name") or item.get("name") or "GitHub Repository"),
            "url": html_url,
            "snippet": f"{desc} (stars: {stars})".strip(),
        })
    return hits


def _wikipedia_search_fallback(query: str, max_results: int) -> List[Dict[str, str]]:
    """Public Wikipedia Action API fallback with descriptive User-Agent header."""
    url = (
        "https://en.wikipedia.org/w/api.php"
        f"?action=query&list=search&srsearch={quote_plus(query)}&format=json&srlimit={max_results}"
    )
    _, raw_bytes, _ = safe_fetch_url(
        url, timeout=6.0, max_bytes=262_144, max_redirects=3, headers=PUBLIC_API_HEADERS
    )
    payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    hits: List[Dict[str, str]] = []
    for row in ((payload.get("query") or {}).get("search") or [])[:max_results]:
        title = str(row.get("title") or "").strip()
        if not title:
            continue
        page_url = f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}"
        snippet = re.sub(r"<[^>]+>", "", str(row.get("snippet") or "")).strip()
        hits.append({"title": title, "url": page_url, "snippet": snippet})
    return hits


def _search_web(query: str, max_results: int) -> tuple[List[Dict[str, str]], str]:
    """Run ddgs first when available, cascading through SSRF-checked Lite and public JSON APIs."""
    try:
        hits = _ddgs_search(query, max_results)
        if hits:
            return hits, "ddgs"
        print("  -> [Research Warning] ddgs returned 0 results; trying web fallbacks...")
    except ImportError:
        pass
    except Exception as exc:
        print(f"  -> [Research Warning] ddgs search failed ({exc}); trying web fallbacks...")

    for label, fn in (("ddg_html", _ddg_html_fallback_search), ("ddg_lite", _ddg_lite_fallback_search)):
        try:
            hits = fn(query, max_results)
            if hits:
                return hits, label
        except Exception as exc:
            print(f"  -> [Research Warning] {label} fallback failed/challenged ({exc}).")

    # Public JSON API fallback: only query GitHub API when code/repo/library terms appear
    is_repo_query = bool(re.search(r"\b(github|repo|repository|library|package|open\s+source|code)\b", query, re.IGNORECASE))
    api_chain = (
        [("github_api", _github_search_fallback), ("wikipedia_api", _wikipedia_search_fallback)]
        if is_repo_query
        else [("wikipedia_api", _wikipedia_search_fallback)]
    )
    for label, fn in api_chain:
        try:
            hits = fn(query, max_results)
            if hits:
                return hits, label
        except Exception as exc:
            print(f"  -> [Research Warning] {label} fallback failed ({exc}).")

    return [], "unavailable"


def _fetch_and_scan_page(url: str) -> Dict[str, Any]:
    """Fetch public page safely via SSRF guard, extract clean prose, and strip prompt injections."""
    reason = check_ssrf(url)
    if reason is not None:
        raise SSRFError(reason)

    wiki_res = _fetch_wikipedia_summary(url)
    if wiki_res is not None:
        final_url, clean_text = wiki_res
    else:
        obscura_res = None
        try:
            from obscura_bridge import fetch_markdown_via_obscura
            obscura_res = fetch_markdown_via_obscura(url)
        except SSRFError:
            raise
        except Exception:
            obscura_res = None
        if obscura_res is not None:
            return obscura_res
        final_url, raw_bytes, content_type = safe_fetch_url(
            url,
            timeout=6.0,
            max_bytes=262_144,
            max_redirects=3,
        )
        decoded = raw_bytes.decode("utf-8", errors="replace")
        if "html" in (content_type or "").lower() or "<html" in decoded[:500].lower():
            clean_text = extract_clean_article_text(decoded, max_chars=1500)
        else:
            clean_text = decoded[:1500].strip()

    scan = scan_prompt_injection(clean_text)
    safe_text = redact(scan.sanitized_text)
    return {
        "url": final_url,
        "text": safe_text,
        "injection_flagged": scan.flagged,
        "injection_matches": scan.matches,
    }


def _extract_top_sentences(text: str, *, max_sentences: int = 3) -> str:
    """Extract clean prose sentences when both PRIMARY_BRAIN and OFFLINE_BRAIN are unavailable."""
    raw_sentences = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    kept: List[str] = []
    for sent in raw_sentences:
        s = re.sub(r"\s+", " ", sent).strip()
        if len(s) < 25 or _BOILERPLATE_RE.search(s):
            continue
        kept.append(s)
        if len(kept) >= max_sentences:
            break
    return " ".join(kept).strip()


def _synthesize_search_answer(
    query: str,
    hits: List[Dict[str, str]],
    page_excerpts: Dict[str, Dict[str, Any]],
    cancel_event: Optional[Any] = None,
) -> tuple[str, List[Dict[str, str]], bool, str]:
    """Synthesize clean cited answer: PRIMARY_BRAIN -> OFFLINE_BRAIN -> top prose sentences."""
    citations: List[Dict[str, str]] = []
    source_blocks: List[str] = []
    fallback_parts: List[str] = []
    any_injection = False

    for idx, hit in enumerate(hits, start=1):
        url = hit["url"]
        title = redact(hit.get("title") or "Source")
        snippet = redact(hit.get("snippet") or "")
        excerpt_info = page_excerpts.get(url)
        if excerpt_info:
            if excerpt_info.get("injection_flagged"):
                any_injection = True
            body = excerpt_info.get("text") or snippet
        else:
            scan = scan_prompt_injection(snippet)
            if scan.flagged:
                any_injection = True
                body = redact(scan.sanitized_text)
            else:
                body = snippet

        citations.append({"index": str(idx), "title": title, "url": url})
        source_blocks.append(f"[{idx}] {title} ({url}):\n{body[:1200]}")
        best_sent = _extract_top_sentences(body, max_sentences=2)
        if best_sent:
            fallback_parts.append(f"[{idx}] {title}: {best_sent}")

    if cancel_event is not None and cancel_event.is_set():
        return "", citations, any_injection, "cancelled"

    try:
        eng = _get_research_engine()
    except Exception:
        eng = None

    if eng is not None and source_blocks:
        sys_primary = (
            "You are Friday synthesizing web research for the user. "
            "Write a clear, factual 2-4 sentence spoken answer citing source numbers inline like [1], [2]. "
            "Use ONLY the provided sources, avoid markdown headings/bullets, and do not invent claims."
        )
        prompt_primary = f"Question: {query}\n\nCleaned sources:\n" + "\n\n".join(source_blocks[:3])
        if hasattr(eng, "query_primary_brain"):
            p_kw: Dict[str, Any] = {"cancel_event": cancel_event}
            try:
                sig = inspect.signature(eng.query_primary_brain)
                if "max_tokens" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    p_kw["max_tokens"] = 600
            except Exception:
                pass
            ans = eng.query_primary_brain(prompt_primary, sys_primary, **p_kw)
            if cancel_event is not None and cancel_event.is_set():
                return "", citations, any_injection, "cancelled"
            if ans and ans.strip():
                return redact(ans.strip()), citations, any_injection, "primary_brain"

        if hasattr(eng, "query_offline_brain"):
            compact_prompt = f"Question: {query}\n\nSources:\n" + "\n".join(b[:450] for b in source_blocks[:2])
            sys_off = "Answer the question in 2 brief factual sentences with [1]/[2] citations from these sources."
            o_kw: Dict[str, Any] = {"cancel_event": cancel_event, "timeout": 5.0}
            try:
                sig_o = inspect.signature(eng.query_offline_brain)
                if "max_tokens" in sig_o.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_o.parameters.values()
                ):
                    o_kw["max_tokens"] = 200
            except Exception:
                pass
            ans_off = eng.query_offline_brain(compact_prompt, sys_off, **o_kw)
            if cancel_event is not None and cancel_event.is_set():
                return "", citations, any_injection, "cancelled"
            if ans_off and ans_off.strip() and not _BOILERPLATE_RE.search(ans_off):
                return redact(ans_off.strip()), citations, any_injection, "offline_brain"

    prose = " ".join(fallback_parts[:2]).strip()
    if prose:
        return prose, citations, any_injection, "extractive"
    raw_lines = [f"[{c['index']}] {c['title']}: {redact(hits[i].get('snippet') or '')} ({c['url']})" for i, c in enumerate(citations)]
    return f"Web findings for '{query}': " + " | ".join(raw_lines), citations, any_injection, "extractive"


def _format_citations_and_summary(query: str, hits: List[Dict[str, str]], page_excerpts: Dict[str, Dict[str, Any]]) -> tuple[str, List[Dict[str, str]], bool]:
    """Renumber citations [1], [2]... and compile clean non-injected summary text."""
    lines: List[str] = []
    citations: List[Dict[str, str]] = []
    any_injection = False

    for idx, hit in enumerate(hits, start=1):
        url = hit["url"]
        title = redact(hit.get("title") or "Source")
        snippet = redact(hit.get("snippet") or "")
        excerpt_info = page_excerpts.get(url)
        if excerpt_info:
            if excerpt_info.get("injection_flagged"):
                any_injection = True
            snippet = excerpt_info["text"][:600] or snippet
        else:
            scan = scan_prompt_injection(snippet)
            if scan.flagged:
                any_injection = True
                snippet = scan.sanitized_text

        citations.append({"index": str(idx), "title": title, "url": url})
        lines.append(f"[{idx}] {title}: {snippet} ({url})")

    summary = f"Web findings for '{query}': " + " | ".join(lines)
    return summary, citations, any_injection


@needle.tool
def web_search_and_read(query: str, max_results: int = 3) -> Dict[str, Any]:
    """Search the web rapidly with SSRF/injection protection & online/offline synthesis, or queue if offline."""
    cancel_event = _current_cancel_event()
    clean_q = (query or "").strip()
    if not clean_q:
        return {"ok": False, "action": "web_search_and_read", "error": "Empty search query"}
    if cancel_event is not None and cancel_event.is_set():
        return {"ok": False, "action": "web_search_and_read", "cancelled": True, "summary": "Response stopped."}

    cap = max(1, min(int(max_results or 3), 5))
    t_fetch0 = time.perf_counter()
    try:
        hits, engine_used = _search_web(clean_q, cap)
    except Exception as exc:
        if cancel_event is not None and cancel_event.is_set():
            return {"ok": False, "action": "web_search_and_read", "cancelled": True, "summary": "Response stopped."}
        q_res = get_knowledge_bridge().curiosity.enqueue(clean_q, depth=0)
        return {
            "ok": False,
            "action": "web_search_and_read",
            "queued": True,
            "queue_id": q_res.get("id"),
            "error": str(exc),
            "summary": f"Search failed or offline; queued '{clean_q}' for idle research.",
        }

    if cancel_event is not None and cancel_event.is_set():
        return {"ok": False, "action": "web_search_and_read", "cancelled": True, "summary": "Response stopped."}

    if not hits:
        q_res = get_knowledge_bridge().curiosity.enqueue(clean_q, depth=0)
        return {
            "ok": False,
            "action": "web_search_and_read",
            "queued": True,
            "queue_id": q_res.get("id"),
            "summary": f"No live search results found; queued '{clean_q}' for follow-up.",
        }

    page_excerpts: Dict[str, Dict[str, Any]] = {}
    for hit in hits[:3]:
        if cancel_event is not None and cancel_event.is_set():
            return {"ok": False, "action": "web_search_and_read", "cancelled": True, "summary": "Response stopped."}
        try:
            page_excerpts[hit["url"]] = _fetch_and_scan_page(hit["url"])
        except Exception:
            continue
    fetch_ms = round((time.perf_counter() - t_fetch0) * 1000.0, 1)

    t_synth0 = time.perf_counter()
    summary, citations, injection_flagged, synth_mode = _synthesize_search_answer(
        clean_q, hits, page_excerpts, cancel_event=cancel_event
    )
    synth_ms = round((time.perf_counter() - t_synth0) * 1000.0, 1)
    if synth_mode == "cancelled" or (cancel_event is not None and cancel_event.is_set()):
        return {"ok": False, "action": "web_search_and_read", "cancelled": True, "summary": "Response stopped."}

    print(f"  -> [Research] source={engine_used} synth={synth_mode} fetch={fetch_ms}ms synth={synth_ms}ms")
    return {
        "ok": True,
        "action": "web_search_and_read",
        "engine": engine_used,
        "synth_mode": synth_mode,
        "query": clean_q,
        "citations": citations,
        "injection_flagged": injection_flagged,
        "fetch_ms": fetch_ms,
        "synth_ms": synth_ms,
        "summary": summary,
    }


@needle.tool
def deep_research_topic(query: str) -> Dict[str, Any]:
    """Run bounded multi-tool cloud research & produce an explanation plan and quarantined facts."""
    cancel_event = _current_cancel_event()
    clean_q = (query or "").strip()
    if not clean_q:
        return {"ok": False, "action": "deep_research_topic", "error": "Empty research topic"}
    if cancel_event is not None and cancel_event.is_set():
        return {"ok": False, "action": "deep_research_topic", "cancelled": True, "summary": "Response stopped."}

    from research_agent import ResearchAgent

    bridge = get_knowledge_bridge()
    agent = ResearchAgent(conv_engine=_get_research_engine(), knowledge_bridge=bridge, max_steps=5)
    res = agent.run(clean_q, depth=0, cancel_event=cancel_event)

    if res.get("cancelled") or (cancel_event is not None and cancel_event.is_set()):
        return {"ok": False, "action": "deep_research_topic", "cancelled": True, "summary": "Response stopped."}

    if not res.get("ok"):
        q_item = bridge.curiosity.enqueue(clean_q, depth=0)
        return {
            "ok": False,
            "action": "deep_research_topic",
            "queued": True,
            "offline": bool(res.get("offline")),
            "queue_id": q_item.get("id"),
            "summary": (
                f"Cloud Primary Brain is currently unavailable; queued '{clean_q}' in curiosity queue "
                f"(id {q_item.get('id')}) for background cloud research."
            ),
        }

    q_item = bridge.curiosity.enqueue(clean_q, depth=0)
    staged = bridge.curiosity.stage_research_result(
        int(q_item["id"]),
        summary=str(res.get("tldr") or res.get("summary") or clean_q),
        citations=list(res.get("citations") or []),
        title=clean_q,
        topic_key=clean_q,
        explanation_plan=list(res.get("explanation_plan") or []),
        key_facts=list(res.get("key_facts") or []),
    )
    for fq in list(res.get("follow_ups") or [])[:2]:
        bridge.curiosity.enqueue(str(fq), depth=1, parent_query_id=int(q_item["id"]), anchor_node=clean_q)

    return {
        "ok": True,
        "action": "deep_research_topic",
        "queue_id": int(q_item["id"]),
        "staged_status": staged.get("status"),
        "query": clean_q,
        "tldr": res.get("tldr", ""),
        "explanation_plan": res.get("explanation_plan") or [],
        "key_facts": res.get("key_facts") or [],
        "citations": res.get("citations") or [],
        "follow_ups": res.get("follow_ups") or [],
        "summary": res.get("summary", ""),
    }


@needle.tool
def queue_research_topic(query: str) -> Dict[str, Any]:
    """Queue a topic for quarantined idle background web research."""
    clean_q = (query or "").strip()
    if not clean_q:
        return {"ok": False, "action": "queue_research_topic", "error": "Missing research topic"}
    res = get_knowledge_bridge().curiosity.enqueue(clean_q, depth=0)
    return {
        "ok": bool(res.get("ok")),
        "action": "queue_research_topic",
        "queue_id": res.get("id"),
        "status": res.get("status"),
        "query": clean_q,
        "summary": f"Queued '{clean_q}' for quarantined idle research.",
    }


def _staged_tldr(item: Dict[str, Any], max_len: int = 160) -> str:
    ev = item.get("evidence") or {}
    raw = str(ev.get("summary") or ev.get("tldr") or "").strip()
    clean = re.sub(r"\s+", " ", raw).strip()
    if len(clean) > max_len:
        return clean[: max_len - 3].rstrip() + "..."
    return clean


@needle.tool
def review_staged_research(action: str = "list", item_id: int = 0, force: bool = False) -> Dict[str, Any]:
    """List, show full brief, process queued topics via cloud ResearchAgent, approve, or reject research items."""
    cancel_event = _current_cancel_event()
    act = (action or "list").strip().lower()
    bridge = get_knowledge_bridge()
    cq = bridge.curiosity

    if act == "list":
        staged = cq.list_items(status="staged", limit=15)
        flagged = cq.list_items(status="contradiction_flagged", limit=15)
        pending = cq.list_items(status="pending", limit=10)
        items = flagged + staged
        parts = [
            f"Found {len(staged)} staged, {len(flagged)} contradiction-flagged, "
            f"and {len(pending)} pending queued research item(s)."
        ]
        if items:
            staged_lines = []
            for it in items[:5]:
                tldr_snip = _staged_tldr(it)
                line = f"#{it['id']} {str(it.get('query') or '')[:60]} [{it['status']}]"
                if tldr_snip:
                    line += f" — {tldr_snip}"
                staged_lines.append(line)
            parts.append("Staged:\n" + "\n".join(staged_lines))
        if pending:
            pend_desc = "; ".join(
                f"#{it['id']} {str(it.get('query') or '')[:60]}"
                for it in pending[:5]
            )
            parts.append(f"Queued: {pend_desc}.")
        return {
            "ok": True,
            "action": "review_staged_research",
            "review_action": "list",
            "staged_count": len(staged),
            "flagged_count": len(flagged),
            "pending_count": len(pending),
            "items": items,
            "pending_items": pending,
            "summary": " ".join(parts),
        }

    if act in ("show", "read", "view", "open", "inspect"):
        if not item_id:
            return {"ok": False, "action": "review_staged_research", "error": "Missing item_id to show"}
        target_id = int(item_id)
        match = next((it for it in cq.list_items(limit=200) if int(it.get("id") or 0) == target_id), None)
        if match is None:
            return {
                "ok": False,
                "action": "review_staged_research",
                "status": "not_found",
                "item_id": target_id,
                "summary": f"Staged research item #{target_id} was not found.",
            }
        ev = match.get("evidence") or {}
        tldr = str(ev.get("summary") or ev.get("tldr") or "").strip()
        plan = [str(s).strip() for s in (match.get("explanation_plan") or ev.get("explanation_plan") or []) if str(s).strip()]
        facts = [str(f).strip() for f in (match.get("key_facts") or ev.get("key_facts") or []) if str(f).strip()]
        citations = [c for c in (ev.get("citations") or []) if isinstance(c, dict) and c.get("url")]

        lines = [f"#{target_id} {match.get('query', '')} [{match.get('status', 'staged')}]"]
        if tldr:
            lines.append(f"TL;DR: {tldr}")
        if plan:
            lines.append("Explanation:\n" + "\n".join(plan))
        if facts:
            lines.append("Key Facts:\n" + "\n".join(f"- {f}" for f in facts))
        if citations:
            src_txt = "; ".join(f"{c.get('title') or c['url']} ({c['url']})" for c in citations[:4])
            lines.append(f"Sources: {src_txt}")
        return {
            "ok": True,
            "action": "review_staged_research",
            "review_action": "show",
            "item_id": target_id,
            "item": match,
            "tldr": tldr,
            "explanation_plan": plan,
            "key_facts": facts,
            "citations": citations,
            "summary": "\n\n".join(lines),
        }

    if act in ("process_now", "process", "run_queue"):
        if cancel_event is not None and cancel_event.is_set():
            return {"ok": False, "action": "review_staged_research", "cancelled": True, "summary": "Response stopped."}
        from research_agent import ResearchAgent

        pending = cq.list_items(status="pending", limit=10)
        if not pending:
            return {
                "ok": True,
                "action": "review_staged_research",
                "review_action": "process_now",
                "processed": 0,
                "staged_ids": [],
                "summary": "Curiosity queue has no pending topics right now.",
            }

        agent = ResearchAgent(conv_engine=_get_research_engine(), knowledge_bridge=bridge, max_steps=5)
        batch_res = cq.process_idle_batch(
            lambda q, depth=0: agent.run(q, depth=depth, cancel_event=cancel_event),
            should_abort=(lambda: bool(cancel_event is not None and cancel_event.is_set())),
            max_queries=3,
            sleep_fn=lambda _s: None,
            delay_range=(0.0, 0.0),
        )
        processed = int(batch_res.get("processed", 0))
        staged_ids = list(batch_res.get("staged_ids") or [])
        if processed == 0:
            return {
                "ok": False,
                "action": "review_staged_research",
                "review_action": "process_now",
                "processed": 0,
                "staged_ids": [],
                "summary": "Cloud Primary Brain is offline or could not complete queued research; items remain pending.",
            }
        return {
            "ok": True,
            "action": "review_staged_research",
            "review_action": "process_now",
            "processed": processed,
            "staged_ids": staged_ids,
            "summary": f"Processed {processed} queued research topic(s) into staging (IDs: {', '.join(str(i) for i in staged_ids)}).",
        }

    if act in ("approve", "promote"):
        if not item_id:
            return {"ok": False, "action": "review_staged_research", "error": "Missing item_id to approve"}
        res = cq.promote_staged_item(int(item_id), force=bool(force))
        return {
            "ok": bool(res.get("ok")),
            "action": "review_staged_research",
            "review_action": "approve",
            **res,
            "summary": res.get("message") or f"Research item {item_id} status: {res.get('status')}.",
        }

    if act in ("reject", "drop", "delete"):
        if not item_id:
            return {"ok": False, "action": "review_staged_research", "error": "Missing item_id to reject"}
        res = cq.reject_staged_item(int(item_id))
        return {
            "ok": bool(res.get("ok")),
            "action": "review_staged_research",
            "review_action": "reject",
            **res,
            "summary": f"Rejected research item {item_id}.",
        }

    return {"ok": False, "action": "review_staged_research", "error": f"Unknown review action: {action!r}"}
