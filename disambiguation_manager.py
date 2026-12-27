"""disambiguation_manager.py - Global Domain-Agnostic Disambiguation Engine (Phase 13.2a).

Unifies interactive disambiguation across domains (Chrome profiles, contacts,
files/folders, apps, MCP tools) using a single ranked candidate state machine:
- Numbered and ordinal picks ('2', '#2', 'open 2', 'second', 'third')
- Recency picks ('most recent', 'recent', 'last one', 'previous one')
- Name / alias / email-first-word matching with recursive narrowing when >= 2 match
- Out-of-range recovery, single-word typo reprompt, cancel, and unrelated escape
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional


_CARDINALS: Dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_ORDINALS: Dict[str, int] = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "sixth": 6,
    "6th": 6,
    "seventh": 7,
    "7th": 7,
    "eighth": 8,
    "8th": 8,
    "ninth": 9,
    "9th": 9,
    "tenth": 10,
    "10th": 10,
    "eleventh": 11,
    "11th": 11,
    "twelfth": 12,
    "12th": 12,
    "thirteenth": 13,
    "13th": 13,
    "fourteenth": 14,
    "14th": 14,
    "fifteenth": 15,
    "15th": 15,
    "sixteenth": 16,
    "16th": 16,
    "seventeenth": 17,
    "17th": 17,
    "eighteenth": 18,
    "18th": 18,
    "nineteenth": 19,
    "19th": 19,
    "twentieth": 20,
    "20th": 20,
}

_RECENCY_GUARD_RE = re.compile(
    r"\b(?:previous|prev|last|recent|latest|prior|earlier)\b",
    re.IGNORECASE,
)

_NUMERIC_LEAD_FRAME_RE = re.compile(
    r"^(?:(?:please|open|launch|select|pick|use|choose|click|tap|the|my|a|number|no\.?|option|profile|element|ref|item)\s+)+",
    re.IGNORECASE,
)

_NUMERIC_TRAIL_FRAME_RE = re.compile(
    r"\s+(?:profile|option|item|element|ref)$",
    re.IGNORECASE,
)

_CANCEL_RE = re.compile(
    r"^(?:cancel(?:\s+that|\s+it)?|never\s*mind|no(?:\s+thanks)?|nope|stop|abort|forget\s+it|leave\s+it|mat\s+karo|rehne\s+do|nahi)[.!?]*$",
    re.IGNORECASE,
)

_PREVIOUS_RE = re.compile(
    r"^(?:(?:open|use|launch|select|pick)\s+)?(?:the\s+|my\s+)?(?:previous(?:\s+one|\s+profile)?|prev(?:\s+one)?|before\s+that|prior(?:\s+one)?)[.!?]*$",
    re.IGNORECASE,
)

_MOST_RECENT_RE = re.compile(
    r"^(?:(?:open|use|launch|select|pick)\s+)?(?:the\s+|my\s+)?(?:most\s+recent(?:\s+one|\s+profile)?|recent(?:\s+one|\s+profile)?|latest(?:\s+one|\s+profile)?|last(?:\s+one|\s+used|\s+opened)?|newest(?:\s+one)?)[.!?]*$",
    re.IGNORECASE,
)

_UNRELATED_CUE_RE = re.compile(
    r"\b(?:what|why|how|when|where|who|volume|brightness|remind|reminder|timer|weather|"
    r"clipboard|battery|cpu|ram|ip|panic|restart|shutdown|sleep|search|google|wiki|"
    r"wikipedia|history|memory|joke|summarize|summary|scan|organize|close|kill|exit|"
    r"time|date|notepad|calculator|browse|navigate|read|scroll|fill|tabs|browser|"
    r"write|type|dictate|hotkey)\b",
    re.IGNORECASE,
)

_CHOICE_FRAMING_WORDS = frozenset({
    "open", "launch", "use", "select", "pick", "choose", "with", "profile",
    "account", "option", "item", "element", "ref", "number", "no", "the", "my",
    "this", "that", "one", "a", "an", "please", "in", "for", "from", "to",
})


def extract_email_first_word(email_or_local: str) -> str:
    """Return the lowercase leading alphabetic/alphanumeric word from an email local-part."""
    raw = (email_or_local or "").strip()
    if "@" in raw:
        raw = raw.split("@", 1)[0]
    parts = [p for p in re.split(r"[._\-0-9\s]+", raw.lower()) if p]
    if parts:
        return parts[0]
    fallback = re.sub(r"[^a-z0-9]", "", raw.lower())
    return fallback


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", (text or "").strip().lower())).strip()


def _word_tokens(text: str) -> List[str]:
    return [t for t in re.split(r"[\s._\-@]+", (text or "").lower()) if t]


def normalize_candidate(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a disambiguation candidate dictionary to the shared schema."""
    payload = dict(raw.get("payload") or {})
    label = str(raw.get("label") or raw.get("name") or raw.get("id") or "Option").strip()
    cid = str(raw.get("id") or label).strip()
    display_hint = str(raw.get("display_hint") or raw.get("hint") or "").strip()
    email_fw = str(raw.get("email_first_word") or "").strip().lower()
    if not email_fw and payload.get("email_local"):
        email_fw = extract_email_first_word(str(payload["email_local"]))
    aliases = [str(a).strip() for a in (raw.get("aliases") or []) if str(a).strip()]
    return {
        "id": cid,
        "label": label,
        "display_hint": display_hint,
        "aliases": aliases,
        "email_first_word": email_fw,
        "last_used_at": float(raw.get("last_used_at") or 0.0),
        "is_previous": bool(raw.get("is_previous", False)),
        "payload": payload,
    }


def format_candidate_lines(candidates: List[Dict[str, Any]]) -> str:
    """Render numbered candidate lines marking [most recent] without exposing raw full emails."""
    if not candidates:
        return ""
    most_recent_idx = -1
    for i, c in enumerate(candidates):
        if c.get("payload", {}).get("is_most_recent"):
            most_recent_idx = i
            break
    if most_recent_idx == -1:
        max_ts = max(float(c.get("last_used_at") or 0.0) for c in candidates)
        if max_ts > 0:
            for i, c in enumerate(candidates):
                if float(c.get("last_used_at") or 0.0) == max_ts:
                    most_recent_idx = i
                    break

    lines: List[str] = []
    for idx, cand in enumerate(candidates, 1):
        label = str(cand.get("label") or f"Option {idx}")
        hint = str(cand.get("display_hint") or "").strip()
        if "@" in hint:
            hint = hint.split("@", 1)[0].strip()
        hint_part = f" ({hint})" if hint and hint.lower() != label.lower() else ""
        rec_tag = " [most recent]" if (idx - 1) == most_recent_idx else ""
        def_tag = " [default]" if cand.get("payload", {}).get("is_default") else ""
        lines.append(f"#{idx} {label}{hint_part}{rec_tag}{def_tag}")
    return "\n".join(lines)


def _strip_wake_and_punct(query: str) -> str:
    q = (query or "").strip()
    q = re.sub(r"^(?:hey|hi|hello)?\s*(?:jarvis|friday)[,:\s]*", "", q, flags=re.IGNORECASE).strip()
    return q.rstrip(".!?").strip()


def parse_spoken_number(text: str) -> Optional[int]:
    """Parse digits ('5', '#5', 'number 5'), cardinal words ('one'..'twenty'), and ordinals ('first'..'twentieth', '5th')."""
    clean = _strip_wake_and_punct(text).lower()
    if not clean or _RECENCY_GUARD_RE.search(clean):
        return None
    stripped = _NUMERIC_LEAD_FRAME_RE.sub("", clean, count=1).strip()
    stripped = _NUMERIC_TRAIL_FRAME_RE.sub("", stripped).strip()
    # Allow trailing "one" only after an ordinal or numeric token (e.g. "first one", never "previous one")
    m_ord_one = re.fullmatch(r"(.+?)\s+one", stripped)
    if m_ord_one and (m_ord_one.group(1).lstrip("#") in _ORDINALS or re.fullmatch(r"#?\d{1,3}(?:st|nd|rd|th)?", m_ord_one.group(1))):
        stripped = m_ord_one.group(1).strip()
    tok = stripped.lstrip("#").strip()
    if not tok:
        return None
    m_dig = re.fullmatch(r"(\d{1,3})(?:st|nd|rd|th)?", tok)
    if m_dig:
        val = int(m_dig.group(1))
        return val if 1 <= val <= 20 else None
    if tok in _CARDINALS:
        return _CARDINALS[tok]
    if tok in _ORDINALS:
        return _ORDINALS[tok]
    return None


def _parse_number_or_ordinal(clean_q: str) -> Optional[int]:
    parsed = parse_spoken_number(clean_q)
    if parsed is not None:
        return parsed
    low = (clean_q or "").strip().lower()
    if re.fullmatch(r"(?:(?:open|pick|select|use|choose|number|no\.?|#)\s*)*0+", low):
        return 0
    return None


def _select_most_recent(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    for c in candidates:
        if c.get("payload", {}).get("is_most_recent"):
            return c
    ranked = sorted(candidates, key=lambda c: float(c.get("last_used_at") or 0.0), reverse=True)
    return ranked[0]


def _select_previous(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    for c in candidates:
        if c.get("is_previous"):
            return c
    ranked = sorted(candidates, key=lambda c: float(c.get("last_used_at") or 0.0), reverse=True)
    return ranked[1] if len(ranked) >= 2 else ranked[0]


_COMPOUND_SPLIT_RE = re.compile(
    r"(?:\s*,\s*(?:and\s+|then\s+)|\s+(?:and\s+then|and|then)\s+)",
    re.IGNORECASE,
)


def split_compound_followup(query: str, candidates: List[Dict[str, Any]]) -> Optional[tuple[str, str]]:
    """Split '<choice> and/then <next_command>' only when the left side uniquely selects a candidate."""
    clean = _strip_wake_and_punct(query)
    if not clean or not candidates:
        return None
    parts = _COMPOUND_SPLIT_RE.split(clean, maxsplit=1)
    if len(parts) != 2:
        return None
    left, right = parts[0].strip(), parts[1].strip()
    if not left or not right:
        return None
    if match_candidates(left, candidates).get("kind") != "selected":
        return None
    return left, right


def match_candidates(query: str, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Match a user query/follow-up against normalized candidates cleanly."""
    clean = _strip_wake_and_punct(query)
    if not clean or not candidates:
        return {"kind": "none"}

    if _CANCEL_RE.match(clean):
        return {"kind": "cancel"}

    if _PREVIOUS_RE.match(clean):
        return {"kind": "selected", "candidate": _select_previous(candidates), "reason": "previous"}

    if _MOST_RECENT_RE.match(clean):
        return {"kind": "selected", "candidate": _select_most_recent(candidates), "reason": "most_recent"}

    idx = _parse_number_or_ordinal(clean)
    if idx is not None:
        if 1 <= idx <= len(candidates):
            return {"kind": "selected", "candidate": candidates[idx - 1], "reason": "index"}
        return {"kind": "out_of_range", "index": idx, "max_index": len(candidates)}

    # Strip choice framing tokens so "open slack" -> "slack"
    raw_words = _word_tokens(clean)
    meaningful = [w for w in raw_words if w not in _CHOICE_FRAMING_WORDS] or raw_words
    target_norm = _norm_key(" ".join(meaningful))
    target_compact = re.sub(r"[\s._\-]+", "", target_norm)
    target_tokens = [t for t in _word_tokens(" ".join(meaningful)) if len(t) >= 2]
    if not target_norm:
        return {"kind": "none"}

    exact_matches: List[Dict[str, Any]] = []
    prefix_matches: List[Dict[str, Any]] = []

    for cand in candidates:
        payload = cand.get("payload") or {}
        key_strings = [
            cand.get("id", ""),
            cand.get("label", ""),
            cand.get("email_first_word", ""),
            str(payload.get("email_local") or ""),
            *(cand.get("aliases") or []),
        ]
        exact_set = set()
        token_set = set()
        compact_list = []
        for s in key_strings:
            ns = _norm_key(str(s))
            if not ns:
                continue
            exact_set.add(ns)
            exact_set.add(re.sub(r"[\s._\-]+", "", ns))
            compact_list.append(re.sub(r"[\s._\-]+", "", ns))
            for tok in _word_tokens(str(s)):
                token_set.add(tok)

        all_tokens_present = bool(target_tokens) and all(t in token_set for t in target_tokens)
        is_exact = (
            target_norm in exact_set
            or target_compact in exact_set
            or (len(meaningful) == 1 and target_norm in token_set)
            or (len(target_tokens) >= 2 and all_tokens_present)
        )
        if is_exact:
            exact_matches.append(cand)
            continue

        if len(target_compact) >= 3:
            is_pref = any(k.startswith(target_compact) or target_compact in k for k in compact_list) or any(
                tok.startswith(target_compact) for tok in token_set
            )
            if is_pref:
                prefix_matches.append(cand)

    chosen_pool = exact_matches if exact_matches else prefix_matches
    if len(chosen_pool) == 1:
        return {"kind": "selected", "candidate": chosen_pool[0], "reason": "match"}
    if len(chosen_pool) >= 2:
        return {"kind": "multiple", "matches": chosen_pool}
    return {"kind": "none"}


def _should_yield_unrelated(raw_query: str) -> bool:
    """Return True only for multi-word unrelated commands/questions; keep single-word typos inside state."""
    clean = _strip_wake_and_punct(raw_query).lower()
    words = re.findall(r"[a-z0-9]+", clean)
    if len(words) < 2:
        return False
    if _UNRELATED_CUE_RE.search(clean):
        return True
    first = words[0]
    if len(words) >= 3 and first not in _CHOICE_FRAMING_WORDS and first != "chrome":
        return True
    return False


@dataclass
class DisambiguationSession:
    """Active ephemeral disambiguation session held by DisambiguationManager."""
    domain: str
    prompt_title: str
    candidates: List[Dict[str, Any]]
    executor: str = ""
    callback_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None
    persona: str = "jarvis"
    created_at: float = field(default_factory=time.time)
    expires_at: float = 0.0
    extra_context: Dict[str, Any] = field(default_factory=dict)


_EXECUTOR_REGISTRY: Dict[str, Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = {}
_REG_LOCK = threading.RLock()


def register_executor(name: str, fn: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]) -> None:
    """Register a reusable disambiguation choice executor under a domain/action key."""
    with _REG_LOCK:
        _EXECUTOR_REGISTRY[str(name)] = fn


def _default_chrome_executor(candidate: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    from chrome_profiles import launch_chrome_profile
    return launch_chrome_profile(
        candidate,
        url=str(context.get("url") or ""),
        recency_path=context.get("recency_path"),
    )


def _default_chrome_set_executor(candidate: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    from chrome_profiles import apply_default_chrome_profile
    return apply_default_chrome_profile(
        candidate,
        recency_path=context.get("recency_path"),
    )


register_executor("chrome_profile", _default_chrome_executor)
register_executor("chrome_set_default", _default_chrome_set_executor)


class DisambiguationManager:
    """Thread-safe global multi-candidate disambiguation manager."""

    def __init__(self, default_ttl: float = 30.0) -> None:
        self.default_ttl = default_ttl
        self._session: Optional[DisambiguationSession] = None
        self._lock = threading.RLock()

    def get_active(self, reference_time: Optional[float] = None) -> Optional[DisambiguationSession]:
        with self._lock:
            if self._session is None:
                return None
            now = reference_time or time.time()
            if now > self._session.expires_at:
                self._session = None
                return None
            return self._session

    def clear(self) -> None:
        with self._lock:
            self._session = None

    def activate(
        self,
        *,
        domain: str,
        prompt_title: str,
        candidates: List[Dict[str, Any]],
        executor: str = "",
        callback_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None,
        persona: str = "jarvis",
        ttl: Optional[float] = None,
        intro: str = "",
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Activate a pending disambiguation prompt and sync InteractionStateManager."""
        normed = [normalize_candidate(c) for c in candidates]
        timeout = ttl if ttl is not None else self.default_ttl
        with self._lock:
            self._session = DisambiguationSession(
                domain=domain,
                prompt_title=prompt_title,
                candidates=normed,
                executor=executor or domain,
                callback_fn=callback_fn,
                persona=persona,
                expires_at=time.time() + timeout,
                extra_context=dict(extra_context or {}),
            )
            prompt_text = self.format_prompt(intro=intro)

        try:
            from interaction_manager import get_interaction_manager
            get_interaction_manager().set_disambiguation(
                domain=domain,
                prompt_title=prompt_title,
                candidates=normed,
                persona=persona,
                ttl=timeout,
            )
        except Exception:
            pass

        return {
            "ok": True,
            "needs_disambiguation": True,
            "domain": domain,
            "candidates": normed,
            "prompt_title": prompt_title,
            "summary": prompt_text,
        }

    def activate_from_result(
        self,
        res: Dict[str, Any],
        *,
        persona: str = "jarvis",
        ttl: Optional[float] = None,
    ) -> str:
        """Activate from a standardized skill result containing needs_disambiguation=True."""
        candidates = list(res.get("candidates") or [])
        domain = str(res.get("domain") or "generic")
        prompt_title = str(res.get("prompt_title") or "Which option would you like, sir?")
        executor = str(res.get("executor") or domain)
        cb = res.get("callback_fn") if callable(res.get("callback_fn")) else None
        out = self.activate(
            domain=domain,
            prompt_title=prompt_title,
            candidates=candidates,
            executor=executor,
            callback_fn=cb,
            persona=persona,
            ttl=ttl,
            intro=str(res.get("intro") or ""),
            extra_context=dict(res.get("context") or {}),
        )
        return str(res.get("summary") or out["summary"])

    def format_prompt(self, intro: str = "") -> str:
        with self._lock:
            sess = self.get_active()
            if sess is None:
                return ""
            listed = format_candidate_lines(sess.candidates)
            parts = [p for p in (intro.strip(), listed, sess.prompt_title.strip()) if p]
            return "\n".join(parts)

    def _sync_interaction(self, sess: DisambiguationSession, ttl: float) -> None:
        try:
            from interaction_manager import get_interaction_manager
            get_interaction_manager().set_disambiguation(
                domain=sess.domain,
                prompt_title=sess.prompt_title,
                candidates=sess.candidates,
                persona=sess.persona,
                ttl=ttl,
            )
        except Exception:
            pass

    def _clear_all(self) -> None:
        with self._lock:
            self._session = None
        try:
            from interaction_manager import get_interaction_manager
            get_interaction_manager().clear()
        except Exception:
            pass

    def resolve_followup(
        self,
        query: str,
        *,
        persona: str = "jarvis",
        reference_time: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Resolve a user follow-up against the active disambiguation session."""
        with self._lock:
            sess = self.get_active(reference_time=reference_time)
            if sess is None:
                return {"mode": "none"}
            candidates = list(sess.candidates)
            match = match_candidates(query, candidates)
            kind = match.get("kind")

            if kind == "cancel":
                dom = sess.domain
                self._clear_all()
                msg = "Understood, sir. Action cancelled." if persona == "jarvis" else "Got it, cancelled!"
                return {"mode": "cancelled", "domain": dom, "spoken": msg}

            if kind == "out_of_range":
                sess.expires_at = time.time() + self.default_ttl
                self._sync_interaction(sess, self.default_ttl)
                n = int(match.get("max_index") or len(candidates))
                msg = (
                    f"Please choose a number between 1 and {n}, sir."
                    if persona == "jarvis"
                    else f"Please pick a number between 1 and {n}."
                )
                return {"mode": "reprompt", "spoken": msg}

            if kind == "multiple":
                narrowed = list(match["matches"])
                sess.candidates = narrowed
                sess.expires_at = time.time() + self.default_ttl
                self._sync_interaction(sess, self.default_ttl)
                intro = f"Multiple options matched '{query.strip()}':"
                prompt_text = self.format_prompt(intro=intro)
                return {
                    "mode": "narrowed",
                    "domain": sess.domain,
                    "candidates": narrowed,
                    "spoken": prompt_text,
                }

            if kind == "selected":
                chosen = match["candidate"]
                cb = sess.callback_fn
                exec_key = sess.executor
                dom = sess.domain
                merged_ctx = dict(sess.extra_context or {})
                merged_ctx.update(dict(context or {}))
                sess_followup = str(merged_ctx.get("followup_command") or "").strip()
                self._clear_all()
                exec_fn = cb
                if exec_fn is None:
                    with _REG_LOCK:
                        exec_fn = _EXECUTOR_REGISTRY.get(exec_key) or _EXECUTOR_REGISTRY.get(dom)
                if exec_fn is not None:
                    try:
                        exec_res = exec_fn(chosen, merged_ctx)
                    except Exception as exc:
                        exec_res = {"ok": False, "error": str(exc)}
                else:
                    exec_res = {
                        "ok": True,
                        "action": f"select_{dom}",
                        "selected": chosen,
                        "summary": f"Selected {chosen.get('label')}.",
                    }
                return {
                    "mode": "executed",
                    "domain": dom,
                    "candidate": chosen,
                    "result": exec_res,
                    "followup_command": sess_followup,
                }

            # kind == "none": single-word typos reprompt cleanly; multi-word unrelated yields
            if _should_yield_unrelated(query):
                self._clear_all()
                return {"mode": "yield"}

            sess.expires_at = time.time() + self.default_ttl
            self._sync_interaction(sess, self.default_ttl)
            n = len(candidates)
            msg = (
                f"No match found for '{query.strip()}'. Please pick 1..{n}, a name, 'most recent', 'previous one', or say 'cancel'."
            )
            return {"mode": "reprompt", "spoken": msg}


_DISAMBIGUATION_MGR: Optional[DisambiguationManager] = None
_MGR_INIT_LOCK = threading.Lock()


def get_disambiguation_manager() -> DisambiguationManager:
    """Singleton getter for DisambiguationManager."""
    global _DISAMBIGUATION_MGR
    if _DISAMBIGUATION_MGR is None:
        with _MGR_INIT_LOCK:
            if _DISAMBIGUATION_MGR is None:
                _DISAMBIGUATION_MGR = DisambiguationManager()
    return _DISAMBIGUATION_MGR
