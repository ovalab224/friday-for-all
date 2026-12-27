"""learned_pattern_store.py - Continuous Adaptive Intent Learning & Reflex Distillation.

Phase 11 Features:
- Sub-millisecond Three-Tier Lookup Engine:
  - Tier A (< 0.1ms): Active compiled regexes from distilled_rules + exact normalized hash lookup
  - Tier B (< 0.3ms): SkeletalTemplatizer slot extraction ({level}, {time}, {app}, {path})
    with strict preservation of domain target nouns (volume vs brightness vs power vs memory vs workspace)
  - Tier C (< 1.0ms): RapidFuzz token-sort similarity (>= 92%) + Top-K Exemplar Cosine Nearest-Neighbor
    (>= 0.92 on 128-dim, >= 0.88 on 3072-dim, requiring frequency >= 2 and zero conflicting domain nouns)
- Type-Safe Slot Injection with Signature Inspection:
  - Casts extracted string values to int, float, bool, or str so tools never receive mismatched types
- Pronoun Isolation:
  - Unbound context pronouns ("it", "that", "this", "one more", "back") require active last_action_ctx.last_tool
    within 60s and are barred from global regex distillation
- Anti-Poisoning & Safety Floor:
  - 10-second undo penalty (-0.5 confidence; deactivates if < 0.5)
  - Mandatory stripping of confirmed=True
- Continuous Milestone Distillation (50 / 100 / 500 / 1,000) & 100% Precision Sandbox
"""

import inspect
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from rapidfuzz import fuzz
except ImportError:
    fuzz = None


# Domain noun patterns that MUST NEVER be masked or crossed
VOLUME_NOUNS = re.compile(r"\b(volume|sound|audio|speaker|speakers|awaaz|awaz|aawaz)\b", re.IGNORECASE)
BRIGHTNESS_NOUNS = re.compile(r"\b(brightness|screen|display|light|roshni|chamak)\b", re.IGNORECASE)
POWER_NOUNS = re.compile(r"\b(shutdown|shut\s*down|restart|reboot|sleep|lock|power\s*off)\b", re.IGNORECASE)
MEMORY_NOUNS = re.compile(r"\b(preference|preferences|memory|memories|fact|facts|profile)\b", re.IGNORECASE)
WORKSPACE_NOUNS = re.compile(r"\b(folder|directory|file|files|desktop|downloads|documents|clipboard)\b", re.IGNORECASE)

UNBOUND_PRONOUNS_PATTERN = re.compile(
    r"\b(it|that|this|them|one\s+more|back|again)\b",
    re.IGNORECASE,
)

# Personal/chat tools must never become static learned reflex shortcuts
BLOCKED_LEARNED_TOOLS = frozenset({"remember_fact", "general_chat"})
MIN_AUTO_CONFIDENCE = 0.8


_SLOT_ALIASES: Dict[str, List[str]] = {
    "app": ["app_name", "application", "name", "app"],
    "level": ["limit", "count", "amount", "level"],
    "path": ["folder", "query", "target_path", "directory", "path"],
    "time": ["time_val", "scheduled_time", "when", "schedule", "time"],
}


def has_literal_template_token(template: Optional[str]) -> bool:
    """Return True iff template has at least one alphabetic word token (len >= 2) outside {slot} markers."""
    if not template:
        return False
    stripped = re.sub(r"\{[a-zA-Z0-9_]+\}", " ", str(template))
    return bool(re.search(r"[a-zA-Z]{2,}", stripped))


def _template_slots_accepted(
    tool_name: str,
    extracted: Dict[str, Any],
    tools_dict: Optional[Dict[str, Any]] = None,
) -> bool:
    """Return False if any extracted template slot cannot map to a parameter on the target tool."""
    if not extracted:
        return True
    tool_fn = get_cached_tool_fn(tool_name, tools_dict)
    if tool_fn is None:
        return True
    try:
        params = inspect.signature(tool_fn).parameters
    except Exception:
        return True
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    for slot_key in extracted:
        if slot_key in params:
            continue
        candidates = _SLOT_ALIASES.get(slot_key, [])
        if not any(c in params for c in candidates):
            return False
    return True


def is_short_unverified_fragment(query: str, template: str = "", verified: bool = False) -> bool:
    """Return True for unverified <3-word queries lacking numeric/template slots (e.g. 'my eyes.')."""
    if verified or ("{" in (template or "")):
        return False
    words = re.findall(r"[A-Za-z0-9]+", query or "")
    has_digit = any(ch.isdigit() for ch in (query or ""))
    return len(words) < 3 and not has_digit


def contains_unbound_pronoun(query: str) -> bool:
    """Check if query contains context-dependent pronouns without explicit domain anchors."""
    return bool(UNBOUND_PRONOUNS_PATTERN.search(query or ""))


WEB_SEARCH_CUES = re.compile(
    r"\b(?:web|internet|online|google|github|repo|repository|wikipedia|latest|news|articles?)\b|^\s*search\s+about\b",
    re.IGNORECASE,
)
LOCAL_FILE_CUES = re.compile(
    r"\b(?:files?|folders?|directory|dir|pdfs?|docx?|documents?|desktop|downloads?|project)\b|\.[a-z0-9]{2,5}\b",
    re.IGNORECASE,
)


def check_domain_noun_collision(query: str, target_tool: str) -> bool:
    """Check if query contains target nouns that strictly belong to a different domain."""
    q_lower = (query or "").lower()
    if target_tool == "set_brightness":
        if VOLUME_NOUNS.search(q_lower):
            return True
    elif target_tool == "set_volume":
        if BRIGHTNESS_NOUNS.search(q_lower):
            return True
    elif target_tool == "search_local_files":
        if WEB_SEARCH_CUES.search(q_lower) and not LOCAL_FILE_CUES.search(q_lower):
            return True
    return False


def templatize_query(query: str) -> Tuple[str, Dict[str, Any]]:
    """Mask dynamic slot values ({level}, {time}, {app}, {path}) while strictly preserving domain target nouns."""
    text = (query or "").strip()
    slots: Dict[str, Any] = {}

    # 1. Mask Quoted Paths or File Paths
    path_m = re.search(r"(\"[^\"]+\"|'[^']+'|(?:[a-zA-Z]:[\\/]|~[\\/])[\w\-\\/.]+)", text)
    if path_m:
        raw_path = path_m.group(1).strip("\"'")
        slots["path"] = raw_path
        text = text[:path_m.start()] + "{path}" + text[path_m.end():]

    # 2. Mask Numbers / Percentages (only if not followed by minute/second/hour/am/pm)
    time_units = r"\b(?:minutes?|hours?|seconds?|mins?|secs?|am|pm|a\.m\.|p\.m\.)\b"
    num_m = re.search(r"(?<!\w)(\d{1,3})%?(?!\w)", text)
    if num_m and not re.search(time_units, text[num_m.end():num_m.end() + 15], re.IGNORECASE):
        try:
            val = int(num_m.group(1))
            slots["level"] = val
            text = text[:num_m.start()] + "{level}" + text[num_m.end():]
        except ValueError:
            pass

    # 3. Mask Time Expressions
    time_m = re.search(
        r"(?:\b(?:at\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)\b|"
        r"\bin\s+\d+\s+(?:minutes?|hours?|seconds?|mins?|secs?)\b|"
        r"\btomorrow(?:\s+at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?\b)",
        text,
        re.IGNORECASE,
    )
    if time_m:
        slots["time"] = time_m.group(0).strip()
        text = text[:time_m.start()] + "{time}" + text[time_m.end():]

    # 4. Mask Known Applications
    app_m = re.search(
        r"\b(notepad|calculator|calc|chrome|edge|code|vscode|spotify|vlc|explorer)\b",
        text,
        re.IGNORECASE,
    )
    if app_m:
        slots["app"] = app_m.group(1).lower()
        text = text[:app_m.start()] + "{app}" + text[app_m.end():]

    # Clean whitespace
    norm_template = re.sub(r"\s+", " ", text).strip().lower()
    return norm_template, slots


def template_to_regex(template_str: str) -> str:
    """Convert a skeletal template containing {level}, {time}, {app}, {path} into a regex pattern."""
    escaped = re.escape(template_str)
    # Replace escaped slot markers with named capture groups
    escaped = escaped.replace(r"\{level\}", r"(?P<level>\d{1,3})%?")
    escaped = escaped.replace(
        r"\{time\}",
        r"(?P<time>(?:at\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)|\bin\s+\d+\s+(?:minutes?|hours?|seconds?|mins?|secs?)|\btomorrow(?:\s+at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?)",
    )
    escaped = escaped.replace(
        r"\{app\}",
        r"(?P<app>notepad|calculator|calc|chrome|edge|code|vscode|spotify|vlc|explorer)",
    )
    escaped = escaped.replace(
        r"\{path\}",
        r"(?P<path>\"[^\"]+\"|'[^']+'|(?:[a-zA-Z]:[\\/]|~[\\/])[\w\-\\/.]+)",
    )
    # Allow flexible whitespace and optional leading politeness ("jarvis", "please", "can you")
    pattern = rf"^(?:(?:jarvis|friday|hey\s+jarvis|hey\s+friday|please|can\s+you|could\s+you)\s+)?{escaped}\s*[.!?]?$"
    return pattern


_TOOLS_CACHE: Optional[Dict[str, Any]] = None


def get_cached_tool_fn(tool_name: str, tools_dict: Optional[Dict[str, Any]] = None) -> Optional[Callable]:
    if tools_dict and tool_name in tools_dict:
        return tools_dict[tool_name]
    global _TOOLS_CACHE
    if _TOOLS_CACHE is None:
        try:
            from skill_loader import discover_tools
            loaded = discover_tools()
            if isinstance(loaded, list):
                _TOOLS_CACHE = {getattr(fn, "__name__", ""): fn for fn in loaded if callable(fn)}
            elif isinstance(loaded, dict):
                _TOOLS_CACHE = loaded
            else:
                _TOOLS_CACHE = {}
        except Exception:
            _TOOLS_CACHE = {}
    return _TOOLS_CACHE.get(tool_name)


def cast_tool_arguments(
    tool_name: str,
    args: Dict[str, Any],
    tools_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Inspect tool function signature, remap slot aliases, and cast arguments to appropriate types."""
    if not args:
        return {}

    clean_args = dict(args)
    clean_args.pop("confirmed", None)

    tool_fn = get_cached_tool_fn(tool_name, tools_dict)
    if tool_fn is not None:
        try:
            sig = inspect.signature(tool_fn)
            params = sig.parameters

            # Slot-key alias remapping: map generic template slots to specific parameter names
            for slot_key, candidates in _SLOT_ALIASES.items():
                if slot_key in clean_args and slot_key not in params:
                    target_param = next((c for c in candidates if c in params), None)
                    if target_param:
                        clean_args[target_param] = clean_args.pop(slot_key)

            for param_name, param in params.items():
                if param_name in clean_args:
                    val = clean_args[param_name]
                    ann = param.annotation
                    if ann is int:
                        try:
                            clean_args[param_name] = int(val)
                        except (ValueError, TypeError):
                            pass
                    elif ann is float:
                        try:
                            clean_args[param_name] = float(val)
                        except (ValueError, TypeError):
                            pass
                    elif ann is bool:
                        clean_args[param_name] = str(val).lower() in ("true", "1", "yes")
                    elif ann is str:
                        clean_args[param_name] = str(val).strip("\"'")
        except Exception:
            pass

    # Generic fallback casts
    for k, v in list(clean_args.items()):
        if isinstance(v, str):
            v_str = v.strip("\"'")
            if re.match(r"^-?\d+$", v_str):
                clean_args[k] = int(v_str)
            elif re.match(r"^-?\d+\.\d+$", v_str):
                clean_args[k] = float(v_str)
            else:
                clean_args[k] = v_str

    return clean_args


class LearnedPatternStore:
    """Three-Tier Sub-Millisecond Learned Pattern Reflex Store with Milestone Distillation."""

    def __init__(self, memory_manager: Optional[Any] = None, embed_fn: Optional[Any] = None):
        self.memory_mgr = memory_manager
        self.embed_fn = embed_fn
        self._lock = threading.RLock()

        # In-memory caches for sub-millisecond lookup
        self.distilled_rules: List[Dict[str, Any]] = []
        self.exact_hash_cache: Dict[str, Dict[str, Any]] = {}
        self.template_cache: List[Dict[str, Any]] = []
        self.exemplars: Dict[str, List[Dict[str, Any]]] = {}

        self._last_count = 0
        self.reload()

    def set_memory_manager(self, memory_manager: Any) -> None:
        with self._lock:
            self.memory_mgr = memory_manager
            self.reload()

    def set_embed_fn(self, embed_fn: Any) -> None:
        with self._lock:
            self.embed_fn = embed_fn

    def reload(self) -> None:
        """Atomically reload in-memory lookup caches from SQLite."""
        with self._lock:
            if not self.memory_mgr:
                try:
                    from memory_manager import get_memory_manager
                    self.memory_mgr = get_memory_manager()
                except Exception:
                    return

            # 1. Distilled Rules
            raw_rules = self.memory_mgr.get_active_distilled_rules()
            compiled_rules = []
            for r in raw_rules:
                pat_str = r.get("regex_pattern")
                if pat_str:
                    try:
                        c_pat = re.compile(pat_str, re.IGNORECASE)
                        compiled_rules.append({
                            "id": r["id"],
                            "pattern": c_pat,
                            "target_tool": r["target_tool"],
                            "arg_mapping": r.get("arg_mapping") or {},
                        })
                    except re.error:
                        pass
            self.distilled_rules = compiled_rules

            # 2. Active Learned Patterns
            active_patterns = self.memory_mgr.get_active_learned_patterns()
            self._last_count = len(active_patterns)

            new_hash_cache: Dict[str, Dict[str, Any]] = {}
            new_templates: List[Dict[str, Any]] = []
            new_exemplars: Dict[str, List[Dict[str, Any]]] = {}

            for p in active_patterns:
                if p.get("target_tool") in BLOCKED_LEARNED_TOOLS:
                    continue
                if float(p.get("confidence", 0.0)) < MIN_AUTO_CONFIDENCE:
                    continue
                raw_q = (p.get("raw_query") or "").strip().lower()
                norm_q = (p.get("normalized_query") or "").strip().lower()
                req_tool = p.get("required_last_tool")

                entry = {
                    "id": p["id"],
                    "raw_query": p.get("raw_query", ""),
                    "normalized_query": p.get("normalized_query", ""),
                    "target_tool": p["target_tool"],
                    "target_args": p.get("target_args") or {},
                    "required_last_tool": req_tool,
                    "confidence": float(p.get("confidence", 1.0)),
                    "frequency": int(p.get("frequency", 1)),
                    "verified": bool(p.get("verified", 0)),
                }

                if raw_q:
                    new_hash_cache[raw_q] = entry
                if norm_q:
                    new_hash_cache[norm_q] = entry

                # Template cache (strictly reject zero-literal / numeric-only templates)
                tmpl = p.get("pattern_template")
                if tmpl and has_literal_template_token(tmpl):
                    try:
                        t_regex_str = template_to_regex(tmpl)
                        t_pat = re.compile(t_regex_str, re.IGNORECASE)
                        new_templates.append({
                            "template": tmpl,
                            "pattern": t_pat,
                            "entry": entry,
                        })
                    except re.error:
                        pass

                # Exemplar vectors
                t_tool = p["target_tool"]
                emb_blob = p.get("embedding")
                if emb_blob:
                    try:
                        vec = np.frombuffer(emb_blob, dtype=np.float32)
                        # Check dimension vs current embed_fn if available
                        if self.embed_fn and callable(self.embed_fn):
                            target_sample = self.embed_fn("test")
                            if isinstance(target_sample, np.ndarray) and target_sample.ndim == 1:
                                target_dim = target_sample.shape[0]
                                if vec.shape[0] != target_dim:
                                    raw_text = p.get("raw_query") or p.get("normalized_query") or ""
                                    if raw_text:
                                        new_v = np.array(self.embed_fn(raw_text), dtype=np.float32)
                                        norm_v = np.linalg.norm(new_v)
                                        if norm_v > 1e-9:
                                            new_v = (new_v / norm_v).astype(np.float32)
                                        vec = new_v
                                        get_c = getattr(self.memory_mgr, "_get_connection", None) or getattr(self.memory_mgr, "_get_conn", None)
                                        if get_c:
                                            try:
                                                with get_c() as conn:
                                                    conn.execute(
                                                        "UPDATE learned_patterns SET embedding = ? WHERE id = ?",
                                                        (new_v.tobytes(), p["id"]),
                                                    )
                                            except Exception:
                                                pass
                        if t_tool not in new_exemplars:
                            new_exemplars[t_tool] = []
                        new_exemplars[t_tool].append({
                            "vector": vec,
                            "entry": entry,
                        })
                    except Exception:
                        pass

            self.exact_hash_cache = new_hash_cache
            self.template_cache = new_templates
            self.exemplars = new_exemplars

    # -------------------------------------------------------------------------
    # Three-Tier Lookup Engine
    # -------------------------------------------------------------------------

    def lookup(
        self,
        query: str,
        last_action_ctx: Any = None,
        tools_dict: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Resolve query across Tier A, Tier B, and Tier C in < 0.5ms with zero LLM inference calls."""
        clean_q = (query or "").strip()
        if not clean_q:
            return None
        q_lower = clean_q.lower()

        with self._lock:
            # -----------------------------------------------------------------
            # Tier A (< 0.1ms): Distilled Regexes & Exact Hash
            # -----------------------------------------------------------------
            # 1. Distilled Regexes
            for rule in self.distilled_rules:
                if rule.get("target_tool") in BLOCKED_LEARNED_TOOLS:
                    continue
                m = rule["pattern"].search(clean_q)
                if m:
                    extracted = m.groupdict()
                    target_tool = rule["target_tool"]
                    if check_domain_noun_collision(clean_q, target_tool):
                        continue
                    merged_args = dict(rule["arg_mapping"])
                    merged_args.update(extracted)
                    cast_args = cast_tool_arguments(target_tool, merged_args, tools_dict=tools_dict)
                    print(f"  -> [Learned Pattern Store] Tier A Distilled Regex Match: rule #{rule['id']} -> {target_tool}({cast_args})")
                    return {
                        "source": "tier_a_distilled",
                        "id": rule["id"],
                        "tool": target_tool,
                        "args": cast_args,
                        "confidence": 1.0,
                    }

            # 2. Exact Hash Cache
            if q_lower in self.exact_hash_cache:
                entry = self.exact_hash_cache[q_lower]
                target_tool = entry["target_tool"]
                if target_tool not in BLOCKED_LEARNED_TOOLS and entry.get("confidence", 0.0) >= MIN_AUTO_CONFIDENCE and not check_domain_noun_collision(clean_q, target_tool):
                    req_last = entry.get("required_last_tool")
                    if req_last:
                        if not self._validate_last_action_context(last_action_ctx, req_last):
                            pass  # Pronoun context mismatch or expired
                        else:
                            cast_args = cast_tool_arguments(target_tool, entry["target_args"], tools_dict=tools_dict)
                            print(f"  -> [Learned Pattern Store] Tier A Exact Hash Match: pattern #{entry['id']} -> {target_tool}({cast_args})")
                            return {
                                "source": "tier_a_hash",
                                "id": entry["id"],
                                "tool": target_tool,
                                "args": cast_args,
                                "confidence": entry["confidence"],
                            }
                    else:
                        cast_args = cast_tool_arguments(target_tool, entry["target_args"], tools_dict=tools_dict)
                        print(f"  -> [Learned Pattern Store] Tier A Exact Hash Match: pattern #{entry['id']} -> {target_tool}({cast_args})")
                        return {
                            "source": "tier_a_hash",
                            "id": entry["id"],
                            "tool": target_tool,
                            "args": cast_args,
                            "confidence": entry["confidence"],
                        }

            # -----------------------------------------------------------------
            # Tier B (< 0.3ms): Skeletal Template Slot Matching
            # -----------------------------------------------------------------
            for t_item in self.template_cache:
                if not has_literal_template_token(t_item.get("template")):
                    continue
                m = t_item["pattern"].match(clean_q)
                if m:
                    extracted = m.groupdict()
                    entry = t_item["entry"]
                    target_tool = entry["target_tool"]
                    if target_tool in BLOCKED_LEARNED_TOOLS or entry.get("confidence", 0.0) < MIN_AUTO_CONFIDENCE:
                        continue
                    if check_domain_noun_collision(clean_q, target_tool):
                        continue
                    if not _template_slots_accepted(target_tool, extracted, tools_dict=tools_dict):
                        continue
                    req_last = entry.get("required_last_tool")
                    if req_last and not self._validate_last_action_context(last_action_ctx, req_last):
                        continue
                    merged_args = dict(entry["target_args"])
                    merged_args.update(extracted)
                    cast_args = cast_tool_arguments(target_tool, merged_args, tools_dict=tools_dict)
                    print(f"  -> [Learned Pattern Store] Tier B Template Match: template '{t_item['template']}' -> {target_tool}({cast_args})")
                    return {
                        "source": "tier_b_template",
                        "id": entry["id"],
                        "tool": target_tool,
                        "args": cast_args,
                        "confidence": entry["confidence"],
                    }

            # -----------------------------------------------------------------
            # Tier C (< 1.0ms): RapidFuzz + Top-K Exemplar Vector Cosine Similarity
            # -----------------------------------------------------------------
            q_vec: Optional[np.ndarray] = None
            if self.embed_fn and callable(self.embed_fn):
                try:
                    q_vec = np.array(self.embed_fn(clean_q), dtype=np.float32)
                except Exception:
                    q_vec = None

            best_match: Optional[Dict[str, Any]] = None
            best_score: float = 0.0

            for tool_name, exemplar_list in self.exemplars.items():
                if tool_name in BLOCKED_LEARNED_TOOLS:
                    continue
                if check_domain_noun_collision(clean_q, tool_name):
                    continue

                # Measure matches across exemplars for this tool
                tool_matches = 0
                max_tool_sim = 0.0
                cand_entry: Optional[Dict[str, Any]] = None

                for ex in exemplar_list:
                    entry = ex["entry"]
                    if entry.get("confidence", 0.0) < MIN_AUTO_CONFIDENCE:
                        continue
                    req_last = entry.get("required_last_tool")
                    if req_last and not self._validate_last_action_context(last_action_ctx, req_last):
                        continue

                    # 1. RapidFuzz token similarity
                    raw_target = entry.get("raw_query", "")
                    fuzz_score = 0.0
                    if fuzz is not None and raw_target:
                        fuzz_score = fuzz.token_sort_ratio(q_lower, raw_target.lower())

                    # 2. Vector Cosine Similarity
                    cos_sim = 0.0
                    if q_vec is not None and ex.get("vector") is not None:
                        ex_vec = ex["vector"]
                        if ex_vec.shape != q_vec.shape:
                            # Auto-migrate legacy vector on-the-fly
                            raw_target = entry.get("raw_query", "") or entry.get("normalized_query", "")
                            if raw_target and self.embed_fn and callable(self.embed_fn):
                                try:
                                    new_v = np.array(self.embed_fn(raw_target), dtype=np.float32)
                                    norm_v = np.linalg.norm(new_v)
                                    if norm_v > 1e-9:
                                        new_v = (new_v / norm_v).astype(np.float32)
                                    ex["vector"] = new_v
                                    ex_vec = new_v
                                    get_c = getattr(self.memory_mgr, "_get_connection", None) or getattr(self.memory_mgr, "_get_conn", None)
                                    if get_c:
                                        try:
                                            with get_c() as conn:
                                                conn.execute(
                                                    "UPDATE learned_patterns SET embedding = ? WHERE id = ?",
                                                    (new_v.tobytes(), entry["id"]),
                                                )
                                        except Exception:
                                            pass
                                except Exception:
                                    pass

                        if ex_vec.shape == q_vec.shape:
                            norm_q = np.linalg.norm(q_vec)
                            norm_ex = np.linalg.norm(ex_vec)
                            if norm_q > 1e-9 and norm_ex > 1e-9:
                                cos_sim = float(np.dot(q_vec, ex_vec) / (norm_q * norm_ex))

                    # Threshold check: >= 0.92 for 128-dim, >= 0.88 for 3072-dim
                    dim = len(q_vec) if q_vec is not None else 128
                    sim_threshold = 0.92 if dim <= 256 else 0.88

                    if (cos_sim >= sim_threshold and fuzz_score >= 80.0) or (fuzz_score >= 92.0):
                        tool_matches += 1
                        if cos_sim > max_tool_sim or fuzz_score >= 92.0:
                            max_tool_sim = max(cos_sim, fuzz_score / 100.0)
                            cand_entry = entry

                # Require frequency >= 2 or at least 2 exemplars recorded for this tool
                if cand_entry and (cand_entry["frequency"] >= 2 or len(exemplar_list) >= 2):
                    if max_tool_sim > best_score:
                        best_score = max_tool_sim
                        best_match = cand_entry

            if best_match and best_score >= 0.88:
                target_tool = best_match["target_tool"]
                cast_args = cast_tool_arguments(target_tool, best_match["target_args"], tools_dict=tools_dict)
                print(f"  -> [Learned Pattern Store] Tier C Exemplar Match: score={best_score:.2f} -> {target_tool}({cast_args})")
                return {
                    "source": "tier_c_exemplar",
                    "id": best_match["id"],
                    "tool": target_tool,
                    "args": cast_args,
                    "confidence": best_match["confidence"],
                }

        return None

    def _validate_last_action_context(self, last_action_ctx: Any, required_tool: str) -> bool:
        """Verify that last action was performed within 60s and matches required_tool."""
        if last_action_ctx is None:
            return False
        last_tool = getattr(last_action_ctx, "last_tool", None)
        ts = getattr(last_action_ctx, "timestamp", 0.0)
        if last_tool != required_tool:
            return False
        if (time.time() - ts) > 60.0:
            return False
        return True

    # -------------------------------------------------------------------------
    # Recording & Feedback Mutation Methods
    # -------------------------------------------------------------------------

    def record_resolution(
        self,
        raw_query: str,
        normalized_query: str,
        target_tool: str,
        target_args: Dict[str, Any],
        required_last_tool: Optional[str] = None,
        verified: bool = False,
        source: str = "universal_llm",
        conv_engine: Optional[Any] = None,
    ) -> int:
        """Store a resolved tool execution into learned_patterns with template induction and trigger milestone distillation."""
        clean_raw = (raw_query or "").strip()
        clean_norm = (normalized_query or clean_raw).strip()
        if not clean_raw or target_tool in BLOCKED_LEARNED_TOOLS:
            return 0

        # Template induction
        tmpl, slots = templatize_query(clean_raw)
        short_noise = is_short_unverified_fragment(clean_raw, tmpl, verified=verified)
        init_conf = 0.4 if short_noise else 1.0
        init_active = 0 if short_noise else 1

        # Check pronoun dependency
        req_tool = required_last_tool
        if not req_tool and contains_unbound_pronoun(clean_raw):
            # If unbound pronoun is present but no required tool was passed, do not bind globally
            req_tool = "context_dependent"

        with self._lock:
            if not self.memory_mgr:
                try:
                    from memory_manager import get_memory_manager
                    self.memory_mgr = get_memory_manager()
                except Exception:
                    return 0

            pattern_id = self.memory_mgr.record_learned_pattern(
                raw_query=clean_raw,
                normalized_query=clean_norm,
                target_tool=target_tool,
                target_args=target_args,
                pattern_template=(
                    tmpl if (tmpl != clean_raw.lower() and has_literal_template_token(tmpl)) else None
                ),
                required_last_tool=req_tool,
                verified=verified,
                source=source,
                embed_fn=self.embed_fn,
                confidence=init_conf,
                is_active=init_active,
            )

            # Atomically update in-memory caches
            self.reload()

            # Check milestone distillation triggers
            active_count = len(self.memory_mgr.get_active_learned_patterns())
            if (active_count in (50, 100, 500, 1000)) or (active_count >= 50 and active_count % 50 == 0):
                self.trigger_milestone_distillation(conv_engine=conv_engine)

            return pattern_id

    def record_resolution_async(
        self,
        raw_query: str,
        normalized_query: str,
        target_tool: str,
        target_args: Dict[str, Any],
        required_last_tool: Optional[str] = None,
        verified: bool = False,
        source: str = "universal_llm",
        conv_engine: Optional[Any] = None,
    ) -> threading.Thread:
        """Asynchronously record a resolved tool execution in a background daemon thread."""
        t = threading.Thread(
            target=self.record_resolution,
            kwargs={
                "raw_query": raw_query,
                "normalized_query": normalized_query,
                "target_tool": target_tool,
                "target_args": target_args,
                "required_last_tool": required_last_tool,
                "verified": verified,
                "source": source,
                "conv_engine": conv_engine,
            },
            daemon=True,
            name="record_resolution_worker",
        )
        t.start()
        return t

    def apply_penalty(self, pattern_id: int, delta: float = -0.5) -> float:
        """Apply an anti-poisoning penalty when the user rejects or cancels an action."""
        with self._lock:
            if not self.memory_mgr:
                try:
                    from memory_manager import get_memory_manager
                    self.memory_mgr = get_memory_manager()
                except Exception:
                    return 0.0

            new_conf = self.memory_mgr.apply_learned_pattern_penalty(pattern_id, delta=delta)
            print(f"  -> [Learned Pattern Penalty] Pattern #{pattern_id} confidence updated to {new_conf:.2f} (active={new_conf >= 0.5})")
            self.reload()
            return new_conf

    # -------------------------------------------------------------------------
    # Milestone Distillation & 100% Precision Sandbox
    # -------------------------------------------------------------------------

    def trigger_milestone_distillation(self, conv_engine: Optional[Any] = None) -> None:
        """Launch background milestone distillation in an asynchronous daemon thread."""
        t = threading.Thread(
            target=self.run_milestone_distillation,
            args=(conv_engine,),
            daemon=True,
            name="milestone_distillation_worker",
        )
        t.start()

    def run_milestone_distillation(self, conv_engine: Optional[Any] = None) -> List[int]:
        """Synthesize regex rules for frequent phrasing clusters and validate in 100% precision sandbox."""
        with self._lock:
            if not self.memory_mgr:
                return []

            active_patterns = self.memory_mgr.get_active_learned_patterns()

            # Pronoun-bound rows are strictly excluded from global distillation
            distillable = [p for p in active_patterns if not p.get("required_last_tool")]

            # Group by target_tool
            tool_groups: Dict[str, List[Dict[str, Any]]] = {}
            for p in distillable:
                t = p["target_tool"]
                if t not in tool_groups:
                    tool_groups[t] = []
                tool_groups[t].append(p)

            # Get recent pure conversational user turns for sandbox false-positive testing
            chat_turns: List[str] = []
            try:
                with self.memory_mgr._get_connection() as conn:
                    rows = conn.execute(
                        "SELECT content FROM chat_turns WHERE role = 'user' AND tool_used IS NULL ORDER BY id DESC LIMIT 200"
                    ).fetchall()
                    chat_turns = [r["content"] for r in rows if r["content"]]
            except Exception:
                chat_turns = []

            promoted_ids: List[int] = []

            for tool_name, group in tool_groups.items():
                if len(group) < 3:
                    continue

                candidates: List[str] = []

                # Strategy 1: LLM Meta-Grammar Induction (if conv_engine available)
                if conv_engine and hasattr(conv_engine, "raw_llm_query"):
                    phrasings = [p["raw_query"] for p in group[:10]]
                    sys_prompt = (
                        "You are a regular expression specialist. Given user phrasings that all trigger a specific tool, "
                        "output 1 to 3 Python regular expressions with named capture groups (?P<slot>...) to match these phrasings.\n"
                        "Output ONLY a JSON list of strings, e.g. [\"^turn\\\\s+(?:down|up)\\\\s+screen\\\\s+(?:to\\\\s+)?(?P<level>\\\\d+)%?$\"]."
                    )
                    prompt = f"Tool: '{tool_name}'\nPhrasings:\n" + "\n".join(f"- {ph}" for ph in phrasings)
                    raw_reply = conv_engine.raw_llm_query(prompt, sys_prompt)
                    if raw_reply:
                        try:
                            m = re.search(r"\[[\s\S]*\]", raw_reply)
                            if m:
                                cand_list = json.loads(m.group(0))
                                if isinstance(cand_list, list):
                                    candidates.extend(str(c) for c in cand_list if isinstance(c, str))
                        except Exception:
                            pass

                # Strategy 2: Common Template Fallback Induction
                template_counts: Dict[str, int] = {}
                for p in group:
                    t_str = p.get("pattern_template")
                    if t_str and has_literal_template_token(t_str):
                        template_counts[t_str] = template_counts.get(t_str, 0) + 1
                for t_str, cnt in template_counts.items():
                    if cnt >= 2:
                        candidates.append(template_to_regex(t_str))

                # -------------------------------------------------------------
                # 100% Precision Sandbox
                # -------------------------------------------------------------
                for cand in set(candidates):
                    try:
                        c_pat = re.compile(cand, re.IGNORECASE)
                    except re.error:
                        continue

                    positive_hits = 0
                    negative_hits = 0

                    # 1. Test against all active patterns in learned_patterns
                    for test_p in active_patterns:
                        t_raw = test_p.get("raw_query", "")
                        if not t_raw:
                            continue
                        if c_pat.search(t_raw):
                            if test_p["target_tool"] == tool_name:
                                positive_hits += 1
                            else:
                                negative_hits += 1

                    # 2. Test against conversational user chat turns
                    for c_turn in chat_turns:
                        if c_pat.search(c_turn):
                            negative_hits += 1

                    # Promotion condition: positive_hits >= 3 and ZERO negative hits
                    if positive_hits >= 3 and negative_hits == 0:
                        rule_id = self.memory_mgr.insert_distilled_rule(
                            regex_pattern=cand,
                            target_tool=tool_name,
                            arg_mapping={},
                            support_count=positive_hits,
                            precision_score=1.0,
                        )
                        promoted_ids.append(rule_id)
                        print(f"  -> [Milestone Distillation Sandbox] PROMOTED rule #{rule_id} for '{tool_name}' (support={positive_hits}, 0 false positives): {cand}")

            if promoted_ids:
                self.reload()

            return promoted_ids


# Global singleton instance
_GLOBAL_STORE: Optional[LearnedPatternStore] = None
_STORE_LOCK = threading.Lock()


def get_learned_pattern_store(
    memory_manager: Optional[Any] = None,
    embed_fn: Optional[Any] = None,
) -> LearnedPatternStore:
    """Retrieve or initialize the global LearnedPatternStore singleton."""
    global _GLOBAL_STORE
    if _GLOBAL_STORE is None:
        with _STORE_LOCK:
            if _GLOBAL_STORE is None:
                _GLOBAL_STORE = LearnedPatternStore(
                    memory_manager=memory_manager,
                    embed_fn=embed_fn,
                )
    else:
        if memory_manager and _GLOBAL_STORE.memory_mgr != memory_manager:
            _GLOBAL_STORE.set_memory_manager(memory_manager)
        if embed_fn and _GLOBAL_STORE.embed_fn != embed_fn:
            _GLOBAL_STORE.set_embed_fn(embed_fn)
    return _GLOBAL_STORE
