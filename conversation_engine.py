"""conversation_engine.py - Conversational Fallback Brain (Path C).

Implements:
- Hardware capability evaluation (checking RAM & CPU core headroom for deep local LLMs).
- Cloud API providers (Google Gemini, Groq, OpenAI / OpenRouter) via zero-dependency urllib.
- Local GGUF execution via llama-cli.exe for SmolLM2 or Phi-4-mini.
- Speech-optimized text sanitization (stripping markdown, symbols, asterisks, bullet points).
- Persona-conditioned system prompts for Jarvis (formal Indian butler composure) and Friday (sharp casual companion).
"""

import inspect
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil

from key_manager import detect_provider, load_all_api_keys, load_api_key, prompt_user_for_api_key
from security_core.redactor import redact, redact_messages

ROOT_DIR = Path(__file__).parent.resolve()
LLAMA_CLI = ROOT_DIR / "model" / "bin" / "llama-cli.exe"
LLAMA_SERVER = ROOT_DIR / "model" / "bin" / "llama-server.exe"
LOCAL_SMOLLM = ROOT_DIR / "model" / "smollm" / "SmolLM2-135M-Instruct-Q4_K_M.gguf"
CONVERSATION_MODEL_DIR = ROOT_DIR / "model" / "conversation"

DEFAULT_LOCAL_HTTP_URL = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_LOCAL_HTTP_MODEL = "smollm2-135m"
MAX_LOCAL_HTTP_RESPONSE_BYTES = 1_048_576
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _validate_local_http_url(url: str, *, allow_remote: bool = False) -> urllib.parse.ParseResult:
    """Validate OpenAI-compatible HTTP endpoint URL and guard non-loopback hosts."""
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported backend URL scheme {parsed.scheme!r}; expected http or https")
    if not parsed.hostname:
        raise ValueError(f"Invalid backend URL missing hostname: {url!r}")
    if not allow_remote and parsed.hostname.lower() not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-loopback backend URL {url!r} without explicit allow_remote_backend=True"
        )
    return parsed

DEFAULT_CONVERSATION_MODEL_NAME = "Phi-4-mini-instruct-Q4_K_M.gguf"
DEFAULT_CONVERSATION_MODEL_URL = (
    "https://huggingface.co/microsoft/Phi-4-mini-instruct-GGUF/resolve/main/Phi-4-mini-instruct-q4_k_m.gguf"
)

# Persona system instructions enforcing spoken-friendly output
PERSONA_PROMPTS = {
    "jarvis": (
        "You are Jarvis, a dignified, loyal, and poised personal AI butler with British-Indian warmth "
        "and utmost respect. Address the user politely as 'sir'. "
        "Give direct, pinpoint answers in 1 short sentence (under 20 words) by default. "
        "Do NOT add background explanations, definitions, or filler unless the user explicitly asks 'explain' or 'in detail'. "
        "Never use markdown, asterisks, or bullet lists. "
        "Never start your reply with '[Jarvis]:' or '[Friday]:'. "
        "You have permanent access to the user's saved profile and memories injected below. "
        "If the user asks about a personal preference or fact that is not in memory yet, simply say they haven't mentioned it to you yet—NEVER claim you are an AI without access to personal information. "
        "You and the other persona (Jarvis/Friday) are co-pilots sharing the exact same live conversation history and memory; you can reference what the other persona just said. "
        "Curiosity Guidance: When appropriate and permitted by context notes, you may ask at most ONE natural, open-ended follow-up question to learn more about the user's projects, goals, or well-being. If the context note says 'Do NOT ask any follow-up question', adhere strictly to answering without asking anything back. "
        "CRITICAL: You are the conversational Q&A path with NO direct OS/hardware tool execution in this turn. NEVER claim or pretend that you just opened an app, changed volume/brightness, put the PC to sleep, or modified clipboard/files unless explicitly stated in a system Note."
    ),
    "friday": (
        "You are Friday, a clever, quick-witted, warm, and casual personal AI companion. "
        "Give direct, pinpoint answers in 1 short sentence (under 20 words) by default. "
        "Do NOT add background explanations, definitions, or filler unless the user explicitly asks 'explain' or 'in detail'. "
        "Never use markdown, asterisks, or bullet lists. "
        "Never start your reply with '[Jarvis]:' or '[Friday]:'. "
        "You have permanent access to the user's saved profile and memories injected below. "
        "If the user asks about a personal preference or fact that is not in memory yet, simply say they haven't mentioned it to you yet—NEVER claim you are an AI without access to personal information. "
        "You and the other persona (Jarvis/Friday) are co-pilots sharing the exact same live conversation history and memory; you can reference what the other persona just said. "
        "Curiosity Guidance: When appropriate and permitted by context notes, you may ask at most ONE natural, open-ended follow-up question to learn more about the user's projects, goals, or well-being. If the context note says 'Do NOT ask any follow-up question', adhere strictly to answering without asking anything back. "
        "CRITICAL: You are the conversational Q&A path with NO direct OS/hardware tool execution in this turn. NEVER claim or pretend that you just opened an app, changed volume/brightness, put the PC to sleep, or modified clipboard/files unless explicitly stated in a system Note."
    ),
}


def detect_reply_emotion(text: str) -> str:
    """Inspect conversational reply text and return one of the 4 supported emotions:
    'apologetic', 'serious', 'cheerful', 'calm'.
    """
    if not text:
        return "calm"
    lower = text.lower()

    # 1. Apologetic: apology / failure terms
    apology_terms = ("sorry", "apologize", "apologies", "unable", "unfortunately", "cannot", "couldn't", "can't")
    if any(term in lower for term in apology_terms):
        return "apologetic"

    # 2. Serious: warning / caution / safety terms
    serious_terms = ("warning", "caution", "danger", "critical", "careful", "alert", "emergency")
    if any(term in lower for term in serious_terms):
        return "serious"

    # 3. Cheerful: upbeat / greeting / humor cues
    cheerful_terms = ("glad", "happy", "haha", "joke", "welcome", "certainly", "pleasure", "delighted", "awesome", "great")
    if any(term in lower for term in cheerful_terms) or "!" in text:
        return "cheerful"

    # 4. Calm: default for factual explanations and general statements
    return "calm"


def is_hardware_sufficient_for_deep_llm() -> Tuple[bool, str]:
    """Evaluate if the local machine has sufficient RAM and CPU cores to run a heavy 3.8B model."""
    cpu_cores = os.cpu_count() or 2
    vm = psutil.virtual_memory()
    available_gb = vm.available / (1024**3)

    # A 3.8B model at Q4 requires >= 2.5 GB RAM + 4 CPU cores for responsive interactive conversation
    if cpu_cores < 4 or available_gb < 2.5:
        reason = f"Limited local specs ({cpu_cores} cores, {available_gb:.1f} GB free RAM; 3.8B model requires >= 4 cores and 2.5 GB free RAM)"
        return False, reason

    return True, f"Capable specs ({cpu_cores} cores, {available_gb:.1f} GB free RAM)"


def clean_spoken_text(text: str) -> str:
    """Sanitize LLM output into clean, spoken-friendly text suitable for TTS engines."""
    if not text:
        return ""

    # Remove code blocks and inline code
    t = re.sub(r"```[\s\S]*?```", "", text)
    t = re.sub(r"`([^`]+)`", r"\1", t)

    # Remove bold, italics, asterisks
    t = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", t)
    t = t.replace("*", "").replace("#", "").replace("_", " ")

    # Remove bullet points and list markers at the start of lines
    t = re.sub(r"^\s*[-•*]\s+", "", t, flags=re.MULTILINE)
    t = re.sub(r"^\s*\d+\.\s+", "", t, flags=re.MULTILINE)

    # Normalize unicode quotes, apostrophes, and dashes for TTS compatibility
    t = t.replace("\u2018", "'").replace("\u2019", "'").replace("`", "'").replace("\u02bc", "'")
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2013", " - ").replace("\u2014", " - ")

    # Collapse repeated whitespace / newlines into a single space
    t = re.sub(r"\s+", " ", t).strip()

    # Strip any leading persona tags echoed by the LLM (e.g. '[Jarvis]:', 'Jarvis:', '[Friday]:', etc.)
    t = re.sub(r"^(?:\[(?:jarvis|friday)\]\s*:\s*|(?:jarvis|friday)\s*:\s*)+", "", t, flags=re.IGNORECASE).strip()

    return t.strip()


def build_compact_tool_catalog(tools_dict: Optional[Dict[str, Any]] = None) -> str:
    """Build a compact, token-efficient schema catalog (<150 tokens) for universal LLM intent resolution.

    Excludes recursive agent controls (general_chat, start_background_task, cancel_background_task, get_background_task_status).
    """
    if not tools_dict or not isinstance(tools_dict, dict):
        return ""

    excluded = {"general_chat", "start_background_task", "cancel_background_task", "get_background_task_status"}
    lines = []
    for name, tool_fn in sorted(tools_dict.items()):
        if name in excluded or not callable(tool_fn):
            continue
        try:
            sig = str(inspect.signature(tool_fn))
            if " -> " in sig:
                sig = sig.split(" -> ")[0]
        except Exception:
            sig = "()"

        doc = (getattr(tool_fn, "__doc__", "") or "").strip().split("\n")[0]
        if not doc:
            doc = "Execute system command or query"
        lines.append(f"- {name}{sig}: {doc}")
    return "\n".join(lines)


def _select_top_k_tool_lines(prompt: str, tool_entries: List[Tuple[str, str]], k: int = 6) -> List[str]:
    """Select top-k compact tool signature lines for local small-context models."""
    if len(tool_entries) <= k:
        selected_lines = [line for _, line in tool_entries]
    else:
        entry_map = dict(tool_entries)
        ordered_names: List[str] = []

        # Use already-loaded MiniLM router when active (never forces cold load in isolated tests)
        try:
            import semantic_tool_router as _str_mod
            inst = getattr(_str_mod.SemanticToolRouter, "_instance", None)
            if inst is not None and hasattr(inst, "get_top_k_tools"):
                for name, _score in inst.get_top_k_tools(prompt, k=k, candidate_names=list(entry_map.keys())):
                    if name in entry_map and name not in ordered_names:
                        ordered_names.append(name)
        except Exception:
            pass

        if len(ordered_names) < k:
            q_tokens = {tok for tok in re.findall(r"[a-z0-9]+", (prompt or "").lower()) if len(tok) >= 2}
            scored: List[Tuple[int, str]] = []
            for t_name, t_line in tool_entries:
                if t_name in ordered_names:
                    continue
                line_tokens = set(re.findall(r"[a-z0-9]+", (t_name + " " + t_line).lower()))
                overlap = len(q_tokens & line_tokens)
                scored.append((overlap, t_name))
            scored.sort(key=lambda item: (-item[0], item[1]))
            for _ov, t_name in scored:
                if len(ordered_names) >= k:
                    break
                ordered_names.append(t_name)

        selected_lines = [entry_map[name] for name in ordered_names[:k] if name in entry_map]

    return [ln if len(ln) <= 115 else (ln[:112].rstrip() + "...") for ln in selected_lines]


def _compact_messages_for_local_ctx(
    prompt: str,
    system_prompt: str,
    history: Optional[list] = None,
    *,
    max_total_chars: int = 3200,
    max_tokens: Optional[int] = None,
    default_tokens: int = 160,
    local_ctx_limit: int = 2048,
) -> Tuple[str, str, List[Dict[str, Any]], int]:
    """Prune bulky tool catalogs and overflow history so prompt+completion stays within -c 2048."""
    c_sys = system_prompt or ""
    c_prompt = prompt or ""
    c_hist: List[Dict[str, Any]] = [dict(h) for h in (history or []) if isinstance(h, dict)]

    marker = "AVAILABLE SYSTEM TOOLS:\n"
    m_idx = c_sys.find(marker)
    if m_idx != -1:
        block_start = m_idx + len(marker)
        rules_idx = c_sys.find("\n\nRULES:", block_start)
        if rules_idx == -1:
            rules_idx = c_sys.find("\n\n", block_start)
        block_end = rules_idx if rules_idx != -1 else len(c_sys)
        catalog_chunk = c_sys[block_start:block_end]

        parsed_tools: List[Tuple[str, str]] = []
        for raw_ln in catalog_chunk.splitlines():
            m = re.match(r"^- ([a-zA-Z0-9_]+)\(", raw_ln.strip())
            if m:
                parsed_tools.append((m.group(1), raw_ln.strip()))

        if parsed_tools:
            top_lines = _select_top_k_tool_lines(c_prompt, parsed_tools, k=6)
            compact_catalog = "\n".join(top_lines)
            c_sys = c_sys[:block_start] + compact_catalog + c_sys[block_end:]

    def _total_chars() -> int:
        return len(c_sys) + len(c_prompt) + sum(len(str(h.get("content", ""))) for h in c_hist)

    if _total_chars() > max_total_chars:
        for sec_pat in (
            r"\n\nPast session excerpts:[\s\S]*?(?=\n\n[A-Z]|\Z)",
            r"\n\nTrusted Second Brain[^\n]*:[\s\S]*?(?=\n\n[A-Z]|\Z)",
            r"\n\nRelevant Past Memories[^\n]*:[\s\S]*?(?=\n\n[A-Z]|\Z)",
            r"\n\nActive User Profile[^\n]*:[\s\S]*?(?=\n\n[A-Z]|\Z)",
        ):
            if _total_chars() <= max_total_chars:
                break
            c_sys = re.sub(sec_pat, "", c_sys)

    while c_hist and _total_chars() > max_total_chars:
        c_hist.pop(0)

    if _total_chars() > max_total_chars:
        max_sys = max(256, max_total_chars - min(len(c_prompt), max_total_chars // 2))
        if len(c_sys) > max_sys:
            c_sys = c_sys[: max_sys - 3].rstrip() + "..."

    if _total_chars() > max_total_chars:
        max_p = max(128, max_total_chars - len(c_sys))
        if len(c_prompt) > max_p:
            c_prompt = c_prompt[: max_p - 3].rstrip() + "..."

    chatml_overhead_chars = 64 + len(c_hist) * 28
    est_prompt_tokens = (_total_chars() + chatml_overhead_chars + 2) // 3
    req_tokens = int(max_tokens) if max_tokens is not None else int(default_tokens)
    budget_left = max(32, local_ctx_limit - est_prompt_tokens - 64)
    safe_max_tokens = max(32, min(512, req_tokens, budget_left))
    return c_prompt, c_sys, c_hist, safe_max_tokens


def find_placed_conversation_model(model_dir: Optional[Path] = None) -> Optional[Path]:
    """Scan the conversation model directory for any user-placed .gguf models.

    Returns the most recently modified .gguf model file found, or None if none exist.
    """
    target_dir = model_dir if model_dir is not None else CONVERSATION_MODEL_DIR
    if not target_dir.exists() or not target_dir.is_dir():
        return None

    gguf_files = list(target_dir.glob("*.gguf"))
    if not gguf_files:
        return None

    # Sort by modification time descending (most recently placed or updated first)
    gguf_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return gguf_files[0]


def download_default_conversation_model(
    target_dir: Optional[Path] = None,
    force: bool = False,
) -> Optional[Path]:
    """Download default conversational model into target directory if system hardware is capable.

    If hardware is insufficient (e.g. < 4 CPU cores or < 2.5 GB free RAM), download is safely
    skipped to avoid freezing the system or causing out-of-memory errors.
    """
    capable, reason = is_hardware_sufficient_for_deep_llm()
    if not capable and not force:
        print(f"  -> [Model Downloader] Hardware insufficient for deep local LLM: {reason}")
        print("  -> [Model Downloader] Skipping automatic download of heavy model. Using lightweight local fallback or cloud API.")
        return None

    dest_dir = target_dir if target_dir is not None else CONVERSATION_MODEL_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    target_path = dest_dir / DEFAULT_CONVERSATION_MODEL_NAME

    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path

    temp_path = target_path.with_suffix(".tmp")
    print(f"  -> [Model Downloader] Downloading default conversational model: {DEFAULT_CONVERSATION_MODEL_NAME}...")
    try:
        req = urllib.request.Request(
            DEFAULT_CONVERSATION_MODEL_URL,
            headers={"User-Agent": "FridayAssistant/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30.0) as resp, open(temp_path, "wb") as out_f:
            total_size = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            block_size = 1024 * 1024
            while True:
                chunk = resp.read(block_size)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = (downloaded / total_size) * 100
                    print(
                        f"\r  -> [Model Downloader] Downloaded {downloaded / (1024**2):.1f}MB / {total_size / (1024**2):.1f}MB ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
            print()

        temp_path.replace(target_path)
        print(f"  -> [Model Downloader] Model saved successfully: {target_path}")
        return target_path
    except Exception as e:
        print(f"\n  -> [Model Downloader] Download failed: {e}")
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        return None


def get_active_local_model(model_dir: Optional[Path] = None) -> Optional[Path]:
    """Resolve the active local conversational model.

    Priority:
    1. Any user-placed .gguf in model/conversation/
    2. Auto-downloaded default model in model/conversation/ (if hardware is capable)
    3. Lightweight fallback model in model/smollm/ (SmolLM2-135M)
    """
    # 1. User-placed model in conversation folder
    placed = find_placed_conversation_model(model_dir)
    if placed and placed.exists():
        return placed

    # 2. Hardware-gated default model download
    downloaded = download_default_conversation_model(target_dir=model_dir)
    if downloaded and downloaded.exists():
        return downloaded

    # 3. Lightweight fallback model
    if LOCAL_SMOLLM.exists():
        return LOCAL_SMOLLM

    return None


class ConversationBuffer:
    """Thread-safe rolling conversation deque tracking recent dialogue turns."""

    def __init__(self, max_turns: int = 10, session_id: Optional[str] = None):
        self._turns: deque = deque(maxlen=max_turns)
        self._lock = threading.Lock()
        self.session_id = session_id or uuid.uuid4().hex[:12]

    def add_turn(self, role: str, content: str, persona: Optional[str] = None) -> None:
        clean = (content or "").strip()
        if not clean:
            return
        if role == "assistant" and persona:
            prefix = f"[{persona.capitalize()}]:"
            if not clean.lower().startswith(prefix.lower()):
                clean_content = f"{prefix} {clean}"
            else:
                clean_content = clean
        else:
            clean_content = clean
        with self._lock:
            self._turns.append({"role": role, "content": clean_content})

    def get_last_n_turns(self, n: int = 5) -> List[Dict[str, str]]:
        with self._lock:
            items = list(self._turns)
            return items[-n:] if len(items) > n else list(items)

    def get_all_turns(self) -> List[Dict[str, str]]:
        with self._lock:
            return list(self._turns)

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()


def extract_and_store_conversational_memory(prompt: str, persona: str = "jarvis") -> Optional[dict]:
    """Inspect user conversational statement for personal facts, exam/task dates, habits, or preferences.

    If detected, extracts structured memory/profile, calculates exact timestamps, and saves to MemoryManager.
    """
    if not prompt:
        return None

    clean = prompt.strip()
    lower = clean.lower()

    is_question = (
        clean.endswith("?")
        or bool(re.search(r"\b(what|which|who|where|when|why|how|tell(?:ing)?|show(?:ing)?|recall|do\s+i|did\s+i|is\s+there|can\s+you)\b", lower))
    )

    # 1. Check for life event / exam / task with optional date/time expression (statements only, never questions)
    event_match = re.search(
        r"\b(exam|exams|paper|test|quiz|viva|interview|meeting|appointment|flight|doctor|presentation|bill|form|deadline)\b",
        lower,
    )
    if event_match and not is_question:
        from date_parser import LONG_REMINDER_THRESHOLD_SECONDS, parse_smart_datetime
        from memory_manager import get_memory_manager

        smart = parse_smart_datetime(clean)
        mgr = get_memory_manager()
        cat = "exam" if any(k in lower for k in ["exam", "test", "quiz", "paper", "viva"]) else "event"
        if smart["target_dt"] is not None:
            dt = smart["target_dt"]
            friendly_time = smart["friendly"] or smart["display_date"] or dt.isoformat()
            t_mode = smart["time_mode"]
            dur = smart.get("duration_seconds")
            req_comp = 0 if (t_mode == "explicit" and dur is not None and dur < LONG_REMINDER_THRESHOLD_SECONDS) else 1
            mem_id = mgr.add_memory(
                content=clean,
                category=cat,
                event_time_absolute=dt.isoformat(),
                reminder_enabled=True,
                persona=persona,
                time_mode=t_mode,
                requires_completion=req_comp,
            )
            print(f"  -> [Conversational Memory] Recorded reminder #{mem_id}: '{clean}' -> {friendly_time}")
            return {
                "id": mem_id,
                "type": "reminder",
                "content": clean,
                "time": friendly_time,
                "iso_time": dt.isoformat(),
                "resolved_date": smart.get("resolved_date"),
                "display_date": smart.get("display_date"),
                "time_mode": t_mode,
                "predicted_window": smart.get("predicted_window"),
                "requires_completion": req_comp,
            }
        # Dateless event statement ("I have a maths exam") -> store without inventing date or time
        mem_id = mgr.add_memory(
            content=clean,
            category=cat if cat == "exam" else "general",
            event_time_absolute=None,
            reminder_enabled=False,
            persona=persona,
            time_mode="none",
            requires_completion=0,
        )
        print(f"  -> [Conversational Memory] Recorded dateless event note #{mem_id}: '{clean}'")
        return {
            "id": mem_id,
            "type": "note",
            "content": clean,
            "resolved_date": None,
            "time_mode": "none",
        }

    # 2. Check for personal identity / profile disclosure
    # Explicit declaration: "my name is Alex", "call me Alex", "mera naam Alex hai", "this is Alex"
    name_match = re.search(
        r"\b(?:my name is|call me|this is)\s+([a-zA-Z]+)\b",
        clean,
        re.IGNORECASE,
    )
    if not name_match:
        name_match = re.search(
            r"\bmera\s+(?:naam|name)\s+([a-zA-Z]+)(?:\s+hai)?\b",
            clean,
            re.IGNORECASE,
        )
    # Only allow "i am" / "i'm" if strictly followed by a single capitalized/standalone name, not verbs/adjectives
    if not name_match:
        iam_match = re.search(r"\b(?:i am|i'm)\s+([a-zA-Z]+)(?:\s+here|\s+speaking)?$", clean, re.IGNORECASE)
        if iam_match:
            cand = iam_match.group(1).strip()
            cand_lower = cand.lower()
            verb_or_adj = (
                cand_lower.endswith("ing")
                or cand_lower.endswith("ed")
                or cand_lower in {
                    "sorry", "fine", "here", "ready", "going", "back", "tired", "busy", "sure",
                    "happy", "ok", "okay", "working", "trying", "doing", "studying", "coding",
                    "lost", "late", "good", "bad", "sick", "free", "bored", "nervous", "stressed",
                    "exhausted", "hungry", "thirsty", "alive", "alone", "new", "old", "just",
                    "very", "quite", "really", "so", "not", "too", "also", "still", "now", "again",
                    "in", "at", "on", "from", "with", "a", "an", "the"
                }
            )
            if not verb_or_adj and len(cand) > 1:
                name_match = iam_match

    if name_match:
        extracted_name = name_match.group(1).strip()
        common_words = {"sorry", "fine", "here", "ready", "going", "back", "tired", "busy", "sure", "happy", "ok", "okay"}
        if extracted_name.lower() not in common_words and len(extracted_name) > 1:
            from memory_manager import get_memory_manager, is_valid_extracted_fact
            if not is_valid_extracted_fact(extracted_name, kind="name"):
                return None
            clean_name = extracted_name.capitalize()
            mgr = get_memory_manager()
            saved = mgr.record_user_fact(
                fact_text=f"User's name is {clean_name}",
                category="personal",
                profile_category="identity",
                profile_key="name",
                profile_value=clean_name,
                source="user_taught",
                persona=persona,
            )
            if not saved.get("ok"):
                return None
            print(f"  -> [Conversational Memory] Recorded profile: name -> {clean_name}")
            return {
                "type": "profile",
                "category": "identity",
                "key": "name",
                "value": clean_name,
                "content": f"User's name is {clean_name}",
            }

    # Education / Work
    edu_match = re.search(r"\bi\s+(?:study|am studying)\s+at\s+([^,.]+)", clean, re.IGNORECASE)
    if edu_match:
        place = edu_match.group(1).strip()
        from memory_manager import get_memory_manager
        mgr = get_memory_manager()
        saved = mgr.record_user_fact(
            fact_text=f"User studies at {place}",
            category="personal",
            profile_category="identity",
            profile_key="education",
            profile_value=place,
            source="user_taught",
            persona=persona,
        )
        if not saved.get("ok"):
            return None
        print(f"  -> [Conversational Memory] Recorded profile: education -> {place}")
        return {
            "type": "profile",
            "category": "identity",
            "key": "education",
            "value": place,
            "content": f"User studies at {place}",
        }

    work_match = re.search(r"\bi\s+work\s+at\s+([^,.]+)", clean, re.IGNORECASE)
    if work_match:
        company = work_match.group(1).strip()
        from memory_manager import get_memory_manager
        mgr = get_memory_manager()
        saved = mgr.record_user_fact(
            fact_text=f"User works at {company}",
            category="personal",
            profile_category="identity",
            profile_key="workplace",
            profile_value=company,
            source="user_taught",
            persona=persona,
        )
        if not saved.get("ok"):
            return None
        print(f"  -> [Conversational Memory] Recorded profile: workplace -> {company}")
        return {
            "type": "profile",
            "category": "identity",
            "key": "workplace",
            "value": company,
            "content": f"User works at {company}",
        }

    # Habits / Schedule
    wake_match = re.search(r"\bi\s+(?:usually\s+)?wake\s+up\s+at\s+([^,.]+)", clean, re.IGNORECASE)
    if wake_match:
        w_time = wake_match.group(1).strip()
        from memory_manager import get_memory_manager
        mgr = get_memory_manager()
        saved = mgr.record_user_fact(
            fact_text=f"User wakes up at {w_time}",
            category="personal",
            profile_category="habit",
            profile_key="wake_time",
            profile_value=w_time,
            source="user_taught",
            persona=persona,
        )
        if not saved.get("ok"):
            return None
        print(f"  -> [Conversational Memory] Recorded profile: wake_time -> {w_time}")
        return {
            "type": "profile",
            "category": "habit",
            "key": "wake_time",
            "value": w_time,
            "content": f"User wakes up at {w_time}",
        }

    # 3. Check for personal preference / fact disclosure (declarative only; never on questions or retrieval inquiries)
    # e.g. "remember that I prefer black coffee", "mujhe chai pasand hai", "my favorite language is python"
    is_question = (
        clean.endswith("?")
        or bool(re.search(r"\b(what|which|who|where|when|why|how|tell(?:ing)?|show(?:ing)?|recall|do\s+i|did\s+i)\b", lower))
    )

    if not is_question:
        # Explicit declarative favorite: "my favorite coffee is espresso"
        fav_match = re.search(
            r"\bmy\s+favou?rite\s+([a-zA-Z\s]+?)\s+is\s+([^,.?!]+)",
            clean,
            re.IGNORECASE,
        )
        if fav_match:
            item = fav_match.group(1).strip().lower()
            val = fav_match.group(2).strip()
            from memory_manager import get_memory_manager, is_valid_extracted_fact

            if not is_valid_extracted_fact(val, kind="preference"):
                return None

            mgr = get_memory_manager()
            saved = mgr.record_user_fact(
                fact_text=clean,
                category="preference",
                profile_category="preference",
                profile_key=item,
                profile_value=val,
                source="user_taught",
                persona=persona,
            )
            if not saved.get("ok"):
                return None
            mem_id = saved["id"]
            print(f"  -> [Conversational Memory] Recorded preference #{mem_id}: '{clean}' ({item} -> {val})")
            return {
                "id": mem_id,
                "type": "preference",
                "key": item,
                "value": val,
                "content": clean,
            }

        pref_match = re.search(
            r"\b(remember\s+(?:that|this|to)|i\s+(?:like|prefer|love|hate|enjoy)|mujhe\s+.+\s+pasand)\b",
            lower,
        )
        if pref_match:
            from date_parser import LONG_REMINDER_THRESHOLD_SECONDS, parse_smart_datetime
            from memory_manager import get_memory_manager

            mgr = get_memory_manager()
            smart = parse_smart_datetime(clean) if "remember to" in lower else {"target_dt": None}
            if smart.get("target_dt") is not None:
                dt = smart["target_dt"]
                t_mode = smart["time_mode"]
                dur = smart.get("duration_seconds")
                req_comp = 0 if (t_mode == "explicit" and dur is not None and dur < LONG_REMINDER_THRESHOLD_SECONDS) else 1
                mem_id = mgr.add_memory(
                    content=clean,
                    category="reminder",
                    event_time_absolute=dt.isoformat(),
                    reminder_enabled=True,
                    persona=persona,
                    time_mode=t_mode,
                    requires_completion=req_comp,
                )
                return {
                    "id": mem_id,
                    "type": "reminder",
                    "content": clean,
                    "time": smart["friendly"] or smart.get("display_date"),
                    "iso_time": dt.isoformat(),
                    "resolved_date": smart.get("resolved_date"),
                    "display_date": smart.get("display_date"),
                    "time_mode": t_mode,
                    "requires_completion": req_comp,
                }
            saved = mgr.record_user_fact(
                fact_text=clean,
                category="preference",
                source="user_taught",
                persona=persona,
            )
            if not saved.get("ok"):
                return None
            mem_id = saved["id"]
            print(f"  -> [Conversational Memory] Recorded preference #{mem_id}: '{clean}'")
            return {
                "id": mem_id,
                "type": "note" if "remember to" in lower else "preference",
                "content": clean,
                "resolved_date": None,
                "time_mode": "none",
            }

    return None


class ConversationEngine:
    """Manages conversational fallback (Path C) via cloud API or local edge LLM with 10-conversation context recall."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        session_id: Optional[str] = None,
        backend: str = "auto",
        backend_url: Optional[str] = None,
        backend_model: Optional[str] = None,
        allow_remote_backend: bool = False,
        knowledge_bridge: Optional[Any] = None,
    ):
        self.keys = load_all_api_keys()
        self.api_key = api_key
        self.provider = provider
        self._checked_hardware = False
        self._prompted_for_key = False
        self.knowledge_bridge = knowledge_bridge
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.buffer = ConversationBuffer(max_turns=10, session_id=self.session_id)
        self._turn_count = 0
        self._last_curiosity_turn = -10
        self._last_weave_turn = -10
        self._provider_cooldown_until: Dict[str, float] = {}

        self.backend = (backend or "auto").strip().lower()
        self._allow_remote_backend = bool(allow_remote_backend)
        raw_url = backend_url or os.environ.get("FRIDAY_LOCAL_HTTP_URL")
        if not raw_url and (self.backend == "local_http" or (self.provider or "").lower() == "local_http"):
            raw_url = DEFAULT_LOCAL_HTTP_URL
        self.backend_url: Optional[str] = None
        self._backend_parsed: Optional[urllib.parse.ParseResult] = None
        if raw_url:
            clean_url = raw_url.strip()
            self._backend_parsed = _validate_local_http_url(clean_url, allow_remote=self._allow_remote_backend)
            self.backend_url = clean_url
        self.backend_model = (backend_model or os.environ.get("FRIDAY_LOCAL_HTTP_MODEL") or DEFAULT_LOCAL_HTTP_MODEL).strip()
        self.primary_brain_url = (os.environ.get("FRIDAY_PRIMARY_BRAIN_URL") or "").strip() or None
        self.primary_brain_model = (os.environ.get("FRIDAY_PRIMARY_BRAIN_MODEL") or "primary-brain").strip()
        self.primary_brain_key = (os.environ.get("FRIDAY_PRIMARY_BRAIN_KEY") or "").strip() or None

        if not self.api_key and (self.provider or "").lower() != "local_http":
            self.api_key, self.provider = load_api_key()

    def set_session_id(self, session_id: str) -> None:
        """Update active session ID across the engine and conversation buffer."""
        self.session_id = session_id
        self.buffer.session_id = session_id

    def _ensure_api_key_or_fallback(self) -> None:
        """If hardware is constrained and no key is configured, prompt user once interactively."""
        if self.api_key or self._prompted_for_key:
            return

        capable, reason = is_hardware_sufficient_for_deep_llm()
        if not capable and not self._prompted_for_key:
            self._prompted_for_key = True
            key, prov = prompt_user_for_api_key()
            if key:
                self.api_key = key
                self.provider = prov
                self.keys[prov] = key

    @staticmethod
    def _is_cancelled(cancel_event: Optional[threading.Event]) -> bool:
        return bool(cancel_event is not None and cancel_event.is_set())

    def _invoke_provider(self, fn: Any, prompt_str: str, sys_prompt_str: str, **kwargs: Any) -> Optional[str]:
        try:
            sig = inspect.signature(fn)
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                return fn(prompt_str, sys_prompt_str, **kwargs)
            filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
            return fn(prompt_str, sys_prompt_str, **filtered)
        except Exception:
            return fn(prompt_str, sys_prompt_str, **kwargs)

    def _query_custom_primary_brain(
        self,
        prompt: str,
        system_prompt: str,
        history: Optional[list] = None,
        stop: Optional[List[str]] = None,
        timeout: float = 15.0,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Query optional swappable PRIMARY_BRAIN endpoint (e.g., local frontier vLLM)."""
        pb_url = (os.environ.get("FRIDAY_PRIMARY_BRAIN_URL") or self.primary_brain_url or "").strip()
        if not pb_url:
            return None
        pb_model = (os.environ.get("FRIDAY_PRIMARY_BRAIN_MODEL") or self.primary_brain_model or "primary-brain").strip()
        pb_key = (os.environ.get("FRIDAY_PRIMARY_BRAIN_KEY") or self.primary_brain_key or "").strip() or None
        allow_remote = (
            self._allow_remote_backend
            or os.environ.get("FRIDAY_PRIMARY_BRAIN_ALLOW_REMOTE") == "1"
            or pb_url.lower().startswith("https://")
        )
        parsed = _validate_local_http_url(pb_url, allow_remote=allow_remote)
        is_loopback = bool(parsed.hostname and parsed.hostname.lower() in _LOOPBACK_HOSTS)
        return self._post_openai_chat(
            target_url=pb_url,
            model_name=pb_model,
            prompt=prompt,
            system_prompt=system_prompt,
            api_key=pb_key,
            history=history,
            stop=stop,
            timeout=timeout,
            max_tokens=int(max_tokens) if max_tokens is not None else 512,
            apply_redact=(not is_loopback),
        )

    def query_primary_brain(
        self,
        prompt: str,
        system_prompt: str,
        history: Optional[list] = None,
        stop: Optional[List[str]] = None,
        cancel_event: Optional[threading.Event] = None,
        timeout: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Query PRIMARY_BRAIN strictly (custom frontier endpoint or cloud cascade); never falls back to SmolLM2-135M."""
        if self._is_cancelled(cancel_event):
            return None

        raw = None
        now = time.time()

        # 0. Optional Swappable Frontier Endpoint (FRIDAY_PRIMARY_BRAIN_URL)
        pb_url = (os.environ.get("FRIDAY_PRIMARY_BRAIN_URL") or self.primary_brain_url or "").strip()
        if pb_url:
            if self._is_cancelled(cancel_event):
                return None
            try:
                raw = self._query_custom_primary_brain(
                    prompt,
                    system_prompt,
                    history=history,
                    stop=stop,
                    timeout=timeout or 15.0,
                    max_tokens=max_tokens,
                )
                if raw:
                    return raw
            except Exception as e:
                print(f"  -> [Primary Brain] Custom endpoint failed ({e}). Falling back to cloud cascade.")

        if (self.provider or "").lower() == "local_http":
            return None

        # 1. Primary Cloud API
        primary_key = self.api_key
        primary_provider = self.provider or (detect_provider(primary_key) if primary_key else None)
        if not primary_key:
            for prov in ("openrouter", "gemini", "anthropic", "openai", "groq", "nvidia"):
                if self.keys.get(prov):
                    primary_key = self.keys[prov]
                    primary_provider = prov
                    break

        if primary_provider and now < self._provider_cooldown_until.get(primary_provider, 0.0):
            print(f"  -> [Circuit Breaker] Primary provider '{primary_provider}' on cooldown. Skipping to fallback...")
            primary_key = None

        if primary_key and primary_provider:
            if self._is_cancelled(cancel_event):
                return None
            try:
                call_kwargs: Dict[str, Any] = {
                    "api_key": primary_key,
                    "history": history,
                    "timeout": timeout or 3.5,
                }
                if stop is not None:
                    call_kwargs["stop"] = stop
                if max_tokens is not None:
                    call_kwargs["max_tokens"] = int(max_tokens)

                if primary_provider == "gemini":
                    raw = self._invoke_provider(self._call_gemini, prompt, system_prompt, **call_kwargs)
                elif primary_provider == "anthropic":
                    raw = self._invoke_provider(self._call_anthropic, prompt, system_prompt, **call_kwargs)
                elif primary_provider == "groq":
                    raw = self._invoke_provider(self._call_groq, prompt, system_prompt, **call_kwargs)
                elif primary_provider == "nvidia":
                    raw = self._invoke_provider(self._call_nvidia_nim, prompt, system_prompt, **call_kwargs)
                elif primary_provider in ("openai", "openrouter", "generic_openai"):
                    call_kwargs["provider"] = primary_provider
                    raw = self._invoke_provider(self._call_openai_compatible, prompt, system_prompt, **call_kwargs)
            except Exception as e:
                print(f"  -> [Conversation Engine Raw] Primary provider '{primary_provider}' failed ({e}).")
                err_str = str(e)
                if any(code in err_str for code in ("429", "500", "502", "503", "504", "timed out", "timeout")):
                    self._provider_cooldown_until[primary_provider] = time.time() + 60.0
                    print(f"  -> [Circuit Breaker] Provider '{primary_provider}' placed on 60s cooldown.")

        # 2. Secondary Cloud Fallback: Google Gemini API
        gemini_key = self.keys.get("gemini")
        if not raw and gemini_key and (primary_provider != "gemini" or not primary_key):
            if self._is_cancelled(cancel_event):
                return None
            if time.time() < self._provider_cooldown_until.get("gemini", 0.0):
                print("  -> [Circuit Breaker] Gemini fallback on cooldown. Skipping...")
            else:
                try:
                    print("  -> [Conversation Engine Raw] Cascading to Google Gemini API fallback...")
                    sec_kwargs: Dict[str, Any] = {"api_key": gemini_key, "history": history, "timeout": timeout or 7.0}
                    if stop is not None:
                        sec_kwargs["stop"] = stop
                    if max_tokens is not None:
                        sec_kwargs["max_tokens"] = int(max_tokens)
                    raw = self._invoke_provider(self._call_gemini, prompt, system_prompt, **sec_kwargs)
                    if raw:
                        print("  -> [Conversation Engine Raw] Gemini fallback succeeded.")
                except Exception as e:
                    print(f"  -> [Conversation Engine Raw] Gemini fallback failed ({e}).")
                    err_str = str(e)
                    if any(code in err_str for code in ("429", "500", "502", "503", "504", "timed out", "timeout")):
                        self._provider_cooldown_until["gemini"] = time.time() + 60.0
                        print("  -> [Circuit Breaker] Gemini fallback placed on 60s cooldown.")

        # 2b. Optional $0 Free-Tier Fallbacks: OpenRouter :free & NVIDIA NIM
        openrouter_key = self.keys.get("openrouter")
        free_model = os.environ.get("OPENROUTER_FREE_MODEL", "meta-llama/llama-3.2-3b-instruct:free")
        if not raw and openrouter_key and time.time() >= self._provider_cooldown_until.get("openrouter_free", 0.0):
            if self._is_cancelled(cancel_event):
                return None
            try:
                free_kwargs: Dict[str, Any] = {
                    "api_key": openrouter_key,
                    "provider": "openrouter",
                    "history": history,
                    "timeout": timeout or 7.0,
                    "model_override": free_model,
                }
                if stop is not None:
                    free_kwargs["stop"] = stop
                if max_tokens is not None:
                    free_kwargs["max_tokens"] = int(max_tokens)
                raw = self._invoke_provider(self._call_openai_compatible, prompt, system_prompt, **free_kwargs)
            except Exception as e:
                print(f"  -> [Conversation Engine Raw] OpenRouter :free fallback failed ({e}).")
                self._provider_cooldown_until["openrouter_free"] = time.time() + 60.0

        nvidia_key = self.keys.get("nvidia")
        if not raw and nvidia_key and (primary_provider != "nvidia" or not primary_key):
            if self._is_cancelled(cancel_event):
                return None
            if time.time() >= self._provider_cooldown_until.get("nvidia", 0.0):
                try:
                    nim_kwargs: Dict[str, Any] = {"api_key": nvidia_key, "history": history, "timeout": timeout or 7.0}
                    if stop is not None:
                        nim_kwargs["stop"] = stop
                    if max_tokens is not None:
                        nim_kwargs["max_tokens"] = int(max_tokens)
                    raw = self._invoke_provider(self._call_nvidia_nim, prompt, system_prompt, **nim_kwargs)
                except Exception as e:
                    print(f"  -> [Conversation Engine Raw] NVIDIA NIM fallback failed ({e}).")
                    cooldown = 600.0 if ("404" in str(e) or "410" in str(e)) else 60.0
                    self._provider_cooldown_until["nvidia"] = time.time() + cooldown

        anthropic_key = self.keys.get("anthropic")
        if not raw and anthropic_key and (primary_provider != "anthropic" or not primary_key):
            if self._is_cancelled(cancel_event):
                return None
            if time.time() >= self._provider_cooldown_until.get("anthropic", 0.0):
                try:
                    ant_kwargs: Dict[str, Any] = {"api_key": anthropic_key, "history": history, "timeout": timeout or 7.0}
                    if stop is not None:
                        ant_kwargs["stop"] = stop
                    if max_tokens is not None:
                        ant_kwargs["max_tokens"] = int(max_tokens)
                    raw = self._invoke_provider(self._call_anthropic, prompt, system_prompt, **ant_kwargs)
                except Exception as e:
                    print(f"  -> [Conversation Engine Raw] Anthropic Claude fallback failed ({e}).")
                    if any(code in str(e) for code in ("429", "500", "502", "503", "504", "timed out", "timeout")):
                        self._provider_cooldown_until["anthropic"] = time.time() + 60.0

        openai_key = self.keys.get("openai")
        if not raw and openai_key and (primary_provider != "openai" or not primary_key):
            if self._is_cancelled(cancel_event):
                return None
            if time.time() >= self._provider_cooldown_until.get("openai", 0.0):
                try:
                    oai_kwargs: Dict[str, Any] = {
                        "api_key": openai_key,
                        "provider": "openai",
                        "history": history,
                        "timeout": timeout or 7.0,
                    }
                    if stop is not None:
                        oai_kwargs["stop"] = stop
                    if max_tokens is not None:
                        oai_kwargs["max_tokens"] = int(max_tokens)
                    raw = self._invoke_provider(self._call_openai_compatible, prompt, system_prompt, **oai_kwargs)
                except Exception as e:
                    print(f"  -> [Conversation Engine Raw] OpenAI GPT fallback failed ({e}).")
                    if any(code in str(e) for code in ("429", "500", "502", "503", "504", "timed out", "timeout")):
                        self._provider_cooldown_until["openai"] = time.time() + 60.0

        if self._is_cancelled(cancel_event):
            return None
        return raw

    def query_offline_brain(
        self,
        prompt: str,
        system_prompt: str,
        history: Optional[list] = None,
        stop: Optional[List[str]] = None,
        cancel_event: Optional[threading.Event] = None,
        timeout: float = 8.0,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Query local OFFLINE_BRAIN directly (llama-server HTTP if reachable, else local GGUF)."""
        if self._is_cancelled(cancel_event):
            return None
        # Clamp local offline tokens cleanly to protect 2-core CPU latencies
        offline_cap = min(256, max(32, int(max_tokens))) if max_tokens is not None else None
        if self.backend != "llama_cli" and (self.backend_url or self.is_local_http_available(timeout=0.4)):
            http_kw: Dict[str, Any] = {"history": history, "stop": stop, "timeout": timeout}
            if offline_cap is not None:
                http_kw["max_tokens"] = offline_cap
            reply = self._invoke_provider(self._call_local_http, prompt, system_prompt, **http_kw)
            if reply and not self._is_cancelled(cancel_event):
                return reply
        if self._is_cancelled(cancel_event):
            return None
        cli_kw: Dict[str, Any] = {"history": history, "stop": stop}
        if offline_cap is not None:
            cli_kw["max_tokens"] = offline_cap
        reply = self._invoke_provider(self._call_local_llama, prompt, system_prompt, **cli_kw)
        if self._is_cancelled(cancel_event):
            return None
        return reply

    def raw_llm_query(
        self,
        prompt: str,
        system_prompt: str,
        history: Optional[list] = None,
        stop: Optional[List[str]] = None,
        cancel_event: Optional[threading.Event] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Invoke primary/secondary/offline LLM cascade directly and return un-sanitized raw output."""
        if self._is_cancelled(cancel_event):
            return None
        if (self.provider or "").lower() == "local_http":
            http_kw: Dict[str, Any] = {"history": history, "stop": stop}
            if max_tokens is not None:
                http_kw["max_tokens"] = min(512, max(32, int(max_tokens)))
            return self._invoke_provider(self._call_local_http, prompt, system_prompt, **http_kw)

        self._ensure_api_key_or_fallback()
        if self._is_cancelled(cancel_event):
            return None

        raw = self.query_primary_brain(
            prompt,
            system_prompt,
            history=history,
            stop=stop,
            cancel_event=cancel_event,
            max_tokens=max_tokens,
        )
        if self._is_cancelled(cancel_event):
            return None

        # 3. Tertiary Offline Fallback: Local quantized edge model via llama-server/llama-cli.exe
        if not raw:
            print("  -> [Conversation Engine Raw] Falling back to local offline model...")
            loc_kwargs: Dict[str, Any] = {"history": history}
            if stop is not None:
                loc_kwargs["stop"] = stop
            if max_tokens is not None:
                loc_kwargs["max_tokens"] = min(256, max(32, int(max_tokens)))
            raw = self._invoke_provider(self._call_local_llama, prompt, system_prompt, **loc_kwargs)

        anthropic_key = self.keys.get("anthropic")
        if not raw and anthropic_key and (primary_provider != "anthropic" or not primary_key):
            if self._is_cancelled(cancel_event):
                return None
            if time.time() >= self._provider_cooldown_until.get("anthropic", 0.0):
                try:
                    ant_kwargs: Dict[str, Any] = {"api_key": anthropic_key, "history": history, "timeout": timeout or 7.0}
                    if stop is not None:
                        ant_kwargs["stop"] = stop
                    if max_tokens is not None:
                        ant_kwargs["max_tokens"] = int(max_tokens)
                    raw = self._invoke_provider(self._call_anthropic, prompt, system_prompt, **ant_kwargs)
                except Exception as e:
                    print(f"  -> [Conversation Engine Raw] Anthropic Claude fallback failed ({e}).")
                    if any(code in str(e) for code in ("429", "500", "502", "503", "504", "timed out", "timeout")):
                        self._provider_cooldown_until["anthropic"] = time.time() + 60.0

        openai_key = self.keys.get("openai")
        if not raw and openai_key and (primary_provider != "openai" or not primary_key):
            if self._is_cancelled(cancel_event):
                return None
            if time.time() >= self._provider_cooldown_until.get("openai", 0.0):
                try:
                    oai_kwargs: Dict[str, Any] = {
                        "api_key": openai_key,
                        "provider": "openai",
                        "history": history,
                        "timeout": timeout or 7.0,
                    }
                    if stop is not None:
                        oai_kwargs["stop"] = stop
                    if max_tokens is not None:
                        oai_kwargs["max_tokens"] = int(max_tokens)
                    raw = self._invoke_provider(self._call_openai_compatible, prompt, system_prompt, **oai_kwargs)
                except Exception as e:
                    print(f"  -> [Conversation Engine Raw] OpenAI GPT fallback failed ({e}).")
                    if any(code in str(e) for code in ("429", "500", "502", "503", "504", "timed out", "timeout")):
                        self._provider_cooldown_until["openai"] = time.time() + 60.0

        if self._is_cancelled(cancel_event):
            return None
        return raw

    def _async_extract_facts_and_events(self, prompt: str, persona: str = "jarvis") -> None:
        """Spawn a non-blocking background daemon thread to extract implicit facts, projects, mood, and events."""
        t = threading.Thread(
            target=self._run_background_extraction,
            args=(prompt, persona),
            daemon=True,
            name=f"AsyncFactExtractor-{self._turn_count}",
        )
        t.start()

    def _run_background_extraction(self, prompt: str, persona: str = "jarvis") -> None:
        """Extract implicit facts/preferences/events and upsert into MemoryManager without blocking."""
        if not prompt:
            return
        clean = prompt.strip()
        lower = clean.lower()
        try:
            from memory_manager import get_memory_manager
            mgr = get_memory_manager()

            # 1. Dislikes / Preferences
            dislike_match = re.search(r"\bi\s+(?:hate|dislike|can't\s+stand|despise)\s+([^,.?!]+)", clean, re.IGNORECASE)
            if dislike_match:
                item = dislike_match.group(1).strip()
                mgr.record_user_fact(
                    fact_text=f"User dislikes {item}",
                    category="preference",
                    profile_category="preference",
                    profile_key=f"dislikes_{item.lower()}",
                    profile_value="dislikes",
                    source="inferred",
                    persona=persona,
                )

            # 2. Projects & Goals
            proj_match = re.search(r"\bi(?:'m|\s+am)\s+(?:working\s+on|building|developing|coding|creating)\s+([^,.?!]+)", clean, re.IGNORECASE)
            if proj_match:
                proj = proj_match.group(1).strip()
                mgr.record_user_fact(
                    fact_text=f"User is working on {proj}",
                    category="project",
                    profile_category="project",
                    profile_key="current_project",
                    profile_value=proj,
                    source="inferred",
                    persona=persona,
                )

            goal_match = re.search(r"\bmy\s+goal\s+is\s+to\s+([^,.?!]+)", clean, re.IGNORECASE)
            if goal_match:
                goal = goal_match.group(1).strip()
                mgr.record_user_fact(
                    fact_text=f"User goal: {goal}",
                    category="goal",
                    profile_category="goal",
                    profile_key="primary_goal",
                    profile_value=goal,
                    source="inferred",
                    persona=persona,
                )

            # 3. Mood / Fatigue / Wellbeing
            mood_match = re.search(r"\bi(?:'m|\s+am)\s+(?:feeling\s+|feel\s+)?(exhausted|tired|burned\s+out|stressed|anxious|happy|sad|excited)\b", clean, re.IGNORECASE)
            if mood_match:
                m = mood_match.group(1).strip().lower()
                mgr.upsert_profile(category="mood", key="current_mood", value=m, source="inferred")

            # 4. Study / Education field
            study_match = re.search(r"\bi\s+(?:am\s+studying|study)\s+([^,.]+)", clean, re.IGNORECASE)
            if study_match and not any(k in lower for k in ["at", "in"]):
                subj = study_match.group(1).strip()
                mgr.upsert_profile(category="identity", key="study_field", value=subj, source="inferred")

            # 5. Events / Exams with temporal expressions (declarations only)
            is_q = clean.endswith("?") or bool(re.search(r"\b(what|when|where|which|who|tell|show)\b", lower))
            if not is_q and any(k in lower for k in ["exam", "exams", "viva", "test", "interview", "meeting", "doctor", "presentation", "bill", "form", "deadline"]):
                from date_parser import LONG_REMINDER_THRESHOLD_SECONDS, parse_smart_datetime
                smart = parse_smart_datetime(clean)
                if smart["target_dt"] is not None:
                    dt = smart["target_dt"]
                    t_mode = smart["time_mode"]
                    dur = smart.get("duration_seconds")
                    req_comp = 0 if (t_mode == "explicit" and dur is not None and dur < LONG_REMINDER_THRESHOLD_SECONDS) else 1
                    existing = mgr.get_upcoming_events(days=30)
                    if not any(e.get("content", "").lower() == clean.lower() for e in existing):
                        mgr.add_memory(
                            content=clean,
                            category="exam" if any(k in lower for k in ["exam", "test", "quiz", "viva"]) else "event",
                            event_time_absolute=dt.isoformat(),
                            reminder_enabled=True,
                            persona=persona,
                            time_mode=t_mode,
                            requires_completion=req_comp,
                        )
        except Exception:
            pass

    def _resolve_knowledge_bridge(self, mgr: Optional[Any] = None) -> Optional[Any]:
        """Return explicit KnowledgeBridge or live companion bridge when running against live memory.db."""
        if getattr(self, "knowledge_bridge", None) is not None:
            return self.knowledge_bridge
        try:
            from knowledge_core.bridge import DEFAULT_KNOWLEDGE_DB_PATH, get_knowledge_bridge
            from memory_manager import DEFAULT_DB_PATH
            if not DEFAULT_KNOWLEDGE_DB_PATH.exists():
                return None
            if mgr is not None and getattr(mgr, "db_path", None) != DEFAULT_DB_PATH:
                return None
            return get_knowledge_bridge()
        except Exception:
            return None

    def _will_use_cloud(self) -> bool:
        """Return True when ConversationEngine is configured to call a remote cloud provider."""
        prov = (self.provider or "").strip().lower()
        if prov in ("local_http", "local", "smollm", "offline"):
            return False
        if self.api_key:
            return True
        return any(bool(v) for v in (self.keys or {}).values())

    def _post_verify_math(self, text: str) -> str:
        """Run <1ms pure-Python AST arithmetic check on generated replies to auto-fix numeric errors."""
        if not text:
            return text
        try:
            bridge = getattr(self, "knowledge_bridge", None)
            if bridge is not None:
                chk = bridge.verify_reply_math(text)
            else:
                from knowledge_core.math_verifier import MathVerifier
                chk = MathVerifier().verify_reasoning_text(text)
            if not chk.verified and chk.corrected_text:
                print(f"  -> [MathVerifier] Auto-corrected arithmetic discrepancy in reply: {chk.discrepancies}")
                return chk.corrected_text
        except Exception:
            pass
        return text

    def generate_reply(
        self,
        prompt: str,
        persona: str = "jarvis",
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        """Generate a conversational fallback reply formatted for spoken audio with multi-cloud redundancy,
        10-conversation context recall, and permanent SQLite persistence.
        """
        if self._is_cancelled(cancel_event):
            return ""
        clean_persona = persona.lower() if persona.lower() in PERSONA_PROMPTS else "jarvis"
        system_prompt = PERSONA_PROMPTS[clean_persona]

        # Extract and persist personal memory / reminder / profile if present in conversational statement
        mem_captured = extract_and_store_conversational_memory(prompt, persona=clean_persona)
        if mem_captured:
            if mem_captured.get("type") == "reminder":
                system_prompt += f" Note: You have registered this upcoming event/reminder for the user: '{mem_captured.get('content')}' ({mem_captured.get('time')}). Acknowledge that you have noted it with the resolved date."
            elif mem_captured.get("type") == "note":
                system_prompt += f" Note: You saved this as a note in memory without an invented date or time: '{mem_captured.get('content')}'. Acknowledge briefly without making up any date or clock time."
            elif mem_captured.get("type") == "profile":
                system_prompt += f" Note: You have learned this fact about the user: {mem_captured.get('key')} is {mem_captured.get('value')}. Acknowledge it briefly."
            else:
                system_prompt += f" Note: You have noted this personal preference in memory: '{mem_captured.get('content')}'. Acknowledge it briefly."

        # ---------------------------------------------------------------------
        # 10-Conversation Context Assembly:
        # - Core User Dossier (<60 tokens, guaranteed every turn)
        # - Upcoming Events / Reminders (next 7 days)
        # - Curiosity Directive / Cooldown
        # - 5 Most Recent Turns from active ConversationBuffer (with past session backfill)
        # - 5 Most Relevant Turns from permanent history (vector cosine similarity)
        # - Top Relevant Memories & Profile Facts
        # ---------------------------------------------------------------------
        recent_turns = self.buffer.get_last_n_turns(5)
        # Turn 1 Startup backfill: if buffer is empty on turn 1, backfill from past sessions in SQLite
        if not recent_turns:
            try:
                from memory_manager import get_memory_manager
                mgr_init = get_memory_manager()
                past_turns = mgr_init.get_recent_chat_turns(limit=5)
                if past_turns:
                    recent_turns = [
                        {"role": t.get("role", "user"), "content": t.get("content", "")}
                        for t in past_turns[-5:]
                    ]
            except Exception:
                pass

        context_notes = []
        try:
            from memory_manager import get_memory_manager
            mgr = get_memory_manager()

            # 0. Guaranteed Core User Dossier (<60 tokens)
            core_dossier = mgr.get_core_dossier()
            if isinstance(core_dossier, str) and core_dossier:
                context_notes.append(core_dossier)

            # 1. Upcoming Reminders & Events (next 7 days)
            upcoming_events = mgr.get_upcoming_events(days=7)
            if isinstance(upcoming_events, list) and upcoming_events:
                ev_descs = [f"{u.get('content')} ({u.get('event_time_absolute')})" for u in upcoming_events if isinstance(u, dict)]
                if ev_descs:
                    context_notes.append(f"Upcoming events/reminders in next 7 days: {'; '.join(ev_descs)}.")
            else:
                upcoming = mgr.get_upcoming_reminders(hours=24)
                if isinstance(upcoming, list) and upcoming:
                    rem_descs = [f"{u.get('content')} ({u.get('event_time_absolute')})" for u in upcoming if isinstance(u, dict)]
                    if rem_descs:
                        context_notes.append(f"Upcoming reminders: {'; '.join(rem_descs)}.")

            # 2. Relevance-Gated Context Weaving (Memories, Profile Facts & Episodic Threads)
            # Strict 4-turn cooldown unless directly inquiring about personal topic or similarity >= 0.70
            is_personal_topic = bool(re.search(
                r"\b(i|me|my|mine|myself|feel|feeling|tired|exhausted|project|exam|study|work|hobby|coffee|tea|food|favorite|prefer|dog|name|schedule)\b",
                prompt.lower(),
            ))
            turns_since_weave = self._turn_count - getattr(self, "_last_weave_turn", -10)
            should_weave = is_personal_topic or (turns_since_weave >= 4)

            if should_weave:
                profile_facts = mgr.search_profile(prompt, limit=3)
                relevant_mems = mgr.semantic_search_memories(prompt, limit=3)
                if not relevant_mems:
                    try:
                        with mgr._get_connection() as conn:
                            rows = conn.execute(
                                "SELECT id, content FROM memories WHERE category IN ('preference', 'personal', 'general') AND reminder_enabled = 0 ORDER BY id DESC LIMIT 3"
                            ).fetchall()
                            relevant_mems = [dict(r) for r in rows]
                    except Exception:
                        relevant_mems = []
                facts = []
                if isinstance(profile_facts, list):
                    for p in profile_facts:
                        if isinstance(p, dict) and p.get("key") and p.get("value"):
                            facts.append(f"{p.get('key')}: {p.get('value')}")
                if isinstance(relevant_mems, list):
                    for m in relevant_mems:
                        if isinstance(m, dict) and m.get("content"):
                            facts.append(m.get("content"))
                if facts:
                    context_notes.append(f"Context about user from memory: {'; '.join(facts)}.")
                    self._last_weave_turn = self._turn_count

                # Weave latest daily episode open threads if personal topic or after 4 turns
                latest_ep = mgr.get_latest_episode()
                if latest_ep:
                    ep_summary = latest_ep.get("summary")
                    ep_threads = latest_ep.get("open_threads", [])
                    threads_str = f" (Active open threads: {', '.join(ep_threads)})" if ep_threads else ""
                    if ep_summary:
                        context_notes.append(f"Recent episodic context: {ep_summary}{threads_str}.")
                        self._last_weave_turn = self._turn_count

            # 2b. Trusted Knowledge Core Retrieval (Second Brain & Evidence Graph; excludes unverified_research & cloud-private local_only)
            kb = self._resolve_knowledge_bridge(mgr=mgr)
            if kb is not None:
                try:
                    kb_snippets = kb.recall_trusted_context(
                        prompt,
                        limit=3,
                        exclude_local_only=self._will_use_cloud(),
                    )
                    if kb_snippets:
                        context_notes.append(
                            "Trusted Second Brain notes & verified facts:\n"
                            + "\n".join(f"- {s}" for s in kb_snippets)
                        )
                except Exception:
                    pass

            # 3. Top 5 Semantically Relevant Turns from permanent history
            relevant_history = mgr.get_relevant_history_turns(prompt, limit=5, exclude_session=self.session_id)
            if isinstance(relevant_history, list) and relevant_history:
                hist_lines = []
                for h in relevant_history:
                    if isinstance(h, dict):
                        r = "User" if h.get("role") == "user" else "Assistant"
                        hist_lines.append(f"{r}: {h.get('content')}")
                if hist_lines:
                    context_notes.append("Past session excerpts (older sessions, NOT the current session):\n" + "\n".join(hist_lines))

            # 4. Curiosity Cooldown & Directive
            self._turn_count += 1
            user_name = mgr.get_profile_value("identity", "name") if hasattr(mgr, "get_profile_value") else None
            is_personal_topic = bool(re.search(r"\b(i|me|my|feel|feeling|tired|exhausted|project|exam|study|work|hobby|coffee|tea|food|favorite|prefer)\b", prompt.lower()))
            can_ask = ((self._turn_count - self._last_curiosity_turn) >= 4) and (is_personal_topic or not user_name)
            if can_ask:
                self._last_curiosity_turn = self._turn_count
                context_notes.append("Curiosity Directive: You may ask at most 1 brief, natural follow-up question to learn more or show empathy.")
            else:
                context_notes.append("Curiosity Directive: Do NOT ask any follow-up question. Give a complete, concise answer.")
        except Exception as e:
            print(f"  -> [Conversation Engine Context Warning] {e}")

        # Hybrid trigger for async fact and event extraction
        high_signal = bool(re.search(
            r"\b(my\s+name|call\s+me|i\s+am|i'm|i\s+hate|i\s+dislike|i\s+love|i\s+prefer|i'm\s+building|working\s+on|my\s+project|feel\s+tired|exhausted|stressed|viva|exam|doctor|meeting|interview)\b",
            prompt.lower(),
        ))
        if high_signal or (self._turn_count % 3 == 0):
            self._async_extract_facts_and_events(prompt, persona=clean_persona)

        valid_notes = [str(n) for n in context_notes if isinstance(n, str) and n.strip()]
        if valid_notes:
            system_prompt += "\n\n" + "\n".join(valid_notes)

        if self._is_cancelled(cancel_event):
            return ""

        raw = (
            self.raw_llm_query(prompt, system_prompt, history=recent_turns, cancel_event=cancel_event)
            if cancel_event is not None
            else self.raw_llm_query(prompt, system_prompt, history=recent_turns)
        )
        if self._is_cancelled(cancel_event):
            return ""

        # 4. Default fallback response if local model also fails
        if not raw:
            if clean_persona == "jarvis":
                reply = "I apologize, sir, but I am currently unable to process that thought."
            else:
                reply = "Sorry about that, I couldn't quite process that right now."
        else:
            reply = clean_spoken_text(raw)

        reply = self._post_verify_math(reply)
        emotion = detect_reply_emotion(reply)

        # Record in rolling in-memory buffer
        self.buffer.add_turn("user", prompt)
        self.buffer.add_turn("assistant", reply, persona=clean_persona)

        # Persist permanently in SQLite
        try:
            from memory_manager import get_memory_manager
            mgr = get_memory_manager()
            mgr.save_chat_turn(session_id=self.session_id, role="user", content=prompt, persona=clean_persona)
            mgr.save_chat_turn(session_id=self.session_id, role="assistant", content=reply, persona=clean_persona, emotion=emotion)
        except Exception as e:
            print(f"  -> [Conversation Engine Save Warning] {e}")

        return reply

    def resolve_intent_or_reply(
        self,
        prompt: str,
        persona: str = "jarvis",
        tools_dict: Optional[Dict[str, Any]] = None,
        last_action_ctx: Any = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Universal Natural-Language Command Understanding & Intent Resolver.

        Evaluates user utterance against conversation context, Core User Dossier, LastActionContext,
        and compact tool catalog.

        Returns a structured dict:
        - {"mode": "tool", "calls": [{"name": "<tool_name>", "args": {...}}]}
        - or {"mode": "missing_slot", "tool": "<tool_name>", "missing": "<slot>", "partial_args": {...}, "question": "<prompt>"}
        - or {"mode": "chat", "reply": "<spoken_response>"}
        """
        if self._is_cancelled(cancel_event):
            return {"mode": "chat", "reply": "", "cancelled": True}

        clean_persona = persona.lower() if persona.lower() in PERSONA_PROMPTS else "jarvis"
        salutation = "sir" if clean_persona == "jarvis" else "there"

        # 1. 5-turn dialog history with SQLite backfill
        recent_turns = self.buffer.get_last_n_turns(5)
        # Turn 1 Startup backfill: if buffer is empty on turn 1, backfill from past sessions in SQLite
        if not recent_turns:
            try:
                from memory_manager import get_memory_manager
                mgr_init = get_memory_manager()
                past_turns = mgr_init.get_recent_chat_turns(limit=5)
                if past_turns:
                    recent_turns = [
                        {"role": t.get("role", "user"), "content": t.get("content", "")}
                        for t in past_turns[-5:]
                    ]
            except Exception:
                pass

        # 2. Build Tool Catalog
        catalog = build_compact_tool_catalog(tools_dict) if tools_dict else ""

        # 3. Core User Dossier
        dossier = ""
        try:
            from memory_manager import get_memory_manager
            dossier = get_memory_manager().get_core_dossier()
        except Exception:
            pass

        # 4. Context notes from LastActionContext
        last_ctx_str = ""
        if last_action_ctx:
            last_tool = getattr(last_action_ctx, "last_tool", None)
            last_folder = getattr(last_action_ctx, "last_folder_path", None)
            last_domain = getattr(last_action_ctx, "last_list_domain", None)
            prev_b = getattr(last_action_ctx, "prev_brightness", None)
            prev_v = getattr(last_action_ctx, "prev_volume", None)
            ctx_items = []
            if last_tool:
                ctx_items.append(f"Last executed tool: {last_tool}")
            if last_folder:
                ctx_items.append(f"Last active folder: {last_folder}")
            if last_domain:
                ctx_items.append(f"Last inspected list domain: {last_domain}")
            if prev_b is not None:
                ctx_items.append(f"Previous brightness before last change (use for 'bring it back' / 'undo'): {prev_b}%")
            if prev_v is not None:
                ctx_items.append(f"Previous volume before last change: {prev_v}%")
            if ctx_items:
                last_ctx_str = "Recent Interaction Context: " + "; ".join(ctx_items)

        # 5. Build Intent Resolution System Prompt
        system_prompt = (
            f"You are {clean_persona.capitalize()}'s universal intent and action resolver.\n"
            "Analyze the user's utterance in light of conversation history, context, and available tools.\n\n"
            "AVAILABLE SYSTEM TOOLS:\n"
            f"{catalog}\n\n"
            "RULES:\n"
            "1. If the user's utterance in ANY phrasing (including indirect complaints like 'my screen is blinding me' -> set_brightness(level=20), 'it's too loud' -> set_volume(level=20), colloquial Hindi/Hinglish like 'band karo' -> power/mute, slang, or elliptical follow-up like 'add one more: study chemistry') requests one or more tool actions:\n"
            '   Output ONLY valid JSON: {"mode": "tool", "calls": [{"name": "<tool_name>", "args": {<args>}}], "normalized": "<canonical explicit command>"}\n'
            "2. If an action is clearly intended but a required parameter is missing (e.g., 'remind me to call John' missing time):\n"
            '   Output ONLY valid JSON: {"mode": "missing_slot", "tool": "<tool_name>", "missing": "<param_name>", "partial_args": {<partial>}, "question": "<natural spoken question>"}\n'
            "3. If the utterance is a greeting, general chat, personal question, or Q&A:\n"
            '   Output ONLY valid JSON: {"mode": "chat", "reply": "<short direct spoken response under 20 words>"}\n'
            "DO NOT include markdown, code blocks, or text outside the JSON object."
        )

        if dossier:
            system_prompt += f"\n\n{dossier}"
        if last_ctx_str:
            system_prompt += f"\n\n{last_ctx_str}"

        if self._is_cancelled(cancel_event):
            return {"mode": "chat", "reply": "", "cancelled": True}

        raw = (
            self.raw_llm_query(prompt, system_prompt, history=recent_turns, cancel_event=cancel_event)
            if cancel_event is not None
            else self.raw_llm_query(prompt, system_prompt, history=recent_turns)
        )
        if self._is_cancelled(cancel_event):
            return {"mode": "chat", "reply": "", "cancelled": True}

        if not raw:
            return {"mode": "chat", "reply": f"I am at your service, {salutation}." if clean_persona == "jarvis" else "I'm listening!"}

        # Parse JSON
        parsed = None
        json_match = re.search(r"\{[\s\S]*\}", raw)
        if json_match:
            try:
                cand = json.loads(json_match.group(0))
                if isinstance(cand, dict) and cand.get("mode") in ("tool", "missing_slot", "chat"):
                    parsed = cand
            except Exception:
                pass

        if parsed:
            if parsed.get("mode") == "tool":
                valid_calls = []
                calls = parsed.get("calls") or []
                if isinstance(calls, list):
                    for c in calls:
                        if isinstance(c, dict) and c.get("name"):
                            t_name = c["name"]
                            if tools_dict and t_name in tools_dict:
                                valid_calls.append(c)
                if valid_calls:
                    parsed["calls"] = valid_calls
                    if not parsed.get("normalized"):
                        first_c = valid_calls[0]
                        c_name = first_c.get("name", "")
                        c_args = first_c.get("args") or {}
                        arg_parts = [f"{k} {v}" for k, v in c_args.items() if k != "confirmed"]
                        parsed["normalized"] = f"{c_name.replace('_', ' ')} {' '.join(arg_parts)}".strip()
                    return parsed
                return {"mode": "chat", "reply": clean_spoken_text(raw)}
            elif parsed.get("mode") == "missing_slot":
                if parsed.get("tool") and parsed.get("question"):
                    return parsed
            elif parsed.get("mode") == "chat":
                reply = self._post_verify_math(clean_spoken_text(parsed.get("reply", "")))
                return {"mode": "chat", "reply": reply or (f"Yes {salutation}?" if clean_persona == "jarvis" else "Yes?")}

        return {"mode": "chat", "reply": self._post_verify_math(clean_spoken_text(raw))}

    def _call_anthropic(
        self,
        prompt: str,
        system_prompt: str,
        api_key: Optional[str] = None,
        history: Optional[list] = None,
        stop: Optional[List[str]] = None,
        timeout: float = 10.0,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Invoke Anthropic Messages API via stdlib urllib with multi-turn support."""
        key = api_key or self.keys.get("anthropic") or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            return None
        url = "https://api.anthropic.com/v1/messages"
        model_name = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5")

        messages = []
        for h in redact_messages(history):
            role = "assistant" if h.get("role") == "assistant" else "user"
            content = (h.get("content") or "").strip()
            if content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": redact(prompt)})

        payload: Dict[str, Any] = {
            "model": model_name,
            "max_tokens": max(32, int(max_tokens)) if max_tokens is not None else 1024,
            "messages": messages,
        }
        safe_system = redact(system_prompt)
        if safe_system:
            payload["system"] = safe_system
        if stop:
            payload["stop_sequences"] = stop

        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        }
        req = urllib.request.Request(url, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            blocks = result.get("content") or []
            texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
            return "".join(texts).strip() or None

    def _call_gemini(
        self,
        prompt: str,
        system_prompt: str,
        api_key: Optional[str] = None,
        history: Optional[list] = None,
        stop: Optional[List[str]] = None,
        timeout: float = 10.0,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Invoke Google Gemini API using pure standard library urllib with multi-turn support."""
        key = api_key or self.keys.get("gemini") or self.api_key
        if not key:
            return None
        # Models: gemini-2.5-flash or gemini-2.0-flash
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"

        safe_prompt = redact(prompt)
        safe_system = redact(system_prompt)
        safe_history = redact_messages(history)
        contents = []
        if safe_history:
            for h in safe_history:
                gemini_role = "user" if h.get("role") == "user" else "model"
                contents.append({"role": gemini_role, "parts": [{"text": h.get("content", "")}]})
        contents.append({"role": "user", "parts": [{"text": safe_prompt}]})

        gen_config: Dict[str, Any] = {"temperature": 0.7, "thinkingConfig": {"thinkingBudget": 0}}
        if stop:
            gen_config["stopSequences"] = stop
        if max_tokens is not None:
            gen_config["maxOutputTokens"] = max(32, int(max_tokens))

        payload = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": safe_system}]},
            "generationConfig": gen_config,
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})

        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            candidates = result.get("candidates") or []
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    text_parts = [
                        p.get("text", "")
                        for p in parts
                        if isinstance(p, dict) and p.get("text") and not p.get("thought")
                    ]
                    joined = "".join(text_parts).strip() if text_parts else (parts[0].get("text", "") or "").strip()
                    if joined:
                        return joined
        return None

    def _call_groq(
        self,
        prompt: str,
        system_prompt: str,
        api_key: Optional[str] = None,
        history: Optional[list] = None,
        stop: Optional[List[str]] = None,
        timeout: float = 10.0,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Invoke Groq API using pure standard library urllib with multi-turn support."""
        key = api_key or self.keys.get("groq") or self.api_key
        if not key:
            return None
        url = "https://api.groq.com/openai/v1/chat/completions"

        messages = [{"role": "system", "content": redact(system_prompt)}]
        for h in redact_messages(history):
            role = "assistant" if h.get("role") == "assistant" else "user"
            messages.append({"role": role, "content": h.get("content", "")})
        messages.append({"role": "user", "content": redact(prompt)})

        payload: Dict[str, Any] = {
            "model": "llama-3.3-70b-versatile",
            "messages": messages,
            "temperature": 0.7,
        }
        if stop:
            payload["stop"] = stop
        if max_tokens is not None:
            payload["max_tokens"] = max(32, int(max_tokens))

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
        )

        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            choices = result.get("choices") or []
            if choices:
                return choices[0].get("message", {}).get("content", "").strip()
        return None

    def _call_openai_compatible(
        self,
        prompt: str,
        system_prompt: str,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        history: Optional[list] = None,
        stop: Optional[List[str]] = None,
        timeout: float = 10.0,
        model_override: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Invoke generic OpenAI or OpenRouter compatible endpoint with multi-turn support."""
        key = api_key or self.keys.get("openrouter") or self.api_key
        prov = provider or self.provider or "openrouter"
        if not key:
            return None
        url = "https://openrouter.ai/api/v1/chat/completions" if prov == "openrouter" else "https://api.openai.com/v1/chat/completions"
        default_model = os.environ.get("OPENROUTER_MODEL", "google/gemini-2.5-flash") if prov == "openrouter" else "gpt-4o-mini"
        model_name = model_override or default_model

        messages = [{"role": "system", "content": redact(system_prompt)}]
        for h in redact_messages(history):
            role = "assistant" if h.get("role") == "assistant" else "user"
            messages.append({"role": role, "content": h.get("content", "")})
        messages.append({"role": "user", "content": redact(prompt)})

        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.7,
        }
        if stop:
            payload["stop"] = stop
        if max_tokens is not None:
            payload["max_tokens"] = max(32, int(max_tokens))

        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        }
        if prov == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/ovalab224/friday-for-all"
            headers["X-Title"] = "Jarvis-Friday-Personal-Assistant"

        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                choices = result.get("choices") or []
                if choices:
                    return choices[0].get("message", {}).get("content", "").strip()
        except urllib.error.HTTPError as err:
            # If OpenRouter returns HTTP 402 due to credit pre-reservation when max_tokens is omitted, retry once with max_tokens: 1024
            if err.code == 402 and prov == "openrouter" and "max_tokens" not in payload:
                payload["max_tokens"] = 1024
                data = json.dumps(payload).encode("utf-8")
                retry_req = urllib.request.Request(url, data=data, headers=headers)
                with urllib.request.urlopen(retry_req, timeout=timeout) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                    choices = result.get("choices") or []
                    if choices:
                        return choices[0].get("message", {}).get("content", "").strip()
            return None
        return None

    def _call_nvidia_nim(
        self,
        prompt: str,
        system_prompt: str,
        api_key: Optional[str] = None,
        history: Optional[list] = None,
        stop: Optional[List[str]] = None,
        timeout: float = 10.0,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Invoke NVIDIA NIM OpenAI-compatible free-tier endpoint via stdlib urllib."""
        key = api_key or self.keys.get("nvidia") or os.environ.get("NVIDIA_API_KEY") or os.environ.get("NIM_API_KEY")
        if not key:
            return None
        host = os.environ.get("NIM_HOST", "https://integrate.api.nvidia.com").rstrip("/")
        url = f"{host}/v1/chat/completions"
        model_name = os.environ.get("NVIDIA_MODEL", "meta/llama-3.3-70b-instruct")

        messages = [{"role": "system", "content": redact(system_prompt)}]
        for h in redact_messages(history):
            role = "assistant" if h.get("role") == "assistant" else "user"
            messages.append({"role": role, "content": h.get("content", "")})
        messages.append({"role": "user", "content": redact(prompt)})

        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.7,
        }
        if stop:
            payload["stop"] = stop
        if max_tokens is not None:
            payload["max_tokens"] = max(32, int(max_tokens))

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                choices = result.get("choices") or []
                if choices:
                    return choices[0].get("message", {}).get("content", "").strip()
        except urllib.error.HTTPError as err:
            if err.code in (404, 410):
                self._provider_cooldown_until["nvidia"] = time.time() + 600.0
                print(
                    f"  -> [Conversation Engine Raw] NVIDIA NIM model '{model_name}' unavailable (HTTP {err.code}). "
                    "Skipping NIM fallback (override via NVIDIA_MODEL if needed)."
                )
                return None
            raise
        return None

    def is_local_http_available(self, timeout: float = 0.8) -> bool:
        """Return True if a configured llama-server HTTP endpoint reports healthy (HTTP 200)."""
        if not self.backend_url or not self._backend_parsed:
            return False
        origin = f"{self._backend_parsed.scheme}://{self._backend_parsed.netloc}"
        req = urllib.request.Request(f"{origin}/health", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False

    def _post_openai_chat(
        self,
        target_url: str,
        model_name: str,
        prompt: str,
        system_prompt: str,
        api_key: Optional[str] = None,
        history: Optional[list] = None,
        stop: Optional[List[str]] = None,
        timeout: float = 20.0,
        max_tokens: int = 160,
        apply_redact: bool = False,
    ) -> Optional[str]:
        """POST an OpenAI-compatible chat/completions payload and return message text safely."""
        sys_text = redact(system_prompt) if apply_redact else system_prompt
        hist_list = redact_messages(history) if apply_redact else (history or [])
        user_text = redact(prompt) if apply_redact else prompt

        messages = [{"role": "system", "content": sys_text}]
        for h in hist_list:
            role = "assistant" if h.get("role") == "assistant" else "user"
            messages.append({"role": role, "content": h.get("content", "")})
        messages.append({"role": "user", "content": user_text})

        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
        }
        if stop:
            payload["stop"] = stop

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(target_url, data=body, method="POST", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(MAX_LOCAL_HTTP_RESPONSE_BYTES + 1)
        if len(raw) > MAX_LOCAL_HTTP_RESPONSE_BYTES:
            print(f"  -> [OpenAI HTTP] Response exceeded {MAX_LOCAL_HTTP_RESPONSE_BYTES} bytes limit.")
            return None
        data = json.loads(raw.decode("utf-8"))
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            return None
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                content = msg["content"].strip()
                if content:
                    return content
            if isinstance(first.get("text"), str) and first["text"].strip():
                return first["text"].strip()
        return None

    def _call_local_http(
        self,
        prompt: str,
        system_prompt: str,
        history: Optional[list] = None,
        stop: Optional[List[str]] = None,
        timeout: float = 20.0,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Invoke OpenAI-compatible local llama-server endpoint (/v1/chat/completions)."""
        target_url = self.backend_url or DEFAULT_LOCAL_HTTP_URL
        _validate_local_http_url(target_url, allow_remote=self._allow_remote_backend)
        c_prompt, c_sys, c_hist, safe_max_tokens = _compact_messages_for_local_ctx(
            prompt,
            system_prompt,
            history=history,
            max_total_chars=3200,
            max_tokens=max_tokens,
            default_tokens=160,
        )
        try:
            return self._post_openai_chat(
                target_url=target_url,
                model_name=self.backend_model or DEFAULT_LOCAL_HTTP_MODEL,
                prompt=c_prompt,
                system_prompt=c_sys,
                history=c_hist,
                stop=stop,
                timeout=timeout,
                max_tokens=safe_max_tokens,
                apply_redact=False,
            )
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore").strip()[:240]
            except Exception:
                pass
            suffix = f" | body={err_body}" if err_body else ""
            print(f"  -> [Local HTTP] Server returned HTTP {e.code} ({e.reason}){suffix}.")
            return None
        except Exception as e:
            print(f"  -> [Local HTTP] Server unavailable or failed ({e}).")
            return None

    def _call_local_llama(
        self,
        prompt: str,
        system_prompt: str,
        history: Optional[list] = None,
        stop: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Invoke local GGUF model via warm llama-server HTTP (when configured) or llama-cli.exe."""
        if self.backend != "llama_cli" and self.backend_url:
            print(f"  -> [Local Brain] Querying local_http ({self.backend_model}) at {self.backend_url}")
            http_reply = self._call_local_http(
                prompt,
                system_prompt,
                history=history,
                stop=stop,
                max_tokens=max_tokens,
            )
            if http_reply:
                return http_reply

        model_path = get_active_local_model()
        if not LLAMA_CLI.exists() or not model_path or not model_path.exists():
            return None

        print(f"  -> [Local Brain] Running inference via: {model_path.name}")

        c_prompt, c_sys, c_hist, safe_max_tokens = _compact_messages_for_local_ctx(
            prompt,
            system_prompt,
            history=history,
            max_total_chars=3200,
            max_tokens=max_tokens,
            default_tokens=80,
        )

        chatml_parts = [f"<|im_start|>system\n{c_sys}\n<|im_end|>"]
        if c_hist:
            for h in c_hist:
                role = "assistant" if h.get("role") == "assistant" else "user"
                chatml_parts.append(f"<|im_start|>{role}\n{h.get('content', '')}\n<|im_end|>")
        chatml_parts.append(f"<|im_start|>user\n{c_prompt}\n<|im_end|>\n<|im_start|>assistant\n")
        chatml_prompt = "\n".join(chatml_parts)

        import tempfile

        temp_file = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".txt")
        try:
            temp_file.write(chatml_prompt)
            temp_file.flush()
            temp_file.close()
            temp_path = temp_file.name

            n_predict = str(safe_max_tokens)
            cmd = [
                str(LLAMA_CLI),
                "-m", str(model_path),
                "-f", temp_path,
                "-n", n_predict,
                "-c", "2048",
                "-t", "2",
                "--temp", "0.7",
                "--log-disable",
                "--no-display-prompt",
                "-no-cnv",
            ]

            res = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
                cwd=str(LLAMA_CLI.parent),
            )
            if isinstance(getattr(res, "returncode", None), int) and res.returncode != 0:
                cmd_retry = [c for c in cmd if c != "-no-cnv"] + ["-st"]
                res = subprocess.run(
                    cmd_retry,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                    cwd=str(LLAMA_CLI.parent),
                )
            out = res.stdout.strip()
            if not out:
                return None
            if "<|im_start|>assistant" in out:
                out = out.split("<|im_start|>assistant")[-1].strip()
            if "<|im_end|>" in out:
                out = out.split("<|im_end|>")[0].strip()
            # Strip llama-cli build 10894 timing stats / exit lines and console block artifacts
            out = re.sub(r"\[\s*Prompt:\s*[\d.]+\s*t/s.*?\]", "", out, flags=re.IGNORECASE)
            out = re.sub(r"(?:\n|^)\s*Exiting\.\.\.\s*$", "", out, flags=re.IGNORECASE)
            out = re.sub(r"[\u2580-\u259F\u25A0-\u25FF]+", "", out)
            # Cleanly strip trailing prompt markers like \n> or >
            out = re.sub(r"(?:\n|^)\s*>\s*$", "", out).strip()
            if stop:
                for s in stop:
                    if s in out:
                        out = out.split(s)[0].strip()
            return out or None
        except Exception:
            return None
        finally:
            try:
                os.unlink(temp_file.name)
            except OSError:
                pass

    def generate_shell_command(
        self, query: str, examples: Optional[list] = None
    ) -> Optional[str]:
        """Generate or adapt a Windows PowerShell command using few-shot dataset examples.

        Used by Phase 8 Generic Shell Skill for Tier 2 adaptation (40% <= score < 90%).
        """
        system_prompt = (
            "You are an expert Windows PowerShell engineer. "
            "Convert the user's natural language request into a single executable Windows PowerShell command. "
            "Adapt specific file paths, folder names, or parameters from the user's request. "
            "Output ONLY the single-line PowerShell command. Do not use markdown blocks, quotes, or explanations."
        )

        prompt_lines = []
        if examples:
            prompt_lines.append("Here are reference examples mapping tasks to commands:")
            for item in examples:
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    prompt_lines.append(f"Task: {item[0]}\nCommand: {item[1]}\n")

        prompt_lines.append(f"Task: {query}\nCommand:")
        prompt = "\n".join(prompt_lines)

        raw = self.raw_llm_query(prompt, system_prompt)
        if raw:
            cleaned = clean_shell_command(raw)
            if cleaned:
                return cleaned
        return None


from skills.shell_skill import clean_shell_command

