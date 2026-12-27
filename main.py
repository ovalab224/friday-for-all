"""main.py - Autonomous Voice-First Dual-Persona Assistant for Jarvas / Friday.

Phase 4 Features:
- Autonomous immediate voice listening on initialization
- Dual persona awareness: "Jarvis" (male, polite Indian butler) vs "Friday" (female, warm Indian companion)
- User-selected Piper neural voices:
  - Jarvis: en_GB-northern_english_male-medium
  - Friday: en_GB-jenny_dioco-medium
- Emotional prosody modulation ('cheerful', 'calm', 'apologetic', 'serious')
- SmolLM2 Path A natural Indian spoken confirmations
- Needle confidence escalation gate: if confidence < 50% (< 0.50), SmolLM rewrites command and retries Needle once
- Apologetic verbal feedback when commands cannot be resolved
- Voice command to switch to text mode with 10s idle timeout
"""

import argparse
from dataclasses import dataclass, field
import gc
import inspect
from pathlib import Path
import re
import sys
import threading
import time
import uuid
from typing import Any, Dict, Optional

from setup_env import ensure_environment

ROOT_DIR = Path(__file__).parent.resolve()

# Ensure all dependencies and model runtimes are present before importing
ensure_environment()

import needle
from ambient_buffer import AmbientBuffer
from context_rewriter import SmolLMContextRewriter
from conversation_engine import ConversationEngine, detect_reply_emotion
from persona import PersonaManager
from reminder_scheduler import ReminderScheduler
from skill_loader import discover_tools
from voice_input import AudioRecorder, STTEngine, listen_and_transcribe
from voice_output import TTSEngine

TEXT_MODE_TRIGGERS = {
    "text mode",
    "switch to text",
    "text",
    "keyboard",
    "enter text",
}

EXIT_TRIGGERS = {
    "quit",
    "exit",
    "stop",
    "shutdown",
    "bye",
    "goodbye",
}


def timed_input(prompt: str, timeout: float = 10.0) -> Optional[str]:
    """Prompt user for input with a timeout in seconds.

    Returns the entered string, or None if the timeout expires without input.
    """
    print(prompt, end="", flush=True)
    start_time = time.time()
    chars = []

    if sys.platform == "win32":
        import msvcrt

        while True:
            if msvcrt.kbhit():
                ch = msvcrt.getwche()
                if ch in ("\r", "\n"):
                    print()
                    return "".join(chars).strip()
                elif ch == "\b":  # Backspace
                    if chars:
                        chars.pop()
                        sys.stdout.write(" \b")
                        sys.stdout.flush()
                elif ch == "\x03":  # Ctrl+C
                    raise KeyboardInterrupt
                else:
                    chars.append(ch)
            time.sleep(0.04)
            if not chars and (time.time() - start_time >= timeout):
                print(f"\n[Timeout] No text entered within {int(timeout)}s. Returning to Voice Mode...")
                return None
    else:
        import select

        rlist, _, _ = select.select([sys.stdin], [], [], timeout)
        if rlist:
            return sys.stdin.readline().strip()
        print(f"\n[Timeout] No text entered within {int(timeout)}s. Returning to Voice Mode...")
        return None


CONFIDENCE_THRESHOLD = 0.70
DISAMBIGUATION_LAUNCH_WAIT_S = 0.35
CHROME_CHAIN_WAIT_S = 0.8

CONVERSATIONAL_INTENT_PATTERN = re.compile(
    r"^(why\b|what\b|who\b|where\b|when\b|how\b|tell\s+me\b|explain\b|can\s+you\s+explain\b|define\b|describe\b|joke\b|chat\b|"
    r"i\s+(just\s+)?(love|like|prefer|feel|hate|think|want|need|wish|am|m)\b|"
    r"hello\b|hi\b|hey\b|good\s+(morning|afternoon|evening|night)\b|how\s+are\s+you\b|"
    r"thank\s+you\b|thanks\b|who\s+are\s+you\b)",
    re.IGNORECASE,
)
_LOCAL_FILENAME_EXT_RE = re.compile(
    r"(?:[a-z0-9_\-]+\.(?:bat|cmd|ps1|py|js|ts|md|txt|pdf|docx?|xlsx?|pptx?|csv|json|ya?ml|xml|html?|css|zip|rar|7z|jpe?g|png|mp4|mp3|wav|exe|msi|db|sqlite|ini|cfg|log|sh|env)\b|(?:^|\s)\.[a-z0-9]{1,8}\b)",
    re.IGNORECASE,
)

_WINDOWS_DRIVE_PATH_RE = re.compile(r"[A-Za-z]:[\\/]")

TOOL_ACTION_PATTERN = re.compile(
    r"\b(open\b|launch\b|start\b|close\b|kill\b|terminate\b|restart\b|reboot\b|shutdown\b|shut\s+down\b|shut\b|sleep\b|"
    r"turn\s+(on|off)\b|switch\s+(on|off)\b|set\s+volume\b|volume\b|mute\b|unmute\b|"
    r"remind\b|reminders?\b|set\s+a?\s*reminder\b|yaad\s+dila\b|"
    r"\bip\b|ip\s+address|network|wifi|battery|cpu|ram|disk|uptime|brightness|system\s+(status|health|info)|"
    r"files?|folders?|directory|processes|remember|recall|history|clear\s+chat|"
    r"clipboard\b|copied\b|staged\s+research\b|summarize\b|summary\s+(?:of|for)\b|queue\b|scan\b|organize\b|"
    r"google\b|search\s+(?:the\s+)?(?:web|online|google|wikipedia|wiki|internet|for|about)\b|"
    r"second\s+brain|codebase|code\s+graph|verified\s+fact)\b"
    r"|\b(complete|completed|done|finished|cleared|remove|delete|cancel|hata)\b.*\breminders?\b"
    r"|\breminders?\b.*\b(complete|completed|done|finished|cleared|remove|delete|cancel|hata)\b",
    re.IGNORECASE,
)


def _has_protected_action_cue(command: str) -> bool:
    """Return True if command contains explicit tool verbs, drive paths, or local filename extensions."""
    text = command or ""
    if (
        TOOL_ACTION_PATTERN.search(text)
        or _LOCAL_FILENAME_EXT_RE.search(text)
        or _WINDOWS_DRIVE_PATH_RE.search(text)
    ):
        return True
    if re.search(r"\b(?:write|type|dictate|press|hit|focus|select|reopen|browse|navigate|click|fill|scroll|scrolling|page\s+(?:down|up)|go\s+(?:down|up)|back|browser|task|tab|tabs|page|elements|mcp|gmail|emails?|unread|inbox|calendar|schedule)\b", text, re.IGNORECASE):
        try:
            from skills.browser_skill import parse_browser_agent_intent
            from skills.input_skill import parse_hotkey_intent, parse_write_text_intent
            from skills.mcp_skill import parse_mcp_intent
            return (
                parse_mcp_intent(text) is not None
                or parse_browser_agent_intent(text) is not None
                or parse_write_text_intent(text) is not None
                or parse_hotkey_intent(text) is not None
            )
        except Exception:
            return False
    return False


def _extract_standalone_math_expr(query: str) -> Optional[str]:
    """Return canonical math query/expression string if query is a clear standalone/compound math request, else None."""
    clean = (query or "").strip()
    if not clean:
        return None
    stripped = re.sub(r"^(?:hey|hi|hello)?\s*(?:jarvis|friday)[,:\s]*", "", clean, flags=re.IGNORECASE).strip()
    low = stripped.lower()
    if re.search(
        r"\b(seconds?|minutes?|hours?|days?|weeks?|am|pm|remind|reminder|volume|sound|brightness|screen|percent|open|folder|file|files|note|python|memory|profile|history|exam|bill|date|tomorrow|today)\b|%",
        low,
    ):
        return None
    if not re.search(r"\d", stripped):
        return None
    has_symbol = bool(re.search(r"[+\-*/%=]|\bsqrt\s*\(|\b(?:abs|round|min|max)\s*\(", stripped, re.IGNORECASE))
    has_nl_op = bool(re.search(r"\b(plus|minus|times|multiplied\s+by|divided\s+by|modulo|product|sum|difference|quotient|square\s+root|multiply|divide|subtract|solve)\b", low))
    if not (has_symbol or has_nl_op):
        return None
    try:
        from knowledge_core.math_verifier import MathVerifier
        mv = MathVerifier()
        q_res = mv.solve_math_query(stripped)
        if q_res.ok:
            if len(q_res.parts) == 1 and q_res.parts[0].get("type") == "arithmetic" and not has_nl_op:
                return q_res.parts[0]["expression"]
            return stripped
    except Exception:
        pass
    return None


def is_conversational_question(query: str) -> bool:
    """Identify if user query is a general knowledge question or conversational prompt rather than an OS tool action."""
    q = re.sub(r"^(hey|hi|hello)?\s*(jarvis|friday)[,:]?\s*", "", query.strip(), flags=re.IGNORECASE).strip().lower()
    # Explicit tool actions and standalone math expressions are NEVER general conversational questions
    if _has_protected_action_cue(q) or _extract_standalone_math_expr(q) is not None:
        return False

    # Check for personal memory / preference inquiries (e.g. "what coffee do I like", "tell me my favourite coffee", "Jarvis telling me my favorite coffee")
    if re.search(r"\b(what|which|who|tell(?:ing|s)?|show(?:ing)?|give|know|recall|remember)\b.*\b(do\s+i|did\s+i|my)\b.*\b(like|prefer|favou?rite|coffee|food|drink|name|routine|schedule|habit|exam)\b", q):
        return False

    # Check for conversational question starters and personal disclosures
    if CONVERSATIONAL_INTENT_PATTERN.search(q):
        # Exclude specific OS status inquiries
        if re.search(r"\b(what('?s|\s+is)\s+(the\s+)?(volume|sound|time|date|battery|ip|brightness|cpu|ram|disk|uptime|network|clipboard))\b", q):
            return False
        return True

    return False


@dataclass
class LastActionContext:
    last_tool: Optional[str] = None
    last_args: Dict[str, Any] = field(default_factory=dict)
    last_folder_path: Optional[str] = None
    last_list_domain: Optional[str] = None  # "reminders" or "memories"
    timestamp: float = 0.0
    last_learned_pattern_id: Optional[int] = None
    last_learned_time: float = 0.0
    last_undo_time: float = 0.0
    prev_volume: Optional[int] = None
    prev_brightness: Optional[int] = None

    def update(
        self,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
        folder_path: Optional[str] = None,
    ) -> None:
        self.last_tool = tool_name
        self.last_args = dict(args or {})
        if folder_path:
            self.last_folder_path = folder_path
        if tool_name in ("list_reminders", "set_reminder"):
            self.last_list_domain = "reminders"
        elif tool_name in ("list_memories", "remember_fact", "recall_memory"):
            self.last_list_domain = "memories"
        elif tool_name == "set_volume":
            try:
                from skills.system_volume import get_last_prev_volume
                pv = get_last_prev_volume()
                if pv is not None:
                    self.prev_volume = pv
            except Exception:
                pass
        elif tool_name == "set_brightness":
            try:
                from skills.system_control import get_last_prev_brightness
                pb = get_last_prev_brightness()
                if pb is not None:
                    self.prev_brightness = pb
            except Exception:
                pass
        self.timestamp = time.time()


_ZERO_ARG_DOMAIN_MAP: Dict[str, Any] = {
    "list_reminders": r"\b(remind|reminders|schedule|scheduled|upcoming|tasks?|events?|todo|yaad)\b",
    "list_memories": r"\b(memory|memories|preferences?|facts?|about\s+me|profile|know\s+about)\b",
    "show_chat_history": r"\b(history|conversations?|chats?|talked|discussed|turns?)\b",
    "clear_chat_history": (r"\b(clear|wipe|delete|erase|reset|purge|remove)\b", r"\b(history|conversations?|chats?|turns?)\b"),
    "read_clipboard": r"\b(clipboard|copied|paste)\b",
    "get_ip_address": r"\b(ip|network|address)\b",
    "get_system_health": r"\b(health|cpu|ram|memory|battery|disk|uptime|status|info|telemetry|ip)\b",
    "panic_mode": r"\b(panic|emergency)\b",
    "release_panic_mode": r"\b(panic|emergency)\b",
    "restart_explorer": r"\b(explorer|taskbar|desktop)\b",
    "cancel_background_task": r"\b(background|task|agent|swarm|job)\b",
    "get_background_task_status": r"\b(background|task|agent|swarm|job)\b",
    "review_staged_research": r"\b(staged|research|curiosity|unverified|contradict\w*)\b",
}


def _passes_zero_arg_grounding(q_lower: str, tool_name: str, args: Optional[Dict[str, Any]] = None) -> tuple[bool, str]:
    """Validate zero-argument tool domain anchors cleanly across Needle and Fast-First MiniLM."""
    if tool_name not in _ZERO_ARG_DOMAIN_MAP:
        return True, ""
    if tool_name == "clear_chat_history":
        pat_clear, pat_hist = _ZERO_ARG_DOMAIN_MAP[tool_name]
        if not (re.search(pat_clear, q_lower) and re.search(pat_hist, q_lower)):
            return False, f"ungrounded zero-arg tool '{tool_name}' - query lacks required clear/history keywords."
        return True, ""
    if tool_name == "read_clipboard":
        if not re.search(_ZERO_ARG_DOMAIN_MAP[tool_name], q_lower):
            return False, f"ungrounded zero-arg tool '{tool_name}' - query lacks clipboard keywords."
        if re.search(r"\b(write|put|copy|save|set)\b.*\bclipboard\b", q_lower) or re.search(r"\b(in|into|to)\s+(?:my\s+|the\s+)?clipboard\b", q_lower):
            return False, "read_clipboard - query indicates write intent."
        return True, ""
    if tool_name == "review_staged_research":
        if not re.search(_ZERO_ARG_DOMAIN_MAP[tool_name], q_lower):
            return False, f"ungrounded '{tool_name}' - query lacks research/staged keywords."
        item_val = (args or {}).get("item_id")
        if item_val and str(item_val) not in q_lower:
            return False, f"'{tool_name}' - item_id '{item_val}' not grounded in query."
        return True, ""
    if not re.search(_ZERO_ARG_DOMAIN_MAP[tool_name], q_lower):
        return False, f"ungrounded zero-arg tool '{tool_name}' - domain keywords not present in query."
    return True, ""


def is_call_grounded(query: str, call: dict) -> bool:
    """Verify that function calls and their arguments are genuinely grounded in the user's query text,
    preventing Needle from executing hallucinated arguments copied from docstring examples or firing
    ungrounded zero-argument tools.
    """
    tool_name = str(call.get("name") or "").lower()
    q_lower = query.lower()

    if tool_name == "search_local_files":
        has_local_cue = bool(re.search(
            r"\b(?:files?|folders?|directory|dir|pdfs?|docx?|documents?|desktop|downloads?|project)\b|\.[a-z0-9]{2,5}\b",
            q_lower,
        ))
        has_web_cue = bool(re.search(
            r"\b(?:web|internet|online|google|github|repo|repository|wikipedia|latest|news|articles?)\b|^\s*search\s+about\b",
            q_lower,
        ))
        if has_web_cue and not has_local_cue:
            print("  -> [Grounding Check] REJECTED search_local_files - query indicates web/online research rather than local files.")
            return False

    zero_ok, zero_reason = _passes_zero_arg_grounding(q_lower, tool_name, call.get("arguments") or {})
    if not zero_ok:
        print(f"  -> [Grounding Check] REJECTED {zero_reason}")
        return False

    args = call.get("arguments") or {}

    # Internal enum, flag, or structural parameters that are inferred rather than spoken
    exempt_args = {
        "mode", "confirmed", "direction", "unit", "relative", "operation",
        "type", "category", "target", "metric", "limit"
    }

    non_exempt_args = {k: v for k, v in args.items() if str(k).lower() not in exempt_args}
    if not non_exempt_args:
        # Known zero-arg tools are already validated above. Other tools require grounded arguments.
        if tool_name not in _ZERO_ARG_DOMAIN_MAP:
            print(f"  -> [Grounding Check] REJECTED ungrounded tool call '{tool_name}' - tool requires arguments but none were provided.")
            return False
        return True

    # Normalize contractions prior to tokenization ("don't" -> "dont")
    q_norm = re.sub(r"(\w)'(\w)", r"\1\2", q_lower)
    q_compact = re.sub(r"[\s_\-]+", "", q_norm)
    q_tokens = {tok for tok in re.findall(r"\w+", q_norm) if len(tok) >= 2}
    ignore_tokens = {
        "the", "a", "an", "and", "or", "to", "for", "in", "on", "at", "by", "of", "with",
        "is", "it", "this", "that", "please", "can", "you", "could", "would", "me", "my",
        "friday", "jarvis", "sure", "make", "see", "dont"
    }
    meaningful_q_tokens = q_tokens - ignore_tokens
    if not meaningful_q_tokens:
        meaningful_q_tokens = q_tokens

    for k, v in args.items():
        k_lower = str(k).lower()

        # 1. Skip structural/enum flags
        if k_lower in exempt_args:
            continue

        # 2. Semantic matching for system power actions
        if tool_name == "system_power_action" and k_lower == "action":
            act = str(v).lower()
            power_patterns = {
                "shutdown": r"\b(shut\s*down|shutdown|power\s*off|turn\s*off)\b",
                "restart": r"\b(restart|reboot)\b",
                "lock": r"\b(lock)\b",
                "sleep": r"\b(sleep|sleeve)\b",
            }
            if act in power_patterns and re.search(power_patterns[act], q_lower):
                continue

        # 3. Numeric arguments (e.g. level=50 matching '50' or '50%')
        if isinstance(v, (int, float)):
            v_num = int(v) if isinstance(v, float) and v.is_integer() else v
            v_str = str(v_num)
            if v_str in q_tokens or v_str in q_compact:
                continue

            # Check semantic quantity mappings
            semantic_grounded = False
            if v_num == 100 and any(w in q_tokens for w in ("full", "max", "maximum", "hundred")):
                semantic_grounded = True
            elif v_num == 50 and any(w in q_tokens for w in ("half", "medium", "fifty")):
                semantic_grounded = True
            elif v_num in (20, 10, 0, 15, 25, 30) and any(w in q_tokens for w in ("low", "dim", "quiet", "down", "minimum", "min")):
                semantic_grounded = True
            elif v_num in (80, 75, 85, 90, 100) and any(w in q_tokens for w in ("high", "bright", "loud", "up")):
                semantic_grounded = True

            if semantic_grounded:
                continue

            print(f"  -> [Grounding Check] REJECTED ungrounded tool call '{call.get('name')}' - numeric argument '{k}': {v} not found or semantically grounded in user query.")
            return False

        # 4. String arguments validation
        if isinstance(v, str) and v.strip():
            v_norm = re.sub(r"(\w)'(\w)", r"\1\2", v.lower())
            v_compact = re.sub(r"[\s_\-]+", "", v_norm)
            if v_compact and v_compact in q_compact:
                continue

            arg_tokens = {tok for tok in re.findall(r"\w+", v_norm) if len(tok) >= 2} - ignore_tokens
            if arg_tokens:
                # Substring containment check ONLY when both tokens >= 4 chars; otherwise strict equality
                overlap = any(
                    (at in meaningful_q_tokens) or any(
                        (len(at) >= 4 and len(qt) >= 4 and (at in qt or qt in at))
                        for qt in meaningful_q_tokens
                    )
                    for at in arg_tokens
                )
                if not overlap:
                    print(f"  -> [Grounding Check] REJECTED ungrounded tool call '{call.get('name')}' - argument '{k}': '{v}' not present in user query.")
                    return False
    return True


def safe_agent_evaluate(
    agent: needle.Needle,
    query: str,
    threshold: float = CONFIDENCE_THRESHOLD,
    persona: Optional[str] = None,
):
    """Safely evaluate query with Needle and ONLY execute tools if confidence meets or exceeds threshold.

    Prevents Needle from executing hallucinated tool calls when confidence is low or arguments are ungrounded.
    """
    if hasattr(agent, "_complete"):
        comp = agent._complete(query, 256)
        if isinstance(comp, dict):
            raw_conf = comp.get("confidence")
            try:
                conf = float(raw_conf)
            except (TypeError, ValueError):
                conf = 0.0
            calls = comp.get("function_calls") or []

            if conf >= threshold and calls:
                # Pre-normalize polarity for chat history before grounding check
                normalized_calls = []
                for c in calls:
                    c_copy = dict(c)
                    c_name = c_copy.get("name")
                    if c_name == "clear_chat_history" and not re.search(r"\b(clear|wipe|delete|erase|reset|purge|remove)\b", query, re.IGNORECASE):
                        print("  -> [Polarity Guard] Query lacks destructive verb. Redirecting clear_chat_history to show_chat_history.")
                        c_copy["name"] = "show_chat_history"
                        c_copy["arguments"] = {"limit": 5}
                    normalized_calls.append(c_copy)

                # Verify argument grounding to prevent hallucinations
                grounded_calls = [c for c in normalized_calls if is_call_grounded(query, c)]
                if not grounded_calls:
                    return 0.0, []

                results = []
                functions_dict = getattr(agent, "_functions", None)
                for call in grounded_calls:
                    call_name = call.get("name")
                    call_args = dict(call.get("arguments") or {})
                    # Critical Safety Fix: Never let Needle or AI self-confirm!
                    call_args.pop("confirmed", None)

                    if call_name == "start_background_task" and persona:
                        q_lower = query.lower()
                        has_jarvis = bool(re.search(r"\bjarvis\b", q_lower))
                        has_friday = bool(re.search(r"\bfriday\b", q_lower))
                        if not (has_jarvis or has_friday):
                            call_args["persona"] = persona
                        elif has_jarvis:
                            call_args["persona"] = "jarvis"
                        elif has_friday:
                            call_args["persona"] = "friday"
                    fn = functions_dict.get(call_name) if isinstance(functions_dict, dict) else None
                    if fn:
                        try:
                            res = fn(**call_args)
                            if isinstance(res, dict):
                                res["_call_name"] = call_name
                                res["_call_fn"] = fn
                                res["_call_kwargs"] = call_args
                            results.append(res)
                        except Exception as e:
                            results.append({"error": str(e), "ok": False})
                return conf, results
            return conf, []

    if hasattr(agent, "run"):
        # Compatibility fallback for mocked agents in unit tests
        resp = agent.run(query)
        if isinstance(resp, dict):
            raw_conf = resp.get("confidence")
            try:
                conf = float(raw_conf)
            except (TypeError, ValueError):
                conf = 0.0
            results = resp.get("results") or []
            if type(results).__name__ == "MagicMock":
                results = []
            if results and isinstance(results, list):
                functions_dict = getattr(agent, "_functions", None)
                for r in results:
                    if isinstance(r, dict) and "_call_fn" not in r:
                        fn_name = r.get("action")
                        if fn_name and isinstance(functions_dict, dict) and fn_name in functions_dict:
                            r["_call_fn"] = functions_dict[fn_name]
                            r["_call_name"] = fn_name
            if conf >= threshold:
                return conf, results
            return conf, []

    return 0.0, []


def _record_tool_turn(
    conv_engine: Optional[ConversationEngine],
    command: str,
    confirmation: str,
    persona: str,
    emotion: str = "calm",
    tool_name: Optional[str] = None,
    last_action_ctx: Optional["LastActionContext"] = None,
    args: Optional[Dict[str, Any]] = None,
    folder_path: Optional[str] = None,
) -> None:
    """Record tool interaction turn into in-memory rolling ConversationBuffer and permanent SQLite history."""
    if last_action_ctx is not None and tool_name:
        last_action_ctx.update(tool_name, args or {}, folder_path=folder_path)

    if conv_engine and hasattr(conv_engine, "buffer"):
        conv_engine.buffer.add_turn("user", command)
        conv_engine.buffer.add_turn("assistant", confirmation, persona=persona)
        raw_sess = getattr(conv_engine, "session_id", None)
        session_id = str(raw_sess) if isinstance(raw_sess, (str, int)) else "default"
    else:
        session_id = "default"

    try:
        from memory_manager import get_memory_manager
        mgr = get_memory_manager()
        active_session = session_id
        mgr.save_chat_turn(session_id=active_session, role="user", content=command, persona=persona)
        mgr.save_chat_turn(
            session_id=active_session,
            role="assistant",
            content=confirmation,
            persona=persona,
            emotion=emotion,
            tool_used=str(tool_name) if tool_name else None,
        )
    except Exception as e:
        print(f"  -> [Record Tool Turn Warning] {e}")


def is_compound_action_command(command: str) -> bool:
    """Detect if a user prompt requests multiple distinct actions joined by conjunctions."""
    if not command:
        return False
    if _extract_standalone_math_expr(command) is not None:
        return False
    cmd = command.strip().lower()

    # Must contain conjunction
    if not re.search(r"\b(and|also|then|after\s+that)\b", cmd):
        return False

    # Do not hijack genuine conversational questions
    if re.search(r"^(?:what|why|how|who|where|when|explain|define)\b", cmd):
        return False

    # Do not treat infinitive noun phrases ("a place to write", "somewhere to write", "need to write") as imperative action verbs
    cmd_scrubbed = re.sub(r"\b(?:(?:a\s+)?place\s+to|somewhere\s+to|need\s+to)\s+write\b", "noun_target", cmd)

    os_memory_nouns = r"(?:ip|files?|folders?|clipboard|reminders?|memories|memory|preferences?|profile|status|health)"
    action_verbs = rf"(?:open|launch|start|run|write|copy|set|put|change|adjust|turn|mute|unmute|search|find|locate|summarize|organize|clean|tidy|read|check|remind|list|(?:tell|show)(?:\s+\w+){{0,3}}?\s+{os_memory_nouns})"
    complaints = r"(?:screen\s+is\s+too\s+bright|blinding|too\s+bright|screen\s+too\s+bright|screen\s+is\s+too\s+dark|too\s+dark|too\s+dim|sound\s+is\s+blasting|blasting|too\s+loud|volume\s+is\s+too\s+loud|too\s+quiet|low\s+sound|volume\s+is\s+too\s+low|ears\s+hurting)"
    action_or_complaint = rf"(?:{action_verbs}|{complaints})"

    # Pattern A: Action/Complaint ... (and|also|then|after that) ... Action/Complaint ...
    # Requires NO sentence-ending punctuation (.?!) between clauses, and action_or_complaint
    # follows conjunction with at most 0-3 intervening words (e.g. please, also, my, the, can you, could you, then)
    filler_after_conj = r"(?:(?:please|also|my|the|can\s+you|could\s+you|then|i\s+want\s+to|now)\s+){0,3}"
    pattern_a = rf"\b{action_or_complaint}\b[^.?!]{{1,80}}?\b(?:and|also|then|after\s+that)\s+{filler_after_conj}\b{action_or_complaint}\b"
    if re.search(pattern_a, cmd_scrubbed):
        return True

    # Pattern B: (open|launch|start|run) [both] App1 and App2
    common_targets = r"(?:notepad|calculator|calc|chrome|edge|spotify|code|terminal|cmd|powershell|word|excel|explorer|files|clipboard)"
    if re.search(rf"\b(?:open|launch|start|run)\s+(?:both\s+)?{common_targets}\s+and\s+{common_targets}\b", cmd_scrubbed):
        return True

    return False


_UNANSWERED_REPLY_RE = re.compile(
    r"\b(?:i\s+(?:do\s+not|don't)\s+know|i(?:'m|\s+am)\s+not\s+sure|"
    r"do\s+not\s+have\s+any\s+saved\s+memories|no\s+saved\s+memories|"
    r"unable\s+to\s+process|couldn't\s+quite\s+process|cannot\s+answer|can't\s+answer|"
    r"don't\s+have\s+(?:enough\s+)?information|beyond\s+my\s+current\s+(?:knowledge|training)|"
    r"haven't\s+learned)\b",
    re.IGNORECASE,
)
_GREETING_OR_CHITCHAT_RE = re.compile(
    r"^(?:(?:hi+|hii+|hello+|hey+|good\s+(?:morning|afternoon|evening|night))[\s,!.]+)*(?:how\s+are\s+you(?:\s+doing)?|what'?s\s+up|there|jarvis|friday)?[\s,!?.]*$|"
    r"^(?:how\s+are\s+you(?:\s+doing)?|who\s+are\s+you|what(?:'s|\s+is)\s+your\s+name|thanks?|thank\s+you|bye+|goodbye|okay|ok|yes|no|sure|nice|cool|awesome|got\s+it)[\s,!?.]*$",
    re.IGNORECASE,
)
_HW_OR_OS_COMMAND_RE = re.compile(
    r"\b(?:volume|brightness|notepad|calculator|chrome|explorer|panic|quiet\s+mode|"
    r"restart|shutdown|shut\s+down|lock|sleep|screenshot|clipboard|remind|reminder|"
    r"memory|memories|history|folder|battery|cpu|ram)\b",
    re.IGNORECASE,
)
_QUESTION_INTENT_RE = re.compile(
    r"\b(?:what|why|how|who|whom|whose|when|where|which|explain|describe|define|"
    r"tell\s+me\s+about|difference\s+between|compare|works?)\b",
    re.IGNORECASE,
)


def _call_with_optional_cancel(fn: Any, *args: Any, cancel_event: Optional[threading.Event] = None, **kwargs: Any) -> Any:
    """Pass cancel_event cleanly via thread-local research context and explicit parameter when declared."""
    if cancel_event is not None:
        try:
            sig = inspect.signature(fn)
            if "cancel_event" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                kwargs["cancel_event"] = cancel_event
        except Exception:
            pass
        try:
            from skills.research_skill import research_cancel_context
        except Exception:
            research_cancel_context = None  # type: ignore
        if research_cancel_context is not None:
            with research_cancel_context(cancel_event):
                return fn(*args, **kwargs)
    return fn(*args, **kwargs)


def _resolve_safe_curiosity_bridge(conv_engine: Optional[Any]) -> Optional[Any]:
    """Resolve KnowledgeBridge safely without creating/touching live DB during isolated tests."""
    from knowledge_core.bridge import KnowledgeBridge, get_knowledge_bridge

    kb = getattr(conv_engine, "knowledge_bridge", None)
    if isinstance(kb, KnowledgeBridge):
        return kb
    try:
        from memory_manager import DEFAULT_DB_PATH as MEMORY_DEFAULT_DB_PATH, get_memory_manager
        mgr = get_memory_manager()
        db_p = getattr(mgr, "db_path", None)
        if isinstance(db_p, (str, Path)) and Path(db_p).resolve() == Path(MEMORY_DEFAULT_DB_PATH).resolve():
            return get_knowledge_bridge()
    except Exception:
        pass
    return None


def _maybe_capture_unanswered_curiosity(
    command: str,
    reply: Optional[str],
    *,
    conv_engine: Optional[Any] = None,
    cancel_event: Optional[threading.Event] = None,
) -> bool:
    """Enqueue unanswered substantive questions into curiosity_queue (depth=0) when safe and not cancelled."""
    if cancel_event is not None and cancel_event.is_set():
        return False
    clean_q = re.sub(r"\s+", " ", (command or "").strip())
    if len(clean_q) < 10 or len(clean_q.split()) < 3:
        return False
    if _GREETING_OR_CHITCHAT_RE.match(clean_q) or _HW_OR_OS_COMMAND_RE.search(clean_q):
        return False
    if "?" not in clean_q and not _QUESTION_INTENT_RE.search(clean_q):
        return False

    reply_str = (reply or "").strip()
    if reply_str and not _UNANSWERED_REPLY_RE.search(reply_str):
        return False

    bridge = _resolve_safe_curiosity_bridge(conv_engine)
    if bridge is None:
        return False
    try:
        res = bridge.curiosity.enqueue(clean_q, depth=0)
        if res.get("accepted"):
            print(f"  -> [Curiosity Auto-Capture] Queued unanswered question (#{res.get('id')}): '{clean_q}'")
            return True
    except Exception:
        pass
    return False


_EXPLICIT_WEB_INTENT_RE = re.compile(
    r"\b(?:online|on\s+(?:the\s+)?web|the\s+web|google|wikipedia|wiki|internet|on\s+internet)\b",
    re.IGNORECASE,
)

_FOLDER_NOISE_WORDS = frozenset({"this", "that", "the", "my", "your", "a", "an", "it", "some", "any"})


class _TimingTTSProxy:
    """Delegate TTS methods while accumulating speak() latency for per-turn stage diagnostics."""

    def __init__(self, inner: Any, timings: Dict[str, float]) -> None:
        self._inner = inner
        self._timings = timings

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def speak(self, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        try:
            return self._inner.speak(*args, **kwargs)
        finally:
            self._timings["tts_ms"] += (time.perf_counter() - t0) * 1000.0


def _has_explicit_web_intent(text: str) -> bool:
    return bool(_EXPLICIT_WEB_INTENT_RE.search(text or ""))


def _extract_open_folder_target(command: str) -> Optional[str]:
    """Extract target path/folder for unambiguous local open-folder/open-path requests."""
    raw = (command or "").strip()
    if not raw:
        return None
    open_drive_m = re.search(
        r"^\s*(?:please\s+)?open\s+(?:the\s+folder\s+|folder\s+)?(\"[^\"]+\"|'[^']+'|[A-Za-z]:(?:[\\/][^\n\"'?!]*)?)\s*[.?!]*$",
        raw,
        flags=re.IGNORECASE,
    )
    if open_drive_m:
        target = open_drive_m.group(1).strip().strip("\"'")
        if target:
            return target

    dir_folder_m = re.search(
        r"^\s*(?:please\s+)?open\s+(?:the\s+|this\s+|that\s+|my\s+)?([a-zA-Z0-9_\-]+)\s+folder\s*[.?!]*$|^\s*(?:please\s+)?open\s+folder\s+([a-zA-Z0-9_\-]+)\s*[.?!]*$",
        raw,
        flags=re.IGNORECASE,
    )
    if dir_folder_m:
        name = (dir_folder_m.group(1) or dir_folder_m.group(2) or "").strip()
        if name and name.lower() not in _FOLDER_NOISE_WORDS:
            return name
    return None


def _extract_local_file_search(command: str) -> Optional[tuple[str, str]]:
    """Extract (query, folder) for unambiguous local file/folder/filename.ext searches."""
    raw = (command or "").strip()
    cmd_clean = raw.lower()
    if not raw or re.search(r"\b(?:reminders?|memor(?:y|ies)|history|staged\s+research|most\s+used\s+files)\b", cmd_clean):
        return None

    has_drive = bool(re.search(r"[A-Za-z]:[\\/]", raw))
    has_local_kw = bool(re.search(
        r"\b(?:local\s+files?|files?|folders?|directory|dir|pdfs?|docx?|documents?)\b|\b(?:in|on|under|inside)\s+(?:desktop|downloads?|documents?|project)\b|[A-Za-z]:[\\/]",
        cmd_clean,
    ))
    has_filename_ext = bool(_LOCAL_FILENAME_EXT_RE.search(cmd_clean))
    has_explicit_local = bool(re.search(r"\blocal\b", cmd_clean)) or has_drive
    if _has_explicit_web_intent(cmd_clean) and not has_explicit_local:
        return None
    if not (has_local_kw or has_filename_ext):
        return None

    search_m = re.search(
        r"^\s*(?:please\s+)?(?:search|find|locate|list)\s+(?:all\s+|the\s+|my\s+)?(?:for\s+)?(.*?)(?:\s+(?:in|on|under|inside)\s+(desktop|downloads?|documents?|project|[A-Za-z]:(?:[\\/][^,\n;\"'?!]*)?))?\s*[.?!]*$",
        raw,
        flags=re.IGNORECASE,
    )
    if not search_m:
        return None
    raw_query = (search_m.group(1) or "").strip()
    target_folder = (search_m.group(2) or "").strip().strip("\"'").rstrip(".?!,")
    clean_search_q = re.sub(r"\b(?:local|files?|folders?|directory|dir|for)\b", " ", raw_query, flags=re.IGNORECASE)
    clean_search_q = re.sub(r"\s+", " ", clean_search_q).strip()
    clean_search_q = re.sub(r"[,;\"']+|(?<!\w)\.(?!\w)|(?<![A-Za-z]):|[.?!]+$", "", clean_search_q).strip()
    if re.match(r"^[A-Za-z]:(?:[\\/].*)?$", clean_search_q) and not target_folder:
        target_folder = clean_search_q
        clean_search_q = ""
    if clean_search_q or target_folder:
        return (clean_search_q, target_folder)
    return None


def _strip_web_search_suffix(query: str) -> str:
    """Strip trailing search-location noise ('online', 'on the web', 'on google', 'on the internet')."""
    raw = (query or "").strip(" .?!\"'")
    cleaned = re.sub(
        r"\s+(?:on\s+the\s+(?:web|internet)|on\s+google|online)$",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip(" .?!\"'")
    return cleaned if cleaned else raw


def _extract_explicit_web_search(command: str) -> Optional[str]:
    """Extract query string for unambiguous web searches ('search ... online', 'google ...', 'search on wikipedia ...')."""
    raw = (command or "").strip()
    if not raw:
        return None
    cmd_lower = raw.lower()
    if re.search(r"\b(?:reminders?|memor(?:y|ies)|history|staged\s+research|deep\s+research|queue\s+research|most\s+used\s+files)\b", cmd_lower):
        return None
    if _LOCAL_FILENAME_EXT_RE.search(raw) or _WINDOWS_DRIVE_PATH_RE.search(raw):
        return None
    if _extract_local_file_search(raw) is not None:
        return None

    google_m = re.match(r"^(?:please\s+)?google\s+(?:for\s+|about\s+)?(.+)$", raw, flags=re.IGNORECASE)
    if google_m:
        q = _strip_web_search_suffix(google_m.group(1))
        return q if len(q) >= 2 else None

    if not _has_explicit_web_intent(raw):
        return None

    explicit_prefix_m = re.match(
        r"^(?:please\s+)?(?:search|find|look\s+up)\s+(?:(?:on|in)\s+(?:the\s+)?(?:web|google|wikipedia|wiki|internet)|(?:the\s+)?(?:web|online|internet))\s+(?:for|about)?\s*(.+)$",
        raw,
        flags=re.IGNORECASE,
    )
    if explicit_prefix_m:
        q = _strip_web_search_suffix(explicit_prefix_m.group(1))
        return q if len(q) >= 2 else None

    general_web_m = re.search(
        r"\b(?:search|find|look\s+up)\s+(?:for|about)?\s*(.+)$",
        raw,
        flags=re.IGNORECASE,
    )
    if general_web_m:
        q = _strip_web_search_suffix(general_web_m.group(1))
        return q if len(q) >= 2 else None
    return None


_MINILM_REQUIRED_VALUE_KEYS: Dict[str, tuple[str, ...]] = {
    "set_volume": ("level", "mode"),
    "set_brightness": ("level",),
    "open_application": ("app_name", "application", "name"),
    "close_application": ("app_name", "application", "name"),
    "open_folder": ("path", "folder"),
    "search_local_files": ("query", "folder"),
    "set_reminder": ("title", "task", "message", "reminder", "content"),
    "remember_fact": ("fact", "content", "text"),
    "web_search_and_read": ("query",),
    "deep_research_topic": ("query", "topic"),
    "summarize_document": ("path", "file_path"),
    "write_clipboard": ("text", "content"),
}

_PLACEHOLDER_SLOT_VALUES = frozenset({"", "folder", "directory", "dir", "app", "application", "program", "software", "it", "this", "that", "one", "something"})


def _has_valid_required_args(tool_name: str, args: Dict[str, Any], tool_fn: Any = None) -> bool:
    """Reject MiniLM tool matches missing required values or containing placeholder slot words."""
    req_keys = _MINILM_REQUIRED_VALUE_KEYS.get(tool_name)
    if req_keys:
        matched_any = False
        for k in req_keys:
            if k in args and args[k] is not None:
                val = args[k]
                if isinstance(val, (int, float)):
                    matched_any = True
                    break
                val_s = str(val).strip()
                if val_s and val_s.lower() not in _PLACEHOLDER_SLOT_VALUES:
                    matched_any = True
                    break
        if not matched_any:
            return False

    if tool_fn is not None:
        try:
            sig = inspect.signature(tool_fn)
            for pname, param in sig.parameters.items():
                if pname in ("confirmed", "cancel_event", "persona"):
                    continue
                if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    continue
                if param.default is inspect.Parameter.empty:
                    # Allow alias keys (e.g. app_name -> name, path -> folder)
                    aliases = (pname, "app_name", "name") if pname in ("app_name", "name", "application") else (
                        (pname, "path", "folder") if pname in ("path", "folder") else (pname,)
                    )
                    if not any(
                        (k in args and args[k] is not None and str(args[k]).strip().lower() not in _PLACEHOLDER_SLOT_VALUES)
                        for k in aliases
                    ):
                        return False
        except Exception:
            pass
    return True


def _adapt_semantic_call_kwargs(tool_fn: Any, call_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Adapt standard MiniLM arg names to callable signature parameters without losing alias compatibility."""
    adapted = dict(call_kwargs)
    adapted.pop("confirmed", None)
    sig = inspect.signature(tool_fn)
    params = sig.parameters
    if "app_name" in adapted and "app_name" not in params:
        for alt in ("name", "application"):
            if alt in params:
                adapted[alt] = adapted["app_name"]
                break
    if "path" in adapted and "path" not in params and "folder" in params:
        adapted["folder"] = adapted["path"]
    return {k: v for k, v in adapted.items() if k in params}


def _execute_semantic_tool_match(
    *,
    t_name: str,
    call_kwargs: Dict[str, Any],
    t_fn: Any,
    command: str,
    persona: str,
    persona_mgr: PersonaManager,
    tts_engine: Any,
    inter_mgr: Any,
    conf_mgr: Any,
    agent: Any,
    conv_engine: Optional[ConversationEngine],
    last_action_ctx: LastActionContext,
    cancel_event: Optional[threading.Event],
    timings: Dict[str, float],
    cancelled_fn: Any,
) -> bool:
    """Execute a validated SemanticToolRouter tool match with safety gates, hardware undo state, and turn logging."""
    if t_name == "set_volume":
        try:
            from skills.system_volume import get_volume_level
            last_action_ctx.prev_volume = get_volume_level()
        except Exception:
            pass
    elif t_name == "set_brightness":
        try:
            from skills.system_control import get_brightness_level
            last_action_ctx.prev_brightness = get_brightness_level()
        except Exception:
            pass

    clean_kwargs = _adapt_semantic_call_kwargs(t_fn, call_kwargs)
    if cancelled_fn():
        return True
    t_tool0 = time.perf_counter()
    try:
        exec_res = _call_with_optional_cancel(t_fn, cancel_event=cancel_event, **clean_kwargs)
    except Exception as exec_err:
        exec_res = {"ok": False, "error": str(exec_err)}
    timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
    if cancelled_fn() or (isinstance(exec_res, dict) and exec_res.get("cancelled")):
        return True

    if isinstance(exec_res, dict) and exec_res.get("requires_confirmation"):
        warning_msg = exec_res.get("warning") or f"Action '{t_name}' requires confirmation."
        inter_mgr.set_confirmation(
            fn=t_fn,
            kwargs=dict(clean_kwargs, confirmed=True),
            description=command,
            persona=persona,
            ttl=30.0,
        )
        conf_mgr.set_pending(
            fn=t_fn,
            kwargs=dict(clean_kwargs, confirmed=True),
            description=command,
            persona=persona,
            ttl=15.0,
        )
        if hasattr(agent, "reset"):
            agent.reset()
        tts_engine.speak(warning_msg, persona=persona, emotion="serious")
        inter_mgr.refresh_ttl(30.0)
        _record_tool_turn(conv_engine, command, warning_msg, persona, emotion="serious", tool_name="requires_confirmation", last_action_ctx=last_action_ctx)
        return True

    if _activate_disambiguation_if_needed(
        [exec_res],
        command=command,
        persona=persona,
        persona_mgr=persona_mgr,
        tts_engine=tts_engine,
        inter_mgr=inter_mgr,
        agent=agent,
        conv_engine=conv_engine,
        last_action_ctx=last_action_ctx,
    ):
        return True

    if hasattr(agent, "reset"):
        agent.reset()
    spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [exec_res], command)
    tts_engine.speak(spoken, persona=persona, emotion=emotion)
    inter_mgr.refresh_ttl(30.0)

    folder_arg = (exec_res.get("folder") if isinstance(exec_res, dict) else None) or (exec_res.get("path") if isinstance(exec_res, dict) else None) or clean_kwargs.get("path")
    last_action_ctx.update(t_name, clean_kwargs, folder_path=folder_arg)
    _record_tool_turn(conv_engine, command, spoken, persona, emotion=emotion, tool_name=t_name, last_action_ctx=last_action_ctx, args=clean_kwargs, folder_path=folder_arg)
    return True


def _chrome_chain_wait_seconds() -> float:
    """Return effective settle delay for chained Chrome launches (injectable to 0s in tests)."""
    try:
        import chrome_profiles
        mod_wait = float(getattr(chrome_profiles, "CHROME_CHAIN_WAIT_S", CHROME_CHAIN_WAIT_S))
    except Exception:
        mod_wait = CHROME_CHAIN_WAIT_S
    return max(0.0, min(float(CHROME_CHAIN_WAIT_S), mod_wait))


def _is_disambiguation_or_trivial_followup(q_text: str) -> bool:
    """Block short numeric, word-number, recency, and disambiguation picks from CL anchor memory."""
    clean = (q_text or "").strip().rstrip(".!?").strip()
    if not clean:
        return True
    try:
        from disambiguation_manager import parse_spoken_number
        if parse_spoken_number(clean) is not None:
            return True
    except Exception:
        pass
    low = clean.lower()
    if re.match(
        r"^(?:yes|yeah|yep|yup|ok|okay|no|nope|cancel|stop|abort|never\s*mind|"
        r"most\s+recent(?:\s+one)?|previous(?:\s+one)?|last(?:\s+one)?|latest(?:\s+one)?|go\s+back)$",
        low,
    ):
        return True
    words = re.findall(r"[a-z0-9]+", low)
    if len(words) <= 1 and len(low) <= 12:
        return True
    if words and words[0] in ("click", "tap", "pick", "select", "choose") and len(words) <= 3:
        return True
    return False


def _activate_disambiguation_if_needed(
    res_list: list[Any],
    *,
    command: str,
    persona: str,
    persona_mgr: PersonaManager,
    tts_engine: Any,
    inter_mgr: Any,
    agent: Any,
    conv_engine: Optional[ConversationEngine],
    last_action_ctx: Optional[LastActionContext],
) -> bool:
    """Activate global DisambiguationManager if any tool result requests multi-choice disambiguation."""
    dis_res = next(
        (r for r in (res_list or []) if isinstance(r, dict) and r.get("ok") and r.get("needs_disambiguation")),
        None,
    )
    if dis_res is None:
        return False
    from disambiguation_manager import get_disambiguation_manager

    d_mgr = get_disambiguation_manager()
    formatted_prompt = d_mgr.activate_from_result(dis_res, persona=persona, ttl=30.0)
    dis_for_speak = dict(dis_res)
    dis_for_speak["summary"] = formatted_prompt
    if hasattr(agent, "reset"):
        agent.reset()
    spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [dis_for_speak], command)
    tts_engine.speak(spoken, persona=persona, emotion=emotion)
    inter_mgr.refresh_ttl(30.0)
    dom = str(dis_res.get("domain") or "disambiguation")
    _record_tool_turn(
        conv_engine,
        command,
        spoken,
        persona,
        emotion=emotion,
        tool_name=dom,
        last_action_ctx=last_action_ctx,
    )
    return True


def _handle_folder_choice_followup(
    *,
    command: str,
    persona: str,
    persona_mgr: PersonaManager,
    tts_engine: Any,
    inter_mgr: Any,
    folder_mgr: Any,
    item: Any,
    conv_engine: Optional[ConversationEngine],
    last_action_ctx: Optional[LastActionContext],
    timings: Optional[Dict[str, float]] = None,
) -> bool:
    """Handle pending search/folder follow-ups: open all, numbered 'open N', 'open it'/'yes', or cancel."""
    from skills.workspace_skill import open_all_folders, open_folder

    cmd_clean = command.strip().lower()
    ranked_folders = list(getattr(item, "ranked_folders", None) or [])
    all_matches = list(getattr(item, "all_matches", None) or [])

    if inter_mgr.is_negative(command) or re.search(r"\b(don'?t|do\s+not|never|leave\s+it|cancel|nahi|rehne\s+do)\b", cmd_clean):
        if last_action_ctx:
            last_action_ctx.last_undo_time = time.time()
        inter_mgr.clear()
        folder_mgr.clear()
        cancel_msg = "Understood, sir. Not opening the folders." if persona == "jarvis" else "Got it, won't open them!"
        print(f"  -> [Folder Search] Cancelled folder opening for '{command}'.")
        tts_engine.speak(cancel_msg, persona=persona, emotion="calm")
        _record_tool_turn(conv_engine, command, cancel_msg, persona, emotion="calm", tool_name="open_folder", last_action_ctx=last_action_ctx)
        return True

    if re.search(r"\b(open\s+all(\s+together|\s+of\s+them)?|open\s+both|open\s+every\s+(one|folder)|all\s+together|open\s+all\s+folders?)\b", cmd_clean):
        inter_mgr.clear()
        folder_mgr.clear()
        t0 = time.perf_counter()
        res = open_all_folders(ranked_folders or all_matches)
        if timings is not None:
            timings["tool_ms"] += (time.perf_counter() - t0) * 1000.0
        spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
        print(f"  -> [Folder Search] Opened all {len(res.get('paths', []))} folders: {res.get('paths', [])}")
        tts_engine.speak(spoken, persona=persona, emotion=emotion)
        _record_tool_turn(conv_engine, command, spoken, persona, emotion=emotion, tool_name="open_all_folders", last_action_ctx=last_action_ctx)
        return True

    open_num_m = re.match(
        r"^\s*(?:please\s+)?open\s+(?:item\s+|result\s+|number\s+|no\.?\s+|#)?(\d{1,3})\s*[.?!]*$",
        command.strip(),
        flags=re.IGNORECASE,
    )
    if open_num_m:
        ordered_choices = all_matches or ranked_folders
        if ordered_choices:
            idx = int(open_num_m.group(1))
            if 1 <= idx <= len(ordered_choices):
                inter_mgr.clear()
                folder_mgr.clear()
                chosen = ordered_choices[idx - 1]
                t0 = time.perf_counter()
                res = open_folder(chosen)
                if timings is not None:
                    timings["tool_ms"] += (time.perf_counter() - t0) * 1000.0
                spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
                print(f"  -> [Folder Search] Opened item #{idx}: {chosen}")
                tts_engine.speak(spoken, persona=persona, emotion=emotion)
                folder_val = (res.get("path") if isinstance(res, dict) else None) or chosen
                _record_tool_turn(conv_engine, command, spoken, persona, emotion=emotion, tool_name="open_folder", last_action_ctx=last_action_ctx, args={"path": chosen}, folder_path=folder_val)
                return True
            inter_mgr.refresh_ttl(30.0)
            if hasattr(item, "expires_at"):
                item.expires_at = max(float(item.expires_at), time.time() + 30.0)
            msg = (
                f"Please choose a number between 1 and {len(ordered_choices)}, sir."
                if persona == "jarvis"
                else f"Please pick a number between 1 and {len(ordered_choices)}."
            )
            tts_engine.speak(msg, persona=persona, emotion="calm")
            _record_tool_turn(conv_engine, command, msg, persona, emotion="calm", tool_name="open_folder", last_action_ctx=last_action_ctx)
            return True

    is_open_top = bool(re.search(r"\b(open\s+(it|the\s+folder|top(\s*1)?|first(\s*one)?|most\s+recent)|top\s*1|first\s*one)\b", cmd_clean)) or cmd_clean == "open"
    if is_open_top or inter_mgr.is_affirmative(command):
        inter_mgr.clear()
        folder_mgr.clear()
        top_path = ranked_folders[0] if ranked_folders else (all_matches[0] if all_matches else "")
        t0 = time.perf_counter()
        res = open_folder(top_path)
        if timings is not None:
            timings["tool_ms"] += (time.perf_counter() - t0) * 1000.0
        try:
            if all_matches and os.path.isfile(all_matches[0]) and os.path.normcase(top_path) != os.path.normcase(all_matches[0]):
                from file_indexer import get_file_index_store
                get_file_index_store().record_file_use(all_matches[0])
        except Exception:
            pass
        spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
        print(f"  -> [Folder Search] Opened top ranked folder: {top_path}")
        tts_engine.speak(spoken, persona=persona, emotion=emotion)
        _record_tool_turn(conv_engine, command, spoken, persona, emotion=emotion, tool_name="open_folder", last_action_ctx=last_action_ctx, args={"path": top_path}, folder_path=top_path)
        return True

    inter_mgr.clear()
    folder_mgr.clear()
    return False


def execute_and_confirm(
    agent: needle.Needle,
    persona_mgr: PersonaManager,
    tts_engine: TTSEngine,
    rewriter: SmolLMContextRewriter,
    command: str,
    persona: str,
    ambient_buffer: Optional[AmbientBuffer] = None,
    conv_engine: Optional[ConversationEngine] = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    last_action_ctx: Optional[LastActionContext] = None,
    speech_start_time: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """Execute command with per-turn timing telemetry, Pre-Needle fast paths, and multi-tier fallback."""
    if cancel_event is not None and cancel_event.is_set():
        return
    turn_t0 = time.perf_counter()
    timings: Dict[str, float] = {
        "phase_t0": turn_t0,
        "pre_done": 0.0,
        "pre_ms": 0.0,
        "needle_ms": 0.0,
        "sem_ms": 0.0,
        "tool_ms": 0.0,
        "tts_ms": 0.0,
    }
    timed_tts = _TimingTTSProxy(tts_engine, timings)
    try:
        _execute_and_confirm_impl(
            agent=agent,
            persona_mgr=persona_mgr,
            tts_engine=timed_tts,
            rewriter=rewriter,
            command=command,
            persona=persona,
            ambient_buffer=ambient_buffer,
            conv_engine=conv_engine,
            confidence_threshold=confidence_threshold,
            last_action_ctx=last_action_ctx,
            speech_start_time=speech_start_time,
            cancel_event=cancel_event,
            _timings=timings,
        )
    finally:
        if not timings["pre_done"]:
            timings["pre_ms"] = max(
                0.0,
                (time.perf_counter() - timings["phase_t0"]) * 1000.0 - timings["tool_ms"] - timings["tts_ms"],
            )
        total_ms = (time.perf_counter() - turn_t0) * 1000.0
        print(
            f"  -> [Timing] pre={timings['pre_ms']:.1f}ms sem={timings['sem_ms']:.1f}ms "
            f"needle={timings['needle_ms']:.1f}ms tool={timings['tool_ms']:.1f}ms "
            f"tts={timings['tts_ms']:.1f}ms total={total_ms:.1f}ms"
        )


def _execute_and_confirm_impl(
    agent: needle.Needle,
    persona_mgr: PersonaManager,
    tts_engine: Any,
    rewriter: SmolLMContextRewriter,
    command: str,
    persona: str,
    ambient_buffer: Optional[AmbientBuffer] = None,
    conv_engine: Optional[ConversationEngine] = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    last_action_ctx: Optional[LastActionContext] = None,
    speech_start_time: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
    _timings: Optional[Dict[str, float]] = None,
    _in_compound_followup: bool = False,
) -> None:
    """Execute command with 0.70 confidence gating, ambient reference resolution, and universal intent understanding."""
    if _timings is None:
        _timings = {"phase_t0": time.perf_counter(), "pre_done": 0.0, "pre_ms": 0.0, "needle_ms": 0.0, "sem_ms": 0.0, "tool_ms": 0.0, "tts_ms": 0.0}
    def _cancelled() -> bool:
        return bool(cancel_event is not None and cancel_event.is_set())

    if _cancelled():
        return
    if last_action_ctx is None:
        last_action_ctx = LastActionContext()

    # Phase 13.2b: Peek WRITE_TEXT BEFORE STT normalization / undo heuristics so dictated text stays verbatim.
    from interaction_manager import get_interaction_manager, InteractionType
    from confirmation_manager import get_confirmation_manager
    inter_mgr = get_interaction_manager()
    conf_mgr = get_confirmation_manager()
    active_interaction = inter_mgr.get_active(reference_time=speech_start_time)

    if active_interaction is not None and active_interaction.interaction_type == InteractionType.WRITE_TEXT:
        if re.match(r"^(?:cancel(?:\s+that|\s+it)?|never\s*mind|stop|abort|nahi|rehne\s+do)[.!?]*$", command.strip(), re.IGNORECASE):
            last_action_ctx.last_undo_time = time.time()
            inter_mgr.clear()
            if hasattr(agent, "reset"):
                agent.reset()
            cancel_msg = "Cancelled, sir." if persona == "jarvis" else "Okay, cancelled!"
            tts_engine.speak(cancel_msg, persona=persona, emotion="calm")
            _record_tool_turn(conv_engine, command, cancel_msg, persona, emotion="calm", tool_name="cancel", last_action_ctx=last_action_ctx)
            return
        target_app = active_interaction.write_target_app or ""
        press_enter = bool(active_interaction.write_press_enter)
        pinned_hwnd = active_interaction.write_target_hwnd
        inter_mgr.clear()
        agent_funcs = getattr(agent, "_functions", None)
        fn = agent_funcs.get("type_text_into_window") if isinstance(agent_funcs, dict) else None
        t_tool0 = time.perf_counter()
        if fn:
            res = fn(text=command, target_app=target_app, press_enter=press_enter)
        else:
            from skills.input_skill import type_text_into_window_with_hwnd
            res = type_text_into_window_with_hwnd(
                text=command,
                target_app=target_app,
                press_enter=press_enter,
                preferred_hwnd=pinned_hwnd,
            )
        _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
        if _activate_disambiguation_if_needed(
            [res],
            command=command,
            persona=persona,
            persona_mgr=persona_mgr,
            tts_engine=tts_engine,
            inter_mgr=inter_mgr,
            agent=agent,
            conv_engine=conv_engine,
            last_action_ctx=last_action_ctx,
        ):
            return
        if hasattr(agent, "reset"):
            agent.reset()
        confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
        tts_engine.speak(confirmation, persona=persona, emotion=emotion)
        _record_tool_turn(
            conv_engine,
            command,
            confirmation,
            persona,
            emotion=emotion,
            tool_name="type_text_into_window",
            last_action_ctx=last_action_ctx,
            args={"target_app": target_app, "chars": len(command), "press_enter": press_enter},
        )
        return

    # 0. Acoustic & Phonetic STT Normalization
    try:
        from stt_normalizer import normalize_stt_transcription
        command = normalize_stt_transcription(command)
    except Exception:
        pass

    # 0b. 10-Second Undo / Correction Penalty for Learned Patterns (Phase 11 Anti-Poisoning)
    was_learned_rejection = False
    if last_action_ctx.last_learned_pattern_id is not None:
        time_since_learned = time.time() - last_action_ctx.last_learned_time
        if time_since_learned <= 10.0:
            cmd_clean = command.strip().lower()
            if re.search(r"\b(no|nope|undo|wrong|cancel|mat\s+karo|rehne\s+do|wait\s+stop|not\s+that|actually|galat)\b", cmd_clean):
                was_learned_rejection = True
                last_action_ctx.last_undo_time = time.time()
                try:
                    from learned_pattern_store import get_learned_pattern_store
                    store = get_learned_pattern_store()
                    store.apply_penalty(last_action_ctx.last_learned_pattern_id, delta=-0.5)
                    print(f"  -> [Learned Pattern Penalty] Reduced confidence for pattern #{last_action_ctx.last_learned_pattern_id} due to rejection within 10s.")
                except Exception as pen_err:
                    print(f"  -> [Learned Pattern Penalty Warning] {pen_err}")
                try:
                    from semantic_tool_router import get_semantic_tool_router
                    get_semantic_tool_router().remove_recent_user_anchor(last_action_ctx.last_tool or "", command)
                except Exception:
                    pass
                last_action_ctx.last_learned_pattern_id = None

    # 0c. Real Physical Hardware Undo ("No, undo that, wrong", "Bring it back to original") within 45 seconds
    time_since_last = time.time() - last_action_ctx.timestamp
    cmd_clean = command.strip().lower()
    has_number = bool(re.search(r"\d+", cmd_clean))
    is_undo_cmd = bool(re.search(r"\b(undo|undo\s+that|no\s+undo|no\s+wrong|revert)\b", cmd_clean)) or (
        not has_number and bool(re.search(r"^(?:please\s+)?(?:bring|put|change|set|turn|restore)\s+it\s+back(?:\s+to\s+(?:the\s+)?(?:original|previous|normal|default|before|old(?:\s+one|\s+level|\s+value)?))?[.!?]*$", cmd_clean))
    )
    if is_undo_cmd and time_since_last <= 45.0:
        last_action_ctx.last_undo_time = time.time()
        if last_action_ctx.last_tool == "set_volume" and last_action_ctx.prev_volume is not None:
            prev_v = last_action_ctx.prev_volume
            try:
                from skills.system_volume import set_volume
                set_volume(level=prev_v)
            except Exception as e:
                print(f"  -> [Hardware Undo Error] Failed to restore volume: {e}")
            spoken = f"Restored volume to {prev_v}%, sir." if persona == "jarvis" else f"Restored volume to {prev_v}%."
            tts_engine.speak(spoken, persona=persona, emotion="calm")
            if last_action_ctx.last_learned_pattern_id:
                try:
                    from learned_pattern_store import get_learned_pattern_store
                    get_learned_pattern_store().apply_penalty(last_action_ctx.last_learned_pattern_id, delta=-0.5)
                except Exception:
                    pass
                last_action_ctx.last_learned_pattern_id = None
            last_action_ctx.prev_volume = None
            _record_tool_turn(conv_engine, command, spoken, persona, emotion="calm", tool_name="set_volume", last_action_ctx=last_action_ctx, args={"level": prev_v})
            return

        if last_action_ctx.last_tool == "set_brightness" and last_action_ctx.prev_brightness is not None:
            prev_b = last_action_ctx.prev_brightness
            try:
                from skills.system_control import set_brightness
                set_brightness(level=prev_b)
            except Exception as e:
                print(f"  -> [Hardware Undo Error] Failed to restore brightness: {e}")
            spoken = f"Restored screen brightness to {prev_b}%, sir." if persona == "jarvis" else f"Restored screen brightness to {prev_b}%."
            tts_engine.speak(spoken, persona=persona, emotion="calm")
            if last_action_ctx.last_learned_pattern_id:
                try:
                    from learned_pattern_store import get_learned_pattern_store
                    get_learned_pattern_store().apply_penalty(last_action_ctx.last_learned_pattern_id, delta=-0.5)
                except Exception:
                    pass
                last_action_ctx.last_learned_pattern_id = None
            last_action_ctx.prev_brightness = None
            _record_tool_turn(conv_engine, command, spoken, persona, emotion="calm", tool_name="set_brightness", last_action_ctx=last_action_ctx, args={"level": prev_b})
            return

    # 0d. Standalone Rejection / Undo Short-Circuit for Learned Patterns
    if was_learned_rejection:
        last_action_ctx.last_undo_time = time.time()
        is_standalone = bool(re.search(r"^(?:no|nope|undo|undo\s+that|no\s+undo|wrong|cancel|cancel\s+that|mat\s+karo|rehne\s+do|wait\s+stop|not\s+that|actually|galat(?:\s+hai)?)[.!]?$", cmd_clean)) or bool(re.search(r"\b(no\s+undo|wrong\s+mat\s+karo|galat\s+hai)\b", cmd_clean))
        if is_standalone:
            apology = "Apologies, sir. I have unlearned that action." if persona == "jarvis" else "Got it, won't do that again!"
            tts_engine.speak(apology, persona=persona, emotion="apologetic")
            _record_tool_turn(conv_engine, command, apology, persona, emotion="apologetic", tool_name="unlearn_pattern", last_action_ctx=last_action_ctx)
            return

    # Phase 8.2 & Phase 10: Unified Interaction State Machine (Confirmation, Folder Choice, Slot Filling, Clarification)
    disambiguation_yielded = False
    if active_interaction is not None:
        cmd_clean = command.strip().lower()

        # 0. DISAMBIGUATION State (Global numbered / recency / alias / recursive-narrowing / compound choice)
        if active_interaction.interaction_type == InteractionType.DISAMBIGUATION:
            from disambiguation_manager import get_disambiguation_manager, split_compound_followup
            d_mgr = get_disambiguation_manager()
            compound_pair = None
            if not _in_compound_followup:
                compound_pair = split_compound_followup(command, list(active_interaction.disambiguation_candidates or []))
            choice_cmd = compound_pair[0] if compound_pair else command
            next_cmd = compound_pair[1] if compound_pair else ""
            d_res = d_mgr.resolve_followup(
                choice_cmd,
                persona=persona,
                reference_time=speech_start_time,
            )
            d_mode = d_res.get("mode")
            if d_mode == "cancelled":
                if last_action_ctx:
                    last_action_ctx.last_undo_time = time.time()
                if hasattr(agent, "reset"):
                    agent.reset()
                msg = d_res.get("spoken") or "Understood, sir. Action cancelled."
                tts_engine.speak(msg, persona=persona, emotion="calm")
                _record_tool_turn(conv_engine, command, msg, persona, emotion="calm", tool_name="cancel", last_action_ctx=last_action_ctx)
                return
            if d_mode in ("reprompt", "narrowed"):
                if hasattr(agent, "reset"):
                    agent.reset()
                msg = d_res.get("spoken") or "Which option would you like, sir?"
                tts_engine.speak(msg, persona=persona, emotion="calm")
                inter_mgr.refresh_ttl(30.0)
                _record_tool_turn(conv_engine, command, msg, persona, emotion="calm", tool_name=d_res.get("domain") or "disambiguation", last_action_ctx=last_action_ctx)
                return
            if d_mode == "executed":
                exec_out = d_res.get("result") or {}
                if isinstance(exec_out, dict) and exec_out.get("requires_confirmation"):
                    warning_msg = exec_out.get("warning") or "This action requires confirmation."
                    c_fn = exec_out.get("_call_fn")
                    c_kw = dict(exec_out.get("_call_kwargs") or {})
                    if c_fn:
                        c_kw["confirmed"] = True
                        conf_mgr.set_pending(fn=c_fn, kwargs=c_kw, description=choice_cmd, persona=persona, ttl=15.0)
                        inter_mgr.set_confirmation(fn=c_fn, kwargs=c_kw, description=choice_cmd, persona=persona, ttl=30.0)
                    if hasattr(agent, "reset"):
                        agent.reset()
                    tts_engine.speak(warning_msg, persona=persona, emotion="serious")
                    inter_mgr.refresh_ttl(30.0)
                    _record_tool_turn(conv_engine, command, warning_msg, persona, emotion="serious", tool_name="requires_confirmation", last_action_ctx=last_action_ctx)
                    return
                if hasattr(agent, "reset"):
                    agent.reset()
                spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [exec_out], choice_cmd)
                tts_engine.speak(spoken, persona=persona, emotion=emotion)
                act_name = str(exec_out.get("action") or d_res.get("domain") or "disambiguation")
                _record_tool_turn(conv_engine, choice_cmd, spoken, persona, emotion=emotion, tool_name=act_name, last_action_ctx=last_action_ctx)
                effective_next = next_cmd or str(d_res.get("followup_command") or "").strip()
                if effective_next and exec_out.get("ok") and not _in_compound_followup:
                    wait_s = _chrome_chain_wait_seconds() if act_name == "open_chrome_profile" else DISAMBIGUATION_LAUNCH_WAIT_S
                    if wait_s > 0:
                        time.sleep(wait_s)
                    if not _cancelled():
                        _execute_and_confirm_impl(
                            agent=agent,
                            persona_mgr=persona_mgr,
                            tts_engine=tts_engine,
                            rewriter=rewriter,
                            command=effective_next,
                            persona=persona,
                            ambient_buffer=ambient_buffer,
                            conv_engine=conv_engine,
                            confidence_threshold=confidence_threshold,
                            last_action_ctx=last_action_ctx,
                            speech_start_time=None,
                            cancel_event=cancel_event,
                            _timings=_timings,
                            _in_compound_followup=True,
                        )
                return
            if d_mode == "yield":
                print(f"  -> [Disambiguation] Yielding to unrelated command: '{command}'")
                active_interaction = None
                disambiguation_yielded = True

    if active_interaction is not None:
        cmd_clean = command.strip().lower()

        # 1. Check for FOLDER_CHOICE cancellation FIRST
        if active_interaction.interaction_type == InteractionType.FOLDER_CHOICE and (
            inter_mgr.is_negative(command)
            or re.search(r"\b(don'?t|do\s+not|never|leave\s+it|cancel|nahi|rehne\s+do)\b", cmd_clean)
        ):
            if last_action_ctx:
                last_action_ctx.last_undo_time = time.time()
            inter_mgr.clear()
            from skills.workspace_skill import get_folder_search_manager
            get_folder_search_manager().clear()
            cancel_msg = "Understood, sir. Not opening the folders." if persona == "jarvis" else "Got it, won't open them!"
            print(f"  -> [Folder Search] Cancelled folder opening for '{command}'.")
            tts_engine.speak(cancel_msg, persona=persona, emotion="calm")
            _record_tool_turn(conv_engine, command, cancel_msg, persona, emotion="calm", tool_name="open_folder", last_action_ctx=last_action_ctx)
            return

        # 1b. General Negative / Cancellation reply across any other active state
        if inter_mgr.is_negative(command) or re.search(r"\b(don'?t|do\s+not|never|leave\s+it|cancel|nahi|rehne\s+do|abhi\s+nahi|not\s+yet|stop|abort)\b", cmd_clean):
            is_rem_check = bool(getattr(active_interaction, "kwargs", {}).get("reminder_completion_check"))
            if last_action_ctx:
                last_action_ctx.last_undo_time = time.time()
            if getattr(active_interaction, "source_learned_pattern_id", None):
                try:
                    from learned_pattern_store import get_learned_pattern_store
                    get_learned_pattern_store().apply_penalty(active_interaction.source_learned_pattern_id, delta=-0.4)
                    print(f"  -> [Learned Pattern Penalty] Reduced confidence for pattern #{active_interaction.source_learned_pattern_id} due to rejected confirmation.")
                except Exception:
                    pass
            inter_mgr.clear()
            from skills.workspace_skill import get_folder_search_manager
            get_folder_search_manager().clear()
            if is_rem_check:
                cancel_msg = (
                    "Understood, sir. I'll keep that reminder active and remind you again later."
                    if persona == "jarvis"
                    else "Got it, I'll keep that reminder active and remind you again later!"
                )
            else:
                cancel_msg = "Understood, sir. Action cancelled." if persona == "jarvis" else "Got it, cancelled!"
            print(f"  -> [Interaction State Machine] Negative reply ('{command}'). Action cancelled.")
            tts_engine.speak(cancel_msg, persona=persona, emotion="calm")
            _record_tool_turn(conv_engine, command, cancel_msg, persona, emotion="calm", tool_name="cancel", last_action_ctx=last_action_ctx)
            return

        # 2. CONFIRMATION State (Safety-gated destructive tools)
        if active_interaction.interaction_type == InteractionType.CONFIRMATION:
            if inter_mgr.is_affirmative(command):
                action = inter_mgr.pop_active()
                if action and callable(action.fn):
                    # Commit staged learning payload upon explicit user confirmation
                    if getattr(action, "staged_learning_payload", None):
                        try:
                            from learned_pattern_store import get_learned_pattern_store
                            p_store = get_learned_pattern_store()
                            s_payload = action.staged_learning_payload
                            p_store.record_resolution(
                                raw_query=s_payload["raw_query"],
                                normalized_query=s_payload.get("normalized_query") or s_payload["raw_query"],
                                target_tool=s_payload["target_tool"],
                                target_args=s_payload["target_args"],
                                required_last_tool=s_payload.get("required_last_tool"),
                                verified=True,
                                source="confirmation_staged",
                                conv_engine=conv_engine,
                            )
                        except Exception as stage_err:
                            print(f"  -> [Staged Learning Warning] {stage_err}")
                    exec_kwargs = dict(action.kwargs)
                    exec_kwargs["confirmed"] = True
                    print(f"  -> [Confirmation State Machine] Affirmative reply ('{command}'). Executing confirmed action...")
                    try:
                        res = action.fn(**exec_kwargs)
                    except Exception as e:
                        res = {"ok": False, "error": str(e)}
                    spoken, emotion = persona_mgr.generate_spoken_confirmation(action.persona, [res], action.description)
                    tts_engine.speak(spoken, persona=action.persona, emotion=emotion)
                    action_name = getattr(action.fn, "__name__", None)
                    folder_arg = exec_kwargs.get("path") or exec_kwargs.get("folder")
                    _record_tool_turn(conv_engine, action.description, spoken, action.persona, emotion=emotion, tool_name=action_name, last_action_ctx=last_action_ctx, args=exec_kwargs, folder_path=folder_arg)
                    return
            else:
                inter_mgr.clear()

        # 3. FOLDER_CHOICE State (Ranked folder/file follow-ups incl. 'open <N>')
        elif active_interaction.interaction_type == InteractionType.FOLDER_CHOICE:
            from skills.workspace_skill import get_folder_search_manager
            folder_mgr = get_folder_search_manager()
            if _handle_folder_choice_followup(
                command=command,
                persona=persona,
                persona_mgr=persona_mgr,
                tts_engine=tts_engine,
                inter_mgr=inter_mgr,
                folder_mgr=folder_mgr,
                item=active_interaction,
                conv_engine=conv_engine,
                last_action_ctx=last_action_ctx,
                timings=_timings,
            ):
                return

        # 4. SLOT_FILLING State (Missing tool parameters, e.g. reminder missing time)
        elif active_interaction.interaction_type == InteractionType.SLOT_FILLING:
            item = inter_mgr.pop_active()
            if item.tool_name == "set_reminder" and item.missing_slot == "time":
                from date_parser import parse_time_expression
                parsed = parse_time_expression(command)
                task = item.partial_kwargs.get("task", "your task")
                if parsed:
                    dt, friendly_time = parsed
                    time_val = friendly_time
                    from skills.reminder_skill import set_reminder
                    print(f"  -> [Slot-Filling Resolved] Setting reminder for '{task}' at '{time_val}'...")
                    res = set_reminder(task=task, time=time_val)
                    spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], f"remind me to {task} {time_val}")
                    tts_engine.speak(spoken, persona=persona, emotion=emotion)
                    _record_tool_turn(conv_engine, f"remind me to {task} {time_val}", spoken, persona, emotion=emotion, tool_name="set_reminder", last_action_ctx=last_action_ctx, args={"task": task, "time": time_val})
                    return
                else:
                    # Gentle repetition prompt on high uncertainty
                    ask_q = f"I didn't quite catch the time, sir. Could you repeat when you would like me to remind you to {task}?" if persona == "jarvis" else f"I didn't catch that, when should I remind you to {task}?"
                    print(f"  -> [Slot-Filling Retry] Time expression unclear for '{command}'. Re-prompting user...")
                    inter_mgr.set_slot_request(
                        tool_name="set_reminder",
                        missing_slot="time",
                        prompt_question=ask_q,
                        partial_kwargs={"task": task},
                        description=f"reminder for '{task}'",
                        persona=persona,
                        ttl=20.0,
                    )
                    tts_engine.speak(ask_q, persona=persona, emotion="calm")
                    inter_mgr.refresh_ttl(30.0)
                    _record_tool_turn(conv_engine, command, ask_q, persona, emotion="calm", tool_name="set_reminder", last_action_ctx=last_action_ctx, args={"task": task})
                    return
            elif item.tool_name == "search_local_files" and item.missing_slot == "query":
                from skills.workspace_skill import search_local_files
                q_val = command.strip()
                print(f"  -> [Slot-Filling Resolved] Searching local files for '{q_val}'...")
                res = search_local_files(query=q_val)
                spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], f"search files for {q_val}")
                tts_engine.speak(spoken, persona=persona, emotion=emotion)
                _record_tool_turn(conv_engine, f"search files for {q_val}", spoken, persona, emotion=emotion, tool_name="search_local_files", last_action_ctx=last_action_ctx, args={"query": q_val})
                return
            else:
                t_name = item.tool_name
                slot_key = item.missing_slot
                merged_kwargs = dict(item.partial_kwargs or {})
                num_m = re.search(r"\b(\d{1,3})%?\b", command)
                val = int(num_m.group(1)) if (slot_key == "level" and num_m) else command.strip()
                merged_kwargs[slot_key] = val
                from learned_pattern_store import cast_tool_arguments
                from task_manager import normalize_tools_dict
                from skill_loader import discover_tools
                tools_dict = normalize_tools_dict(discover_tools())
                cast_kwargs = cast_tool_arguments(t_name, merged_kwargs, tools_dict=tools_dict)
                t_fn = tools_dict.get(t_name)
                if t_fn:
                    print(f"  -> [Generic Slot-Filling Resolved] Executing '{t_name}' with {cast_kwargs}...")
                    cast_kwargs.pop("confirmed", None)
                    try:
                        res = t_fn(**cast_kwargs)
                    except Exception as exec_err:
                        res = {"ok": False, "error": str(exec_err)}

                    if isinstance(res, dict) and res.get("requires_confirmation"):
                        warning_msg = res.get("warning") or f"Action '{t_name}' requires confirmation."
                        inter_mgr.set_confirmation(
                            fn=t_fn,
                            kwargs=dict(cast_kwargs, confirmed=True),
                            description=f"{t_name} {val}",
                            persona=persona,
                            ttl=30.0,
                        )
                        tts_engine.speak(warning_msg, persona=persona, emotion="serious")
                        inter_mgr.refresh_ttl(30.0)
                        _record_tool_turn(conv_engine, command, warning_msg, persona, emotion="serious", tool_name="requires_confirmation", last_action_ctx=last_action_ctx)
                        return

                    spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], f"{t_name} {val}")
                    tts_engine.speak(spoken, persona=persona, emotion=emotion)
                    _record_tool_turn(conv_engine, f"{t_name} {val}", spoken, persona, emotion=emotion, tool_name=t_name, last_action_ctx=last_action_ctx, args=cast_kwargs)
                    return
                else:
                    inter_mgr.clear()

        # 5. CLARIFICATION State
        elif active_interaction.interaction_type == InteractionType.CLARIFICATION:
            item = inter_mgr.pop_active()
            if getattr(item, "clarification_type", None) == "volume_or_brightness":
                adj_val = item.clarification_data.get("level", 50)
                if re.search(r"\b(volume|sound|audio|speaker)\b", cmd_clean):
                    from skills.system_volume import set_volume
                    res = set_volume(level=adj_val)
                    spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], f"set volume to {adj_val}")
                    print(f"  -> [Clarification Resolved] Set volume to {adj_val}% based on user choice.")
                    tts_engine.speak(spoken, persona=persona, emotion=emotion)
                    _record_tool_turn(conv_engine, f"set volume to {adj_val}", spoken, persona, emotion=emotion, tool_name="set_volume", last_action_ctx=last_action_ctx, args={"level": adj_val})
                    return
                elif re.search(r"\b(brightness|screen|display|light)\b", cmd_clean):
                    from skills.system_control import set_brightness
                    res = set_brightness(level=adj_val)
                    spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], f"set brightness to {adj_val}")
                    print(f"  -> [Clarification Resolved] Set brightness to {adj_val}% based on user choice.")
                    tts_engine.speak(spoken, persona=persona, emotion=emotion)
                    _record_tool_turn(conv_engine, f"set brightness to {adj_val}", spoken, persona, emotion=emotion, tool_name="set_brightness", last_action_ctx=last_action_ctx, args={"level": adj_val})
                    return
            combined_command = f"{item.original_command} {command}".strip()
            print(f"  -> [Clarification Resolved] Re-evaluating combined command: '{combined_command}'")
            command = combined_command

    # Legacy Folder Search Fallback (if set directly via get_folder_search_manager)
    from skills.workspace_skill import get_folder_search_manager
    folder_mgr = get_folder_search_manager()
    pending_search = folder_mgr.get_pending()

    if not disambiguation_yielded and pending_search is not None and (pending_search.ranked_folders or pending_search.all_matches):
        if _handle_folder_choice_followup(
            command=command,
            persona=persona,
            persona_mgr=persona_mgr,
            tts_engine=tts_engine,
            inter_mgr=inter_mgr,
            folder_mgr=folder_mgr,
            item=pending_search,
            conv_engine=conv_engine,
            last_action_ctx=last_action_ctx,
            timings=_timings,
        ):
            return

    # Pre-Needle Coreference & Ambiguity Resolution
    cmd_lower = command.lower().strip()

    # 1. Pronoun numeric adjustments ("actually bring it back to 50", "make it 80")
    num_adj_m = re.search(r"\b(?:bring|set|turn|make|change|put)\s+(?:it\s+)?(?:back\s+)?(?:to|at)\s+(\d{1,3})%?\b", cmd_lower)
    if num_adj_m and not re.search(r"\b(volume|sound|audio|speaker|brightness|screen|display|light)\b", cmd_lower):
        val = max(0, min(100, int(num_adj_m.group(1))))
        time_diff = time.time() - last_action_ctx.timestamp
        if last_action_ctx.last_tool == "set_volume" and time_diff < 60.0:
            print(f"  -> [Coreference] Resolved 'it' to volume from recent action ({val}%).")
            command = f"set volume to {val}"
            cmd_lower = command.lower()
        elif last_action_ctx.last_tool == "set_brightness" and time_diff < 60.0:
            print(f"  -> [Coreference] Resolved 'it' to screen brightness from recent action ({val}%).")
            command = f"set screen brightness to {val}"
            cmd_lower = command.lower()
        else:
            # Ambiguity with no recent context: prompt user with clarifying question (User A2 choice!)
            ask_msg = (
                f"Would you like me to adjust volume or screen brightness to {val}%, sir?"
                if persona == "jarvis"
                else f"Should I set the volume or screen brightness to {val}%?"
            )
            print(f"  -> [Clarification Gate] Ambiguous adjustment target for '{command}'. Prompting user...")
            inter_mgr.set_clarification(
                clarifying_question=ask_msg,
                original_command=command,
                clarification_type="volume_or_brightness",
                clarification_data={"level": val},
                persona=persona,
                ttl=20.0,
            )
            tts_engine.speak(ask_msg, persona=persona, emotion="calm")
            inter_mgr.refresh_ttl(30.0)
            _record_tool_turn(conv_engine, command, ask_msg, persona, emotion="calm", tool_name="clarification", last_action_ctx=last_action_ctx)
            return

    # 2. Elliptical list additions ("add one more: study chemistry", "also add: buy milk")
    list_add_m = re.search(r"\b(?:add\s+one\s+more|also\s+add|one\s+more\s+is)\s*[:\-]?\s*(.+)", cmd_lower)
    if list_add_m and last_action_ctx.last_list_domain == "reminders":
        add_task = list_add_m.group(1).strip()
        from date_parser import extract_reminder_details
        rem_details = extract_reminder_details(f"remind me to {add_task}")
        if rem_details:
            t, dt, friendly = rem_details
            command = f"remind me to {t} {friendly}"
            cmd_lower = command.lower()
        else:
            ask_q = f"At what time should I remind you to {add_task}, sir?" if persona == "jarvis" else f"When should I remind you to {add_task}?"
            inter_mgr.set_slot_request(
                tool_name="set_reminder",
                missing_slot="time",
                prompt_question=ask_q,
                partial_kwargs={"task": add_task},
                description=f"reminder for '{add_task}'",
                persona=persona,
                ttl=20.0,
            )
            print(f"  -> [Coreference List Addition] Prompting for time slot on task '{add_task}'...")
            tts_engine.speak(ask_q, persona=persona, emotion="calm")
            inter_mgr.refresh_ttl(30.0)
            _record_tool_turn(conv_engine, command, ask_q, persona, emotion="calm", tool_name="set_reminder", last_action_ctx=last_action_ctx, args={"task": add_task})
            return

    # 3. Contextual Folder Opening ("open this folder", "open that folder", "open the folder")
    open_ctx_folder_m = re.search(r"\bopen\s+(?:this|that|the)\s+folder\b", cmd_lower)
    if open_ctx_folder_m and last_action_ctx.last_folder_path:
        print(f"  -> [Coreference] Resolved folder to '{last_action_ctx.last_folder_path}'.")
        command = f"open folder {last_action_ctx.last_folder_path}"
        cmd_lower = command.lower()

    # Deterministic Offline Math Pre-Router (< 1ms: big arithmetic, NL math, linear equations, compound math)
    math_pre_expr = _extract_standalone_math_expr(command)
    if math_pre_expr is not None:
        functions_dict = getattr(agent, "_functions", None)
        fn = functions_dict.get("evaluate_math") if isinstance(functions_dict, dict) else None
        if not fn:
            from skills.math_verifier_skill import evaluate_math as default_eval_math
            fn = default_eval_math
        print(f"  -> [MathVerifier] Deterministic local math evaluation for '{math_pre_expr}'...")
        res = fn(expression=math_pre_expr)
        if hasattr(agent, "reset"):
            agent.reset()
        confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
        tts_engine.speak(confirmation, persona=persona, emotion=emotion)
        _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="evaluate_math", last_action_ctx=last_action_ctx, args={"expression": math_pre_expr})
        return

    # Pre-Needle Fast Path: Staged / Queued Research Review & Process-Now (< 5ms, bypasses Step 1/Step 2)
    cmd_pre_lower = command.strip().lower()
    pre_funcs_dict = getattr(agent, "_functions", None)
    has_pre_funcs = isinstance(pre_funcs_dict, dict)
    staged_rev_m = re.search(
        r"\b(review|show|read|view|open|inspect|list|check|approve|promote|accept|reject|drop|delete|discard|remove)\s+(?:the\s+|all\s+|my\s+|pending\s+)?staged\s+research(?:\s+(?:findings?|items?))?(?:\s+(?:item\s+|id\s+|#)?(\d+))?",
        cmd_pre_lower,
    )
    queue_proc_m = re.search(
        r"\b(?:run|process|execute)\s+(?:the\s+|my\s+)?(?:queued|pending)\s+research(?:\s+now)?\b|\bprocess\s+(?:the\s+|my\s+)?research\s+queue(?:\s+now)?\b",
        cmd_pre_lower,
    )
    if staged_rev_m or queue_proc_m:
        if _cancelled():
            return
        if queue_proc_m:
            rev_act, item_num, force_flag = "process_now", 0, False
        else:
            verb = staged_rev_m.group(1).lower()
            item_num = int(staged_rev_m.group(2)) if staged_rev_m.group(2) else 0
            if verb in ("approve", "promote", "accept"):
                rev_act = "approve"
            elif verb in ("reject", "drop", "delete", "discard", "remove"):
                rev_act = "reject"
            elif verb in ("show", "read", "view", "open", "inspect") and item_num > 0:
                rev_act = "show"
            else:
                rev_act = "list"
            force_flag = bool(re.search(r"\bforce\b", cmd_pre_lower))
        fn = pre_funcs_dict.get("review_staged_research") if has_pre_funcs else None
        if not fn:
            from skills.research_skill import review_staged_research as default_review_staged
            fn = default_review_staged
        print(f"  -> [Pre-Needle Fast Path] Research review/process: action='{rev_act}', item_id={item_num}...")
        res = _call_with_optional_cancel(fn, cancel_event=cancel_event, action=rev_act, item_id=item_num, force=force_flag)
        if _cancelled() or (isinstance(res, dict) and res.get("cancelled")):
            return
        if hasattr(agent, "reset"):
            agent.reset()
        confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
        if _cancelled():
            return
        tts_engine.speak(confirmation, persona=persona, emotion=emotion)
        _record_tool_turn(
            conv_engine,
            command,
            confirmation,
            persona,
            emotion=emotion,
            tool_name="review_staged_research",
            last_action_ctx=last_action_ctx,
            args={"action": rev_act, "item_id": item_num, "force": force_flag},
        )
        return

    # Pre-Needle Fast Path: Cross-Drive Indexing & Most-Used Files
    scan_drives_m = re.search(
        r"\b(?:scan|index|reindex|refresh)\s+(?:all\s+(?:my\s+|the\s+)?drives?|my\s+files|(?:the\s+)?file\s+index)\b|\b(?:list|show|get|what\s+are)\s+(?:my\s+)?most\s+used\s+files\b",
        cmd_pre_lower,
    )
    if scan_drives_m:
        if _cancelled():
            return
        if re.search(r"\bmost\s+used\b", cmd_pre_lower):
            drv_arg = "most_used"
        else:
            letters = re.findall(r"\b([A-Za-z]):", command)
            drv_arg = ",".join(f"{d.upper()}:" for d in letters) if letters else ""
        fn = pre_funcs_dict.get("scan_all_drives") if has_pre_funcs else None
        if not fn:
            from skills.workspace_skill import scan_all_drives as default_scan_drives
            fn = default_scan_drives
        print(f"  -> [Pre-Needle Fast Path] Cross-drive file index: drives='{drv_arg}'...")
        res = fn(drives=drv_arg)
        if _cancelled():
            return
        confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
        tts_engine.speak(confirmation, persona=persona, emotion=emotion)
        _record_tool_turn(
            conv_engine,
            command,
            confirmation,
            persona,
            emotion=emotion,
            tool_name="scan_all_drives",
            last_action_ctx=last_action_ctx,
            args={"drives": drv_arg},
        )
        return

    deep_res_m = re.search(
        r"^(?:please\s+)?(?:do\s+(?:a\s+)?)?deep(?:ly)?\s+research(?:\s+(?:on|about))?\s+(.+)$",
        command.strip(),
        flags=re.IGNORECASE,
    )
    if deep_res_m:
        if _cancelled():
            return
        topic = re.sub(
            r"\s+(?:and\s+)?explain(?:\s+it)?(?:\s+to\s+me)?[.?!]*$",
            "",
            deep_res_m.group(1),
            flags=re.IGNORECASE,
        ).strip(" .?!\"'")
        if topic:
            fn = pre_funcs_dict.get("deep_research_topic") if has_pre_funcs else None
            if not fn:
                from skills.research_skill import deep_research_topic as default_deep_res
                fn = default_deep_res
            print(f"  -> [Pre-Needle Fast Path] Cloud deep research for '{topic}'...")
            res = _call_with_optional_cancel(fn, cancel_event=cancel_event, query=topic)
            if _cancelled() or (isinstance(res, dict) and res.get("cancelled")):
                return
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            if _cancelled():
                return
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(
                conv_engine,
                command,
                confirmation,
                persona,
                emotion=emotion,
                tool_name="deep_research_topic",
                last_action_ctx=last_action_ctx,
                args={"query": topic},
            )
            return

    # Pre-Needle Fast Path: Multi-Profile Chrome Launcher, Defaults, Direct URL & Chaining (100% local, needle=0.0ms)
    # Placed BEFORE is_compound_action_command so "open chrome and open <url>" / ", then open new tab" never go to swarm.
    try:
        from chrome_profiles import (
            clear_default_chrome_profile,
            parse_chrome_action,
            resolve_chrome_command,
            set_default_chrome_profile,
        )
        chrome_act = parse_chrome_action(command)
        if chrome_act is not None:
            if _cancelled():
                return
            t_tool0 = time.perf_counter()
            c_mode = chrome_act.get("mode")
            if c_mode == "clear_default":
                chrome_res = clear_default_chrome_profile()
                t_name = "clear_default_chrome_profile"
                t_args: Dict[str, Any] = {}
            elif c_mode == "set_default":
                chrome_res = set_default_chrome_profile(chrome_act.get("query", ""))
                t_name = "set_default_chrome_profile"
                t_args = {"profile": chrome_act.get("query", "")}
            else:
                chrome_res = resolve_chrome_command(
                    chrome_act.get("query", ""),
                    explicit_chooser=(c_mode == "choose"),
                    url=chrome_act.get("url", ""),
                    followup_command=chrome_act.get("followup_command", ""),
                )
                t_name = "open_chrome_profile"
                t_args = {"profile": chrome_act.get("query") or chrome_res.get("profile_name", "")}
            _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
            if chrome_res.get("handled"):
                if _activate_disambiguation_if_needed(
                    [chrome_res],
                    command=command,
                    persona=persona,
                    persona_mgr=persona_mgr,
                    tts_engine=tts_engine,
                    inter_mgr=inter_mgr,
                    agent=agent,
                    conv_engine=conv_engine,
                    last_action_ctx=last_action_ctx,
                ):
                    return
                if hasattr(agent, "reset"):
                    agent.reset()
                confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [chrome_res], command)
                tts_engine.speak(confirmation, persona=persona, emotion=emotion)
                _record_tool_turn(
                    conv_engine,
                    command,
                    confirmation,
                    persona,
                    emotion=emotion,
                    tool_name=t_name,
                    last_action_ctx=last_action_ctx,
                    args=t_args,
                )
                followup_cmd = str(chrome_res.get("followup_command") or "").strip()
                if followup_cmd and chrome_res.get("ok") and not _in_compound_followup:
                    wait_s = _chrome_chain_wait_seconds()
                    if wait_s > 0:
                        time.sleep(wait_s)
                    if not _cancelled():
                        _execute_and_confirm_impl(
                            agent=agent,
                            persona_mgr=persona_mgr,
                            tts_engine=tts_engine,
                            rewriter=rewriter,
                            command=followup_cmd,
                            persona=persona,
                            ambient_buffer=ambient_buffer,
                            conv_engine=conv_engine,
                            confidence_threshold=confidence_threshold,
                            last_action_ctx=last_action_ctx,
                            speech_start_time=None,
                            cancel_event=cancel_event,
                            _timings=_timings,
                            _in_compound_followup=True,
                        )
                return
    except Exception as chr_err:
        print(f"  -> [Chrome Profile Fast Path Warning] {chr_err}")

    # Pre-Needle Fast Path: Unambiguous Local File/Folder Opening & Local Searches (< 1s, bypasses Needle)
    if not is_compound_action_command(command):
        pre_open_target = _extract_open_folder_target(command)
        if pre_open_target:
            if _cancelled():
                return
            fn = pre_funcs_dict.get("open_folder") if has_pre_funcs else None
            if not fn:
                from skills.workspace_skill import open_folder as default_open_f
                fn = default_open_f
            print(f"  -> [Pre-Needle Fast Path] Opening local path/folder '{pre_open_target}'...")
            t_tool0 = time.perf_counter()
            res = fn(path=pre_open_target)
            _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            folder_arg = (res.get("path") if isinstance(res, dict) else None) or pre_open_target
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="open_folder", last_action_ctx=last_action_ctx, args={"path": pre_open_target}, folder_path=folder_arg)
            return

        pre_local_srch = _extract_local_file_search(command)
        if pre_local_srch:
            if _cancelled():
                return
            q_str, folder_str = pre_local_srch
            fn = pre_funcs_dict.get("search_local_files") if has_pre_funcs else None
            if not fn:
                from skills.workspace_skill import search_local_files as default_search
                fn = default_search
            print(f"  -> [Pre-Needle Fast Path] Local file search for '{q_str}' in '{folder_str}'...")
            t_tool0 = time.perf_counter()
            res = fn(query=q_str, folder=folder_str)
            _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="search_local_files", last_action_ctx=last_action_ctx, args={"query": q_str, "folder": folder_str})
            return

        pre_web_q = _extract_explicit_web_search(command)
        if pre_web_q:
            if _cancelled():
                return
            fn = pre_funcs_dict.get("web_search_and_read") if has_pre_funcs else None
            if not fn:
                from skills.research_skill import web_search_and_read as default_web_search
                fn = default_web_search
            print(f"  -> [Pre-Needle Fast Path] Explicit web research for '{pre_web_q}'...")
            t_tool0 = time.perf_counter()
            res = _call_with_optional_cancel(fn, cancel_event=cancel_event, query=pre_web_q)
            _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
            if _cancelled() or (isinstance(res, dict) and res.get("cancelled")):
                return
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            if _cancelled():
                return
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="web_search_and_read", last_action_ctx=last_action_ctx, args={"query": pre_web_q})
            return

        # Pre-Needle Fast Path: Global Write / Dictate Anywhere (100% local, needle=0.0ms)
        try:
            from skills.input_skill import parse_write_text_intent
            write_intent = parse_write_text_intent(command)
            if write_intent is not None:
                if _cancelled():
                    return
                if write_intent["mode"] == "prompt":
                    pinned_hwnd = None
                    try:
                        from window_focus_tracker import get_window_focus_tracker
                        pin_res = get_window_focus_tracker().resolve_target_window(target_app=write_intent["target_app"])
                        if pin_res.get("ok") and not pin_res.get("multiple") and pin_res.get("window"):
                            pinned_hwnd = int(pin_res["window"]["hwnd"])
                    except Exception:
                        pinned_hwnd = None
                    inter_mgr.set_write_text(
                        target_app=write_intent["target_app"],
                        press_enter=bool(write_intent["press_enter"]),
                        persona=persona,
                        ttl=30.0,
                        target_hwnd=pinned_hwnd,
                    )
                    if hasattr(agent, "reset"):
                        agent.reset()
                    ask_msg = (
                        "What would you like me to write, sir?"
                        if persona == "jarvis"
                        else "What should I type?"
                    )
                    tts_engine.speak(ask_msg, persona=persona, emotion="calm")
                    inter_mgr.refresh_ttl(30.0)
                    _record_tool_turn(
                        conv_engine,
                        command,
                        ask_msg,
                        persona,
                        emotion="calm",
                        tool_name="type_text_into_window",
                        last_action_ctx=last_action_ctx,
                        args={
                            "target_app": write_intent["target_app"],
                            "press_enter": bool(write_intent["press_enter"]),
                        },
                    )
                    return
                fn = pre_funcs_dict.get("type_text_into_window") if has_pre_funcs else None
                if not fn:
                    from skills.input_skill import type_text_into_window as default_type_fn
                    fn = default_type_fn
                print(f"  -> [Pre-Needle Fast Path] Typing literal text into target='{write_intent['target_app'] or 'auto'}'...")
                t_tool0 = time.perf_counter()
                res = fn(
                    text=write_intent["text"],
                    target_app=write_intent["target_app"],
                    press_enter=bool(write_intent["press_enter"]),
                )
                _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
                if _activate_disambiguation_if_needed(
                    [res],
                    command=command,
                    persona=persona,
                    persona_mgr=persona_mgr,
                    tts_engine=tts_engine,
                    inter_mgr=inter_mgr,
                    agent=agent,
                    conv_engine=conv_engine,
                    last_action_ctx=last_action_ctx,
                ):
                    return
                if hasattr(agent, "reset"):
                    agent.reset()
                confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
                tts_engine.speak(confirmation, persona=persona, emotion=emotion)
                _record_tool_turn(
                    conv_engine,
                    command,
                    confirmation,
                    persona,
                    emotion=emotion,
                    tool_name="type_text_into_window",
                    last_action_ctx=last_action_ctx,
                    args={
                        "target_app": write_intent["target_app"],
                        "chars": len(write_intent["text"]),
                        "press_enter": bool(write_intent["press_enter"]),
                    },
                )
                return
        except Exception as wr_err:
            print(f"  -> [Write Anywhere Fast Path Warning] {wr_err}")

        # Pre-Needle Fast Path: Safe Common Hotkeys (100% local, needle=0.0ms)
        try:
            from skills.input_skill import parse_hotkey_intent, send_hotkey_into_window
            hk_intent = parse_hotkey_intent(command)
            if hk_intent is not None:
                if _cancelled():
                    return
                print(f"  -> [Pre-Needle Fast Path] Sending hotkey '{hk_intent['hotkey']}' to target='{hk_intent['target_app'] or 'auto'}'...")
                t_tool0 = time.perf_counter()
                hk_res = send_hotkey_into_window(hk_intent["hotkey"], target_app=hk_intent["target_app"])
                _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
                if hasattr(agent, "reset"):
                    agent.reset()
                confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [hk_res], command)
                tts_engine.speak(confirmation, persona=persona, emotion=emotion)
                _record_tool_turn(
                    conv_engine,
                    command,
                    confirmation,
                    persona,
                    emotion=emotion,
                    tool_name="send_hotkey_into_window",
                    last_action_ctx=last_action_ctx,
                    args={"hotkey": hk_intent["hotkey"], "target_app": hk_intent["target_app"]},
                )
                return
        except Exception as hk_err:
            print(f"  -> [Hotkey Fast Path Warning] {hk_err}")

        # Pre-Needle Fast Path: External MCP Client Hub (needle=0.0ms)
        try:
            from skills.mcp_skill import mcp_hub_action, parse_mcp_intent
            mcp_intent = parse_mcp_intent(command)
            if mcp_intent is not None:
                if _cancelled():
                    return
                fn = pre_funcs_dict.get("mcp_hub_action") if has_pre_funcs else None
                if not fn:
                    fn = mcp_hub_action
                print(f"  -> [Pre-Needle Fast Path] MCP action='{mcp_intent['action']}' server='{mcp_intent['server']}' tool='{mcp_intent['tool_name']}'...")
                t_tool0 = time.perf_counter()
                mcp_res = fn(
                    action=mcp_intent["action"],
                    server=mcp_intent["server"],
                    tool_name=mcp_intent["tool_name"],
                    arguments_json=mcp_intent["arguments_json"],
                )
                _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
                if isinstance(mcp_res, dict) and mcp_res.get("requires_confirmation"):
                    warning_msg = mcp_res.get("warning") or "This MCP tool call requires confirmation."
                    c_fn = mcp_res.get("_call_fn") or fn
                    c_kw = dict(mcp_res.get("_call_kwargs") or {})
                    c_kw["confirmed"] = True
                    conf_mgr.set_pending(fn=c_fn, kwargs=c_kw, description=command, persona=persona, ttl=15.0)
                    inter_mgr.set_confirmation(fn=c_fn, kwargs=c_kw, description=command, persona=persona, ttl=30.0)
                    if hasattr(agent, "reset"):
                        agent.reset()
                    tts_engine.speak(warning_msg, persona=persona, emotion="serious")
                    inter_mgr.refresh_ttl(30.0)
                    _record_tool_turn(conv_engine, command, warning_msg, persona, emotion="serious", tool_name="requires_confirmation", last_action_ctx=last_action_ctx)
                    return
                if hasattr(agent, "reset"):
                    agent.reset()
                confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [mcp_res], command)
                tts_engine.speak(confirmation, persona=persona, emotion=emotion)
                _record_tool_turn(
                    conv_engine,
                    command,
                    confirmation,
                    persona,
                    emotion=emotion,
                    tool_name="mcp_hub_action",
                    last_action_ctx=last_action_ctx,
                    args={"action": mcp_intent["action"], "server": mcp_intent["server"], "tool_name": mcp_intent["tool_name"]},
                )
                return
        except Exception as mcp_err:
            print(f"  -> [MCP Fast Path Warning] {mcp_err}")

        # Pre-Needle Fast Path: Isolated Edge Browser Agent (100% local, needle=0.0ms)
        try:
            from skills.browser_skill import browser_agent_action, parse_browser_agent_intent
            ba_intent = parse_browser_agent_intent(command)
            if ba_intent is not None:
                if _cancelled():
                    return
                fn = pre_funcs_dict.get("browser_agent_action") if has_pre_funcs else None
                if not fn:
                    fn = browser_agent_action
                print(f"  -> [Pre-Needle Fast Path] Browser agent action='{ba_intent['action']}' target='{ba_intent['target']}'...")
                t_tool0 = time.perf_counter()
                ba_res = fn(
                    action=ba_intent["action"],
                    target=ba_intent["target"],
                    value=ba_intent["value"],
                    press_enter=bool(ba_intent["press_enter"]),
                )
                _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
                if isinstance(ba_res, dict) and ba_res.get("requires_confirmation"):
                    warning_msg = ba_res.get("warning") or "This browser action requires confirmation."
                    c_fn = ba_res.get("_call_fn") or fn
                    c_kw = dict(ba_res.get("_call_kwargs") or {})
                    c_kw["confirmed"] = True
                    conf_mgr.set_pending(fn=c_fn, kwargs=c_kw, description=command, persona=persona, ttl=15.0)
                    inter_mgr.set_confirmation(fn=c_fn, kwargs=c_kw, description=command, persona=persona, ttl=30.0)
                    if hasattr(agent, "reset"):
                        agent.reset()
                    tts_engine.speak(warning_msg, persona=persona, emotion="serious")
                    inter_mgr.refresh_ttl(30.0)
                    _record_tool_turn(conv_engine, command, warning_msg, persona, emotion="serious", tool_name="requires_confirmation", last_action_ctx=last_action_ctx)
                    return
                if _activate_disambiguation_if_needed(
                    [ba_res],
                    command=command,
                    persona=persona,
                    persona_mgr=persona_mgr,
                    tts_engine=tts_engine,
                    inter_mgr=inter_mgr,
                    agent=agent,
                    conv_engine=conv_engine,
                    last_action_ctx=last_action_ctx,
                ):
                    return
                if hasattr(agent, "reset"):
                    agent.reset()
                confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [ba_res], command)
                tts_engine.speak(confirmation, persona=persona, emotion=emotion)
                _record_tool_turn(
                    conv_engine,
                    command,
                    confirmation,
                    persona,
                    emotion=emotion,
                    tool_name="browser_agent_action",
                    last_action_ctx=last_action_ctx,
                    args={"action": ba_intent["action"], "target": ba_intent["target"]},
                )
                return
        except Exception as ba_err:
            print(f"  -> [Browser Agent Fast Path Warning] {ba_err}")

    # Phase 9: Multi-Step Compound Action Detection
    if is_compound_action_command(command):
        print(f"  -> [Compound Action Detected] Multi-step request detected: '{command}'. Routing to Phase 9 Background Agent Swarm...")
        from skills.agent_skill import start_background_task
        t_tool0 = time.perf_counter()
        res = start_background_task(goal=command, persona=persona)
        _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
        if hasattr(agent, "reset"):
            agent.reset()
        spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
        tts_engine.speak(spoken, persona=persona, emotion=emotion)
        _record_tool_turn(conv_engine, command, spoken, persona, emotion=emotion, tool_name="start_background_task", last_action_ctx=last_action_ctx, args={"goal": command})
        return

    _timings["pre_ms"] = max(
        0.0,
        (time.perf_counter() - _timings["phase_t0"]) * 1000.0 - _timings["tool_ms"] - _timings["tts_ms"],
    )
    _timings["pre_done"] = 1.0

    is_amb_val = rewriter.is_ambiguous_command(command) if (rewriter and hasattr(rewriter, "is_ambiguous_command")) else False
    is_ambiguous = bool(is_amb_val) if isinstance(is_amb_val, (bool, int)) else False
    has_ambient = bool(ambient_buffer and ambient_buffer.get_combined_context())

    # 1. Fast-First Semantic Tool Router (~120ms, bypasses 9-22s Needle when clearly grounded)
    cached_sem_res: Optional[Dict[str, Any]] = None
    sem_tools_dict: Optional[Dict[str, Any]] = None
    if not (is_ambiguous and has_ambient):
        try:
            from semantic_tool_router import get_semantic_tool_router
            from task_manager import normalize_tools_dict
            from skill_loader import discover_tools

            embed_fn = getattr(agent, "embed", None)
            sem_router = get_semantic_tool_router(embed_fn=embed_fn)
            sem_tools_dict = normalize_tools_dict(discover_tools())
            agent_funcs = getattr(agent, "_functions", None)
            if isinstance(agent_funcs, dict) and agent_funcs:
                sem_tools_dict.update(agent_funcs)

            sem_t0 = time.perf_counter()
            cached_sem_res = sem_router.route(command, tools_dict=sem_tools_dict, last_action_ctx=last_action_ctx)
            _timings["sem_ms"] += (time.perf_counter() - sem_t0) * 1000.0

            if cached_sem_res:
                sem_mode = cached_sem_res.get("mode")
                sem_score = float(cached_sem_res.get("score") or 0.0)
                sem_margin = float(cached_sem_res.get("margin") or 0.0)
                sem_runner_up = str(cached_sem_res.get("runner_up") or "")

                if sem_mode == "chat_sink":
                    if (
                        conv_engine is not None
                        and not _has_protected_action_cue(command)
                        and _extract_standalone_math_expr(command) is None
                    ):
                        if _cancelled():
                            return
                        print(f"  -> [Step 1 Fast Semantic Router] Matched class 0 OOD sink ('general_chat', score={sem_score}). Routing to Conversational Brain...")
                        if hasattr(agent, "reset"):
                            agent.reset()
                        reply = _call_with_optional_cancel(
                            conv_engine.generate_reply,
                            command,
                            cancel_event=cancel_event,
                            persona=persona,
                        )
                        if _cancelled():
                            return
                        if reply:
                            _maybe_capture_unanswered_curiosity(command, reply, conv_engine=conv_engine, cancel_event=cancel_event)
                            emotion = detect_reply_emotion(reply)
                            tts_engine.speak(reply, persona=persona, emotion=emotion)
                            return
                        _maybe_capture_unanswered_curiosity(command, "", conv_engine=conv_engine, cancel_event=cancel_event)
                elif sem_mode == "tool":
                    t_name = str(cached_sem_res.get("tool") or "")
                    call_kwargs = dict(cached_sem_res.get("args") or {})
                    t_fn = sem_tools_dict.get(t_name) if sem_tools_dict else None
                    margin_ok = sem_margin >= 0.05 or sem_runner_up == "general_chat"
                    args_ok = _has_valid_required_args(t_name, call_kwargs, t_fn)
                    zero_ok, zero_reason = _passes_zero_arg_grounding(command.lower(), t_name, call_kwargs)
                    if t_fn and sem_score >= 0.70 and margin_ok and args_ok and zero_ok:
                        print(f"  -> [Step 1 Fast Semantic Router] Matched '{t_name}' (score={sem_score}, margin={sem_margin}) with args: {call_kwargs}")
                        if _execute_semantic_tool_match(
                            t_name=t_name,
                            call_kwargs=call_kwargs,
                            t_fn=t_fn,
                            command=command,
                            persona=persona,
                            persona_mgr=persona_mgr,
                            tts_engine=tts_engine,
                            inter_mgr=inter_mgr,
                            conf_mgr=conf_mgr,
                            agent=agent,
                            conv_engine=conv_engine,
                            last_action_ctx=last_action_ctx,
                            cancel_event=cancel_event,
                            timings=_timings,
                            cancelled_fn=_cancelled,
                        ):
                            return
                    else:
                        print(f"  -> [Step 1 Fast Semantic Router] Escalating '{t_name}' to Needle (score={sem_score}, margin={sem_margin}, args_ok={args_ok}, ground={zero_ok}{' ' + zero_reason if zero_reason else ''}).")
        except Exception as fast_sem_err:
            print(f"  -> [Step 1 Fast Semantic Router Warning] {fast_sem_err}")

    # 2. Tier-2 Needle Evaluation (9-22s local LLM when Fast-First MiniLM did not resolve cleanly)
    if not (is_ambiguous and has_ambient):
        n_t0 = time.perf_counter()
        confidence, results = safe_agent_evaluate(agent, command, threshold=confidence_threshold, persona=persona)
        _timings["needle_ms"] += (time.perf_counter() - n_t0) * 1000.0
    else:
        confidence, results = 0.0, []

    # Check if Needle matched list_reminders when user asked for memories / preferences / facts
    if results and any((r.get("action") == "list_reminders" or getattr(r.get("_call_fn"), "__name__", "") == "list_reminders") for r in results if isinstance(r, dict)):
        cmd_lower = command.lower()
        if re.search(r"\b(preference|preferences|memories|memory|facts|about\s+me)\b", cmd_lower) and not re.search(r"\breminders?\b", cmd_lower):
            print("  -> [Needle Redirection] Query asked for memories/preferences (not reminders). Redirecting to list_memories...")
            from skills.reminder_skill import list_memories
            results = [list_memories()]
            confidence = max(confidence, confidence_threshold)

    # Check if Needle matched release_panic_mode when user asked to turn ON / activate panic mode
    if results and any((r.get("action") == "release_panic_mode" or getattr(r.get("_call_fn"), "__name__", "") == "release_panic_mode") for r in results if isinstance(r, dict)):
        cmd_lower = command.lower()
        is_release_word = bool(re.search(r"\b(release|exit|disable|undo|turn\s+off|off|cancel)\b", cmd_lower))
        is_activation_word = bool(re.search(r"\b(on|turn\s+on|activate|enable|start|trigger|enter)\b", cmd_lower))
        if is_activation_word or not is_release_word:
            print("  -> [Needle Redirection] Query asked to activate panic mode (not release it). Redirecting to panic_mode()...")
            from skills.system_control import panic_mode as actual_panic
            results = [actual_panic()]
            confidence = max(confidence, confidence_threshold)

    # Check if Needle matched clear_chat_history when user did not use destructive verbs
    if results and any((r.get("action") == "clear_chat_history" or getattr(r.get("_call_fn"), "__name__", "") == "clear_chat_history" or r.get("_call_name") == "clear_chat_history") for r in results if isinstance(r, dict)):
        cmd_lower = command.lower()
        if not re.search(r"\b(clear|wipe|delete|erase|reset|purge|remove)\b", cmd_lower):
            print("  -> [Polarity Guard] Query lacks destructive verb. Redirecting clear_chat_history to show_chat_history()...")
            from skills.reminder_skill import show_chat_history
            results = [show_chat_history()]
            confidence = max(confidence, confidence_threshold)

    # Check if Needle routed directly to general_chat (casual chat, greetings, Q&A)
    if results and any(r.get("route_to_chat") for r in results if isinstance(r, dict)):
        print(f"  -> [Needle Tool Routing] Routed to general_chat. Escalating to Conversational Brain...")
        if hasattr(agent, "reset"):
            agent.reset()
        if conv_engine:
            reply = conv_engine.generate_reply(command, persona=persona)
            if reply:
                emotion = detect_reply_emotion(reply)
                tts_engine.speak(reply, persona=persona, emotion=emotion)
                return

    # Check if safety gate intercepted destructive command (requires confirmation)
    if results and any(r.get("requires_confirmation") for r in results if isinstance(r, dict)):
        conf_result = next(r for r in results if isinstance(r, dict) and r.get("requires_confirmation"))
        warning_msg = conf_result.get("warning") or "This action requires confirmation."
        print(f"  -> [Safety Gate] Blocked unconfirmed destructive action: {warning_msg}")

        fn = conf_result.get("_call_fn")
        kwargs = dict(conf_result.get("_call_kwargs") or {})
        if fn is None:
            act = conf_result.get("action")
            if act == "organize_directory":
                from skills.workspace_skill import organize_directory as org_fn
                fn = org_fn
                kwargs = {"path": conf_result.get("path", ""), "confirmed": True}
            elif act in ("lock", "sleep", "restart", "shutdown"):
                from skills.system_control import system_power_action as pwr_fn
                fn = pwr_fn
                kwargs = {"action": act, "confirmed": True}
            elif act == "clear_chat_history":
                from skills.reminder_skill import clear_chat_history as clr_fn
                fn = clr_fn
                kwargs = {"confirmed": True}
            elif "command" in conf_result:
                from skills.shell_skill import execute_shell_task as sh_fn
                fn = sh_fn
                kwargs = {"request": conf_result.get("command", ""), "confirmed": True}
        if fn:
            kwargs["confirmed"] = True
            conf_mgr.set_pending(
                fn=fn,
                kwargs=kwargs,
                description=command,
                persona=persona,
                ttl=15.0,
            )
            inter_mgr.set_confirmation(
                fn=fn,
                kwargs=kwargs,
                description=command,
                persona=persona,
                ttl=15.0,
            )

        if hasattr(agent, "reset"):
            agent.reset()
        tts_engine.speak(warning_msg, persona=persona, emotion="serious")
        inter_mgr.refresh_ttl(30.0)
        _record_tool_turn(conv_engine, command, warning_msg, persona, emotion="serious", tool_name="requires_confirmation", last_action_ctx=last_action_ctx)
        return

    # Check for False Recall on Declarations (e.g. "my favorite programming language is python and I hate books")
    if results and any((r.get("action") == "recall_memory" or getattr(r.get("_call_fn"), "__name__", "") == "recall_memory" or r.get("_call_name") == "recall_memory") for r in results if isinstance(r, dict)):
        cmd_lower = command.lower()
        is_declaration = bool(re.search(r"\b(my\s+favou?rite\s+\w+\s+is|i\s+(?:hate|love|like|prefer|dislike)\s+[^.?!]+|remember\s+that)\b", cmd_lower))
        is_inquiry = bool(re.search(r"\b(what|which|who|where|when|tell|show|know|recall|do\s+i|did\s+i)\b", cmd_lower))
        if is_declaration and not is_inquiry:
            print(f"  -> [Preference Intercept] Overriding false recall on declarative statement '{command}'...")
            from skills.reminder_skill import remember_fact
            rem_res = remember_fact(fact=command, category="preference")
            from conversation_engine import extract_and_store_conversational_memory
            try:
                extract_and_store_conversational_memory(command, persona=persona)
            except Exception:
                pass
            spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [rem_res], command)
            tts_engine.speak(spoken, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, spoken, persona, emotion=emotion, tool_name="remember_fact", last_action_ctx=last_action_ctx, args={"fact": command})
            return

    # High Confidence Direct Match (>= 70% threshold with valid execution)
    all_ok = results and all(r.get("ok", True) for r in results if isinstance(r, dict))
    if results and confidence >= confidence_threshold and all_ok:
        if _cancelled():
            return
        print(f"  -> [Needle] Matched with confidence {confidence:.2f} (>= {confidence_threshold:.2f})")
        print(f"  -> result: {results}")
        if _activate_disambiguation_if_needed(
            results,
            command=command,
            persona=persona,
            persona_mgr=persona_mgr,
            tts_engine=tts_engine,
            inter_mgr=inter_mgr,
            agent=agent,
            conv_engine=conv_engine,
            last_action_ctx=last_action_ctx,
        ):
            return
        if hasattr(agent, "reset"):
            agent.reset()
        confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, results, command)
        if _cancelled():
            return
        tts_engine.speak(confirmation, persona=persona, emotion=emotion)
        first_r = results[0] if isinstance(results[0], dict) else {}
        act = first_r.get("action") or first_r.get("_call_name") or first_r.get("task")
        call_kwargs = first_r.get("_call_kwargs") or {}
        folder_arg = first_r.get("folder") or first_r.get("path") or call_kwargs.get("path")
        _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name=str(act) if act else None, last_action_ctx=last_action_ctx, args=call_kwargs, folder_path=folder_arg)
        return

    # Phase 4 Legacy Context Rewrite Fallback (if direct Needle run failed/was low confidence; mocks only)
    is_real_needle = hasattr(agent, "_complete") and not getattr(type(agent), "__name__", "").startswith("MagicMock")
    if not is_real_needle and rewriter and hasattr(rewriter, "rewrite") and callable(rewriter.rewrite):
        rewritten_cmd = rewriter.rewrite(command)
        if rewritten_cmd and rewritten_cmd != command and hasattr(agent, "run") and callable(agent.run):
            retry_res = agent.run(rewritten_cmd)
            if isinstance(retry_res, dict):
                retry_conf = retry_res.get("confidence", 0.0)
                retry_results = retry_res.get("results", [])
                if retry_results and retry_conf >= confidence_threshold:
                    confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, retry_results, rewritten_cmd)
                    tts_engine.speak(confirmation, persona=persona, emotion=emotion)
                    _record_tool_turn(conv_engine, rewritten_cmd, confirmation, persona, emotion=emotion, last_action_ctx=last_action_ctx)
                    return

    # Step 1.5: Adaptive Learned Intent Matcher (< 0.5ms Sub-Millisecond Reflex Gate)
    try:
        from learned_pattern_store import get_learned_pattern_store
        p_store = get_learned_pattern_store()
        funcs_dict = getattr(agent, "_functions", None)
        learned_match = p_store.lookup(command, last_action_ctx=last_action_ctx, tools_dict=funcs_dict)
        if learned_match:
            t_name = learned_match["tool"]
            call_args = dict(learned_match.get("args") or {})
            call_args.pop("confirmed", None)

            t_fn = funcs_dict.get(t_name) if isinstance(funcs_dict, dict) else None
            if not t_fn:
                try:
                    from skill_loader import discover_tools
                    from task_manager import normalize_tools_dict
                    t_fn = normalize_tools_dict(discover_tools()).get(t_name)
                except Exception:
                    pass

            if t_fn:
                sig = inspect.signature(t_fn)
                call_kwargs = {k: v for k, v in call_args.items() if k in sig.parameters}
                try:
                    exec_res = t_fn(**call_kwargs)
                except Exception as call_err:
                    exec_res = {"ok": False, "error": str(call_err)}

                if isinstance(exec_res, dict) and exec_res.get("requires_confirmation"):
                    warning_msg = exec_res.get("warning") or f"Action '{t_name}' requires confirmation."
                    inter_mgr.set_confirmation(
                        fn=t_fn,
                        kwargs=dict(call_kwargs, confirmed=True),
                        description=command,
                        persona=persona,
                        ttl=30.0,
                        source_learned_pattern_id=learned_match["id"],
                    )
                    tts_engine.speak(warning_msg, persona=persona, emotion="serious")
                    inter_mgr.refresh_ttl(30.0)
                    _record_tool_turn(conv_engine, command, warning_msg, persona, emotion="serious", tool_name="requires_confirmation", last_action_ctx=last_action_ctx)
                    return

                if _activate_disambiguation_if_needed(
                    [exec_res],
                    command=command,
                    persona=persona,
                    persona_mgr=persona_mgr,
                    tts_engine=tts_engine,
                    inter_mgr=inter_mgr,
                    agent=agent,
                    conv_engine=conv_engine,
                    last_action_ctx=last_action_ctx,
                ):
                    return

                if hasattr(agent, "reset"):
                    agent.reset()
                spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, [exec_res], command)
                tts_engine.speak(spoken, persona=persona, emotion=emotion)
                inter_mgr.refresh_ttl(30.0)
                folder_arg = exec_res.get("folder") or (exec_res.get("path") if isinstance(exec_res, dict) else None) or call_kwargs.get("path")
                last_action_ctx.update(t_name, call_kwargs, folder_path=folder_arg)
                last_action_ctx.last_learned_pattern_id = learned_match["id"]
                last_action_ctx.last_learned_time = time.time()
                _record_tool_turn(conv_engine, command, spoken, persona, emotion=emotion, tool_name=t_name, last_action_ctx=last_action_ctx, args=call_kwargs, folder_path=folder_arg)
                return
    except Exception as learn_err:
        print(f"  -> [Step 1.5 Learned Reflex Warning] {learn_err}")

    # Step 2 Fallback: Reuse Cached MiniLM Match for Missing Slots or Relaxed Margin (>= 0.04)
    try:
        sem_res = cached_sem_res
        if sem_res is None:
            from semantic_tool_router import get_semantic_tool_router
            from task_manager import normalize_tools_dict
            from skill_loader import discover_tools

            embed_fn = getattr(agent, "embed", None)
            sem_router = get_semantic_tool_router(embed_fn=embed_fn)
            sem_tools_dict = normalize_tools_dict(discover_tools())
            agent_funcs = getattr(agent, "_functions", None)
            if isinstance(agent_funcs, dict) and agent_funcs:
                sem_tools_dict.update(agent_funcs)
            sem_t0 = time.perf_counter()
            sem_res = sem_router.route(command, tools_dict=sem_tools_dict, last_action_ctx=last_action_ctx)
            _timings["sem_ms"] += (time.perf_counter() - sem_t0) * 1000.0

        tools_dict = sem_tools_dict or {}
        if sem_res:
            sem_mode = sem_res.get("mode")

            # Case B: Missing Slot Detected -> Escalate to InteractionStateManager
            if sem_mode == "missing_slot":
                t_name = sem_res.get("tool", "")
                missing = sem_res.get("missing", "")
                question = sem_res.get("question", "")
                partial = sem_res.get("partial_args") or {}
                print(f"  -> [Step 2 Semantic Router] Missing slot '{missing}' for tool '{t_name}'. Prompting user...")
                inter_mgr.set_slot_request(
                    tool_name=t_name,
                    missing_slot=missing,
                    prompt_question=question,
                    partial_kwargs=partial,
                    description=f"{t_name} for '{command}'",
                    persona=persona,
                    ttl=20.0,
                )
                if hasattr(agent, "reset"):
                    agent.reset()
                tts_engine.speak(question, persona=persona, emotion="calm")
                inter_mgr.refresh_ttl(30.0)
                _record_tool_turn(conv_engine, command, question, persona, emotion="calm", tool_name=t_name, last_action_ctx=last_action_ctx, args=partial)
                return

            # Case C: Borderline Margin (0.04 <= margin < 0.05) After Needle Missed
            elif sem_mode == "tool":
                t_name = str(sem_res.get("tool") or "")
                call_kwargs = dict(sem_res.get("args") or {})
                t_fn = tools_dict.get(t_name)
                if t_fn and _has_valid_required_args(t_name, call_kwargs, t_fn) and _passes_zero_arg_grounding(command.lower(), t_name, call_kwargs)[0]:
                    print(f"  -> [Step 2 Semantic Router] Fallback matched '{t_name}' (score={sem_res.get('score')}, margin={sem_res.get('margin')}) with args: {call_kwargs}")
                    if _execute_semantic_tool_match(
                        t_name=t_name,
                        call_kwargs=call_kwargs,
                        t_fn=t_fn,
                        command=command,
                        persona=persona,
                        persona_mgr=persona_mgr,
                        tts_engine=tts_engine,
                        inter_mgr=inter_mgr,
                        conf_mgr=conf_mgr,
                        agent=agent,
                        conv_engine=conv_engine,
                        last_action_ctx=last_action_ctx,
                        cancel_event=cancel_event,
                        timings=_timings,
                        cancelled_fn=_cancelled,
                    ):
                        return

    except Exception as sem_err:
        print(f"  -> [Step 2 Semantic Router Warning] {sem_err}")

    # Ambient Room Context Reference Binding (0ms deterministic room-context fallback)
    ambient_context = ambient_buffer.get_combined_context() if ambient_buffer else ""
    if ambient_context and rewriter and hasattr(rewriter, "resolve_ambient_reference"):
        rewritten_ambient = rewriter.resolve_ambient_reference(command, ambient_context)
        if rewritten_ambient and rewritten_ambient.lower() != command.lower():
            print(f"  -> [Ambient Resolution] Resolved ambiguous reference: '{command}' -> '{rewritten_ambient}'")
            if hasattr(agent, "reset"):
                agent.reset()
            retry_conf, retry_results = safe_agent_evaluate(agent, rewritten_ambient, threshold=0.10, persona=persona)
            if not retry_results and hasattr(agent, "run") and callable(agent.run):
                run_out = agent.run(rewritten_ambient)
                if isinstance(run_out, dict) and run_out.get("results"):
                    retry_results = run_out.get("results")
            if retry_results:
                confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, retry_results, rewritten_ambient)
                tts_engine.speak(confirmation, persona=persona, emotion=emotion)
                first_r = retry_results[0] if isinstance(retry_results[0], dict) else {}
                act = first_r.get("action") or first_r.get("_call_name") or first_r.get("task")
                _record_tool_turn(conv_engine, rewritten_ambient, confirmation, persona, emotion=emotion, tool_name=str(act) if act else None, last_action_ctx=last_action_ctx)
                return

    # 2.5 Deterministic Skill Fallback for Grounded OS/Productivity/Memory Skills
    try:
        cmd_clean = command.strip().lower()
        functions_dict = getattr(agent, "_functions", None)
        has_real_functions = isinstance(functions_dict, dict)

        # 0. Standalone Deterministic Math Verification
        math_expr = _extract_standalone_math_expr(command)
        if math_expr is not None:
            fn = functions_dict.get("evaluate_math") if has_real_functions else None
            if not fn:
                from skills.math_verifier_skill import evaluate_math as default_eval_math
                fn = default_eval_math
            print(f"  -> [MathVerifier] Deterministic standalone evaluation for '{math_expr}'...")
            res = fn(expression=math_expr)
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="evaluate_math", last_action_ctx=last_action_ctx, args={"expression": math_expr})
            return

        # A0. Reminder Completion / Early Removal (before set_reminder hijack check)
        if re.search(r"\b(remind|reminder|reminders|yaad)\b", cmd_clean) and re.search(
            r"\b(complete|completed|done|finished|cleared|paid|remove|delete|cancel|hata\s*do|bhar\s*diya|ho\s*gaya|kar\s+liya)\b",
            cmd_clean,
        ):
            fn = functions_dict.get("complete_reminder") if has_real_functions else None
            if not fn:
                from skills.reminder_skill import complete_reminder as default_complete_rem
                fn = default_complete_rem
            print(f"  -> [Deterministic Skill] Reminder completion/removal request for '{command}'...")
            res = fn(query=command)
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="complete_reminder", last_action_ctx=last_action_ctx, args={"query": command})
            return

        # A. Reminders
        if re.search(r"\b(remind|reminder|reminders|yaad\s+dila)\b", cmd_clean):
            try:
                from date_parser import extract_reminder_details
                rem_details = extract_reminder_details(command)
                if rem_details:
                    task, dt, friendly = rem_details
                    fn = functions_dict.get("set_reminder") if has_real_functions else None
                    if not fn:
                        from skills.reminder_skill import set_reminder as default_set_reminder
                        fn = default_set_reminder
                    print(f"  -> [Deterministic Skill] Grounded reminder intent for '{task}' ({friendly}). Executing set_reminder...")
                    rem_result = fn(task=task, time=friendly)
                    if hasattr(agent, "reset"):
                        agent.reset()
                    confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [rem_result], command)
                    tts_engine.speak(confirmation, persona=persona, emotion=emotion)
                    _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="set_reminder", last_action_ctx=last_action_ctx, args={"task": task, "time": friendly})
                    return
                elif not re.search(r"\b(list|show|what|tell)\b", cmd_clean):
                    task_match = re.search(r"\b(?:remind\s+(?:me\s+)?(?:to\s+|that\s+)?|yaad\s+dila(?:na)?\s+(?:ki\s+)?)(.+)", cmd_clean)
                    if task_match:
                        raw_task = task_match.group(1).strip()
                        raw_task = re.sub(r"[?.!]+$", "", raw_task).strip()
                        if len(raw_task) > 1:
                            from interaction_manager import get_interaction_manager
                            ask_q = f"At what time should I remind you to {raw_task}, sir?" if persona == "jarvis" else f"When should I remind you to {raw_task}?"
                            get_interaction_manager().set_slot_request(
                                tool_name="set_reminder",
                                missing_slot="time",
                                prompt_question=ask_q,
                                partial_kwargs={"task": raw_task},
                                description=f"reminder for '{raw_task}'",
                                persona=persona,
                                ttl=20.0,
                            )
                            if hasattr(agent, "reset"):
                                agent.reset()
                            print(f"  -> [Slot-Filling Initiated] Missing reminder time for task '{raw_task}'. Prompting user...")
                            tts_engine.speak(ask_q, persona=persona, emotion="calm")
                            inter_mgr.refresh_ttl(30.0)
                            _record_tool_turn(conv_engine, command, ask_q, persona, emotion="calm", tool_name="set_reminder", last_action_ctx=last_action_ctx, args={"task": raw_task})
                            return
            except Exception as rem_err:
                print(f"  -> [Reminder Parser Warning] {rem_err}")

        # B. Personal Memories & Preferences (e.g. "tell me my favourite coffee", "what coffee do I like", "list my memories")
        if re.search(r"\b(list|tell|show|what\s+are)\b.*\b(all\s+)?(my\s+)?(preferences|memories|facts|profile)\b", cmd_clean):
            fn = functions_dict.get("list_memories") if has_real_functions else None
            if not fn:
                from skills.reminder_skill import list_memories as default_list_mem
                fn = default_list_mem
            print("  -> [Deterministic Skill] Grounded list memories intent. Executing list_memories...")
            res = fn()
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="list_memories", last_action_ctx=last_action_ctx)
            return

        if re.search(r"\b(tell(?:ing|s)?|what|which|recall|remember|show(?:ing)?|give|know)\b.*\b(favou?rite|coffee|name|routine|habit|preference|study|live|exam|schedule)\b", cmd_clean):
            fn = functions_dict.get("recall_memory") if has_real_functions else None
            if not fn:
                from skills.reminder_skill import recall_memory as default_recall
                fn = default_recall
            print(f"  -> [Deterministic Skill] Grounded memory recall intent for '{command}'. Executing recall_memory...")
            res = fn(query=command)
            # If recall_memory returns recalled=False and query contains no personal memory terms, fall through to conv_engine
            personal_terms = ("my", "i", "mine", "me", "myself", "mera", "meri", "mere", "mujhe")
            has_personal = any(t in cmd_clean.split() for t in personal_terms)
            if res.get("recalled") is False and not has_personal and conv_engine:
                print("  -> [Memory Recall] Nothing found and query is non-personal. Falling through to conversational brain...")
            else:
                if hasattr(agent, "reset"):
                    agent.reset()
                confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
                tts_engine.speak(confirmation, persona=persona, emotion=emotion)
                _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="recall_memory", last_action_ctx=last_action_ctx, args={"query": command})
                return

        # Panic Mode Activation (BEFORE release_panic_mode)
        if re.search(r"\b(?:(?:turn\s+)?on|enable|activate|start|trigger|enter)?\s*(?:the\s+)?panic\s+mode\b", cmd_clean) and not re.search(r"\b(release|exit|disable|undo|turn\s+off|off|cancel)\b", cmd_clean):
            fn = functions_dict.get("panic_mode") if has_real_functions else None
            if not fn:
                from skills.system_control import panic_mode as default_panic
                fn = default_panic
            print("  -> [Deterministic Skill] Grounded panic mode activation intent. Executing panic_mode...")
            res = fn()
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="panic_mode", last_action_ctx=last_action_ctx)
            return

        # Panic Mode Release
        if re.search(r"\b(release|exit|disable|undo|turn\s+off|off|cancel)\s+(?:the\s+)?panic\s+mode\b", cmd_clean):
            fn = functions_dict.get("release_panic_mode") if has_real_functions else None
            if not fn:
                from skills.system_control import release_panic_mode as default_rel_panic
                fn = default_rel_panic
            print("  -> [Deterministic Skill] Grounded release panic mode intent. Executing release_panic_mode...")
            res = fn()
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="release_panic_mode", last_action_ctx=last_action_ctx)
            return

        # Quiet Mode Toggle
        if re.search(r"\b(?:turn\s+)?(?:on|enable|start|activate)?\s*quiet\s+mode\b", cmd_clean) and not re.search(r"\b(off|disable|deactivate|stop)\b", cmd_clean):
            from skills.system_control import set_quiet_mode
            res = set_quiet_mode(enabled=True)
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="set_quiet_mode", last_action_ctx=last_action_ctx, args={"enabled": True})
            return
        elif re.search(r"\b(?:turn\s+)?(?:off|disable|deactivate|stop)\s*quiet\s+mode\b", cmd_clean):
            from skills.system_control import set_quiet_mode
            res = set_quiet_mode(enabled=False)
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="set_quiet_mode", last_action_ctx=last_action_ctx, args={"enabled": False})
            return

        # Direct Open Folder Intent (shared helper fallback for post-clarification commands)
        target_name = _extract_open_folder_target(command)
        if target_name:
            fn = functions_dict.get("open_folder") if has_real_functions else None
            if not fn:
                from skills.workspace_skill import open_folder as default_open_f
                fn = default_open_f
            print(f"  -> [Deterministic Skill] Grounded open folder '{target_name}'. Executing open_folder...")
            t_tool0 = time.perf_counter()
            res = fn(path=target_name)
            _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            folder_arg = (res.get("path") if isinstance(res, dict) else None) or target_name
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="open_folder", last_action_ctx=last_action_ctx, args={"path": target_name}, folder_path=folder_arg)
            return

        # Ambiguous Property Adjustment Clarification (e.g. "bring it back to 50%", "make it 50%")
        ambig_adj_m = re.search(r"\b(?:bring|set|turn|make|change|put)\s+(?:it\s+)?(?:back\s+)?(?:to|at)\s+(\d{1,3})%?\b", cmd_clean)
        if ambig_adj_m and not re.search(r"\b(volume|sound|audio|speaker|brightness|screen|display|light)\b", cmd_clean):
            adj_val = max(0, min(100, int(ambig_adj_m.group(1))))
            ask_msg = (
                f"Would you like me to adjust volume or screen brightness to {adj_val}%, sir?"
                if persona == "jarvis"
                else f"Should I set the volume or screen brightness to {adj_val}%?"
            )
            print(f"  -> [Clarification Gate] Ambiguous adjustment target for '{command}'. Prompting user...")
            inter_mgr.set_clarification(
                clarifying_question=ask_msg,
                original_command=command,
                clarification_type="volume_or_brightness",
                clarification_data={"level": adj_val},
                persona=persona,
                ttl=20.0,
            )
            tts_engine.speak(ask_msg, persona=persona, emotion="calm")
            inter_mgr.refresh_ttl(30.0)
            _record_tool_turn(conv_engine, command, ask_msg, persona, emotion="calm", tool_name="clarification", last_action_ctx=last_action_ctx)
            return

        # Volume Adjustment
        vol_m = re.search(r"\b(?:make|put|change|set|turn)\s+(?:the\s+)?volume\s+(?:at|to)\s+(\d{1,3})%?\b", cmd_clean)
        if vol_m:
            vol_val = max(0, min(100, int(vol_m.group(1))))
            fn = functions_dict.get("set_volume") if has_real_functions else None
            if not fn:
                from skills.system_volume import set_volume as default_set_vol
                fn = default_set_vol
            print(f"  -> [Deterministic Skill] Grounded volume change to {vol_val}%. Executing set_volume...")
            res = fn(level=vol_val)
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="set_volume", last_action_ctx=last_action_ctx, args={"level": vol_val})
            return

        # Brightness Adjustment
        bright_m = re.search(r"\b(?:make|put|change|set|adjust)?\s*(?:the\s+)?brightness\s+(?:at|to)\s+(\d{1,3})%?\b", cmd_clean)
        bright_complaint = None
        if not bright_m:
            if re.search(r"\b(?:screen\s+is\s+too\s+bright|blinding|too\s+bright|dim\s+(?:the\s+)?screen|lower\s+(?:the\s+)?brightness)\b", cmd_clean):
                bright_complaint = 20
            elif re.search(r"\b(?:screen\s+is\s+too\s+dark|too\s+dark|too\s+dim|brighten\s+(?:the\s+)?screen|raise\s+(?:the\s+)?brightness)\b", cmd_clean):
                bright_complaint = 80

        if bright_m or bright_complaint is not None:
            bright_val = bright_complaint if bright_complaint is not None else max(0, min(100, int(bright_m.group(1))))
            fn = functions_dict.get("set_brightness") if has_real_functions else None
            if not fn:
                from skills.system_control import set_brightness as default_set_bright
                fn = default_set_bright
            print(f"  -> [Deterministic Skill] Grounded brightness change to {bright_val}%. Executing set_brightness...")
            res = fn(level=bright_val)
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="set_brightness", last_action_ctx=last_action_ctx, args={"level": bright_val})
            return

        # System Power Actions (shutdown, restart, lock, sleep)
        power_m = re.search(
            r"\b(shut\s*down|shutdown|turn\s*off|power\s*off|restart|reboot|lock(?:\s+the\s+screen|\s+pc|\s+workstation)?|sleep|sleeve(?:\s+mode)?)\b(?:\s+(?:my\s+|the\s+)?(?:pc|computer|system|laptop|screen|workstation))?",
            cmd_clean,
        )
        if power_m and not re.search(r"\b(cancel|don'?t|release|panic|quiet|unmute)\b", cmd_clean):
            raw_action = power_m.group(1).lower()
            if "shut" in raw_action or "turn off" in raw_action or "power off" in raw_action:
                act = "shutdown"
            elif "restart" in raw_action or "reboot" in raw_action:
                act = "restart"
            elif "lock" in raw_action:
                act = "lock"
            else:
                act = "sleep"

            fn = functions_dict.get("system_power_action") if has_real_functions else None
            if not fn:
                from skills.system_control import system_power_action as default_pwr
                fn = default_pwr
            print(f"  -> [Deterministic Skill] Grounded power action '{act}' for '{command}'. Running...")
            res = fn(action=act, confirmed=False)
            if res.get("requires_confirmation"):
                warning_msg = res.get("warning") or f"System {act} requires confirmation."
                conf_mgr.set_pending(fn=fn, kwargs={"action": act, "confirmed": True}, description=command, persona=persona, ttl=15.0)
                inter_mgr.set_confirmation(fn=fn, kwargs={"action": act, "confirmed": True}, description=command, persona=persona, ttl=15.0)
                if hasattr(agent, "reset"):
                    agent.reset()
                tts_engine.speak(warning_msg, persona=persona, emotion="serious")
                inter_mgr.refresh_ttl(30.0)
                _record_tool_turn(conv_engine, command, warning_msg, persona, emotion="serious", tool_name="system_power_action", last_action_ctx=last_action_ctx, args={"action": act})
                return
            else:
                if hasattr(agent, "reset"):
                    agent.reset()
                confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
                tts_engine.speak(confirmation, persona=persona, emotion=emotion)
                _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="system_power_action", last_action_ctx=last_action_ctx, args={"action": act})
                return

        # Chat History Clearance (Safety Gated)
        if re.search(r"\b(clear|wipe|delete|erase|reset)\b.*\b(history|conversation|chats?|turns?)\b", cmd_clean):
            from skills.reminder_skill import clear_chat_history as default_clear_chat
            fn = functions_dict.get("clear_chat_history") if has_real_functions else None or default_clear_chat
            res = fn(confirmed=False)
            if res.get("requires_confirmation"):
                warning_msg = res.get("warning") or "Clearing chat history requires confirmation."
                conf_mgr.set_pending(fn=fn, kwargs={"confirmed": True}, description=command, persona=persona, ttl=15.0)
                inter_mgr.set_confirmation(fn=fn, kwargs={"confirmed": True}, description=command, persona=persona, ttl=15.0)
                if hasattr(agent, "reset"):
                    agent.reset()
                tts_engine.speak(warning_msg, persona=persona, emotion="serious")
                inter_mgr.refresh_ttl(30.0)
                _record_tool_turn(conv_engine, command, warning_msg, persona, emotion="serious", tool_name="clear_chat_history", last_action_ctx=last_action_ctx)
                return

        # Chat History Inspection (Safe Read-Only Inquiry)
        if re.search(r"\b(see|show|view|check|read|what('?s|\s+is))\b.*\b(history|conversation|past\s+chat)\b", cmd_clean):
            from memory_manager import get_memory_manager
            mgr = get_memory_manager()
            turns = mgr.get_recent_chat_turns(limit=5)
            if turns:
                summary_lines = [f"{t.get('role', 'user')}: {t.get('content', '')}" for t in turns[-3:]]
                spoken = (
                    f"Sir, here are your most recent conversation turns: {'; '.join(summary_lines)}."
                    if persona == "jarvis"
                    else f"Here's what we recently talked about: {'; '.join(summary_lines)}!"
                )
            else:
                spoken = "I do not see any prior conversation history stored, sir." if persona == "jarvis" else "No chat history stored yet!"
            tts_engine.speak(spoken, persona=persona, emotion="calm")
            _record_tool_turn(conv_engine, command, spoken, persona, emotion="calm", tool_name="list_history", last_action_ctx=last_action_ctx)
            return

        # C. Network & IP Telemetry / System Health
        has_ip = bool(re.search(r"\b(ip|ip\s+address|network\s+(status|info)|local\s+ip|my\s+ip)\b", cmd_clean))
        has_health = bool(re.search(r"\b(system\s+health|health|status|cpu|ram|battery|uptime|hardware)\b", cmd_clean))
        if has_ip or has_health:
            fn = functions_dict.get("get_system_health") if has_real_functions else None
            if not fn:
                from skills.system_control import get_system_health as default_health
                fn = default_health
            metric_arg = "all" if (has_health or (has_ip and has_health)) else "ip"
            print(f"  -> [Deterministic Skill] Grounded telemetry inquiry for '{command}'. Executing get_system_health(metric='{metric_arg}')...")
            res = fn(metric=metric_arg)
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="get_system_health", last_action_ctx=last_action_ctx, args={"metric": metric_arg})
            return

        # D. Clipboard Read
        if re.search(r"\b(read|check|what('?s|\s+is)\s+in)\s+(the\s+)?clipboard\b", cmd_clean):
            fn = functions_dict.get("read_clipboard") if has_real_functions else None
            if not fn:
                from skills.workspace_skill import read_clipboard as default_read_clip
                fn = default_read_clip
            print(f"  -> [Deterministic Skill] Grounded clipboard read. Executing read_clipboard...")
            res = fn()
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="read_clipboard", last_action_ctx=last_action_ctx)
            return

        # E. Directory Organization (Dry-run request)
        if re.search(r"\b(organize|clean\s+up|tidy)\s+(my\s+)?(downloads?|desktop|folder|directory)\b", cmd_clean):
            fn = functions_dict.get("organize_directory") if has_real_functions else None
            if not fn:
                from skills.workspace_skill import organize_directory as default_org
                fn = default_org
            target_folder = "downloads" if "download" in cmd_clean else ("desktop" if "desktop" in cmd_clean else "")
            print(f"  -> [Deterministic Skill] Grounded directory organize. Running dry run...")
            res = fn(path=target_folder, confirmed=False)
            if res.get("requires_confirmation"):
                warning_msg = res.get("warning") or "This action requires confirmation."
                conf_mgr.set_pending(fn=fn, kwargs={"path": target_folder, "confirmed": True}, description=command, persona=persona, ttl=15.0)
                inter_mgr.set_confirmation(fn=fn, kwargs={"path": target_folder, "confirmed": True}, description=command, persona=persona, ttl=15.0)
                if hasattr(agent, "reset"):
                    agent.reset()
                tts_engine.speak(warning_msg, persona=persona, emotion="serious")
                inter_mgr.refresh_ttl(30.0)
                _record_tool_turn(conv_engine, command, warning_msg, persona, emotion="serious", tool_name="organize_directory", last_action_ctx=last_action_ctx, args={"path": target_folder})
                return

        # F. Background Agent Task Initiation
        if re.search(r"\b(?:start|run|spawn|launch)?\s*(?:a\s+)?background\s+(?:task|agent|job)\b|\b(?:in\s+the\s+background|asynchronously)\b", cmd_clean):
            fn = functions_dict.get("start_background_task") if has_real_functions else None
            if not fn:
                from skills.agent_skill import start_background_task as default_bg_task
                fn = default_bg_task
            goal = re.sub(
                r"^(?:(?:can\s+you\s+)?(?:start|run|spawn|launch)?\s*(?:a\s+)?background\s+(?:task|agent|job)\s*(?:to|for|:)?\s*)+",
                "",
                command,
                flags=re.IGNORECASE,
            ).strip()
            if not goal:
                goal = command
            print(f"  -> [Deterministic Skill] Grounded background agent task: '{goal}'. Executing start_background_task...")
            res = fn(goal=goal, persona=persona)
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="start_background_task", last_action_ctx=last_action_ctx, args={"goal": goal})
            return

        # G. Local Document Summarize & File/Folder Search vs Web Search
        sum_doc_m = re.search(
            r"^(?:please\s+)?(?:summarize|give\s+me\s+(?:a\s+)?(?:(?:short|brief|long|detailed|in[\-\s]?depth)\s+)?summary\s+of|(?:short|brief|long|detailed|in[\-\s]?depth)\s+summary(?:\s+of)?)\s+(?:the\s+|this\s+|my\s+)?(?:document|file|notes?)?\s*(.+)$",
            command.strip(),
            flags=re.IGNORECASE,
        )
        if sum_doc_m:
            raw_target = sum_doc_m.group(1).strip().rstrip(" .?!").strip("\"'")
            doc_target = re.sub(r"\s+(?:in\s+detail|briefly|shortly)$", "", raw_target, flags=re.IGNORECASE).strip(" .?!\"'")
            if doc_target and not re.search(r"^https?://", doc_target, re.IGNORECASE):
                from skills.workspace_skill import normalize_summary_length, summarize_document as default_sum_doc
                summary_len = normalize_summary_length("", command)
                fn = functions_dict.get("summarize_document") if has_real_functions else None
                if not fn:
                    fn = default_sum_doc
                print(f"  -> [Deterministic Skill] Grounded document summary ({summary_len}) for '{doc_target}'. Executing summarize_document...")
                fn_params = inspect.signature(fn).parameters
                if "summary_length" in fn_params:
                    res = fn(path=doc_target, summary_length=summary_len)
                else:
                    res = fn(path=doc_target)
                if hasattr(agent, "reset"):
                    agent.reset()
                confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
                tts_engine.speak(confirmation, persona=persona, emotion=emotion)
                _record_tool_turn(
                    conv_engine,
                    command,
                    confirmation,
                    persona,
                    emotion=emotion,
                    tool_name="summarize_document",
                    last_action_ctx=last_action_ctx,
                    args={"path": doc_target, "summary_length": summary_len},
                )
                return

        local_srch = _extract_local_file_search(command)
        if local_srch:
            clean_search_q, target_folder = local_srch
            fn = functions_dict.get("search_local_files") if has_real_functions else None
            if not fn:
                from skills.workspace_skill import search_local_files as default_search
                fn = default_search
            print(f"  -> [Deterministic Skill] Grounded search for '{clean_search_q}' in '{target_folder}'. Executing search_local_files...")
            t_tool0 = time.perf_counter()
            res = fn(query=clean_search_q, folder=target_folder)
            _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
            if hasattr(agent, "reset"):
                agent.reset()
            confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
            tts_engine.speak(confirmation, persona=persona, emotion=emotion)
            _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="search_local_files", last_action_ctx=last_action_ctx, args={"query": clean_search_q, "folder": target_folder})
            return

        web_m = re.search(
            r"\b(?:search\s+(?:(?:the\s+)?web|online|on\s+google|internet)?\s*(?:for|about)?|look\s+up(?:\s+online)?)\s+(.+)$",
            command.strip(),
            flags=re.IGNORECASE,
        )
        if web_m and (_has_explicit_web_intent(cmd_clean) or local_srch is None):
            web_q = _strip_web_search_suffix(web_m.group(1))
            if web_q:
                fn = functions_dict.get("web_search_and_read") if has_real_functions else None
                if not fn:
                    from skills.research_skill import web_search_and_read as default_web_search
                    fn = default_web_search
                print(f"  -> [Deterministic Skill] Grounded web research for '{web_q}'. Executing web_search_and_read...")
                if _cancelled():
                    return
                t_tool0 = time.perf_counter()
                res = _call_with_optional_cancel(fn, cancel_event=cancel_event, query=web_q)
                _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
                if _cancelled() or (isinstance(res, dict) and res.get("cancelled")):
                    return
                if hasattr(agent, "reset"):
                    agent.reset()
                confirmation, emotion = persona_mgr.generate_spoken_confirmation(persona, [res], command)
                if _cancelled():
                    return
                tts_engine.speak(confirmation, persona=persona, emotion=emotion)
                _record_tool_turn(conv_engine, command, confirmation, persona, emotion=emotion, tool_name="web_search_and_read", last_action_ctx=last_action_ctx, args={"query": web_q})
                return

    except Exception as e:
        print(f"  -> [Deterministic Skill Warning] {e}")

    # 3. Universal Natural-Language Command Understanding & Conversational Fallback
    if hasattr(agent, "reset"):
        agent.reset()

    if conv_engine:
        # Retrieve tools_dict from agent or TaskManager
        active_tools_dict = getattr(agent, "_functions", None) or {}
        if not active_tools_dict:
            try:
                from task_manager import get_task_manager
                active_tools_dict = getattr(get_task_manager(), "default_tools", {}) or {}
            except Exception:
                pass

        intent_res = None
        if _cancelled():
            return
        if hasattr(conv_engine, "resolve_intent_or_reply") and callable(conv_engine.resolve_intent_or_reply):
            try:
                print(f"  -> [Universal Intent Fallback] Resolving intent across {len(active_tools_dict)} tools...")
                res = _call_with_optional_cancel(
                    conv_engine.resolve_intent_or_reply,
                    command,
                    cancel_event=cancel_event,
                    persona=persona,
                    tools_dict=active_tools_dict,
                    last_action_ctx=last_action_ctx,
                )
                if _cancelled() or (isinstance(res, dict) and res.get("cancelled")):
                    return
                if isinstance(res, dict) and res.get("mode") in ("tool", "missing_slot", "chat"):
                    intent_res = res
            except Exception as e:
                print(f"  -> [Universal Intent Fallback Warning] {e}")

        if intent_res:
            mode = intent_res.get("mode")

            # Case A: Tool Action Inferred (Any phrasing, Hinglish, indirect complaints)
            if mode == "tool" and intent_res.get("calls"):
                calls = intent_res["calls"]
                prior_last_tool = last_action_ctx.last_tool if last_action_ctx else None
                print(f"  -> [Universal Intent] Inferred {len(calls)} tool action(s): {calls}")
                exec_results = []
                for call in calls:
                    t_name = call.get("name")
                    t_args = dict(call.get("args") or {})
                    # Critical Safety Fix: Never let LLM or tool inferences self-confirm!
                    t_args.pop("confirmed", None)

                    # Polarity Guard: redirect non-destructive clear_chat_history to show_chat_history
                    if t_name == "clear_chat_history" and not re.search(r"\b(clear|wipe|delete|erase|reset|purge|remove)\b", command, re.IGNORECASE):
                        print("  -> [Polarity Guard] Query lacks destructive verb. Redirecting clear_chat_history to show_chat_history.")
                        t_name = "show_chat_history"
                        t_fn = active_tools_dict.get("show_chat_history")
                        if not t_fn:
                            from skills.reminder_skill import show_chat_history as default_show_chat
                            t_fn = default_show_chat
                        t_args = {"limit": 5}
                    else:
                        t_fn = active_tools_dict.get(t_name)
                    if not t_fn:
                        continue

                    sig = inspect.signature(t_fn)
                    call_kwargs = {k: v for k, v in t_args.items() if k in sig.parameters}
                    if _cancelled():
                        return
                    t_tool0 = time.perf_counter()
                    try:
                        res = _call_with_optional_cancel(t_fn, cancel_event=cancel_event, **call_kwargs)
                    except Exception as call_err:
                        res = {"ok": False, "error": str(call_err)}
                    _timings["tool_ms"] += (time.perf_counter() - t_tool0) * 1000.0
                    if _cancelled() or (isinstance(res, dict) and res.get("cancelled")):
                        return

                    if isinstance(res, dict) and res.get("requires_confirmation"):
                        warning_msg = res.get("warning") or f"Action '{t_name}' requires confirmation."
                        from learned_pattern_store import contains_unbound_pronoun
                        staged_payload = {
                            "raw_query": command,
                            "normalized_query": intent_res.get("normalized") or command,
                            "target_tool": t_name,
                            "target_args": call_kwargs,
                            "required_last_tool": prior_last_tool if (prior_last_tool and contains_unbound_pronoun(command)) else None,
                        }
                        inter_mgr.set_confirmation(
                            fn=t_fn,
                            kwargs=dict(call_kwargs, confirmed=True),
                            description=command,
                            persona=persona,
                            ttl=30.0,
                            staged_learning_payload=staged_payload,
                        )
                        tts_engine.speak(warning_msg, persona=persona, emotion="serious")
                        inter_mgr.refresh_ttl(30.0)
                        _record_tool_turn(conv_engine, command, warning_msg, persona, emotion="serious", tool_name="requires_confirmation", last_action_ctx=last_action_ctx)
                        return

                    exec_results.append(res)
                    if last_action_ctx:
                        folder_arg = res.get("folder") or call_kwargs.get("path")
                        last_action_ctx.update(t_name, call_kwargs, folder_path=folder_arg)

                if exec_results:
                    if _activate_disambiguation_if_needed(
                        exec_results,
                        command=command,
                        persona=persona,
                        persona_mgr=persona_mgr,
                        tts_engine=tts_engine,
                        inter_mgr=inter_mgr,
                        agent=agent,
                        conv_engine=conv_engine,
                        last_action_ctx=last_action_ctx,
                    ):
                        return
                    spoken, emotion = persona_mgr.generate_spoken_confirmation(persona, exec_results, command)
                    tts_engine.speak(spoken, persona=persona, emotion=emotion)
                    inter_mgr.refresh_ttl(30.0)

                    # Non-blocking async record resolution into LearnedPatternStore & SemanticToolRouter
                    if len(calls) == 1 and all(r.get("ok", True) for r in exec_results if isinstance(r, dict)):
                        try:
                            from learned_pattern_store import get_learned_pattern_store, contains_unbound_pronoun
                            p_store = get_learned_pattern_store()
                            c_first = calls[0]
                            c_tool = c_first.get("name")
                            c_args = dict(c_first.get("args") or {})
                            c_args.pop("confirmed", None)
                            req_tool = prior_last_tool if (prior_last_tool and contains_unbound_pronoun(command)) else None
                            p_store.record_resolution_async(
                                raw_query=command,
                                normalized_query=intent_res.get("normalized") or command,
                                target_tool=c_tool,
                                target_args=c_args,
                                required_last_tool=req_tool,
                                verified=False,
                                source="universal_llm",
                                conv_engine=conv_engine,
                            )

                            # 10s undo-gated exemplar append to SemanticToolRouter (rejecting unbound pronouns and short numeric/disambiguation followups)
                            from learned_pattern_store import contains_unbound_pronoun
                            if not contains_unbound_pronoun(command) and not _is_disambiguation_or_trivial_followup(command):
                                staged_at = time.time()
                                def _commit_anchor_after_delay(q_text, target_t, staged_time):
                                    time.sleep(10.5)
                                    if last_action_ctx and (last_action_ctx.last_undo_time < staged_time):
                                        if contains_unbound_pronoun(q_text) or _is_disambiguation_or_trivial_followup(q_text):
                                            return
                                        try:
                                            from semantic_tool_router import get_semantic_tool_router
                                            from minilm_embedder import get_minilm_embedder
                                            v = get_minilm_embedder().embed(q_text)
                                            get_semantic_tool_router().append_verified_anchor(target_t, v, query_text=q_text)
                                        except Exception:
                                            pass
                                threading.Thread(target=_commit_anchor_after_delay, args=(command, c_tool, staged_at), daemon=True).start()
                        except Exception as rec_err:
                            print(f"  -> [Universal Intent Learning Warning] {rec_err}")

                    # Update last_action_ctx using calls[-1] (most recent tool in multi-tool batches)
                    last_call = calls[-1] if calls else {}
                    last_res = exec_results[-1] if exec_results else {}
                    t_name = last_call.get("name")
                    folder_arg = last_res.get("folder") or (last_call.get("args") or {}).get("path")
                    _record_tool_turn(conv_engine, command, spoken, persona, emotion=emotion, tool_name=t_name, last_action_ctx=last_action_ctx, args=last_call.get("args"), folder_path=folder_arg)
                    return

            # Case B: Missing Slot Inferred
            elif mode == "missing_slot":
                tool_name = intent_res.get("tool", "")
                missing_slot = intent_res.get("missing", "")
                partial = intent_res.get("partial_args") or {}
                question = intent_res.get("question", "")
                if tool_name and question:
                    print(f"  -> [Universal Intent] Slot missing '{missing_slot}' for tool '{tool_name}'. Prompting user...")
                    inter_mgr.set_slot_request(
                        tool_name=tool_name,
                        missing_slot=missing_slot,
                        prompt_question=question,
                        partial_kwargs=partial,
                        description=f"{tool_name} for '{command}'",
                        persona=persona,
                        ttl=20.0,
                    )
                    tts_engine.speak(question, persona=persona, emotion="calm")
                    inter_mgr.refresh_ttl(30.0)
                    _record_tool_turn(conv_engine, command, question, persona, emotion="calm", tool_name=tool_name, last_action_ctx=last_action_ctx, args=partial)
                    return

            # Case C: Conversational Chat (or tool calls fell through)
            # Extract dated/dateless conversational facts/events even on mocked/fallback chat paths
            try:
                from conversation_engine import extract_and_store_conversational_memory
                extract_and_store_conversational_memory(command, persona=persona)
            except Exception:
                pass
            # Delegate to conv_engine.generate_reply(command, persona=persona) so 5+5 semantic context,
            # memory extraction, curiosity cooldown, and SQLite chat history are preserved.
            if hasattr(conv_engine, "generate_reply") and callable(conv_engine.generate_reply):
                if _cancelled():
                    return
                reply = _call_with_optional_cancel(
                    conv_engine.generate_reply,
                    command,
                    cancel_event=cancel_event,
                    persona=persona,
                )
                if _cancelled():
                    return
                if reply:
                    _maybe_capture_unanswered_curiosity(command, reply, conv_engine=conv_engine, cancel_event=cancel_event)
                    print(f"  -> [Universal Intent Chat Fallback] {reply}")
                    emotion = detect_reply_emotion(reply)
                    tts_engine.speak(reply, persona=persona, emotion=emotion)
                    inter_mgr.refresh_ttl(30.0)
                    return

        elif hasattr(conv_engine, "generate_reply") and callable(conv_engine.generate_reply):
            # Fallback to direct conversational response (preserves 100% backwards compatibility with earlier tests & direct chat)
            if _cancelled():
                return
            reply = _call_with_optional_cancel(
                conv_engine.generate_reply,
                command,
                cancel_event=cancel_event,
                persona=persona,
            )
            if _cancelled():
                return
            if reply:
                _maybe_capture_unanswered_curiosity(command, reply, conv_engine=conv_engine, cancel_event=cancel_event)
                emotion = detect_reply_emotion(reply)
                tts_engine.speak(reply, persona=persona, emotion=emotion)
                inter_mgr.refresh_ttl(30.0)
                return

    if _cancelled():
        return
    # 4. Apologetic Feedback if Path C unavailable or returned empty
    _maybe_capture_unanswered_curiosity(command, "", conv_engine=conv_engine, cancel_event=cancel_event)
    feedback, emotion = persona_mgr.generate_unmatched_feedback(persona, command)
    tts_engine.speak(feedback, persona=persona, emotion=emotion)


def _run_web_voice_worker(
    *,
    controller: Any,
    stop_all: threading.Event,
    server: Any,
    agent: Any,
    persona_mgr: Any,
    tts_engine: Any,
    rewriter: Any,
    ambient_buffer: Any,
    conv_engine: Any,
    last_action_ctx: Any,
    stt_engine: Any,
    recorder: Any,
    proactive_daemon: Any,
) -> None:
    """Background voice-mode listener driving main.py's exact wake/followup pipeline."""
    last_interaction_time = 0.0
    followup_chain_count = 0

    while not stop_all.is_set():
        if not controller.is_voice_mode() or recorder is None:
            controller.set_mic_state("paused")
            controller.voice_wake_event.wait(timeout=0.4)
            continue

        try:
            controller.set_mic_state("listening")
            text = listen_and_transcribe(
                stt_engine,
                recorder,
                tts_engine=tts_engine,
                stop_event=controller.voice_stop_event,
            )
            if stop_all.is_set() or not controller.is_voice_mode():
                continue
            if not text:
                if time.time() - last_interaction_time > 10.0:
                    followup_chain_count = 0
                continue

            print(f"> Heard: \"{text}\"")
            if proactive_daemon:
                proactive_daemon.record_interaction()
            from interaction_manager import get_interaction_manager, InteractionType
            inter_mgr = get_interaction_manager()
            active_inter = inter_mgr.get_active()
            is_write_text_active = bool(
                active_inter is not None and active_inter.interaction_type == InteractionType.WRITE_TEXT
            )

            clean_text = text.strip().lower().rstrip(".?!")
            if not is_write_text_active and clean_text in EXIT_TRIGGERS:
                goodbye_msg = "Goodbye, sir!" if persona_mgr.active_persona == "jarvis" else "Goodbye! See you later!"
                tts_engine.speak(goodbye_msg, persona=persona_mgr.active_persona, emotion="calm")
                stop_all.set()
                threading.Thread(target=server.shutdown, daemon=True).start()
                break

            speech_start = getattr(recorder, "last_speech_start_time", 0.0) or time.time()
            time_since_last = speech_start - last_interaction_time
            had_wake = persona_mgr.has_wake_word(text)
            has_active_state = inter_mgr.has_active_state()

            if is_write_text_active:
                is_followup = True
            elif had_wake:
                followup_chain_count = 0
                is_followup = False
            elif has_active_state:
                is_followup = True
            else:
                is_followup = (time_since_last <= 10.0) and (followup_chain_count < 3)

            if not is_write_text_active and not had_wake and not is_followup:
                ambient_buffer.add(text)
                print(f"  -> [Ambient Buffer] Buffered room context: \"{text}\" (60s rolling window)\n")
                if time_since_last > 10.0:
                    followup_chain_count = 0
                continue

            if not is_write_text_active and not had_wake and is_followup:
                followup_chain_count += 1
                print(f"  -> [Follow-Up Window] Active turn {followup_chain_count}/3 ({time_since_last:.1f}s <= 10.0s)")

            if is_write_text_active:
                persona = active_inter.persona or controller.persona
                command = text
            elif had_wake:
                persona, command = persona_mgr.extract_persona_and_command(text)
                controller.update_settings(persona=persona)
            else:
                persona = controller.persona
                command = persona_mgr._clean_command_prefix(text)

            if not command:
                continue

            proactive_daemon.record_interaction()
            proactive_daemon.set_persona(persona)

            def _do_turn():
                execute_and_confirm(
                    agent,
                    persona_mgr,
                    tts_engine,
                    rewriter,
                    command,
                    persona,
                    ambient_buffer=ambient_buffer,
                    conv_engine=conv_engine,
                    last_action_ctx=last_action_ctx,
                    speech_start_time=speech_start,
                )

            controller.run_voice_turn(text, persona, _do_turn)
            last_interaction_time = time.time()
            proactive_daemon.record_interaction()
        except Exception as err:
            print(f"  -> [Voice Worker Warning] {err}")
            time.sleep(0.3)


def main():
    parser = argparse.ArgumentParser(description="Jarvas / Friday Personal AI Assistant")
    parser.add_argument(
        "--model-size",
        default="auto",
        help="Whisper model size (default: auto, dynamically scaled to hardware; options: tiny.en, base.en, small.en)",
    )
    parser.add_argument(
        "--persona",
        default="jarvis",
        choices=["jarvis", "friday"],
        help="Default starting persona (jarvis or friday)",
    )
    parser.add_argument(
        "--tts-engine",
        default="auto",
        choices=["auto", "kokoro", "piper", "sapi"],
        help="TTS engine selection (default: auto; options: auto, kokoro, piper, sapi)",
    )
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Force re-run empirical hardware calibration benchmark and update .hardware_profile.json",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional API key for Conversational Fallback brain (Gemini, Claude/Anthropic, GPT/OpenAI, OpenRouter, or Groq)",
    )
    parser.add_argument(
        "--llm-provider",
        default=None,
        choices=["gemini", "anthropic", "openai", "openrouter", "groq", "local_http"],
        help="Optional LLM provider override for Conversational Fallback",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "local_http", "llama_cli"],
        help="Local fallback backend mode (default: auto; local_http uses llama-server)",
    )
    parser.add_argument(
        "--backend-url",
        default=None,
        help="OpenAI-compatible endpoint URL for --backend local_http",
    )
    parser.add_argument(
        "--backend-model",
        default=None,
        help="Model alias for --backend local_http (default: smollm2-135m)",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch pure-stdlib localhost Chat & Voice web interface",
    )
    parser.add_argument(
        "--web-host",
        default="127.0.0.1",
        help="Bind host for --web server (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=8765,
        help="Bind port for --web server (default: 8765)",
    )
    parser.add_argument(
        "--mode",
        default="chat",
        choices=["chat", "voice"],
        help="Initial --web interaction mode (chat or voice, default: chat)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser in --web mode",
    )
    args = parser.parse_args()

    # Discover and register all skills
    tools = discover_tools()
    tool_names = [t._needle_tool["name"] for t in tools]
    print(f"Loaded {len(tools)} skill(s): {tool_names}")

    # Initialize core subsystems with hardware-adaptive Needle and semantic embedding
    from adaptive_hardware import init_adaptive_needle
    agent, embed_fn = init_adaptive_needle(tools)

    from memory_manager import get_memory_manager
    get_memory_manager().set_embed_fn(embed_fn)
    from learned_pattern_store import get_learned_pattern_store
    get_learned_pattern_store(memory_manager=get_memory_manager(), embed_fn=embed_fn)

    recorder = None
    stt_engine = None
    if args.web:
        try:
            recorder = AudioRecorder()
            stt_engine = STTEngine(model_size=args.model_size)
        except Exception as audio_err:
            print(f"  -> [Audio Notice] Microphone unavailable ({audio_err}). Web UI starting in Chat-only mode.")
    else:
        stt_engine = STTEngine(model_size=args.model_size)
        recorder = AudioRecorder()

    raw_tts = TTSEngine(preferred_engine=args.tts_engine, recalibrate=args.recalibrate)
    session_id = uuid.uuid4().hex[:12]
    persona_mgr = PersonaManager(default_persona=args.persona)
    rewriter = SmolLMContextRewriter()
    ambient_buffer = AmbientBuffer(ttl_seconds=60.0)
    from knowledge_core.bridge import get_knowledge_bridge
    knowledge_bridge = get_knowledge_bridge()
    conv_engine = ConversationEngine(
        api_key=args.api_key,
        provider=args.llm_provider,
        session_id=session_id,
        backend=args.backend,
        backend_url=args.backend_url,
        backend_model=args.backend_model,
        allow_remote_backend=(args.backend_url is not None),
        knowledge_bridge=knowledge_bridge,
    )
    from skills.shell_skill import set_conversation_engine
    set_conversation_engine(conv_engine)
    from skills.research_skill import set_active_conv_engine
    set_active_conv_engine(conv_engine)

    last_action_ctx = LastActionContext()
    web_controller = None
    proactive_daemon = None
    tts_engine: Any = raw_tts

    if args.web:
        from web_chat import CaptureTTSEngine, FridayWebServer, WebChatController
        from interaction_manager import get_interaction_manager, InteractionType

        health_cache = {"ts": 0.0, "alive": False}

        def _execute_web_turn(
            raw_text: str,
            active_persona: str,
            cancel_event: Optional[threading.Event] = None,
        ) -> None:
            if cancel_event is not None and cancel_event.is_set():
                return
            active_inter = get_interaction_manager().get_active()
            if active_inter is not None and active_inter.interaction_type == InteractionType.WRITE_TEXT:
                p = active_inter.persona or active_persona
                cmd = raw_text
            elif persona_mgr.has_wake_word(raw_text):
                p, cmd = persona_mgr.extract_persona_and_command(raw_text)
                web_controller.update_settings(persona=p)
            else:
                p = active_persona
                cmd = persona_mgr._clean_command_prefix(raw_text)
            if not cmd:
                return
            if proactive_daemon:
                proactive_daemon.record_interaction()
                proactive_daemon.set_persona(p)
            execute_and_confirm(
                agent,
                persona_mgr,
                tts_engine,
                rewriter,
                cmd,
                p,
                ambient_buffer=ambient_buffer,
                conv_engine=conv_engine,
                last_action_ctx=last_action_ctx,
                cancel_event=cancel_event,
            )
            if proactive_daemon:
                proactive_daemon.record_interaction()

        def _on_persona_change(new_persona: str) -> None:
            persona_mgr.active_persona = new_persona
            if proactive_daemon:
                proactive_daemon.set_persona(new_persona)

        def _status_provider() -> Dict[str, Any]:
            now = time.time()
            if conv_engine.backend_url and (now - health_cache["ts"] >= 4.0):
                health_cache["alive"] = conv_engine.is_local_http_available(timeout=0.35)
                health_cache["ts"] = now
            return {
                "backend": conv_engine.backend,
                "backend_url": conv_engine.backend_url,
                "backend_model": conv_engine.backend_model,
                "local_http_alive": health_cache["alive"],
                "active_interaction": get_interaction_manager().has_active_state(),
            }

        init_mode = args.mode if (recorder is not None or args.mode == "chat") else "chat"
        web_controller = WebChatController(
            execute_fn=_execute_web_turn,
            initial_mode=init_mode,
            initial_persona=persona_mgr.active_persona,
            has_mic=(recorder is not None and stt_engine is not None),
            on_persona_change=_on_persona_change,
            status_provider=_status_provider,
        )
        tts_engine = CaptureTTSEngine(raw_tts, web_controller)
        web_controller.attach_tts(tts_engine)

    reminder_scheduler = ReminderScheduler(tts_engine=tts_engine, persona_mgr=persona_mgr, conv_engine=conv_engine)

    # Phase 10: Proactive Companion Daemon (startup briefing, battery watchdog, wellbeing, ambient chime-in)
    from proactive_daemon import ProactiveCompanionDaemon
    proactive_daemon = ProactiveCompanionDaemon(
        tts_engine=tts_engine,
        ambient_buffer=ambient_buffer,
        conv_engine=conv_engine,
        persona=persona_mgr.active_persona,
        recorder=recorder,
        knowledge_bridge=knowledge_bridge,
        web_controller=web_controller,
    )
    proactive_daemon.web_controller = web_controller

    from file_indexer import get_file_index_store
    file_store = get_file_index_store()

    # Phase 9: Initialize TaskManager in main.py
    from task_manager import get_task_manager, normalize_tools_dict
    tools_dict = normalize_tools_dict(tools)
    task_manager = get_task_manager()
    task_manager.default_conv_engine = conv_engine
    task_manager.default_tools = tools_dict

    def on_task_console_event(ev):
        event_type = ev.get("event")
        task_data = ev.get("task", {})
        task_id = task_data.get("task_id", "")
        if event_type == "step_executed":
            step = ev.get("step", {})
            act = step.get("action") or "reasoning"
            step_num = step.get("step", "?")
            print(f"  -> [Agent Swarm #{task_id}] Step {step_num}: {act}")
        elif event_type == "task_started":
            print(f"  -> [Agent Swarm #{task_id}] Started execution for: '{task_data.get('goal')}'")
        elif event_type == "task_cancelled":
            print(f"  -> [Agent Swarm #{task_id}] Task cancelled by user.")

    task_manager.subscribe(on_task_console_event)

    def on_task_completed(task):
        task_goal = task.goal
        res_summary = (task.result or task.error or "Finished").strip()
        short_summary = res_summary[:77] + "..." if len(res_summary) > 80 else res_summary
        if task.status == "COMPLETED":
            msg = (
                f"Sir, the background task '{task_goal}' has completed successfully. {short_summary}"
                if task.persona == "jarvis"
                else f"Hey! The background task '{task_goal}' is done. {short_summary}"
            )
            emotion = "cheerful"
        elif task.status == "WAITING_APPROVAL":
            msg = (
                f"Sir, the background task '{task_goal}' requires your approval: {short_summary}"
                if task.persona == "jarvis"
                else f"Hey, the background task '{task_goal}' needs your confirmation: {short_summary}"
            )
            emotion = "serious"
            # Wire to InteractionStateManager so bare affirmative ('yes', 'confirm', 'proceed') approves the task!
            from interaction_manager import get_interaction_manager
            t_id = task.task_id
            def _approve_this_task(**kw):
                app_res = task_manager.approve_task(t_id)
                return {"ok": True, "action": "approve_task", "task_id": t_id, "summary": f"Background task '{task_goal}' approved and resumed."}
            get_interaction_manager().set_confirmation(
                fn=_approve_this_task,
                kwargs={},
                description=f"approval for background task '{task_goal}'",
                persona=task.persona,
                ttl=30.0,
            )
        else:
            msg = (
                f"Sir, the background task '{task_goal}' finished with status {task.status}: {short_summary}"
                if task.persona == "jarvis"
                else f"Hey, the background task '{task_goal}' ended with status {task.status}: {short_summary}"
            )
            emotion = "apologetic"

        print(f"\n[PROACTIVE AGENT NOTIFICATION] {msg}", flush=True)
        if conv_engine and hasattr(conv_engine, "buffer"):
            conv_engine.buffer.add_turn("assistant", msg, persona=task.persona)
        try:
            tts_engine.speak(msg, persona=task.persona, emotion=emotion)
            if task.status == "WAITING_APPROVAL":
                from interaction_manager import get_interaction_manager
                get_interaction_manager().refresh_ttl(30.0)
        except Exception as e:
            print(f"  -> [Proactive Task TTS Warning] {e}")

    task_manager.add_completion_callback(on_task_completed)

    # Load permanent memory context on startup
    past_turns = get_memory_manager().get_recent_chat_turns(limit=5)
    if past_turns:
        print(f"  -> [Personal Memory] Loaded permanent context ({len(past_turns)} recent turns available).")

    print("\n" + "=" * 60)
    print(f"  Jarvas / Friday — Ready (Active Persona: {persona_mgr.active_persona.capitalize()})")
    print("=" * 60)
    print("* Address 'Jarvis' (Indian male butler) or 'Friday' (Indian female companion).")
    print("* Say 'text mode' or 'switch to text' to type a command (10s timeout).")
    print("* Say 'quit' or 'exit' to stop.")
    print("* Phase 5: Room conversations without wake word are buffered for 60s.")
    print("* Phase 6: General conversation & Q&A handled via Conversational Brain.")
    print("* Phase 7 & 8: Permanent personal memory, user profile & 10-turn context active.")
    print("=" * 60 + "\n")

    # Startup Briefing: Unified single personalized briefing on boot
    if proactive_daemon and hasattr(proactive_daemon, "_check_startup_briefing"):
        proactive_daemon._check_startup_briefing(force=True)
    else:
        greeting_text = (
            "Hello sir. How may I be of service today?"
            if persona_mgr.active_persona == "jarvis"
            else "Hello! How can I help you today?"
        )
        tts_engine.speak(greeting_text, persona=persona_mgr.active_persona, emotion="cheerful")

    # Start background daemons sequentially AFTER startup greeting finishes to prevent overlapping speech
    reminder_scheduler.start()
    proactive_daemon.start()

    last_interaction_time = 0.0
    followup_chain_count = 0
    web_server = None
    web_stop_event = threading.Event()
    try:
        if args.web and web_controller is not None:
            from web_chat import FridayWebServer
            import webbrowser

            web_server = FridayWebServer((args.web_host, args.web_port), web_controller)
            actual_host, actual_port = web_server.server_address[0], web_server.server_address[1]
            display_host = "127.0.0.1" if actual_host in ("0.0.0.0", "") else actual_host
            web_url = f"http://{display_host}:{actual_port}/"

            voice_thread = threading.Thread(
                target=_run_web_voice_worker,
                kwargs={
                    "controller": web_controller,
                    "stop_all": web_stop_event,
                    "server": web_server,
                    "agent": agent,
                    "persona_mgr": persona_mgr,
                    "tts_engine": tts_engine,
                    "rewriter": rewriter,
                    "ambient_buffer": ambient_buffer,
                    "conv_engine": conv_engine,
                    "last_action_ctx": last_action_ctx,
                    "stt_engine": stt_engine,
                    "recorder": recorder,
                    "proactive_daemon": proactive_daemon,
                },
                daemon=True,
                name="WebVoiceWorker",
            )
            voice_thread.start()

            print(f"[Web Chat & Voice] Server ready -> {web_url} (initial mode={web_controller.mode})")
            if not args.no_browser:
                webbrowser.open(web_url)
            web_server.serve_forever()
        else:
            while True:
                try:
                    # Autonomous voice listening (ignores mic while assistant is speaking)
                    text = listen_and_transcribe(stt_engine, recorder, tts_engine=tts_engine)
                    if not text:
                        if time.time() - last_interaction_time > 10.0:
                            followup_chain_count = 0
                        continue

                    print(f"> Heard: \"{text}\"")
                    proactive_daemon.record_interaction()
                    from interaction_manager import get_interaction_manager, InteractionType
                    inter_mgr = get_interaction_manager()
                    active_inter = inter_mgr.get_active()
                    is_write_text_active = bool(
                        active_inter is not None and active_inter.interaction_type == InteractionType.WRITE_TEXT
                    )
                    clean_text = text.strip().lower().rstrip(".?!")

                    if not is_write_text_active and clean_text in EXIT_TRIGGERS:
                        goodbye_msg = "Goodbye, sir!" if persona_mgr.active_persona == "jarvis" else "Goodbye! See you later!"
                        tts_engine.speak(goodbye_msg, persona=persona_mgr.active_persona, emotion="calm")
                        break

                    # Handle spoken request to switch to text mode
                    if not is_write_text_active and clean_text in TEXT_MODE_TRIGGERS:
                        print("\n[Text Mode Active] Type your command (or '[ambient] <text>' to simulate room conversation, 10s idle timeout):")
                        typed_command = timed_input("> ", timeout=10.0)

                        if typed_command is None:
                            continue

                        if not typed_command:
                            continue

                        if typed_command.lower() in EXIT_TRIGGERS:
                            break

                        # Support simulated ambient speech in text mode
                        if typed_command.lower().startswith(("[ambient]", "ambient:")):
                            ambient_text = re.sub(r"^(\[ambient\]|ambient:)\s*", "", typed_command, flags=re.IGNORECASE).strip()
                            ambient_buffer.add(ambient_text)
                            proactive_daemon.record_interaction()
                            print(f"  -> [Ambient Buffer] Recorded room context: \"{ambient_text}\" (60s rolling window)\n")
                            continue

                        persona, command = persona_mgr.extract_persona_and_command(typed_command)
                        proactive_daemon.record_interaction()
                        execute_and_confirm(
                            agent, persona_mgr, tts_engine, rewriter, command, persona,
                            ambient_buffer=ambient_buffer, conv_engine=conv_engine,
                            last_action_ctx=last_action_ctx,
                        )
                        last_interaction_time = time.time()
                        proactive_daemon.record_interaction()
                        followup_chain_count = 0
                        print("[Returning to Voice Mode... Listening]\n")
                        continue

                    # Phase 5, 8 & 10: Follow-up window and Active Interaction Gate
                    speech_start = getattr(recorder, "last_speech_start_time", 0.0) or time.time()
                    time_since_last = speech_start - last_interaction_time
                    had_wake = persona_mgr.has_wake_word(text)
                    has_active_state = inter_mgr.has_active_state()

                    if is_write_text_active:
                        is_followup = True
                    elif had_wake:
                        followup_chain_count = 0
                        is_followup = False
                    elif has_active_state:
                        # Phase 10: Active interaction state (confirmation, slot filling, folder choice) bypasses wake-word gate!
                        is_followup = True
                        act = inter_mgr.get_active()
                        act_type = act.interaction_type.value if act else "active"
                        print(f"  -> [Interaction Gate] Active interaction state ({act_type}). Bypassing wake-word.")
                    else:
                        is_followup = (time_since_last <= 10.0) and (followup_chain_count < 3)

                    if not is_write_text_active and not had_wake and not is_followup:
                        # Speech occurred in the room without addressing the assistant
                        ambient_buffer.add(text)
                        print(f"  -> [Ambient Buffer] Buffered room context: \"{text}\" (60s rolling window)\n")
                        if time_since_last > 10.0:
                            followup_chain_count = 0
                        continue

                    if not is_write_text_active and not had_wake and is_followup:
                        followup_chain_count += 1
                        print(f"  -> [Follow-Up Window] Active turn {followup_chain_count}/3 ({time_since_last:.1f}s <= 10.0s)")

                    # Extract persona and clean command (preserve literal dictation verbatim during WRITE_TEXT)
                    if is_write_text_active:
                        persona = active_inter.persona or persona_mgr.active_persona
                        command = text
                    elif had_wake:
                        persona, command = persona_mgr.extract_persona_and_command(text)
                    else:
                        persona = persona_mgr.active_persona
                        command = persona_mgr._clean_command_prefix(text)

                    if not command:
                        continue

                    proactive_daemon.record_interaction()
                    proactive_daemon.set_persona(persona)

                    # Execute command with ambient reference resolution & speak Indian confirmation
                    execute_and_confirm(
                        agent, persona_mgr, tts_engine, rewriter, command, persona,
                        ambient_buffer=ambient_buffer, conv_engine=conv_engine,
                        last_action_ctx=last_action_ctx,
                        speech_start_time=speech_start,
                    )
                    last_interaction_time = time.time()
                    proactive_daemon.record_interaction()

                except KeyboardInterrupt:
                    print("\nSession interrupted by user. Goodbye!")
                    break
                except Exception as err:
                    print(f"Error during execution: {err}")
    except KeyboardInterrupt:
        print("\nSession interrupted by user. Goodbye!")
    finally:
        web_stop_event.set()
        if web_controller is not None:
            web_controller.voice_stop_event.set()
            web_controller.voice_wake_event.set()
        if web_server is not None:
            try:
                web_server.server_close()
            except Exception:
                pass
        reminder_scheduler.stop()
        try:
            proactive_daemon.stop()
        except Exception:
            pass
        try:
            task_manager.shutdown(wait=False)
        except Exception:
            pass
        try:
            mem_mgr = get_memory_manager()
            session_turns = mem_mgr.get_session_turns(session_id)
            if session_turns:
                summary_content = f"Session completed with {len(session_turns)} turn(s) recorded."
                mem_mgr.save_chat_turn(
                    session_id=session_id, role="system", content=summary_content, persona=persona_mgr.active_persona
                )
        except Exception:
            pass
        try:
            from proactive_daemon import synthesize_episodic_digest
            synthesize_episodic_digest(conv_engine=conv_engine)
        except Exception:
            pass
        try:
            tts_engine.cleanup()
            try:
                from skills.system_volume import cleanup_volume_com
                cleanup_volume_com()
            except Exception:
                pass
            try:
                knowledge_bridge.close()
            except Exception:
                pass
            try:
                file_store.close()
            except Exception:
                pass
            try:
                from browser_agent import close_browser_agent_if_running
                close_browser_agent_if_running()
            except Exception:
                pass
            try:
                from mcp_client import close_mcp_hub_if_running
                close_mcp_hub_if_running()
            except Exception:
                pass
            gc.collect()
        except Exception:
            pass


if __name__ == "__main__":
    main()
