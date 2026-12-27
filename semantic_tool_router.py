"""semantic_tool_router.py - Zero-Training 16-Anchor Semantic Tool Router.

Phase 12 Core Engine:
- Precomputes / loads L2-normalized anchor matrix A (shape=(M, 384)) from model/tool_anchors.npz (<15ms load).
- Sub-millisecond BLAS cosine matrix product: scores = A @ q_vec (<0.3ms).
- Compound metric scoring: 0.70 * top1 + 0.30 * ((top1 + top2) / 2).
- Strict 5-guardrail safety floor:
  1. Class 0 OOD Sink ('general_chat') -> returns {"mode": "chat_sink"} to invoke conv_engine directly.
  2. Score threshold (>= 0.70) and margin check (best - runner_up >= 0.04).
  3. Domain noun collision check (volume vs brightness vs power).
  4. Polarity guards (panic mode, chat history clear vs show, quiet mode on vs off).
  5. Never self-confirms (confirmed=False).
- Smart directional & multilingual slot extraction:
  - Dim / quieter / complaints -> level=20
  - Brighter / louder / complaints -> level=80
  - Type-safe slot injection via templatize_query & cast_tool_arguments.
  - Missing mandatory parameters return {"mode": "missing_slot", ...}.
- Zero-training dynamic anchor growth (10s undo-gated exemplar expansion).
"""

import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from learned_pattern_store import (
    cast_tool_arguments,
    check_domain_noun_collision,
    templatize_query,
)
from tool_anchors import TOOL_ANCHORS

logger = logging.getLogger("semantic_tool_router")

ROOT_DIR = Path(__file__).parent.resolve()
ANCHORS_CACHE_PATH = ROOT_DIR / "model" / "tool_anchors.npz"
USER_ANCHORS_PATH = ROOT_DIR / "model" / "tool_anchors_user.npz"

# Directional & Complaint Cue Patterns for Volume and Brightness
LOWER_CUES = re.compile(
    r"\b(kam|dheere|halki|mand|low|lower|dim|darker|quieter|down|blinding|chubh|blasting|loud|too\s+loud|too\s+bright|hurting|eyes?\s+hurting)\b",
    re.IGNORECASE,
)
RAISE_CUES = re.compile(
    r"\b(badha|badhao|zyada|unchi|tej\s+karo|up|higher|brighter|louder|too\s+dark|sunai\s+nahi|andhera|too\s+dim)\b",
    re.IGNORECASE,
)
MUTE_CUES = re.compile(r"\b(mute|chup|band\s+karo|silence|shant)\b", re.IGNORECASE)
UNMUTE_CUES = re.compile(r"\b(unmute|chalu|audio\s+on|sound\s+on)\b", re.IGNORECASE)


def compute_anchors_hash(anchors_dict: Dict[str, List[str]], dim: int) -> str:
    """Compute deterministic SHA256 signature for anchors dictionary and embedding dimension."""
    hasher = hashlib.sha256()
    hasher.update(str(dim).encode("utf-8"))
    for tool_name in sorted(anchors_dict.keys()):
        hasher.update(tool_name.encode("utf-8"))
        for text in anchors_dict[tool_name]:
            hasher.update(text.strip().lower().encode("utf-8"))
    return hasher.hexdigest()[:16]


def is_valid_embed_fn(fn: Any) -> bool:
    """Return True if fn is a real, non-mock embedding function producing a 1D vector."""
    if fn is None or not callable(fn):
        return False
    if hasattr(fn, "_mock_name") or hasattr(fn, "assert_called") or "Mock" in type(fn).__name__:
        return False
    try:
        sample = fn("test")
        if sample is not None and isinstance(sample, np.ndarray) and sample.ndim == 1 and sample.shape[0] in (128, 384, 3072):
            return True
    except Exception:
        return False
    return False


class SemanticToolRouter:
    """Zero-Training 16-Anchor Semantic Cosine Router for Sub-Millisecond Skill Intent Resolution."""

    _instance: Optional["SemanticToolRouter"] = None
    _singleton_lock = threading.Lock()

    def __init__(self, embed_fn: Optional[Callable[[str], np.ndarray]] = None):
        self._lock = threading.RLock()
        self.embed_fn = embed_fn if is_valid_embed_fn(embed_fn) else None
        self.dim = 384

        self.tool_names: List[str] = []
        self.anchor_texts: List[str] = []
        self.anchor_tools: List[str] = []
        self.matrix_A: Optional[np.ndarray] = None  # Shape: (M, dim)
        self.tool_indices: Dict[str, List[int]] = {}

        # User-appended exemplar anchors (10s undo gated)
        self.user_anchors: List[Dict[str, Any]] = []

        self._ensure_embedder()
        self.load_or_build_anchors()

    @classmethod
    def get_instance(cls, embed_fn: Optional[Callable[[str], np.ndarray]] = None) -> "SemanticToolRouter":
        if cls._instance is None:
            with cls._singleton_lock:
                if cls._instance is None:
                    cls._instance = cls(embed_fn=embed_fn)
        elif is_valid_embed_fn(embed_fn) and cls._instance.embed_fn != embed_fn:
            cls._instance.set_embed_fn(embed_fn)
        return cls._instance

    def set_embed_fn(self, embed_fn: Callable[[str], np.ndarray]) -> None:
        if not is_valid_embed_fn(embed_fn):
            return
        with self._lock:
            test_v = embed_fn("test")
            self.embed_fn = embed_fn
            self.dim = int(test_v.shape[0])
            self.load_or_build_anchors(force_rebuild=True)

    def _ensure_embedder(self) -> None:
        if self.embed_fn is None:
            try:
                from minilm_embedder import get_minilm_embedder
                minilm = get_minilm_embedder()
                self.embed_fn = minilm.embed
                self.dim = minilm.dim
            except Exception:
                from minilm_embedder import fallback_128_hash_embed
                self.embed_fn = fallback_128_hash_embed
                self.dim = 128

    def load_or_build_anchors(self, force_rebuild: bool = False) -> None:
        """Load precomputed anchor matrix from disk or compute embeddings with zero-training."""
        with self._lock:
            self._ensure_embedder()
            current_hash = compute_anchors_hash(TOOL_ANCHORS, self.dim)

            # Try loading cached npz
            if not force_rebuild and ANCHORS_CACHE_PATH.exists():
                try:
                    data = np.load(str(ANCHORS_CACHE_PATH), allow_pickle=True)
                    cached_hash = str(data["hash"])
                    if cached_hash == current_hash and data["matrix_A"].shape[1] == self.dim:
                        self.matrix_A = data["matrix_A"].astype(np.float32)
                        self.anchor_tools = list(data["anchor_tools"])
                        self.anchor_texts = list(data["anchor_texts"])
                        self._reindex_tools()
                        self._load_user_anchors()
                        print(f"  -> [Semantic Tool Router] Loaded {len(self.anchor_tools)} anchors for {len(self.tool_indices)} tools from cache (<15ms).")
                        return
                except Exception as e:
                    logger.warning(f"Failed to load cached tool_anchors.npz: {e}")

            # Build anchors
            print(f"  -> [Semantic Tool Router] Pre-embedding {sum(len(v) for v in TOOL_ANCHORS.values())} anchors across {len(TOOL_ANCHORS)} tools...")
            texts: List[str] = []
            tools: List[str] = []
            for t_name, anchor_list in TOOL_ANCHORS.items():
                for a_text in anchor_list:
                    texts.append(a_text)
                    tools.append(t_name)

            embeddings: List[np.ndarray] = []
            for t in texts:
                vec = self.embed_fn(t)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-9:
                    vec = vec / norm
                embeddings.append(vec.astype(np.float32))

            mat = np.stack(embeddings, axis=0)
            self.matrix_A = mat
            self.anchor_texts = texts
            self.anchor_tools = tools
            self._reindex_tools()

            # Save to disk cache
            try:
                ANCHORS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    str(ANCHORS_CACHE_PATH),
                    matrix_A=self.matrix_A,
                    anchor_tools=np.array(self.anchor_tools),
                    anchor_texts=np.array(self.anchor_texts),
                    hash=current_hash,
                )
                print(f"  -> [Semantic Tool Router] Cached {len(texts)} anchors to {ANCHORS_CACHE_PATH.name}.")
            except Exception as e:
                logger.warning(f"Failed to save anchors cache: {e}")

            self._load_user_anchors()

    def _reindex_tools(self) -> None:
        self.tool_indices = {}
        for idx, t in enumerate(self.anchor_tools):
            self.tool_indices.setdefault(t, []).append(idx)
        self.tool_names = sorted(list(self.tool_indices.keys()))

    def _load_user_anchors(self) -> None:
        """Load user-verified exemplar anchors appended over time, filtering out any poisoned pronoun anchors."""
        self.user_anchors = []
        if not USER_ANCHORS_PATH.exists():
            return
        try:
            from learned_pattern_store import contains_unbound_pronoun
            data = np.load(str(USER_ANCHORS_PATH), allow_pickle=True)
            user_mats = data["user_matrix"].astype(np.float32)
            user_tools = list(data["user_tools"])
            user_texts = list(data["user_texts"])
            if user_mats.shape[0] > 0 and user_mats.shape[1] == self.dim:
                valid_mats = []
                valid_tools = []
                valid_texts = []
                for i in range(user_mats.shape[0]):
                    txt = user_texts[i] if i < len(user_texts) else ""
                    if txt and contains_unbound_pronoun(txt):
                        continue
                    valid_mats.append(user_mats[i])
                    valid_tools.append(user_tools[i])
                    valid_texts.append(txt)

                self.user_anchors = []
                if valid_mats:
                    clean_matrix = np.stack(valid_mats, axis=0)
                    for i in range(len(valid_tools)):
                        self.user_anchors.append({
                            "tool": valid_tools[i],
                            "vec": clean_matrix[i],
                            "text": valid_texts[i],
                            "created_at": time.time(),
                        })
                    self.matrix_A = np.concatenate([self.matrix_A, clean_matrix], axis=0)
                    self.anchor_tools.extend(valid_tools)
                    self.anchor_texts.extend(valid_texts)
                    self._reindex_tools()
                    print(f"  -> [Semantic Tool Router] Appended {len(valid_tools)} dynamic user exemplar anchors.")

                if len(valid_tools) < len(user_tools):
                    self._save_user_anchors()
        except Exception as e:
            logger.warning(f"Failed to load user anchors: {e}")

    def _save_user_anchors(self) -> None:
        """Persist user anchors to disk or remove file if empty."""
        try:
            if not self.user_anchors:
                if USER_ANCHORS_PATH.exists():
                    USER_ANCHORS_PATH.unlink()
                return
            user_m = np.stack([a["vec"] for a in self.user_anchors], axis=0)
            user_t = [a["tool"] for a in self.user_anchors]
            user_txt = [a["text"] for a in self.user_anchors]
            np.savez_compressed(
                str(USER_ANCHORS_PATH),
                user_matrix=user_m,
                user_tools=np.array(user_t),
                user_texts=np.array(user_txt),
            )
        except Exception as e:
            logger.warning(f"Failed to persist user anchors: {e}")

    # -------------------------------------------------------------------------
    # Zero-Training Dynamic Anchor Appending
    # -------------------------------------------------------------------------

    def append_verified_anchor(self, tool_name: str, query_vec: np.ndarray, query_text: str = "") -> bool:
        """Append a 10s-verified exemplar query embedding to the active matrix A with zero training."""
        with self._lock:
            if query_text:
                try:
                    from learned_pattern_store import contains_unbound_pronoun
                    if contains_unbound_pronoun(query_text):
                        print(f"  -> [Semantic Tool Router] Blocked anchor append for '{tool_name}': query '{query_text}' contains unbound pronoun.")
                        return False
                except Exception:
                    pass

            if query_vec is None or len(query_vec) != self.dim:
                return False
            norm = float(np.linalg.norm(query_vec))
            if norm > 1e-9:
                normalized_vec = (query_vec / norm).astype(np.float32).reshape(1, self.dim)
            else:
                return False

            new_idx = self.matrix_A.shape[0]
            self.matrix_A = np.concatenate([self.matrix_A, normalized_vec], axis=0)
            self.anchor_tools.append(tool_name)
            self.anchor_texts.append(query_text)
            self.tool_indices.setdefault(tool_name, []).append(new_idx)

            self.user_anchors.append({
                "tool": tool_name,
                "vec": normalized_vec[0],
                "text": query_text,
                "created_at": time.time(),
            })

            # Persist user anchors
            self._save_user_anchors()

            print(f"  -> [Semantic Tool Router] Continual Learning: appended verified anchor for '{tool_name}' (total anchors: {self.matrix_A.shape[0]}).")
            return True

    def remove_recent_user_anchor(self, tool_name: str, query_text: str) -> bool:
        """Undo rollback: remove recently staged anchor if user rejected within 10s."""
        with self._lock:
            if not self.user_anchors:
                return False
            for i in reversed(range(len(self.user_anchors))):
                item = self.user_anchors[i]
                if item["tool"] == tool_name and (item["text"] == query_text or not query_text):
                    self.user_anchors.pop(i)
                    self._save_user_anchors()
                    self.load_or_build_anchors(force_rebuild=False)
                    print(f"  -> [Semantic Tool Router] Rolled back rejected anchor for '{tool_name}'.")
                    return True
        return False

    # -------------------------------------------------------------------------
    # Inference & Intent Resolution
    # -------------------------------------------------------------------------

    def _score_all_tools(self, clean_q: str) -> Tuple[Optional[np.ndarray], List[Tuple[str, float]]]:
        """Compute L2-normalized query embedding and compound cosine ranking across all tools."""
        if not clean_q or self.matrix_A is None:
            return (None, [])

        q_vec = self.embed_fn(clean_q)
        norm = float(np.linalg.norm(q_vec))
        if norm > 1e-9:
            q_vec = (q_vec / norm).astype(np.float32)
        else:
            return (None, [])

        scores = self.matrix_A @ q_vec

        core_q = re.sub(
            r"[\s,;.-]+(?:do\s+something|please\s+help|help\s+me|fix\s+it|fix\s+this|fix\s+that|right\s+now)\s*[.!?]*$",
            "",
            clean_q,
            flags=re.IGNORECASE,
        ).strip()

        def _mask_path_token(m: re.Match) -> str:
            tok = m.group(0).strip("\"'")
            if re.search(r"\.[A-Za-z0-9]{1,8}$", tok):
                return "document file"
            return "folder directory"

        masked_q = re.sub(
            r'(?:"[^"]+"|\'[^\']+\'|[A-Za-z]:[\\/][^\s]*|\B\.[A-Za-z0-9]{1,8}\b|\b[A-Za-z0-9_\-.]+\.(?:txt|md|pdf|docx?|py|json|csv|xlsx?|pptx?|log)\b)',
            _mask_path_token,
            core_q,
            flags=re.IGNORECASE,
        ).strip()
        for alt_q in {core_q, masked_q}:
            if alt_q and alt_q.lower() != clean_q.lower():
                try:
                    core_vec = self.embed_fn(alt_q)
                    c_norm = float(np.linalg.norm(core_vec))
                    if c_norm > 1e-9:
                        core_vec = (core_vec / c_norm).astype(np.float32)
                        scores_core = self.matrix_A @ core_vec
                        scores = np.maximum(scores, scores_core)
                except Exception:
                    pass

        tool_scores: List[Tuple[str, float]] = []
        for t_name, idx_list in self.tool_indices.items():
            t_scores = np.sort(scores[idx_list])[::-1]
            top1 = float(t_scores[0])
            top2 = float(t_scores[1]) if len(t_scores) > 1 else top1
            comp_score = 0.70 * top1 + 0.30 * ((top1 + top2) / 2.0)
            tool_scores.append((str(t_name), comp_score))

        tool_scores.sort(key=lambda x: x[1], reverse=True)
        return (q_vec, tool_scores)

    def get_top_k_tools(
        self,
        query: str,
        *,
        k: int = 6,
        candidate_names: Optional[Iterable[str]] = None,
    ) -> List[Tuple[str, float]]:
        """Return top-k actionable tools ranked by MiniLM semantic similarity."""
        clean_q = (query or "").strip()
        _, ranked = self._score_all_tools(clean_q)
        allowed = set(candidate_names) if candidate_names is not None else None
        out: List[Tuple[str, float]] = []
        for t_name, sc in ranked:
            if t_name == "general_chat":
                continue
            if allowed is not None and t_name not in allowed:
                continue
            out.append((t_name, round(float(sc), 4)))
            if len(out) >= max(1, int(k)):
                break
        return out

    def route(
        self,
        query: str,
        tools_dict: Optional[Dict[str, Any]] = None,
        last_action_ctx: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Evaluate query via sub-millisecond matrix cosine routing and return matched tool + kwargs or None."""
        clean_q = (query or "").strip()
        if not clean_q or self.matrix_A is None:
            return None

        q_vec, tool_scores = self._score_all_tools(clean_q)
        if q_vec is None or not tool_scores:
            return None

        best_tool, best_score = tool_scores[0]
        runner_up_tool, runner_up_score = tool_scores[1] if len(tool_scores) > 1 else ("none", 0.0)

        # ---------------------------------------------------------------------
        # Guardrail 1: Class 0 OOD Sink ('general_chat')
        # ---------------------------------------------------------------------
        is_conv_q = False
        try:
            from main import is_conversational_question
            is_conv_q = is_conversational_question(clean_q)
        except Exception:
            pass

        if (best_tool == "general_chat" and (best_score >= 0.65 or (best_score >= 0.45 and runner_up_score < 0.55))) or (is_conv_q and best_score < 0.62):
            return {
                "mode": "chat_sink",
                "tool": "general_chat",
                "score": round(best_score, 3),
                "query": clean_q,
            }

        if best_tool == "general_chat":
            return None

        # ---------------------------------------------------------------------
        # Guardrail 2: Score Threshold (>= 0.70) and Margin Check (>= 0.04)
        # ---------------------------------------------------------------------
        if best_score < 0.70:
            return None

        margin = best_score - runner_up_score
        if margin < 0.04 and runner_up_tool != "general_chat":
            # Ambiguous collision between two actionable tools -> Escalate
            return None

        # ---------------------------------------------------------------------
        # Guardrail 3: Domain Noun Collision Check
        # ---------------------------------------------------------------------
        if check_domain_noun_collision(clean_q, best_tool):
            return None

        # ---------------------------------------------------------------------
        # Guardrail 4: Polarity Guards
        # ---------------------------------------------------------------------
        q_lower = clean_q.lower()

        # A. Panic Mode Polarity (on vs off)
        if best_tool == "panic_mode":
            if re.search(r"\b(off|release|deactivate|exit|disable|stop|band|hatao|cancel)\b", q_lower):
                best_tool = "release_panic_mode"
        elif best_tool == "release_panic_mode":
            if re.search(r"\b(on|enable|activate|start|trigger|enter)\b", q_lower) and not re.search(r"\b(off|release|deactivate|exit|disable|stop|band|hatao|cancel)\b", q_lower):
                best_tool = "panic_mode"

        # B. Chat History Polarity (clear vs show)
        if best_tool == "clear_chat_history":
            destructive_verb = bool(re.search(r"\b(clear|wipe|delete|erase|reset|purge|remove|mita|hata)\b", q_lower))
            if not destructive_verb:
                best_tool = "show_chat_history"

        # ---------------------------------------------------------------------
        # Smart Directional & Multilingual Slot Extraction
        # ---------------------------------------------------------------------
        raw_tmpl, extracted_slots = templatize_query(clean_q)
        resolved_args: Dict[str, Any] = dict(extracted_slots)

        # 1. Volume & Brightness Directional Cues
        if best_tool in ("set_volume", "set_brightness"):
            if "level" not in resolved_args:
                # Check directional keywords
                if LOWER_CUES.search(q_lower):
                    resolved_args["level"] = 20
                elif RAISE_CUES.search(q_lower):
                    resolved_args["level"] = 80
                elif best_tool == "set_volume":
                    if MUTE_CUES.search(q_lower):
                        resolved_args["mode"] = "mute"
                    elif UNMUTE_CUES.search(q_lower):
                        resolved_args["mode"] = "unmute"

        # 2. Quiet Mode Action
        elif best_tool == "set_quiet_mode":
            if re.search(r"\b(off|disable|stop|resume|band|hatao)\b", q_lower):
                resolved_args["mode"] = "disable"
            else:
                resolved_args["mode"] = "enable"

        # 3. Power Action
        elif best_tool == "system_power_action":
            if re.search(r"\b(restart|reboot)\b", q_lower):
                resolved_args["action"] = "restart"
            elif re.search(r"\b(lock)\b", q_lower):
                resolved_args["action"] = "lock"
            elif re.search(r"\b(sleep|sleeve)\b", q_lower):
                resolved_args["action"] = "sleep"
            else:
                resolved_args["action"] = "shutdown"

        # 4. Mandatory Slot Checking & InteractionState Prompting
        # Reminder: task and time
        if best_tool == "set_reminder":
            task_val = None
            time_val = None
            try:
                from date_parser import extract_reminder_details
                rem_res = extract_reminder_details(clean_q)
                if rem_res:
                    task_val, _, time_val = rem_res
            except Exception:
                pass

            if not task_val:
                task_m = re.search(r"\b(?:remind\s+(?:me\s+)?(?:to\s+|that\s+)?|yaad\s+dila(?:na)?\s+(?:ki\s+)?)(.+)", q_lower)
                if task_m:
                    task_val = re.sub(r"[.?!]+$", "", task_m.group(1)).strip()

            if not task_val:
                return {
                    "mode": "missing_slot",
                    "tool": "set_reminder",
                    "missing": "task",
                    "partial_args": {},
                    "question": "What would you like me to remind you about, sir?",
                    "score": round(best_score, 4),
                }
            if not time_val:
                return {
                    "mode": "missing_slot",
                    "tool": "set_reminder",
                    "missing": "time",
                    "partial_args": {"task": task_val},
                    "question": f"At what time should I remind you to {task_val}, sir?",
                    "score": round(best_score, 4),
                }
            resolved_args["task"] = task_val
            resolved_args["time"] = time_val

        # Open Application: extract Chrome profile hint first, else app name
        elif best_tool == "open_application":
            try:
                from chrome_profiles import extract_chrome_profile_intent
                chrome_q = extract_chrome_profile_intent(clean_q)
            except Exception:
                chrome_q = None
            if chrome_q is not None:
                resolved_args["name"] = f"chrome {chrome_q}".strip() if chrome_q else "chrome"
            elif "name" not in resolved_args and "app" not in resolved_args:
                app_m = re.search(
                    r"\b(notepad|calculator|calc|chrome|edge|code|vscode|spotify|vlc|explorer|paint|task\s*manager|terminal)\b",
                    q_lower,
                )
                if app_m:
                    resolved_args["name"] = app_m.group(1)
                elif re.search(r"\b(write|notes?|text)\b", q_lower):
                    resolved_args["name"] = "notepad"
                else:
                    return {
                        "mode": "missing_slot",
                        "tool": "open_application",
                        "missing": "name",
                        "partial_args": {},
                        "question": "Which application would you like me to open, sir?",
                        "score": round(best_score, 4),
                    }

        # Open Folder: extract explicit Windows drive paths or named folders cleanly (never treat 'folder' as a name)
        elif best_tool == "open_folder":
            resolved_args.pop("level", None)
            _folder_placeholders = {"folder", "directory", "dir", "this", "that", "the", "my", "it", "one", "a", "an"}
            cur_path = str(resolved_args.get("path") or "").strip()
            if cur_path.lower() in _folder_placeholders:
                resolved_args.pop("path", None)
                cur_path = ""
            if not cur_path:
                drv_m = re.search(
                    r'("[^"]+"|\'[^\']+\'|[A-Za-z]:(?:[\\/][^\n\"\'?!]*)?)',
                    clean_q,
                )
                if drv_m:
                    resolved_args["path"] = drv_m.group(1).strip().strip("\"'")
                else:
                    fld_m = re.search(
                        r"\bopen\s+(?:the\s+|my\s+)?(?:folder\s+)?([A-Za-z0-9_\-]+)(?:\s+folder|\s+directory)?\b",
                        clean_q,
                        flags=re.IGNORECASE,
                    )
                    cand_f = fld_m.group(1).strip() if fld_m else ""
                    if cand_f and cand_f.lower() not in _folder_placeholders:
                        resolved_args["path"] = cand_f
            if not resolved_args.get("path"):
                return {
                    "mode": "missing_slot",
                    "tool": "open_folder",
                    "missing": "path",
                    "partial_args": {},
                    "question": "Which folder or path would you like me to open, sir?",
                    "score": round(best_score, 4),
                }

        # Search Local Files: query & optional folder (preserving Windows drive paths/colons & folder listing)
        elif best_tool == "search_local_files":
            search_m = re.search(
                r"\b(?:search|find|locate|list|dhoondo|khojo)\s+(?:for\s+)?(.*?)(?:\s+(?:in|on)\s+(desktop|downloads?|documents?|project|[A-Za-z]:(?:[\\/][^,\n\"';?!]*)?))?$",
                clean_q,
                flags=re.IGNORECASE,
            )
            if search_m:
                raw_part = (search_m.group(1) or "").strip()
                folder_part = (search_m.group(2) or "").strip().strip("\"'").rstrip(".?!,")
                clean_kw = re.sub(r"\b(?:local|files?|folders?|pdf|docs?|directory|dir|for)\b", " ", raw_part, flags=re.IGNORECASE)
                clean_kw = " ".join(clean_kw.split()).strip(" ?!\"',").rstrip(".")
                if folder_part:
                    resolved_args["folder"] = folder_part
                    resolved_args["query"] = clean_kw
                    resolved_args.pop("path", None)
                elif clean_kw:
                    resolved_args["query"] = clean_kw
                    resolved_args.pop("path", None)
                elif resolved_args.get("path"):
                    resolved_args["query"] = str(resolved_args.pop("path"))
                else:
                    return {
                        "mode": "missing_slot",
                        "tool": "search_local_files",
                        "missing": "query",
                        "partial_args": {},
                        "question": "What file or document should I search for, sir?",
                        "score": round(best_score, 4),
                    }
            elif "query" not in resolved_args and resolved_args.get("path"):
                resolved_args["query"] = str(resolved_args.pop("path"))
            elif "query" not in resolved_args:
                return {
                    "mode": "missing_slot",
                    "tool": "search_local_files",
                    "missing": "query",
                    "partial_args": {},
                    "question": "What file or document should I search for, sir?",
                    "score": round(best_score, 4),
                }

        # Summarize Document: extract explicit path/filename and summary_length tier
        elif best_tool == "summarize_document":
            resolved_args.pop("level", None)
            if re.search(r"\b(?:long|detailed|in[\-\s]?depth|thorough)\b", q_lower):
                resolved_args["summary_length"] = "long"
            elif re.search(r"\b(?:short|brief)\b", q_lower):
                resolved_args["summary_length"] = "short"
            if "path" not in resolved_args:
                path_m = re.search(
                    r"(\"[^\"]+\"|'[^']+'|[A-Za-z]:[\\/][^\n\"'?!]+|\b[A-Za-z0-9_\-.]+\.(?:txt|md|pdf|docx?|py|json|csv|xlsx?|pptx?|log)\b)",
                    clean_q,
                    flags=re.IGNORECASE,
                )
                if path_m:
                    resolved_args["path"] = path_m.group(1).strip("\"' .,?!")
                else:
                    sum_m = re.search(
                        r"\b(?:summarize|summary\s+(?:of|for))\s+(?:the\s+|this\s+|my\s+)?(?:document|file|notes?)?\s*(.+)$",
                        clean_q,
                        flags=re.IGNORECASE,
                    )
                    if sum_m and sum_m.group(1).strip():
                        cand_p = re.sub(r"\s+(?:in\s+detail|briefly|shortly)$", "", sum_m.group(1), flags=re.IGNORECASE).strip(" .?!\"'")
                        resolved_args["path"] = cand_p
                    else:
                        return {
                            "mode": "missing_slot",
                            "tool": "summarize_document",
                            "missing": "path",
                            "partial_args": {},
                            "question": "Which document or file path would you like me to summarize, sir?",
                            "score": round(best_score, 4),
                        }

        # Show Chat History: default limit
        elif best_tool == "show_chat_history":
            if "limit" not in resolved_args:
                resolved_args["limit"] = 5

        # Complete Reminder: extract task/query or keep full text for disambiguation
        elif best_tool == "complete_reminder":
            resolved_args.pop("level", None)
            rem_q = re.sub(
                r"\b(?:mark|set|make|please|my|the|for|as|complete|completed|done|finished|cleared|paid|remove|delete|cancel|clear|reminders?|hata\s+do|kar\s+do|bhar\s+diya|ho\s+gaya)\b",
                " ",
                clean_q,
                flags=re.IGNORECASE,
            )
            rem_q = " ".join(rem_q.split()).strip(" .?!,")
            resolved_args["task"] = rem_q or clean_q
            resolved_args["query"] = clean_q

        # Evaluate Math: extract numeric arithmetic expression, NL math, or linear equation system
        elif best_tool == "evaluate_math":
            resolved_args.pop("level", None)
            math_expr = re.sub(
                r"^(?:what\s+is|what's|calculate|compute|evaluate|solve|find)\s+",
                "",
                clean_q,
                flags=re.IGNORECASE,
            ).strip(" ?!.")
            has_math_signal = bool(
                re.search(r"[+\-*/%()=]|\bsqrt\b|\b(product|sum|difference|quotient|multiply|divide|subtract|add)\b", math_expr, re.IGNORECASE)
            )
            if not re.search(r"\d", math_expr) or not has_math_signal:
                return {
                    "mode": "missing_slot",
                    "tool": "evaluate_math",
                    "missing": "expression",
                    "partial_args": {},
                    "question": "Which mathematical expression should I calculate, sir?",
                    "score": round(best_score, 4),
                }
            resolved_args["expression"] = clean_q if re.search(r"\b(product|sum|difference|quotient|solve)\b", clean_q, re.IGNORECASE) else math_expr

        # Save Second Brain Note
        elif best_tool == "save_second_brain_note":
            resolved_args.pop("level", None)
            note_body = re.sub(
                r"^(?:please\s+)?(?:save|add|store|write|record)\s+(?:a\s+|this\s+)?(?:second\s+brain\s+)?note\s*(?:about|on|that|saying|:)?\s*",
                "",
                clean_q,
                flags=re.IGNORECASE,
            ).strip()
            if not note_body:
                return {
                    "mode": "missing_slot",
                    "tool": "save_second_brain_note",
                    "missing": "content",
                    "partial_args": {},
                    "question": "What note would you like me to save to your Second Brain, sir?",
                    "score": round(best_score, 4),
                }
            resolved_args["content"] = note_body

        # Direct Literal Typing / Dictation (never hijack generative writing)
        elif best_tool == "type_text_into_window":
            resolved_args.pop("level", None)
            from skills.input_skill import parse_write_text_intent
            parsed_write = parse_write_text_intent(clean_q)
            if not parsed_write:
                return {"mode": "chat_sink", "reason": "non_literal_write", "score": round(best_score, 4)}
            if parsed_write["mode"] == "prompt":
                return {
                    "mode": "missing_slot",
                    "tool": "type_text_into_window",
                    "missing": "text",
                    "partial_args": {
                        "target_app": parsed_write["target_app"],
                        "press_enter": parsed_write["press_enter"],
                    },
                    "question": "What would you like me to write, sir?",
                    "score": round(best_score, 4),
                }
            resolved_args["text"] = parsed_write["text"]
            resolved_args["target_app"] = parsed_write["target_app"]
            resolved_args["press_enter"] = parsed_write["press_enter"]

        # Isolated Edge Browser Agent
        elif best_tool == "browser_agent_action":
            resolved_args.pop("level", None)
            from skills.browser_skill import parse_browser_agent_intent
            parsed_ba = parse_browser_agent_intent(clean_q)
            if not parsed_ba:
                return {"mode": "chat_sink", "reason": "ambiguous_browser_action", "score": round(best_score, 4)}
            resolved_args.update(parsed_ba)

        # External MCP Client Hub
        elif best_tool == "mcp_hub_action":
            resolved_args.pop("level", None)
            from skills.mcp_skill import parse_mcp_intent
            parsed_mcp = parse_mcp_intent(clean_q)
            if not parsed_mcp:
                return {"mode": "chat_sink", "reason": "ambiguous_mcp_action", "score": round(best_score, 4)}
            resolved_args.update(parsed_mcp)

        # Recall Second Brain
        elif best_tool == "recall_second_brain":
            resolved_args.pop("level", None)
            resolved_args["query"] = clean_q

        # Index Python Codebase
        elif best_tool == "index_python_codebase":
            resolved_args.pop("level", None)
            if "path" not in resolved_args:
                resolved_args["path"] = "."

        # Query Code Symbol
        elif best_tool == "query_code_symbol":
            resolved_args.pop("level", None)
            sym_m = re.search(
                r"\b(?:signature\s+of|methods?\s+(?:of|for)|definition\s+(?:of|for)|symbol|function|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
                clean_q,
                re.IGNORECASE,
            )
            if not sym_m:
                # Look for snake_case or CamelCase identifier anywhere in query
                id_candidates = [
                    tok for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", clean_q)
                    if ("_" in tok or (any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok)))
                ]
                sym_val = id_candidates[-1] if id_candidates else ""
            else:
                sym_val = sym_m.group(1)
            if not sym_val:
                return {
                    "mode": "missing_slot",
                    "tool": "query_code_symbol",
                    "missing": "symbol",
                    "partial_args": {},
                    "question": "Which class or function symbol should I look up in the code graph, sir?",
                    "score": round(best_score, 4),
                }
            resolved_args["symbol"] = sym_val

        # Structured tools best parsed via Step 3 LLM when not directly inline
        elif best_tool == "save_verified_fact":
            return None
        elif best_tool == "run_restricted_python":
            bt_m = re.search(r"```(?:python)?\s*([\s\S]+?)```|`([^`]+)`", clean_q, re.IGNORECASE)
            if not bt_m:
                return None
            resolved_args["code"] = (bt_m.group(1) or bt_m.group(2) or "").strip()

        # Phase 13 Research Tools: extract query / review action cleanly
        elif best_tool in ("web_search_and_read", "queue_research_topic", "deep_research_topic"):
            resolved_args.pop("level", None)
            q_val = re.sub(
                r"^(?:please\s+)?(?:deep(?:ly)?\s+research(?:\s+on|\s+about)?|do\s+(?:a\s+)?deep\s+research(?:\s+on|\s+about)?|search\s+(?:(?:the\s+)?web|online|on\s+google|internet)?\s*(?:for|about)?|google|look\s+up(?:\s+online)?|queue\s+(?:this\s+)?(?:topic\s+)?(?:for\s+)?(?:later\s+|background\s+)?research(?:\s+on|\s+about)?|research(?:\s+on|\s+about)?)\s*",
                "",
                clean_q,
                flags=re.IGNORECASE,
            ).strip(" .?!:")
            q_val = re.sub(
                r"\s+(?:and\s+)?explain(?:\s+it)?(?:\s+to\s+me)?(?:\s+step\s+by\s+step)?[.?!]*$",
                "",
                q_val,
                flags=re.IGNORECASE,
            ).strip(" .?!:")
            resolved_args["query"] = q_val or clean_q

        elif best_tool == "review_staged_research":
            resolved_args.pop("level", None)
            id_m = re.search(r"(?:item|id|#)\s*(\d+)\b|\b(\d+)\b", q_lower)
            if id_m:
                resolved_args["item_id"] = int(id_m.group(1) or id_m.group(2))
            if re.search(r"\b(approve|promote|accept|allow|confirm)\b", q_lower):
                resolved_args["action"] = "approve"
            elif re.search(r"\b(reject|drop|delete|discard|remove)\b", q_lower):
                resolved_args["action"] = "reject"
            elif re.search(r"\b(?:process|run)\b.*\b(?:queue|queued|pending)\b|\bprocess\s+now\b", q_lower):
                resolved_args["action"] = "process_now"
            elif id_m and re.search(r"\b(show|read|view|open|inspect|explain|tell)\b", q_lower):
                resolved_args["action"] = "show"
            else:
                resolved_args["action"] = "list"
            if re.search(r"\bforce\b", q_lower):
                resolved_args["force"] = True

        elif best_tool == "scan_all_drives":
            resolved_args.pop("level", None)
            if re.search(r"\b(most\s+used|frequently\s+opened|frequent|zyada\s+use|adhik\s+upyog)\b", q_lower):
                resolved_args["drives"] = "most_used"
            else:
                drv_letters = re.findall(r"\b([A-Za-z]):", clean_q)
                resolved_args["drives"] = ",".join(f"{d.upper()}:" for d in drv_letters) if drv_letters else ""

        # ---------------------------------------------------------------------
        # Guardrail 5: Never Self-Confirm & Cast Arguments
        # ---------------------------------------------------------------------
        final_kwargs = cast_tool_arguments(best_tool, resolved_args, tools_dict=tools_dict)
        final_kwargs.pop("confirmed", None)

        return {
            "mode": "tool",
            "tool": best_tool,
            "args": final_kwargs,
            "score": round(best_score, 4),
            "margin": round(margin, 4),
            "runner_up": str(runner_up_tool),
            "query": clean_q,
            "query_vec": q_vec,
        }


def get_semantic_tool_router(embed_fn: Optional[Callable[[str], np.ndarray]] = None) -> SemanticToolRouter:
    """Return the shared singleton SemanticToolRouter instance."""
    return SemanticToolRouter.get_instance(embed_fn=embed_fn)
