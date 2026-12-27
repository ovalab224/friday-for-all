"""interaction_manager.py - Phase 10 Unified Multi-Modal Interaction State Machine.

Unifies ephemeral dialogue states:
1. CONFIRMATION (15.0s TTL): Safety-gated actions (shutdown, shell, organize, ambient reminder offers)
2. SLOT_FILLING (20.0s TTL): Incomplete tool intents (e.g. reminder missing time, search missing query)
3. FOLDER_CHOICE (30.0s TTL): Ranked folder search results ("open it", "open all", "second one")
4. CLARIFICATION (20.0s TTL): Path C conversational clarification questions

Allows bare utterances ("yes", "no", "at 5 pm", "open it", "cancel") to bypass wake-word gating
whenever any interaction state is active.
"""

from dataclasses import dataclass, field
from enum import Enum
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional


class InteractionType(str, Enum):
    CONFIRMATION = "confirmation"
    SLOT_FILLING = "slot_filling"
    FOLDER_CHOICE = "folder_choice"
    CLARIFICATION = "clarification"
    DISAMBIGUATION = "disambiguation"
    WRITE_TEXT = "write_text"


@dataclass
class ActiveInteraction:
    """Represents an active ephemeral state waiting for user response."""
    interaction_type: InteractionType
    description: str
    persona: str = "jarvis"
    expires_at: float = 0.0

    # Confirmation payload
    fn: Optional[Callable] = None
    kwargs: Dict[str, Any] = field(default_factory=dict)

    # Slot-filling payload
    tool_name: Optional[str] = None
    missing_slot: Optional[str] = None
    prompt_question: Optional[str] = None
    partial_kwargs: Dict[str, Any] = field(default_factory=dict)

    # Folder-choice payload
    query: Optional[str] = None
    ranked_folders: List[str] = field(default_factory=list)
    all_matches: List[str] = field(default_factory=list)

    # Clarification payload
    original_command: Optional[str] = None
    clarification_type: Optional[str] = None
    clarification_data: Dict[str, Any] = field(default_factory=dict)

    # Adaptive Learning payload (Phase 11)
    staged_learning_payload: Optional[Dict[str, Any]] = None
    source_learned_pattern_id: Optional[int] = None

    # Disambiguation payload (Phase 13.2a)
    disambiguation_domain: Optional[str] = None
    disambiguation_candidates: List[Dict[str, Any]] = field(default_factory=list)

    # Dictation payload (Phase 13.2b)
    write_target_app: Optional[str] = None
    write_press_enter: bool = False
    write_target_hwnd: Optional[int] = None

    @property
    def is_expired(self) -> bool:
        return time.time() > self.expires_at


class InteractionStateManager:
    """Thread-safe unified state machine managing all ephemeral interaction states."""

    # Affirmative speech patterns (English + Hinglish)
    AFFIRMATIVE_PATTERN = re.compile(
        r"^(yes|yeah|yep|yup|confirm|confirmed|proceed|do\s+it|go\s+ahead|go\s+on|carry\s+on|do\s+that|let'?s\s+go|open\s+one|sure|ok|okay|haan|ha|kar\s+do|bilkul|karo|positive|done|completed?|cleared|finished|mark\s+(?:it\s+)?(?:complete|completed|done)|ho\s+gaya|kar\s+liya)\b",
        re.IGNORECASE,
    )

    # Negative speech patterns (English + Hinglish)
    NEGATIVE_PATTERN = re.compile(
        r"^(?:no|nope|not\s+yet|later|cancel|stop|abort|discard|don'?t(?:\s+do(?:\s+it)?)?|please\s+don'?t|leave\s+it|mat\s+karo|rehne\s+do|abhi\s+nahi|baad\s+mein|nahi|na|negative)\b",
        re.IGNORECASE,
    )

    def __init__(self):
        self._active: Optional[ActiveInteraction] = None
        self._lock = threading.Lock()

    # -------------------------------------------------------------------------
    # 1. State Mutation Methods
    # -------------------------------------------------------------------------

    def set_confirmation(
        self,
        fn: Callable,
        kwargs: Dict[str, Any],
        description: str,
        persona: str = "jarvis",
        ttl: float = 30.0,
        staged_learning_payload: Optional[Dict[str, Any]] = None,
        source_learned_pattern_id: Optional[int] = None,
    ) -> ActiveInteraction:
        """Hold a safety-gated tool execution waiting for confirmation."""
        with self._lock:
            interaction = ActiveInteraction(
                interaction_type=InteractionType.CONFIRMATION,
                description=description,
                persona=persona,
                expires_at=time.time() + ttl,
                fn=fn,
                kwargs=dict(kwargs),
                staged_learning_payload=staged_learning_payload,
                source_learned_pattern_id=source_learned_pattern_id,
            )
            self._active = interaction
            return interaction

    def set_slot_request(
        self,
        tool_name: str,
        missing_slot: str,
        prompt_question: str,
        partial_kwargs: Dict[str, Any],
        description: str,
        persona: str = "jarvis",
        ttl: float = 20.0,
    ) -> ActiveInteraction:
        """Hold an incomplete tool intent waiting for a missing slot parameter."""
        with self._lock:
            interaction = ActiveInteraction(
                interaction_type=InteractionType.SLOT_FILLING,
                description=description,
                persona=persona,
                expires_at=time.time() + ttl,
                tool_name=tool_name,
                missing_slot=missing_slot,
                prompt_question=prompt_question,
                partial_kwargs=dict(partial_kwargs),
            )
            self._active = interaction
            return interaction

    def set_folder_choice(
        self,
        query: str,
        ranked_folders: List[str],
        all_matches: List[str],
        persona: str = "jarvis",
        ttl: float = 30.0,
    ) -> ActiveInteraction:
        """Hold ranked folder search results waiting for user open choice."""
        with self._lock:
            interaction = ActiveInteraction(
                interaction_type=InteractionType.FOLDER_CHOICE,
                description=f"folder search for '{query}'",
                persona=persona,
                expires_at=time.time() + ttl,
                query=query,
                ranked_folders=list(ranked_folders),
                all_matches=list(all_matches),
            )
            self._active = interaction
            return interaction

    def set_clarification(
        self,
        clarifying_question: str,
        original_command: str,
        clarification_type: Optional[str] = None,
        clarification_data: Optional[Dict[str, Any]] = None,
        persona: str = "jarvis",
        ttl: float = 20.0,
    ) -> ActiveInteraction:
        """Hold a conversational clarification question waiting for resolution."""
        with self._lock:
            interaction = ActiveInteraction(
                interaction_type=InteractionType.CLARIFICATION,
                description=clarifying_question,
                persona=persona,
                expires_at=time.time() + ttl,
                prompt_question=clarifying_question,
                original_command=original_command,
                clarification_type=clarification_type,
                clarification_data=dict(clarification_data or {}),
            )
            self._active = interaction
            return interaction

    def set_disambiguation(
        self,
        domain: str,
        prompt_title: str,
        candidates: List[Dict[str, Any]],
        persona: str = "jarvis",
        ttl: float = 30.0,
    ) -> ActiveInteraction:
        """Hold multi-candidate disambiguation choices waiting for numbered/recency/name resolution."""
        with self._lock:
            interaction = ActiveInteraction(
                interaction_type=InteractionType.DISAMBIGUATION,
                description=prompt_title,
                persona=persona,
                expires_at=time.time() + ttl,
                prompt_question=prompt_title,
                disambiguation_domain=domain,
                disambiguation_candidates=list(candidates),
            )
            self._active = interaction
            return interaction

    def set_write_text(
        self,
        target_app: str = "",
        press_enter: bool = False,
        persona: str = "jarvis",
        ttl: float = 30.0,
        target_hwnd: Optional[int] = None,
    ) -> ActiveInteraction:
        """Hold verbatim dictation state waiting for the user's next utterance to type."""
        with self._lock:
            interaction = ActiveInteraction(
                interaction_type=InteractionType.WRITE_TEXT,
                description="dictate text into active window",
                persona=persona,
                expires_at=time.time() + ttl,
                prompt_question="What would you like me to write, sir?",
                write_target_app=(target_app or "").strip(),
                write_press_enter=bool(press_enter),
                write_target_hwnd=int(target_hwnd) if target_hwnd else None,
            )
            self._active = interaction
            return interaction

    # -------------------------------------------------------------------------
    # 2. State Access, Refresh & Clearing
    # -------------------------------------------------------------------------

    def refresh_ttl(self, seconds: float = 30.0) -> None:
        """Extend/reset the TTL of active interaction after TTS finishes speaking."""
        with self._lock:
            if self._active:
                self._active.expires_at = time.time() + seconds

    def get_active(self, reference_time: Optional[float] = None) -> Optional[ActiveInteraction]:
        """Retrieve the current active interaction if unexpired, else clears and returns None."""
        with self._lock:
            if self._active is None:
                return None
            check_time = reference_time or time.time()
            if check_time > self._active.expires_at:
                self._active = None
                return None
            return self._active

    def has_active_state(self, reference_time: Optional[float] = None) -> bool:
        """Check if any interaction state is currently active and unexpired."""
        return self.get_active(reference_time=reference_time) is not None

    def pop_active(self, reference_time: Optional[float] = None) -> Optional[ActiveInteraction]:
        """Atomically retrieve and clear the unexpired active interaction."""
        with self._lock:
            if self._active is None:
                return None
            check_time = reference_time or time.time()
            if check_time > self._active.expires_at:
                self._active = None
                return None
            item = self._active
            self._active = None
            return item

    def clear(self) -> None:
        """Clear any active or expired interaction."""
        with self._lock:
            self._active = None

    # -------------------------------------------------------------------------
    # 3. Intent Detection Helpers
    # -------------------------------------------------------------------------

    def is_affirmative(self, text: str) -> bool:
        """Check if user utterance is an affirmative reply (supports bare affirmatives and explicit intent phrases)."""
        clean = (text or "").strip()
        clean = re.sub(r"^(hey|hi|hello)?\s*(jarvis|friday)[,:\s]*", "", clean, flags=re.IGNORECASE).strip()
        if not clean:
            return False
        if bool(self.AFFIRMATIVE_PATTERN.search(clean)):
            return True
        # Compound intent phrases (e.g. "confirm shutdown", "yes clear history", "shut down now", "approve task")
        compound_confirm = bool(re.search(
            r"\b(confirm|yes|sure|proceed|approve)\b.*\b(shutdown|shut down|delete|clear|history|task|action)\b"
            r"|\b(shutdown|shut down|delete|clear|history)\s+(now|please|immediately)\b",
            clean,
            re.IGNORECASE,
        ))
        return compound_confirm

    def is_negative(self, text: str) -> bool:
        """Check if user utterance is a negative/cancellation reply."""
        clean = (text or "").strip()
        clean = re.sub(r"^(hey|hi|hello)?\s*(jarvis|friday)[,:\s]*", "", clean, flags=re.IGNORECASE).strip()
        if bool(self.NEGATIVE_PATTERN.search(clean)):
            return True
        # Embedded cancellation phrases
        embedded_neg = bool(re.search(
            r"\b(don'?t\s+do\s+it|don'?t\s+do\s+that|please\s+don'?t|leave\s+it|cancel\s+it|mat\s+karo)\b",
            clean,
            re.IGNORECASE,
        ))
        return embedded_neg


# Global singleton instance
_INTERACTION_MGR: Optional[InteractionStateManager] = None
_INIT_LOCK = threading.Lock()


def get_interaction_manager() -> InteractionStateManager:
    """Singleton getter for InteractionStateManager."""
    global _INTERACTION_MGR
    if _INTERACTION_MGR is None:
        with _INIT_LOCK:
            if _INTERACTION_MGR is None:
                _INTERACTION_MGR = InteractionStateManager()
    return _INTERACTION_MGR
