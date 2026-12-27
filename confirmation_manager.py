"""confirmation_manager.py - Phase 8.2 Thread-Safe Pending Confirmation State Machine.

Manages safety-gated pending actions (such as system shutdown, disk wipes, file organization,
or destructive shell commands) with a 15.0-second TTL window.
Provides affirmative/negative reply detection in English and Hinglish.
"""

from dataclasses import dataclass
import re
import threading
import time
from typing import Any, Callable, Dict, Optional


@dataclass
class PendingAction:
    """Represents a safety-gated tool execution waiting for user confirmation."""
    fn: Callable
    kwargs: Dict[str, Any]
    description: str
    persona: str
    expires_at: float

    @property
    def is_expired(self) -> bool:
        return time.time() > self.expires_at


class PendingConfirmationManager:
    """Thread-safe facade delegating to unified InteractionStateManager."""

    # Affirmative speech patterns (English + Hinglish)
    AFFIRMATIVE_PATTERN = re.compile(
        r"^(yes|yeah|yep|yup|confirm|confirmed|proceed|do\s+it|go\s+ahead|sure|ok|okay|haan|ha|kar\s+do|bilkul|karo|positive)\b",
        re.IGNORECASE,
    )

    # Negative speech patterns (English + Hinglish)
    NEGATIVE_PATTERN = re.compile(
        r"^(no|nope|cancel|stop|abort|discard|don'?t|mat\s+karo|rehne\s+do|nahi|na|negative)\b",
        re.IGNORECASE,
    )

    def __init__(self, default_ttl: float = 15.0):
        self.default_ttl = default_ttl
        from interaction_manager import get_interaction_manager, InteractionType
        self._inner = get_interaction_manager()
        self._itype = InteractionType

    def set_pending(
        self,
        fn: Callable,
        kwargs: Dict[str, Any],
        description: str,
        persona: str = "jarvis",
        ttl: Optional[float] = None,
    ) -> None:
        """Store a pending confirmation action with expiration timestamp."""
        timeout = ttl if ttl is not None else self.default_ttl
        self._inner.set_confirmation(
            fn=fn,
            kwargs=kwargs,
            description=description,
            persona=persona,
            ttl=timeout,
        )

    def get_pending(self) -> Optional[PendingAction]:
        """Retrieve the current pending action if unexpired. If expired, clears and returns None."""
        act = self._inner.get_active()
        if act and act.interaction_type == self._itype.CONFIRMATION and act.fn:
            return PendingAction(
                fn=act.fn,
                kwargs=act.kwargs,
                description=act.description,
                persona=act.persona,
                expires_at=act.expires_at,
            )
        return None

    def pop_pending(self) -> Optional[PendingAction]:
        """Atomically retrieve and remove the unexpired pending action."""
        act = self._inner.get_active()
        if act and act.interaction_type == self._itype.CONFIRMATION and act.fn:
            self._inner.pop_active()
            return PendingAction(
                fn=act.fn,
                kwargs=act.kwargs,
                description=act.description,
                persona=act.persona,
                expires_at=act.expires_at,
            )
        return None

    def clear(self) -> None:
        """Clear any active or expired pending action."""
        self._inner.clear()

    def is_affirmative(self, text: str) -> bool:
        """Check if user utterance is an affirmative confirmation."""
        return self._inner.is_affirmative(text)

    def is_negative(self, text: str) -> bool:
        """Check if user utterance is a cancellation or rejection."""
        return self._inner.is_negative(text)


# Global singleton instance
_global_confirmation_mgr: Optional[PendingConfirmationManager] = None


def get_confirmation_manager() -> PendingConfirmationManager:
    """Retrieve or initialize the global PendingConfirmationManager."""
    global _global_confirmation_mgr
    if _global_confirmation_mgr is None:
        _global_confirmation_mgr = PendingConfirmationManager()
    return _global_confirmation_mgr
