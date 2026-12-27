"""slot_manager.py - Pending Slot Manager Facade for Phase 10.

Maintains backward-compatible facade for PendingSlotManager while delegating
directly to the unified InteractionStateManager.
"""

from typing import Any, Dict, Optional
from interaction_manager import (
    ActiveInteraction,
    InteractionStateManager,
    InteractionType,
    get_interaction_manager,
)


class PendingSlotManager:
    """Thread-safe slot manager facade delegating to InteractionStateManager."""

    def __init__(self, interaction_mgr: Optional[InteractionStateManager] = None):
        self._mgr = interaction_mgr or get_interaction_manager()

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
        """Register a missing parameter slot request."""
        return self._mgr.set_slot_request(
            tool_name=tool_name,
            missing_slot=missing_slot,
            prompt_question=prompt_question,
            partial_kwargs=partial_kwargs,
            description=description,
            persona=persona,
            ttl=ttl,
        )

    def get_pending(self) -> Optional[ActiveInteraction]:
        """Retrieve current active slot interaction if unexpired."""
        active = self._mgr.get_active()
        if active and active.interaction_type == InteractionType.SLOT_FILLING:
            return active
        return None

    def pop_pending(self) -> Optional[ActiveInteraction]:
        """Atomically retrieve and clear the active slot interaction."""
        active = self.get_pending()
        if active is not None:
            return self._mgr.pop_active()
        return None

    def clear(self) -> None:
        """Clear active slot interaction."""
        active = self._mgr.get_active()
        if active and active.interaction_type == InteractionType.SLOT_FILLING:
            self._mgr.clear()

    def has_pending_slot(self) -> bool:
        """Check if an active slot request is waiting."""
        return self.get_pending() is not None


_SLOT_MGR: Optional[PendingSlotManager] = None


def get_slot_manager() -> PendingSlotManager:
    """Singleton getter for PendingSlotManager."""
    global _SLOT_MGR
    if _SLOT_MGR is None:
        _SLOT_MGR = PendingSlotManager()
    return _SLOT_MGR
