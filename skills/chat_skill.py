"""skills/chat_skill.py - General Chat, Greetings & Casual Conversation Skill for Needle Routing."""

from typing import Any, Dict
import needle


@needle.tool
def general_chat(query: str) -> Dict[str, Any]:
    """Handle general knowledge questions, chit-chat, greetings, jokes, opinions, and casual conversational queries.

    Args:
        query: User's general knowledge or conversational question or statement.
    """
    return {
        "ok": True,
        "action": "general_chat",
        "route_to_chat": True,
        "query": query,
    }
