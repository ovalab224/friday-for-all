"""stt_normalizer.py - Acoustic & Phonetic Transcription Normalizer.

Corrects common Whisper tiny.en mishearings, acoustic confusions, and
Hinglish phonetic artefacts prior to intent classification and slot extraction.
"""

from __future__ import annotations
import re
from typing import Dict, List, Tuple

# Pre-compiled acoustic confusion mappings: (Regex Pattern, Replacement)
PHONETIC_REPLACEMENTS: List[Tuple[re.Pattern, str]] = [
    # Power actions
    (re.compile(r"\b(?:sit\s+down|set\s+down|shut\s+on)\s+(?:the\s+)?(?:computer|pc|system|workstation|laptop)\b", re.IGNORECASE), "shut down computer"),
    (re.compile(r"\block\s+(?:the\s+)?(?:computer|pc|system|workstation|screen)\b", re.IGNORECASE), "lock workstation"),
    
    # Conversation / History
    (re.compile(r"\b(?:so|saw|show)\s+(?:me\s+)?my\s+(conversation|chat)\s+history\b", re.IGNORECASE), r"show my \1 history"),
    (re.compile(r"\bso\s+my\s+(conversation|chat)\s+history\b", re.IGNORECASE), r"show my \1 history"),
    (re.compile(r"\bcontroversy\s+(?:is\s+in\s+)?history\b", re.IGNORECASE), "conversation history"),
    (re.compile(r"\bclear\s+controversy\b", re.IGNORECASE), "clear conversation"),
    
    # Phonetic reminder tasks
    (re.compile(r"\bsturdy\s+chemistry\b", re.IGNORECASE), "study chemistry"),
    (re.compile(r"\bsturdy\s+(math|physics|biology|science|history)\b", re.IGNORECASE), r"study \1"),
    
    # Calendar & Events
    (re.compile(r"\b(?:4\s+city\s+events|four\s+city\s+events|videos\s+even\s+today)\b", re.IGNORECASE), "scheduled events today"),
    
    # Folders & Files
    (re.compile(r"\b(open|show|explore|organize|clean\s+up|tidy|downloads?|desktop|documents?)\s+(?:the\s+|this\s+|that\s+|my\s+)?(?:for\s+data|full\s+data|fold\s+are)(?:\s+folder)?\b", re.IGNORECASE), r"\1 folder"),
    (re.compile(r"\b(open|show|explore|organize)\s+(?:the\s+|this\s+|that\s+|my\s+)?([a-zA-Z0-9_\-]+)\s+(?:for\s+data|full\s+data|fold\s+are)(?:\s+folder)?\b", re.IGNORECASE), r"\1 \2 folder"),
    
    # Panic mode phrasing ("on panic mode" -> "turn on panic mode")
    (re.compile(r"\b(?:on\s+panic\s+mode|panic\s+mode\s+on)\b", re.IGNORECASE), "turn on panic mode"),
    (re.compile(r"\b(?:off\s+panic\s+mode|panic\s+mode\s+off|disable\s+panic\s+mode)\b", re.IGNORECASE), "release panic mode"),
    
    # Ordinal seconds mishearings from Whisper (e.g. "in 22nd" -> "in 20 seconds", "in 32nd" -> "in 30 seconds")
    (re.compile(r"\bin\s+22nd\b", re.IGNORECASE), "in 20 seconds"),
    (re.compile(r"\bin\s+32nd\b", re.IGNORECASE), "in 30 seconds"),
    (re.compile(r"\bin\s+(\d+)nd\b", re.IGNORECASE), r"in \1 seconds"),

    # Screen and Brightness complaints
    (re.compile(r"\b(brightness|screen|display|light)\b(.*?)\bhurting\s+my\s+ears\b", re.IGNORECASE), r"\1\2hurting my eyes"),
    (re.compile(r"\b(?:screen\s+is\s+blinding\s+me|blinding\s+my\s+eyes|too\s+bright)\b", re.IGNORECASE), "screen is too bright"),
    (re.compile(r"\b(?:can't\s+hear\s+anything|too\s+quiet|low\s+sound|voice\s+too\s+low)\b", re.IGNORECASE), "volume is too low"),
    (re.compile(r"\b(?:too\s+loud|sound\s+is\s+blasting|ears\s+hurting)\b", re.IGNORECASE), "volume is too loud"),
]


def normalize_stt_transcription(text: str) -> str:
    """Normalize noisy Whisper transcriptions to improve intent resolution.

    Args:
        text: Raw transcription string from STT.

    Returns:
        Cleaned and phonetically normalized string.
    """
    if not text or not isinstance(text, str):
        return ""

    cleaned = text.strip()

    # Apply compiled phonetic substitutions
    for pattern, replacement in PHONETIC_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)

    # Collapse hyphen-spelled letter sequences of 3+ single letters (e.g. A-L-E-X -> Alex)
    def _collapse_hyphen_spelling(m: re.Match) -> str:
        return m.group(0).replace("-", "").capitalize()

    cleaned = re.sub(r"\b[A-Za-z](?:-[A-Za-z]){2,}\b", _collapse_hyphen_spelling, cleaned)

    # Strip misheard "my name is others, " before a capitalized name
    cleaned = re.sub(r"\bmy\s+name\s+is\s+others,\s*(?=[A-Z])", "my name is ", cleaned, flags=re.IGNORECASE)

    # Normalize leading Indian-accent /w/ -> /b/ Whisper question slips ("by is..." -> "why is...")
    def _normalize_leading_why(m: re.Match) -> str:
        wake = m.group(1)
        clause = m.group(2)
        if wake:
            return f"{wake}, why {clause}"
        return f"why {clause}"

    cleaned = re.sub(
        r"^(?:(jarvis|friday)[,\s]+)?by\s+(is|are|do|does|did|was|were|can|should|would|the\s+colou?r\b)",
        _normalize_leading_why,
        cleaned,
        flags=re.IGNORECASE,
    )

    # Normalize multiple whitespaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned
