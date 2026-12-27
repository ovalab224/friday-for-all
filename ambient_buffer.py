"""ambient_buffer.py - Rolling Ambient STT Buffer for Jarvas / Friday.

Phase 5 Architecture:
- Rolling circular FIFO buffer capturing room speech leading up to commands
- Time-to-Live (TTL) eviction: items older than ~60s automatically purged
- Strictly in-memory (RAM only): zero disk persistence for privacy and security
- Thread-safe using threading.Lock
"""

import threading
import time
from collections import deque
from typing import List, Optional, Tuple


class AmbientBuffer:
    """Thread-safe, in-memory rolling buffer for ambient speech context.

    Maintains recent room speech with a configurable Time-To-Live (default: 60s).
    Any utterance older than the TTL is automatically evicted.
    """

    def __init__(self, ttl_seconds: float = 60.0, max_entries: int = 100):
        self.ttl_seconds = float(ttl_seconds)
        self.max_entries = int(max_entries)
        self._buffer: deque[Tuple[float, str]] = deque(maxlen=self.max_entries)
        self._lock = threading.Lock()

    def _prune_locked(self, current_time: float) -> None:
        """Purge entries older than ttl_seconds (must be called with _lock acquired)."""
        cutoff = current_time - self.ttl_seconds
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

    def add(self, text: str, timestamp: Optional[float] = None) -> None:
        """Add a transcribed speech snippet to the rolling ambient buffer."""
        if not text or not text.strip():
            return

        now = timestamp if timestamp is not None else time.time()
        clean_text = text.strip()

        with self._lock:
            self._prune_locked(now)
            self._buffer.append((now, clean_text))

    def get_recent(self, max_age_seconds: Optional[float] = None) -> List[str]:
        """Retrieve recent speech utterances within max_age_seconds (defaults to ttl_seconds)."""
        now = time.time()
        age_limit = float(max_age_seconds) if max_age_seconds is not None else self.ttl_seconds

        with self._lock:
            self._prune_locked(now)
            cutoff = now - age_limit
            return [text for ts, text in self._buffer if ts >= cutoff]

    def get_combined_context(self, max_age_seconds: Optional[float] = None, separator: str = " ") -> str:
        """Retrieve recent speech utterances joined as a single conversational context string."""
        entries = self.get_recent(max_age_seconds=max_age_seconds)
        return separator.join(entries).strip()

    def clear(self) -> None:
        """Purge all ambient utterances from the buffer immediately."""
        with self._lock:
            self._buffer.clear()

    def __len__(self) -> int:
        """Return the number of active unexpired ambient entries."""
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            return len(self._buffer)
