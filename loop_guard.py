"""loop_guard.py - Pure-stdlib loop detection & context budget guard for ReAct agents.

Adapted from OpenUltron's agents/loop_guard.py (Apache License 2.0).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any


@dataclass
class LoopGuardConfig:
    """Configuration thresholds for degenerate agent loop detection."""

    max_identical_calls: int = 3
    ping_pong_window: int = 6
    poll_budget: int = 8
    max_context_messages: int = 40
    poll_tools: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                "get_background_task_status",
                "list_reminders",
                "read_clipboard",
                "get_system_health",
                "review_staged_research",
            }
        )
    )


@dataclass(frozen=True)
class LoopVerdict:
    """Decision returned by LoopGuard before executing a tool step."""

    action: str  # "ok" | "warn" | "abort"
    reason: str = ""
    repeat_count: int = 0


class LoopGuard:
    """Tracks identical-call hashes, A-B-A-B ping-pong cycles, poll budgets, and context length."""

    def __init__(self, config: LoopGuardConfig | None = None) -> None:
        self.config = config or LoopGuardConfig()
        self._call_counts: dict[str, int] = {}
        self._recent_sigs: deque[str] = deque(maxlen=max(6, self.config.ping_pong_window * 2))
        self._poll_counts: dict[str, int] = {}

    @staticmethod
    def canonical_signature(tool_name: str, args: Any = None) -> str:
        """Compute deterministic SHA-256 signature of (tool_name, normalized_args)."""
        if isinstance(args, dict):
            normalized = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        elif args is None:
            normalized = "{}"
        else:
            normalized = str(args)
        payload = f"{tool_name}:{normalized}".encode("utf-8", errors="replace")
        return hashlib.sha256(payload).hexdigest()

    def _detect_ping_pong(self) -> int:
        seq = list(self._recent_sigs)
        n = len(seq)
        # Period-2 cycle: A, B, A, B (last 4 calls)
        if n >= 4 and seq[-4] == seq[-2] and seq[-3] == seq[-1] and seq[-1] != seq[-2]:
            return 2
        # Period-3 cycle: A, B, C, A, B, C (last 6 calls)
        if n >= 6 and seq[-6:-3] == seq[-3:] and len(set(seq[-3:])) > 1:
            return 3
        return 0

    def check_call(self, tool_name: str, args: Any = None) -> LoopVerdict:
        """Inspect upcoming tool call and decide whether to proceed, warn, or abort."""
        sig = self.canonical_signature(tool_name, args)
        count = self._call_counts.get(sig, 0) + 1
        self._call_counts[sig] = count
        self._recent_sigs.append(sig)

        # 1. Identical-call cap
        if count >= self.config.max_identical_calls:
            return LoopVerdict(
                action="abort",
                reason=f"Identical tool call '{tool_name}' repeated {count} times",
                repeat_count=count,
            )

        # 2. Ping-pong cycle (A-B-A-B or A-B-C-A-B-C)
        cycle_period = self._detect_ping_pong()
        if cycle_period > 0:
            return LoopVerdict(
                action="abort",
                reason=f"Ping-pong cycle (period={cycle_period}) detected around '{tool_name}'",
                repeat_count=count,
            )

        # 3. Poll budget
        if tool_name in self.config.poll_tools:
            p_count = self._poll_counts.get(tool_name, 0) + 1
            self._poll_counts[tool_name] = p_count
            if p_count > self.config.poll_budget:
                return LoopVerdict(
                    action="abort",
                    reason=f"Polling budget exceeded for '{tool_name}' ({p_count}>{self.config.poll_budget})",
                    repeat_count=p_count,
                )

        if self.config.max_identical_calls >= 2 and count == self.config.max_identical_calls - 1:
            return LoopVerdict(
                action="warn",
                reason=f"You already executed tool '{tool_name}' with identical parameters (attempt {count}); change strategy or summarize.",
                repeat_count=count,
            )

        return LoopVerdict(action="ok", repeat_count=count)

    def compress_context(self, messages: list[Any], *, keep_tail: int = 8) -> list[Any]:
        """Trim oversized scratchpad/history lists to stay under max_context_messages."""
        limit = max(4, int(self.config.max_context_messages))
        if len(messages) <= limit:
            return list(messages)
        tail_n = max(2, min(int(keep_tail), limit - 2))
        dropped = len(messages) - (1 + tail_n)
        head = messages[:1]
        note = f"[LoopGuard] Compressed {dropped} intermediate step(s) to prevent context overflow."
        marker: Any = (
            {"role": "user", "content": note}
            if messages and isinstance(messages[0], dict)
            else note
        )
        return head + [marker] + messages[-tail_n:]
