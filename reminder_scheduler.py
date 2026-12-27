"""reminder_scheduler.py - Proactive Background Scheduler for Due Reminders.

Runs as a non-blocking background daemon thread that periodically checks
memory.db for due reminders and speaks them out through the active persona.
"""

from datetime import datetime
from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional

from memory_manager import MemoryManager, get_memory_manager
from persona import PersonaManager
from voice_output import TTSEngine


class ReminderScheduler:
    """Background daemon checking for due reminders and delivering spoken alerts."""

    def __init__(
        self,
        tts_engine: Optional[TTSEngine] = None,
        persona_mgr: Optional[PersonaManager] = None,
        memory_mgr: Optional[MemoryManager] = None,
        conv_engine: Optional[Any] = None,
        poll_interval: float = 5.0,
        on_reminder_due: Optional[Callable[[dict], None]] = None,
    ):
        self.tts_engine = tts_engine
        self.persona_mgr = persona_mgr
        self.memory_mgr = memory_mgr or get_memory_manager()
        self.conv_engine = conv_engine
        self.poll_interval = poll_interval
        self.on_reminder_due = on_reminder_due

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the background reminder monitoring thread."""
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="ReminderSchedulerThread")
        self._thread.start()
        print(f"[Reminder Scheduler] Background daemon active (checking every {self.poll_interval}s).")

    def stop(self) -> None:
        """Signal the background loop to stop and join."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            self._thread = None

    def check_and_fire_due(self) -> int:
        """Evaluate due reminders, deliver debounced/batched notifications, and return count of reminders fired."""
        due = self.memory_mgr.get_due_reminders()
        if not due:
            return 0

        # Mark all as fired first in SQLite to prevent duplicate triggering
        for r in due:
            self.memory_mgr.mark_reminder_fired(r["id"])

        short_due = [r for r in due if r.get("requires_completion") == 0]
        long_due = [r for r in due if r.get("requires_completion") != 0]

        # Auto-complete short-duration timers (< 1h) cleanly with zero completion gating
        if short_due:
            try:
                self.memory_mgr.complete_or_remove_reminder(reminder_ids=[r["id"] for r in short_due])
            except Exception:
                pass

        # Deduplicate tasks preserving order
        def _dedupe(rows: list[dict]) -> list[str]:
            out, seen = [], set()
            for r in rows:
                c = (r.get("content") or "").strip()
                if c and c.lower() not in seen:
                    seen.add(c.lower())
                    out.append(c)
            return out

        persona = self.persona_mgr.active_persona if self.persona_mgr else "jarvis"
        short_tasks = _dedupe(short_due)
        long_tasks = _dedupe(long_due)

        if not short_tasks and not long_tasks:
            return len(due)

        prompted_ids: list[int] = []
        if long_tasks:
            count = len(long_tasks)
            short_prefix = (f"Quick reminder: {', '.join(short_tasks)}. " if short_tasks else "")
            if count == 1:
                task = long_tasks[0]
                is_date_only = (long_due[0].get("time_mode") == "date_only")
                due_phrase = "is due today" if is_date_only else "is due now"
                prompted_ids = [r["id"] for r in long_due]
                spoken = (
                    f"{short_prefix}Reminder: {task} {due_phrase}, sir. Have you completed it yet? Say yes to mark it complete, or I will remind you again later."
                    if persona == "jarvis"
                    else f"{short_prefix}Hey! Reminder: {task} {due_phrase}. Have you completed it yet? Say yes to mark it complete, or I'll remind you again later!"
                )
            elif 1 < count < 5:
                tasks_str = ", ".join(long_tasks[:-1]) + f", and {long_tasks[-1]}"
                prompted_ids = [r["id"] for r in long_due]
                spoken = (
                    f"{short_prefix}Pardon the interruption, sir. You have {count} reminders due: {tasks_str}. Have you completed them yet? Say yes to mark complete, or no to keep them active."
                    if persona == "jarvis"
                    else f"{short_prefix}Hey! You have {count} reminders due: {tasks_str}. Have you completed them yet? Say yes to mark complete, or no to keep them active!"
                )
            else:
                primary = long_tasks[0]
                remaining = count - 1
                prompted_ids = [long_due[0]["id"]]
                spoken = (
                    f"{short_prefix}Pardon the interruption, sir. You asked me to remind you: {primary}, plus you have {remaining} other pending reminders. Have you completed {primary} yet?"
                    if persona == "jarvis"
                    else f"{short_prefix}Hey! Just reminding you: {primary}, and you have {remaining} other reminders pending! Have you completed {primary} yet?"
                )
        else:
            count = len(short_tasks)
            if count == 1:
                task = short_tasks[0]
                spoken = (
                    f"Pardon the interruption, sir. Reminder: {task}."
                    if persona == "jarvis"
                    else f"Hey! Reminder: {task}!"
                )
            else:
                tasks_str = ", ".join(short_tasks[:-1]) + f", and {short_tasks[-1]}"
                spoken = (
                    f"Sir, your reminders: {tasks_str}."
                    if persona == "jarvis"
                    else f"Hey! Reminders: {tasks_str}!"
                )

        # Bind exact prompted long-term reminder ID(s) to pending completion confirmation (never for short timers)
        if prompted_ids:
            try:
                from interaction_manager import get_interaction_manager
                inter_mgr = get_interaction_manager()
                if not inter_mgr.has_active_state():
                    mgr = self.memory_mgr
                    def _complete_prompted_reminders(**kw):
                        return mgr.complete_or_remove_reminder(reminder_ids=prompted_ids)
                    inter_mgr.set_confirmation(
                        fn=_complete_prompted_reminders,
                        kwargs={"reminder_completion_check": True, "reminder_ids": list(prompted_ids)},
                        description=f"completion check for reminder: {long_tasks[0]}",
                        persona=persona,
                        ttl=45.0,
                    )
            except Exception:
                pass

        print(f"\n[PROACTIVE REMINDER] {spoken}", flush=True)

        # Notify callback if registered
        if self.on_reminder_due:
            for r in due:
                try:
                    self.on_reminder_due(r)
                except Exception as e:
                    print(f"[Reminder Scheduler] Callback error: {e}")
        elif self.tts_engine:
            try:
                self.tts_engine.speak(spoken, persona=persona, emotion="cheerful")
                try:
                    from interaction_manager import get_interaction_manager
                    get_interaction_manager().refresh_ttl(45.0)
                except Exception:
                    pass
            except Exception as e:
                print(f"[Reminder Scheduler] Speech error: {e}")

        # Maintain conversational continuity: write spoken alert to rolling ConversationBuffer and memory
        if self.conv_engine and hasattr(self.conv_engine, "buffer"):
            self.conv_engine.buffer.add_turn("assistant", spoken, persona=persona)
            try:
                self.memory_mgr.save_chat_turn(
                    session_id=str(getattr(self.conv_engine, "session_id", "default")),
                    role="assistant",
                    content=spoken,
                    persona=persona,
                    emotion="cheerful",
                    tool_used="reminder_alert",
                )
            except Exception:
                pass

        return len(due)

    def _run_loop(self) -> None:
        """Internal polling loop."""
        while not self._stop_event.is_set():
            try:
                self.check_and_fire_due()
            except Exception as e:
                print(f"[Reminder Scheduler] Unexpected error in check loop: {e}")

            # Sleep in short slices to respond quickly to stop requests
            step = 0.5
            elapsed = 0.0
            while elapsed < self.poll_interval and not self._stop_event.is_set():
                time.sleep(step)
                elapsed += step
