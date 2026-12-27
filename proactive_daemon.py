"""proactive_daemon.py - Phase 10 Proactive Companion Daemon.

Runs an ultra-low-overhead (10s poll cycle) daemon thread providing:
1. Dynamic Startup Briefing (time of day greeting, user name, upcoming reminders, battery check).
2. Ambient Helpfulness Chime-In (scans AmbientBuffer for unaddressed self-commitments, offers to set reminder).
3. Wellbeing & Battery Watchdog (alerts once on battery <20% unplugged; 90-min session posture/water reminder).
4. Post-Event Check-In (detects elapsed exam/interview/appointment and inquires gently).

Safety Constraints:
- Silence Guard: Never speaks if tts_engine.is_speaking is True or within 45s of active user interaction.
- Quiet Mode Guard: Respects global quiet mode (set_quiet_mode).
- Anti-Nagging Cooldown: Minimum 30-minute spacing between unsolicited remarks.
"""

from datetime import datetime, timezone
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set

import psutil

from interaction_manager import get_interaction_manager
from knowledge_core.curiosity_queue import IDLE_TRIGGER_SECONDS
from memory_manager import DEFAULT_DB_PATH, get_memory_manager
from skills.system_control import is_quiet_mode_enabled


class ProactiveCompanionDaemon:
    """Proactive background companion thread running with near-zero CPU/RAM overhead."""

    def __init__(
        self,
        tts_engine: Any,
        ambient_buffer: Optional[Any] = None,
        conv_engine: Optional[Any] = None,
        persona: str = "jarvis",
        poll_interval: float = 10.0,
        unsolicited_cooldown: float = 1800.0,  # 30 minutes
        silence_guard_seconds: float = 45.0,   # 45 seconds after active user speech
        recorder: Optional[Any] = None,
        knowledge_bridge: Optional[Any] = None,
        idle_curiosity_seconds: Optional[float] = None,
        web_controller: Optional[Any] = None,
    ):
        self.tts_engine = tts_engine
        self.ambient_buffer = ambient_buffer
        self.conv_engine = conv_engine
        self.persona = persona.lower()
        self.poll_interval = poll_interval
        self.unsolicited_cooldown = unsolicited_cooldown
        self.silence_guard_seconds = silence_guard_seconds
        self.recorder = recorder
        self.knowledge_bridge = knowledge_bridge
        self.idle_curiosity_seconds = float(
            IDLE_TRIGGER_SECONDS if idle_curiosity_seconds is None else idle_curiosity_seconds
        )
        self.web_controller = web_controller

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Timers & State
        self.last_interaction_time: float = time.time()
        self.last_unsolicited_spoken_time: float = 0.0
        self.session_start_time: float = time.time()

        # Fired flags to prevent duplicate proactive remarks
        self._briefing_completed: bool = False
        self._battery_warned_levels: Set[int] = set()
        self._checked_in_event_ids: Set[int] = set()
        self._last_posture_reminder_time: float = time.time()
        self._processed_ambient_hashes: Set[str] = set()
        self._last_curiosity_time: float = 0.0
        self._last_idle_skip_reason: Optional[str] = None

    def notify_user_interaction(self) -> None:
        """Call whenever user interacts via chat, voice, or ambient speech to reset silence timers."""
        self.last_interaction_time = time.time()

    def record_interaction(self) -> None:
        """Alias for notify_user_interaction() tracking both chat and voice/ambient speech activity."""
        self.notify_user_interaction()

    def _latest_activity_time(self) -> float:
        """Return most recent timestamp across user chat/transcribed voice input and assistant TTS playback."""
        latest = float(self.last_interaction_time or 0.0)
        tts_end = getattr(self.tts_engine, "last_spoken_end", 0.0) if self.tts_engine else 0.0
        if isinstance(tts_end, (int, float)):
            latest = max(latest, float(tts_end))
        return latest

    def _log_idle_skip(self, reason: str) -> None:
        """Print idle-skip diagnostics only when the skip state changes (never spam every 10s)."""
        if reason != self._last_idle_skip_reason:
            self._last_idle_skip_reason = reason
            print(f"  -> [Idle Curiosity] Skipped ({reason})")

    def set_persona(self, persona: str) -> None:
        """Update active persona (jarvis or friday)."""
        self.persona = persona.lower()

    def start(self) -> None:
        """Start background proactive monitoring daemon."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(
                target=self._run_loop,
                name="ProactiveCompanionDaemon",
                daemon=True,
            )
            self._thread.start()
            print("  -> [Proactive Daemon] Proactive Companion Daemon active (10s cycle).")
        self._maybe_start_file_indexer()

    def stop(self) -> None:
        """Gracefully stop background proactive daemon."""
        with self._lock:
            self._running = False
        try:
            if self._is_live_file_index_safe():
                from file_indexer import _GLOBAL_FILE_INDEX_STORE
                if _GLOBAL_FILE_INDEX_STORE is not None:
                    _GLOBAL_FILE_INDEX_STORE.stop_background_scan(timeout=3.0)
        except Exception:
            pass

    @staticmethod
    def _is_live_file_index_safe() -> bool:
        """Return True only in live runtime against default memory.db (never scan real drives during unit tests)."""
        if ("unittest" in sys.modules) or bool(os.environ.get("PYTEST_CURRENT_TEST")):
            return False
        try:
            from pathlib import Path
            mgr = get_memory_manager()
            mgr_db = getattr(mgr, "db_path", None)
            if mgr_db is None or str(mgr_db) == ":memory:":
                return False
            return Path(mgr_db).resolve() == DEFAULT_DB_PATH.resolve()
        except Exception:
            return False

    def _maybe_start_file_indexer(self) -> None:
        """Trigger low-priority background drive scan if live file_index.db is missing/empty/stale (>6h)."""
        if not self._is_live_file_index_safe():
            return
        try:
            from file_indexer import get_file_index_store
            store = get_file_index_store()
            if store.is_stale():
                started = store.start_background_scan(sync_recent=True)
                if started:
                    print("  -> [File Indexer] Started background cross-drive frecency scan (stale/empty).")
            else:
                store.sync_windows_recent()
        except Exception as e:
            print(f"  -> [File Indexer Warning] {e}")

    def is_safe_to_speak(self) -> bool:
        """Check if assistant is permitted to speak unsolicited."""
        # 1. Quiet mode check
        if is_quiet_mode_enabled():
            return False

        # 2. TTS engine speaking check
        if getattr(self.tts_engine, "is_speaking", False) is True:
            return False

        # 2b. Microphone active recording check (never interrupt while user is actively speaking)
        if self.recorder and getattr(self.recorder, "is_recording", False) is True:
            return False

        # 3. Active interaction state check (never interrupt pending confirmation or slot filling)
        if get_interaction_manager().has_active_state():
            return False

        # 4. Silence guard (user must not have spoken in the last 45 seconds)
        if (time.time() - self.last_interaction_time) < self.silence_guard_seconds:
            return False

        # 5. Global unsolicited spacing cooldown (30 minutes between proactive interruptions)
        if (time.time() - self.last_unsolicited_spoken_time) < self.unsolicited_cooldown:
            return False

        return True

    def _speak_proactive(self, text: str, emotion: str = "calm") -> None:
        """Speak a proactive remark, update timestamp, and record turn into active conversational context."""
        print(f"\n[PROACTIVE COMPANION] {text}")
        try:
            self.tts_engine.speak(text, persona=self.persona, emotion=emotion)
            self.last_unsolicited_spoken_time = time.time()
            if self.conv_engine and hasattr(self.conv_engine, "buffer"):
                self.conv_engine.buffer.add_turn("assistant", text, persona=self.persona)
            try:
                mgr = get_memory_manager()
                mgr.save_chat_turn(
                    session_id=str(getattr(self.conv_engine, "session_id", "default")),
                    role="assistant",
                    content=text,
                    persona=self.persona,
                    emotion=emotion,
                    tool_used="proactive_briefing",
                )
            except Exception:
                pass
        except Exception as e:
            print(f"  -> [Proactive Daemon Speak Error] {e}")

    def _run_loop(self) -> None:
        """Main 10-second polling loop."""
        # Initial warm-up delay (5 seconds) so system startup audio completes first
        time.sleep(5.0)

        while self._running:
            try:
                try:
                    from window_focus_tracker import get_window_focus_tracker
                    get_window_focus_tracker().snapshot_foreground()
                except Exception:
                    pass
                now_ts = time.time()
                time_since_interaction = now_ts - self.last_interaction_time

                # 1. Check Startup Briefing (allowed once shortly after launch without 30m cooldown)
                if not self._briefing_completed:
                    self._check_startup_briefing()

                # 1b. Check Re-Entry Briefing after >= 2 hours (7200s) of user silence
                elif (
                    time_since_interaction >= 7200.0
                    and (now_ts - getattr(self, "_last_reentry_briefing_time", 0.0)) >= 7200.0
                    and self.is_safe_to_speak()
                ):
                    self._check_startup_briefing(force=True, is_reentry=True)

                # 1c. Episodic Digest Synthesis after >= 5 minutes (300s) of idle silence
                if time_since_interaction >= 300.0 and (now_ts - getattr(self, "_last_digest_time", 0.0)) >= 600.0:
                    self.synthesize_session_digest()

                # 1d. Gated Idle Curiosity Queue Worker (>= 30s silent across chat + voice + TTS)
                idle_since_activity = now_ts - self._latest_activity_time()
                curiosity_cooldown = max(self.idle_curiosity_seconds, 30.0)
                if (
                    idle_since_activity >= self.idle_curiosity_seconds
                    and (now_ts - self._last_curiosity_time) >= curiosity_cooldown
                ):
                    self._check_idle_curiosity()

                # 2. Safety gating for recurring unsolicited triggers
                if self.is_safe_to_speak():
                    # 3. Battery Watchdog (<20% alert)
                    if self._check_battery_watchdog():
                        pass
                    # 4. Post-Event Check-In (recent exam/interview/appointment)
                    elif self._check_post_event():
                        pass
                    # 5. Session Fatigue / Posture Reminder (90+ mins continuous activity)
                    elif self._check_session_fatigue():
                        pass
                    # 6. Ambient Helpfulness Chime-In (unaddressed room commitments)
                    elif self._check_ambient_chime_in():
                        pass

            except Exception as e:
                # Daemon must never crash main process, but surface diagnostics cleanly
                print(f"  -> [Idle Curiosity Error] Daemon loop error: {e}")

            # Sleep 10s between checks
            time.sleep(self.poll_interval)

    # -------------------------------------------------------------------------
    # Proactive Behaviors & Episodic Briefing
    # -------------------------------------------------------------------------

    def _check_startup_briefing(self, force: bool = False, is_reentry: bool = False) -> bool:
        """Deliver personalized time-of-day greeting, episodic context, and status briefing."""
        # Check quiet mode and speech status
        if is_quiet_mode_enabled():
            self._briefing_completed = True
            return False
        if getattr(self.tts_engine, "is_speaking", False) is True:
            return False
        if not force and not is_reentry and (time.time() - self.last_interaction_time) < 3.0:
            return False

        mgr = get_memory_manager()
        raw_name = mgr.get_profile_value("identity", "name")
        user_name = raw_name if isinstance(raw_name, str) and raw_name else None

        raw_proj = mgr.get_profile_value("project", "ide") or mgr.get_profile_value("project", "name")
        project_name = raw_proj if isinstance(raw_proj, str) and raw_proj else None

        # Check episodic memory for active open threads
        latest_ep = mgr.get_latest_episode()
        open_threads = latest_ep.get("open_threads", []) if isinstance(latest_ep, dict) else []

        now = datetime.now()
        hour = now.hour
        if hour < 12:
            greeting = "Good morning"
        elif hour < 17:
            greeting = "Good afternoon"
        else:
            greeting = "Good evening"

        # Check due/overdue uncompleted reminders first, then upcoming (next 24 hours)
        due_uncompleted = mgr.get_due_or_overdue_uncompleted_reminders() if hasattr(mgr, "get_due_or_overdue_uncompleted_reminders") else []
        if not isinstance(due_uncompleted, list):
            due_uncompleted = []

        reminders = mgr.get_upcoming_reminders(hours=24)
        if not isinstance(reminders, list):
            reminders = []

        rem_phrase = ""
        if due_uncompleted:
            due_rem = due_uncompleted[0]
            due_id = due_rem["id"]
            due_task = due_rem.get("content", "task")
            due_when = "today" if due_rem.get("time_mode") == "date_only" else ""
            due_suffix = f" {due_when}" if due_when else ""
            rem_phrase = f" Reminder: {due_task} is due{due_suffix}. Have you completed it yet? Say yes to mark it complete, or I will remind you again later."
            try:
                inter_mgr = get_interaction_manager()
                if not inter_mgr.has_active_state():
                    def _complete_startup_reminder(**kw):
                        return mgr.complete_or_remove_reminder(reminder_ids=[due_id])
                    inter_mgr.set_confirmation(
                        fn=_complete_startup_reminder,
                        kwargs={"reminder_completion_check": True, "reminder_ids": [due_id]},
                        description=f"completion check for reminder: {due_task}",
                        persona=self.persona,
                        ttl=45.0,
                    )
            except Exception:
                pass
        elif reminders:
            first_rem = reminders[0]
            r_task = first_rem.get("content", "task")
            r_time = first_rem.get("event_time_absolute") or "today"
            r_mode = first_rem.get("time_mode") or ""
            if r_mode == "date_only":
                from date_parser import format_event_schedule
                rem_phrase = f" You have a reminder to {r_task} on {format_event_schedule(r_time, 'date_only', r_task)}."
            elif r_mode == "predicted":
                from date_parser import format_event_schedule
                rem_phrase = f" You have a reminder to {r_task} on {format_event_schedule(r_time, 'predicted', r_task)}."
            else:
                try:
                    dt_iso = datetime.fromisoformat(r_time)
                    r_time_str = dt_iso.strftime("%I:%M %p").lstrip("0")
                except Exception:
                    r_time_str = str(r_time)
                rem_phrase = f" You have a reminder to {r_task} at {r_time_str}."

        # Optionally surface count of staged/flagged idle research items awaiting review
        try:
            bridge = self._get_safe_bridge()
            if bridge is not None:
                cq = bridge.curiosity
                staged_cnt = len(cq.list_items(status="staged", limit=20))
                flagged_cnt = len(cq.list_items(status="contradiction_flagged", limit=20))
                total_review = staged_cnt + flagged_cnt
                if total_review > 0:
                    rem_phrase += (
                        f" I also have {total_review} staged research finding(s) awaiting your review."
                    )
        except Exception:
            pass

        # Synthesize 2-sentence conversational greeting
        if is_reentry:
            u_name_str = f", {user_name}" if user_name else ""
            if self.persona == "jarvis":
                project_cue = f"Ready to resume work on {project_name}?" if project_name else "Ready to resume work, sir?"
                briefing = f"Welcome back{u_name_str} sir. {project_cue}{rem_phrase}"
            else:
                project_cue = f"Back to building {project_name}?" if project_name else "Ready to jump back in?"
                briefing = f"Hey{u_name_str}! {project_cue}{rem_phrase}"
        else:
            if self.persona == "jarvis":
                salutation = f"{greeting}, {user_name} sir." if user_name else f"{greeting}, sir."
                project_cue = f"Ready to resume work on {project_name}?" if project_name else "Systems are fully operational."
                briefing = f"{salutation} {project_cue}{rem_phrase}"
            else:
                salutation = f"Hey {user_name}!" if user_name else "Hey there!"
                project_cue = f"Ready to work on {project_name} today?" if project_name else "All systems ready!"
                briefing = f"{salutation} {project_cue}{rem_phrase}"

        self._briefing_completed = True
        self._last_reentry_briefing_time = time.time()
        self._speak_proactive(briefing.strip(), emotion="calm")
        if due_uncompleted:
            try:
                get_interaction_manager().refresh_ttl(45.0)
            except Exception:
                pass
        return True

    def synthesize_session_digest(self, force: bool = False) -> Optional[Dict[str, Any]]:
        """Synthesize recent chat turns and tool actions into a 2-sentence narrative + open threads."""
        try:
            import json
            mgr = get_memory_manager()
            today_str = datetime.now().strftime("%Y-%m-%d")

            # Check if digest was already updated recently (e.g. within 10 minutes)
            if not force and (time.time() - getattr(self, "_last_digest_time", 0.0)) < 600.0:
                return None

            recent_turns = mgr.get_recent_chat_turns(limit=25)
            if not recent_turns or len(recent_turns) < 2:
                return None

            tool_turns = [t.get("tool_used") for t in recent_turns if t.get("tool_used")]
            user_name = mgr.get_profile_value("identity", "name") or "the user"
            project_name = mgr.get_profile_value("project", "current_project") or mgr.get_profile_value("project", "ide")

            # 1. Cloud LLM synthesis if conv_engine available
            summary = None
            open_threads = []
            if self.conv_engine and hasattr(self.conv_engine, "raw_llm_query"):
                prompt = (
                    f"Summarize the user's primary activities, accomplishments, and open tasks from these conversation turns into exactly 2 sentences, followed by a JSON list of open threads.\n"
                    f"Conversation excerpts:\n"
                    + "\n".join([f"- {t.get('role')}: {t.get('content')}" for t in recent_turns[-10:]])
                    + "\nFormat your response as:\nSUMMARY: <2 sentences>\nOPEN_THREADS: [\"<task 1>\", \"<task 2>\"]"
                )
                try:
                    raw = self.conv_engine.raw_llm_query(
                        prompt,
                        "You are an episodic memory summarizer for an AI assistant. Be concise and factual.",
                    )
                    if raw:
                        s_m = re.search(r"SUMMARY:\s*(.+?)(?:\nOPEN_THREADS:|$)", raw, re.DOTALL)
                        t_m = re.search(r"OPEN_THREADS:\s*(\[.+?\])", raw, re.DOTALL)
                        if s_m:
                            summary = s_m.group(1).strip()
                        if t_m:
                            try:
                                open_threads = json.loads(t_m.group(1).strip())
                            except Exception:
                                pass
                except Exception:
                    pass

            # 2. Deterministic Fallback if offline
            if not summary:
                tools_str = f" Tools utilized: {', '.join(set(tool_turns))}." if tool_turns else ""
                subject = "The user" if user_name == "the user" else user_name
                if project_name:
                    summary = f"{subject} focused on {project_name} tasks and assistant operations.{tools_str}"
                    open_threads = [f"Continue {project_name} development", "Review pending tasks"]
                else:
                    summary = f"{subject} worked on assistant tasks and operations.{tools_str}"
                    open_threads = ["Review pending tasks"]

            ep_id = mgr.upsert_daily_episode(
                date=today_str,
                summary=summary,
                open_threads=open_threads,
                mood_inferred=mgr.get_profile_value("mood", "current_mood") or "focused",
            )
            self._last_digest_time = time.time()
            print(f"  -> [Episodic Memory] Synthesized daily episode #{ep_id} for {today_str}: {summary}")
            return {"id": ep_id, "date": today_str, "summary": summary, "open_threads": open_threads}
        except Exception as e:
            return None

    def _get_safe_bridge(self) -> Optional[Any]:
        """Return injected bridge or live bridge ONLY when running against live memory.db (never create/mutate DB in isolated tests)."""
        if self.knowledge_bridge is not None:
            return self.knowledge_bridge
        try:
            from pathlib import Path
            from knowledge_core.bridge import DEFAULT_KNOWLEDGE_DB_PATH, get_knowledge_bridge

            mgr = get_memory_manager()
            mgr_db = getattr(mgr, "db_path", None)
            if mgr_db is None or str(mgr_db) == ":memory:":
                return None
            if Path(mgr_db).resolve() != DEFAULT_DB_PATH.resolve():
                return None
            if not DEFAULT_KNOWLEDGE_DB_PATH.exists() or DEFAULT_KNOWLEDGE_DB_PATH.stat().st_size <= 4096:
                return None
            return get_knowledge_bridge()
        except Exception:
            return None

    def _check_idle_curiosity(self, search_fn: Optional[Callable[[str], Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Silently run up to budget pending curiosity queries when truly idle, aborting immediately on activity."""
        if is_quiet_mode_enabled():
            self._log_idle_skip("quiet_mode")
            return {"ok": False, "skipped": "quiet_mode"}
        if getattr(self.tts_engine, "is_speaking", False) is True:
            self._log_idle_skip("speaking")
            return {"ok": False, "skipped": "speaking"}
        if self.recorder and getattr(self.recorder, "is_recording", False) is True:
            self._log_idle_skip("recording")
            return {"ok": False, "skipped": "recording"}
        if get_interaction_manager().has_active_state():
            self._log_idle_skip("active_interaction")
            return {"ok": False, "skipped": "active_interaction"}

        activity_ts = self._latest_activity_time()
        if (time.time() - activity_ts) < self.idle_curiosity_seconds:
            self._log_idle_skip("not_idle")
            return {"ok": False, "skipped": "not_idle"}

        bridge = self._get_safe_bridge()
        if bridge is None:
            self._log_idle_skip("no_safe_bridge")
            return {"ok": False, "skipped": "no_safe_bridge"}

        # Efficient <1ms SQLite check before creating ResearchAgent; never advance cooldown when empty or backing off
        if not bridge.curiosity.next_pending(limit=1):
            skip_reason = "backoff_wait" if getattr(bridge.curiosity, "has_cooling_pending", lambda: False)() else "empty_queue"
            self._log_idle_skip(skip_reason)
            return {"ok": True, "processed": 0, "skipped": skip_reason}

        self._last_idle_skip_reason = None
        started_ts = activity_ts
        self._last_curiosity_time = time.time()

        if search_fn is None:
            from research_agent import ResearchAgent

            research_agent = ResearchAgent(
                conv_engine=self.conv_engine,
                knowledge_bridge=bridge,
                max_steps=5,
            )

            def _default_search(q: str, depth: int = 0) -> Dict[str, Any]:
                res = research_agent.run(q, depth=depth, should_abort=_should_abort)
                if not res.get("ok"):
                    return {
                        "ok": False,
                        "offline": bool(res.get("offline")),
                        "cancelled": bool(res.get("cancelled")),
                        "error": str(res.get("error") or ""),
                    }
                return {
                    "ok": True,
                    "tldr": res.get("tldr", ""),
                    "summary": res.get("summary", ""),
                    "explanation_plan": res.get("explanation_plan") or [],
                    "key_facts": res.get("key_facts") or [],
                    "citations": res.get("citations") or [],
                    "follow_ups": res.get("follow_ups") or [],
                }

            search_fn = _default_search

        def _should_abort() -> bool:
            if not self._running and self.knowledge_bridge is None:
                return True
            if self._latest_activity_time() > started_ts:
                return True
            if getattr(self.tts_engine, "is_speaking", False) is True:
                return True
            if is_quiet_mode_enabled() or (self.recorder and getattr(self.recorder, "is_recording", False) is True):
                return True
            return False

        def _on_start(item: Dict[str, Any]) -> None:
            print(f"  -> [Idle Curiosity] Starting background research on #{item['id']} '{item['query']}'...")

        def _on_staged(staged: Dict[str, Any], item: Dict[str, Any]) -> None:
            facts_n = len(staged.get("key_facts") or [])
            q_text = str(staged.get("query") or item.get("query") or "")
            status_val = str(staged.get("status") or "staged")
            print(f"  -> [Idle Curiosity] Staged #{staged['id']} '{q_text}' ({facts_n} fact(s), status={status_val}).")

        try:
            batch_res = bridge.curiosity.process_idle_batch(
                search_fn,
                should_abort=_should_abort,
                max_queries=2,
                on_start=_on_start,
                on_staged=_on_staged,
            )
        except Exception as exc:
            print(f"  -> [Idle Curiosity Error] {exc}")
            return {"ok": False, "error": str(exc)}

        for err in batch_res.get("errors") or []:
            print(f"  -> [Idle Curiosity Error] {err}")

        if int(batch_res.get("processed") or 0) >= 1 and self.web_controller is not None:
            staged_items = batch_res.get("staged_items") or []
            if staged_items:
                lines = []
                for st in staged_items[:2]:
                    tldr_short = re.sub(r"\s+", " ", str(st.get("tldr") or "")).strip()
                    if len(tldr_short) > 160:
                        tldr_short = tldr_short[:157].rstrip() + "..."
                    lines.append(f"#{st['id']} {st['query']} [{st['status']}]: {tldr_short}")
                brief_list = "\n".join(lines)
            else:
                ids_str = ", ".join(f"#{i}" for i in (batch_res.get("staged_ids") or []))
                brief_list = f"Staged item(s): {ids_str}"
            notice = (
                f"Background research ready for review:\n{brief_list}\n"
                "Say 'review staged research' to read or approve."
            )
            try:
                self.web_controller.record_event(
                    "assistant",
                    notice,
                    persona=self.persona,
                    emotion="calm",
                    source="proactive",
                )
            except Exception as exc:
                print(f"  -> [Idle Curiosity Error] Web chat notice failed: {exc}")

        return batch_res

    def _check_battery_watchdog(self) -> bool:
        """Alert user if battery drops below 20% while unplugged."""
        try:
            batt = psutil.sensors_battery()
            if not batt or batt.power_plugged:
                self._battery_warned_levels.clear()
                return False

            pct = int(batt.percent)
            if pct <= 20 and 20 not in self._battery_warned_levels:
                self._battery_warned_levels.add(20)
                if self.persona == "jarvis":
                    msg = f"Pardon the intrusion, sir. Your workstation battery has dropped to {pct} percent. You may wish to connect your charger."
                else:
                    msg = f"Heads up! Battery is down to {pct} percent. Better plug in your charger soon!"
                self._speak_proactive(msg, emotion="serious")
                return True
        except Exception:
            pass
        return False

    def _check_post_event(self) -> bool:
        """Inquire about recently completed scheduled exams, interviews, or meetings."""
        mgr = get_memory_manager()
        try:
            with mgr._get_connection() as conn:
                # Find events that ended within the last 15 to 90 minutes
                rows = conn.execute(
                    "SELECT id, content, event_time_absolute FROM memories WHERE category IN ('exam', 'event') AND event_time_absolute IS NOT NULL ORDER BY id DESC LIMIT 10"
                ).fetchall()

                now_ts = datetime.now().timestamp()
                for r in rows:
                    mem_id = r["id"]
                    if mem_id in self._checked_in_event_ids:
                        continue
                    event_dt_str = r["event_time_absolute"]
                    try:
                        ev_dt = datetime.fromisoformat(event_dt_str)
                        ev_ts = ev_dt.timestamp()
                        elapsed_mins = (now_ts - ev_ts) / 60.0
                        # Trigger if event was 15 to 90 minutes ago
                        if 15.0 <= elapsed_mins <= 90.0:
                            self._checked_in_event_ids.add(mem_id)
                            content = r["content"]
                            # Clean up content for spoken remark
                            clean_name = re.sub(r"\b(my|the|in|at|on|tomorrow|today|\d+\s+days?)\b", "", content, flags=re.IGNORECASE).strip()
                            if self.persona == "jarvis":
                                msg = f"Pardon me, sir. I hope your {clean_name} went well. Let me know if you need any assistance."
                            else:
                                msg = f"Hey! How did your {clean_name} go? Hope it went well!"
                            self._speak_proactive(msg, emotion="cheerful")
                            return True
                    except Exception:
                        continue
        except Exception:
            pass
        return False

    def _check_session_fatigue(self) -> bool:
        """Suggest a short stretch or water break after 90 minutes of continuous activity."""
        now = time.time()
        elapsed_since_posture = now - self._last_posture_reminder_time
        if elapsed_since_posture >= 5400.0:  # 90 minutes
            self._last_posture_reminder_time = now
            if self.persona == "jarvis":
                msg = "Pardon the observation, sir, but you have been working steadily for over an hour and a half. A short break to stretch or hydrate may prove beneficial."
            else:
                msg = "Hey! You've been coding and working for an hour and a half straight. Time for a quick water break or stretch!"
            self._speak_proactive(msg, emotion="calm")
            return True
        return False

    def _check_ambient_chime_in(self) -> bool:
        """Scan ambient buffer for unaddressed user commitments and offer to set a reminder."""
        if not self.ambient_buffer:
            return False

        try:
            ambient_text = self.ambient_buffer.get_combined_context()
            if not ambient_text:
                return False

            text_hash = str(hash(ambient_text))
            if text_hash in self._processed_ambient_hashes:
                return False

            # Match: "I need to remember to call...", "Don't let me forget to study..."
            commit_match = re.search(
                r"\b(?:i\s+(?:need|have|got)\s+to\s+remember\s+to|don'?t\s+let\s+me\s+forget\s+to|remind\s+me\s+later\s+to)\s+([^,.?!]+)",
                ambient_text,
                re.IGNORECASE,
            )
            if commit_match:
                task = commit_match.group(1).strip()
                self._processed_ambient_hashes.add(text_hash)

                # Set pending confirmation in InteractionStateManager so bare "Yes" confirms it!
                inter_mgr = get_interaction_manager()
                from skills.reminder_skill import set_reminder

                inter_mgr.set_confirmation(
                    fn=set_reminder,
                    kwargs={"task": task, "time": "in 1 hour"},
                    description=f"reminder to {task}",
                    persona=self.persona,
                    ttl=25.0,
                )

                if self.persona == "jarvis":
                    msg = f"Pardon me, sir. I overheard that you need to {task}. Shall I set a reminder for you?"
                else:
                    msg = f"Hey, I noticed you mentioned you need to {task}. Would you like me to set a reminder for that?"

                self._speak_proactive(msg, emotion="calm")
                return True
        except Exception:
            pass

        return False


def synthesize_episodic_digest(conv_engine: Optional[Any] = None) -> Optional[Dict[str, Any]]:
    """Synthesize and store daily episodic digest (callable on session exit)."""
    d = ProactiveCompanionDaemon(tts_engine=None, conv_engine=conv_engine)
    return d.synthesize_session_digest(force=True)
