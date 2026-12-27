"""persona.py - Dual-Persona & Spoken Confirmation Management for Jarvas / Friday.

Handles:
- Active persona tracking ("jarvis" vs "friday")
- Wake-word detection and command extraction
- SmolLM2 Path A natural Indian spoken confirmations tagged with emotional cues
- Unmatched / low-confidence feedback responses with apologetic prosody
"""

import random
import re
from typing import Optional, Tuple


class PersonaManager:
    """Manages active persona state and generates persona-aligned confirmations and feedback."""

    _PATH_OR_URL_RE = re.compile(
        r"[A-Za-z][A-Za-z0-9+.\-]*://\S+|"
        r"www\.\S+|"
        r"\"[^\"]*[\\/][^\"]*\"|"
        r"'[^']*[\\/][^']*'|"
        r"[A-Za-z]:[\\/][^\s\"']*|"
        r"\\\\[^\s\"']+|"
        r"[A-Za-z0-9_.~+\-]*[\\/][^\s\"']*",
        re.IGNORECASE,
    )
    _STANDALONE_WAKE_RE = re.compile(
        r"(?<![\\/._\-A-Za-z0-9])(jarvis|friday)(?![\\/._\-A-Za-z0-9])",
        re.IGNORECASE,
    )

    @classmethod
    def _find_wake_match(cls, text: str) -> Optional[re.Match]:
        """Find standalone wake word while ignoring any occurrences inside URLs or file paths."""
        if not text:
            return None
        masked = cls._PATH_OR_URL_RE.sub(lambda m: " " * len(m.group(0)), text)
        return cls._STANDALONE_WAKE_RE.search(masked)

    def __init__(self, default_persona: str = "jarvis"):
        self.active_persona = default_persona.lower()

    def extract_persona_and_command(self, text: str) -> Tuple[str, str]:
        """Detect if user addressed 'Jarvis' or 'Friday', update active persona,
        and return (persona, clean_command).
        """
        raw = text.strip()

        # Match standalone wake word (never inside Windows/POSIX file paths or URLs)
        match = self._find_wake_match(raw)
        if match:
            matched_persona = match.group(1).lower()
            self.active_persona = matched_persona
            # Slice the command starting strictly after the wake word
            command_part = raw[match.end():].lstrip(" ,:;-")
            clean = self._clean_command_prefix(command_part)
            return (matched_persona, clean.strip())

        # No wake word: retain active persona
        clean = self._clean_command_prefix(raw)
        return (self.active_persona, clean.strip())

    def has_wake_word(self, text: str) -> bool:
        """Check if speech contains a standalone wake word ('jarvis' or 'friday')."""
        return bool(self._find_wake_match(text or ""))

    def _clean_command_prefix(self, command: str) -> str:
        """Strip conversational prefixes like 'please', 'can you', and filler phrases like 'do a work', 'okay', 'so', 'hey'."""
        cmd = command.strip()
        try:
            from interaction_manager import get_interaction_manager
            im = get_interaction_manager()
            if im.get_active() is not None:
                # If an interaction state is active (confirmation, folder choice, slot filling),
                # do not strip 'ok' or 'okay' because they are valid affirmative user responses!
                if re.match(r"^(ok|okay)\b", cmd, re.IGNORECASE):
                    return cmd
        except Exception:
            pass

        filler_pattern = re.compile(
            r"^(?:do\s+(?:a\s+|one\s+)?work|ek\s+kaam\s+kar(?:o)?|okay|ok|so|hey|hi|hello|well|please|can\s+you|could\s+you|would\s+you|kindly|just)[,\s:]*",
            re.IGNORECASE,
        )
        prev = None
        while prev != cmd:
            prev = cmd
            cleaned_attempt = filler_pattern.sub("", cmd).strip()
            # Do NOT strip if the remaining string would become empty
            if not cleaned_attempt:
                break
            cmd = cleaned_attempt
        return cmd

    def _extract_short_action_phrase(self, res: dict) -> Optional[str]:
        """Extract a compact descriptive phrase from a single tool execution result."""
        if not isinstance(res, dict) or not res.get("ok", True):
            return None
        act = res.get("action") or res.get("_call_name") or ""
        if act == "set_brightness":
            return f"screen brightness set to {res.get('level', 50)}%"
        if act == "set_volume" or "volume" in res or ("level" in res and "muted" in res):
            mode = res.get("mode", "set")
            if mode == "mute":
                return "volume muted"
            elif mode == "unmute":
                return "volume unmuted"
            return f"volume adjusted to {res.get('level', 50)}%"
        if "opened" in res:
            return f"opened {str(res['opened']).capitalize()}"
        if act == "open_folder" or "folder" in res:
            return f"opened folder {res.get('folder', '')}".strip()
        if act == "panic_mode":
            return "panic mode activated"
        if act == "release_panic_mode":
            return "panic mode released"
        if act == "set_quiet_mode":
            return "quiet mode enabled" if res.get("quiet_mode") else "quiet mode disabled"
        if "task" in res and ("time" in res or act == "set_reminder"):
            return f"set reminder for {res.get('task')}"
        if res.get("remembered") or act == "remember_fact":
            return "saved to memory"
        if act == "write_clipboard":
            return "copied text to clipboard"
        if act == "read_clipboard":
            return "read clipboard"
        if act == "clear_chat_history":
            return "chat history cleared"
        if act == "show_chat_history" or ("history" in res and not act == "clear_chat_history"):
            return "retrieved recent conversation history"
        if act == "media_control":
            return f"media {res.get('action_type', 'control')}"
        if act == "complete_reminder":
            return f"completed reminder {res.get('task', '')}".strip()
        if act == "evaluate_math":
            return f"calculated {res.get('result', '')}".strip()
        if act == "save_second_brain_note":
            return "saved note to second brain"
        if act == "recall_second_brain":
            return "searched second brain"
        if act == "save_verified_fact":
            return "saved verified fact"
        if act == "index_python_codebase":
            return "indexed Python codebase"
        if act == "query_code_symbol":
            return "retrieved symbol signature"
        if act == "run_restricted_python":
            return "executed Python snippet"
        if act == "web_search_and_read":
            return "searched the web"
        if act == "queue_research_topic":
            return "queued research topic"
        if act == "review_staged_research":
            return "reviewed staged research"
        if act == "deep_research_topic":
            return "researched topic deeply"
        if act == "type_text_into_window":
            return f"typed into {res.get('target_window', 'active window')}"
        return None

    def generate_spoken_confirmation(
        self,
        persona: str,
        results: list,
        command_text: str = "",
    ) -> Tuple[str, str]:
        """SmolLM2 Path A Generator: produces a natural, short (<10 words)

        Indian-styled spoken confirmation along with its emotional state:
        Returns: (spoken_text, emotion)
        """
        persona = persona.lower()
        if not results:
            if persona == "jarvis":
                return ("I apologize, sir. No skill matched that request.", "apologetic")
            return ("Sorry, I couldn't find a skill for that.", "apologetic")

        # 0. Safety confirmation warning across ANY result in batch
        for res in results:
            if isinstance(res, dict) and res.get("requires_confirmation"):
                warning = res.get("warning") or "This action requires confirmation."
                return (warning, "serious")

        # 0.5. Multi-candidate Disambiguation Prompt (allow up to 2500 chars for 10+ candidates)
        first_cand = results[0] if isinstance(results, list) and len(results) > 0 else {}
        if isinstance(first_cand, dict) and first_cand.get("needs_disambiguation"):
            raw_text = str(first_cand.get("summary") or first_cand.get("prompt_title") or "Which option would you like, sir?").replace("\r\n", "\n").strip()
            spoken = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", raw_text)).strip()
            if len(spoken) > 2500:
                spoken = spoken[:2497] + "..."
            return (spoken, "calm")

        # Multi-tool execution aggregation (e.g. compound brightness + volume adjustments)
        if len(results) > 1:
            phrases = []
            failed_phrases = []
            for r in results:
                if isinstance(r, dict) and not r.get("ok", True):
                    err_act = r.get("action") or r.get("_call_name") or r.get("opened") or "action"
                    if "opened" in r:
                        failed_phrases.append(f"could not open {r['opened']}")
                    else:
                        failed_phrases.append(f"{err_act} failed")
                else:
                    p = self._extract_short_action_phrase(r)
                    if p:
                        phrases.append(p)

            # Case: At least one succeeded and at least one failed
            if phrases and failed_phrases:
                from collections import Counter
                counts = Counter(phrases)
                deduped = []
                for p, cnt in counts.items():
                    if cnt > 1:
                        deduped.append(f"{p} ({cnt} times)")
                    else:
                        deduped.append(p)
                combined_success = " and ".join(deduped)
                combined_fail = ", but ".join(failed_phrases)
                if persona == "jarvis":
                    return (f"{combined_success.capitalize()}, sir, but {combined_fail}.", "apologetic")
                return (f"{combined_success.capitalize()}, but {combined_fail}.", "apologetic")

            # Case: Multiple successes
            if len(phrases) > 1:
                from collections import Counter
                counts = Counter(phrases)
                deduped = []
                for p, cnt in counts.items():
                    if cnt > 1:
                        if p == "saved to memory":
                            deduped.append(f"saved {cnt} items to memory")
                        elif p.startswith("set reminder"):
                            deduped.append(f"scheduled {cnt} reminders")
                        elif p == "copied text to clipboard":
                            deduped.append("copied to clipboard")
                        else:
                            deduped.append(f"{p} ({cnt} times)")
                    else:
                        deduped.append(p)
                combined = " and ".join(deduped)
                if persona == "jarvis":
                    return (f"{combined.capitalize()}, sir.", "calm")
                return (f"{combined.capitalize()}!", "cheerful")

        # Parse first result payload
        first_result = results[0] if isinstance(results, list) and len(results) > 0 else {}
        if not isinstance(first_result, dict):
            first_result = {}

        # 1. Application Opened
        if "opened" in first_result and first_result.get("ok"):
            app_name = str(first_result["opened"]).capitalize()
            if persona == "jarvis":
                options = [
                    f"Right away, sir. Opening {app_name} for you.",
                    f"Bilkul sir, opening {app_name} now.",
                    f"{app_name} has been opened, sir.",
                    f"Consider it done, sir. {app_name} is ready.",
                ]
                return (random.choice(options), "cheerful")
            else:  # Friday
                options = [
                    f"Got it! Opening {app_name} for you.",
                    f"Haanji! Opening {app_name} right away.",
                    f"All set! {app_name} is ready.",
                    f"Done! Opening {app_name} now.",
                ]
                return (random.choice(options), "cheerful")

        # 1.5. Screen Brightness Adjusted
        if first_result.get("action") == "set_brightness" and first_result.get("ok"):
            level = first_result.get("level", 50)
            if persona == "jarvis":
                return (f"Screen brightness set to {level} percent, sir.", "calm")
            return (f"Brightness adjusted to {level}%!", "cheerful")

        # 1.5. Panic Mode Activated
        if first_result.get("action") == "panic_mode" and first_result.get("ok"):
            if persona == "jarvis":
                return ("Panic mode activated, sir. Audio muted and workstation locked.", "calm")
            return ("Panic mode activated! Muting audio and locking workstation now.", "serious")

        # 1.6. Panic Mode Released
        if first_result.get("action") == "release_panic_mode" and first_result.get("ok"):
            if persona == "jarvis":
                return ("Panic mode has been deactivated, sir. Audio is unmuted.", "calm")
            return ("Panic mode released! Audio is unmuted.", "cheerful")

        # 1.7. Open Folder Confirmation
        if first_result.get("action") == "open_folder" and first_result.get("ok"):
            from pathlib import Path
            folder_name = first_result.get("name") or (Path(first_result.get("path")).name if first_result.get("path") else "folder")
            if persona == "jarvis":
                return (f"Opening {folder_name} in File Explorer, sir.", "calm")
            return (f"Opening {folder_name} for you in File Explorer!", "cheerful")

        # 1.8. Open All Folders Confirmation
        if first_result.get("action") == "open_all_folders" and first_result.get("ok"):
            count = first_result.get("count", 0)
            if persona == "jarvis":
                return (f"Opening all {count} folders in File Explorer, sir.", "calm")
            return (f"Opening all {count} folders in File Explorer!", "cheerful")

        # 1.85. Direct Dictation / Typing Confirmation (never echo dictated text aloud)
        if first_result.get("action") == "type_text_into_window" and first_result.get("ok") and first_result.get("typed"):
            target_win = str(first_result.get("target_window") or "the active window").strip()
            if persona == "jarvis":
                return (f"Typed that into {target_win}, sir.", "calm")
            return (f"Typed that into {target_win}!", "cheerful")

        # 1.86. Safe Hotkey Confirmation
        if first_result.get("action") == "send_hotkey_into_window" and first_result.get("ok") and first_result.get("hotkey_sent"):
            hk = str(first_result.get("hotkey") or "shortcut").strip()
            target_win = str(first_result.get("target_window") or "the active window").strip()
            if persona == "jarvis":
                return (f"Pressed {hk} in {target_win}, sir.", "calm")
            return (f"Pressed {hk} in {target_win}!", "cheerful")

        # 1.9. Quiet Mode Confirmation
        if first_result.get("action") == "set_quiet_mode" and first_result.get("ok"):
            enabled = first_result.get("quiet_mode", True)
            if persona == "jarvis":
                msg = "Quiet mode is now active, sir. I will remain silent." if enabled else "Quiet mode deactivated, sir. Companion features restored."
                return (msg, "calm")
            else:
                msg = "Quiet mode enabled! I'll keep quiet." if enabled else "Quiet mode turned off! Ready to assist."
                return (msg, "calm")

        # 2. System Volume Adjusted
        if "level" in first_result and first_result.get("ok"):
            mode = first_result.get("mode", "set")
            level = first_result.get("level", 50)
            if mode == "mute":
                return (
                    "System muted, sir." if persona == "jarvis" else "Muted the volume for you!",
                    "calm",
                )
            elif mode == "unmute":
                return (
                    "System unmuted, sir." if persona == "jarvis" else "Unmuted!",
                    "cheerful",
                )
            else:
                if persona == "jarvis":
                    options = [
                        f"Haanji sir, adjusted volume to {level}.",
                        f"Volume has been set to {level} percent, sir.",
                        f"Done, sir. Adjusted volume to {level}.",
                    ]
                    return (random.choice(options), "calm")
                else:
                    options = [
                        f"Haanji! Volume set to {level}.",
                        f"Bilkul! Volume is now {level}.",
                        f"All done! Volume is now {level}.",
                    ]
                    return (random.choice(options), "cheerful")

        # 3. Reminder Set Confirmation
        if first_result.get("reminder") and first_result.get("ok"):
            task = first_result.get("task", "your task")
            t_str = first_result.get("time", "the scheduled time")
            if persona == "jarvis":
                options = [
                    f"Right away, sir. I have set a reminder for {task} {t_str}.",
                    f"Bilkul sir, I shall remind you about {task} {t_str}.",
                    f"Reminder confirmed, sir. You will be reminded to {task} {t_str}.",
                ]
                return (random.choice(options), "cheerful")
            else:
                options = [
                    f"Got it! Set a reminder for {task} {t_str}!",
                    f"Haanji! I'll remind you to {task} {t_str}.",
                    f"Done! I've noted down to remind you about {task} {t_str}.",
                ]
                return (random.choice(options), "cheerful")

        # 4. List Reminders Confirmation
        if "reminders" in first_result and first_result.get("ok"):
            count = first_result.get("count", 0)
            if count == 0:
                return (
                    "You have no active reminders scheduled, sir." if persona == "jarvis" else "You don't have any pending reminders right now!",
                    "calm",
                )
            reminders = first_result.get("reminders", [])
            slice_tasks = [r.get("task", "") for r in reminders[:5] if r.get("task")]
            more_str = f", and {count - 5} more" if count > 5 else ""
            tasks = ", ".join(slice_tasks) + more_str
            if persona == "jarvis":
                return (f"You have {count} active reminder{'s' if count != 1 else ''}, sir: {tasks}.", "calm")
            return (f"You have {count} reminder{'s' if count != 1 else ''} coming up: {tasks}!", "cheerful")

        # 4.5. List Memories Confirmation
        if "memories" in first_result and first_result.get("ok"):
            count = first_result.get("count", 0)
            if count == 0:
                return (
                    "You have no saved memories or preferences, sir." if persona == "jarvis" else "You don't have any saved memories or preferences yet!",
                    "calm",
                )
            summary = first_result.get("summary", "")
            return (summary, "calm")

        # 5. Remembered Fact / Preference
        if first_result.get("remembered") and first_result.get("ok"):
            if persona == "jarvis":
                options = [
                    "I have committed that to memory, sir.",
                    "Understood, sir. I shall remember that.",
                ]
                return (random.choice(options), "calm")
            else:
                options = [
                    "Got it, saved to memory!",
                    "Noted! I'll remember that!",
                ]
                return (random.choice(options), "cheerful")

        # 5.5. Memory Recalled
        if "recalled" in first_result and first_result.get("ok"):
            if not first_result.get("recalled"):
                spoken = "I do not have any saved memories about that, sir." if persona == "jarvis" else "I don't have any memories saved about that yet!"
                return (spoken, "apologetic")
            summary = first_result.get("summary", "")
            return (summary, "calm")

        # 5.6. Show Chat History Confirmation
        if (first_result.get("action") == "show_chat_history" or "history" in first_result) and first_result.get("ok") and not first_result.get("cleared"):
            count = first_result.get("count", 0)
            if count == 0:
                return (
                    "You have no recorded conversation history yet, sir." if persona == "jarvis" else "No chat history recorded yet!",
                    "calm",
                )
            summary = first_result.get("summary")
            if summary:
                return (summary, "calm")

        # 5.7. Chat History Cleared Confirmation
        if first_result.get("cleared") and first_result.get("ok"):
            if persona == "jarvis":
                return ("I have permanently cleared your chat history as requested, sir.", "calm")
            return ("Chat history cleared successfully!", "calm")

        # 5.75. Background Agent Task Spawning
        if first_result.get("task_id") and first_result.get("status") in ("QUEUED", "RUNNING") and first_result.get("ok"):
            if persona == "jarvis":
                return ("On it, sir. Spinning up a background agent to handle that.", "calm")
            return ("On it! Spinning up a background agent to handle that.", "cheerful")

        # 5.78. Research Answers, Deep Explanations, Document Summaries, File Lists & Staged Briefs
        res_action = first_result.get("action") or first_result.get("_call_name") or ""
        if res_action in (
            "web_search_and_read",
            "deep_research_topic",
            "review_staged_research",
            "summarize_document",
            "scan_all_drives",
            "search_local_files",
            "browser_agent_action",
            "mcp_hub_action",
        ) and (
            first_result.get("summary") or first_result.get("tldr")
        ):
            if first_result.get("ok"):
                text = str(first_result.get("summary") or first_result.get("tldr")).replace("\r\n", "\n").strip()
                spoken = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()
                if res_action == "deep_research_topic":
                    max_len = 4000
                elif res_action in ("browser_agent_action", "mcp_hub_action"):
                    max_len = 3200
                elif res_action in ("review_staged_research", "summarize_document"):
                    max_len = 2500
                elif res_action in ("scan_all_drives", "search_local_files"):
                    max_len = 1500
                else:
                    max_len = 900
                if len(spoken) > max_len:
                    spoken = spoken[: max_len - 3] + "..."
                return (spoken, "calm")
            if first_result.get("summary"):
                return (str(first_result["summary"]).strip(), "calm")

        # 5.8. Spoken Summary or Shell Output Payload
        if (first_result.get("summary") or first_result.get("output")) and first_result.get("ok"):
            text = str(first_result.get("summary") or first_result.get("output")).strip()
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            spoken = ". ".join(lines[:2]) if len(lines) > 2 else " ".join(lines)
            if len(spoken) > 180:
                spoken = spoken[:177] + "..."
            return (spoken, "calm")

        # 6. Generic Action Confirmation
        if first_result.get("ok"):
            if persona == "jarvis":
                options = [
                    "Done, sir.",
                    "Bilkul sir, task completed.",
                    "Right away, sir. Action executed.",
                ]
                return (random.choice(options), "cheerful")
            else:
                options = [
                    "All done!",
                    "Haanji, task is complete!",
                    "Done for you!",
                ]
                return (random.choice(options), "cheerful")

        # 4. Error / Offline Queued State
        if first_result.get("queued") and first_result.get("summary"):
            return (str(first_result["summary"]), "calm")

        err = first_result.get("error", "An error occurred")
        if persona == "jarvis":
            return (f"Apologies sir, encountered an issue: {err}", "apologetic")
        return (f"Arey, couldn't complete that: {err}", "apologetic")

    def generate_unmatched_feedback(
        self,
        persona: str,
        raw_command: str = "",
    ) -> Tuple[str, str]:
        """Produce verbal feedback when Needle confidence < 50% and rewrite fails.

        Returns: (feedback_text, "apologetic")
        """
        persona = persona.lower()
        if persona == "jarvis":
            options = [
                "I apologize, sir, but I could not understand or match that command.",
                "Apologies sir, I am unable to identify the required action.",
                "I am at your service, sir, but no skill matched that request.",
            ]
            return (random.choice(options), "apologetic")
        else:
            options = [
                "Sorry, I couldn't quite figure out what you wanted me to do!",
                "Arey, I couldn't understand that command. Could you please rephrase?",
                "Oops! I couldn't find a skill matching that request.",
            ]
            return (random.choice(options), "apologetic")
