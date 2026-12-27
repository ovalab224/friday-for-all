"""context_rewriter.py - SmolLM Contextual Command Rewriter & Reference Resolver.

Phase 4 & 5 Feature:
When Needle routing confidence drops below 50% (< 0.50) or returns no matched tools,
this module evaluates user intent and colloquial phrasing, rewriting ambiguous or conversational
requests into explicit tool calls (e.g., "write some notes down" -> "open notepad").

Phase 5 Ambient Reference Resolution:
When user gives an ambiguous command containing pronouns (e.g. "open it", "turn it on", "do that")
with recent ambient room context (e.g. "can you open the fan"), this module extracts the target
action and resolves it into an explicit command ("open the fan").
"""

import os
import re
import subprocess
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).parent.resolve()
LLAMA_CLI = ROOT_DIR / "model" / "bin" / "llama-cli.exe"
SMOLLM_MODEL = ROOT_DIR / "model" / "smollm" / "SmolLM2-135M-Instruct-Q4_K_M.gguf"


class SmolLMContextRewriter:
    """Understands conversational intent and rewrites colloquial prompts into explicit commands."""

    def __init__(self):
        # Semantic intent patterns mapped to explicit tool commands
        self._rules = [
            # 1. Notes & Writing -> Notepad
            (
                r"\b(write\s+(down\s+)?(some\s+)?notes?|take\s+(a\s+)?note|jot\s+(down\s+)?notes?|open\s+notes?|make\s+a\s+note|start\s+writing|need\s+a\s+place\s+to\s+write|place\s+to\s+write\s+words|somewhere\s+to\s+write\s+text)\b",
                "open notepad",
            ),
            # 2. Calculator & Math -> Calculator
            (
                r"\b(do\s+(some\s+)?math|calculate(\s+something)?|need\s+a\s+calculator|solve\s+math|run\s+calc)\b",
                "open calculator",
            ),
            # 3. Web & Browsing -> Chrome / Browser
            (
                r"\b(surf(\s+the)?\s+internet|browse(\s+the)?\s+web|open(\s+the)?\s+(web|internet|browser)|go\s+online|search\s+the\s+web)\b",
                "open chrome",
            ),
            # 4. Volume Lower / Quiet -> set_volume lower
            (
                r"\b(turn\s+(down\s+)?(the\s+)?sound\s+down|lower\s+(the\s+)?volume|reduce\s+(the\s+)?sound|too\s+loud|volume\s+down|sound\s+down)\b",
                "set volume to 20",
            ),
            # 5. Volume Raise / Louder -> set_volume higher
            (
                r"\b(turn\s+(up\s+)?(the\s+)?sound\s+up|raise\s+(the\s+)?volume|increase\s+(the\s+)?sound|make\s+it\s+louder|volume\s+up|sound\s+up)\b",
                "set volume to 80",
            ),
            # 5.1 Brightness Lower / Dim / Blinding
            (
                r"\b(?:screen\s+is\s+too\s+bright|blinding(?:\s+my\s+eyes|\s+me)?|too\s+bright|screen\s+too\s+bright|dim\s+(?:the\s+)?screen|lower\s+(?:the\s+)?brightness|brightness\s+down)\b",
                "set screen brightness to 20",
            ),
            # 5.2 Brightness Higher / Brighter / Too Dark
            (
                r"\b(?:screen\s+is\s+too\s+dark|too\s+dark|screen\s+too\s+dim|too\s+dim|brighten\s+(?:the\s+)?screen|raise\s+(?:the\s+)?brightness|brightness\s+up)\b",
                "set screen brightness to 80",
            ),
            # 6. Mute / Silence
            (
                r"\b(silence(\s+the\s+audio)?|mute(\s+the\s+system|\s+audio|\s+sound)?|be\s+quiet|shut\s+up|kill\s+the\s+sound|turn\s+off\s+sound)\b",
                "set volume mode mute",
            ),
            # 7. Unmute / Sound back
            (
                r"\b(unmute(\s+the\s+system|\s+audio|\s+sound)?|bring\s+(the\s+)?sound\s+back|turn\s+on\s+sound|audio\s+on)\b",
                "set volume mode unmute",
            ),
            # 8. Terminal / Command Prompt
            (
                r"\b(open\s+(the\s+)?(shell|console|command\s+line|cmd|powershell)|open\s+terminal)\b",
                "open terminal",
            ),
            # 9. File Explorer / Files
            (
                r"\b(open\s+(my\s+)?files|open\s+(the\s+)?(file\s+explorer|folder|directory)|show\s+files)\b",
                "open explorer",
            ),
            # 10. Task Manager
            (
                r"\b(open\s+task\s+manager|check\s+(system\s+)?performance|show\s+processes|open\s+taskmgr)\b",
                "open task manager",
            ),
            # 11. Drawing / Paint
            (
                r"\b(draw(\s+something)?|sketch(\s+something)?|open\s+paint)\b",
                "open paint",
            ),
            # 11.5 Activate Panic Mode
            (
                r"\b(?:(?:turn\s+)?on|enable|activate|start|trigger|enter)\s+(?:the\s+)?panic\s+mode\b",
                "panic mode",
            ),
            # 12. Release Panic Mode
            (
                r"\b(release|exit|disable|undo|turn\s+off|off|cancel)\s+(the\s+)?panic\s+mode\b",
                "release panic mode",
            ),
            # 13. System Sleep Mode (including Whisper phonetic 'sleeve mode')
            (
                r"\b(put\s+(it|the\s+pc|pc|the\s+computer|computer|system)\s+on\s+(sleep|sleeve(\s+mode)?|sleep\s+mode)|sleep(\s+the)?\s+(pc|computer|system)|sleeve\s+mode)\b",
                "sleep the system",
            ),
            # 14. System Shutdown
            (
                r"\b(?:shut\s*down|turn\s*off|power\s*off)\s+(?:the\s+|my\s+)?(?:pc|computer|system|laptop|workstation)\b",
                "shutdown the system",
            ),
            # 15. System Restart
            (
                r"\b(?:restart|reboot)\s+(?:the\s+|my\s+)?(?:pc|computer|system|laptop|workstation)\b",
                "restart the system",
            ),
            # 16. System Lock
            (
                r"\b(?:lock)\s+(?:the\s+|my\s+)?(?:pc|computer|system|laptop|workstation|screen)\b",
                "lock the system",
            ),
            # 17. Clear Chat History
            (
                r"\b(?:clear|wipe|delete|erase)\s+(?:all\s+)?(?:chat\s+)?(?:history|conversations?|logs?)\b",
                "clear chat history",
            ),
        ]

        # Pronoun & Ambiguous Reference Patterns
        self._ambiguous_triggers = [
            r"\b(open\s+(it|that|this))\b",
            r"\b(start\s+(it|that|this))\b",
            r"\b(launch\s+(it|that|this))\b",
            r"\b(turn\s+(it|that|this)\s+(on|off))\b",
            r"\b(turn\s+(on|off)\s+(it|that|this))\b",
            r"\b(switch\s+(it|that|this)\s+(on|off))\b",
            r"\b(switch\s+(on|off)\s+(it|that|this))\b",
            r"\b(power\s+(it|that|this)\s+(on|off))\b",
            r"\b(close\s+(it|that|this))\b",
            r"\b(shut\s+(it|that|this)\s+down)\b",
            r"\b(dim\s+(it|that|this))\b",
            r"\b(do\s+(that|it|the\s+same(\s+thing)?))\b",
            r"\b(can\s+you\s+do\s+(that|it))\b",
            r"\b(please\s+do\s+(that|it))\b",
        ]

    def is_ambiguous_command(self, text: str) -> bool:
        """Check if a command relies on pronouns or implicit references."""
        if not text:
            return False
        clean = text.strip().lower()
        return any(re.search(pat, clean, re.IGNORECASE) for pat in self._ambiguous_triggers)

    def resolve_ambient_reference(
        self,
        command: str,
        ambient_context: str,
        allow_llm: bool = False,
    ) -> Optional[str]:
        """Resolve ambiguous pronouns ('it', 'that', 'do that') using recent ambient context."""
        if not command or not ambient_context:
            return None

        clean_cmd = command.strip().lower()
        clean_ctx = ambient_context.strip().lower()

        # 1. Fast Deterministic Entity Binding (0ms latency path)
        resolved = self._fast_ambient_resolve(clean_cmd, clean_ctx)
        if resolved:
            return resolved

        # 2. Local SmolLM2 Neural LLM Inference (disabled in live routing for 0ms sub-second latency)
        if allow_llm and self.is_ambiguous_command(clean_cmd) and LLAMA_CLI.exists() and SMOLLM_MODEL.exists():
            return self._llm_ambient_resolve(clean_cmd, clean_ctx)

        return None

    def _fast_ambient_resolve(self, command: str, context: str) -> Optional[str]:
        """Extract candidate action from ambient context and bind with user command intent."""
        # 1. Smart Devices & Appliances (Fan, Lights, AC, TV)
        # Check if context mentions fan
        if re.search(r"\b(fan|ceiling\s+fan|table\s+fan)\b", context):
            if re.search(r"\b(open|turn\s+on|switch\s+on|start|do\s+that|do\s+it)\b", command):
                if re.search(r"\b(turn\s+off|close|shut)\s+(the\s+)?fan\b", context):
                    return "turn off the fan"
                return "turn on the fan"
            elif re.search(r"\b(close|turn\s+off|switch\s+off|shut)\b", command):
                return "turn off the fan"

        # Check if context mentions lights / lamp
        if re.search(r"\b(lights?|lamp)\b", context):
            if re.search(r"\b(dim|turn\s+off|switch\s+off|close)\b", command):
                return "turn off the lights"
            elif re.search(r"\b(turn\s+on|switch\s+on|open|brighten|do\s+that|do\s+it)\b", command):
                if re.search(r"\b(dim|turn\s+off|switch\s+off)\b", context):
                    return "turn off the lights"
                return "turn on the lights"

        # Check if context mentions AC / cooler
        if re.search(r"\b(ac|air\s+conditioner|cooler)\b", context):
            if re.search(r"\b(turn\s+off|switch\s+off|close)\b", command):
                return "turn off the ac"
            elif re.search(r"\b(open|turn\s+on|switch\s+on|start|do\s+that|do\s+it)\b", command):
                return "turn on the ac"

        # Check if context mentions TV
        if re.search(r"\b(tv|television)\b", context):
            if re.search(r"\b(turn\s+off|switch\s+off|close)\b", command):
                return "turn off the tv"
            elif re.search(r"\b(open|turn\s+on|switch\s+on|start|do\s+that|do\s+it)\b", command):
                return "turn on the tv"

        # 2. Applications (Notepad, Chrome, Calculator, Terminal, Paint, Explorer)
        if re.search(r"\b(notepad|notes?|write\s+(down\s+)?(something|notes?)|jot\s+down)\b", context):
            if re.search(r"\b(open|launch|start|do\s+that|do\s+it)\b", command):
                return "open notepad"

        if re.search(r"\b(chrome|browser|web|surf|internet)\b", context):
            if re.search(r"\b(open|launch|start|do\s+that|do\s+it)\b", command):
                return "open chrome"

        if re.search(r"\b(calculator|math|calculate)\b", context):
            if re.search(r"\b(open|launch|start|do\s+that|do\s+it)\b", command):
                return "open calculator"

        if re.search(r"\b(terminal|shell|cmd|powershell)\b", context):
            if re.search(r"\b(open|launch|start|do\s+that|do\s+it)\b", command):
                return "open terminal"

        if re.search(r"\b(paint|draw|sketch)\b", context):
            if re.search(r"\b(open|launch|start|do\s+that|do\s+it)\b", command):
                return "open paint"

        # 3. Volume & Sound
        if re.search(r"\b(volume|sound|audio|too\s+loud|loud|quiet)\b", context):
            if re.search(r"\b(lower|down|quieter|reduce|dim|do\s+that|do\s+it)\b", command):
                return "set volume to 20"
            elif re.search(r"\b(raise|up|louder|increase)\b", command):
                return "set volume to 80"

        return None

    def _llm_ambient_resolve(self, command: str, context: str) -> Optional[str]:
        """Invoke local SmolLM2-135M to resolve complex colloquial references."""
        prompt = (
            f"<|im_start|>system\n"
            f"You are a command reference resolver for a personal assistant. "
            f"Given recent room conversation and an ambiguous user command (which uses pronouns like 'it', 'that'), "
            f"rewrite the command into a clear, explicit tool command (e.g. 'open the fan', 'open notepad', 'turn on lights'). "
            f"If the conversation does not clarify what was meant, reply NONE.\n<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Recent room conversation: \"{context}\"\n"
            f"User command: \"{command}\"\n"
            f"Explicit command:<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        import tempfile

        temp_file = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".txt")
        try:
            temp_file.write(prompt)
            temp_file.flush()
            temp_file.close()
            temp_path = temp_file.name

            cmd = [
                str(LLAMA_CLI),
                "-m", str(SMOLLM_MODEL),
                "-f", temp_path,
                "-n", "16",
                "-c", "512",
                "-t", "2",
                "--temp", "0.1",
                "--no-display-prompt",
                "-no-cnv",
            ]
            res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=8.0, check=False)
            if isinstance(getattr(res, "returncode", None), int) and res.returncode != 0:
                cmd_retry = [c for c in cmd if c != "-no-cnv"]
                res = subprocess.run(cmd_retry, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=8.0, check=False)

            output = res.stdout.strip().split("\n")[0].strip().strip('"').strip("'")
            if output and output.upper() != "NONE" and len(output) <= 40:
                clean_output = output.lower().replace("<|im_end|>", "").strip()
                if clean_output and clean_output != command.lower():
                    return clean_output
        except Exception:
            pass
        finally:
            try:
                os.unlink(temp_file.name)
            except OSError:
                pass

        return None

    def rewrite(self, text: str, context: Optional[str] = None) -> Optional[str]:
        """Analyze text (and optional ambient context) and return an explicit command,

        or None if no match is found.
        """
        if not text:
            return None

        clean = text.strip().lower()

        # 0. Phonetic & acoustic normalization
        try:
            from stt_normalizer import normalize_stt_transcription
            clean = normalize_stt_transcription(clean).lower()
        except ImportError:
            pass

        # 1. If context is provided, attempt ambient reference resolution first
        if context:
            ambient_resolved = self.resolve_ambient_reference(clean, context)
            if ambient_resolved:
                return ambient_resolved

        # 2. Check for reminder expressions
        try:
            from date_parser import extract_reminder_details

            rem = extract_reminder_details(clean)
            if rem:
                task, dt, friendly = rem
                return f"remind me to {task} {friendly}"
        except Exception:
            pass

        # 3. Dynamic parameter extraction for Volume and Brightness
        vol_m = re.search(r"\b(?:make|put|change|set|turn)\s+(?:the\s+)?volume\s+(?:at|to)\s+(\d{1,3})%?\b", clean)
        if vol_m:
            return f"set volume to {vol_m.group(1)}"

        bright_m = re.search(r"\b(?:make|put|change|set|adjust)?\s*(?:the\s+)?brightness\s+(?:at|to)\s+(\d{1,3})%?\b", clean)
        if bright_m:
            return f"set screen brightness to {bright_m.group(1)}"

        # 4. Check semantic pattern rules
        for pattern, replacement in self._rules:
            if re.search(pattern, clean, re.IGNORECASE):
                return replacement

        return None

