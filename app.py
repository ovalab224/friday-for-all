"""app.py - Standalone Desktop UI & Voice Assistant Server for F.R.I.D.A.Y.

Features:
- FastAPI backend serving futuristic glassmorphic UI (ui/index.html)
- WebSocket real-time channel for HUD telemetry, live audio state, and conversation feed
- Background VoicePipelineWorker running autonomous voice listening, STT, Needle, Context Rewriter, Conversational Brain, and TTS
- Instant desktop app launch via Windows Edge / Chrome --app mode
- Direct text command transmission and one-click quick actions
"""

import asyncio
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from setup_env import ensure_environment

ROOT_DIR = Path(__file__).parent.resolve()
UI_DIR = ROOT_DIR / "ui"

# Ensure models, dependencies, and environment variables are loaded
ensure_environment()

import needle
from ambient_buffer import AmbientBuffer
from context_rewriter import SmolLMContextRewriter
from conversation_engine import ConversationEngine
from memory_manager import get_memory_manager
from persona import PersonaManager
from contextlib import asynccontextmanager

from reminder_scheduler import ReminderScheduler
from skill_loader import discover_tools
from voice_input import AudioRecorder, STTEngine, listen_and_transcribe
from voice_output import TTSEngine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Capture live Uvicorn event loop and attach to VoicePipelineWorker."""
    running_loop = asyncio.get_running_loop()
    if worker:
        worker.loop = running_loop
        worker_thread = threading.Thread(target=worker.run_loop, daemon=True, name="VoiceWorkerThread")
        worker_thread.start()
    yield
    if worker:
        worker.stop()


app = FastAPI(title="FRIDAY Neural Assistant", lifespan=lifespan)

# Serve UI folder if exists
if UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

# Connected WebSocket clients
active_connections: List[WebSocket] = []
event_queue: queue.Queue = queue.Queue()


async def broadcast_event(data: dict):
    """Send JSON payload to all currently connected frontend clients."""
    payload = json.dumps(data)
    disconnected = []
    for ws in list(active_connections):
        try:
            await ws.send_text(payload)
        except Exception:
            disconnected.append(ws)
    for ws in disconnected:
        if ws in active_connections:
            active_connections.remove(ws)


class VoicePipelineWorker:
    """Runs the voice loop and command dispatcher in a dedicated daemon thread."""

    def __init__(self, loop: Optional[asyncio.AbstractEventLoop] = None):
        self.loop = loop
        self.running = True
        self.muted = False
        self.active_persona = "friday"
        self.tts_engine_type = "auto"
        self.is_busy = False

        # Initialize Friday AI Subsystems
        self.persona_mgr = PersonaManager()
        self.persona_mgr.active_persona = self.active_persona
        self.tts_engine = TTSEngine(preferred_engine=self.tts_engine_type)
        self.tools = discover_tools()
        from adaptive_hardware import init_adaptive_needle
        self.agent, embed_fn = init_adaptive_needle(self.tools)
        self.memory_mgr = get_memory_manager()
        self.memory_mgr.set_embed_fn(embed_fn)
        self.last_interaction_time = 0.0
        self.rewriter = SmolLMContextRewriter()
        self.ambient_buffer = AmbientBuffer()
        self.session_id = uuid.uuid4().hex[:12]
        self.conv_engine = ConversationEngine(session_id=self.session_id)
        from skills.shell_skill import set_conversation_engine
        set_conversation_engine(self.conv_engine)

        # Audio Hardware
        try:
            self.recorder = AudioRecorder()
            self.stt_engine = STTEngine()
            self.has_audio_hardware = True
        except Exception as e:
            print(f"  -> [Worker] Audio hardware notice: {e}. Running in text-first UI mode.")
            self.recorder = None
            self.stt_engine = None
            self.has_audio_hardware = False

        # Reminder Scheduler
        def on_reminder_due(mem):
            task_desc = mem.get("content", "Upcoming task")
            msg = f"Sir, reminder: {task_desc}" if self.active_persona == "jarvis" else f"Hey! Reminder: {task_desc}"
            self.post_event({"type": "state", "state": "SPEAKING", "detail": "Delivering reminder..."})
            self.post_event({"type": "transcript", "role": "assistant", "text": msg, "tool": "reminder_trigger"})
            self.tts_engine.speak(msg, persona=self.active_persona, emotion="cheerful")
            self.post_event({"type": "state", "state": "IDLE"})

        self.scheduler = ReminderScheduler(
            tts_engine=self.tts_engine,
            persona_mgr=self.persona_mgr,
            memory_mgr=self.memory_mgr,
            on_reminder_due=on_reminder_due,
        )
        self.scheduler.start()

        # Phase 9: Non-blocking Background Task Manager & Swarm
        from task_manager import get_task_manager, normalize_tools_dict
        self.task_manager = get_task_manager()
        self.task_manager.default_conv_engine = self.conv_engine
        self.task_manager.default_tools = normalize_tools_dict(self.tools)

        def on_task_event(event_data):
            self.post_event({
                "type": "task_update",
                "task": event_data.get("task"),
                "event": event_data.get("event"),
                "step": event_data.get("step"),
            })

        self.task_manager.subscribe(on_task_event)

        def on_task_completed(task):
            task_goal = task.goal
            res_summary = (task.result or task.error or "Finished").strip()
            if len(res_summary) > 80:
                short_summary = res_summary[:77] + "..."
            else:
                short_summary = res_summary

            if task.status == "COMPLETED":
                msg = (
                    f"Sir, the background task '{task_goal}' has completed successfully. {short_summary}"
                    if task.persona == "jarvis"
                    else f"Hey! The background task '{task_goal}' is done. {short_summary}"
                )
                emotion = "cheerful"
            elif task.status == "WAITING_APPROVAL":
                msg = (
                    f"Sir, the background task '{task_goal}' requires your approval: {short_summary}"
                    if task.persona == "jarvis"
                    else f"Hey, the background task '{task_goal}' needs your confirmation: {short_summary}"
                )
                emotion = "serious"
            else:
                msg = (
                    f"Sir, the background task '{task_goal}' finished with status {task.status}: {short_summary}"
                    if task.persona == "jarvis"
                    else f"Hey, the background task '{task_goal}' ended with status {task.status}: {short_summary}"
                )
                emotion = "apologetic"

            self.post_event({"type": "transcript", "role": "assistant", "text": msg, "tool": "agent_swarm"})
            # Proactive voice delivery
            self.post_event({"type": "state", "state": "SPEAKING", "detail": "Agent task notification..."})
            try:
                self.tts_engine.speak(msg, persona=task.persona, emotion=emotion)
            except Exception as e:
                print(f"  -> [Proactive Task TTS Warning] {e}")
            finally:
                self.post_event({"type": "state", "state": "IDLE"})

        self.task_manager.add_completion_callback(on_task_completed)

        # Thread-safe direct command queue
        self.command_queue: queue.Queue = queue.Queue()
        self.last_interaction_time: float = 0.0
        self.followup_chain_count: int = 0

    def post_event(self, data: dict):
        """Schedule an event broadcast onto the asyncio event loop."""
        if self.loop and not self.loop.is_closed() and self.loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(broadcast_event(data), self.loop)
            except Exception:
                pass

    def execute_command_safely(self, command: str, persona: Optional[str] = None, update_followup: bool = True):
        """Process a text or spoken command through Friday's multi-path brain."""
        self.is_busy = True
        try:
            # Extract persona and clean command if wake word is present
            detected_p, clean_cmd = self.persona_mgr.extract_persona_and_command(command)
            active_p = detected_p or persona or self.active_persona
            cmd_to_run = clean_cmd or command

            from main import execute_and_confirm

            self.post_event({"type": "state", "state": "THINKING", "detail": "Processing neural reasoning..."})

            # Intercept and capture spoken response to broadcast to UI immediately
            spoken_messages: List[str] = []
            original_speak = self.tts_engine.speak

            def capture_speak(text: str, persona: str = "friday", emotion: str = "calm", **kwargs):
                spoken_messages.append(text)
                self.post_event({"type": "transcript", "role": "assistant", "text": text})
                self.post_event({"type": "state", "state": "SPEAKING", "detail": "Vocal transmission..."})
                original_speak(text, persona=persona, emotion=emotion)

            self.tts_engine.speak = capture_speak
            try:
                execute_and_confirm(
                    agent=self.agent,
                    persona_mgr=self.persona_mgr,
                    tts_engine=self.tts_engine,
                    rewriter=self.rewriter,
                    command=cmd_to_run,
                    persona=active_p,
                    ambient_buffer=self.ambient_buffer,
                    conv_engine=self.conv_engine,
                )
            except Exception as err:
                err_msg = f"I encountered an error processing that: {err}"
                spoken_messages.append(err_msg)
                self.post_event({"type": "transcript", "role": "assistant", "text": err_msg})
                original_speak(err_msg, persona=active_p, emotion="apologetic")
            finally:
                self.tts_engine.speak = original_speak

            if not spoken_messages:
                fallback_ack = "Command completed."
                self.post_event({"type": "transcript", "role": "assistant", "text": fallback_ack})

            if update_followup:
                self.last_interaction_time = time.time()
            self.post_event({"type": "state", "state": "IDLE", "detail": "Listening for commands..."})
        finally:
            self.is_busy = False

    def run_loop(self):
        """Main background loop handling mic input, text commands, and telemetry."""
        # Initial greeting: strictly obey active hardware-steered TTS engine and active persona
        greeting_text = (
            "Hello sir. How may I be of service today?"
            if self.active_persona == "jarvis"
            else "Hello! How can I help you today?"
        )
        greeting_file = ROOT_DIR / "model" / "audio" / f"greeting_{self.active_persona}.wav"
        self.post_event({"type": "transcript", "role": "assistant", "text": greeting_text})
        if self.tts_engine.active_engine == "kokoro" and greeting_file.exists():
            self.post_event({"type": "state", "state": "SPEAKING", "detail": "Kokoro studio greeting..."})
            self.tts_engine.play_file(greeting_file)
        else:
            self.post_event({"type": "state", "state": "SPEAKING", "detail": f"{self.tts_engine.active_engine} neural voice greeting..."})
            self.tts_engine.speak(greeting_text, persona=self.active_persona, emotion="cheerful")

        self.post_event({"type": "state", "state": "IDLE"})

        last_telemetry_time = 0.0

        while self.running:
            # 1. Broadcast Telemetry every 3 seconds
            now = time.time()
            if now - last_telemetry_time >= 3.0:
                last_telemetry_time = now
                try:
                    cpu_pct = psutil.cpu_percent()
                    ram_pct = psutil.virtual_memory().percent
                    reminders = self.memory_mgr.get_active_reminders()
                    active_tts = self.tts_engine.active_engine.upper()
                    active_tasks = len(self.task_manager.list_tasks(status="RUNNING")) if hasattr(self, "task_manager") else 0
                    self.post_event({
                        "type": "telemetry",
                        "cpu": round(cpu_pct, 1),
                        "ram": round(ram_pct, 1),
                        "reminders": reminders[:5],
                        "active_tasks": active_tasks,
                        "tts": f"{active_tts} (LOW-LATENCY)" if active_tts == "PIPER" else f"{active_tts} (STUDIO)",
                    })
                except Exception:
                    pass

            # 2. Check for manual commands queued from UI
            try:
                queued_cmd = self.command_queue.get_nowait()
                if queued_cmd:
                    cmd_text = queued_cmd.get("text", "")
                    cmd_persona = queued_cmd.get("persona", self.active_persona)
                    self.execute_command_safely(cmd_text, persona=cmd_persona)
                    continue
            except queue.Empty:
                pass

            # 3. Mic Audio Listening (paused when assistant is busy speaking or executing)
            if not self.is_busy and not self.muted and self.has_audio_hardware and self.recorder and self.stt_engine:
                try:
                    self.post_event({"type": "state", "state": "LISTENING", "detail": "Acoustic sensor active..."})
                    text = listen_and_transcribe(self.stt_engine, self.recorder, tts_engine=self.tts_engine)
                    if text and text.strip():
                        print(f"> [Heard from Mic] '{text}'")
                        self.post_event({"type": "transcript", "role": "user", "text": text})

                        # Phase 5 & 8: Follow-up window (speech start within 10.0s of last interaction, max 3 turns)
                        speech_start = getattr(self.recorder, "last_speech_start_time", 0.0) or time.time()
                        time_since_last = speech_start - self.last_interaction_time
                        had_wake = self.persona_mgr.has_wake_word(text)

                        if had_wake:
                            self.followup_chain_count = 0
                            is_followup = False
                        else:
                            is_followup = (time_since_last <= 10.0) and (self.followup_chain_count < 3)

                        if not had_wake and not is_followup:
                            self.ambient_buffer.add(text)
                            self.post_event({"type": "state", "state": "IDLE"})
                            if time_since_last > 10.0:
                                self.followup_chain_count = 0
                            continue

                        if not had_wake and is_followup:
                            self.followup_chain_count += 1
                            print(f"  -> [Follow-Up Window] Active turn {self.followup_chain_count}/3 ({time_since_last:.1f}s <= 10.0s)")

                        if had_wake:
                            persona, clean_cmd = self.persona_mgr.extract_persona_and_command(text)
                        else:
                            persona = self.active_persona
                            clean_cmd = self.persona_mgr._clean_command_prefix(text)

                        if clean_cmd:
                            self.execute_command_safely(clean_cmd, persona=persona)
                    else:
                        self.post_event({"type": "state", "state": "IDLE"})
                        if time.time() - self.last_interaction_time > 10.0:
                            self.followup_chain_count = 0
                except Exception as e:
                    time.sleep(0.5)
            else:
                time.sleep(0.2)

    def stop(self):
        self.running = False
        if hasattr(self, "scheduler"):
            self.scheduler.stop()
        if hasattr(self, "task_manager"):
            self.task_manager.shutdown(wait=False)
        try:
            turns = self.memory_mgr.get_session_turns(self.session_id)
            if turns:
                summary_content = f"Desktop UI session completed with {len(turns)} turns recorded."
                self.memory_mgr.save_chat_turn(
                    session_id=self.session_id, role="system", content=summary_content, persona=self.active_persona
                )
        except Exception:
            pass


worker: Optional[VoicePipelineWorker] = None


@app.get("/", response_class=HTMLResponse)
async def get_index():
    index_path = UI_DIR / "index.html"
    if index_path.exists():
        return index_path.read_text(encoding="utf-8")
    return "<h1>F.R.I.D.A.Y. UI not found</h1>"


@app.post("/api/chat")
async def api_chat(payload: dict):
    """Direct REST endpoint to execute commands without waiting for WebSocket."""
    text = payload.get("text", "").strip()
    persona = payload.get("persona", "friday")
    if not text:
        return {"ok": False, "error": "Empty command"}
    if worker:
        worker.command_queue.put({"text": text, "persona": persona})
        return {"ok": True, "status": "queued"}
    return {"ok": False, "error": "Worker not initialized"}


@app.get("/api/tasks")
async def api_list_tasks():
    """Return all background swarm agent tasks."""
    from task_manager import get_task_manager
    mgr = get_task_manager()
    return {"ok": True, "tasks": [t.to_dict() for t in mgr.list_tasks()]}


@app.post("/api/tasks/cancel")
async def api_cancel_task(payload: dict):
    """Cancel an active background agent task by ID."""
    task_id = payload.get("task_id", "").strip()
    from task_manager import get_task_manager
    mgr = get_task_manager()
    success = mgr.cancel_task(task_id)
    return {"ok": success, "task_id": task_id}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_connections.append(websocket)

    # Initial state push
    await websocket.send_text(json.dumps({
        "type": "state",
        "state": "MUTED" if (worker and worker.muted) else "IDLE",
        "detail": "Connected to neural core."
    }))

    # Initial tasks push
    if worker and hasattr(worker, "task_manager"):
        tasks_data = [t.to_dict() for t in worker.task_manager.list_tasks()]
        await websocket.send_text(json.dumps({"type": "task_list", "tasks": tasks_data}))

    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)
            action = msg.get("action")

            if action == "text_command" and worker:
                cmd_text = msg.get("text", "").strip()
                cmd_persona = msg.get("persona", worker.active_persona)
                if cmd_text:
                    worker.command_queue.put({"text": cmd_text, "persona": cmd_persona})
            elif action == "set_persona" and worker:
                worker.active_persona = msg.get("persona", "friday")
                worker.persona_mgr.active_persona = worker.active_persona
            elif action == "toggle_mic" and worker:
                worker.muted = bool(msg.get("muted", False))
            elif action == "cancel_task" and worker and hasattr(worker, "task_manager"):
                task_id = msg.get("task_id", "").strip()
                if task_id:
                    worker.task_manager.cancel_task(task_id)
            elif action == "get_tasks" and worker and hasattr(worker, "task_manager"):
                tasks_data = [t.to_dict() for t in worker.task_manager.list_tasks()]
                await websocket.send_text(json.dumps({"type": "task_list", "tasks": tasks_data}))
    except WebSocketDisconnect:
        if websocket in active_connections:
            active_connections.remove(websocket)
    except Exception:
        if websocket in active_connections:
            active_connections.remove(websocket)


def launch_desktop_window(url: str):
    """Launch Microsoft Edge or Chrome in frameless standalone app mode."""
    time.sleep(1.2)  # Wait briefly for uvicorn to bind port

    # 1. Try Microsoft Edge in standalone app window mode
    edge_paths = [
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        shutil.which("msedge") or "",
    ]
    for edge in edge_paths:
        if edge and os.path.exists(edge):
            try:
                subprocess.Popen([edge, f"--app={url}", "--window-size=1280,820"])
                return
            except Exception:
                pass

    # 2. Try Google Chrome app mode
    chrome_paths = [
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
        shutil.which("chrome") or "",
    ]
    for chrome in chrome_paths:
        if chrome and os.path.exists(chrome):
            try:
                subprocess.Popen([chrome, f"--app={url}", "--window-size=1280,820"])
                return
            except Exception:
                pass

    # 3. Fallback to default system browser
    webbrowser.open(url)


def main():
    global worker
    import uvicorn

    port = 8000
    host = "127.0.0.1"
    url = f"http://{host}:{port}"

    # Initialize background voice worker (worker thread starts inside lifespan once uvicorn loop is live)
    worker = VoicePipelineWorker(loop=None)

    # Launch desktop application window in separate thread
    if "--no-browser" not in sys.argv:
        launcher_thread = threading.Thread(target=launch_desktop_window, args=(url,), daemon=True)
        launcher_thread.start()

    print("\n" + "=" * 60)
    print(f"  F.R.I.D.A.Y. Neural Assistant Desktop App")
    print(f"  URL: {url}")
    print("=" * 60 + "\n")

    # Run uvicorn server
    config = uvicorn.Config(app=app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    try:
        server.run()
    finally:
        worker.stop()


if __name__ == "__main__":
    main()
