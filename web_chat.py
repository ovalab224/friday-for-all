"""web_chat.py - Lightweight pure-stdlib localhost Chat & Voice Web Interface for F.R.I.D.A.Y. / J.A.R.V.I.S.

Provides:
- Clean llama.cpp-style dark browser chat UI (zero external web dependencies)
- Live Chat Mode and Voice Mode toggling synchronized with main.py's full pipeline
- Safe serialized execution across web chat requests and background voice turns
"""

from __future__ import annotations

from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import threading
import time
import urllib.parse
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

MAX_BODY_BYTES = 65536
_VALID_MODES = ("chat", "voice")
_VALID_PERSONAS = ("jarvis", "friday")


class WebChatController:
    """Thread-safe state bridge between main.py (voice/tools/LLM) and ThreadingHTTPServer."""

    def __init__(
        self,
        *,
        execute_fn: Callable[[str, str], None],
        initial_mode: str = "chat",
        initial_persona: str = "jarvis",
        speak_replies: Optional[bool] = None,
        has_mic: bool = True,
        on_mode_change: Optional[Callable[[str], None]] = None,
        on_persona_change: Optional[Callable[[str], None]] = None,
        status_provider: Optional[Callable[[], Dict[str, Any]]] = None,
        tts_engine: Optional[Any] = None,
        max_events: int = 300,
    ) -> None:
        self._execute_fn = execute_fn
        self._on_mode_change = on_mode_change
        self._on_persona_change = on_persona_change
        self._status_provider = status_provider
        self._tts_engine = tts_engine
        try:
            sig = inspect.signature(execute_fn)
            self._exec_accepts_cancel = (
                "cancel_event" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
        except Exception:
            self._exec_accepts_cancel = False

        self.mode = initial_mode if initial_mode in _VALID_MODES else "chat"
        self.persona = initial_persona if initial_persona in _VALID_PERSONAS else "jarvis"
        self.speak_replies = (self.mode == "voice") if speak_replies is None else bool(speak_replies)
        self.has_mic = bool(has_mic)
        self.mic_state = "listening" if (self.mode == "voice" and self.has_mic) else "paused"
        self.shutdown_requested = False

        self.voice_stop_event = threading.Event()
        self.voice_wake_event = threading.Event()
        if self.mode == "voice":
            self.voice_wake_event.set()
        else:
            self.voice_stop_event.set()

        self.exec_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._active_turn_lock = threading.Lock()
        self._active_request_id: Optional[str] = None
        self._active_cancel_event: Optional[threading.Event] = None
        self._events: deque[Dict[str, Any]] = deque(maxlen=max_events)
        self._seq = 0
        self._current_source = "chat"

    def attach_tts(self, tts_engine: Any) -> None:
        """Attach active TTS engine so POST /api/stop can halt speech immediately."""
        with self._active_turn_lock:
            self._tts_engine = tts_engine

    def is_active_cancelled(self) -> bool:
        """Return True only when the currently active chat turn has been cancelled."""
        with self._active_turn_lock:
            return bool(self._active_cancel_event is not None and self._active_cancel_event.is_set())

    def stop_active_turn(self) -> Dict[str, Any]:
        """Set active turn cancellation flag and stop TTS playback without waiting for exec_lock."""
        with self._active_turn_lock:
            ev = self._active_cancel_event
            req_id = self._active_request_id
            tts = self._tts_engine
        if ev is not None:
            ev.set()
        if tts is not None:
            stop_fn = getattr(tts, "stop", None)
            if callable(stop_fn):
                try:
                    stop_fn()
                except Exception:
                    pass
        return {"ok": True, "stopped": True, "request_id": req_id, "had_active": ev is not None}

    def set_mic_state(self, state: str) -> None:
        with self._state_lock:
            self.mic_state = state

    def is_voice_mode(self) -> bool:
        with self._state_lock:
            return self.mode == "voice"

    def should_speak_tts(self) -> bool:
        with self._state_lock:
            return self.speak_replies

    def record_event(
        self,
        role: str,
        text: str,
        *,
        persona: Optional[str] = None,
        emotion: str = "calm",
        source: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean = (text or "").strip()
        with self._state_lock:
            self._seq += 1
            ev = {
                "seq": self._seq,
                "role": role,
                "text": clean,
                "persona": (persona or self.persona).lower(),
                "emotion": emotion,
                "source": source or self._current_source,
                "ts": datetime.now().strftime("%H:%M:%S"),
            }
            self._events.append(ev)
            return ev

    def get_events_since(self, since_seq: int = 0) -> Tuple[List[Dict[str, Any]], int]:
        with self._state_lock:
            events = [ev for ev in self._events if ev["seq"] > since_seq]
            return events, self._seq

    def clear_events(self) -> None:
        with self._state_lock:
            self._events.clear()

    def get_status(self) -> Dict[str, Any]:
        with self._state_lock:
            base: Dict[str, Any] = {
                "mode": self.mode,
                "persona": self.persona,
                "speak_replies": self.speak_replies,
                "has_mic": self.has_mic,
                "mic_state": self.mic_state,
                "latest_seq": self._seq,
            }
        if self._status_provider:
            try:
                extra = self._status_provider() or {}
                base.update(extra)
            except Exception:
                pass
        return base

    def update_settings(
        self,
        *,
        mode: Optional[str] = None,
        persona: Optional[str] = None,
        speak_replies: Optional[bool] = None,
    ) -> Dict[str, Any]:
        mode_cb_val = None
        persona_cb_val = None
        with self._state_lock:
            if mode is not None:
                m = mode.strip().lower()
                if m not in _VALID_MODES:
                    raise ValueError(f"Unsupported mode {mode!r}; expected chat or voice")
                if m == "voice" and not self.has_mic:
                    raise ValueError("Microphone hardware unavailable on this device")
                if m != self.mode:
                    self.mode = m
                    mode_cb_val = m
                    if m == "voice":
                        self.voice_stop_event.clear()
                        self.voice_wake_event.set()
                        self.mic_state = "listening"
                        if speak_replies is None:
                            self.speak_replies = True
                    else:
                        self.voice_wake_event.clear()
                        self.voice_stop_event.set()
                        self.mic_state = "paused"
            if persona is not None:
                p = persona.strip().lower()
                if p not in _VALID_PERSONAS:
                    raise ValueError(f"Unsupported persona {persona!r}; expected jarvis or friday")
                if p != self.persona:
                    self.persona = p
                    persona_cb_val = p
            if speak_replies is not None:
                self.speak_replies = bool(speak_replies)

        if mode_cb_val and self._on_mode_change:
            self._on_mode_change(mode_cb_val)
        if persona_cb_val and self._on_persona_change:
            self._on_persona_change(persona_cb_val)
        return self.get_status()

    def submit_chat(self, message: str) -> Dict[str, Any]:
        clean = (message or "").strip()
        if not clean:
            raise ValueError("Message cannot be empty")
        try:
            from window_focus_tracker import get_window_focus_tracker
            get_window_focus_tracker().snapshot_foreground()
        except Exception:
            pass
        with self._state_lock:
            start_seq = self._seq
            active_persona = self.persona

        req_id = uuid.uuid4().hex[:10]
        cancel_ev = threading.Event()
        with self._active_turn_lock:
            self._active_request_id = req_id
            self._active_cancel_event = cancel_ev

        self.record_event("user", clean, persona=active_persona, source="chat")

        t0 = time.perf_counter()
        try:
            with self.exec_lock:
                prev_source = self._current_source
                self._current_source = "chat"
                try:
                    if self._exec_accepts_cancel:
                        self._execute_fn(clean, active_persona, cancel_event=cancel_ev)
                    else:
                        self._execute_fn(clean, active_persona)
                finally:
                    self._current_source = prev_source
        finally:
            with self._active_turn_lock:
                if self._active_request_id == req_id:
                    self._active_request_id = None
                    self._active_cancel_event = None
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        new_events, latest_seq = self.get_events_since(start_seq)
        return {
            "ok": True,
            "events": new_events,
            "latest_seq": latest_seq,
            "latency_ms": latency_ms,
            "cancelled": bool(cancel_ev.is_set()),
            "status": self.get_status(),
        }

    def run_voice_turn(self, spoken_text: str, persona: str, run_fn: Callable[[], None]) -> None:
        with self.exec_lock:
            prev_source = self._current_source
            self._current_source = "voice"
            try:
                self.record_event("user", spoken_text, persona=persona, source="voice")
                run_fn()
            finally:
                self._current_source = prev_source


class CaptureTTSEngine:
    """TTS proxy capturing all assistant/proactive speech into the web feed and gating speaker playback."""

    def __init__(self, real_tts: Any, controller: WebChatController) -> None:
        self._real = real_tts
        self._controller = controller

    @property
    def is_speaking(self) -> bool:
        return bool(getattr(self._real, "is_speaking", False))

    @property
    def last_spoken_end(self) -> float:
        return float(getattr(self._real, "last_spoken_end", 0.0))

    @property
    def active_engine(self) -> str:
        return str(getattr(self._real, "active_engine", "piper"))

    @property
    def lock(self) -> Any:
        return getattr(self._real, "lock", threading.Lock())

    def speak(self, text: str, persona: str = "jarvis", emotion: str = "calm", **kwargs: Any) -> None:
        if not text or not text.strip():
            return
        if self._controller.is_active_cancelled():
            return
        self._controller.record_event("assistant", text, persona=persona, emotion=emotion)
        if self._controller.should_speak_tts():
            prev_state = self._controller.mic_state
            self._controller.set_mic_state("speaking")
            try:
                self._real.speak(text, persona=persona, emotion=emotion, **kwargs)
            finally:
                restore = "listening" if (self._controller.is_voice_mode() and self._controller.has_mic) else prev_state
                if restore == "speaking":
                    restore = "paused"
                self._controller.set_mic_state(restore)
        else:
            print(f"[{persona.capitalize()} ({emotion.capitalize()})] \"{text}\"", flush=True)
            try:
                self._real.last_spoken_end = time.time()
            except Exception:
                pass

    def stop(self) -> bool:
        fn = getattr(self._real, "stop", None)
        if callable(fn):
            return bool(fn())
        return False

    def cleanup(self) -> None:
        fn = getattr(self._real, "cleanup", None)
        if callable(fn):
            fn()


_HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F.R.I.D.A.Y. / J.A.R.V.I.S.</title>
<style>
  :root {
    --bg: #0d0d0f;
    --surface: #18181b;
    --surface-2: #232329;
    --border: #2b2b33;
    --border-strong: #3c3c47;
    --ink: #ececf1;
    --ink-muted: #8e8ea0;
    --ok: #10b981;
    --warn: #f59e0b;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  *:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; }
  @media (prefers-reduced-motion: reduce) {
    * { transition: none !important; animation: none !important; }
  }
  html, body {
    margin: 0;
    height: 100%;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14.5px;
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
  }
  .shell {
    display: flex;
    height: 100vh;
    width: 100%;
    overflow: hidden;
  }
  nav.rail {
    width: 52px;
    flex-shrink: 0;
    border-right: 1px solid var(--border);
    background: var(--bg);
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 12px 0;
    gap: 10px;
  }
  .rail-btn {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--ink-muted);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    padding: 0;
  }
  .rail-btn:hover {
    background: var(--surface);
    color: var(--ink);
    border-color: var(--border);
  }
  .rail-btn.active {
    background: var(--surface-2);
    color: var(--ink);
    border-color: var(--border);
  }
  .rail-logo {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: var(--ink);
    margin-bottom: 6px;
  }
  .main-col {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    height: 100%;
  }
  header.topbar {
    height: 46px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 18px;
    gap: 10px;
  }
  .top-tab {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 12px;
    border-radius: 9px;
    background: var(--surface);
    border: 1px solid var(--border);
    font-size: 12.5px;
    color: var(--ink);
  }
  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--warn);
    flex-shrink: 0;
  }
  .dot.ok { background: var(--ok); }
  .top-controls {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .seg {
    display: inline-flex;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 2px;
  }
  .seg button {
    border: none;
    background: transparent;
    color: var(--ink-muted);
    padding: 4px 10px;
    border-radius: 7px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
  }
  .seg button.active {
    background: var(--surface-2);
    color: var(--ink);
  }
  .seg button:disabled { opacity: 0.4; cursor: not-allowed; }
  .quiet-pill {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink-muted);
    padding: 5px 10px;
    border-radius: 9px;
    font-family: var(--mono);
    font-size: 11.5px;
    cursor: pointer;
  }
  .quiet-pill.on { color: var(--ok); border-color: rgba(16, 185, 129, 0.45); }
  main#feed {
    flex: 1;
    width: 100%;
    max-width: 760px;
    margin: 0 auto;
    overflow-y: auto;
    padding: 24px 18px 14px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }
  .hero {
    margin: auto 0 12px;
    text-align: center;
    padding: 18px 0;
  }
  .hero h1 {
    margin: 0 0 6px;
    font-size: 26px;
    font-weight: 600;
    letter-spacing: -0.02em;
  }
  .hero p {
    margin: 0;
    color: var(--ink-muted);
    font-size: 13.5px;
  }
  .msg-row {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .msg-row.user { align-items: flex-end; }
  .msg-row.assistant, .msg-row.system { align-items: flex-start; }
  .msg-bubble {
    white-space: pre-wrap;
    word-break: break-word;
  }
  .msg-row.user .msg-bubble {
    max-width: 82%;
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--ink);
    padding: 10px 16px;
    border-radius: 18px;
  }
  .msg-row.assistant .msg-bubble {
    max-width: 100%;
    background: transparent;
    color: var(--ink);
    padding: 2px 0;
  }
  .msg-row.system .msg-bubble {
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--ink-muted);
    font-family: var(--mono);
    font-size: 12px;
    padding: 8px 12px;
    border-radius: 10px;
  }
  .msg-foot {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink-muted);
  }
  .meta-badge {
    padding: 2px 7px;
    border-radius: 6px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--ink-muted);
  }
  .copy-btn {
    border: none;
    background: transparent;
    color: var(--ink-muted);
    font-family: var(--mono);
    font-size: 11px;
    cursor: pointer;
    padding: 1px 4px;
  }
  .copy-btn:hover { color: var(--ink); }
  footer.dock {
    width: 100%;
    max-width: 760px;
    margin: 0 auto;
    padding: 6px 18px 20px;
    position: relative;
  }
  .pending-note {
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--warn);
    margin: 0 0 6px 12px;
    display: none;
  }
  .pending-note.visible { display: block; }
  .composer {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 22px;
    padding: 12px 14px 10px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  textarea {
    width: 100%;
    resize: none;
    min-height: 28px;
    max-height: 160px;
    border: none;
    background: transparent;
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14.5px;
    line-height: 1.45;
    padding: 0 4px;
  }
  textarea::placeholder { color: var(--ink-muted); }
  textarea:focus { outline: none; }
  .comp-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .plus-btn {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--ink);
    font-size: 17px;
    line-height: 1;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0;
  }
  .comp-right {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .model-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--ink-muted);
  }
  .send-circle {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    border: none;
    background: var(--ink);
    color: var(--bg);
    font-size: 15px;
    font-weight: 700;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0;
  }
  .send-circle:disabled { opacity: 0.35; cursor: not-allowed; }
  .send-circle.stopping { background: #ef4444; color: #ffffff; }
  .stop-square { width: 10px; height: 10px; border-radius: 2px; background: currentColor; display: inline-block; }
  #sendBtn [hidden] { display: none !important; }
  .popover {
    position: absolute;
    left: 24px;
    bottom: 72px;
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 12px;
    padding: 6px;
    display: none;
    flex-direction: column;
    gap: 2px;
    min-width: 210px;
    z-index: 20;
  }
  .popover.open { display: flex; }
  .pop-item {
    border: none;
    background: transparent;
    color: var(--ink);
    text-align: left;
    padding: 7px 10px;
    border-radius: 8px;
    font-family: var(--mono);
    font-size: 12px;
    cursor: pointer;
  }
  .pop-item:hover { background: var(--surface-2); }
  aside.drawer {
    width: 290px;
    flex-shrink: 0;
    border-left: 1px solid var(--border);
    background: var(--surface);
    padding: 16px;
    display: none;
    flex-direction: column;
    gap: 14px;
    overflow-y: auto;
  }
  aside.drawer.open { display: flex; }
  .drawer h2 {
    margin: 0 0 6px;
    font-size: 11px;
    font-family: var(--mono);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-muted);
  }
  .kv {
    display: flex;
    justify-content: space-between;
    font-size: 12.5px;
    padding: 4px 0;
    border-bottom: 1px solid var(--border);
  }
  .kv span:last-child { font-family: var(--mono); color: var(--ink-muted); }
  @media (max-width: 720px) {
    aside.drawer.open { position: fixed; right: 0; top: 0; bottom: 0; z-index: 30; }
  }
</style>
</head>
<body>
<div class="shell">
  <nav class="rail" aria-label="Workspace navigation">
    <div class="rail-logo" title="F.R.I.D.A.Y. / J.A.R.V.I.S.">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M13 2L4 14h6l-1 8 9-12h-6z"/></svg>
    </div>
    <button type="button" class="rail-btn" id="clearViewBtn" title="New / clear view" aria-label="New chat view">
      <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>
    </button>
    <button type="button" class="rail-btn" id="drawerBtn" title="Toggle session inspector" aria-label="Toggle session inspector">
      <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.01a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.01a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.01a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"/></svg>
    </button>
  </nav>

  <div class="main-col">
    <header class="topbar">
      <div class="top-tab">
        <span id="httpDot" class="dot" aria-hidden="true"></span>
        <span id="topTitle">Friday Local Chat</span>
      </div>
      <div class="top-controls">
        <div class="seg" role="group" aria-label="Persona">
          <button type="button" id="pJarvis">Jarvis</button>
          <button type="button" id="pFriday">Friday</button>
        </div>
        <div class="seg" role="group" aria-label="Interaction mode">
          <button type="button" id="mChat">Chat</button>
          <button type="button" id="mVoice">Voice</button>
        </div>
        <button type="button" class="quiet-pill" id="speakToggle">Speak: OFF</button>
      </div>
    </header>

    <main id="feed" aria-label="Conversation" aria-live="polite">
      <section class="hero" id="heroCard">
        <h1>Hello there</h1>
        <p>Connected to tools, SQLite memory, cloud LLM, and local llama-server HTTP.</p>
      </section>
    </main>

    <footer class="dock">
      <div class="pending-note" id="pendingNote">Waiting for confirmation or reply (type yes / no / value)...</div>
      <div class="popover" id="quickMenu" role="menu">
        <button type="button" class="pop-item" data-send="System health">System health</button>
        <button type="button" class="pop-item" data-send="List my reminders">List reminders</button>
        <button type="button" class="pop-item" data-send="What is my name?">What is my name?</button>
        <button type="button" class="pop-item" data-send="Open Notepad">Open Notepad</button>
        <button type="button" class="pop-item" data-send="Set brightness to 50%">Set brightness to 50%</button>
        <button type="button" class="pop-item" data-send="Show my chat history">Show chat history</button>
      </div>
      <div class="composer">
        <textarea id="chatInput" rows="1" placeholder="Type a message..."></textarea>
        <div class="comp-bar">
          <button type="button" class="plus-btn" id="plusBtn" aria-label="Quick actions" title="Quick actions">+</button>
          <div class="comp-right">
            <span class="model-chip" id="subStatus">connecting...</span>
            <button type="button" class="send-circle" id="sendBtn" aria-label="Send" title="Send"><span id="sendIcon">&#8593;</span><span id="stopIcon" class="stop-square" hidden></span></button>
          </div>
        </div>
      </div>
    </footer>
  </div>

  <aside class="drawer" id="inspectorDrawer" aria-label="Session inspector">
    <div>
      <h2>Session State</h2>
      <div class="kv"><span>Persona</span><span id="dPersona">-</span></div>
      <div class="kv"><span>Mode</span><span id="dMode">-</span></div>
      <div class="kv"><span>Mic</span><span id="dMic">-</span></div>
      <div class="kv"><span>Backend</span><span id="dBackend">-</span></div>
      <div class="kv"><span>Local Model</span><span id="dModel">-</span></div>
      <div class="kv"><span>llama-server</span><span id="dHttp">-</span></div>
    </div>
  </aside>
</div>

<script>
(() => {
  const feed = document.getElementById("feed");
  const heroCard = document.getElementById("heroCard");
  const input = document.getElementById("chatInput");
  const sendBtn = document.getElementById("sendBtn");
  const httpDot = document.getElementById("httpDot");
  const subStatus = document.getElementById("subStatus");
  const pJarvis = document.getElementById("pJarvis");
  const pFriday = document.getElementById("pFriday");
  const mChat = document.getElementById("mChat");
  const mVoice = document.getElementById("mVoice");
  const speakToggle = document.getElementById("speakToggle");
  const pendingNote = document.getElementById("pendingNote");
  const plusBtn = document.getElementById("plusBtn");
  const quickMenu = document.getElementById("quickMenu");
  const drawerBtn = document.getElementById("drawerBtn");
  const inspectorDrawer = document.getElementById("inspectorDrawer");

  const dPersona = document.getElementById("dPersona");
  const dMode = document.getElementById("dMode");
  const dMic = document.getElementById("dMic");
  const dBackend = document.getElementById("dBackend");
  const dModel = document.getElementById("dModel");
  const dHttp = document.getElementById("dHttp");
  const sendIcon = document.getElementById("sendIcon");
  const stopIcon = document.getElementById("stopIcon");

  let lastSeq = 0;
  let busy = false;
  let activeAbort = null;
  let stopRequested = false;
  let currentSpeak = false;
  const renderedSeqs = new Set();

  function appendEvent(ev, latencyMs) {
    if (!ev || !ev.seq || renderedSeqs.has(ev.seq)) return;
    renderedSeqs.add(ev.seq);
    if (ev.seq > lastSeq) lastSeq = ev.seq;
    if (heroCard) heroCard.style.display = "none";

    const row = document.createElement("div");
    row.className = "msg-row " + (ev.role || "assistant");

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = ev.text || "";
    row.appendChild(bubble);

    if (ev.role === "assistant") {
      const foot = document.createElement("div");
      foot.className = "msg-foot";
      const badge = document.createElement("span");
      badge.className = "meta-badge";
      const who = ev.persona === "friday" ? "Friday" : "Jarvis";
      const parts = [who, ev.source || "chat"];
      if (typeof latencyMs === "number") parts.push((latencyMs / 1000).toFixed(2) + "s");
      badge.textContent = parts.join(" · ");

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "copy-btn";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", () => {
        if (navigator.clipboard) navigator.clipboard.writeText(ev.text || "").catch(() => {});
        copyBtn.textContent = "Copied";
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1200);
      });

      foot.appendChild(badge);
      foot.appendChild(copyBtn);
      row.appendChild(foot);
    }

    feed.appendChild(row);
    feed.scrollTop = feed.scrollHeight;
  }

  function applyStatus(st) {
    if (!st) return;
    pJarvis.classList.toggle("active", st.persona === "jarvis");
    pFriday.classList.toggle("active", st.persona === "friday");
    mChat.classList.toggle("active", st.mode === "chat");
    mVoice.classList.toggle("active", st.mode === "voice");
    mVoice.disabled = !st.has_mic;

    currentSpeak = Boolean(st.speak_replies);
    speakToggle.textContent = "Speak: " + (currentSpeak ? "ON" : "OFF");
    speakToggle.classList.toggle("on", currentSpeak);

    const alive = Boolean(st.local_http_alive);
    httpDot.classList.toggle("ok", alive);
    const model = st.backend_model || "smollm2-135m";
    subStatus.textContent = model + (st.mode === "voice" && st.has_mic ? " · " + st.mic_state : "");

    dPersona.textContent = st.persona || "-";
    dMode.textContent = st.mode || "-";
    dMic.textContent = st.has_mic ? (st.mic_state || "-") : "none";
    dBackend.textContent = st.backend || "auto";
    dModel.textContent = model;
    dHttp.textContent = st.backend_url ? (alive ? "ready" : "offline") : "cli/cloud";

    pendingNote.classList.toggle("visible", Boolean(st.active_interaction));
  }

  function resizeBox() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 160) + "px";
  }

  async function pollEvents() {
    try {
      const res = await fetch("/api/events?since=" + lastSeq);
      if (!res.ok) return;
      const data = await res.json();
      (data.events || []).forEach((ev) => appendEvent(ev));
      if (data.status) applyStatus(data.status);
    } catch (_e) {}
  }

  async function updateMode(payload) {
    try {
      const res = await fetch("/api/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (data.status) applyStatus(data.status);
      if (!res.ok && data.error) {
        appendEvent({ seq: ++lastSeq, role: "system", text: "Mode switch note: " + data.error });
      }
    } catch (err) {
      appendEvent({ seq: ++lastSeq, role: "system", text: "Mode error: " + String(err) });
    }
  }

  function setBusyState(isBusy) {
    busy = Boolean(isBusy);
    sendBtn.disabled = false;
    sendIcon.hidden = busy;
    stopIcon.hidden = !busy;
    sendBtn.classList.toggle("stopping", busy);
    sendBtn.title = busy ? "Stop (Esc)" : "Send";
    sendBtn.setAttribute("aria-label", busy ? "Stop" : "Send");
  }

  async function stopActiveRequest() {
    if (!busy || stopRequested) return;
    stopRequested = true;
    if (activeAbort) {
      try { activeAbort.abort(); } catch (_) {}
    }
    try {
      await fetch("/api/stop", { method: "POST" });
    } catch (_) {}
    appendEvent({ seq: ++lastSeq, role: "system", text: "Response stopped." });
    setBusyState(false);
    input.focus();
  }

  async function sendText(rawText) {
    const clean = (rawText || "").trim();
    if (!clean || busy) return;
    quickMenu.classList.remove("open");
    stopRequested = false;
    activeAbort = new AbortController();
    setBusyState(true);
    input.value = "";
    resizeBox();
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: clean }),
        signal: activeAbort.signal,
      });
      const data = await res.json();
      if (!res.ok) {
        appendEvent({ seq: ++lastSeq, role: "system", text: "Error: " + (data.error || res.statusText) });
      } else {
        (data.events || []).forEach((ev) => appendEvent(ev, data.latency_ms));
        if (data.status) applyStatus(data.status);
        if (data.cancelled && !stopRequested) {
          appendEvent({ seq: ++lastSeq, role: "system", text: "Response stopped." });
        }
      }
    } catch (err) {
      if (!(err && err.name === "AbortError")) {
        appendEvent({ seq: ++lastSeq, role: "system", text: "Request error: " + String(err) });
      }
    } finally {
      activeAbort = null;
      setBusyState(false);
      input.focus();
    }
  }

  pJarvis.addEventListener("click", () => updateMode({ persona: "jarvis" }));
  pFriday.addEventListener("click", () => updateMode({ persona: "friday" }));
  mChat.addEventListener("click", () => updateMode({ mode: "chat" }));
  mVoice.addEventListener("click", () => updateMode({ mode: "voice" }));
  speakToggle.addEventListener("click", () => updateMode({ speak_replies: !currentSpeak }));

  plusBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    quickMenu.classList.toggle("open");
  });
  document.addEventListener("click", () => quickMenu.classList.remove("open"));
  quickMenu.querySelectorAll("[data-send]").forEach((btn) => {
    btn.addEventListener("click", () => sendText(btn.getAttribute("data-send")));
  });

  drawerBtn.addEventListener("click", () => {
    const open = inspectorDrawer.classList.toggle("open");
    drawerBtn.classList.toggle("active", open);
  });

  document.getElementById("clearViewBtn").addEventListener("click", () => {
    feed.querySelectorAll(".msg-row").forEach((n) => n.remove());
    if (heroCard) heroCard.style.display = "block";
  });

  sendBtn.addEventListener("click", () => {
    if (busy) {
      stopActiveRequest();
    } else {
      sendText(input.value);
    }
  });
  input.addEventListener("input", resizeBox);
  input.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      if (!busy) sendText(input.value);
    } else if (ev.key === "Escape" && busy) {
      ev.preventDefault();
      stopActiveRequest();
    }
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && busy) {
      ev.preventDefault();
      stopActiveRequest();
    }
  });

  pollEvents();
  setInterval(pollEvents, 700);
})();
</script>
</body>
</html>
"""


class FridayWebServer(ThreadingHTTPServer):
    """Thread-safe localhost HTTP server backed by WebChatController."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], controller: WebChatController) -> None:
        self.controller = controller
        super().__init__(server_address, _FridayWebHandler)


class _FridayWebHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving static UI HTML and JSON chat/mode/events endpoints."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", encoded)

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(400, {"error": "Missing Content-Length header"})
            return None
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header"})
            return None
        if length < 0:
            self._send_json(400, {"error": "Negative Content-Length header"})
            return None
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": f"Request body exceeds {MAX_BODY_BYTES} bytes"})
            return None
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
            return None
        if not isinstance(parsed, dict):
            self._send_json(400, {"error": "JSON body must be an object"})
            return None
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        server = self.server
        assert isinstance(server, FridayWebServer)

        if path in ("/", "/index.html"):
            self._send_bytes(200, "text/html; charset=utf-8", _HTML_PAGE.encode("utf-8"))
            return
        if path == "/api/status":
            self._send_json(200, server.controller.get_status())
            return
        if path == "/api/events":
            qs = urllib.parse.parse_qs(parsed.query)
            since = 0
            try:
                since = max(0, int(qs.get("since", ["0"])[0]))
            except (ValueError, IndexError):
                since = 0
            events, latest_seq = server.controller.get_events_since(since)
            self._send_json(200, {
                "events": events,
                "latest_seq": latest_seq,
                "status": server.controller.get_status(),
            })
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        server = self.server
        assert isinstance(server, FridayWebServer)

        if path == "/api/chat":
            body = self._read_json_body()
            if body is None:
                return
            msg = body.get("message")
            if not isinstance(msg, str) or not msg.strip():
                self._send_json(400, {"error": "'message' must be a non-empty string"})
                return
            try:
                res = server.controller.submit_chat(msg)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if path == "/api/stop":
            try:
                res = server.controller.stop_active_turn()
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if path == "/api/mode":
            body = self._read_json_body()
            if body is None:
                return
            try:
                status = server.controller.update_settings(
                    mode=body.get("mode") if "mode" in body else None,
                    persona=body.get("persona") if "persona" in body else None,
                    speak_replies=body.get("speak_replies") if "speak_replies" in body else None,
                )
                self._send_json(200, {"ok": True, "status": status})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        self._send_json(404, {"error": "Not found"})
