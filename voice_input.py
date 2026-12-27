"""voice_input.py - Phase 2 Voice In (Speech-to-Text) module for Jarvas / Friday.

Integrates faster-whisper for local speech-to-text and sounddevice for
microphone capture.
"""

import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import psutil

# Lazy imports so the module can be loaded or inspected even if audio drivers/packages are warming up
try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None

DEFAULT_SAMPLE_RATE = 16000  # 16kHz audio required by Whisper
DEFAULT_MODEL_SIZE = "auto"  # Dynamically adapts to host CPU cores, RAM, and GPU


def detect_optimal_whisper_model() -> Tuple[str, str, str, str]:
    """Detect the optimal Whisper model size, device, and compute_type based on hardware headroom.

    Returns:
        (model_size, device, compute_type, rationale)
    """
    # 1. Check for NVIDIA GPU with CUDA acceleration
    has_cuda = False
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            has_cuda = True
    except Exception:
        pass

    if has_cuda:
        return (
            "small.en",
            "cuda",
            "float16",
            "NVIDIA CUDA acceleration detected -> High-accuracy small.en (FP16)",
        )

    # 2. Check CPU cores and RAM
    cpu_cores = os.cpu_count() or 1
    vm = psutil.virtual_memory()
    available_gb = vm.available / (1024**3)

    if cpu_cores >= 8 and available_gb >= 6.0:
        return (
            "small.en",
            "cpu",
            "int8",
            f"High-performance CPU ({cpu_cores} cores, {available_gb:.1f}GB free RAM) -> High-accuracy small.en (INT8)",
        )
    elif cpu_cores >= 2 and available_gb >= 0.80:
        cpu_desc = "Capable quad-core CPU" if cpu_cores >= 4 else "Capable CPU"
        return (
            "base.en",
            "cpu",
            "int8",
            f"{cpu_desc} ({cpu_cores} cores, {available_gb:.1f}GB free RAM) -> Balanced base.en (INT8)",
        )
    else:
        return (
            "tiny.en",
            "cpu",
            "int8",
            f"Constrained local CPU ({cpu_cores} cores, {available_gb:.1f}GB free RAM) -> Low-latency tiny.en (INT8)",
        )


class STTEngine:
    """Local Speech-to-Text engine powered by faster-whisper."""

    def __init__(
        self,
        model_size: str = DEFAULT_MODEL_SIZE,
        device: str = "cpu",
        compute_type: str = "int8",
        download_root: Optional[str] = None,
    ):
        if WhisperModel is None:
            raise RuntimeError(
                "faster-whisper is not installed. Please install it with: pip install faster-whisper"
            )

        if not model_size or model_size.lower() == "auto":
            opt_size, opt_device, opt_compute, reason = detect_optimal_whisper_model()
            model_size = opt_size
            device = opt_device
            compute_type = opt_compute
            print(f"[STT Auto-Tune] {reason}")

        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type

        # Optional download directory under model/whisper if specified or default
        if download_root is None:
            repo_models = Path(__file__).parent / "model" / "whisper"
            if repo_models.exists():
                download_root = str(repo_models)

        print(f"[STT] Initializing faster-whisper '{model_size}' ({device}, {compute_type})...")
        self.model = WhisperModel(
            model_size_or_path=model_size,
            device=device,
            compute_type=compute_type,
            download_root=download_root,
        )
        print(f"[STT] Whisper '{model_size}' ready.")

    def transcribe(
        self,
        audio: np.ndarray,
        beam_size: int = 1,
        best_of: int = 1,
        temperature: float = 0.0,
    ) -> str:
        """Transcribe a 16kHz float32 mono NumPy array into text."""
        if audio is None or len(audio) == 0:
            return ""

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Transcribe with VAD filter to prune pure silence and initial prompt to guide domain terms
        segments, _ = self.model.transcribe(
            audio,
            beam_size=beam_size,
            best_of=best_of,
            temperature=temperature,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.6,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            initial_prompt="Jarvis, Friday, open Notepad, Calculator, Chrome, YouTube, Explorer, Terminal, IP address, volume, brightness, reminder, clipboard, preferences, dataset, Downloads, Desktop, panic mode, sleep mode, background task, Atulya, InCoder, masala dosa, chat history.",
        )

        text_parts = [segment.text.strip() for segment in segments]
        return " ".join(text_parts).strip()


class AudioRecorder:
    """Microphone audio capture using sounddevice."""

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE):
        if sd is None:
            raise RuntimeError(
                "sounddevice is not installed or no audio host API found. Please install sounddevice."
            )
        self.sample_rate = sample_rate
        self.last_speech_start_time: float = 0.0
        self.is_recording: bool = False

    def record_until_silence(
        self,
        silence_duration: float = 0.8,
        max_duration: float = 10.0,
        energy_threshold: float = 0.016,
        tts_engine: Optional[object] = None,
        ignore_audio_fn: Optional[callable] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> np.ndarray:
        """Record audio from the microphone until silence is detected after speech.

        Args:
            silence_duration: Seconds of silence after speech before stopping (tuned for fast response).
            max_duration: Maximum allowed recording duration in seconds.
            energy_threshold: RMS amplitude threshold to distinguish voice from silence.
            tts_engine: Optional TTSEngine instance to check if assistant is speaking.
            ignore_audio_fn: Optional callback returning True when microphone input should be ignored.
        """
        chunk_duration = 0.05  # 50ms chunks for rapid energy detection
        chunk_samples = int(self.sample_rate * chunk_duration)
        pre_roll_chunks = deque(maxlen=max(1, int(0.3 / chunk_duration)))  # 300ms pre-roll
        chunks = []

        has_speech_started = False
        silence_start_time = None
        start_time = time.time()

        print("[Mic] Listening... (speak now)", flush=True)

        try:
            with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32") as stream:
                while True:
                    if stop_event is not None and stop_event.is_set():
                        return np.array([], dtype=np.float32)
                    chunk, _ = stream.read(chunk_samples)

                    # Discard mic chunks while TTS is speaking or within 0.4s cooldown to prevent self-recording
                    is_speaking = False
                    if tts_engine is not None:
                        is_speaking = bool(getattr(tts_engine, "is_speaking", False)) or (
                            time.time() - float(getattr(tts_engine, "last_spoken_end", 0.0)) < 0.4
                        )
                    elif ignore_audio_fn is not None:
                        is_speaking = bool(ignore_audio_fn())

                    if is_speaking:
                        has_speech_started = False
                        self.is_recording = False
                        silence_start_time = None
                        chunks.clear()
                        pre_roll_chunks.clear()
                        continue

                    # Calculate Root Mean Square (RMS) energy
                    rms = float(np.sqrt(np.mean(chunk**2)))
                    elapsed = time.time() - start_time

                    if rms > energy_threshold:
                        if not has_speech_started:
                            has_speech_started = True
                            self.is_recording = True
                            self.last_speech_start_time = time.time()
                            chunks.extend(list(pre_roll_chunks))
                            pre_roll_chunks.clear()
                            print("[Mic] Voice detected...", flush=True)
                        chunks.append(chunk)
                        silence_start_time = None
                    else:
                        if has_speech_started:
                            chunks.append(chunk)
                            if silence_start_time is None:
                                silence_start_time = time.time()
                            elif time.time() - silence_start_time >= silence_duration:
                                break
                        else:
                            pre_roll_chunks.append(chunk)

                    if elapsed >= max_duration:
                        break
        finally:
            self.is_recording = False

        if not chunks or not has_speech_started:
            return np.array([], dtype=np.float32)

        audio = np.concatenate(chunks, axis=0).flatten()
        peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
        if peak > 1e-4:
            audio = audio * (0.95 / peak)
        return audio

    def record_fixed(self, duration: float = 3.0) -> np.ndarray:
        """Record for a fixed number of seconds."""
        print(f"[Mic] Recording for {duration:.1f}s... (speak now)", flush=True)
        audio = sd.rec(
            int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        print("[Mic] Recording finished.", flush=True)
        return audio.flatten()


def listen_and_transcribe(
    stt_engine: STTEngine,
    recorder: Optional[AudioRecorder] = None,
    tts_engine: Optional[object] = None,
    stop_event: Optional[threading.Event] = None,
) -> str:
    """Capture audio from the microphone and return transcribed text."""
    if recorder is None:
        recorder = AudioRecorder()

    audio = recorder.record_until_silence(tts_engine=tts_engine, stop_event=stop_event)
    if audio is None or len(audio) == 0:
        return ""

    if len(audio) < int(recorder.sample_rate * 0.25):
        return ""

    print("[STT] Transcribing...", flush=True)
    text = stt_engine.transcribe(audio)
    return text
