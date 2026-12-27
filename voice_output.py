"""voice_output.py - Hardware-Adaptive Dual TTS Architecture for Jarvas / Friday.

Hardware Tier Architecture:
- Tier 1 (GPU Available): NVIDIA GPU / CUDA -> Kokoro-82M (ultra-realistic, <100ms)
- Tier 2 (High-Core CPU): No GPU, but >= 6 CPU cores -> Kokoro-82M (multi-threaded CPU)
- Tier 3 (Modest CPU / Low-Resource): < 6 CPU cores, no GPU -> Piper Neural TTS (<400ms)
- Native Fallback: Windows SAPI XML prosody synthesizer (0-latency, 100% offline)

Supports:
- Automatic hardware tier detection with manual override flag (--tts-engine auto|kokoro|piper|sapi)
- Emotional prosody modulation ('cheerful', 'calm', 'apologetic', 'serious') across all tiers
- Dual persona voices:
  - Jarvis: Kokoro 'bm_daniel' / Piper 'en_GB-northern_english_male-medium' / SAPI David
  - Friday: Kokoro 'bf_emma' / Piper 'en_GB-jenny_dioco-medium' / SAPI Zira
"""

import html
import io
import json
import os
import platform
import queue
import re
import subprocess
import threading
import time
import urllib.request
import wave
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    from piper import PiperVoice
    try:
        from piper.voice import SynthesisConfig
    except ImportError:
        SynthesisConfig = None
except ImportError:
    PiperVoice = None
    SynthesisConfig = None

try:
    from kokoro_onnx import Kokoro
except ImportError:
    Kokoro = None

try:
    import win32com.client
except ImportError:
    win32com = None

ROOT_DIR = Path(__file__).parent.resolve()
VOICES_DIR = ROOT_DIR / "model" / "voices"
KOKORO_DIR = ROOT_DIR / "model" / "kokoro"
HARDWARE_PROFILE_PATH = ROOT_DIR / ".hardware_profile.json"
RTF_THRESHOLD = 1.15

# Piper persona configurations
PIPER_CONFIGS = {
    "jarvis": {
        "model_name": "en_GB-northern_english_male-medium",
        "onnx_url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium.onnx",
        "json_url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium.onnx.json",
        "sapi_voice": "Microsoft David Desktop",
    },
    "friday": {
        "model_name": "en_GB-jenny_dioco-medium",
        "onnx_url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium.onnx",
        "json_url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium.onnx.json",
        "sapi_voice": "Microsoft Zira Desktop",
    },
}
# Backward compatibility alias
PERSONA_CONFIGS = PIPER_CONFIGS

# Kokoro persona configurations
KOKORO_CONFIGS = {
    "jarvis": {
        "voice": "bm_daniel",
        "lang": "en-gb",
    },
    "friday": {
        "voice": "bf_emma",
        "lang": "en-gb",
    },
    "model_url": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
    "voices_url": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}

# Emotional prosody presets
EMOTION_PRESETS = {
    "cheerful": {
        "sapi_rate": 2,
        "sapi_pitch": 4,
        "piper_length_scale": 0.88,
        "piper_noise_scale": 0.70,
        "piper_noise_w": 0.85,
        "kokoro_speed": 1.08,
    },
    "calm": {
        "sapi_rate": 0,
        "sapi_pitch": 0,
        "piper_length_scale": 1.00,
        "piper_noise_scale": 0.667,
        "piper_noise_w": 0.80,
        "kokoro_speed": 1.00,
    },
    "apologetic": {
        "sapi_rate": -1,
        "sapi_pitch": -3,
        "piper_length_scale": 1.12,
        "piper_noise_scale": 0.80,
        "piper_noise_w": 0.75,
        "kokoro_speed": 0.92,
    },
    "serious": {
        "sapi_rate": -1,
        "sapi_pitch": -4,
        "piper_length_scale": 1.10,
        "piper_noise_scale": 0.60,
        "piper_noise_w": 0.70,
        "kokoro_speed": 0.95,
    },
}


class HardwareProfileDetector:
    """Detects system hardware capabilities and benchmarks RTF to steer TTS engine tier."""

    @staticmethod
    def detect_gpus() -> list:
        """Detect all GPUs installed on the system across vendors (AMD, Intel, NVIDIA, Apple)."""
        gpus = []
        onnx_providers = []
        try:
            import onnxruntime as ort

            onnx_providers = ort.get_available_providers()
        except Exception:
            pass

        if platform.system() == "Windows":
            # 1. Query display adapter class in Windows Registry
            try:
                import winreg

                class_guid = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_guid) as key:
                    idx = 0
                    while True:
                        try:
                            sub_name = winreg.EnumKey(key, idx)
                            idx += 1
                            if not sub_name.isdigit():
                                continue
                            with winreg.OpenKey(key, sub_name) as sub_key:
                                try:
                                    desc, _ = winreg.QueryValueEx(sub_key, "DriverDesc")
                                    prov, _ = winreg.QueryValueEx(sub_key, "ProviderName")
                                    gpus.append({"name": str(desc), "vendor": str(prov)})
                                except OSError:
                                    pass
                        except OSError:
                            break
            except Exception:
                pass

            # 2. Fallback to wmic with strict timeout if registry returned no devices
            if not gpus:
                try:
                    res = subprocess.run(
                        ["wmic", "path", "win32_VideoController", "get", "name"],
                        capture_output=True,
                        text=True,
                        timeout=3,
                        check=False,
                    )
                    for line in res.stdout.splitlines():
                        line = line.strip()
                        if line and line.lower() != "name":
                            gpus.append({"name": line, "vendor": "Unknown"})
                except Exception:
                    pass

        elif platform.system() == "Darwin":
            gpus.append({"name": "Apple Silicon GPU / Metal", "vendor": "Apple"})
        else:
            try:
                res = subprocess.run(["lspci"], capture_output=True, text=True, timeout=3, check=False)
                for line in res.stdout.splitlines():
                    if "VGA" in line or "3D" in line:
                        gpus.append({"name": line.strip(), "vendor": "Unknown"})
            except Exception:
                pass

        # If ONNX reports CUDA or DirectML but no OS device was matched, record provider
        if not gpus:
            if "CUDAExecutionProvider" in onnx_providers:
                gpus.append({"name": "NVIDIA CUDA Acceleration", "vendor": "NVIDIA"})
            elif "DmlExecutionProvider" in onnx_providers:
                gpus.append({"name": "DirectML Compatible GPU", "vendor": "DirectX"})

        return gpus

    @classmethod
    def has_any_gpu(cls) -> bool:
        """Check if any discrete or integrated GPU is present."""
        return len(cls.detect_gpus()) > 0

    @classmethod
    def has_nvidia_gpu(cls) -> bool:
        """Check for NVIDIA GPU availability via ONNX, nvidia-smi, or detected GPU names."""
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                return True
        except Exception:
            pass

        try:
            res = subprocess.run(
                ["nvidia-smi"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0:
                return True
        except Exception:
            pass

        for g in cls.detect_gpus():
            name = g.get("name", "").lower()
            vendor = g.get("vendor", "").lower()
            if any(k in name or k in vendor for k in ("nvidia", "geforce", "quadro", "rtx")):
                return True
        return False

    @staticmethod
    def get_cpu_cores() -> int:
        """Return number of logical CPU cores."""
        return os.cpu_count() or 1

    @staticmethod
    def detect_cpu_info() -> dict:
        """Return structured CPU information."""
        return {
            "cores": os.cpu_count() or 1,
            "processor": platform.processor() or platform.machine() or "Unknown",
            "architecture": platform.machine(),
        }

    @classmethod
    def calibrate(cls, force: bool = False, verbose: bool = True) -> dict:
        """Run empirical hardware calibration benchmark or load cached profile."""
        if not force and HARDWARE_PROFILE_PATH.exists():
            try:
                with open(HARDWARE_PROFILE_PATH, "r", encoding="utf-8") as f:
                    profile = json.load(f)
                if profile.get("recommended_engine"):
                    return profile
            except Exception:
                pass

        if verbose:
            print("[TTS Calibration] Calibrating system hardware (CPU/GPU/RTF) for optimal voice latency...")

        cpu_info = cls.detect_cpu_info()
        gpus = cls.detect_gpus()

        onnx_providers = []
        try:
            import onnxruntime as ort

            onnx_providers = ort.get_available_providers()
        except Exception:
            pass

        # Check Kokoro availability
        model_path = KOKORO_DIR / "kokoro-v1.0.int8.onnx"
        voices_path = KOKORO_DIR / "voices-v1.0.bin"

        benchmark_res = {
            "test_phrase": "Voice calibration check.",
            "synth_time_sec": None,
            "audio_duration_sec": None,
            "rtf": None,
            "sufficient_for_kokoro": False,
        }
        recommended = "piper"

        if Kokoro is not None and model_path.exists() and voices_path.exists():
            try:
                if verbose:
                    print("[TTS Calibration] Running empirical Kokoro-82M micro-benchmark...")
                ke = Kokoro(str(model_path), str(voices_path))
                t0 = time.perf_counter()
                samples, sr = ke.create("Voice calibration check.", voice=KOKORO_CONFIGS["jarvis"]["voice"], speed=1.0, lang="en-gb")
                synth_time = time.perf_counter() - t0
                audio_dur = len(samples) / float(sr) if sr else 1.0
                rtf = round(synth_time / audio_dur, 2)

                is_sufficient = rtf <= RTF_THRESHOLD
                benchmark_res.update({
                    "synth_time_sec": round(synth_time, 2),
                    "audio_duration_sec": round(audio_dur, 2),
                    "rtf": rtf,
                    "sufficient_for_kokoro": is_sufficient,
                })

                if is_sufficient:
                    recommended = "kokoro"
                    if verbose:
                        print(f"[TTS Calibration] PASS (RTF={rtf:.2f} <= {RTF_THRESHOLD}) -> Kokoro-82M certified.")
                else:
                    recommended = "piper"
                    if verbose:
                        print(
                            f"[TTS Calibration] RTF={rtf:.2f} exceeds real-time threshold ({RTF_THRESHOLD}). "
                            "Selecting Piper Neural TTS for low latency (<400ms)."
                        )
            except Exception as e:
                if verbose:
                    print(f"[TTS Calibration] Kokoro benchmark failed ({e}), falling back to Piper.")
                recommended = "piper"
        else:
            if PiperVoice is not None:
                recommended = "piper"
            else:
                recommended = "sapi"

        profile = {
            "version": 1,
            "calibrated_at": datetime.now().isoformat(),
            "cpu": cpu_info,
            "gpus": gpus,
            "onnx_providers": onnx_providers,
            "benchmark": benchmark_res,
            "recommended_engine": recommended,
        }

        try:
            with open(HARDWARE_PROFILE_PATH, "w", encoding="utf-8") as f:
                json.dump(profile, f, indent=2)
            if verbose:
                print(f"[TTS Calibration] Profile cached in {HARDWARE_PROFILE_PATH.name}.")
        except Exception as e:
            if verbose:
                print(f"[TTS Calibration] Note: Could not cache profile: {e}")

        return profile

    @classmethod
    def get_profile(cls, force_recalibrate: bool = False) -> dict:
        """Get cached or freshly calibrated hardware profile."""
        return cls.calibrate(force=force_recalibrate, verbose=True)

    @classmethod
    def get_tier(cls) -> str:
        """Backward-compatible tier helper."""
        profile = cls.get_profile(force_recalibrate=False)
        rec = profile.get("recommended_engine", "piper")
        if rec == "kokoro":
            return "gpu_kokoro" if cls.has_nvidia_gpu() else "cpu_kokoro"
        return "cpu_piper"


class KokoroEngine:
    """Kokoro-82M neural TTS synthesizer."""

    def __init__(self):
        self.kokoro = None
        self._stop_event = threading.Event()
        self._load_engine()

    def stop(self) -> None:
        """Signal active Kokoro streaming playback/synthesis to stop immediately."""
        self._stop_event.set()
        if sd is not None:
            try:
                sd.stop()
            except Exception:
                pass

    def _ensure_assets(self) -> bool:
        """Download Kokoro ONNX model and voices if not cached."""
        KOKORO_DIR.mkdir(parents=True, exist_ok=True)
        model_path = KOKORO_DIR / "kokoro-v1.0.int8.onnx"
        voices_path = KOKORO_DIR / "voices-v1.0.bin"

        try:
            if not model_path.exists():
                print("[TTS Kokoro] Downloading Kokoro-v1.0 INT8 model (88 MB)...")
                urllib.request.urlretrieve(KOKORO_CONFIGS["model_url"], str(model_path))
                print("[TTS Kokoro] Model downloaded.")

            if not voices_path.exists():
                print("[TTS Kokoro] Downloading Kokoro voices (27 MB)...")
                urllib.request.urlretrieve(KOKORO_CONFIGS["voices_url"], str(voices_path))
                print("[TTS Kokoro] Voices downloaded.")

            return model_path.exists() and voices_path.exists()
        except Exception as e:
            print(f"[TTS Kokoro] Warning: Asset download failed: {e}")
            return False

    def _load_engine(self):
        """Initialize Kokoro ONNX model."""
        if Kokoro is None:
            return

        model_path = KOKORO_DIR / "kokoro-v1.0.int8.onnx"
        voices_path = KOKORO_DIR / "voices-v1.0.bin"

        if not (model_path.exists() and voices_path.exists()):
            if not self._ensure_assets():
                return

        try:
            self.kokoro = Kokoro(str(model_path), str(voices_path))
        except Exception as e:
            print(f"[TTS Kokoro] Warning: Failed to load Kokoro engine: {e}")
            self.kokoro = None

    def speak(self, text: str, persona: str = "jarvis", emotion: str = "calm") -> bool:
        """Synthesize and play audio with Kokoro-82M using progressive sentence streaming."""
        if self.kokoro is None or sd is None or not text.strip():
            return False
        self._stop_event.clear()

        persona = persona.lower()
        cfg = KOKORO_CONFIGS.get(persona, KOKORO_CONFIGS["jarvis"])
        preset = EMOTION_PRESETS.get(emotion, EMOTION_PRESETS["calm"])
        voice_name = cfg["voice"]
        lang = cfg["lang"]
        speed = preset["kokoro_speed"]

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if not sentences:
            sentences = [text.strip()]

        if len(sentences) == 1:
            if self._stop_event.is_set():
                return False
            try:
                samples, sample_rate = self.kokoro.create(
                    sentences[0],
                    voice=voice_name,
                    speed=speed,
                    lang=lang,
                )
                if self._stop_event.is_set():
                    return False
                sd.play(samples, samplerate=sample_rate)
                sd.wait()
                return not self._stop_event.is_set()
            except Exception as e:
                print(f"[TTS Kokoro] Synthesis error: {e}")
                return False

        # Multi-sentence progressive streaming pipeline
        audio_queue = queue.Queue(maxsize=3)
        synthesis_error = []

        def synthesis_worker():
            try:
                for s in sentences:
                    if self._stop_event.is_set():
                        break
                    chunk_samples, chunk_sr = self.kokoro.create(
                        s,
                        voice=voice_name,
                        speed=speed,
                        lang=lang,
                    )
                    if self._stop_event.is_set():
                        break
                    audio_queue.put((chunk_samples, chunk_sr))
            except Exception as err:
                synthesis_error.append(err)
            finally:
                audio_queue.put(None)

        producer = threading.Thread(target=synthesis_worker, daemon=True)
        producer.start()

        try:
            played_any = False
            while True:
                if self._stop_event.is_set():
                    sd.stop()
                    break
                item = audio_queue.get()
                if item is None or self._stop_event.is_set():
                    break
                chunk_samples, chunk_sr = item
                sd.play(chunk_samples, samplerate=chunk_sr)
                sd.wait()
                if self._stop_event.is_set():
                    break
                played_any = True

            if synthesis_error:
                print(f"[TTS Kokoro Streaming] Worker error: {synthesis_error[0]}")
            return played_any and not self._stop_event.is_set()
        except Exception as e:
            print(f"[TTS Kokoro Streaming] Playback error: {e}")
            return False


def play_audio_file(file_path: Path) -> bool:
    """Play a WAV audio file directly through sounddevice."""
    if not file_path.exists() or sd is None:
        return False
    try:
        if sf is not None:
            data, fs = sf.read(str(file_path), dtype="float32")
            sd.play(data, samplerate=fs)
            sd.wait()
            return True
        else:
            import wave

            with wave.open(str(file_path), "rb") as wf:
                fs = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
                data_int16 = np.frombuffer(raw, dtype=np.int16)
                data_float = data_int16.astype(np.float32) / 32767.0
                sd.play(data_float, samplerate=fs)
                sd.wait()
                return True
    except Exception as e:
        print(f"[Audio Playback] Error playing {file_path}: {e}")
        return False


_SOURCES_BLOCK_RE = re.compile(r"(?:^|\s+)sources:\s*[\s\S]*$", re.IGNORECASE)
_UNTRUSTED_BLOCK_RE = re.compile(r"\n*\[Untrusted (?:Web Content|MCP Tool Output)\b[\s\S]*$", re.IGNORECASE)
_URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s)\]>\"']+", re.IGNORECASE)
_CITATION_NUM_RE = re.compile(r"\[\s*\d+(?:\s*[-,]\s*\d+)*\s*\]")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_HEADING_HASH_RE = re.compile(r"(?m)^\s*#{1,6}\s+")
_ITEM_NUM_RE = re.compile(r"(?<!\w)#(\d+)\b")
_EMPHASIS_RE = re.compile(r"\*\*([^*]+?)\*\*|\*([^*\n]+?)\*|__([^_]+?)__")


def clean_text_for_speech(text: str) -> str:
    """Sanitize rich assistant text solely for natural TTS playback without altering display text."""
    if not isinstance(text, str) or not text.strip():
        return ""

    s = text.strip()
    # 1. Strip untrusted browser AXTree blocks, trailing Sources blocks, and raw URLs
    s = _UNTRUSTED_BLOCK_RE.sub("", s)
    s = _SOURCES_BLOCK_RE.sub("", s)
    s = _URL_RE.sub("", s)
    # 2. Strip fenced code markers and inline backticks (`bm25()` -> bm25, `rank` -> rank)
    s = re.sub(r"```[a-zA-Z0-9_+-]*\s*", "", s).replace("```", "")
    s = _INLINE_CODE_RE.sub(lambda m: re.sub(r"\(\)$", "", m.group(1).strip()), s)
    # 3. Strip standalone markdown heading hashes and emphasis markers
    s = _HEADING_HASH_RE.sub("", s)
    s = _EMPHASIS_RE.sub(lambda m: m.group(1) or m.group(2) or m.group(3) or "", s)
    # 4. Speak #1 / #12 item IDs naturally and strip bracketed citations [1], [1, 3]
    s = _ITEM_NUM_RE.sub(r"number \1", s)
    s = _CITATION_NUM_RE.sub("", s)
    # 5. Clean leftover empty parens/brackets and orphaned spaces/commas around punctuation
    s = re.sub(r"\(\s*\)|\[\s*\]", "", s)
    s = re.sub(r"[ \t]+([.,!?;:])", r"\1", s)
    s = re.sub(r",+(?:\s*,+)*([.,!?;:])", r"\1", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = s.strip()
    if not s or re.fullmatch(r"[\s.,!?;:\-()\[\]]*", s):
        return ""
    return s


class TTSEngine:
    """Hardware-Adaptive Dual TTS Engine managing Kokoro-82M, Piper, and Windows SAPI."""

    def __init__(
        self,
        preferred_engine: str = "auto",
        use_piper: bool = True,
        recalibrate: bool = False,
        engine: Optional[str] = None,
    ):
        target = engine if engine is not None else preferred_engine
        self.preferred_engine = (target or "auto").lower()
        self.profile = HardwareProfileDetector.get_profile(force_recalibrate=recalibrate)
        self.hardware_tier = HardwareProfileDetector.get_tier()
        self.cpu_cores = self.profile.get("cpu", {}).get("cores", os.cpu_count() or 1)
        self.detected_gpus = self.profile.get("gpus", [])
        self.has_gpu = len(self.detected_gpus) > 0

        VOICES_DIR.mkdir(parents=True, exist_ok=True)
        KOKORO_DIR.mkdir(parents=True, exist_ok=True)

        self.loaded_piper_voices = {}
        self.kokoro_engine = None

        # Determine active primary engine based on calibrated profile or manual preference
        rec_engine = self.profile.get("recommended_engine", "piper")
        if self.preferred_engine == "auto":
            if rec_engine == "kokoro" and Kokoro is not None:
                self.active_engine = "kokoro"
                self.kokoro_engine = KokoroEngine()
            elif rec_engine == "sapi":
                self.active_engine = "sapi"
            else:
                self.active_engine = "piper"
        elif self.preferred_engine == "kokoro":
            self.active_engine = "kokoro"
            self.kokoro_engine = KokoroEngine()
        elif self.preferred_engine == "sapi":
            self.active_engine = "sapi"
        else:
            self.active_engine = "piper"

        self.use_piper = use_piper and (PiperVoice is not None)

        self.lock = threading.Lock()
        self._stop_event = threading.Event()
        self.is_speaking: bool = False
        self.last_spoken_end: float = 0.0

        # In-process SAPI synthesizer
        self._sapi_speaker = None
        if platform.system() == "Windows" and win32com is not None:
            try:
                self._sapi_speaker = win32com.client.Dispatch("SAPI.SpVoice")
            except Exception:
                self._sapi_speaker = None

        self._log_tier_selection()

    def _log_tier_selection(self):
        """Print active hardware profile, benchmark RTF, and selected TTS engine."""
        gpu_names = [g.get("name", "Unknown GPU") for g in self.detected_gpus]
        gpu_summary = ", ".join(gpu_names) if gpu_names else "No GPU"
        bm = self.profile.get("benchmark", {})
        rtf_val = bm.get("rtf")
        rtf_str = f" | RTF: {rtf_val}" if rtf_val is not None else ""

        engine_desc = {
            "kokoro": "Kokoro-82M Neural Studio Voice",
            "piper": "Piper Neural Voice (low-latency CPU)",
            "sapi": "Windows SAPI System Speech",
        }.get(self.active_engine, self.active_engine)

        override_str = f" [Manual Override: {self.preferred_engine}]" if self.preferred_engine != "auto" else ""
        print(f"[TTS Engine] Hardware: {self.cpu_cores} cores | GPU: {gpu_summary}{rtf_str}")
        print(f"[TTS Engine] Active Engine: {engine_desc}{override_str}")

    def _ensure_piper_model(self, persona: str) -> Optional[Path]:
        """Download Piper voice ONNX and config if not present."""
        cfg = PIPER_CONFIGS.get(persona, PIPER_CONFIGS["jarvis"])
        model_name = cfg["model_name"]
        onnx_path = VOICES_DIR / f"{model_name}.onnx"
        json_path = VOICES_DIR / f"{model_name}.onnx.json"

        if onnx_path.exists() and json_path.exists():
            return onnx_path

        print(f"[TTS Piper] Downloading voice model for '{persona}' ({model_name})...")
        try:
            urllib.request.urlretrieve(cfg["onnx_url"], str(onnx_path))
            urllib.request.urlretrieve(cfg["json_url"], str(json_path))
            print(f"[TTS Piper] Voice '{model_name}' cached successfully.")
            return onnx_path
        except Exception as e:
            print(f"[TTS Piper] Warning: Failed downloading voice '{model_name}': {e}")
            if onnx_path.exists():
                onnx_path.unlink()
            if json_path.exists():
                json_path.unlink()
            return None

    def _load_piper_voice(self, persona: str):
        """Load PiperVoice instance for persona."""
        if persona in self.loaded_piper_voices:
            return self.loaded_piper_voices[persona]

        onnx_path = self._ensure_piper_model(persona)
        if onnx_path is None or not onnx_path.exists():
            return None

        json_path = onnx_path.with_suffix(".onnx.json")
        try:
            voice = PiperVoice.load(str(onnx_path), config_path=str(json_path))
            self.loaded_piper_voices[persona] = voice
            return voice
        except Exception as e:
            print(f"[TTS Piper] Warning: Could not load voice '{persona}': {e}")
            return None

    def stop(self) -> bool:
        """Immediately halt active speech synthesis/playback across Kokoro, Piper, and SAPI."""
        self._stop_event.set()
        if self.kokoro_engine is not None:
            try:
                self.kokoro_engine.stop()
            except Exception:
                pass
        if sd is not None:
            try:
                sd.stop()
            except Exception:
                pass
        if self._sapi_speaker is not None:
            try:
                self._sapi_speaker.Speak("", 3)
            except Exception:
                pass
        self.is_speaking = False
        return True

    def speak(self, text: str, persona: str = "jarvis", emotion: str = "calm", **kwargs) -> None:
        """Synthesize and speak text using active hardware-steered TTS engine."""
        if not text or not text.strip():
            return

        persona = persona.lower()
        emotion = emotion.lower()
        if emotion not in EMOTION_PRESETS:
            emotion = "calm"

        print(f"[{persona.capitalize()} ({emotion.capitalize()})] \"{text}\"", flush=True)

        speech_text = clean_text_for_speech(text)
        if not speech_text:
            self.last_spoken_end = time.time()
            return

        with self.lock:
            self._stop_event.clear()
            self.is_speaking = True
            try:
                # 1. Primary Engine: Kokoro-82M (Tier 1 & Tier 2)
                if self.active_engine == "kokoro" and self.kokoro_engine is not None:
                    success = self.kokoro_engine.speak(speech_text, persona=persona, emotion=emotion)
                    if success or self._stop_event.is_set():
                        return
                    print("[TTS Engine] Kokoro playback unavailable, falling back to Piper.")

                # 2. Secondary Engine: Piper Neural TTS (Tier 3 & Kokoro fallback)
                if self.use_piper and sd is not None and not self._stop_event.is_set():
                    success = self._speak_piper(speech_text, persona=persona, emotion=emotion)
                    if success or self._stop_event.is_set():
                        return

                # 3. Tertiary Fallback: Native Windows SAPI XML prosody
                if platform.system() == "Windows" and not self._stop_event.is_set():
                    self._speak_windows_sapi(speech_text, persona=persona, emotion=emotion)
            finally:
                self.is_speaking = False
                self.last_spoken_end = time.time()

    def _speak_piper(self, text: str, persona: str, emotion: str) -> bool:
        """Synthesize and play audio with Piper TTS."""
        voice = self._load_piper_voice(persona)
        if voice is None or sd is None:
            return False

        preset = EMOTION_PRESETS.get(emotion, EMOTION_PRESETS["calm"])
        try:
            # 1. Direct generator streaming from PiperVoice (yields AudioChunk objects)
            syn_config = None
            if SynthesisConfig is not None:
                syn_config = SynthesisConfig(
                    length_scale=preset.get("piper_length_scale", 1.0),
                    noise_scale=preset.get("piper_noise_scale", 0.667),
                    noise_w_scale=preset.get("piper_noise_w", 0.8),
                )

            played_any = False
            try:
                chunks = voice.synthesize(text, syn_config=syn_config) if syn_config else voice.synthesize(text)
                for chunk in chunks:
                    if self._stop_event.is_set():
                        sd.stop()
                        break
                    if hasattr(chunk, "audio_float_array") and chunk.audio_float_array is not None and len(chunk.audio_float_array) > 0:
                        sd.play(chunk.audio_float_array, samplerate=chunk.sample_rate)
                        sd.wait()
                        if self._stop_event.is_set():
                            break
                        played_any = True
                if played_any or self._stop_event.is_set():
                    return True
            except (TypeError, AttributeError):
                pass

            # 2. Legacy fallback for older piper versions that take a file-like object
            wav_io = io.BytesIO()
            with wave.open(wav_io, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(22050)
                try:
                    voice.synthesize(
                        text,
                        wav_file,
                        length_scale=preset["piper_length_scale"],
                        noise_scale=preset["piper_noise_scale"],
                        noise_w=preset["piper_noise_w"],
                    )
                except TypeError:
                    voice.synthesize(text, wav_file)

            wav_io.seek(0)
            with wave.open(wav_io, "rb") as wf:
                sample_rate = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
                if frames:
                    audio_data = np.frombuffer(frames, dtype=np.int16)
                    sd.play(audio_data, samplerate=sample_rate)
                    sd.wait()
                    return True
            return False
        except Exception as e:
            print(f"[TTS Piper] Synthesis error: {e}")
            return False

    def _speak_windows_sapi(self, text: str, persona: str, emotion: str) -> None:
        """Speak using Windows SAPI with XML prosody modulation."""
        cfg = PIPER_CONFIGS.get(persona, PIPER_CONFIGS["jarvis"])
        voice_name = cfg["sapi_voice"]
        preset = EMOTION_PRESETS.get(emotion, EMOTION_PRESETS["calm"])
        rate = preset["sapi_rate"]
        pitch = preset["sapi_pitch"]

        escaped = html.escape(text)
        xml_speech = f'<pitch absmiddle="{pitch}"><rate speed="{rate}">{escaped}</rate></pitch>'

        if self._sapi_speaker is not None:
            try:
                for i in range(self._sapi_speaker.GetVoices().Count):
                    v = self._sapi_speaker.GetVoices().Item(i)
                    if voice_name.lower() in v.GetDescription().lower():
                        self._sapi_speaker.Voice = v
                        break
                self._sapi_speaker.Speak(xml_speech, 8)
                return
            except Exception:
                pass

        ps_escaped = text.replace("'", "''").replace('"', "")
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"try {{ $s.SelectVoice('{voice_name}') }} catch {{}}; "
                f"$s.Rate = {rate}; "
                f"$s.Speak('{ps_escaped}')"
            ),
        ]
        try:
            subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    def play_file(self, file_path: Path) -> bool:
        """Play a pre-rendered audio file through sounddevice."""
        with self.lock:
            self.is_speaking = True
            try:
                return play_audio_file(file_path)
            finally:
                self.is_speaking = False
                self.last_spoken_end = time.time()

    def cleanup(self) -> None:
        """Cleanly release COM SAPI speaker."""
        try:
            if getattr(self, "_sapi_speaker", None) is not None:
                self._sapi_speaker = None
        except Exception:
            pass

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass


