"""setup_env.py - First-run automatic dependency and environment setup for Jarvas / Friday.

Ensures:
1. All required Python packages are installed (Needle, Whisper, Piper, Kokoro, SoundDevice).
2. Windows CTranslate2 and ONNX MSVC DLL dependencies are verified.
3. Needle, Whisper, Piper, and Kokoro voice models are pre-cached.
4. Marks setup complete to ensure zero startup latency on subsequent runs.
"""

import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.resolve()
SETUP_MARKER = ROOT_DIR / ".setup_ready"


def check_and_install_packages():
    """Install all dependencies listed in requirements.txt via pip on first run."""
    req_file = ROOT_DIR / "requirements.txt"
    if not req_file.exists():
        raise FileNotFoundError(f"requirements.txt not found at {req_file}")

    print("[First-Run Setup] Installing all dependencies from requirements.txt via pip...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(req_file)])
    print("[First-Run Setup] All requirements installed.")


def ensure_api_keys():
    """On first run, prompt for Gemini, Claude, GPT, or OpenRouter key(s) if none are set."""
    from key_manager import load_all_api_keys, prompt_user_for_api_keys

    if load_all_api_keys():
        print("[Setup] Cloud API key configuration detected.")
        return
    prompt_user_for_api_keys()


def _save_env_setting(key: str, value: str, env_path: Path) -> None:
    """Upsert a single KEY=VALUE entry in .env without touching existing keys."""
    lines = []
    found = False
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines(keepends=True):
            if line.strip().startswith(f"{key}="):
                lines.append(f"{key}={value}\n")
                found = True
            else:
                lines.append(line)
    if not found:
        lines.append(f"{key}={value}\n")
    env_path.write_text("".join(lines), encoding="utf-8")
    os.environ[key] = value


def _print_second_brain_guide() -> None:
    print("\n  How to Create a Second Brain for Friday:")
    print("  1. Built-in (zero setup): Friday starts with an empty local SQLite FTS5")
    print("     Second Brain at model/memory/knowledge_graph.db. Just tell Friday:")
    print('       - "Save a note to my second brain: <your note> #topic"')
    print('       - "Recall my second brain note about <topic>"')
    print("  2. Markdown vault (optional): Create a folder such as ~/SecondBrain/")
    print("     with subfolders like notes/, projects/, and reference/ (works with")
    print("     Obsidian, VS Code, or any plain-text editor) and keep one topic per file.")
    print("  3. Import a compatible SQLite graph later (read-only):")
    print("       python scripts/import_second_brain.py --source <path-to-db> --dry-run")
    print("     Remove --dry-run once you verify the preview counts.")


def ensure_second_brain(env_path: Path | None = None) -> None:
    """On first run, ask if the user already has a Second Brain or wants a setup guide."""
    if not sys.stdin or not sys.stdin.isatty():
        return

    target_env = env_path or (ROOT_DIR / ".env")
    if os.environ.get("SECOND_BRAIN_PATH") or os.environ.get("SECOND_BRAIN_SOURCE_PATH"):
        return
    if target_env.exists():
        raw_env = target_env.read_text(encoding="utf-8")
        if any(line.strip().startswith(("SECOND_BRAIN_PATH=", "SECOND_BRAIN_SOURCE_PATH=")) and line.split("=", 1)[1].strip() for line in raw_env.splitlines()):
            return

    print("\n" + "=" * 65)
    print("  Second Brain Setup (Optional)")
    print("=" * 65)
    try:
        has_sb = input("  Do you already have a Second Brain (notes folder / vault / SQLite DB)? [y/N]: ").strip().lower()
        if has_sb in ("y", "yes"):
            sb_raw = input("  Enter the full path to your Second Brain (or press Enter to skip): ").strip().strip('"')
            if not sb_raw:
                print("  [Setup] Skipped Second Brain path for now.")
                return
            sb_path = Path(sb_raw).expanduser()
            if not sb_path.exists():
                print(f"  [Setup] Path not found: {sb_path}. You can set it later in .env.")
                return
            if sb_path.is_file() and sb_path.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
                _save_env_setting("SECOND_BRAIN_SOURCE_PATH", str(sb_path), target_env)
                print(f"  [Saved] SECOND_BRAIN_SOURCE_PATH={sb_path}")
                print("  Preview import read-only anytime with:")
                print(f'    python scripts/import_second_brain.py --source "{sb_path}" --dry-run')
            else:
                _save_env_setting("SECOND_BRAIN_PATH", str(sb_path), target_env)
                print(f"  [Saved] SECOND_BRAIN_PATH={sb_path}")
            return

        wants_sb = input("  Would you like to create a Second Brain? [y/N]: ").strip().lower()
        if wants_sb in ("y", "yes"):
            _print_second_brain_guide()
        else:
            print("  [Setup] Skipped. Friday's built-in Second Brain starts empty whenever you need it.")
    except (EOFError, KeyboardInterrupt):
        print("\n  [Setup] Skipped Second Brain prompt.")


def check_windows_ctranslate2_runtime():
    """Ensure ctranslate2 can load its native DLLs on Windows."""
    if platform.system() != "Windows":
        return

    try:
        import ctranslate2  # noqa: F401

        print("[Setup] CTranslate2 native runtime verified.")
    except Exception as e:
        print(f"[Setup] Warning: CTranslate2 native runtime check failed: {e}")
        try:
            import importlib.resources as pkg_res

            ct2_dir = str(pkg_res.files("ctranslate2"))
            if hasattr(os, "add_dll_directory") and os.path.exists(ct2_dir):
                os.add_dll_directory(ct2_dir)
                import ctranslate2  # Retry

                print("[Setup] CTranslate2 native runtime verified after adding DLL directory.")
        except Exception as retry_err:
            print(f"[Setup] Notice: CTranslate2 runtime note: {retry_err}")


def prewarm_models():
    """Pre-cache Needle, Whisper, Piper, and Kokoro models so runtime has zero cold-start delay."""
    print("[Setup] Checking model caches...")
    try:
        from minilm_embedder import get_minilm_embedder

        minilm = get_minilm_embedder()
        if minilm.is_ready:
            print("[Setup] INT8 ONNX all-MiniLM-L6-v2 embedder verified.")
    except Exception as e:
        print(f"[Setup] Note during MiniLM pre-warm: {e}")

    try:
        from skill_loader import discover_tools
        from adaptive_hardware import init_adaptive_needle

        tools = discover_tools()
        _, _ = init_adaptive_needle(tools)
        print("[Setup] Adaptive Needle model and disk-cached index verified.")
    except Exception as e:
        print(f"[Setup] Note during Needle pre-warm: {e}")

    try:
        from voice_input import STTEngine

        _ = STTEngine(model_size="auto")
        print("[Setup] Whisper model cache verified.")
    except Exception as e:
        print(f"[Setup] Note during Whisper pre-warm: {e}")

    try:
        from voice_output import HardwareProfileDetector, KokoroEngine, TTSEngine

        print("[Setup] Calibrating hardware profile...")
        HardwareProfileDetector.calibrate(force=False, verbose=False)
        tts = TTSEngine(preferred_engine="auto")
        # Pre-cache Piper voice models
        tts._ensure_piper_model("jarvis")
        tts._ensure_piper_model("friday")
        print("[Setup] Piper voice models verified.")

        # Pre-cache Kokoro voice models
        ke = KokoroEngine()
        if ke.kokoro is not None:
            print("[Setup] Kokoro-82M neural models verified.")
    except Exception as e:
        print(f"[Setup] Note during TTS voice pre-warm: {e}")


def ensure_environment():
    """Run first-run setup if marker file is missing, otherwise fast-path startup."""
    if SETUP_MARKER.exists():
        return

    print("=" * 60)
    print("  Jarvas / Friday — First-Run Environment Setup")
    print("=" * 60)

    check_and_install_packages()
    check_windows_ctranslate2_runtime()
    ensure_api_keys()
    ensure_second_brain()
    prewarm_models()

    # Create marker file
    try:
        with open(SETUP_MARKER, "w", encoding="utf-8") as f:
            f.write("Setup completed successfully.\n")
        print("[First-Run Setup] Setup complete! Saved .setup_ready marker.\n")
    except Exception:
        pass


if __name__ == "__main__":
    ensure_environment()
