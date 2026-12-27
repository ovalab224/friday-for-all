"""key_manager.py - Secure API Key Storage, Auto-Detection, and Onboarding.

Handles:
- Detecting LLM provider from key prefixes (Google Gemini, Groq, OpenAI, Anthropic).
- Loading keys from environment variables and local .env file.
- Secure persistence into .env (which is strictly .gitignored).
- Interactive console onboarding when hardware is insufficient for heavy local LLMs.
"""

import getpass
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

ROOT_DIR = Path(__file__).parent.resolve()
DEFAULT_ENV_PATH = ROOT_DIR / ".env"


def detect_provider(api_key: str) -> str:
    """Identify the LLM provider based on standard API key prefix patterns."""
    clean = api_key.strip()
    if clean.startswith("AIza") or clean.startswith("AQ."):
        return "gemini"
    elif clean.startswith("gsk_"):
        return "groq"
    elif clean.startswith("nvapi-"):
        return "nvidia"
    elif clean.startswith("sk-ant"):
        return "anthropic"
    elif clean.startswith("sk-or-"):
        return "openrouter"
    elif clean.startswith("sk-"):
        return "openai"
    return "gemini" if ("AIza" in clean or "AQ." in clean) else "generic_openai"


def load_all_api_keys(env_path: Optional[Path] = None) -> dict[str, str]:
    """Load all configured LLM API keys mapped by provider name.

    Returns a dict, e.g. {"openrouter": "...", "gemini": "...", "groq": "..."}.
    """
    keys: dict[str, str] = {}

    # 1. Read from process environment variables ONLY if default env is used
    if env_path is None:
        env_vars = [
            ("OPENROUTER_API_KEY", "openrouter"),
            ("GEMINI_API_KEY", "gemini"),
            ("GROQ_API_KEY", "groq"),
            ("OPENAI_API_KEY", "openai"),
            ("ANTHROPIC_API_KEY", "anthropic"),
            ("NVIDIA_API_KEY", "nvidia"),
            ("NIM_API_KEY", "nvidia"),
        ]
        for var, prov in env_vars:
            val = os.environ.get(var)
            if val and val.strip():
                keys[prov] = val.strip()

    # 2. Read from target .env file
    target_env = env_path or DEFAULT_ENV_PATH
    if target_env.exists():
        try:
            with open(target_env, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip('"').strip("'")
                        if v:
                            if env_path is None:
                                os.environ[k] = v
                            if k == "OPENROUTER_API_KEY":
                                keys["openrouter"] = v
                            elif k == "GEMINI_API_KEY":
                                keys["gemini"] = v
                            elif k == "GROQ_API_KEY":
                                keys["groq"] = v
                            elif k == "OPENAI_API_KEY":
                                keys["openai"] = v
                            elif k == "ANTHROPIC_API_KEY":
                                keys["anthropic"] = v
                            elif k in ("NVIDIA_API_KEY", "NIM_API_KEY"):
                                keys["nvidia"] = v
                            elif k in ("LLM_API_KEY", "API_KEY"):
                                prov = detect_provider(v)
                                if prov not in keys:
                                    keys[prov] = v
        except Exception:
            pass

    return keys


def load_api_key(env_path: Optional[Path] = None) -> Tuple[Optional[str], Optional[str]]:
    """Load the primary available LLM API key and its detected provider.

    Checks process environment variables first, then parses local .env file.
    Returns (api_key, provider) or (None, None).
    """
    all_keys = load_all_api_keys(env_path=env_path)
    # Priority order for primary cloud provider
    for prov in ("openrouter", "gemini", "groq", "openai", "anthropic", "nvidia"):
        if prov in all_keys:
            return all_keys[prov], prov

    if all_keys:
        first_prov = next(iter(all_keys))
        return all_keys[first_prov], first_prov

    return None, None


def save_api_key(api_key: str, provider: Optional[str] = None, env_path: Optional[Path] = None) -> bool:
    """Save an API key to the local .env file safely."""
    clean_key = api_key.strip()
    if not clean_key:
        return False

    prov = provider or detect_provider(clean_key)
    if prov == "gemini":
        var_name = "GEMINI_API_KEY"
    elif prov == "groq":
        var_name = "GROQ_API_KEY"
    elif prov == "openrouter":
        var_name = "OPENROUTER_API_KEY"
    elif prov == "anthropic":
        var_name = "ANTHROPIC_API_KEY"
    elif prov == "nvidia":
        var_name = "NVIDIA_API_KEY"
    else:
        var_name = "OPENAI_API_KEY"

    target_env = env_path or DEFAULT_ENV_PATH
    lines = []
    found = False

    if target_env.exists():
        try:
            with open(target_env, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip().startswith(f"{var_name}=") or line.strip().startswith("LLM_API_KEY="):
                        lines.append(f"{var_name}={clean_key}\n")
                        found = True
                    else:
                        lines.append(line)
        except Exception:
            pass

    if not found:
        lines.append(f"{var_name}={clean_key}\n")

    try:
        with open(target_env, "w", encoding="utf-8") as f:
            f.writelines(lines)
        if env_path is None:
            os.environ[var_name] = clean_key
        return True
    except Exception:
        return False


ONBOARDING_PROVIDERS = (
    ("gemini", "Google Gemini", "GEMINI_API_KEY"),
    ("anthropic", "Anthropic Claude", "ANTHROPIC_API_KEY"),
    ("openai", "OpenAI GPT", "OPENAI_API_KEY"),
    ("openrouter", "OpenRouter", "OPENROUTER_API_KEY"),
)


def prompt_user_for_api_keys(env_path: Optional[Path] = None) -> Dict[str, str]:
    """Prompt interactively for any one or all of Gemini, Claude, GPT, or OpenRouter keys."""
    if not sys.stdin or not sys.stdin.isatty():
        return {}

    existing = load_all_api_keys(env_path=env_path)
    saved: Dict[str, str] = {}

    print("\n" + "=" * 65)
    print("  API Key Setup (Gemini / Claude / GPT / OpenRouter)")
    print("  Enter ANY ONE key below, or provide multiple / all four.")
    print("  Press Enter to skip a provider (input is hidden).")
    print("=" * 65)

    for prov, label, var_name in ONBOARDING_PROVIDERS:
        if prov in existing:
            print(f"  [Already configured] {label} ({var_name})")
            continue
        try:
            raw = getpass.getpass(f"  {label} ({var_name}): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  [Setup] Stopped API key prompt.")
            break
        if not raw:
            continue
        if save_api_key(raw, provider=prov, env_path=env_path):
            saved[prov] = raw
            print(f"    -> Saved {label} key to .env ({var_name}).")
        else:
            print(f"    -> Warning: failed to save {label} key.")

    if saved or existing:
        active = sorted(set(existing) | set(saved))
        print(f"  [API Keys Ready] Active providers: {', '.join(p.upper() for p in active)}")
    else:
        print("  [Continuing] No cloud API key added. Using local compact fallback (add keys to .env anytime).")

    return saved


def prompt_user_for_api_key() -> Tuple[Optional[str], Optional[str]]:
    """Interactive console prompt to onboard cloud API key(s); returns primary saved key/provider."""
    saved = prompt_user_for_api_keys()
    for prov in ("openrouter", "gemini", "anthropic", "openai", "groq", "nvidia"):
        if prov in saved:
            return saved[prov], prov
    return None, None
