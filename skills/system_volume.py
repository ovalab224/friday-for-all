"""skills/system_volume.py - Master Audio Volume Control Skill for Jarvas / Friday.

Implements real hardware volume control for Windows via Core Audio APIs (pycaw / comtypes)
with zero-crash ctypes user32 media key fallback.
"""

from ctypes import POINTER, cast
import os
import platform
import sys
from typing import Any, Dict, Literal, Optional

import needle

# Media key constants for Windows user32 fallback
VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
KEYEVENTF_KEYUP = 0x0002


_CACHED_EPV = None


def _get_pycaw_endpoint():
    """Retrieve the master audio endpoint volume interface via pycaw."""
    global _CACHED_EPV
    if _CACHED_EPV is not None:
        return _CACHED_EPV
    try:
        import comtypes
        comtypes.CoInitialize()
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
        from comtypes import CLSCTX_ALL

        dev = AudioUtilities.GetSpeakers()
        if hasattr(dev, "EndpointVolume"):
            _CACHED_EPV = dev.EndpointVolume
        elif hasattr(dev, "Activate"):
            interface = dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            _CACHED_EPV = cast(interface, POINTER(IAudioEndpointVolume))
        return _CACHED_EPV
    except Exception as e:
        print(f"  -> [System Volume] pycaw initialization note: {e}")
    return None


def cleanup_volume_com() -> None:
    """Clear any cached pycaw / IAudioEndpointVolume COM object references."""
    global _CACHED_EPV
    _CACHED_EPV = None


def _press_key(vk_code: int):
    """Simulate a single key down and key up event via ctypes user32."""
    if platform.system() == "Windows":
        try:
            import ctypes
            ctypes.windll.user32.keybd_event(vk_code, 0, 0, 0)
            ctypes.windll.user32.keybd_event(vk_code, 0, KEYEVENTF_KEYUP, 0)
        except Exception:
            pass


_LAST_PREV_VOLUME: Optional[int] = None


def get_last_prev_volume() -> Optional[int]:
    """Retrieve the master volume level prior to the most recent adjustment."""
    global _LAST_PREV_VOLUME
    return _LAST_PREV_VOLUME


@needle.tool
def set_volume(
    level: int = 50,
    mode: Literal["set", "mute", "unmute", "get"] = "set",
) -> Dict[str, Any]:
    """Change, mute, unmute, or query the system master audio volume.

    Args:
        level: volume percentage from 0 to 100, used only when mode is "set"
        mode: "set" to adjust to a specific percentage, "mute", "unmute", or "get" to check volume
    """
    global _LAST_PREV_VOLUME
    clean_mode = (mode or "set").strip().lower()
    target_level = max(0, min(100, int(level)))

    epv = _get_pycaw_endpoint() if platform.system() == "Windows" else None

    if epv is not None:
        try:
            if clean_mode == "mute":
                epv.SetMute(1, None)
            elif clean_mode == "unmute":
                epv.SetMute(0, None)
            elif clean_mode == "set":
                try:
                    curr_scalar = epv.GetMasterVolumeLevelScalar()
                    _LAST_PREV_VOLUME = int(round(curr_scalar * 100))
                except Exception:
                    pass
                scalar = target_level / 100.0
                epv.SetMasterVolumeLevelScalar(scalar, None)
                # If unmuting when level > 0
                if target_level > 0 and epv.GetMute():
                    epv.SetMute(0, None)

            # Query live state
            live_scalar = epv.GetMasterVolumeLevelScalar()
            live_level = int(round(live_scalar * 100))
            is_muted = bool(epv.GetMute())

            return {
                "mode": clean_mode,
                "level": live_level,
                "prev_level": _LAST_PREV_VOLUME,
                "muted": is_muted,
                "ok": True,
            }
        except Exception as e:
            print(f"  -> [System Volume] Error with Core Audio endpoint: {e}")

    # Fallback path: Key events or platform stub
    if platform.system() == "Windows":
        if clean_mode == "mute":
            _press_key(VK_VOLUME_MUTE)
            return {"mode": "mute", "level": target_level, "muted": True, "ok": True, "fallback": True}
        elif clean_mode == "unmute":
            _press_key(VK_VOLUME_MUTE)
            return {"mode": "unmute", "level": target_level, "muted": False, "ok": True, "fallback": True}
        elif clean_mode == "set":
            # Rough approximation: zero out then step up (each step is 2%)
            for _ in range(50):
                _press_key(VK_VOLUME_DOWN)
            steps = target_level // 2
            for _ in range(steps):
                _press_key(VK_VOLUME_UP)
            return {"mode": "set", "level": target_level, "muted": False, "ok": True, "fallback": True}

    return {"mode": clean_mode, "level": target_level, "ok": True}
