"""skills/system_control.py - System Control, Workstation Superpowers & Telemetry for Jarvas / Friday.

Windows system control utilities (power, screen lock, brightness, sleep, diagnostics):
- Panic Button Mode (Instant mute + minimize all windows + lock workstation)
- Screen Brightness Modulation via screen_brightness_control / WMI
- Windows Explorer Auto-Recovery (self-healing for taskbars / UI glitches)
- Window Management (minimize all windows, switch window)
- Hardware Health & Telemetry (battery, uptime, CPU/RAM, specs)
- System Power Actions with Confirmation Gate (lock, sleep, restart, shutdown)
- Media Playback Controls (play/pause, next track, previous track, stop)
"""

import ctypes
import os
import platform
import subprocess
import time
from typing import Any, Dict, Literal, Optional

import needle
import psutil

# Key codes for Windows virtual keyboard simulation
VK_LWIN = 0x5B
VK_D = 0x44
VK_MENU = 0x12  # Alt key
VK_TAB = 0x09
VK_VOLUME_MUTE = 0xAD

# Media key constants
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_STOP = 0xB2
VK_MEDIA_PLAY_PAUSE = 0xB3

KEYEVENTF_KEYUP = 0x0002


def _press_hotkey(down_keys, up_keys=None):
    """Simulate hotkey combinations (press in order, release in reverse)."""
    if platform.system() != "Windows":
        return
    u32 = ctypes.windll.user32
    for k in down_keys:
        u32.keybd_event(k, 0, 0, 0)
    time.sleep(0.05)
    reverse_keys = up_keys if up_keys is not None else list(reversed(down_keys))
    for k in reverse_keys:
        u32.keybd_event(k, 0, KEYEVENTF_KEYUP, 0)


def _press_single_key(vk_code: int):
    """Simulate a single keypress event."""
    if platform.system() != "Windows":
        return
    u32 = ctypes.windll.user32
    u32.keybd_event(vk_code, 0, 0, 0)
    time.sleep(0.03)
    u32.keybd_event(vk_code, 0, KEYEVENTF_KEYUP, 0)


@needle.tool
def panic_mode() -> Dict[str, Any]:
    """Instantly activate or turn on emergency privacy panic mode: mute master audio, minimize all windows, and lock the workstation.
    Triggers: 'panic mode', 'on panic mode', 'turn on panic mode', 'activate panic mode', 'enable panic mode', 'start panic mode'.
    """
    if platform.system() != "Windows":
        return {"ok": False, "error": "Panic mode is supported on Windows only."}

    # 1. Mute master audio immediately
    _press_single_key(VK_VOLUME_MUTE)

    # 2. Minimize all windows / Show desktop (Win + D)
    _press_hotkey([VK_LWIN, VK_D])
    time.sleep(0.1)

    # 3. Lock workstation
    ctypes.windll.user32.LockWorkStation()

    return {
        "ok": True,
        "action": "panic_mode",
        "message": "Panic mode activated: audio muted, desktop minimized, workstation locked.",
    }


@needle.tool
def release_panic_mode() -> Dict[str, Any]:
    """Deactivate or release panic mode: unmute system audio and restore normal operations without locking workstation.
    Triggers: 'release panic mode', 'exit panic mode', 'turn off panic mode', 'disable panic mode', 'undo panic mode'.
    NEVER use this tool to turn on, start, or activate panic mode.
    """
    try:
        from skills.system_volume import set_volume
        set_volume(mode="unmute")
    except Exception:
        if platform.system() == "Windows":
            _press_single_key(VK_VOLUME_MUTE)

    return {
        "ok": True,
        "action": "release_panic_mode",
        "released": True,
        "message": "Panic mode deactivated: system audio unmuted and normal operations restored.",
    }


@needle.tool
def restart_explorer() -> Dict[str, Any]:
    """Restart Windows Explorer to self-heal frozen taskbars, missing trays, or graphical UI glitches.
    """
    if platform.system() != "Windows":
        return {"ok": False, "error": "Restarting explorer is supported on Windows only."}

    try:
        subprocess.run(
            ["cmd.exe", "/c", "taskkill /f /im explorer.exe && start explorer.exe"],
            capture_output=True,
            timeout=5.0,
            check=False,
        )
        return {
            "ok": True,
            "action": "restart_explorer",
            "message": "Windows Explorer restarted successfully.",
        }
    except Exception as e:
        return {"ok": False, "error": f"Failed to restart explorer: {e}"}


_LAST_PREV_BRIGHTNESS: Optional[int] = None


def get_last_prev_brightness() -> Optional[int]:
    """Retrieve screen brightness level prior to the most recent adjustment."""
    global _LAST_PREV_BRIGHTNESS
    return _LAST_PREV_BRIGHTNESS


@needle.tool
def set_brightness(level: int = 50) -> Dict[str, Any]:
    """Adjust the screen display brightness level.

    Args:
        level: brightness percentage from 0 to 100 (default: 50)
    """
    global _LAST_PREV_BRIGHTNESS
    target = max(0, min(100, int(level)))
    try:
        import screen_brightness_control as sbc

        try:
            curr_b = sbc.get_brightness()
            _LAST_PREV_BRIGHTNESS = int(curr_b[0]) if isinstance(curr_b, list) and curr_b else int(curr_b)
        except Exception:
            pass

        sbc.set_brightness(target)
        current = sbc.get_brightness()
        curr_val = current[0] if isinstance(current, list) and current else target
        return {
            "ok": True,
            "action": "set_brightness",
            "level": curr_val,
            "prev_level": _LAST_PREV_BRIGHTNESS,
            "message": f"Display brightness set to {curr_val}%.",
        }
    except Exception as e:
        return {
            "ok": False,
            "action": "set_brightness",
            "error": f"Brightness adjustment unavailable: {e}",
            "level": target,
        }


@needle.tool
def manage_window(action: Literal["minimize_all", "switch", "show_desktop"] = "minimize_all") -> Dict[str, Any]:
    """Manage desktop windows: minimize all windows, show desktop, or switch between open applications.

    Args:
        action: window action to perform ('minimize_all', 'show_desktop', 'switch')
    """
    if platform.system() != "Windows":
        return {"ok": False, "error": "Window management is supported on Windows only."}

    clean_action = (action or "minimize_all").strip().lower()

    if clean_action in ("minimize_all", "show_desktop"):
        _press_hotkey([VK_LWIN, VK_D])
        return {"ok": True, "action": clean_action, "message": "Desktop minimized."}
    elif clean_action == "switch":
        _press_hotkey([VK_MENU, VK_TAB])
        return {"ok": True, "action": "switch", "message": "Switched active window."}

    return {"ok": False, "error": f"Unknown window action: {action}"}


@needle.tool
def get_system_health(metric: Literal["all", "battery", "uptime", "specs", "cpu", "ram", "network", "ip"] = "all") -> Dict[str, Any]:
    """Retrieve system hardware and network telemetry including IP address, network status, battery percentage, uptime, CPU load, RAM usage, and device specifications.

    Args:
        metric: specific metric to retrieve ('all', 'battery', 'uptime', 'specs', 'cpu', 'ram', 'network', 'ip')
    """
    clean_metric = (metric or "all").strip().lower()
    res: Dict[str, Any] = {"ok": True, "metric": clean_metric}

    # Network / IP Telemetry
    import socket
    try:
        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        res["ip"] = local_ip
        res["hostname"] = hostname
    except Exception:
        res["ip"] = "127.0.0.1"
        res["hostname"] = "localhost"

    # Battery
    battery = psutil.sensors_battery()
    if battery:
        res["battery_percent"] = battery.percent
        res["battery_charging"] = battery.power_plugged
        res["battery_status"] = f"{battery.percent}% ({'Charging' if battery.power_plugged else 'Discharging'})"
    else:
        res["battery_status"] = "No battery detected (Desktop / AC powered)"

    # Uptime
    boot_time = psutil.boot_time()
    uptime_seconds = int(time.time() - boot_time)
    hours = uptime_seconds // 3600
    minutes = (uptime_seconds % 3600) // 60
    res["uptime_hours"] = hours
    res["uptime_minutes"] = minutes
    res["uptime_text"] = f"{hours} hours, {minutes} minutes"

    # CPU and RAM
    res["cpu_percent"] = psutil.cpu_percent(interval=None)
    vm = psutil.virtual_memory()
    res["ram_percent"] = vm.percent
    res["ram_free_gb"] = round(vm.available / (1024**3), 2)
    res["ram_total_gb"] = round(vm.total / (1024**3), 2)

    # Specs
    res["processor"] = platform.processor() or "Unknown CPU"
    res["os"] = f"{platform.system()} {platform.release()}"

    # Generate friendly summary for persona TTS
    if clean_metric == "battery":
        res["summary"] = f"Battery is at {res['battery_status']}."
    elif clean_metric == "uptime":
        res["summary"] = f"System has been running for {res['uptime_text']}."
    elif clean_metric in ("cpu", "ram"):
        res["summary"] = f"CPU usage is at {res['cpu_percent']}%, and memory usage is at {res['ram_percent']}%."
    elif clean_metric == "specs":
        res["summary"] = f"System: {res['os']}, {res['ram_total_gb']} GB RAM, CPU: {res['processor']}."
    elif clean_metric in ("network", "ip"):
        res["summary"] = f"Your local IP address is {res.get('ip', 'unknown')}."
    else:
        ip_info = f" Local IP is {res.get('ip', 'unknown')}." if res.get("ip") else ""
        res["summary"] = (
            f"System has been running for {res['uptime_text']}. CPU is at {res['cpu_percent']}%, "
            f"RAM is at {res['ram_percent']}%, and battery is {res['battery_status']}.{ip_info}"
        )

    return res


@needle.tool
def get_ip_address() -> Dict[str, Any]:
    """Retrieve the local network IP address, hostname, and network connectivity information."""
    return get_system_health(metric="ip")


@needle.tool
def system_power_action(
    action: Literal["lock", "sleep", "restart", "shutdown"],
    confirmed: bool = False,
) -> Dict[str, Any]:
    """Execute workstation power commands such as locking the screen, putting the system to sleep, restarting, or shutting down.

    Args:
        action: the power action to perform ('lock', 'sleep', 'restart', 'shutdown')
        confirmed: safety confirmation flag for destructive actions (default: False)
    """
    clean_action = (action or "lock").strip().lower()

    if platform.system() != "Windows":
        return {"ok": False, "error": "Power actions are supported on Windows only."}

    # 1. Lock screen does not destroy work or close apps - safe to execute immediately
    if clean_action == "lock":
        ctypes.windll.user32.LockWorkStation()
        return {"ok": True, "action": "lock", "message": "Workstation locked successfully."}

    # 2. Destructive power actions MUST pass confirmation gate
    if clean_action in ("sleep", "restart", "shutdown") and not confirmed:
        return {
            "ok": False,
            "requires_confirmation": True,
            "action": clean_action,
            "warning": f"System {clean_action} will interrupt ongoing work and applications. Confirmation is required.",
        }

    # 3. Confirmed execution
    try:
        if clean_action == "sleep":
            subprocess.run(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"], check=False)
            return {"ok": True, "action": "sleep", "message": "Putting system to sleep."}
        elif clean_action == "restart":
            subprocess.run(["shutdown", "/r", "/t", "2"], check=False)
            return {"ok": True, "action": "restart", "message": "Restarting system in 2 seconds."}
        elif clean_action == "shutdown":
            subprocess.run(["shutdown", "/s", "/t", "2"], check=False)
            return {"ok": True, "action": "shutdown", "message": "Shutting down system in 2 seconds."}
    except Exception as e:
        return {"ok": False, "error": f"Failed to execute system {clean_action}: {e}"}

    return {"ok": False, "error": f"Unknown power action: {action}"}


@needle.tool
def media_control(action: Literal["play_pause", "next", "prev", "stop"] = "play_pause") -> Dict[str, Any]:
    """Control media playback for players such as Spotify, YouTube, and media players.

    Args:
        action: media playback action ('play_pause', 'next', 'prev', 'stop')
    """
    if platform.system() != "Windows":
        return {"ok": False, "error": "Media control is supported on Windows only."}

    clean_action = (action or "play_pause").strip().lower()
    key_map = {
        "play_pause": VK_MEDIA_PLAY_PAUSE,
        "play": VK_MEDIA_PLAY_PAUSE,
        "pause": VK_MEDIA_PLAY_PAUSE,
        "next": VK_MEDIA_NEXT_TRACK,
        "prev": VK_MEDIA_PREV_TRACK,
        "previous": VK_MEDIA_PREV_TRACK,
        "stop": VK_MEDIA_STOP,
    }

    vk = key_map.get(clean_action)
    if not vk:
        return {"ok": False, "error": f"Unknown media action: {action}"}

    _press_single_key(vk)
    return {
        "ok": True,
        "action": clean_action,
        "message": f"Media {clean_action} executed.",
    }


_QUIET_MODE_ENABLED: bool = False


def is_quiet_mode_enabled() -> bool:
    """Return whether system-wide proactive quiet mode is active."""
    return _QUIET_MODE_ENABLED


@needle.tool
def set_quiet_mode(enabled: bool = True) -> Dict[str, Any]:
    """Enable or disable proactive quiet mode. When enabled, unsolicited spoken briefings, health reminders, and check-ins are silenced.
    Triggers: 'quiet mode', 'enable quiet mode', 'turn on quiet mode', 'disable quiet mode', 'turn off quiet mode', 'silent mode'.

    Args:
        enabled: True to enable quiet mode, False to disable it
    """
    global _QUIET_MODE_ENABLED
    _QUIET_MODE_ENABLED = bool(enabled)
    state_str = "enabled" if _QUIET_MODE_ENABLED else "disabled"
    return {
        "ok": True,
        "action": "set_quiet_mode",
        "quiet_mode": _QUIET_MODE_ENABLED,
        "message": f"Quiet mode has been {state_str}.",
    }

