"""skills/smart_device.py - Smart Device & Appliance Control Skill for Jarvas / Friday.

Phase 5 Target Skill:
Supports home appliances and smart devices (fan, lights, AC, TV, heater, geyser).
Enables canonical reference resolution:
e.g. Guest says "open the fan", user says "Jarvis, open it" -> control_device(device="fan", state="open")
"""

from typing import Literal
import needle

DEVICE_ALIASES = {
    "fan": "fan",
    "ceiling fan": "fan",
    "table fan": "fan",
    "lights": "lights",
    "light": "lights",
    "lamp": "lights",
    "ac": "ac",
    "air conditioner": "ac",
    "cooler": "ac",
    "tv": "tv",
    "television": "tv",
    "heater": "heater",
    "geyser": "geyser",
}


@needle.tool
def control_device(
    device: str,
    state: Literal["on", "off", "open", "close", "toggle"] = "on",
):
    """Turn on, turn off, switch on, switch off, open, close, or toggle smart home appliances and devices such as the fan, ceiling fan, lights, AC, air conditioner, or TV.

    Args:
        device: name of the appliance or device, e.g. fan, lights, ac, tv
        state: target state ("on", "off", "open", "close", "toggle")
    """
    clean_device = device.strip().lower()
    canonical_device = DEVICE_ALIASES.get(clean_device, clean_device)
    clean_state = state.strip().lower()

    return {
        "device": canonical_device,
        "state": clean_state,
        "ok": True,
    }
