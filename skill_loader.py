import importlib
import pkgutil
import threading
from pathlib import Path
from typing import List, Optional, Tuple

SKILLS_PACKAGE = "skills"

_SPEC_LOCK = threading.Lock()
_CACHED_TOOL_SPECS: Optional[List[Tuple[str, str]]] = None


def reset_tool_cache() -> None:
    """Clear cached skill module/attribute specs so dynamic skill reloads re-scan."""
    global _CACHED_TOOL_SPECS
    with _SPEC_LOCK:
        _CACHED_TOOL_SPECS = None


def discover_tools():
    """Import every module in /skills and collect the @needle.tool-decorated
    functions found in them.

    Caches discovered (module_name, attr_name) specs once while resolving
    module attributes lazily so unittest.mock patches on skills still apply.
    """
    global _CACHED_TOOL_SPECS
    with _SPEC_LOCK:
        specs = _CACHED_TOOL_SPECS
        if specs is None:
            discovered: List[Tuple[str, str]] = []
            package = importlib.import_module(SKILLS_PACKAGE)
            package_path = Path(package.__file__).parent

            for _, module_name, _ in pkgutil.iter_modules([str(package_path)]):
                full_mod = f"{SKILLS_PACKAGE}.{module_name}"
                module = importlib.import_module(full_mod)
                for attr_name in dir(module):
                    if attr_name.startswith("_"):
                        continue
                    attr = getattr(module, attr_name)
                    tool_meta = getattr(attr, "_needle_tool", None)
                    if callable(attr) and isinstance(tool_meta, dict):
                        discovered.append((full_mod, attr_name))
            _CACHED_TOOL_SPECS = discovered
            specs = discovered

    tools = []
    for full_mod, attr_name in specs:
        module = importlib.import_module(full_mod)
        attr = getattr(module, attr_name, None)
        if callable(attr) and isinstance(getattr(attr, "_needle_tool", None), dict):
            tools.append(attr)
    return tools
