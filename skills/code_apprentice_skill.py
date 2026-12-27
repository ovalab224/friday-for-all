"""skills/code_apprentice_skill.py - AST Code Graph Indexer & Restricted Python Runner Skill."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).parent.parent.resolve()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import needle
from knowledge_core.bridge import get_knowledge_bridge


@needle.tool
def index_python_codebase(path: str = ".") -> dict:
    """Index Python source files or directories via AST into CodeGraph (skips .venv, .git, __pycache__, node_modules, model).

    Args:
        path: file or directory path to index (defaults to project root)
    """
    raw = (path or ".").strip()
    target = Path(raw).expanduser()
    if not target.is_absolute():
        candidate = (ROOT_DIR / target).resolve()
        target = candidate if candidate.exists() else (Path.cwd() / target).resolve()

    if not target.exists():
        return {
            "ok": False,
            "action": "index_python_codebase",
            "error": f"Path not found: {raw}",
        }

    bridge = get_knowledge_bridge()
    try:
        counts = bridge.index_codebase(target)
    except Exception as exc:
        return {
            "ok": False,
            "action": "index_python_codebase",
            "error": str(exc),
        }

    files_n = len(counts)
    edges_n = sum(counts.values())
    return {
        "ok": True,
        "action": "index_python_codebase",
        "path": str(target),
        "files_indexed": files_n,
        "total_edges": edges_n,
        "counts": counts,
        "summary": f"Indexed {files_n} Python file(s) with {edges_n} AST symbol edges.",
    }


@needle.tool
def query_code_symbol(symbol: str) -> dict:
    """Look up function or class signatures, parameters, methods, and docstrings from the indexed CodeGraph.

    Args:
        symbol: class, function, or method name (e.g. 'MemoryManager', 'add_memory')
    """
    clean_sym = (symbol or "").strip()
    if not clean_sym:
        return {
            "ok": False,
            "action": "query_code_symbol",
            "error": "Symbol name cannot be empty.",
        }

    bridge = get_knowledge_bridge()
    entries = bridge.query_code_symbol(clean_sym)
    formatted = bridge.format_code_symbol(clean_sym)
    if not entries:
        return {
            "ok": True,
            "action": "query_code_symbol",
            "found": False,
            "symbol": clean_sym,
            "matches": [],
            "summary": f"No indexed Python symbol named '{clean_sym}' was found.",
        }

    first_sig = entries[0].get("signature", clean_sym)
    first_file = entries[0].get("source_file", "")
    spoken = f"Found {len(entries)} definition(s) for {clean_sym}, starting with {first_sig} in {first_file}."
    return {
        "ok": True,
        "action": "query_code_symbol",
        "found": True,
        "symbol": clean_sym,
        "matches": entries,
        "formatted": formatted,
        "summary": spoken,
    }


@needle.tool
def run_restricted_python(code: str) -> dict:
    """Execute pure Python code through the AST CodeFirewall inside an application-layer restricted python -I subprocess.

    Note: Provides an application-layer restricted execution environment (not an OS-level sandbox).

    Args:
        code: Python snippet using safe builtins and allowlisted pure-stdlib modules
    """
    clean_code = (code or "").strip()
    if not clean_code:
        return {
            "ok": False,
            "action": "run_restricted_python",
            "passed": False,
            "error": "Python snippet cannot be empty.",
        }

    bridge = get_knowledge_bridge()
    res = bridge.run_restricted_python(clean_code)
    fw = res.firewall_report

    if not fw.allowed:
        reasons = "; ".join([*fw.violations, *[f"undefined: {u}" for u in fw.undefined_names]])
        return {
            "ok": False,
            "action": "run_restricted_python",
            "passed": False,
            "firewall_allowed": False,
            "violations": fw.violations,
            "undefined_names": fw.undefined_names,
            "stdout": "",
            "stderr": res.stderr,
            "timed_out": False,
            "error": f"Blocked by CodeFirewall: {reasons}",
        }

    if not res.passed:
        return {
            "ok": False,
            "action": "run_restricted_python",
            "passed": False,
            "firewall_allowed": True,
            "violations": [],
            "undefined_names": [],
            "stdout": res.stdout,
            "stderr": res.stderr,
            "timed_out": res.timed_out,
            "error": res.stderr or f"Exited with code {res.exit_code}",
        }

    out_text = (res.stdout or "").strip()
    summary = f"Python output: {out_text}" if out_text else "Python snippet executed with no output."
    return {
        "ok": True,
        "action": "run_restricted_python",
        "passed": True,
        "firewall_allowed": True,
        "violations": [],
        "undefined_names": [],
        "stdout": res.stdout,
        "stderr": res.stderr,
        "timed_out": False,
        "summary": summary,
    }
