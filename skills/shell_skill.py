"""skills/shell_skill.py - Phase 8 Generic Shell Command Skill & 6K Dataset Retrieval.

Provides:
- High-performance in-memory indexing of 6,000+ shell commands from Parquet, JSON, and CSV datasets.
- Sub-20ms fuzzy semantic retrieval via RapidFuzz and inverted token indexing.
- Two-tier command resolution:
    * Tier 1 (>=90% confidence): Direct translation & instant execution (zero LLM latency).
    * Tier 2 (40%-89% confidence): Few-shot LLM adaptation via ConversationEngine for specific paths/names.
- Cross-platform translation and execution via PowerShell on Windows.
- Hardened safety confirmation gate blocking unconfirmed destructive POSIX and PowerShell commands.
"""

import csv
import json
import os
import platform
import re
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import needle
from rapidfuzz import fuzz, process

ROOT_DIR = Path(__file__).parent.parent.resolve()
DATASET_DIR = ROOT_DIR / "dataset"
PARQUET_DATASET_PATH = DATASET_DIR / "bash_command_data_6K" / "data" / "train-00000-of-00001.parquet"
JSON_DATASET_PATH = DATASET_DIR / "bash-commands-dataset" / "dataset.json"
CSV_DATASET_PATH = DATASET_DIR / "text_to_bash" / "train.csv"
CSV_VAL_DATASET_PATH = DATASET_DIR / "text_to_bash" / "val.csv"

# Global dataset caches
_DATASET_CACHE: Optional[List[Tuple[str, str, str]]] = None
_PROMPTS_CACHE: Optional[List[str]] = None
_EXACT_MAP: Dict[str, int] = {}
_INVERTED_INDEX: Dict[str, Set[int]] = defaultdict(set)
_CONVERSATION_ENGINE: Optional[Any] = None

# English stopwords excluded from candidate inverted index to keep candidate sets lean (<100 items)
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most",
    "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other", "our",
    "ours", "ourselves", "out", "over", "own", "s", "same", "she", "should", "so", "some", "such",
    "t", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "you",
    "your", "yours", "yourself", "yourselves"
}

# Dangerous POSIX and PowerShell patterns requiring confirmation
DANGEROUS_PATTERNS = [
    # POSIX destructive operations
    r"\brm\b",
    r"\bdel\b",
    r"\berase\b",
    r"\brmdir\b",
    r"\brd\b",
    r"\bformat\b",
    r"\bmkfs\b",
    r"\bfdisk\b",
    r"\bdd\b",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\btaskkill\b",
    r"\bkill\b",
    r"\bdrop\s+table\b",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",
    # Windows / PowerShell destructive operations
    r"\bRemove-Item\b",
    r"\bClear-Disk\b",
    r"\bClear-Partition\b",
    r"\bStop-Process\b",
    r"\bRestart-Computer\b",
    r"\bStop-Computer\b",
    r"\breg\s+delete\b",
]


def set_conversation_engine(engine: Any) -> None:
    """Set the shared ConversationEngine instance for Tier 2 few-shot adaptation."""
    global _CONVERSATION_ENGINE
    _CONVERSATION_ENGINE = engine


def get_conversation_engine() -> Optional[Any]:
    """Retrieve or lazily initialize ConversationEngine."""
    global _CONVERSATION_ENGINE
    if _CONVERSATION_ENGINE is None:
        try:
            from conversation_engine import ConversationEngine
            _CONVERSATION_ENGINE = ConversationEngine()
        except Exception:
            _CONVERSATION_ENGINE = None
    return _CONVERSATION_ENGINE


def _normalize_text(text: str) -> str:
    """Normalize unicode and whitespace for reliable matching."""
    norm = unicodedata.normalize("NFKD", text)
    # Replace non-breaking spaces and fancy quotes
    norm = norm.replace("\u202f", " ").replace("\u00a0", " ").replace("\u2011", "-")
    norm = norm.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(norm.split())


def load_dataset_pairs() -> List[Tuple[str, str, str]]:
    """Load, index, and deduplicate 6,000+ shell command pairs across Parquet, JSON, and CSV.

    Returns:
        List of (prompt_lower, raw_prompt, command)
    """
    global _DATASET_CACHE, _PROMPTS_CACHE, _EXACT_MAP, _INVERTED_INDEX
    if _DATASET_CACHE is not None:
        return _DATASET_CACHE

    seen: Set[Tuple[str, str]] = set()
    pairs: List[Tuple[str, str, str]] = []

    # 1. Ingest 6K Parquet Dataset (~6,150 pairs)
    if PARQUET_DATASET_PATH.exists():
        try:
            import pandas as pd
            df = pd.read_parquet(PARQUET_DATASET_PATH)
            for _, row in df.iterrows():
                p_raw = _normalize_text(str(row.get("prompt", "")).strip())
                c_raw = _normalize_text(str(row.get("completion", "")).strip())
                if p_raw and c_raw:
                    k = (p_raw.lower(), c_raw)
                    if k not in seen:
                        seen.add(k)
                        pairs.append((k[0], p_raw, c_raw))
        except Exception as e:
            print(f"  -> [Shell Skill] Warning loading Parquet dataset: {e}")

    # 2. Ingest JSON Dataset (~840 pairs)
    if JSON_DATASET_PATH.exists():
        try:
            with open(JSON_DATASET_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data:
                    p_raw = _normalize_text(str(item.get("prompt", "")).strip())
                    c_raw = _normalize_text(str(item.get("response", "")).strip())
                    if p_raw and c_raw:
                        k = (p_raw.lower(), c_raw)
                        if k not in seen:
                            seen.add(k)
                            pairs.append((k[0], p_raw, c_raw))
        except Exception as e:
            print(f"  -> [Shell Skill] Warning loading JSON dataset: {e}")

    # 3. Ingest CSV Datasets (train.csv and val.csv, ~125 pairs)
    for p_csv in (CSV_DATASET_PATH, CSV_VAL_DATASET_PATH):
        if p_csv.exists():
            try:
                with open(p_csv, "r", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    next(reader, None)
                    for row in reader:
                        if len(row) >= 2:
                            p_raw = _normalize_text(row[0].strip())
                            c_raw = _normalize_text(row[1].strip())
                            if p_raw and c_raw:
                                k = (p_raw.lower(), c_raw)
                                if k not in seen:
                                    seen.add(k)
                                    pairs.append((k[0], p_raw, c_raw))
            except Exception as e:
                print(f"  -> [Shell Skill] Warning loading CSV dataset {p_csv.name}: {e}")

    # 4. Fallback Core Dataset (if external datasets are not yet downloaded)
    if not pairs:
        builtin_defaults = [
            ("how do i check my ip address", "how do I check my IP address", "ifconfig"),
            ("how can i create a directory named workspace", "how can I create a directory named workspace", "mkdir workspace"),
            ("list all files in directory", "list all files in directory", "ls -la"),
            ("remove file test.txt", "remove file test.txt", "rm test.txt"),
            ("show active processes", "show active processes", "ps aux"),
            ("find text in files", "find text in files", "grep -rnw . -e 'pattern'"),
            ("ping google server", "ping google server", "ping -c 4 google.com"),
            ("show free disk space", "show free disk space", "df -h"),
            ("display current memory usage", "display current memory usage", "free -m"),
            ("show current date and time", "show current date and time", "date"),
            ("search for all python files in the directory", "search for all python files in the directory", "find . -name '*.py'"),
            ("check network connections", "check network connections", "netstat -tuln"),
            ("check cpu info", "check cpu info", "lscpu"),
            ("uptime of system", "uptime of system", "uptime"),
        ]
        for p_low, p_raw, c_raw in builtin_defaults:
            k = (p_low, c_raw)
            if k not in seen:
                seen.add(k)
                pairs.append((p_low, p_raw, c_raw))

    _DATASET_CACHE = pairs
    _PROMPTS_CACHE = [p[0] for p in pairs]

    # Build exact lookup and inverted token index for sub-20ms retrieval
    _EXACT_MAP.clear()
    _INVERTED_INDEX.clear()

    for idx, (p_low, _, _) in enumerate(pairs):
        if p_low not in _EXACT_MAP:
            _EXACT_MAP[p_low] = idx
        tokens = re.findall(r"[a-zA-Z0-9_\-]+", p_low)
        for t in tokens:
            if t not in STOPWORDS and len(t) > 1:
                _INVERTED_INDEX[t].add(idx)

    return _DATASET_CACHE


def retrieve_top_k_shell_commands(query: str, k: int = 3) -> List[Tuple[str, float, str]]:
    """Retrieve top-K matching shell commands for a natural language query using RapidFuzz.

    Returns:
        List of (command, score_float_0_to_1, matched_prompt)
    """
    pairs = load_dataset_pairs()
    if not pairs or not _PROMPTS_CACHE:
        return []

    q_clean = _normalize_text(query).strip().lower()
    if not q_clean:
        return []

    # 1. Exact match fast-path O(1)
    if q_clean in _EXACT_MAP:
        idx = _EXACT_MAP[q_clean]
        p_low, raw_p, cmd = pairs[idx]
        return [(cmd, 1.0, raw_p)]

    # 2. Inverted index candidate pre-filtering
    q_tokens = [t for t in re.findall(r"[a-zA-Z0-9_\-]+", q_clean) if t not in STOPWORDS and len(t) > 1]
    if not q_tokens:
        q_tokens = re.findall(r"[a-zA-Z0-9_\-]+", q_clean)

    cand_counts: Dict[int, int] = defaultdict(int)
    for tok in q_tokens:
        for idx in _INVERTED_INDEX.get(tok, ()):
            cand_counts[idx] += 1

    if cand_counts:
        # Candidate set sorted by token match count, capped at top 100 for <5ms reranking
        top_indices = sorted(cand_counts.keys(), key=lambda i: cand_counts[i], reverse=True)[:100]
        cand_prompts = [_PROMPTS_CACHE[i] for i in top_indices]
        matches = process.extract(q_clean, cand_prompts, scorer=fuzz.WRatio, limit=k)
        results: List[Tuple[str, float, str]] = []
        for m in matches:
            cand_idx = top_indices[m[2]]
            score = float(m[1]) / 100.0
            p_low, raw_p, cmd = pairs[cand_idx]
            results.append((cmd, score, raw_p))
        return results

    # 3. Fallback when query contains no indexable content words (fast QRatio over all prompts)
    matches = process.extract(q_clean, _PROMPTS_CACHE, scorer=fuzz.QRatio, limit=k)
    results = []
    for m in matches:
        cand_idx = m[2]
        score = float(m[1]) / 100.0
        p_low, raw_p, cmd = pairs[cand_idx]
        results.append((cmd, score, raw_p))
    return results


def find_matching_shell_command(query: str, threshold: float = 0.40) -> Tuple[Optional[str], float, Optional[str]]:
    """Find the best matching shell command for a natural language query.

    Returns: (best_command, score, matched_prompt)
    """
    matches = retrieve_top_k_shell_commands(query, k=1)
    if matches:
        cmd, score, prompt = matches[0]
        if score >= threshold:
            return cmd, score, prompt
        return None, score, prompt
    return None, 0.0, None


def clean_shell_command(raw: str) -> str:
    """Sanitize shell command output by stripping markdown fences and prefixes."""
    if not raw:
        return ""
    text = raw.strip()
    m = re.search(r"```(?:powershell|bash|sh|cmd|ps1)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if m:
        text = m.group(1).strip()

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    cmd = lines[0]
    cmd = re.sub(r"^(?:PowerShell|Command|Output|PS|Bash)\s*:\s*", "", cmd, flags=re.IGNORECASE)
    cmd = re.sub(r"^PS\s*>\s*", "", cmd, flags=re.IGNORECASE)
    return cmd.strip().strip("`").strip('"').strip("'")


def adapt_shell_command_with_llm(
    query: str,
    top_matches: List[Tuple[str, float, str]],
    conv_engine: Optional[Any] = None,
) -> Optional[str]:
    """Tier 2 fallback: Adapt matched dataset commands to specific user filenames/flags using few-shot LLM."""
    engine = conv_engine or get_conversation_engine()
    if not engine or not hasattr(engine, "generate_shell_command"):
        return None

    few_shots = [(prompt, cmd) for cmd, score, prompt in top_matches]
    try:
        adapted = engine.generate_shell_command(query, examples=few_shots)
        if adapted:
            cleaned = clean_shell_command(adapted)
            if cleaned:
                return cleaned
    except Exception as e:
        print(f"  -> [Shell Skill] Tier 2 LLM adaptation failed: {e}")

    return None


def is_command_dangerous(command: str) -> bool:
    """Check if a shell command contains potentially destructive operations."""
    for pat in DANGEROUS_PATTERNS:
        if re.search(pat, command, re.IGNORECASE):
            return True
    return False


def translate_to_windows_powershell(command: str) -> str:
    """Translate common POSIX bash idioms to Windows PowerShell equivalents."""
    cmd = command.strip()

    # Replace xdg-open 'url' with Start-Process 'url'
    if cmd.startswith("xdg-open "):
        url = cmd[9:].strip()
        return f"Start-Process {url}"

    # Replace 'ifconfig' with 'ipconfig'
    if cmd == "ifconfig":
        return "ipconfig"

    # Translate echo to Write-Output with quotes so words don't split across lines
    if cmd.startswith("echo ") and '"' not in cmd and "'" not in cmd:
        msg = cmd[5:].strip()
        return f'Write-Output "{msg}"'

    # Replace 'touch file' with New-Item -ItemType File file
    if cmd.startswith("touch "):
        target = cmd[6:].strip()
        return f"New-Item -ItemType File -Path {target} -Force"

    # Replace ~/ with $HOME/
    cmd = cmd.replace("~/", "$HOME/").replace("~\\", "$HOME\\")

    # Strip trailing background '&'
    if cmd.endswith("&"):
        cmd = cmd[:-1].strip()

    return cmd


def run_shell_command(command: str, timeout: float = 25.0) -> Tuple[bool, str]:
    """Execute a shell command in a subprocess and return (success, output)."""
    system = platform.system()
    clean_cmd = command.strip()
    try:
        if system == "Windows":
            # Fast path for basic echo and cmd built-ins to avoid heavy PowerShell cold-start
            if clean_cmd.lower().startswith("echo "):
                proc = subprocess.run(
                    ["cmd.exe", "/c", clean_cmd],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            else:
                ps_cmd = translate_to_windows_powershell(clean_cmd)
                proc = subprocess.run(
                    ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
        else:
            proc = subprocess.run(
                ["bash", "-c", clean_cmd],
                capture_output=True,
                text=True,
                timeout=timeout,
            )

        output = proc.stdout.strip()
        if not output and proc.stderr:
            output = proc.stderr.strip()

        # Limit output length for safe speech and UI display
        if len(output) > 500:
            output = output[:500] + "... [truncated]"

        return proc.returncode == 0, output
    except subprocess.TimeoutExpired:
        return False, f"Command timed out after {timeout} seconds."
    except Exception as e:
        return False, str(e)


@needle.tool
def execute_shell_task(request: str, confirmed: bool = False) -> Dict[str, Any]:
    """Execute or look up a shell command given a natural language request or explicit command.

    Args:
        request: The natural language task or shell command (e.g. 'check my ip address', 'create folder projects', 'ls')
        confirmed: Flag confirming execution of potentially destructive commands (default: False)
    """
    clean_req = request.strip()
    if not clean_req:
        return {"ok": False, "error": "Empty shell task request."}

    # 1. Check if request directly looks like an explicit shell command
    is_direct_command = False
    raw_prefixes = (
        "dir", "ls", "pwd", "ipconfig", "ifconfig", "ping", "mkdir", "echo", "cat",
        "git", "python", "Get-ChildItem", "Get-Process", "Get-Content", "whoami",
        "systeminfo", "findstr", "Select-String"
    )
    tokens = clean_req.split()
    if tokens and tokens[0].lower() in [p.lower() for p in raw_prefixes] and len(tokens) <= 5:
        target_command = clean_req
        confidence = 1.0
        is_direct_command = True
    else:
        # 2. Retrieve top matching candidates from 6K+ command corpus
        top_matches = retrieve_top_k_shell_commands(clean_req, k=3)
        if top_matches:
            best_cmd, best_score, best_prompt = top_matches[0]
            confidence = best_score

            # Tier 1: Near-Exact Match (>= 90%) - Execute directly via translation (zero LLM call)
            if best_score >= 0.90:
                target_command = translate_to_windows_powershell(best_cmd)
            # Tier 2: Paraphrased Match (40% <= score < 90%) - Few-Shot LLM Adaptation
            elif best_score >= 0.40:
                adapted_cmd = adapt_shell_command_with_llm(clean_req, top_matches)
                if adapted_cmd:
                    target_command = adapted_cmd
                else:
                    target_command = translate_to_windows_powershell(best_cmd)
            else:
                target_command = translate_to_windows_powershell(clean_req)
        else:
            target_command = translate_to_windows_powershell(clean_req)
            confidence = 0.50

    # 3. Hardened Destructive Safety Gate
    if (is_command_dangerous(target_command) or is_command_dangerous(clean_req)) and not confirmed:
        return {
            "ok": False,
            "requires_confirmation": True,
            "command": target_command,
            "confidence": round(confidence, 2),
            "warning": f"Command '{target_command}' may modify or delete files or terminate processes. Confirmation is required.",
            "output": "",
        }

    # 4. Execution
    success, output = run_shell_command(target_command)
    return {
        "ok": success,
        "command": target_command,
        "confidence": round(confidence, 2),
        "output": output or "Command executed successfully with no output.",
    }
