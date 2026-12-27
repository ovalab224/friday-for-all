"""rlm_slicer.py - AST-hardened pure-stdlib Recursive Context Slicer (Pillar 4).

Adapted from OpenUltron's agents/rlm.py and rlm_repl.py (Apache License 2.0),
hardened with Friday's deterministic AST CodeFirewall and an explicit minimal
builtin whitelist (no __import__, open, eval, exec, compile, getattr, setattr).
"""

from __future__ import annotations

import ast
import inspect
import io
import re
from typing import Any, Callable, Optional

from .code_firewall import CodeFirewall

MAX_RLM_STEPS = 8
MAX_SUBCALLS = 12
MAX_SLICE_OUTPUT_CHARS = 8000
MAX_PROMPT_WINDOW_CHARS = 6000
RLM_DOC_THRESHOLD_CHARS = 12000
DEFAULT_RLM_MAX_TOKENS = 1536

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n?([\s\S]*?)```", re.IGNORECASE)
_UNCLOSED_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n([\s\S]+)$", re.IGNORECASE)
_FINAL_RE = re.compile(r"FINAL\(\s*(['\"]{1,3})([\s\S]+?)\1\s*\)")
_CODE_SMELL_RE = re.compile(
    r"(?:```|\bsummary\s*=|\"\"\"|\b(?:chunk_text|find_matches|llm_query|llm_batch|FINAL_VAR)\s*\(|^\s*(?:def |class |for .+ in |import |from .+ import ))",
    re.IGNORECASE | re.MULTILINE,
)

_SAFE_RLM_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "TypeError": TypeError,
    "ValueError": ValueError,
}

_RLM_INJECTED_NAMES = frozenset({
    "context",
    "context_len",
    "answer",
    "FINAL",
    "FINAL_VAR",
    "llm_query",
    "llm_batch",
    "chunk_text",
    "find_matches",
    "print",
})


def _extract_python_block(text: str) -> Optional[str]:
    match = _CODE_BLOCK_RE.search(text or "")
    if match:
        return match.group(1).strip()
    unclosed = _UNCLOSED_FENCE_RE.search(text or "")
    if unclosed:
        return unclosed.group(1).strip()
    return None


def _strip_fences(text: str) -> str:
    cleaned = re.sub(r"```(?:python|py)?[ \t]*\r?\n?", "", text or "", flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "").strip()
    return cleaned


def _looks_like_code(text: str) -> bool:
    if not text:
        return False
    return bool(_CODE_SMELL_RE.search(text))


def _has_import_stmt(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree))


class RLMSlicer:
    """Bounded, AST-hardened recursive slicer for oversized documents and codebases."""

    def __init__(
        self,
        *,
        max_steps: int = 6,
        max_subcalls: int = MAX_SUBCALLS,
        max_output_chars: int = MAX_SLICE_OUTPUT_CHARS,
        max_tokens: int = DEFAULT_RLM_MAX_TOKENS,
        redact_fn: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.max_steps = max(1, min(int(max_steps), MAX_RLM_STEPS))
        self.max_subcalls = max(1, min(int(max_subcalls), MAX_SUBCALLS))
        self.max_output_chars = max(500, min(int(max_output_chars), MAX_SLICE_OUTPUT_CHARS))
        self.max_tokens = max(128, min(4096, int(max_tokens)))
        self.firewall = CodeFirewall(allow_readonly_open=False)
        self._redact = redact_fn if callable(redact_fn) else (lambda s: s)

    def _invoke_llm(self, llm_fn: Callable[[str], str], prompt_text: str) -> str:
        """Pass configured max_tokens budget only when llm_fn accepts it (preserves 1-arg lambdas)."""
        try:
            sig = inspect.signature(llm_fn)
            if "max_tokens" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return str(llm_fn(prompt_text, max_tokens=self.max_tokens) or "")  # type: ignore[call-arg]
        except Exception:
            pass
        return str(llm_fn(prompt_text) or "")

    def execute_code(
        self,
        code: str,
        *,
        context: str,
        llm_fn: Optional[Callable[[str], str]] = None,
        extra_env: Optional[dict[str, Any]] = None,
        subcall_counter: Optional[list[int]] = None,
    ) -> dict[str, Any]:
        """Validate slice code via AST CodeFirewall and execute under restricted builtins."""
        cleaned = (code or "").strip()
        if not cleaned:
            return {"ok": False, "error": "Empty slice snippet", "done": False, "output": ""}

        if _has_import_stmt(cleaned):
            return {
                "ok": False,
                "error": "Firewall blocked import statement inside restricted RLM slice.",
                "done": False,
                "output": "",
            }

        extra_names = _RLM_INJECTED_NAMES | (frozenset(extra_env.keys()) if extra_env else frozenset())
        report = self.firewall.check_code(cleaned, extra_builtins=extra_names)
        if not report.allowed:
            details = "; ".join(report.violations)
            if report.undefined_names:
                details = (details + "; " if details else "") + f"undefined: {', '.join(report.undefined_names)}"
            return {
                "ok": False,
                "error": f"Firewall rejected RLM slice: {details}",
                "done": False,
                "output": "",
            }

        subcalls = subcall_counter if subcall_counter is not None else [0]
        answer_box: dict[str, Any] = {"text": None, "done": False}
        stdout_buf = io.StringIO()

        def _safe_print(*args: Any, **kwargs: Any) -> None:
            sep = kwargs.get("sep", " ")
            end = kwargs.get("end", "\n")
            stdout_buf.write(sep.join(str(a) for a in args) + end)

        def _chunk_text(start: int = 0, end: int = 2000) -> str:
            s = max(0, int(start))
            e = max(s, min(len(context), int(end)))
            return context[s:e]

        def _find_matches(pattern: str, max_hits: int = 8, radius: int = 250) -> list[str]:
            if not pattern or not pattern.strip():
                return []
            try:
                rx = re.compile(pattern, re.IGNORECASE)
            except re.error:
                rx = re.compile(re.escape(pattern), re.IGNORECASE)
            hits: list[str] = []
            r = max(40, min(int(radius), 1200))
            for m in rx.finditer(context):
                s = max(0, m.start() - r)
                e = min(len(context), m.end() + r)
                hits.append(context[s:e].strip())
                if len(hits) >= max(1, min(int(max_hits), 20)):
                    break
            return hits

        def _llm_query(sub_prompt: str) -> str:
            if subcalls[0] >= self.max_subcalls:
                return f"[RLM subcall limit {self.max_subcalls} reached]"
            subcalls[0] += 1
            if llm_fn is None:
                return "[No LLM backend configured for subcall]"
            bounded_prompt = self._redact(str(sub_prompt)[:MAX_PROMPT_WINDOW_CHARS])
            try:
                return self._invoke_llm(llm_fn, bounded_prompt).strip()
            except Exception as exc:
                return f"[subcall error: {exc}]"

        def _llm_batch(prompts: list[str]) -> list[str]:
            return [_llm_query(p) for p in list(prompts)[: self.max_subcalls]]

        def _final(value: Any) -> None:
            answer_box["text"] = str(value).strip()
            answer_box["done"] = True

        namespace: dict[str, Any] = {
            "__builtins__": dict(_SAFE_RLM_BUILTINS),
            "context": context,
            "context_len": len(context),
            "answer": answer_box,
            "FINAL": _final,
            "llm_query": _llm_query,
            "llm_batch": _llm_batch,
            "chunk_text": _chunk_text,
            "find_matches": _find_matches,
            "print": _safe_print,
        }
        if extra_env:
            namespace.update(extra_env)

        def _final_var(var_name: str) -> None:
            name = str(var_name).strip()
            if name not in namespace:
                raise KeyError(f"Unknown RLM variable: {name}")
            answer_box["text"] = str(namespace[name]).strip()
            answer_box["done"] = True

        namespace["FINAL_VAR"] = _final_var

        try:
            compiled = compile(cleaned, "<rlm_slice>", "exec")
            exec(compiled, namespace, namespace)  # noqa: S102 — gated by AST CodeFirewall & minimal builtins
        except Exception as exc:
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "done": False,
                "output": stdout_buf.getvalue()[: self.max_output_chars],
            }

        return {
            "ok": True,
            "done": bool(answer_box["done"]),
            "answer": answer_box["text"],
            "output": stdout_buf.getvalue()[: self.max_output_chars],
            "subcalls": subcalls[0],
        }

    def deterministic_extract(self, text: str, question: str = "", *, max_chars: int = 1200) -> str:
        """Offline zero-LLM slice extraction sampling matching segments + head/tail windows."""
        if not text:
            return ""
        keywords = [w for w in re.findall(r"[a-zA-Z0-9]{4,}", question.lower()) if w not in {"what", "when", "where", "which", "summarize", "document", "about", "this"}]
        excerpts: list[str] = []
        seen: set[str] = set()

        def _add(snippet: str) -> None:
            s = re.sub(r"\s+", " ", snippet).strip()
            if s and s not in seen:
                seen.add(s)
                excerpts.append(s)

        _add(text[:420])
        if keywords:
            pat = "|".join(re.escape(k) for k in keywords[:6])
            rx = re.compile(pat, re.IGNORECASE)
            for m in rx.finditer(text):
                s = max(0, m.start() - 120)
                e = min(len(text), m.end() + 260)
                _add(text[s:e])
                if sum(len(x) for x in excerpts) >= max_chars - 250:
                    break
        if len(text) > 1200:
            _add(text[-350:])
        joined = " ... ".join(excerpts)
        return joined[:max_chars].strip()

    def summarize(
        self,
        text: str,
        question: str = "",
        *,
        llm_fn: Optional[Callable[[str], str]] = None,
    ) -> dict[str, Any]:
        """Summarize oversized text outside the full prompt window using bounded RLM slicing."""
        raw_text = self._redact(str(text or ""))
        goal = (question or "Summarize the key facts, decisions, and action items clearly.").strip()

        if llm_fn is None:
            return {
                "ok": True,
                "mode": "deterministic_slice",
                "summary": self.deterministic_extract(raw_text, goal),
                "steps": 0,
                "subcalls": 0,
            }

        subcalls = [0]
        scratch_history: list[str] = []
        env_state: dict[str, Any] = {}

        head_preview = raw_text[:450]
        tail_preview = raw_text[-300:] if len(raw_text) > 800 else ""
        base_prompt = (
            f"You have a document in Python variable `context` ({len(raw_text)} chars). "
            f"Goal: {goal}\n"
            f"Preview start: {head_preview!r}\n"
            f"Preview end: {tail_preview!r}\n"
            "Write a short ```python``` block using `chunk_text(start, end)`, `find_matches(pat)`, "
            "`llm_query(prompt)`, and finish by calling `FINAL(result)` or `FINAL_VAR('var')`. "
            "Do not use import, open, eval, exec, or getattr."
        )

        slice_attempts = min(2, self.max_steps)
        for step in range(1, slice_attempts + 1):
            step_prompt = base_prompt
            if scratch_history:
                step_prompt += "\nPrevious step outputs:\n" + "\n".join(scratch_history[-3:])
            try:
                model_reply = self._invoke_llm(llm_fn, step_prompt[:MAX_PROMPT_WINDOW_CHARS]).strip()
            except Exception as exc:
                return {
                    "ok": True,
                    "mode": "deterministic_fallback",
                    "summary": self.deterministic_extract(raw_text, goal),
                    "steps": step,
                    "subcalls": subcalls[0],
                    "warning": str(exc),
                }

            code = _extract_python_block(model_reply)
            if code:
                res = self.execute_code(
                    code,
                    context=raw_text,
                    llm_fn=llm_fn,
                    extra_env=env_state,
                    subcall_counter=subcalls,
                )
                if not res["ok"]:
                    scratch_history.append(f"Step {step} error: {res['error']}")
                    continue
                if res["done"] and res.get("answer") and not _looks_like_code(str(res["answer"])):
                    return {
                        "ok": True,
                        "mode": "rlm_slice",
                        "summary": _strip_fences(str(res["answer"])),
                        "steps": step,
                        "subcalls": subcalls[0],
                    }
                out_preview = res.get("output") or "(no output printed)"
                scratch_history.append(f"Step {step} stdout: {out_preview[:800]}")
                continue

            final_match = _FINAL_RE.search(model_reply)
            if final_match:
                cand = _strip_fences(final_match.group(2))
                if cand and not _looks_like_code(cand):
                    return {
                        "ok": True,
                        "mode": "rlm_direct",
                        "summary": cand,
                        "steps": step,
                        "subcalls": subcalls[0],
                    }

            stripped_reply = _strip_fences(model_reply)
            if stripped_reply and len(stripped_reply) > 30 and not _looks_like_code(model_reply) and not _looks_like_code(stripped_reply):
                return {
                    "ok": True,
                    "mode": "rlm_reply",
                    "summary": stripped_reply[:1500],
                    "steps": step,
                    "subcalls": subcalls[0],
                }
            scratch_history.append(f"Step {step} produced incomplete/code reply without valid FINAL() prose.")

        # Clean chunked LLM map-reduce fallback when LLM did not cleanly finish RLM slice code
        return self._map_reduce_chunks(raw_text, goal, llm_fn=llm_fn, subcalls=subcalls, steps_used=slice_attempts)

    def _map_reduce_chunks(
        self,
        raw_text: str,
        goal: str,
        *,
        llm_fn: Callable[[str], str],
        subcalls: list[int],
        steps_used: int = 0,
    ) -> dict[str, Any]:
        """Split large document into bounded representative chunks, summarize each via llm_fn, and merge."""
        chunk_size = 3200
        n = len(raw_text)
        windows: list[str] = []
        if n <= chunk_size:
            windows.append(raw_text)
        else:
            # Sample start, middle/question-relevant anchor, and end chunks (up to 4 chunks)
            offsets = [0, max(0, (n // 3) - (chunk_size // 2)), max(0, (2 * n // 3) - (chunk_size // 2)), max(0, n - chunk_size)]
            seen_off: set[int] = set()
            for off in offsets:
                if off not in seen_off:
                    seen_off.add(off)
                    windows.append(raw_text[off : off + chunk_size])

        part_summaries: list[str] = []
        for idx, chunk in enumerate(windows[:4], start=1):
            if subcalls[0] >= self.max_subcalls:
                break
            subcalls[0] += 1
            sub_p = (
                f"Summarize section {idx} of a document in 1-2 plain prose sentences answering '{goal}'. "
                "Do NOT write Python code or markdown fences.\n\n"
                f"Section {idx}:\n{chunk}"
            )
            try:
                part = _strip_fences(self._invoke_llm(llm_fn, sub_p[:MAX_PROMPT_WINDOW_CHARS]))
                if part and not _looks_like_code(part):
                    part_summaries.append(part[:450])
            except Exception:
                break

        if part_summaries:
            merged = " ".join(part_summaries)
            if len(part_summaries) > 1 and subcalls[0] < self.max_subcalls:
                subcalls[0] += 1
                merge_p = (
                    f"Combine these section notes into 2 concise spoken plain-prose sentences for '{goal}' "
                    "(no markdown, no code):\n\n" + "\n".join(part_summaries)
                )
                try:
                    reduced = _strip_fences(self._invoke_llm(llm_fn, merge_p[:MAX_PROMPT_WINDOW_CHARS]))
                    if reduced and not _looks_like_code(reduced):
                        merged = reduced
                except Exception:
                    pass
            return {
                "ok": True,
                "mode": "rlm_map_reduce",
                "summary": merged[:1500].strip(),
                "steps": steps_used,
                "subcalls": subcalls[0],
            }

        return {
            "ok": True,
            "mode": "deterministic_fallback",
            "summary": self.deterministic_extract(raw_text, goal, max_chars=3000),
            "steps": steps_used,
            "subcalls": subcalls[0],
        }
