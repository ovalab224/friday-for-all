"""Phase 6B.2 Layer 4: Application-layer restricted subprocess runner and skill crystallization."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .code_firewall import CodeFirewall, FirewallReport

if TYPE_CHECKING:
    from .evidence_graph import EvidenceGraph

DEFAULT_TIMEOUT_S = 3.0
DEFAULT_MAX_OUTPUT_BYTES = 16384


@dataclass(frozen=True)
class SandboxResult:
    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    firewall_report: FirewallReport


def _truncate_bytes(raw: bytes | str | None, max_bytes: int) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        data = raw.encode("utf-8", errors="replace")
    else:
        data = raw
    if len(data) <= max_bytes:
        return data.decode("utf-8", errors="replace")
    truncated = data[:max_bytes].decode("utf-8", errors="replace")
    return truncated + f"\n...[truncated at {max_bytes} bytes]"


def _build_isolated_env() -> dict[str, str]:
    """Return an empty POSIX env or Windows minimal env preserving SYSTEMROOT only."""
    if os.name == "nt" and "SYSTEMROOT" in os.environ:
        return {"SYSTEMROOT": os.environ["SYSTEMROOT"]}
    return {}


def _extract_skill_metadata(source_code: str, name: str) -> tuple[str, str]:
    tree = ast.parse(source_code)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            args_src = ast.unparse(node.args)
            ret_src = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            signature = f"{prefix} {node.name}({args_src}){ret_src}"
            docstring = ast.get_docstring(node) or ""
            return signature, docstring
    raise ValueError(f"Top-level function {name!r} not found in source_code")


class SandboxREPL:
    """Executes firewall-approved Python code in an application-layer restricted python -I subprocess."""

    def __init__(
        self,
        *,
        firewall: CodeFirewall | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> None:
        self.firewall = firewall if firewall is not None else CodeFirewall()
        self.timeout_s = float(timeout_s)
        self.max_output_bytes = int(max_output_bytes)

    def run(self, source_code: str, test_code: str = "") -> SandboxResult:
        """Run AST firewall checks first, then execute inside isolated python -I subprocess."""
        src_report = self.firewall.check_code(source_code)
        if not src_report.allowed:
            reason = "; ".join([*src_report.violations, *[f"undefined: {u}" for u in src_report.undefined_names]])
            return SandboxResult(
                passed=False,
                exit_code=-1,
                stdout="",
                stderr=f"Firewall blocked source_code: {reason}",
                timed_out=False,
                firewall_report=src_report,
            )

        if test_code.strip():
            test_syntax_check = self.firewall.check_code(test_code)
            if not test_syntax_check.syntax_ok or test_syntax_check.violations:
                combined_violations = [*test_syntax_check.violations]
                blocked_report = FirewallReport(
                    allowed=False,
                    syntax_ok=test_syntax_check.syntax_ok,
                    violations=combined_violations,
                    undefined_names=test_syntax_check.undefined_names,
                )
                reason = "; ".join(combined_violations or ["Syntax/safety violation in test_code"])
                return SandboxResult(
                    passed=False,
                    exit_code=-1,
                    stdout="",
                    stderr=f"Firewall blocked test_code: {reason}",
                    timed_out=False,
                    firewall_report=blocked_report,
                )
            script = f"{source_code}\n\n{test_code}"
            effective_report = self.firewall.check_code(script)
            if not effective_report.allowed:
                reason = "; ".join(
                    [*effective_report.violations, *[f"undefined: {u}" for u in effective_report.undefined_names]]
                )
                return SandboxResult(
                    passed=False,
                    exit_code=-1,
                    stdout="",
                    stderr=f"Firewall blocked combined execution: {reason}",
                    timed_out=False,
                    firewall_report=effective_report,
                )
        else:
            script = source_code
            effective_report = src_report

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", script],
                    cwd=tmpdir,
                    env=_build_isolated_env(),
                    capture_output=True,
                    timeout=self.timeout_s,
                )
                return SandboxResult(
                    passed=proc.returncode == 0,
                    exit_code=proc.returncode,
                    stdout=_truncate_bytes(proc.stdout, self.max_output_bytes),
                    stderr=_truncate_bytes(proc.stderr, self.max_output_bytes),
                    timed_out=False,
                    firewall_report=effective_report,
                )
            except subprocess.TimeoutExpired as exc:
                stderr = _truncate_bytes(exc.stderr, self.max_output_bytes)
                timeout_msg = f"Execution timed out after {self.timeout_s:.1f}s"
                full_stderr = f"{stderr}\n{timeout_msg}".strip()
                return SandboxResult(
                    passed=False,
                    exit_code=-1,
                    stdout=_truncate_bytes(exc.stdout, self.max_output_bytes),
                    stderr=full_stderr,
                    timed_out=True,
                    firewall_report=effective_report,
                )

    def crystallize_skill(
        self,
        graph: EvidenceGraph,
        name: str,
        source_code: str,
        test_code: str,
    ) -> tuple[dict[str, Any] | None, SandboxResult]:
        """Verify code + assertions in restricted runner and commit into skill_nodes only on pass."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Skill name must be non-empty")
        if not isinstance(test_code, str) or not test_code.strip():
            raise ValueError("test_code must be non-empty to crystallize a verified skill")

        result = self.run(source_code, test_code)
        if not result.passed:
            return None, result
        signature, docstring = _extract_skill_metadata(source_code, clean_name)

        skill = graph.upsert_skill(
            name=clean_name,
            signature=signature,
            docstring=docstring,
            source_code=source_code,
            test_code=test_code,
            health_score=1.0,
            status="active",
        )
        return skill, result
