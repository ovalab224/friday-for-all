"""skills/math_verifier_skill.py - Deterministic AST Arithmetic Verification Skill."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).parent.parent.resolve()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import needle
from knowledge_core.bridge import get_knowledge_bridge


@needle.tool
def evaluate_math(expression: str) -> dict:
    """Evaluates exact rational arithmetic, natural-language math, linear equations (1-3 vars), or step-chains.

    Args:
        expression: mathematical expression, equation(s), or compound math query
    """
    clean_expr = (expression or "").strip()
    if not clean_expr:
        return {
            "ok": False,
            "action": "evaluate_math",
            "error": "No arithmetic expression provided.",
        }

    bridge = get_knowledge_bridge()
    q_res = bridge.solve_math_query(clean_expr)
    if q_res.ok:
        single_expr = (
            q_res.parts[0]["expression"]
            if len(q_res.parts) == 1 and q_res.parts[0].get("type") == "arithmetic"
            else clean_expr
        )
        return {
            "ok": True,
            "action": "evaluate_math",
            "kind": q_res.kind,
            "expression": single_expr,
            "parts": q_res.parts,
            "result": q_res.primary_value or q_res.summary,
            "summary": q_res.summary,
        }

    res = bridge.evaluate_math(clean_expr)
    if res.ok:
        return {
            "ok": True,
            "action": "evaluate_math",
            "expression": res.expression,
            "result": res.value_str,
            "summary": f"{res.expression} equals {res.value_str}.",
        }

    check = bridge.verify_reply_math(clean_expr)
    if check.mode in ("step_chain", "inline_equation") and check.expected is not None:
        return {
            "ok": True,
            "action": "evaluate_math",
            "expression": clean_expr,
            "verified": check.verified,
            "result": str(check.expected),
            "corrected_text": check.corrected_text,
            "summary": check.corrected_text if not check.verified else f"Verified: {clean_expr} (expected {check.expected}).",
        }

    return {
        "ok": False,
        "action": "evaluate_math",
        "expression": clean_expr,
        "error": q_res.error or res.error or "Invalid mathematical expression.",
    }
