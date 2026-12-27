"""Phase 6B.1: Deterministic AST-only arithmetic evaluator and reasoning text verifier."""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Union

Number = Union[int, Fraction, float]

MAX_EXPR_LENGTH = 2048
MAX_AST_NODES = 256
MAX_EXPONENT = 1000
MAX_BIT_LENGTH = 8192

_BIN_OPS: dict[type[ast.operator], Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)")
_START_RE = re.compile(
    r"\b(?:start(?:ing)?|begin)\s+with\s+(?P<val>[-+]?(?:\d+(?:\.\d+)?|\.\d+))\b",
    re.IGNORECASE,
)
_ADD_RE = re.compile(
    r"\badd\s+(?P<val>[-+]?(?:\d+(?:\.\d+)?|\.\d+))\b(?:\s+to\s+(?P<target>[-+]?(?:\d+(?:\.\d+)?|\.\d+)))?(?:\s+(?:to\s+get|to\s+make|giving|gives|=)\s+(?P<claimed>[-+]?(?:\d+(?:\.\d+)?|\.\d+)))?",
    re.IGNORECASE,
)
_SUB_RE = re.compile(
    r"\bsubtract\s+(?P<val>[-+]?(?:\d+(?:\.\d+)?|\.\d+))\b(?:\s+from\s+(?P<target>[-+]?(?:\d+(?:\.\d+)?|\.\d+)))?(?:\s+(?:to\s+get|to\s+make|giving|gives|=)\s+(?P<claimed>[-+]?(?:\d+(?:\.\d+)?|\.\d+)))?",
    re.IGNORECASE,
)
_MUL_RE = re.compile(
    r"\bmultiply(?:\s+(?P<target>[-+]?(?:\d+(?:\.\d+)?|\.\d+)))?\s+by\s+(?P<val>[-+]?(?:\d+(?:\.\d+)?|\.\d+))\b(?:\s+(?:to\s+get|to\s+make|giving|gives|=)\s+(?P<claimed>[-+]?(?:\d+(?:\.\d+)?|\.\d+)))?",
    re.IGNORECASE,
)
_DIV_RE = re.compile(
    r"\bdivide(?:\s+(?P<target>[-+]?(?:\d+(?:\.\d+)?|\.\d+)))?\s+by\s+(?P<val>[-+]?(?:\d+(?:\.\d+)?|\.\d+))\b(?:\s+(?:to\s+get|to\s+make|giving|gives|=)\s+(?P<claimed>[-+]?(?:\d+(?:\.\d+)?|\.\d+)))?",
    re.IGNORECASE,
)
_CONCLUSION_RE = re.compile(
    r"(?:\b(?:final\s+(?:result|answer)|result|answer)\s*(?:is|equals|=)\s*|(?<![=!<>])=\s*)(?P<claimed>[-+]?(?:\d+(?:\.\d+)?|\.\d+))\b",
    re.IGNORECASE,
)
_INLINE_EQ_RE = re.compile(
    r"(?<![A-Za-z0-9_=!<>])"
    r"(?P<lhs>(?:\b(?:abs|round|min|max|sqrt)\b|[-+.(]|\d)(?:\b(?:abs|round|min|max|sqrt)\b|[-+*/%().0-9\s,])*)"
    r"(?<=\d|\))\s*(?<![=!<>])=(?!=)\s*"
    r"(?P<rhs>[-+]?(?:\d+(?:\.\d+)?|\.\d+))"
    r"(?![A-Za-z0-9_]|\.\d)"
)


@dataclass(frozen=True)
class MathResult:
    expression: str
    ok: bool
    value: Number | None
    value_str: str
    error: str | None = None


@dataclass(frozen=True)
class MathDiscrepancy:
    step_index: int
    text: str
    expected: Number
    claimed: Number


@dataclass(frozen=True)
class MathCheckResult:
    verified: bool
    expected: Number | None
    claimed: Number | None
    discrepancies: list[MathDiscrepancy]
    corrected_text: str
    mode: str


@dataclass(frozen=True)
class LinearSystemResult:
    ok: bool
    status: str
    variables: list[str]
    solutions: dict[str, Number]
    formatted: str
    error: str | None = None


@dataclass(frozen=True)
class MathQueryResult:
    ok: bool
    kind: str
    parts: list[dict[str, Any]]
    summary: str
    primary_value: str | None = None
    error: str | None = None


def _parse_literal(token: str) -> Number:
    return int(token) if "." not in token else Fraction(token)


def _normalize_number(val: Number) -> Number:
    if isinstance(val, Fraction) and val.denominator == 1:
        return int(val.numerator)
    return val


def _format_number(val: Number) -> str:
    norm = _normalize_number(val)
    if isinstance(norm, int):
        return str(norm)
    if isinstance(norm, Fraction):
        d = norm.denominator
        while d % 2 == 0:
            d //= 2
        while d % 5 == 0:
            d //= 5
        if d == 1:
            return format(norm.numerator / norm.denominator, "g") if abs(float(norm)) >= 1e12 else _exact_decimal_str(norm)
        return str(norm)
    return f"{norm:.12g}"


def _exact_decimal_str(frac: Fraction) -> str:
    sign = "-" if frac < 0 else ""
    num = abs(frac.numerator)
    den = frac.denominator
    integer_part, rem = divmod(num, den)
    if rem == 0:
        return f"{sign}{integer_part}"
    digits: list[str] = []
    while rem:
        rem *= 10
        q, rem = divmod(rem, den)
        digits.append(str(q))
    return f"{sign}{integer_part}.{''.join(digits)}"


def _numbers_equal(left: Number, right: Number) -> bool:
    if not isinstance(left, float) and not isinstance(right, float):
        return Fraction(left) == Fraction(right)
    lf, rf = float(left), float(right)
    return math.isfinite(lf) and math.isfinite(rf) and math.isclose(lf, rf, rel_tol=1e-9, abs_tol=1e-9)


def _check_magnitude(val: Number) -> None:
    if isinstance(val, int):
        if val.bit_length() > MAX_BIT_LENGTH:
            raise ValueError("Integer magnitude exceeds safety limit")
    elif isinstance(val, Fraction):
        if val.numerator.bit_length() > MAX_BIT_LENGTH or val.denominator.bit_length() > MAX_BIT_LENGTH:
            raise ValueError("Fraction magnitude exceeds safety limit")
    elif isinstance(val, float) and not math.isfinite(val):
        raise ValueError("Non-finite float result")


def _safe_sqrt(val: Number) -> Number:
    if val < 0:
        raise ValueError("Square root of negative number")
    if isinstance(val, (int, Fraction)):
        frac = Fraction(val)
        n_root = math.isqrt(frac.numerator)
        d_root = math.isqrt(frac.denominator)
        if n_root * n_root == frac.numerator and d_root * d_root == frac.denominator:
            return _normalize_number(Fraction(n_root, d_root))
    return math.sqrt(float(val))


def _safe_pow(base: Number, exp: Number) -> Number:
    if abs(exp) > MAX_EXPONENT:
        raise ValueError(f"Exponent {exp} exceeds maximum allowed {MAX_EXPONENT}")
    if isinstance(base, Fraction) and isinstance(exp, int):
        if abs(base.numerator) > 1 and abs(exp) * base.numerator.bit_length() > MAX_BIT_LENGTH:
            raise ValueError("Exponentiation magnitude exceeds safety limit")
        if abs(base.denominator) > 1 and abs(exp) * base.denominator.bit_length() > MAX_BIT_LENGTH:
            raise ValueError("Exponentiation magnitude exceeds safety limit")
        if base == 0 and exp < 0:
            raise ZeroDivisionError("0.0 cannot be raised to a negative power")
        return base ** exp
    result = float(base) ** float(exp)
    if not math.isfinite(result):
        raise OverflowError("Exponentiation overflowed float range")
    return result


class MathVerifier:
    """Pure-Python AST numeric evaluator and arithmetic reasoning verifier."""

    def _eval_node(self, node: ast.AST, counter: list[int]) -> Number:
        counter[0] += 1
        if counter[0] > MAX_AST_NODES:
            raise ValueError("Expression exceeds maximum AST node budget")

        if isinstance(node, ast.Expression):
            return self._eval_node(node.body, counter)

        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Disallowed literal: {val!r}")
            if isinstance(val, float):
                if not math.isfinite(val):
                    raise ValueError("Non-finite float literal")
                res: Number = Fraction(str(val))
            else:
                res = Fraction(val)
            _check_magnitude(res)
            return res

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand, counter)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, counter)
            right = self._eval_node(node.right, counter)
            if isinstance(node.op, ast.Pow):
                exp_val: Number = (
                    int(right.numerator)
                    if isinstance(right, Fraction) and right.denominator == 1
                    else right
                )
                out = _safe_pow(left, exp_val)
                _check_magnitude(out)
                return out
            op_fn = _BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("Division by zero")
            if isinstance(left, float) or isinstance(right, float):
                out = op_fn(float(left), float(right))
            else:
                out = op_fn(Fraction(left), Fraction(right))
            _check_magnitude(out)
            return out

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct allowlisted function calls are allowed")
            if node.keywords:
                raise ValueError("Keyword arguments are not allowed in math expressions")
            fn_name = node.func.id
            if fn_name not in {"abs", "round", "min", "max", "sqrt"}:
                raise ValueError(f"Disallowed function: {fn_name!r}")
            args = [self._eval_node(arg, counter) for arg in node.args]
            if fn_name == "abs":
                if len(args) != 1:
                    raise ValueError("abs() takes exactly 1 argument")
                return abs(args[0])
            if fn_name == "sqrt":
                if len(args) != 1:
                    raise ValueError("sqrt() takes exactly 1 argument")
                return _safe_sqrt(args[0])
            if fn_name == "round":
                if len(args) == 1:
                    return round(args[0])
                if len(args) == 2:
                    nd = args[1]
                    if not (isinstance(nd, (int, Fraction)) and Fraction(nd).denominator == 1):
                        raise ValueError("round() ndigits must be an integer")
                    nd_int = int(Fraction(nd).numerator)
                    if abs(nd_int) > 20:
                        raise ValueError("round() ndigits out of safe bounds")
                    return round(args[0], nd_int)
                raise ValueError("round() takes 1 or 2 arguments")
            if fn_name in {"min", "max"}:
                if not args:
                    raise ValueError(f"{fn_name}() requires at least 1 argument")
                return min(args) if fn_name == "min" else max(args)

        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    def evaluate_expression(self, expr: str) -> MathResult:
        """Deterministically evaluate a pure arithmetic expression via AST allowlist."""
        if not isinstance(expr, str) or not expr.strip():
            return MathResult(expression=str(expr), ok=False, value=None, value_str="", error="Empty expression")
        stripped = expr.strip()
        if len(stripped) > MAX_EXPR_LENGTH:
            return MathResult(
                expression=stripped,
                ok=False,
                value=None,
                value_str="",
                error=f"Expression exceeds maximum length ({MAX_EXPR_LENGTH})",
            )
        try:
            tree = ast.parse(stripped, mode="eval")
            raw_val = self._eval_node(tree, [0])
            norm = _normalize_number(raw_val)
            return MathResult(
                expression=stripped,
                ok=True,
                value=norm,
                value_str=_format_number(norm),
                error=None,
            )
        except Exception as exc:
            return MathResult(
                expression=stripped,
                ok=False,
                value=None,
                value_str="",
                error=str(exc),
            )

    @staticmethod
    def _apply_replacements(text: str, replacements: list[tuple[int, int, str]]) -> str:
        updated = text
        for start, end, new_str in sorted(replacements, key=lambda item: item[0], reverse=True):
            updated = updated[:start] + new_str + updated[end:]
        return updated

    def _verify_step_chain(self, text: str) -> MathCheckResult | None:
        sentences: list[tuple[int, str]] = []
        cursor = 0
        for match in re.finditer(r"(?:\.(?!\d)|[!?;\n])+", text):
            seg = text[cursor : match.start()]
            if seg.strip():
                sentences.append((cursor, seg))
            cursor = match.end()
        if cursor < len(text) and text[cursor:].strip():
            sentences.append((cursor, text[cursor:]))

        current: Number | None = None
        step_seen = False
        claimed_final: Number | None = None
        discrepancies: list[MathDiscrepancy] = []
        replacements: list[tuple[int, int, str]] = []

        for idx, (offset, seg) in enumerate(sentences):
            if m_start := _START_RE.search(seg):
                current = Fraction(_parse_literal(m_start.group("val")))
                continue

            if current is not None:
                op_match = None
                op_kind = ""
                for kind, pattern in (
                    ("add", _ADD_RE),
                    ("sub", _SUB_RE),
                    ("mul", _MUL_RE),
                    ("div", _DIV_RE),
                ):
                    if m := pattern.search(seg):
                        op_match = m
                        op_kind = kind
                        break

                if op_match is not None:
                    step_seen = True
                    val = Fraction(_parse_literal(op_match.group("val")))
                    target_str = op_match.group("target")
                    if target_str is not None:
                        target_val = Fraction(_parse_literal(target_str))
                        if not _numbers_equal(current, target_val):
                            s, e = op_match.span("target")
                            discrepancies.append(
                                MathDiscrepancy(idx, seg.strip(), _normalize_number(current), _normalize_number(target_val))
                            )
                            replacements.append((offset + s, offset + e, _format_number(current)))

                    if op_kind == "add":
                        current = current + val
                    elif op_kind == "sub":
                        current = current - val
                    elif op_kind == "mul":
                        current = current * val
                    elif op_kind == "div":
                        if val == 0:
                            return MathCheckResult(
                                verified=False,
                                expected=None,
                                claimed=None,
                                discrepancies=[MathDiscrepancy(idx, seg.strip(), 0, 0)],
                                corrected_text=text,
                                mode="step_chain",
                            )
                        current = current / val

                    claimed_step_str = op_match.group("claimed")
                    if claimed_step_str is not None:
                        step_claimed = Fraction(_parse_literal(claimed_step_str))
                        if not _numbers_equal(current, step_claimed):
                            s, e = op_match.span("claimed")
                            discrepancies.append(
                                MathDiscrepancy(idx, seg.strip(), _normalize_number(current), _normalize_number(step_claimed))
                            )
                            replacements.append((offset + s, offset + e, _format_number(current)))
                    continue

            if current is not None and step_seen:
                if m_conc := _CONCLUSION_RE.search(seg):
                    claimed_final = Fraction(_parse_literal(m_conc.group("claimed")))
                    if not _numbers_equal(current, claimed_final):
                        s, e = m_conc.span("claimed")
                        discrepancies.append(
                            MathDiscrepancy(idx, seg.strip(), _normalize_number(current), _normalize_number(claimed_final))
                        )
                        replacements.append((offset + s, offset + e, _format_number(current)))

        if current is None or not step_seen:
            return None

        norm_expected = _normalize_number(current)
        norm_claimed = _normalize_number(claimed_final) if claimed_final is not None else norm_expected
        corrected = self._apply_replacements(text, replacements) if replacements else text
        return MathCheckResult(
            verified=len(discrepancies) == 0,
            expected=norm_expected,
            claimed=norm_claimed,
            discrepancies=discrepancies,
            corrected_text=corrected,
            mode="step_chain",
        )

    def verify_reasoning_text(self, text: str) -> MathCheckResult:
        """Verify either sequential English step chains or inline arithmetic equations."""
        if not isinstance(text, str) or not text.strip():
            return MathCheckResult(
                verified=True,
                expected=None,
                claimed=None,
                discrepancies=[],
                corrected_text=text if isinstance(text, str) else "",
                mode="none",
            )

        chain_res = self._verify_step_chain(text)
        if chain_res is not None:
            return chain_res

        discrepancies: list[MathDiscrepancy] = []
        replacements: list[tuple[int, int, str]] = []
        last_expected: Number | None = None
        last_claimed: Number | None = None
        found_inline = False

        for idx, match in enumerate(_INLINE_EQ_RE.finditer(text)):
            lhs_raw = match.group("lhs").strip()
            rhs_raw = match.group("rhs").strip()
            res = self.evaluate_expression(lhs_raw)
            if not res.ok or res.value is None:
                continue
            found_inline = True
            rhs_val = _normalize_number(_parse_literal(rhs_raw))
            last_expected = res.value
            last_claimed = rhs_val
            if not _numbers_equal(res.value, rhs_val):
                discrepancies.append(
                    MathDiscrepancy(idx, match.group(0).strip(), res.value, rhs_val)
                )
                s, e = match.span("rhs")
                replacements.append((s, e, _format_number(res.value)))

        if not found_inline:
            bare = self.evaluate_expression(text)
            if bare.ok:
                return MathCheckResult(
                    verified=True,
                    expected=bare.value,
                    claimed=bare.value,
                    discrepancies=[],
                    corrected_text=text,
                    mode="expression",
                )
            return MathCheckResult(
                verified=True,
                expected=None,
                claimed=None,
                discrepancies=[],
                corrected_text=text,
                mode="none",
            )

        corrected = self._apply_replacements(text, replacements) if replacements else text
        return MathCheckResult(
            verified=len(discrepancies) == 0,
            expected=last_expected,
            claimed=last_claimed,
            discrepancies=discrepancies,
            corrected_text=corrected,
            mode="inline_equation",
        )

    @staticmethod
    def _preprocess_linear_side(side: str) -> str:
        s = side.strip().replace("\u2212", "-").replace("\u2013", "-").replace("\u00d7", "*").replace("\u00f7", "/")
        s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
        s = re.sub(r"(\d|\))\s*\(", r"\1*(", s)
        s = re.sub(r"(\d|\))\s*([a-zA-Z])(?![a-zA-Z])", r"\1*\2", s)
        return s

    def _ast_to_linear(self, node: ast.AST, counter: list[int]) -> dict[str, Fraction]:
        counter[0] += 1
        if counter[0] > MAX_AST_NODES:
            raise ValueError("Equation exceeds AST node budget")
        if isinstance(node, ast.Expression):
            return self._ast_to_linear(node.body, counter)
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Unsupported constant: {val!r}")
            c = Fraction(val) if isinstance(val, int) else Fraction(str(val))
            _check_magnitude(c)
            return {"_const": c}
        if isinstance(node, ast.Name):
            if len(node.id) != 1 or not node.id.isalpha():
                raise ValueError(f"Unsupported symbol: {node.id!r}")
            return {node.id: Fraction(1)}
        if isinstance(node, ast.UnaryOp):
            inner = self._ast_to_linear(node.operand, counter)
            if isinstance(node.op, ast.UAdd):
                return inner
            if isinstance(node.op, ast.USub):
                return {k: -v for k, v in inner.items()}
            raise ValueError("Unsupported unary operator")
        if isinstance(node, ast.BinOp):
            left = self._ast_to_linear(node.left, counter)
            right = self._ast_to_linear(node.right, counter)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                sign = 1 if isinstance(node.op, ast.Add) else -1
                out = dict(left)
                for k, v in right.items():
                    out[k] = out.get(k, Fraction(0)) + sign * v
                    _check_magnitude(out[k])
                return out
            l_vars = [k for k, v in left.items() if k != "_const" and v != 0]
            r_vars = [k for k, v in right.items() if k != "_const" and v != 0]
            if isinstance(node.op, ast.Mult):
                if l_vars and r_vars:
                    raise ValueError("Nonlinear variable multiplication")
                scale = right.get("_const", Fraction(0)) if not r_vars else left.get("_const", Fraction(0))
                base = left if not r_vars else right
                return {k: v * scale for k, v in base.items()}
            if isinstance(node.op, ast.Div):
                if r_vars:
                    raise ValueError("Division by variable is not linear")
                div = right.get("_const", Fraction(0))
                if div == 0:
                    raise ZeroDivisionError("Division by zero in equation")
                return {k: v / div for k, v in left.items()}
            raise ValueError("Unsupported nonlinear operator")
        raise ValueError("Unsupported AST node in linear equation")

    def solve_linear_system(self, equations: list[str]) -> LinearSystemResult:
        """Solve 1-to-N linear equations exactly using rational Fraction Gaussian elimination."""
        if not equations or len(equations) > 16:
            return LinearSystemResult(False, "invalid", [], {}, "", "Provide 1 to 16 equations.")

        parsed_rows: list[dict[str, Fraction]] = []
        var_set: set[str] = set()
        try:
            for eq in equations:
                if not isinstance(eq, str) or eq.count("=") != 1:
                    raise ValueError(f"Expected single '=' in equation: {eq!r}")
                lhs_raw, rhs_raw = eq.split("=", 1)
                lhs_d = self._ast_to_linear(ast.parse(self._preprocess_linear_side(lhs_raw), mode="eval"), [0])
                rhs_d = self._ast_to_linear(ast.parse(self._preprocess_linear_side(rhs_raw), mode="eval"), [0])
                diff: dict[str, Fraction] = dict(lhs_d)
                for k, v in rhs_d.items():
                    diff[k] = diff.get(k, Fraction(0)) - v
                for k, v in diff.items():
                    if k != "_const" and v != 0:
                        var_set.add(k)
                parsed_rows.append(diff)
        except Exception as exc:
            return LinearSystemResult(False, "invalid", [], {}, "", str(exc))

        vars_list = sorted(var_set)
        n_vars = len(vars_list)
        if n_vars == 0 or n_vars > 8:
            return LinearSystemResult(False, "invalid", [], {}, "", "No valid variables found (supports 1 to 8 variables).")

        matrix: list[list[Fraction]] = [
            [row.get(v, Fraction(0)) for v in vars_list] + [-row.get("_const", Fraction(0))]
            for row in parsed_rows
        ]
        n_rows = len(matrix)
        pivot_row = 0
        for col in range(n_vars):
            piv = next((r for r in range(pivot_row, n_rows) if matrix[r][col] != 0), None)
            if piv is None:
                continue
            matrix[pivot_row], matrix[piv] = matrix[piv], matrix[pivot_row]
            piv_val = matrix[pivot_row][col]
            matrix[pivot_row] = [val / piv_val for val in matrix[pivot_row]]
            for r in range(n_rows):
                if r != pivot_row and matrix[r][col] != 0:
                    factor = matrix[r][col]
                    matrix[r] = [matrix[r][c] - factor * matrix[pivot_row][c] for c in range(n_vars + 1)]
            pivot_row += 1

        for r in range(n_rows):
            if all(matrix[r][c] == 0 for c in range(n_vars)) and matrix[r][n_vars] != 0:
                return LinearSystemResult(True, "no_solution", vars_list, {}, "No solution (inconsistent system).")

        if pivot_row < n_vars:
            return LinearSystemResult(True, "infinite_solutions", vars_list, {}, "Infinitely many solutions.")

        solutions: dict[str, Number] = {}
        for i, v in enumerate(vars_list):
            val = _normalize_number(matrix[i][n_vars])
            _check_magnitude(val)
            solutions[v] = val
        formatted = ", ".join(f"{v} = {_format_number(solutions[v])}" for v in vars_list)
        return LinearSystemResult(True, "unique", vars_list, solutions, formatted)

    def solve_math_query(self, text: str) -> MathQueryResult:
        """Solve pure arithmetic, NL arithmetic, linear equation systems, or compound math locally."""
        if not isinstance(text, str) or not text.strip():
            return MathQueryResult(False, "none", [], "", error="Empty query")

        clean = re.sub(r"^(?:hey|hi|hello)?\s*(?:jarvis|friday)[,:\s]*", "", text.strip(), flags=re.IGNORECASE)
        clean = clean.replace("\u2212", "-").replace("\u2013", "-").replace("\u00d7", "*").replace("\u00f7", "/")
        clean = re.sub(r"(?<=\d),(?=\d{3}\b)", "", clean)

        # 1. Split candidate clauses cleanly around separators and keep only valid linear equations
        sep_pat = re.compile(
            r"(?:[,;\n?!]|\b(?:and|then|solve|find|calculate|compute|evaluate|where|with|for)\b|\.(?!\d))",
            re.IGNORECASE,
        )
        boundaries = [0]
        for sm in sep_pat.finditer(clean):
            boundaries.extend([sm.start(), sm.end()])
        boundaries.append(len(clean))

        equations: list[str] = []
        eq_spans: list[tuple[int, int]] = []
        for idx in range(0, len(boundaries) - 1, 2):
            s_idx, e_idx = boundaries[idx], boundaries[idx + 1]
            cand = clean[s_idx:e_idx].strip()
            if "=" in cand and re.search(r"(?<![a-zA-Z])[a-zA-Z](?![a-zA-Z])", cand):
                test_lin = self.solve_linear_system([cand])
                if test_lin.ok:
                    equations.append(cand)
                    eq_spans.append((s_idx, e_idx))

        rem = self._apply_replacements(clean, [(s, e, " ") for s, e in eq_spans])

        # 2. Extract natural-language arithmetic clauses from remaining text
        num_r = r"[-+]?\d+(?:\.\d+)?"
        nl_exprs: list[str] = []
        nl_spans: list[tuple[int, int]] = []
        nl_patterns: list[tuple[str, Callable[[re.Match[str]], str]]] = [
            (rf"(?:the\s+)?product\s+of\s+({num_r}(?:\s*(?:,|and)\s*{num_r})+)", lambda m: " * ".join(re.findall(num_r, m.group(1)))),
            (rf"(?:the\s+)?sum\s+of\s+({num_r}(?:\s*(?:,|and)\s*{num_r})+)", lambda m: " + ".join(re.findall(num_r, m.group(1)))),
            (rf"(?:the\s+)?difference\s+(?:of|between)\s+({num_r})\s+and\s+({num_r})", lambda m: f"{m.group(1)} - {m.group(2)}"),
            (rf"(?:the\s+)?quotient\s+of\s+({num_r})\s+and\s+({num_r})", lambda m: f"{m.group(1)} / {m.group(2)}"),
            (rf"(?:the\s+)?square\s+root\s+of\s+({num_r})", lambda m: f"sqrt({m.group(1)})"),
            (rf"\bmultiply\s+({num_r})\s+by\s+({num_r})", lambda m: f"{m.group(1)} * {m.group(2)}"),
            (rf"\bdivide\s+({num_r})\s+by\s+({num_r})", lambda m: f"{m.group(1)} / {m.group(2)}"),
            (rf"\bsubtract\s+({num_r})\s+from\s+({num_r})", lambda m: f"{m.group(2)} - {m.group(1)}"),
            (rf"\badd\s+({num_r})\s+(?:and|to)\s+({num_r})", lambda m: f"{m.group(1)} + {m.group(2)}"),
        ]
        for pat_str, builder in nl_patterns:
            for m in re.finditer(pat_str, rem, re.IGNORECASE):
                nl_exprs.append(builder(m))
                nl_spans.append(m.span())

        rem_sym = self._apply_replacements(rem, [(s, e, " ") for s, e in nl_spans])
        rem_sym = re.sub(
            r"\b(?:what(?:'s|\s+is)|the\s+(?:value|result|answer)\s+of|calculate|compute|evaluate|solve|find|and|then)\b",
            " ",
            rem_sym,
            flags=re.IGNORECASE,
        )
        rem_sym = re.sub(r"(?<=\d|\))\s+plus\s+(?=[-+.(]|\d)", " + ", rem_sym, flags=re.IGNORECASE)
        rem_sym = re.sub(r"(?<=\d|\))\s+minus\s+(?=[-+.(]|\d)", " - ", rem_sym, flags=re.IGNORECASE)
        rem_sym = re.sub(r"(?<=\d|\))\s+(?:times|multiplied\s+by)\s+(?=[-+.(]|\d)", " * ", rem_sym, flags=re.IGNORECASE)
        rem_sym = re.sub(r"(?<=\d|\))\s+divided\s+by\s+(?=[-+.(]|\d)", " / ", rem_sym, flags=re.IGNORECASE)
        rem_sym = re.sub(r"(?<=\d|\))\s+mod(?:ulo)?\s+(?=[-+.(]|\d)", " % ", rem_sym, flags=re.IGNORECASE)
        rem_sym_clean = " ".join(rem_sym.strip(" ,;?.!").split())

        arith_exprs = list(nl_exprs)
        if rem_sym_clean and re.search(r"[+\-*/%]|\bsqrt\s*\(|\b(?:abs|round|min|max)\s*\(", rem_sym_clean, re.IGNORECASE):
            cand_res = self.evaluate_expression(rem_sym_clean)
            if cand_res.ok:
                arith_exprs.append(rem_sym_clean)

        parts: list[dict[str, Any]] = []
        summaries: list[str] = []
        first_error: str | None = None

        for expr in arith_exprs:
            ev = self.evaluate_expression(expr)
            if ev.ok:
                parts.append({"type": "arithmetic", "expression": ev.expression, "result": ev.value_str})
                summaries.append(f"{ev.expression} equals {ev.value_str}")
            elif not first_error:
                first_error = ev.error

        if equations:
            lin = self.solve_linear_system(equations)
            if lin.ok:
                lin_text = lin.formatted.rstrip(".")
                parts.append({"type": "linear_system", "equations": equations, "status": lin.status, "solutions": {k: _format_number(v) for k, v in lin.solutions.items()}, "result": lin_text})
                summaries.append(lin_text)
            elif not first_error:
                first_error = lin.error

        if not parts:
            chk = self.verify_reasoning_text(clean)
            if chk.mode in ("step_chain", "inline_equation") and chk.expected is not None:
                val_s = _format_number(chk.expected)
                summ = chk.corrected_text if not chk.verified else f"Verified: {clean} (equals {val_s})."
                return MathQueryResult(True, "arithmetic", [{"type": "arithmetic", "expression": clean, "result": val_s}], summ, primary_value=val_s)
            return MathQueryResult(False, "none", [], "", error=first_error or "No valid mathematical expression or equation found.")

        kind = "compound" if len(parts) > 1 else parts[0]["type"]
        summary = f"{'; '.join(summaries)}."
        primary = parts[0]["result"] if len(parts) == 1 else summary
        return MathQueryResult(True, kind, parts, summary, primary_value=primary)
