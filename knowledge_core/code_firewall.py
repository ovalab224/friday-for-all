"""Phase 6B.2 Layer 1-2: AST code firewall and static undefined-name analysis."""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass

ALLOWED_MODULES = frozenset(
    {
        "math",
        "fractions",
        "decimal",
        "statistics",
        "itertools",
        "functools",
        "collections",
        "re",
        "json",
        "dataclasses",
        "typing",
        "heapq",
        "bisect",
        "string",
        "random",
        "datetime",
        "enum",
    }
)

EXPLICIT_BLOCKED_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "http",
        "urllib",
        "ctypes",
        "importlib",
        "pathlib",
        "multiprocessing",
        "threading",
        "asyncio",
        "signal",
        "pty",
        "fcntl",
        "winreg",
        "tempfile",
        "glob",
        "pickle",
        "marshal",
        "inspect",
        "builtins",
        "io",
        "code",
        "codecs",
    }
)

BLOCKED_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
    }
)

BLOCKED_ATTR_METHODS = frozenset(
    {"rm", "rmtree", "unlink", "rmdir", "system", "popen", "spawn", "execv", "execl", "fork"}
)

BLOCKED_DUNDERS = frozenset(
    {
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__closure__",
        "__dict__",
        "__mro__",
        "__bases__",
        "__class__",
        "__import__",
        "__loader__",
        "__spec__",
    }
)

_SAFE_BUILTIN_NAMES = (
    frozenset(dir(builtins))
    - BLOCKED_CALLS
    - frozenset({"open", "quit", "exit", "help", "copyright", "credits", "license"})
)


@dataclass(frozen=True)
class FirewallReport:
    allowed: bool
    syntax_ok: bool
    violations: list[str]
    undefined_names: list[str]


def _extract_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _extract_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _extract_target_names(target.value, out)


def _extract_pattern_names(pattern: ast.AST, out: set[str]) -> None:
    if isinstance(pattern, ast.MatchAs):
        if pattern.name:
            out.add(pattern.name)
        if pattern.pattern is not None:
            _extract_pattern_names(pattern.pattern, out)
    elif isinstance(pattern, ast.MatchStar):
        if pattern.name:
            out.add(pattern.name)
    elif isinstance(pattern, ast.MatchMapping):
        if pattern.rest:
            out.add(pattern.rest)
        for p in pattern.patterns:
            _extract_pattern_names(p, out)
    elif isinstance(pattern, ast.MatchSequence):
        for p in pattern.patterns:
            _extract_pattern_names(p, out)
    elif isinstance(pattern, ast.MatchClass):
        for p in pattern.patterns:
            _extract_pattern_names(p, out)
        for p in pattern.kwd_patterns:
            _extract_pattern_names(p, out)
    elif isinstance(pattern, ast.MatchOr):
        for p in pattern.patterns:
            _extract_pattern_names(p, out)


def _extract_arg_names(args: ast.arguments) -> set[str]:
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _collect_scope_bindings(stmts: list[ast.stmt]) -> set[str]:
    """Collect symbols bound inside the current lexical block without descending into inner defs/classes."""
    bound: set[str] = set()
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            continue
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
            continue
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
            continue
        if isinstance(node, ast.Assign):
            for t in node.targets:
                _extract_target_names(t, bound)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            _extract_target_names(node.target, bound)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _extract_target_names(node.target, bound)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _extract_target_names(item.optional_vars, bound)
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                bound.add(node.name)
        elif isinstance(node, ast.NamedExpr):
            bound.add(node.target.id)
        elif isinstance(node, ast.Match):
            for case in node.cases:
                _extract_pattern_names(case.pattern, bound)
        elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):
            bound.add(node.name.id)

        for child in ast.iter_child_nodes(node):
            stack.append(child)
    return bound


class _FirewallWalker:
    """Walks Python AST validating security policies and undefined variable references."""

    def __init__(
        self,
        *,
        allowed_modules: frozenset[str],
        allow_readonly_open: bool,
        extra_builtins: set[str] | frozenset[str] | list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.allowed_modules = allowed_modules
        self.allow_readonly_open = allow_readonly_open
        base_builtins = (
            _SAFE_BUILTIN_NAMES | frozenset({"open"})
            if allow_readonly_open
            else _SAFE_BUILTIN_NAMES
        )
        cleaned_extra = (
            (frozenset(extra_builtins) - BLOCKED_CALLS - {"open"})
            if extra_builtins
            else frozenset()
        )
        self.safe_builtins = base_builtins | cleaned_extra
        self.violations: list[str] = []
        self.undefined_names: list[str] = []
        self._seen_undef: set[str] = set()

    def _add_violation(self, msg: str) -> None:
        if msg not in self.violations:
            self.violations.append(msg)

    def _add_undefined(self, name: str) -> None:
        if name not in self._seen_undef:
            self._seen_undef.add(name)
            self.undefined_names.append(name)

    def _check_import_name(self, module_name: str, *, line: int) -> None:
        root = module_name.split(".")[0]
        if module_name in EXPLICIT_BLOCKED_MODULES or root in EXPLICIT_BLOCKED_MODULES:
            self._add_violation(f"Line {line}: blocked import '{module_name}'")
        elif root not in self.allowed_modules:
            self._add_violation(
                f"Line {line}: import '{module_name}' is outside allowlisted stdlib modules"
            )

    def _check_open_call(self, node: ast.Call) -> None:
        if not self.allow_readonly_open:
            self._add_violation(f"Line {node.lineno}: blocked builtin call 'open'")
            return
        mode_node: ast.AST | None = node.args[1] if len(node.args) >= 2 else None
        for kw in node.keywords:
            if kw.arg == "mode":
                mode_node = kw.value
        if mode_node is None:
            return
        if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
            mode = mode_node.value
            if any(ch in mode for ch in ("w", "a", "x", "+")) or "r" not in mode:
                self._add_violation(
                    f"Line {node.lineno}: open() restricted to read-only modes, got {mode!r}"
                )
        else:
            self._add_violation(
                f"Line {node.lineno}: open() mode must be a static read-only string literal"
            )

    def _check_attr_reflection_call(self, node: ast.Call, fn_name: str) -> None:
        attr_node: ast.AST | None = node.args[1] if len(node.args) >= 2 else None
        for kw in node.keywords:
            if kw.arg == "name":
                attr_node = kw.value
        if attr_node is None:
            return
        if isinstance(attr_node, ast.Constant) and isinstance(attr_node.value, str):
            if "__" in attr_node.value:
                self._add_violation(
                    f"Line {node.lineno}: blocked dunder {fn_name}(..., {attr_node.value!r})"
                )
        else:
            self._add_violation(
                f"Line {node.lineno}: {fn_name}() requires a static non-dunder string attribute name"
            )

    def check_module(self, tree: ast.Module) -> None:
        module_bound = _collect_scope_bindings(tree.body)
        deferred_env = self.safe_builtins | module_bound
        sequential_env = set(self.safe_builtins) | {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        self._visit_block(
            tree.body,
            local_env=sequential_env,
            enclosing_for_defs=deferred_env,
            is_module=True,
        )

    def _visit_block(
        self,
        stmts: list[ast.stmt],
        *,
        local_env: set[str],
        enclosing_for_defs: set[str],
        is_module: bool = False,
    ) -> None:
        for stmt in stmts:
            self._visit_stmt(
                stmt,
                local_env=local_env,
                enclosing_for_defs=enclosing_for_defs,
                is_module=is_module,
            )

    def _visit_stmt(
        self,
        node: ast.stmt,
        *,
        local_env: set[str],
        enclosing_for_defs: set[str],
        is_module: bool = False,
    ) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                self._check_import_name(alias.name, line=node.lineno)
                local_env.add(alias.asname or alias.name.split(".")[0])
            return

        if isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                self._add_violation(f"Line {node.lineno}: relative imports are blocked")
            else:
                self._check_import_name(node.module, line=node.lineno)
            for alias in node.names:
                if alias.name == "*":
                    self._add_violation(f"Line {node.lineno}: wildcard star imports are blocked")
                else:
                    local_env.add(alias.asname or alias.name)
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            local_env.add(node.name)
            for dec in node.decorator_list:
                self._visit_expr(dec, env=local_env, target_assign_env=local_env)
            for dflt in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
                self._visit_expr(dflt, env=local_env, target_assign_env=local_env)
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if arg.annotation is not None:
                    self._visit_expr(arg.annotation, env=local_env, target_assign_env=local_env)
            if node.returns is not None:
                self._visit_expr(node.returns, env=local_env, target_assign_env=local_env)

            fn_bound = _collect_scope_bindings(node.body)
            fn_args = _extract_arg_names(node.args)
            inner_start = set(enclosing_for_defs) | set(local_env) | fn_args
            fn_deferred = inner_start | fn_bound
            inner_defs = {
                s.name
                for s in node.body
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            self._visit_block(
                node.body,
                local_env=inner_start | inner_defs,
                enclosing_for_defs=fn_deferred,
            )
            return

        if isinstance(node, ast.ClassDef):
            local_env.add(node.name)
            for dec in node.decorator_list:
                self._visit_expr(dec, env=local_env, target_assign_env=local_env)
            for base in node.bases:
                self._visit_expr(base, env=local_env, target_assign_env=local_env)
            for kw in node.keywords:
                self._visit_expr(kw.value, env=local_env, target_assign_env=local_env)

            class_bound = _collect_scope_bindings(node.body)
            class_local = set(local_env) | class_bound
            self._visit_block(
                node.body,
                local_env=class_local,
                enclosing_for_defs=enclosing_for_defs,
            )
            return

        if isinstance(node, ast.Assign):
            self._visit_expr(node.value, env=local_env, target_assign_env=local_env)
            for t in node.targets:
                self._visit_target(t, env=local_env)
            return

        if isinstance(node, ast.AugAssign):
            self._visit_expr(node.value, env=local_env, target_assign_env=local_env)
            self._visit_target(node.target, env=local_env, check_load=True)
            return

        if isinstance(node, ast.AnnAssign):
            self._visit_expr(node.annotation, env=local_env, target_assign_env=local_env)
            if node.value is not None:
                self._visit_expr(node.value, env=local_env, target_assign_env=local_env)
            if isinstance(node.target, ast.Name):
                local_env.add(node.target.id)
            else:
                self._visit_target(node.target, env=local_env)
            return

        if isinstance(node, (ast.For, ast.AsyncFor)):
            self._visit_expr(node.iter, env=local_env, target_assign_env=local_env)
            self._visit_target(node.target, env=local_env)
            self._visit_block(node.body, local_env=local_env, enclosing_for_defs=enclosing_for_defs)
            self._visit_block(node.orelse, local_env=local_env, enclosing_for_defs=enclosing_for_defs)
            return

        if isinstance(node, ast.While):
            self._visit_expr(node.test, env=local_env, target_assign_env=local_env)
            self._visit_block(node.body, local_env=local_env, enclosing_for_defs=enclosing_for_defs)
            self._visit_block(node.orelse, local_env=local_env, enclosing_for_defs=enclosing_for_defs)
            return

        if isinstance(node, ast.If):
            self._visit_expr(node.test, env=local_env, target_assign_env=local_env)
            self._visit_block(node.body, local_env=local_env, enclosing_for_defs=enclosing_for_defs)
            self._visit_block(node.orelse, local_env=local_env, enclosing_for_defs=enclosing_for_defs)
            return

        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                self._visit_expr(item.context_expr, env=local_env, target_assign_env=local_env)
                if item.optional_vars is not None:
                    self._visit_target(item.optional_vars, env=local_env)
            self._visit_block(node.body, local_env=local_env, enclosing_for_defs=enclosing_for_defs)
            return

        if isinstance(node, ast.Try):
            self._visit_block(node.body, local_env=local_env, enclosing_for_defs=enclosing_for_defs)
            for handler in node.handlers:
                if handler.type is not None:
                    self._visit_expr(handler.type, env=local_env, target_assign_env=local_env)
                if handler.name:
                    local_env.add(handler.name)
                self._visit_block(handler.body, local_env=local_env, enclosing_for_defs=enclosing_for_defs)
            self._visit_block(node.orelse, local_env=local_env, enclosing_for_defs=enclosing_for_defs)
            self._visit_block(node.finalbody, local_env=local_env, enclosing_for_defs=enclosing_for_defs)
            return

        if isinstance(node, ast.Match):
            self._visit_expr(node.subject, env=local_env, target_assign_env=local_env)
            for case in node.cases:
                _extract_pattern_names(case.pattern, local_env)
                if case.guard is not None:
                    self._visit_expr(case.guard, env=local_env, target_assign_env=local_env)
                self._visit_block(case.body, local_env=local_env, enclosing_for_defs=enclosing_for_defs)
            return

        if isinstance(node, (ast.Global, ast.Nonlocal)):
            local_env.update(node.names)
            return

        if hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):
            local_env.add(node.name.id)
            self._visit_expr(node.value, env=local_env, target_assign_env=local_env)
            return

        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self._visit_expr(child, env=local_env, target_assign_env=local_env)

    def _visit_target(
        self,
        target: ast.AST,
        *,
        env: set[str],
        check_load: bool = False,
    ) -> None:
        if isinstance(target, ast.Name):
            if check_load and target.id not in env:
                self._add_undefined(target.id)
            env.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._visit_target(elt, env=env, check_load=check_load)
        elif isinstance(target, ast.Starred):
            self._visit_target(target.value, env=env, check_load=check_load)
        elif isinstance(target, (ast.Attribute, ast.Subscript)):
            self._visit_expr(target, env=env, target_assign_env=env, check_attr_only=True)

    def _visit_expr(
        self,
        node: ast.AST,
        *,
        env: set[str],
        target_assign_env: set[str],
        check_attr_only: bool = False,
    ) -> None:
        if isinstance(node, ast.Name):
            if not check_attr_only and node.id in BLOCKED_CALLS:
                self._add_violation(f"Line {node.lineno}: reference to blocked builtin '{node.id}'")
            elif not check_attr_only and node.id == "open" and not self.allow_readonly_open:
                self._add_violation(f"Line {node.lineno}: reference to blocked builtin 'open'")
            elif isinstance(node.ctx, ast.Load) and node.id not in env:
                self._add_undefined(node.id)
            return

        if isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_DUNDERS:
                self._add_violation(f"Line {node.lineno}: blocked dunder attribute '{node.attr}'")
            if (
                node.attr == "remove"
                and isinstance(node.value, ast.Name)
                and node.value.id in {"os", "shutil", "pathlib"}
            ):
                self._add_violation(
                    f"Line {node.lineno}: blocked destructive call '{node.value.id}.remove'"
                )
            self._visit_expr(node.value, env=env, target_assign_env=target_assign_env)
            return

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn = node.func.id
                if fn in BLOCKED_CALLS:
                    self._add_violation(f"Line {node.lineno}: blocked call '{fn}()'")
                elif fn == "open":
                    self._check_open_call(node)
                elif fn in {"getattr", "setattr", "delattr"}:
                    self._check_attr_reflection_call(node, fn)
                elif fn not in env:
                    self._add_undefined(fn)
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in BLOCKED_ATTR_METHODS:
                    self._add_violation(
                        f"Line {node.lineno}: blocked destructive method '.{node.func.attr}()'"
                    )
                self._visit_expr(node.func, env=env, target_assign_env=target_assign_env)
            else:
                self._visit_expr(node.func, env=env, target_assign_env=target_assign_env)

            for arg in node.args:
                self._visit_expr(arg, env=env, target_assign_env=target_assign_env)
            for kw in node.keywords:
                self._visit_expr(kw.value, env=env, target_assign_env=target_assign_env)
            return

        if isinstance(node, ast.Lambda):
            for dflt in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
                self._visit_expr(dflt, env=env, target_assign_env=target_assign_env)
            lam_env = set(env) | _extract_arg_names(node.args)
            self._visit_expr(node.body, env=lam_env, target_assign_env=lam_env)
            return

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_env = set(env)
            for idx, gen in enumerate(node.generators):
                iter_env = env if idx == 0 else comp_env
                self._visit_expr(gen.iter, env=iter_env, target_assign_env=target_assign_env)
                self._visit_target(gen.target, env=comp_env)
                for cond in gen.ifs:
                    self._visit_expr(cond, env=comp_env, target_assign_env=target_assign_env)
            if isinstance(node, ast.DictComp):
                self._visit_expr(node.key, env=comp_env, target_assign_env=target_assign_env)
                self._visit_expr(node.value, env=comp_env, target_assign_env=target_assign_env)
            else:
                self._visit_expr(node.elt, env=comp_env, target_assign_env=target_assign_env)
            return

        if isinstance(node, ast.NamedExpr):
            self._visit_expr(node.value, env=env, target_assign_env=target_assign_env)
            env.add(node.target.id)
            target_assign_env.add(node.target.id)
            return

        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self._visit_expr(child, env=env, target_assign_env=target_assign_env)
            elif isinstance(child, ast.slice if hasattr(ast, "slice") else tuple()):
                for sub in ast.iter_child_nodes(child):
                    if isinstance(sub, ast.expr):
                        self._visit_expr(sub, env=env, target_assign_env=target_assign_env)
            elif isinstance(child, ast.keyword):
                self._visit_expr(child.value, env=env, target_assign_env=target_assign_env)


class CodeFirewall:
    """Static AST security firewall and undefined-name verifier for application-layer restricted execution."""

    def __init__(
        self,
        *,
        allowed_modules: frozenset[str] = ALLOWED_MODULES,
        allow_readonly_open: bool = False,
    ) -> None:
        self.allowed_modules = allowed_modules
        self.allow_readonly_open = allow_readonly_open

    def check_code(
        self,
        source: str,
        *,
        extra_builtins: set[str] | frozenset[str] | list[str] | tuple[str, ...] | None = None,
    ) -> FirewallReport:
        """Analyze Python source code statically before allowing application-layer restricted execution."""
        if not isinstance(source, str) or not source.strip():
            return FirewallReport(
                allowed=False,
                syntax_ok=False,
                violations=["Empty source code"],
                undefined_names=[],
            )
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            msg = f"SyntaxError at line {exc.lineno}: {exc.msg}"
            return FirewallReport(
                allowed=False,
                syntax_ok=False,
                violations=[msg],
                undefined_names=[],
            )

        walker = _FirewallWalker(
            allowed_modules=self.allowed_modules,
            allow_readonly_open=self.allow_readonly_open,
            extra_builtins=extra_builtins,
        )
        walker.check_module(tree)
        allowed = len(walker.violations) == 0 and len(walker.undefined_names) == 0
        return FirewallReport(
            allowed=allowed,
            syntax_ok=True,
            violations=walker.violations,
            undefined_names=walker.undefined_names,
        )
