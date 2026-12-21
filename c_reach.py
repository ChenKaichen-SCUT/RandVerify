"""Strict adapter for SV-COMP's unreach-call loop harness. No benchmark rewrites."""

import re

from pycparser import c_ast as C
from pycparser.c_generator import CGenerator

from frontend import Unknown

# Only this assertion wrapper can be replaced with its checked condition.
WRAPPER = "void __VERIFIER_assert(int cond){if(!cond){ERROR:{reach_error();abort();}}return;}"


def validate_harness(ast):
    if (
        len([node for node in ast.ext if isinstance(node, C.FuncDef) and node.decl.name == "main"])
        != 1
    ):
        raise Unknown("expected one main in the SV-COMP translation unit")
    kept = []
    seen = set()
    for node in ast.ext:
        if isinstance(node, C.FuncDef):
            key = node.decl.name
            if key == "reach_error":
                # The property stops at the call. Its implementation does not execute.
                seen.add(key)
                continue
            if key == "__VERIFIER_assert":
                normalized = re.sub(r"\s+", "", CGenerator().visit(node))
                if normalized.replace("!(cond)", "!cond") != WRAPPER.replace(" ", ""):
                    raise Unknown("unsupported assertion wrapper")
                seen.add(key)
                continue
        if (
            isinstance(node, C.Decl)
            and isinstance(node.type, C.FuncDecl)
            and node.name in ("__assert_fail", "abort", "reach_error")
        ):
            if node.name == "reach_error":
                seen.add(node.name)
            continue
        kept.append(node)
    if "reach_error" not in seen:
        raise Unknown("missing reach_error target")
    ast.ext = kept
    return "__VERIFIER_assert" in seen


def check_call(f, n, s):
    from c_objects import scalar

    if not isinstance(n.name, C.ID) or n.name.name not in ("reach_error", "__VERIFIER_assert"):
        return False
    if n.name.name in s.env:
        raise Unknown("shadowed property function")
    args = n.args.exprs if n.args else []
    path = s.path
    if n.name.name == "__VERIFIER_assert" and len(args) == 1 and f.assert_wrapper:
        v = scalar(f.eval(args[0], s)).ref
        path = f.g.guard(path, v, False)
    elif n.name.name != "reach_error" or args:
        raise Unknown("unexpected property call")
    f.check("reach", path, "reach_error", f.g.zero, f.g.zero, n)
    return True
