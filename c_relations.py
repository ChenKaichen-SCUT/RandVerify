"""Candidate generation only. Every predicate needs initiation and preservation VCs."""

from itertools import combinations

from pycparser import c_ast as C

from c_ir import MASK


def stride(changes):
    if len(changes) != 1:
        return None
    t = changes[0]
    if isinstance(t, C.UnaryOp):
        return 1 if "+" in t.op else -1
    if t.op not in ("+=", "-=") or not isinstance(t.rvalue, C.Constant):
        return None
    token = t.rvalue.value.rstrip("uU")
    if not token.isdecimal():
        return None
    return int(token, 8 if token.startswith("0") else 10) * (1 if t.op == "+=" else -1)


def propose(f, loop, entry, changed):
    """Relations are predicates at a cutpoint, not assignments to live C objects."""
    g = f.g
    relations = []
    if not f.infer or not f.relations:
        return relations
    top = loop.stmt.block_items or [] if isinstance(loop.stmt, C.Compound) else [loop.stmt]
    if isinstance(loop, C.For):
        top = [*top, loop.next]
    steps = {k: stride(v) if v[0] in top else None for k, v in changed.items()}
    values = entry.env
    const = {k: g.literal(values[k].ref) for k in changed}
    # dx * (y - y0) = dy * (x - x0), including non-invertible even coefficients.
    for x, y in combinations(changed, 2):
        a, b = steps[x], steps[y]
        if a and b and (a != b or values[x] != values[y]):
            relations.append(("affine", x, y, a, b))
        if len(relations) >= 12:
            break
    for x, step in steps.items():
        c = const[x]
        if c is not None and step and step % 4 == 0:
            m = min(abs(step) & -abs(step), 1 << 16)
            relations.append(("residue", x, m, c % m))
    cond = loop.cond
    if (
        isinstance(cond, C.BinaryOp)
        and cond.op == "<"
        and isinstance(cond.left, C.ID)
        and isinstance(cond.right, C.ID)
    ):
        i, n = cond.left.name, cond.right.name
        if (
            steps.get(i) == 1
            and const[i] == 0
            and n not in changed
            and i in values
            and n in values
            and values[i].kind == "u"
            and values[n].kind in ("u", "u8", "u16")
        ):
            relations.append(("le", i, n))
            # Bounded summation under a narrow loop limit. Prove that the last
            # summand fits in the sum and bound the accumulated value by M*i.
            for k, updates in changed.items():
                if len(updates) != 1 or const[k] != 0 or values[k].kind != "u":
                    continue
                t = updates[0]
                if not (
                    isinstance(t, C.Assignment) and t.op == "+=" and isinstance(t.rvalue, C.ID)
                ):
                    continue
                v = t.rvalue.name
                if v in changed and values[v].kind in ("u8", "u16") and const[v] == 0:
                    m = (1 << int(values[v].kind[1:])) - 1
                    relations.extend([("le", v, k), ("scaled_le", k, i, m)])
    # An initially constant word updated only in a guarded block may stay fixed.
    if isinstance(loop.stmt, C.Compound):
        for stmt in loop.stmt.block_items or []:
            if isinstance(stmt, C.If) and isinstance(stmt.cond, C.BinaryOp):
                lhs = stmt.cond.left
                if (
                    stmt.cond.op == "!="
                    and isinstance(lhs, C.ID)
                    and const.get(lhs.name) is not None
                ):
                    relations.append(("constant", lhs.name, const[lhs.name]))
    return relations[:32]


def sides(g, r, env, initial):
    """Return two words required to be equal. Relations use word arithmetic."""
    op, x, y, *params = r
    a = env[x].ref
    if op == "constant":
        return a, g.num(y)
    if op == "residue":
        return g.node("&", a, g.num(y - 1)), g.num(params[0])
    b = env[y].ref
    if op == "affine":
        sx, sy = params
        da = g.node("-", a, initial[x].ref)
        db = g.node("-", b, initial[y].ref)
        return g.node("*", g.num(sy & MASK), da), g.node("*", g.num(sx & MASK), db)
    if op == "scaled_le":
        b = g.node("*", g.num(params[0]), b)
    return g.node("u<=", a, b), g.one
