"""Generate induction VCs for arbitrary loop heads, keeping reachable witnesses separate."""

from dataclasses import replace

from pycparser import c_ast as C

from c_ir import Value
from c_objects import cast, scalar
from c_relations import propose, sides, stride
from c_ri import infer, rhs
from frontend import Unknown


class UnsupportedInduction(Unknown):
    """A bounded translation can still be useful for this loop."""


def walk(n):
    if n is not None:
        yield n
        for _, child in n.children():
            yield from walk(child)


def eligible(f, n, s):
    if f.loops == "bounded":
        return False
    if f.loops == "induct":
        return True
    # Retain exact unrolling for small fixed loops.
    init = n.init if isinstance(n, C.For) else None
    for t in (*walk(n.cond), *walk(init)):
        if isinstance(t, C.FuncCall):
            return True
        if isinstance(t, C.ID):
            v = s.env.get(t.name)
            if isinstance(v, Value) and v.ref is not None and f.g.literal(v.ref) is None:
                return True
        if (
            isinstance(t, C.Constant)
            and t.value.rstrip("uU").isdigit()
            and int(t.value.rstrip("uU")) > 128
        ):
            return True
    return False


def write_set(n, s):
    writes = {}
    for tree in (n.stmt, n.next if isinstance(n, C.For) else None):
        for t in walk(tree):
            if isinstance(t, C.Assignment):
                target = t.lvalue
            elif isinstance(t, C.UnaryOp) and t.op in ("p++", "p--", "++", "--"):
                target = t.expr
            else:
                continue
            if not isinstance(target, C.ID):
                raise UnsupportedInduction("induction requires direct scalar updates")
            if target.name in s.env:
                v = s.env[target.name]
                if not isinstance(v, Value) or v.ref is None or not isinstance(v.kind, str):
                    raise UnsupportedInduction("induction needs initialized mutable scalars")
                writes.setdefault(target.name, []).append(t)
    return writes


def parity(t, name, bit):
    if isinstance(t, C.ID) and t.name == name:
        return bit
    if isinstance(t, C.Constant) and t.value.rstrip("uU").isdigit():
        return int(t.value.rstrip("uU")) & 1
    if isinstance(t, C.BinaryOp):
        a, b = parity(t.left, name, bit), parity(t.right, name, bit)
        if t.op in ("*", "&") and 0 in (a, b):
            return 0
        if t.op == "|" and 1 in (a, b):
            return 1
        if a is not None and b is not None:
            if t.op in ("+", "-", "^"):
                return a ^ b
            if t.op in ("*", "&"):
                return a & b
            if t.op == "|":
                return a | b
    return None


def preserves(t, name, bit):
    if not isinstance(t, C.Assignment):
        return False
    p = parity(t.rvalue, name, bit)
    return (
        (t.op in ("+=", "-=") and p == 0) or (t.op == "*=" and p == 1) or (t.op == "=" and p == bit)
    )


def lower(f, n, s):
    g = f.g
    isfor = isinstance(n, C.For)
    outer = tuple(s.env)
    entry = replace(s, env=s.env.copy())
    if isfor:
        (entry,) = f.run(n.init, entry)
    changed = write_set(n, entry)
    relations = propose(f, n, entry, changed)
    model, discovery = infer(f, n, entry, changed)
    control = {t.name for t in walk(n.cond) if isinstance(t, C.ID)}
    env = entry.env.copy()
    index = len(f.induction)
    eqs, low, seen = [], {}, {}
    for key, updates in changed.items():
        v = entry.env[key]
        seed = g.literal(v.ref)
        candidate = f.infer and key not in control and not model
        if (
            candidate
            and v in seen
            and not (
                f.relations
                and stride(updates)
                and stride(changed[seen[v]])
                and stride(updates) != stride(changed[seen[v]])
            )
        ):
            other = seen[v]
            eqs.append((key, other))
            env[key] = env[other]
            continue
        if candidate:
            seen[v] = key
        fresh = cast(g, g.var(f"@loop{index}.{key}", v.kind), v.kind)
        if candidate and seed is not None and all(preserves(t, key, seed & 1) for t in updates):
            low[key] = seed & 1
            # Parameterize all words of the correct parity, modulo 2^32.
            fresh = cast(
                g,
                Value(g.node("+", g.node("*", fresh.ref, g.num(2)), g.num(seed & 1)), v.kind),
                v.kind,
            )
        env[key] = fresh

    def affine_sides(state):
        # Only independent columns occur on the right, so substitution is simultaneous.
        refs = {name: state[name].ref for row in model.values() for name in row["terms"]}
        return [(k, rhs(g, row, refs)) for k, row in model.items()]

    if model:
        g.ri_active = True
        for key, ref in affine_sides(env):
            env[key] = Value(ref, env[key].kind)

    def invariant(state, phase):
        for key, ref in affine_sides(state.env):
            f.check("invariant", state.path, "ri-" + phase, state.env[key].ref, ref, n)
        for r in relations:
            a, b = sides(g, r, state.env, entry.env)
            f.check("invariant", state.path, phase, a, b, n)
        for x, y in eqs:
            f.check("invariant", state.path, phase, state.env[x].ref, state.env[y].ref, n)
        for key, b in low.items():
            f.check(
                "invariant", state.path, phase, g.node("&", state.env[key].ref, g.one), g.num(b), n
            )

    f.induction.append(
        {
            "function": f.stack[-1],
            "line": n.coord.line,
            "modified": sorted(changed),
            "equalities": eqs,
            "parity": low,
            "relations": relations,
            "discovery": discovery,
            "scope": "all finite prefixes",
        }
    )
    invariant(entry, "base")
    head = replace(entry, env=env)
    for r in relations:
        a, b = sides(g, r, env, entry.env)
        head.path = g.guard(head.path, g.node("==", a, b), True)
        if head.path is None:
            return []
    cond = scalar(f.eval(n.cond, head)).ref if n.cond is not None else g.one
    leave = g.guard(head.path, cond, False)
    enter = g.guard(head.path, cond, True)
    out = [] if leave is None else [replace(head, path=leave)]
    if enter is not None:
        step = replace(head, path=enter, env=head.env.copy())
        for st in f.run(n.stmt, step, True):
            if st.signal in ("break", "return"):
                out.append(st if st.signal == "return" else replace(st, signal=""))
                continue
            st = replace(st, signal="")
            for nxt in f.run(n.next, st) if isfor else [st]:
                invariant(nxt, "step")
    return [replace(t, env={k: t.env[k] for k in outer}) for t in out]
