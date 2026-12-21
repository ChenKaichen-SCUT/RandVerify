"""Guarded nonzero proofs by exact or independently checked affine relations.

A frozen row a*D = b*H with b odd suffices when H is known nonzero.
The lift is over Z. A reverse pass computes every coefficient of one
random linear combination of rows, including the constant coefficient.
"""

import secrets
from collections import Counter, defaultdict
from fractions import Fraction
from math import gcd

from c_ir import signed
from c_proof import facts
from c_residue import equalities
from frontend import Unknown


def leaves(g, root, path):
    """Split a conditional without mixing assumptions from different arms."""
    work = [(root, path)]
    pieces = []
    while work:
        d, guards = work.pop()
        if guards is None:
            continue
        op, args = g.nodes[d]
        if op != "?":
            pieces.append((d, guards))
        else:
            cond, yes, no = args
            work.append((yes, g.guard(guards, cond, True)))
            work.append((no, g.guard(guards, cond, False)))
        if len(work) + len(pieces) > 32:
            return [(root, path)]
    return pieces


def context(g, path):
    nz = facts(g, path)
    original = nz.copy()
    # Equality edges are valid only in this exact branch context.
    adjacent = defaultdict(list)
    for a, b in equalities(g, path):
        for x, y in ((a, b), (b, a)):
            adjacent[x].append(y)
            if g.literal(x):
                nz.add(x)
    todo = list(nz)
    while todo:
        i = todo.pop()
        for j in adjacent.get(i, ()):
            if j not in nz:
                nz.add(j)
                todo.append(j)
    return nz, original


def terms(g, i):
    op, args = g.nodes[i]
    if op in ("+", "-"):
        return ((args[0], 1), (args[1], 1 if op == "+" else -1))
    if op == "*":
        for x, y in (args, args[::-1]):
            k = g.literal(x)
            if k is not None:
                return ((y, signed(k)),)
    return ()


def cone(g, roots):
    graph = {}
    todo = list(roots)
    while todo:
        i = todo.pop()
        if i in graph:
            continue
        graph[i] = terms(g, i)
        todo.extend(x for x, _ in graph[i])
    return {i: graph[i] for i in sorted(graph)}


def scale(d, h):
    """For a nonzero coordinate return the primitive ratio a D = b H."""
    if not d or not h:
        return None
    common = gcd(d, h)
    a, b = h // common, d // common
    if not b & 1:
        return None
    if a < 0:
        a, b = -a, -b
    return a, b


def limit(n):
    if n.bit_length() > 8192:
        raise OverflowError("affine coefficient budget")
    return n


class TooDense(Exception):
    pass


def exact_rows(g, graph, jobs, budget, report):
    """Exact reference. A sparse map indexed by independent words plus -1 for the constant."""
    forms = {}
    work = 0
    for i, edges in graph.items():
        if not edges:
            c = g.literal(i)
            forms[i] = {i: 1} if c is None else ({-1: signed(c)} if c else {})
            continue
        value = {}
        for j, k in edges:
            work += len(forms[j])
            if work > budget:
                report["exact_work"] = work
                raise TooDense
            for atom, coefficient in forms[j].items():
                v = limit(value.get(atom, 0) + k * coefficient)
                if v:
                    value[atom] = v
                else:
                    value.pop(atom, None)
        forms[i] = value
    selected = {}
    for goal, (d, guards) in jobs.items():
        lhs = forms[d]
        if not lhs:
            continue
        key = next(iter(lhs))
        for h in guards:
            rhs = forms[h]
            if len(lhs) != len(rhs):
                continue
            pair = scale(lhs[key], rhs.get(key))
            if pair:
                a, b = pair
                work += len(lhs)
                if work > budget:
                    report["exact_work"] = work
                    raise TooDense
                if all(a * v == b * rhs.get(t, 0) for t, v in lhs.items()):
                    selected[goal] = (d, h, a, b)
                    break
    report["exact_work"] = work
    return selected


def probe(g, graph):
    values = {}
    for i, edges in graph.items():
        if edges:
            values[i] = limit(sum(k * values[j] for j, k in edges))
        else:
            c = g.literal(i)
            values[i] = secrets.randbits(24) if c is None else signed(c)
    return values


def propose(g, graph, jobs):
    # These random draws help find candidates only. No proof relies on them.
    p, q = probe(g, graph), probe(g, graph)
    selected = {}
    for goal, (d, guards) in jobs.items():
        for h in guards:
            pair = scale(p[d], p[h])
            if pair is None:
                pair = scale(q[d], q[h])
            if pair:
                a, b = pair
                if a * p[d] == b * p[h] and a * q[d] == b * q[h]:
                    selected[goal] = (d, h, a, b)
                    break
    return selected


def reverse_check(g, graph, rows, bits):
    """One fresh weight per distinct row. Success checks all leaf coefficients."""
    adj = defaultdict(int)
    for d, h, a, b in rows:
        if not b & 1:
            return False
        w = secrets.randbits(bits)
        adj[d] += a * w
        adj[h] -= b * w
    constant = 0
    for i in reversed(graph):
        v = limit(adj[i])
        if not v:
            continue
        if graph[i]:
            for j, k in graph[i]:
                adj[j] += v * k
        else:
            c = g.literal(i)
            if c is None:
                return False
            constant += v * signed(c)
    return constant == 0


def prove(g, delta, policy="auto", term_budget=200000, explain=False, skip=(), attempted=None):
    if policy not in ("auto", "random", "exact", "off"):
        raise Unknown("invalid affine batch policy")
    info = {"policy": policy, "goals": 0, "random_rows": 0}
    if policy == "off":
        return {}, info
    pending = defaultdict(set)
    jobs = {}
    cached = {}
    cheap = set()
    for k, c in enumerate(g.checks):
        if k in skip or c.kind != "zero" or g.literal(c.b) is not None:
            continue
        if not c.path and g.nodes[c.b][0] != "?":
            continue
        parts = leaves(g, c.b, c.path)
        already = False
        for j, (d, path) in enumerate(parts):
            if g.literal(d):
                continue
            if path not in cached:
                cached[path] = context(g, path)
            guards, original = cached[path]
            if d == c.b and d in original:
                already = True
                break
            if d in guards:
                continue
            goal = k, j
            pending[k].add(goal)
            if not guards or d == g.zero:
                continue
            choices = tuple(h for h in sorted(guards, reverse=True) if g.literal(h) is None)[:64]
            if choices:
                jobs[goal] = (d, choices)
        if not already and k not in pending:
            cheap.add(k)
    solved = {k: "flow-guard" for k in cheap}
    info.update(goals=len(jobs), guarded=len(cheap), contexts=len(cached))
    if not jobs:
        return solved, info
    graph = cone(g, (i for d, hs in jobs.values() for i in (d, *hs)))
    info["nodes"] = len(graph)
    selected = {}
    probabilistic = False
    try:
        if policy != "random":
            budget = (
                term_budget if policy == "exact" else min(term_budget, 6 * (len(graph) + len(jobs)))
            )
            try:
                selected = exact_rows(g, graph, jobs, budget, info)
            except TooDense:
                info["exact_exhausted"] = True
                if policy == "exact":
                    return solved, info
                policy = "random"
        if policy == "random":
            candidates = propose(g, graph, jobs)
            rows = tuple(dict.fromkeys(candidates.values()))
            if not rows:
                return solved, info
            bits = ((delta.denominator - 1) // delta.numerator).bit_length()
            if bits > 4096:
                return solved, info
            info.update(
                random_rows=len(rows), weight_bits=bits, joint_bound=str(Fraction(1, 1 << bits))
            )
            if attempted is not None:
                attempted.update(k for k, _ in candidates)
            if not reverse_check(g, graph, rows, bits):
                info["rejected"] = True
                return solved, info
            probabilistic = True
            selected = candidates
    except (OverflowError, OSError):
        info["fallback"] = "coefficient budget or random source unavailable"
        return solved, info
    used = {}
    for k, goals in pending.items():
        if goals.issubset(selected):
            solved[k] = "batch-affine" if probabilistic else "exact-affine"
            if explain:
                used[k + 1] = [list(selected[goal]) for goal in sorted(goals)]
    if explain:
        info["rows_by_obligation"] = used
    info["proved"] = dict(Counter(solved.values()))
    return solved, info
