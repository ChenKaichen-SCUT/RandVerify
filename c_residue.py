"""Independent candidate discovery and proof for nonzero words without a guard."""

import secrets
from fractions import Fraction
from itertools import product

from c_ir import MASK, machine
from c_proof import POLY, arith, expand, lifted

LOW = POLY | {"&", "|", "^", "~"}


def equalities(g, path):
    # Necessary conditions only. Do not assume that a full-width inequality
    # or a disequality remains true after truncation.
    todo = list(path)
    seen = set()
    while todo:
        i, b = todo.pop()
        if (i, b) in seen:
            continue
        seen.add((i, b))
        op, args = g.nodes[i]
        if op == "!":
            todo.append((args[0], not b))
        elif (b and op == "&&") or (not b and op == "||"):
            todo.extend((x, b) for x in args)
        elif (b and op == "==") or (not b and op == "!="):
            yield args
        elif not b:
            yield i, g.zero


def cone(g, roots):
    live, atoms = set(), set()
    todo = list(roots)
    while todo:
        i = todo.pop()
        if i in live:
            continue
        live.add(i)
        if len(live) > 96:
            return None
        op, args = g.nodes[i]
        if op in LOW:
            todo.extend(args)
        elif op != "num":
            atoms.add(i)
        if len(atoms) > 4:
            return None
    return live, atoms


def exclude(g, root, path):
    """Enumerate a sound low-bit overapproximation. A failure is inconclusive."""
    section = cone(g, [root])
    if not section:
        return None
    live, atoms = section
    constraints = []
    for pair in equalities(g, path):
        extra = cone(g, pair)
        if extra and extra[1] <= atoms and len(live | extra[0]) <= 96:
            live |= extra[0]
            constraints.append(pair)
    order = sorted(live - atoms)
    names = sorted(atoms)
    for bits in (1, 2, 3, 4, 6, 8):
        if bits * len(names) > 10:
            break
        m = 1 << bits
        possible = set()
        for assignment in product(range(m), repeat=len(names)):
            values = dict(zip(names, assignment))
            for i in order:
                op, args = g.nodes[i]
                x = args[0] if op == "num" else machine(op, [values[j] for j in args])
                values[i] = x & (m - 1)
            if any(values[a] != values[b] for a, b in constraints):
                continue
            residue = values[root]
            if not residue:
                break
            possible.add(residue)
        else:
            return {
                "modulus": m,
                "residues": sorted(possible),
                "atoms": len(atoms),
                "equalities": len(constraints),
            }
    return None


def bounded(v):
    if abs(v).bit_length() > 65536:
        raise OverflowError
    return v


def evaluate(g, data, point):
    values = {}
    for i in data:
        op, args = g.nodes[i]
        if op in POLY:
            values[i] = bounded(arith(op, values[args[0]], values[args[1]]))
        elif op == "num":
            values[i] = args[0]
        else:
            values[i] = point.get(i, 0)
    return values


def discover(g, d, data, atoms):
    """Reverse differentiation proposes support. No correctness relies on these draws."""
    active = set()
    for trial in range(3):
        if trial == 2 and active:
            break
        values = evaluate(g, data, {i: secrets.randbits(5) if trial < 2 else 1 for i in atoms})
        adj = {d: 1}
        for i in reversed(data):
            a = adj.get(i, 0)
            if not a:
                continue
            op, args = g.nodes[i]
            if op in POLY:
                l, r = args
                adj[l] = bounded(adj.get(l, 0) + a * (values[r] if op == "*" else 1))
                adj[r] = bounded(
                    adj.get(r, 0) + a * (values[l] if op == "*" else (-1 if op == "-" else 1))
                )
            elif op != "num":
                active.add(i)
    if not 1 <= len(active) <= 4:
        return None

    def v(point):
        return evaluate(g, data, point)[d]

    c = v({})
    terms = {(): c}
    plus = {}
    for i in sorted(active):
        plus[i] = v({i: 1})
        minus = v({i: -1})
        terms[i,] = (plus[i] - minus) // 2
        terms[i, i] = (plus[i] + minus - 2 * c) // 2
    for i in active:
        for j in active:
            if i < j:
                terms[i, j] = v({i: 1, j: 1}) - plus[i] - plus[j] + c
    return {k: v for k, v in terms.items() if v}


def word_graph(g, terms):
    total = g.zero
    for key, coeff in terms.items():
        if not coeff & MASK:
            continue
        item = g.num(coeff)
        for i in key:
            item = g.node("*", item, i)
        total = g.node("+", total, item)
    return total


def candidate_value(terms, point):
    total = 0
    for key, coeff in terms.items():
        value = coeff
        for i in key:
            value *= point[i]
        total += value
    return bounded(total)


def residues(g, solved, delta, deterministic, term_budget, *, attempted=None):
    records = {}
    pending = []
    stats = {"checks": records}
    for k, c in enumerate(g.checks):
        if c.kind != "zero" or k in solved:
            continue
        proof = exclude(g, c.b, c.path)
        if proof:
            solved[k] = "residue"
            records[k + 1] = proof
            continue
        if len(pending) >= 64:
            continue
        try:
            data = lifted(g, [c.b])
            if len(data) > 5000 or data[c.b][2] < 2:
                continue
            cap = term_budget if deterministic else min(term_budget, 2 * len(data))
            form, work = expand(g, data, {}, cap, extract=c.b)
            stats["sparse_work"] = stats.get("sparse_work", 0) + work
            if form is not None:
                if len(form) <= 15 and all(len(key) <= 2 for key in form):
                    proof = exclude(g, word_graph(g, form), c.path)
                    if proof:
                        solved[k] = "sparse-residue"
                        records[k + 1] = proof
                continue
            if deterministic:
                continue
            atoms = [i for i in data if g.nodes[i][0] not in POLY | {"num"}]
            terms = discover(g, c.b, data, atoms)
            if not terms:
                continue
            if data[c.b][1] != sum(terms.values()):
                continue
            proof = exclude(g, word_graph(g, terms), c.path)
            if proof:
                pending.append((k, c.b, data, atoms, terms, proof))
        except (OverflowError, OSError):
            continue
    if not pending:
        return stats
    # Freeze all hypotheses before drawing fresh coordinates.
    degree = sum(max(2, data[d][2]) for _, d, data, *_ in pending)
    bits = ((degree * delta.denominator + delta.numerator - 1) // delta.numerator - 1).bit_length()
    if bits > 4096:
        return stats
    if attempted is not None:
        attempted.update(row[0] for row in pending)
    stats.update(
        candidates=len(pending),
        degree_sum=degree,
        bits_per_coordinate=bits,
        joint_bound=str(Fraction(degree, 1 << bits)),
    )
    for k, d, data, atoms, terms, proof in pending:
        try:
            point = {i: secrets.randbits(bits) for i in atoms}
            if evaluate(g, data, point)[d] != candidate_value(terms, point):
                continue
        except (OverflowError, OSError):
            continue
        solved[k] = "pit-residue"
        proof["quadratic"] = [
            {"coeff_mod_2_32": c & MASK, "factors": list(a)} for a, c in terms.items()
        ]
        records[k + 1] = proof
    return stats
