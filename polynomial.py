"""Deterministic sparse polynomial baseline, with b*b = b for Boolean variables."""
from collections import Counter
from engine import Unknown, bounded, report_witness


def insert(poly, term, amount):
    value = bounded(poly.get(term, 0) + amount)
    if value:
        poly[term] = value
    else:
        poly.pop(term, None)


def make_witness(p, poly):
    # Set a minimum-cardinality guard monomial true; all other nonzero guard
    # monomials have an extra variable and vanish.
    yes = min((mask for mask, _ in poly), key=int.bit_count)
    terms = {key: c for (mask, key), c in poly.items() if mask == yes}
    data = [0] * len(p.inputs)
    # A nonzero polynomial of degree d in x, with coefficients in a polynomial
    # ring over the integers, cannot vanish at every point of 0,...,d.
    for index in sorted({i for term in terms for i in term}):
        if not any(index in term for term in terms):
            continue
        degree = max(t.count(index) for t in terms)
        for value in range(degree + 1):
            reduced = {}
            for term, c in terms.items():
                insert(reduced, tuple(i for i in term if i != index), c * value**term.count(index))
            if reduced:
                terms = reduced
                data[index] = value
                break
        else:
            raise Unknown("could not recover a polynomial witness")
    return report_witness(p, data, yes)


def arithmetic_slice(p, goals):
    """Predicate operands are restored only if a condition needs SMT."""
    todo = [a.root for a in goals]
    live = set()
    while todo:
        idx = todo.pop()
        if idx in live:
            continue
        live.add(idx)
        node = p.nodes[idx]
        if node.op not in ("num", "in"):
            todo.extend((node.a, node.b))
    return sorted(live)


def coefficients(p, goals, limit, live):
    """Obtain coefficients, dropping a node after its last use."""
    used = Counter(a.root for a in goals)
    for idx in live:
        n = p.nodes[idx]
        if n.op not in ("num", "in"):
            used[n.a] += 1
            used[n.b] += 1
    terms = {}
    steps = 0
    largest = 0
    for idx in live:
        node = p.nodes[idx]
        if node.degree > 256:
            raise Unknown("high-degree sparse expansion")
        if node.op == "in":
            out = {(0, (node.a,)): 1}
        elif node.op == "num":
            out = {(0, ()): node.a} if node.a else {}
        else:
            a, b = terms[node.a], terms[node.b]
            steps += len(a) * len(b) if node.op == "*" else len(a) + len(b)
            if steps > limit:
                raise Unknown("sparse polynomial work budget exceeded")
            if node.op in ("+", "-"):
                out = a.copy()
                for term, c in b.items():
                    insert(out, term, c if node.op == "+" else -c)
            elif node.op == "if":
                out = {}
                for (mask, powers), c in a.items():
                    insert(out, (mask | node.bit, powers), c)
                for (mask, powers), c in b.items():
                    if not mask & node.bit:
                        insert(out, (mask, powers), c)
                        insert(out, (mask | node.bit, powers), -c)
            else:
                out = {}
                for (s, left), c in a.items():
                    for (t, right), d in b.items():
                        insert(out, (s | t, tuple(sorted(left + right))), c * d)
            for ref in (node.a, node.b):
                used[ref] -= 1
                if not used[ref]:
                    terms.pop(ref)
        largest = max(largest, len(out))
        if used[idx]:
            terms[idx] = out
    stats = {"mode": "expand", "term_work": steps, "max_terms": largest}
    pending = []
    for a in goals:
        if terms[a.root]:
            if p.nodes[a.root].flags >> len(p.flags):
                pending.append(a)
                continue
            return {**stats, **make_witness(p, terms[a.root])}, []
    return stats, pending


def expand(p, limit=500_000, timeout_ms=5000):
    stats, pending = coefficients(p, p.obligations, limit, range(len(p.nodes)))
    if "verdict" in stats:
        return stats
    if pending:
        from engine import exact
        return {**stats, **exact(p, timeout_ms, pending), "mode": "expand+smt",
                "refined": len(pending)}
    return {**stats, "verdict": "VALID"}


def auto(p, bits=64, seed=None, limit=500_000, timeout_ms=5000):
    """Choose from circuit shape alone. No trials or seed selection on the target."""
    from engine import probabilistic, exact
    width = max(((p.nodes[n.a].flags & p.nodes[n.b].flags).bit_count()
                 for n in p.nodes if n.op == "*"), default=0)
    order = ("expand", "all") if width >= 6 else ("all", "expand")
    meta = {"policy": "auto", "max_product_overlap": width, "fallbacks": []}
    for mode in order:
        try:
            if mode == "expand":
                return {**meta, **expand(p, limit, timeout_ms)}
            return {**meta, **probabilistic(p, bits=bits, seed=seed, limit=limit,
                                           timeout_ms=timeout_ms)}
        except Unknown as exc:
            meta["fallbacks"].append(f"{mode}: {exc}")
    return {**meta, **exact(p, timeout_ms)}
