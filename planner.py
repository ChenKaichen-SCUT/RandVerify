"""Value-independent work probes for adaptive semantic decomposition."""
from collections import Counter
from heapq import heappop, heappush

from engine import Evaluator
from frontend import Unknown
from polynomial import coefficients


def components(p, goals):
    """Group equalities sharing a non-leaf arithmetic node, ignoring SMT edges."""
    roots = {}
    todo = []
    parent = list(range(len(goals)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for j, goal in enumerate(goals):
        todo.append((goal.root, j))
        while todo:
            i, owner = todo.pop()
            node = p.nodes[i]
            if node.op in ("num", "in"):
                continue
            if i in roots:
                parent[find(owner)] = find(roots[i])
                continue
            roots[i] = owner
            todo.extend(((node.a, owner), (node.b, owner)))
    parts = {}
    for j, goal in enumerate(goals):
        items, live = parts.setdefault(find(j), ([], set()))
        items.append(goal)
        live.add(goal.root)
    for i, owner in roots.items():
        n = p.nodes[i]
        parts[find(owner)][1].update((i, n.a, n.b))
    for items, live in parts.values():
        yield items, sorted(live)


def affine_zero(p, root, budget):
    """Prove zero by linear cancellation and synchronous branch elimination.

    An unsuccessful match is inconclusive. Repeated expansion is work-capped.
    """
    nodes = p.nodes
    visits = 0

    def literal(i):
        n = nodes[i]
        if n.op == "num":
            return n.a
        if n.op == "-" and nodes[n.a].op == nodes[n.b].op == "num":
            return nodes[n.a].a - nodes[n.b].a
        return None

    def normal(pairs):
        nonlocal visits
        coeff = Counter()
        queue = []
        out = Counter()

        def put(k, c):
            if k not in coeff:
                heappush(queue, -k)
            coeff[k] += c

        for k, c in pairs:
            put(k, c)
        while queue:
            i = -heappop(queue)
            c = coeff.pop(i)
            visits += 1
            if visits > budget or c.bit_length() > 4096:
                raise StopIteration
            if not c:
                continue
            n = nodes[i]
            if n.op == "num":
                out[-1] += c * n.a
            elif n.op in ("+", "-"):
                put(n.a, c)
                put(n.b, c if n.op == "+" else -c)
            elif n.op == "*" and literal(n.a) is not None:
                put(n.b, c * literal(n.a))
            elif n.op == "*" and literal(n.b) is not None:
                put(n.a, c * literal(n.b))
            else:
                # Treat an opaque subexpression as a formal atom.
                out[i] += c
        return {i: c for i, c in out.items() if c}

    try:
        form = normal([(root, 1)])
        while form:
            visits += len(form)
            if visits > budget:
                break
            bit = next((nodes[i].bit for i in form if i >= 0 and nodes[i].op == "if"), 0)
            if not bit:
                break
            terms = [(i, c) for i, c in form.items() if i >= 0 and nodes[i].bit == bit]
            yes = normal((nodes[i].a, c) for i, c in terms)
            no = normal((nodes[i].b, c) for i, c in terms)
            if yes != no:
                break
            for i, _ in terms:
                del form[i]
            for i, c in no.items():
                form[i] = form.get(i, 0) + c
                if not form[i]:
                    del form[i]
        return not form, visits
    except StopIteration:
        return False, visits


def conditioned(nodes, live):
    """When false, no fixed flag can reappear in a descendant's cache key."""
    for i in live:
        n = nodes[i]
        if n.op == "*" and nodes[n.a].flags & nodes[n.b].flags:
            return True
        if n.op == "if" and n.bit & (nodes[n.a].flags | nodes[n.b].flags):
            return True
    return False


def probe_states(p, goals, cap):
    """The evaluator visits exactly the same keys for all numeric assignments."""
    ev = Evaluator(p, [0]*len(p.inputs), [0]*(len(p.flags)+len(p.predicates)), cap)
    try:
        for a in goals:
            ev.evaluate(a.root)
    except Unknown:
        return None
    return len(ev.memo)


def plan(p, obligations, limit, explain=False, affine=True):
    """Produce exact certificates or reserve a randomized check before any draw."""
    paths = {id(a): "smt" for a in obligations if a.kind != "equality"}
    eqs = [a for a in obligations if a.kind == "equality"]
    counts = Counter()
    decisions = []
    ids = {id(a): i+1 for i, a in enumerate(p.obligations)} if explain else {}
    failure = None
    for group, live in components(p, eqs):
        counts["components"] += 1
        size = len(live)
        record = {"nodes": size, "conditions": len(group)}
        if explain:
            record["ids"] = [ids[id(a)] for a in group]
        # An exact structural certificate avoids both expansion and randomization.
        # Two operand traversals, plus a pass over each of the two linear forms.
        if affine and len(group) == 1 and p.nodes[group[0].root].degree <= 1 and p.nodes[group[0].root].flags:
            ok, cost = affine_zero(p, group[0].root, 4*size)
            counts["affine_visits"] += cost
            if ok:
                paths[id(group[0])] = "affine"
                if explain:
                    decisions.append({**record, "decision": "affine", "visits": cost})
                continue
        hard = conditioned(p.nodes, live)
        cap = min(size, limit)
        record["random_states"] = None if hard else size
        while True:
            counts["sparse_probes"] += 1
            try:
                stats, residual = coefficients(p, group, cap, live)
            except Unknown as err:
                if str(err) != "sparse polynomial work budget exceeded":
                    record["sparse_stop"] = str(err)
                    break
                record["term_work_gt"] = cap
            else:
                if "verdict" in stats:
                    return None, dict(counts), stats
                record["term_work"] = stats["term_work"]
                counts["completed_term_work"] += stats["term_work"]
                record["decision"] = "sparse"
                for a in group:
                    paths[id(a)] = "sparse_proved"
                for a in residual:
                    paths[id(a)] = "refine"
                break
            if not hard or cap >= limit:
                break
            counts["state_probes"] += 1
            states = probe_states(p, group, cap)
            if states is not None:
                record["random_states"] = states
                break
            cap = min(limit, 2 * cap)
        if "decision" not in record:
            record["decision"] = "identity"
            for a in group:
                paths[id(a)] = "identity"
        if explain:
            decisions.append(record)
    info = dict(counts)
    if explain:
        info["components_detail"] = decisions
    return [paths[id(a)] for a in obligations], info, failure
