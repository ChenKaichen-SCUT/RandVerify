"""Small certificate consumer. Does not import or invoke a candidate search.

The trusted Model supplies every edge, operand, bound, order fact and goal.
Only indices, signs and sparse multipliers can be supplied by a producer.
"""

import heapq
import secrets
from collections import Counter
from fractions import Fraction

from frontend import Unknown
from hybrid import probability


class Reject(Unknown):
    pass


def require(ok, why):
    if not ok:
        raise Reject("certificate rejected: " + why)


def index(i, n):
    require(type(i) is int and 0 <= i < n, "invalid index")
    return i


def sequence(xs, n):
    require(type(xs) is list and len(xs) <= n, "bad sequence")
    return xs


def exact_rows(nodes, rows):
    """Check coefficient identities over Z. Expand only the dependency slice."""
    pending = [i for row in rows for i, _ in row]
    need = set()
    while pending:
        i = pending.pop()
        if i not in need and i:
            need.add(i)
            if nodes[i] is not None:
                x, _, y, _ = nodes[i]
                pending.extend((x, y))
    columns = {0: {}}
    cells = 0

    def add(result, src, c):
        for j, value in src.items():
            result[j] = result.get(j, 0) + value * c

    for i in sorted(need):
        if nodes[i] is None:
            columns[i] = {i: 1}
        else:
            x, a, y, b = nodes[i]
            row = {}
            add(row, columns[x], a)
            add(row, columns[y], b)
            columns[i] = {j: c for j, c in row.items() if c}
        cells += len(columns[i])
        if cells > 4000000:
            raise Reject("certificate expansion budget")
    for row in rows:
        acc = {}
        for i, c in row:
            add(acc, columns[i], c)
        require(not any(acc.values()), "coefficient identity")
    return cells


def difference_rows(nodes, rows, stats, limit=96):
    """An invertible row transform. Check R_0, R_i - R_(i-1) in order.

    The previous row is an identity of coefficient vectors, never an assumption
    about the previous guard holding on the current path. Expand largest SSA
    number first to cancel common prefixes before materializing their columns.
    """
    previous = ()
    visits = peak = 0
    for row in rows:
        todo = []
        acc = {}

        def push(i, c, acc=acc, todo=todo):
            if i and c:
                if i not in acc:
                    heapq.heappush(todo, -i)
                acc[i] = acc.get(i, 0) + c

        for i, c in row:
            push(i, c)
        for i, c in previous:
            push(i, -c)
        count = 0
        while todo:
            peak = max(peak, len(acc))
            i = -heapq.heappop(todo)
            c = acc.pop(i)
            if not c:
                continue
            require(nodes[i] is not None, "nonzero difference at input")
            x, a, y, b = nodes[i]
            push(x, a * c)
            push(y, b * c)
            visits += 1
            count += 1
            if count > limit:
                # Include every row, also those preceding the expensive one.
                stats["full_expansion"] = 1
                stats["checker_cells"] = exact_rows(nodes, rows)
                return
        previous = row
    stats.update(difference_steps=visits, checker_cells=peak)


def random_rows(nodes, rows, budget):
    # Draw only after all claims have been frozen. The same right vector
    # checks the entire stack; no union bound over its rows is needed.
    t = ((budget.denominator - 1) // budget.numerator).bit_length()
    projection = [0]
    for node in nodes[1:]:
        if node is None:
            projection.append(secrets.randbits(t))
        else:
            x, a, y, b = node
            projection.append(a * projection[x] + b * projection[y])
    for row in rows:
        require(sum(c * projection[x] for x, c in row) == 0, "projected identity")
    return t


def verify(m, cert, random=False, delta="1e-12"):
    budget = probability(delta)
    require(
        type(cert) is dict and set(cert) == {"format", "ir", "world", "goals", "parameters"},
        "schema",
    )
    require(
        cert["format"] == "rv47.1" and cert["ir"] == m.digest and cert["world"] == m.world,
        "program or scope",
    )
    dag = m.dag
    rows = []
    stats = Counter()
    proved = {}

    def lower(g, target, s, h, witness):
        # sum lambda_i (P_i - h_i) + slack = s D - h, slack >= 0.
        # Signs, constants and side inequalities are always checked exactly.
        if not sequence(witness, len(g.rows)):
            require((dag.lo[target] if s == 1 else -dag.hi[target]) >= h, "range bound")
            stats["box_sides"] += 1
            return
        row = [(target, s)]
        side = s * dag.k[target] - h
        seen = set()
        for pair in witness:
            require(len(sequence(pair, 2)) == 2, "multiplier shape")
            j, a = pair
            x, bound = g.rows[index(j, len(g.rows))]
            require(
                j not in seen and type(a) is int and 0 < a < 1 << 64, "invalid Farkas multiplier"
            )
            seen.add(j)
            side += a * (bound - dag.k[x])
            row.append((x, -a))
        require(side >= 0, "negative slack")
        stats["farkas_rows"] += 1
        stats["multipliers"] += len(seen)
        rows.append(tuple(row))

    for claim in sequence(cert["goals"], len(m.goals)):
        require(len(sequence(claim, 6)) in (5, 6), "goal shape")
        i, j, s, kind, *w = claim
        g = m.goals[index(i, len(m.goals))]
        require(i not in proved, "duplicate claim")
        t = g.targets[index(j, len(g.targets))]
        require(type(s) is int and abs(s) == 1, "invalid direction")
        if kind == "interval":
            require(len(w) == 2, "two range endpoints required")
            lower(g, t, s, 1, w[0])
            lower(g, t, -s, 1 - (1 << g.bits), w[1])
            proved[i] = "farkas" if any(w) else "box"
        else:
            require(kind == "transfer" and len(w) == 1, "transfer shape")
            r = g.nz[index(w[0], len(g.nz))]
            require((s * dag.k[t] - dag.k[r]) % (1 << g.bits) == 0, "constant mismatch")
            rows.append(((t, s), (r, -1)))
            stats["transfer_rows"] += 1
            proved[i] = "transfer"
    live = set()
    for p in sequence(cert["parameters"], len(m.labels)):
        require(index(p, len(m.labels)) in m.rules and p not in live, "open/duplicate precondition")
        live.add(p)
    # Induction on dynamic call depth, including all edges internal to an SCC.
    # A proposal may omit a contract but can never omit one of its callers.
    for p in live:
        require(bool(m.rules[p]), "empty caller set")
        for i in m.rules[p]:
            require(i in proved or m.goals[i].parameter in live, "uncovered caller")
            stats["call_edges"] += 1
    stats["rows"] = len(rows)
    risk = Fraction(0)
    if rows and random:
        bits = random_rows(dag.nodes, tuple(rows), budget)
        stats["projection_bits"] = bits
        stats["checker_cells"] = len(dag.nodes)
        risk = Fraction(1, 1 << bits)
    elif rows:
        difference_rows(dag.nodes, rows, stats)
    accepted = {}
    # Separate rows whose acceptance actually depends on a projection from
    # unconditional box facts and contracts built only from such facts.
    depends = {i for i, route in proved.items() if route != "box"}
    risky = set()
    if random and rows:
        while True:
            before = len(risky)
            for p in live - risky:
                if any(
                    i in depends or (i not in proved and m.goals[i].parameter in risky)
                    for i in m.rules[p]
                ):
                    risky.add(p)
            if len(risky) == before:
                break
    projected = set()
    for site, i in m.sites.items():
        if i in proved:
            accepted[site] = proved[i]
            if random and i in depends:
                projected.add(site)
        elif m.goals[i].parameter in live:
            accepted[site] = "contract"
            if m.goals[i].parameter in risky:
                projected.add(site)
    stats.update(accepted=len(accepted), live=len(live))
    return accepted, dict(stats), str(risk), projected
