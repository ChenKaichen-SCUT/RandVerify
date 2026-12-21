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


class LocalRows:
    """Exact reverse elimination with local anchors and reusable disjoint identities."""

    def __init__(self, nodes, limit):
        self.nodes = nodes
        self.limit = limit
        self.span = {0: None}
        self.proved = set()
        self.work = Counter()
        self.peak = 0

    def support(self, i):
        """Conservative intervals of possible input columns, evaluated on demand."""
        pending = [i]
        while pending:
            k = pending[-1]
            if k in self.span:
                pending.pop()
                continue
            node = self.nodes[k]
            if node is None:
                self.span[k] = (k, k)
                continue
            x, _, y, _ = node
            if x not in self.span or y not in self.span:
                pending.extend((x, y))
                continue
            a, b = self.span[x], self.span[y]
            self.span[k] = (min(a[0], b[0]), max(a[1], b[1])) if a and b else a or b
        return self.span[i]

    def split(self, acc):
        # Components separated by a column gap have independent coefficients.
        terms = []
        for i, c in acc.items():
            if c and (interval := self.support(i)):
                terms.append((*interval, i, c))
        groups = []
        end = -1
        for lo, hi, i, c in sorted(terms):
            if lo > end:
                groups.append([])
            groups[-1].append((i, c))
            end = max(end, hi)
        return groups

    def fragment(self, row):
        # Only coefficient identities over Z can be rescaled here. No modular
        # cancellation and no assumptions about another guard being true.
        from math import gcd

        d = gcd(*(c for _, c in row))
        if row[0][1] < 0:
            d = -d
        key = tuple((i, c // d) for i, c in row)
        if key in self.proved:
            self.work["fragment_hits"] += 1
            return
        self.reduce(key, (), False, False)
        if len(self.proved) < 8192:
            self.proved.add(key)

    def reduce(self, row, parent, probe, partition):
        todo = []
        acc = {}

        def push(i, c):
            if i and c:
                if i not in acc:
                    heapq.heappush(todo, -i)
                acc[i] = acc.get(i, 0) + c

        for i, c in row:
            push(i, c)
        for i, c in parent:
            push(i, -c)
        count = 0
        while todo:
            self.peak = max(self.peak, len(acc))
            if partition and count <= 8 and 2 <= len(acc) <= 24:
                groups = self.split(acc)
                if len(groups) > 1:
                    self.work["split_rows"] += 1
                    for part in groups:
                        self.fragment(part)
                    break
            i = -heapq.heappop(todo)
            c = acc.pop(i)
            if not c:
                continue
            require(self.nodes[i] is not None, "nonzero difference at input")
            if probe and count >= self.limit:
                self.work["difference_steps"] += count
                return False
            x, a, y, b = self.nodes[i]
            push(x, a * c)
            push(y, b * c)
            count += 1
        self.work["difference_steps" if probe else "local_steps"] += count
        return True

    def run(self, rows, *, cutoff=None):
        # Topological order restores prefix locality even for shuffled claims.
        rows = list(rows)
        ordered = sorted(rows, key=lambda r: max((i for i, c in r if c), default=0))
        self.work["reordered_rows"] = sum(x != y for x, y in zip(rows, ordered, strict=True))
        previous = ()
        alternate = ()
        self.tail = ()
        split_roots = set()
        for row in ordered:
            # Avoid repeatedly testing a long difference for an already
            # recognized family. Routing is optional; checking never is.
            reuse = bool(split_roots) and any(i in split_roots for i, _ in row)
            success = not reuse and self.reduce(row, previous, True, False)
            if not reuse and not success and alternate:
                self.work["alternate_probes"] += 1
                success = self.reduce(row, alternate, True, False)
                if success:
                    self.work["alternate_hits"] += 1
                    alternate = previous
            if not success:
                self.work["local_rows"] += 1
                self.work["fallback_rows"] += int(not reuse)
                before = self.work["split_rows"]
                self.reduce(row, (), False, True)
                if self.work["split_rows"] > before:
                    split_roots.update(i for i, _ in row)
                # Isolate an outlier. The fast prefix preceding it is still
                # a valid anchor. A new stream can also use this checked row.
                alternate = row
            else:
                previous = row
            self.work["checked_rows"] += 1
            spent = self.work["local_steps"] + self.work["difference_steps"]
            require(spent <= 8_000_000, "reverse elimination budget")
            if cutoff is not None and spent >= cutoff:
                # Freeze the suffix before drawing any verification randomness.
                self.tail = tuple(ordered[self.work["checked_rows"] :])
                break
        self.work.update(
            checker_cells=self.peak,
            support_nodes=len(self.span) - 1,
            fragment_cache=len(self.proved),
        )
        return self.work


def difference_rows(nodes, rows, stats, limit=96):
    """A probe over budget restarts only the current row against zero."""
    require(type(limit) is int and limit >= 0, "invalid difference limit")
    stats.update(LocalRows(nodes, limit).run(rows))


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


def verify(m, cert, random=False, delta="1e-12", *, adaptive=False):
    budget = probability(delta)
    require(not (adaptive and random), "conflicting projection policies")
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
    owners = {}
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
        start = len(rows)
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
        if adaptive:
            # Row occurrences, including the two sides of one interval, can
            # land on different sides of the cut. Rows stay live until return.
            for row in rows[start:]:
                owners[id(row)] = i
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
    depends = set()
    if rows and adaptive:
        # Charge one unit per propagated node and one per term in a full
        # projection. This is a work proxy, not a wall-clock prediction.
        cutoff = len(dag.nodes) - 1 + sum(map(len, rows))
        local = LocalRows(dag.nodes, 96)
        stats.update(local.run(rows, cutoff=cutoff))
        stats.update(projection_cost=cutoff, projected_rows=len(local.tail))
        depends = {owners[id(row)] for row in local.tail}
        rows = local.tail
        random = True
    elif random:
        depends = {i for i, route in proved.items() if route != "box"}
    if rows and random:
        bits = random_rows(dag.nodes, tuple(rows), budget)
        stats["projection_bits"] = bits
        if adaptive:
            stats["projection_cells"] = len(dag.nodes)
        else:
            stats["checker_cells"] = len(dag.nodes)
        risk = Fraction(1, 1 << bits)
    elif rows:
        difference_rows(dag.nodes, rows, stats)
    accepted = {}
    # Separate rows whose acceptance actually depends on a projection from
    # unconditional box facts and contracts built only from such facts.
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
