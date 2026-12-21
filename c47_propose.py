"""Untrusted discovery. No proof code here, and none of these tables are serialized."""

import secrets
from collections import Counter, defaultdict, deque

from frontend import Unknown


def combine(a, x, b, y):
    row = {i: a * c for i, c in x}
    for i, c in y:
        row[i] = row.get(i, 0) + b * c
    return frozenset((i, v) for i, v in row.items() if v)


class Search:
    def __init__(self, m, random, *, fixed=False):
        self.m = m
        self.scalar = random or fixed
        self.stats = Counter()
        self.values = [0 if self.scalar else frozenset()]
        self.table = {}
        # Each coordinate is attached to a *symbolic input*, not to a path
        # or a sampled execution. Propagate once through the shared circuit.
        for i, node in enumerate(m.dag.nodes[1:], 1):
            if node is None:
                v = (
                    (i**3 + i + 1)
                    if fixed
                    else (secrets.randbits(61) if random else frozenset(((i, 1),)))
                )
            else:
                x, a, y, b = node
                v = self.sum(a, self.values[x], b, self.values[y])
            self.values.append(v)
            self.stats["summary_cells"] += 1 if self.scalar else len(v)
            if self.stats["summary_cells"] > 3000000:
                raise Unknown("proposal storage budget")
        self.stats["summary_nodes"] = len(self.values)

    def sum(self, a, x, b, y):
        return a * x + b * y if self.scalar else combine(a, x, b, y)

    def sign(self, t, s):
        return self.values[t] if s == 1 else self.sum(-1, self.values[t], 0, self.values[0])

    def candidates(self, rows):
        if rows in self.table:
            return self.table[rows]
        k = self.m.dag.k
        options = {}

        def put(key, value, proof):
            if key not in options or value > options[key][0]:
                options[key] = (value, proof)

        for i, (x, h) in enumerate(rows):
            for a in (1, 2, 3, 4):
                put(self.sum(a, self.values[x], 0, self.values[0]), a * (h - k[x]), [[i, a]])
            for j, (y, h2) in enumerate(rows[:i]):
                for a, b in ((1, 1), (2, 1), (1, 2)):
                    put(
                        self.sum(a, self.values[x], b, self.values[y]),
                        a * (h - k[x]) + b * (h2 - k[y]),
                        [[i, a], [j, b]],
                    )
        self.stats["cone_entries"] += len(options)
        if self.stats["cone_entries"] > 400000:
            raise Unknown("candidate cone budget")
        self.table[rows] = options
        return options

    def lower(self, g, t, sign, h):
        dag = self.m.dag
        if (dag.lo[t] if sign == 1 else -dag.hi[t]) >= h:
            return []
        item = self.candidates(g.rows).get(self.sign(t, sign))
        if item and item[0] + sign * dag.k[t] >= h:
            return item[1]
        return None

    def find(self, g):
        k = self.m.dag.k
        modulus = 1 << g.bits
        for j, t in enumerate(g.targets):
            for s in (1, -1):
                low = self.lower(g, t, s, 1)
                if low is not None:
                    high = self.lower(g, t, -s, 1 - modulus)
                    if high is not None:
                        return [j, s, "interval", low, high]
        for j, t in enumerate(g.targets):
            for s in (1, -1):
                v = self.sign(t, s)
                for i, r in enumerate(g.nz):
                    if (s * k[t] - k[r]) % modulus == 0 and v == self.values[r]:
                        return [j, s, "transfer", i]
        return None

    def propose(self):
        m = self.m
        proofs = []
        solved = set()
        for i, g in enumerate(m.goals):
            proof = self.find(g)
            if proof is not None:
                proofs.append([i, *proof])
                solved.add(i)
        # Greatest supported subset of the entry nonzero hypotheses. Deleting
        # a failed hypothesis invalidates every caller obligation that used it.
        groups = defaultdict(set)
        for p in m.rules:
            groups[m.component[m.labels[p][0]]].add(p)
        live = set()
        dependencies = 0
        for k in sorted(groups):
            current = groups[k]
            live.update(current)
            dead = deque()
            uses = defaultdict(set)
            for p in current:
                for i in m.rules[p]:
                    if i in solved:
                        continue
                    dep = m.goals[i].parameter
                    if dep not in live:
                        dead.append(p)
                    elif dep in current:
                        uses[dep].add(p)
                    dependencies += 1
            while dead:
                p = dead.popleft()
                if p in live:
                    live.remove(p)
                    dead.extend(uses[p])
        self.stats.update(
            candidates=len(solved),
            live=len(live),
            removed=len(m.rules) - len(live),
            dependencies=dependencies,
        )
        return {
            "format": "rv47.1",
            "ir": m.digest,
            "world": m.world,
            "goals": proofs,
            "parameters": sorted(live),
        }
