"""Trusted reconstruction of a finite system of word facts from linked, verified SSA.

The producer supplies no graph, edges, bounds or transfer functions. Each new
checker run regenerates these from the input, before reading the certificate.
"""

import contextlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from c_flow import literal
from frontend import Unknown


def width(v):
    t = str(v.type)
    if t not in ("i1", "i8", "i16", "i32", "i64"):
        raise Skip
    return int(t[1:])


def limits(bits, signed):
    lo = -(1 << (bits - 1)) if signed else 0
    return lo, lo + (1 << bits) - 1


def cast(k, bits, signed):
    lo, _ = limits(bits, signed)
    return ((k - lo) % (1 << bits)) + lo


class Skip(Exception):
    pass


class Circuit:
    """One acyclic linear circuit. K is the constant column. Bounds include K."""

    def __init__(self):
        self.nodes = [(0, 0, 0, 0)]
        self.k = [0]
        self.lo = [0]
        self.hi = [0]
        self.natoms = 0
        self.cache = {}

    def new(self, node, k, lo, hi):
        if len(self.nodes) >= 250000 or max(abs(lo), abs(hi), abs(k)).bit_length() > 4096:
            raise Unknown("certificate circuit budget")
        self.nodes.append(node)
        self.k.append(k)
        self.lo.append(lo)
        self.hi.append(hi)
        return len(self.nodes) - 1

    def literal(self, k):
        if k == 0:
            return 0
        key = ("k", k)
        if key not in self.cache:
            self.cache[key] = self.new((0, 0, 0, 0), k, k, k)
        return self.cache[key]

    def atom(self, lo, hi):
        self.natoms += 1
        return self.new(None, 0, lo, hi)

    def combine(self, x, a, y=0, b=0):
        if not x or not a:
            if not y or not b:
                return 0
            return self.combine(y, b)
        if not y or not b:
            if a == 1:
                return x
            y = b = 0
        key = (x, a, y, b)
        if key not in self.cache:
            p, q = a * self.lo[x], a * self.hi[x]
            r, s = b * self.lo[y], b * self.hi[y]
            self.cache[key] = self.new(
                key, a * self.k[x] + b * self.k[y], min(p, q) + min(r, s), max(p, q) + max(r, s)
            )
        return self.cache[key]


@dataclass(frozen=True)
class Goal:
    # D == each target mod 2^bits. Every row (p,h) asserts p >= h;
    # every member of nz is nonzero mod 2^bits.
    bits: int
    targets: tuple
    rows: tuple
    nz: tuple
    parameter: int | None


def components(graph):
    """Kosaraju without recursion on the linked, direct-call graph."""
    seen = set()
    order = []
    reverse = defaultdict(set)
    for x, children in graph.items():
        for y in children:
            reverse[y].add(x)
    for x in graph:
        stack = [(x, False)]
        while stack:
            u, post = stack.pop()
            if post:
                order.append(u)
            elif u not in seen:
                seen.add(u)
                stack.append((u, True))
                stack.extend((v, False) for v in graph[u])
    seen.clear()
    out = []
    for x in reversed(order):
        if x in seen:
            continue
        stack = [x]
        part = set()
        while stack:
            u = stack.pop()
            if u not in seen:
                seen.add(u)
                part.add(u)
                stack.extend(reverse[u])
        out.append(part)
    return out


class Model:
    def __init__(self, module, flow, world="open", *, pointer_calls=None):
        self.flow = flow
        self.world = world
        self.digest = module.rv47_digest
        info = module.rv46
        defs = info["functions"]
        graph = {d["name"]: set(d["calls"]) for d in defs}
        self.indirect = {}
        if pointer_calls is not None:
            self.indirect, extra = pointer_calls
            self.by_name = {fn.name: fn for fn in flow.catalog}
            for caller, targets in extra.items():
                graph[caller].update(targets)
        if len(graph) != len(defs) or not all(v in graph for nbrs in graph.values() for v in nbrs):
            raise Unknown("invalid linked graph")
        if world not in ("open", "executable"):
            raise Unknown("invalid link model")
        if world == "executable" and ("main" not in graph or info["stats"]["asm"]):
            raise Unknown("executable model needs main and no assembly")
        parts = components(graph)
        primary = {frame.fn for frame, _, _ in flow.sites.values()}
        self.order = {fn: (fn not in primary, i) for i, fn in enumerate(flow.catalog)}
        self.component = {name: i for i, part in enumerate(parts) for name in part}
        self.stats = Counter(
            functions=len(graph),
            direct_edges=sum(map(len, graph.values())),
            scc=len(parts),
            recursive_scc=sum(len(c) > 1 or any(n in graph[n] for n in c) for c in parts),
            escaped=sum(d["address_taken"] for d in defs),
            indirect=info["stats"]["indirect"],
            assembly=info["stats"]["asm"],
        )
        self.dag = Circuit()
        self.memo = {}
        self.atoms = {}
        self.guards = {}
        self.sites = {}
        self.goals = []
        self.parameters = {}
        self.pending = []
        self.rules = {}
        self.status = {}
        self.labels = []
        for i, (f, v, b) in flow.sites.items():
            self.sites[i] = self.goal(f, v, b)
        for p, (f, x) in enumerate(self.pending):
            self.contract(p, f, x)
        self.stats.update(
            atoms=self.dag.natoms,
            nodes=len(self.dag.nodes),
            goals=len(self.goals),
            parameters=len(self.parameters),
            complete=len(self.rules),
        )
        self.stats.update({"formal_" + s: n for s, n in Counter(self.status.values()).items()})

    def parameter(self, f, v):
        x = f.plain(v)
        if x not in f.args:
            return None
        key = (f.fn, x)
        if key not in self.parameters:
            if len(self.pending) >= 8192:
                raise Unknown("parameter budget")
            self.parameters[key] = len(self.pending)
            self.pending.append((f, x))
            self.labels.append((f.fn.name, f.args[x], str(x.type)))
        return self.parameters[key]

    def contract(self, p, f, x):
        d = f.data46
        via_pointer = self.indirect.get(f.fn.name)
        if (
            via_pointer
            and d.get("address_taken")
            and f.fn.name != "main"
            and (
                f.fn.linkage.name in ("internal", "private")
                or (self.world == "executable" and f.fn.linkage.name == "external")
            )
        ):
            status = "pointer"
        elif d.get("address_taken"):
            status = "escape"
        elif not d.get("uses"):
            status = "no_uses"
        elif not d.get("direct"):
            status = "unsupported_use"
        elif f.fn.name == "main":
            status = "entry"
        elif d["closed"]:
            status = "local"
        elif self.world == "executable" and f.fn.linkage.name == "external":
            status = "executable"
        else:
            status = "external"
        if status in ("local", "executable", "pointer"):
            if status == "pointer":
                calls = []
                expected = len(via_pointer)
                for name, offset in via_pointer:
                    caller = self.flow.ensure(self.by_name[name])
                    if "opcodes" not in caller.data46:
                        break
                    call = caller.code46[offset]
                    if call.opcode != "call":
                        break
                    calls.append((caller, call, list(call.operands)[:-1]))
            else:
                calls = self.flow.contexts(f)
                expected = d["uses"]
            j = f.args[x]
            if (
                not calls
                or len(calls) != expected
                or len(calls) > 4096
                or any(len(args) != len(f.args) or args[j].type != x.type for _, _, args in calls)
            ):
                status = "incomplete"
            else:
                # A separate obligation for every actual, including recursive calls.
                # Lazy SSA loading can visit callers in a different order in
                # the standalone checker. Use the arithmetic-site owners first,
                # then other callers, in linked IR order within each group.
                calls = sorted(
                    calls, key=lambda edge: (self.order[edge[0].fn], edge[0].index46[edge[1]])
                )
                self.rules[p] = tuple(
                    self.goal(caller, actuals[j], call.block) for caller, call, actuals in calls
                )
        self.status[p] = status

    def atom(self, f, v, signed, bits, lo, hi):
        if v.value_kind.name in ("undef_value", "poison_value"):
            raise Skip
        key = (f.fn, v, signed, bits)
        if key not in self.atoms:
            self.atoms[key] = self.dag.atom(lo, hi)
        return self.atoms[key]

    def summary(self, f, node, signed, depth):
        """A single affine scalar return instantiated in the caller's circuit."""
        xs = list(node.operands)
        target = self.flow.resolve(xs.pop())
        if target is None or target.linkage.name not in ("internal", "private"):
            raise Skip
        callee = self.flow.ensure(target)
        if len(callee.returns) != 1 or len(callee.args) != len(xs):
            raise Skip
        out = callee.returns[0][0]
        if out.type != node.type or any(
            a.type != v.type for a, v in zip(callee.args, xs, strict=True)
        ):
            raise Skip
        dag = self.dag
        memo = {}

        def substitute(v, n):
            if n > 32 or len(memo) > 256 or v.type != node.type:
                raise Skip
            if v in memo:
                return memo[v]
            k = literal(v)
            if k is not None:
                z = dag.literal(cast(k, width(v), signed))
            elif v in callee.args:
                z = self.expr(f, xs[callee.args[v]], signed, True, depth + 1)
            else:
                ins = callee.defs.get(v)
                if ins is None or ins.opcode not in ("add", "sub", "mul"):
                    raise Skip
                a, b = ins.operands
                if ins.opcode == "mul":
                    if literal(b) is None:
                        a, b = b, a
                    if literal(b) is None:
                        raise Skip
                    z = dag.combine(substitute(a, n + 1), cast(literal(b), width(b), True))
                else:
                    z = dag.combine(
                        substitute(a, n + 1),
                        1,
                        substitute(b, n + 1),
                        1 if ins.opcode == "add" else -1,
                    )
            memo[v] = z
            return z

        z = substitute(out, 0)
        self.stats["return_instantiations"] += 1
        return z

    def expr(self, f, v, signed, mod, depth=0):
        # mod=False means exact order-preserving interpretation.
        # mod=True means only a congruence. Never use it as an inequality.
        key = (f.fn, v, signed, mod)
        if key in self.memo:
            return self.memo[key]
        if depth > 128:
            raise Skip
        bits = width(v)
        lo, hi = limits(bits, signed)
        k = literal(v)
        dag = self.dag
        node = f.defs.get(v)
        op = node.opcode if node is not None else ""
        z = None
        if k is not None:
            z = dag.literal(cast(k, bits, signed))
        elif op in ("add", "sub", "mul", "shl"):
            a, b = node.operands
            if op in ("add", "sub"):
                z = dag.combine(
                    self.expr(f, a, signed, mod, depth + 1),
                    1,
                    self.expr(f, b, signed, mod, depth + 1),
                    1 if op == "add" else -1,
                )
            else:
                if op == "mul" and literal(b) is None:
                    a, b = b, a
                n = literal(b)
                if n is not None and (op != "shl" or n < bits):
                    factor = 1 << n if op == "shl" else cast(n, bits, signed)
                    z = dag.combine(self.expr(f, a, signed, mod, depth + 1), factor)
        elif op in ("zext", "sext", "trunc"):
            a = next(iter(node.operands))
            t = self.expr(
                f, a, signed if op == "trunc" else op == "sext", op == "trunc" and mod, depth + 1
            )
            if mod or (dag.lo[t] >= lo and dag.hi[t] <= hi):
                z = t
            elif op == "sext" and not signed and dag.hi[t] < 0:
                z = dag.combine(t, 1, dag.literal(1 << bits), 1)
        elif op == "call" and mod:
            with contextlib.suppress(Skip):
                z = self.summary(f, node, signed, depth)
        elif op in ("and", "or", "lshr", "urem") and not signed:
            a, b = node.operands
            if op in ("and", "or") and literal(b) is None:
                a, b = b, a
            n = literal(b)
            if n is not None:
                if op == "and":
                    hi = n
                elif op == "or":
                    lo = n
                elif op == "lshr" and n < bits:
                    hi >>= n
                elif op == "urem" and n:
                    hi = n - 1
        if z is None or (not mod and not (lo <= dag.lo[z] and dag.hi[z] <= hi)):
            z = self.atom(f, v, signed, bits, lo, hi)
        self.memo[key] = z
        return z

    def facts(self, f, b, bits):
        key = (f.fn, b, bits)
        if key in self.guards:
            return self.guards[key]
        seen = {b}
        rows = {}
        nz = {}
        dag = self.dag
        while len(f.preds[b]) == 1 and len(seen) <= 32:
            prev, cond, truth = f.preds[b][0]
            if prev in seen:
                break
            seen.add(prev)
            b = prev
            node = f.defs.get(cond)
            if node is None or node.opcode != "icmp":
                continue
            m = re.search(r"\bicmp\s+([a-z]+)\s+i(?:1|8|16|32|64)\b", str(node))
            if not m:
                continue
            rel = m[1]
            a, c = node.operands
            cmp = rel[1:]
            try:
                if rel in ("ne", "eq"):
                    if (rel == "ne") == truth and width(a) == bits:
                        for s in (False, True):
                            x = self.expr(f, a, s, True)
                            y = self.expr(f, c, s, True)
                            nz[dag.combine(x, 1, y, -1)] = None
                    continue
                if cmp not in ("gt", "lt", "ge", "le") or rel[0] not in "su":
                    continue
                if (cmp in ("lt", "le")) == truth:
                    a, c = c, a
                strict = int((cmp in ("gt", "lt")) == truth)
                x = self.expr(f, a, rel[0] == "s", False)
                y = self.expr(f, c, rel[0] == "s", False)
                r = dag.combine(x, 1, y, -1)
                rows[r] = max(strict, rows.get(r, 0))
                if strict and width(a) == bits:
                    nz[r] = None
            except Skip:
                continue
        result = (tuple(rows.items()), tuple(nz))
        self.guards[key] = result
        return result

    def goal(self, f, v, b):
        if len(self.goals) >= 50000:
            raise Unknown("goal budget")
        refs = {}
        rows = nz = ()
        bits = 0
        try:
            bits = width(v)
            rows, nz = self.facts(f, b, bits)
            for signed in (False, True):
                for mod in (True, False):
                    refs[self.expr(f, v, signed, mod)] = None
        except Skip:
            pass
        self.goals.append(Goal(bits, tuple(refs), rows, nz, self.parameter(f, v)))
        return len(self.goals) - 1
