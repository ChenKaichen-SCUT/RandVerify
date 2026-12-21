"""Natural loop cutpoints on verified LLVM SSA. Only positive, path-complete facts."""

from collections import Counter, defaultdict

from c_flow import literal
from c_ir import Check
from c_ri import images, relations, rhs
from frontend import Unknown


class Unsupported(Exception):
    pass


def integer(v):
    # A nonzero low word suffices for i64. A full-width disequality is never
    # a low-word assumption. Linear operations respect the quotient map.
    return str(v.type) in ("i32", "i64")


def operation(node):
    """Distribute only over operations that preserve the low 32-bit affine form."""
    if node is not None and node.opcode in ("trunc", "sext", "zext"):
        a = next(iter(node.operands))
        if integer(a) and integer(node):
            return ("*", a, 1)
    if node is None or node.opcode not in ("add", "sub", "mul", "shl"):
        return None
    a, b = node.operands
    if node.opcode in ("add", "sub"):
        return ("+" if node.opcode == "add" else "-", a, b)
    if node.opcode == "shl":
        n = literal(b)
        if n is None or n >= 32:
            return None
        return ("*", a, 1 << n)
    if literal(a) is not None:
        return ("*", b, literal(a))
    if literal(b) is not None:
        return ("*", a, literal(b))
    return None


def incoming(phi, pred):
    values = [v for v, b in zip(phi.operands, phi.incoming_blocks, strict=True) if b == pred]
    if not values or any(v != values[0] for v in values):
        raise Unsupported
    return values[0]


def paths(frame, desc):
    """Expand correlated predecessor choices. Never truncate a set of back edges."""
    h = frame.blocks46[desc["header"]]
    pre = frame.blocks46[desc["pre"]]
    body = {frame.blocks46[i] for i in desc["blocks"]}
    succ = defaultdict(set)
    for b in body:
        for prev, _, _ in frame.preds[b]:
            if prev in body:
                succ[prev].add(b)
            elif b != h or prev != pre:
                raise Unsupported
    pending = [(h, ())]
    out = []
    visits = 0
    while pending:
        b, front = pending.pop()
        visits += 1
        if b in front or visits > 256 or len(out) > 16:
            raise Unsupported
        path = (*front, b)
        for nxt in succ[b]:
            if nxt == h:
                out.append(path)
            else:
                pending.append((nxt, path))
    if (
        not out
        or len(out) > 16
        or {p[-1] for p in out} != {b for b, _, _ in frame.preds[h] if b != pre}
    ):
        raise Unsupported
    return pre, h, out


class Induction:
    def __init__(self, graph, atom, discovery):
        self.g = graph
        self.atom = atom
        self.discovery = discovery
        self.done = set()
        self.facts = {}
        self.stats = Counter()
        self.records = []

    def lookup(self, f, node):
        if self.discovery == "off" or node.block not in f.loops46:
            return None
        h = node.block
        if h not in self.done:
            self.done.add(h)
            self.stats["considered"] += 1
            start = len(self.g.checks)
            try:
                self.build(f, f.loops46[h])
            except (Unsupported, Unknown, OSError, OverflowError, RecursionError):
                del self.g.checks[start:]
                self.stats["skipped"] += 1
        return self.facts.get(node)

    def build(self, f, desc):
        g = self.g
        pre, h, arms = paths(f, desc)
        phis = [p for p in f.positions(h) if p.opcode == "phi" and integer(p)]
        if not 1 <= len(phis) <= 24:
            raise Unsupported
        # Put cheap initial inputs before expressions depending on them.
        phis.sort(key=lambda p: int(incoming(p, pre) in f.defs))
        names = [p.name or "phi" + str(f.index46[p]) for p in phis]
        if len(set(names)) != len(names):
            raise Unsupported
        heads = {k: self.atom(f, p) for k, p in zip(names, phis, strict=True)}

        def vector(predecessor, choice, subst):
            memo = dict(subst)

            def visit(v, depth=0):
                if (
                    depth > 64
                    or len(memo) > 2048
                    or v.value_kind.name in ("undef_value", "poison_value")
                ):
                    raise Unsupported
                if v in memo:
                    return memo[v]
                c = literal(v)
                if c is not None:
                    return g.num(c)
                node = f.defs.get(v)
                op = operation(node)
                if op:
                    typ, a, b = op
                    r = g.node(
                        typ, visit(a, depth + 1), g.num(b) if typ == "*" else visit(b, depth + 1)
                    )
                elif node is not None and node.opcode == "phi" and node.block in choice:
                    r = visit(incoming(node, choice[node.block]), depth + 1)
                else:
                    r = self.atom(f, v)
                memo[v] = r
                return r

            return [visit(incoming(p, predecessor)) for p in phis]

        seeds = vector(pre, {}, {})
        # A non-header phi uses the predecessor on this very same path for all columns.
        choices = [(path[-1], dict(zip(path[1:], path[:-1], strict=True))) for path in arms]
        posts = [vector(pred, choice, {}) for pred, choice in choices]
        obs = images(g, names, heads, seeds, posts, self.discovery == "random")
        model = relations(names, obs, names, min_terms=0)
        if not model:
            self.stats["without_candidate"] += 1
            return
        refs = {k: rhs(g, e, heads) for k, e in model.items()}
        subst = {p: refs[k] for k, p in zip(names, phis, strict=True) if k in refs}
        begin = len(g.checks)

        def emit(values, phase):
            mapping = dict(zip(names, values, strict=True))
            for k, e in model.items():
                g.checks.append(
                    Check(
                        "invariant",
                        (),
                        phase,
                        mapping[k],
                        rhs(g, e, mapping),
                        0,
                        0,
                        f.fn.name,
                        None,
                    )
                )

        emit(seeds, "ri-base")
        for pred, choice in choices:
            emit(vector(pred, choice, subst), "ri-step")
        deps = tuple(range(begin, len(g.checks)))
        for p, ref in subst.items():
            self.facts[p] = (ref, deps)
        self.stats.update(models=1, relations=len(model), arms=len(arms), obligations=len(deps))
        self.records.append(
            {
                "function": f.fn.name,
                "header": desc["header"],
                "state": names,
                "projection_bits": 32,
                "types": [str(p.type) for p in phis],
                "equations": model,
                "backedge_paths": len(arms),
                "checks": deps,
            }
        )
