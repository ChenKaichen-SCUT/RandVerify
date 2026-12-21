"""Positive SSA facts on defined prefixes, with a separate direct-call assumption.

No input queries, counterexamples or whole-source verdicts. A failed proof
leaves an instruction unclassified. The graph lives only while LLVM is open.
"""

import re
from collections import Counter, defaultdict

from c_llvm import CMP, read_cfg
from frontend import Unknown


def literal(v):
    return v.get_constant_value() if v.value_kind.name == "constant_int" else None


def false_at_zero(op, constant, width, left, truth):
    """Can substituting the word zero satisfy the edge's comparison?"""
    k = constant
    if op.startswith("s") and k >= 1 << (width - 1):
        k -= 1 << width
    x, y = (0, k) if left else (k, 0)
    relation = op.lstrip("su")
    result = {"eq": x == y, "ne": x != y, "lt": x < y, "le": x <= y, "gt": x > y, "ge": x >= y}[
        relation
    ]
    return result != truth


class Frame:
    def __init__(self, fn, defs, preds):
        self.fn = fn
        self.entry = next(iter(fn.blocks))
        self.defs = defs
        self.preds = preds
        self.args = {a: i for i, a in enumerate(fn.arguments)}
        self.returns = []
        self.blocks = {}

    def plain(self, v):
        """Extensions preserve and reflect nonzero on a concrete word."""
        for _ in range(12):
            node = self.defs.get(v)
            if node is None or node.opcode not in ("zext", "sext"):
                break
            v = next(iter(node.operands))
        return v

    def positions(self, b):
        if b not in self.blocks:
            self.blocks[b] = list(b.instructions)
        return self.blocks[b]


class Flow:
    def __init__(self):
        self.frames = {}
        self.sites = {}
        self.callers = defaultdict(list)
        self.unlinked = defaultdict(list)
        self.exported = defaultdict(list)
        self.metrics = Counter()
        self.memo = {}
        self.edges = {}
        self.direct = False

    def prepare(self, definitions, refs):
        self.catalog = {fn: fn for fn in definitions}
        self.refs = refs
        for fn in definitions:
            if fn.linkage.name == "external":
                self.exported[fn.name].append(fn)

    def ensure(self, symbol):
        if symbol not in self.catalog:
            return None
        fn = self.catalog[symbol]
        if fn not in self.frames:
            defs, preds, calls, returns, divs = read_cfg(fn, self.metrics)
            if divs:
                raise Unknown("index failed to include a division")
            self.register(fn, defs, preds, calls, returns)
            self.link()
        return self.frames[fn]

    def register(self, fn, defs, preds, calls, returns):
        f = Frame(fn, defs, preds)
        self.frames[fn] = f
        for ret in returns:
            args = list(ret.operands)
            if len(args) == 1:
                f.returns.append((args[0], ret.block))
        for call in calls:
            ops = list(call.operands)
            if not ops or ops[-1].value_kind.name != "function":
                continue
            callee = ops.pop()
            self.unlinked[callee].append((f, call.block, ops))
        return f

    def link(self):
        # Declarations in another explicitly supplied unit are conditional
        # on binding that name to the unique matching external definition.
        for symbol, sites in self.unlinked.items():
            target = symbol
            if symbol not in self.catalog:
                options = self.exported.get(symbol.name, [])
                if len(options) != 1:
                    continue
                target = options[0]
            self.callers[target].extend(sites)
            self.metrics["direct_edges"] += len(sites)
        self.unlinked.clear()

    def edge(self, f, condition, truth, value, depth=0):
        if (
            condition is None
            or depth > 8
            or value.value_kind.name in ("undef_value", "poison_value")
        ):
            return False
        cmp = f.defs.get(condition)
        if cmp is None:
            return False
        if (cmp.opcode == "and" and truth) or (cmp.opcode == "or" and not truth):
            return any(self.edge(f, x, truth, value, depth + 1) for x in cmp.operands)
        if cmp.opcode != "icmp":
            return False
        if cmp not in self.edges:
            m = re.search(r"\bicmp\s+([a-z]+)\s+i(1|8|16|32|64)\b", str(cmp))
            rule = None
            if m and m[1] in CMP:
                a, b = cmp.operands
                for x, c, left in [(a, b, True), (b, a, False)]:
                    k = literal(c)
                    if k is not None:
                        rule = (f.plain(x), m[1], k, int(m[2]), left)
                        break
            self.edges[cmp] = rule
        rule = self.edges[cmp]
        return bool(rule and rule[0] == f.plain(value) and false_at_zero(*rule[1:], truth))

    def guarded(self, f, v, block):
        # Walk backwards on every predecessor until an excluding comparison
        # or a definition boundary. No proof by assuming a cycle is safe.
        pending = [(block, 0)]
        seen = set()
        definition = f.defs.get(f.plain(v))
        stop = definition.block if definition is not None else None
        while pending:
            b, depth = pending.pop()
            if b == stop or depth > 32 or len(seen) > 96:
                return False
            if b in seen:
                continue
            seen.add(b)
            incoming = f.preds.get(b, ())
            if not incoming or b == f.entry:
                return False
            for prev, cond, truth in incoming:
                if not self.edge(f, cond, truth, v):
                    pending.append((prev, depth + 1))
        return True

    def memory(self, f, node, depth):
        if re.search(r"\b(?:atomic|volatile)\b", str(node)):
            return False
        ptr = next(iter(node.operands))
        if ptr.value_kind.name in ("undef_value", "poison_value"):
            return False
        b = node.block
        seen = set()
        for level in range(8):
            if b in seen:
                break
            seen.add(b)
            instructions = f.positions(b)
            end = instructions.index(node) if level == 0 else len(instructions)
            for ins in reversed(instructions[:end]):
                op = ins.opcode
                if op in ("load", "store"):
                    if re.search(r"\b(?:atomic|volatile)\b", str(ins)):
                        return False
                    args = list(ins.operands)
                    if args[-1] == ptr:
                        value = ins if op == "load" else args[0]
                        if value.type != node.type:
                            return False
                        return bool(
                            self.prove(f, value, node.block if op == "load" else b, depth + 1)
                        )
                    if op == "store":
                        return False
                elif op in (
                    "call",
                    "callbr",
                    "invoke",
                    "atomicrmw",
                    "cmpxchg",
                    "fence",
                    "va_arg",
                    "catchswitch",
                ):
                    return False
                if ptr == ins:
                    return False
            incoming = f.preds.get(b, ())
            if len(incoming) != 1:
                break
            b = incoming[0][0]
        return False

    def derive(self, f, v, b, depth):
        k = literal(v)
        if k is not None:
            return "literal" if k else None
        if v.value_kind.name in ("undef_value", "poison_value"):
            return None
        if self.guarded(f, v, b):
            return "edge"
        if v in f.args:
            if not self.direct:
                return None
            for fn in self.refs.get(f.fn.name, ()):
                self.ensure(fn)
            sites = self.callers.get(f.fn, ())
            pos = f.args[v]
            if not sites:
                return None
            self.metrics["formal_checks"] += 1
            for caller, block, args in sites:
                if (
                    len(args) != len(f.args)
                    or any(a.type != formal.type for a, formal in zip(args, f.args))
                    or not self.prove(caller, args[pos], block, depth + 1)
                ):
                    return None
            return "parameter"
        node = f.defs.get(v)
        if node is None:
            return None
        op = node.opcode
        args = list(node.operands)
        if op in ("sext", "zext") and self.prove(f, args[0], node.block, depth + 1):
            return "extension"
        if op == "or" and any(self.prove(f, x, node.block, depth + 1) for x in args):
            return "or"
        if op == "mul":
            for x, y in (args, args[::-1]):
                if (literal(x) or 0) & 1 and self.prove(f, y, node.block, depth + 1):
                    return "odd-factor"
        if op == "sub" and literal(args[0]) == 0 and self.prove(f, args[1], node.block, depth + 1):
            return "negation"
        if op == "select":
            for truth, arm in ((True, args[1]), (False, args[2])):
                if not self.edge(f, args[0], truth, arm) and not self.prove(
                    f, arm, node.block, depth + 1
                ):
                    return None
            return "select"
        if op == "phi" and args:
            for arm, prev in zip(args, node.incoming_blocks, strict=True):
                edges = [(c, t) for p, c, t in f.preds[node.block] if p == prev]
                if edges and all(self.edge(f, c, t, arm) for c, t in edges):
                    continue
                if not self.prove(f, arm, prev, depth + 1):
                    return None
            return "phi"
        if op == "load" and self.memory(f, node, depth):
            return "stable-load"
        if op == "call" and args:
            target = self.ensure(args[-1])
            if (
                target is not None
                and target.fn.linkage.name in ("internal", "private")
                and target.returns
                and all(
                    value.type == v.type and self.prove(target, value, block, depth + 1)
                    for value, block in target.returns
                )
            ):
                return "return"
        return None

    def prove(self, f, v, b, depth=0):
        if depth > 32:
            return None
        key = f.fn, v, b
        if key not in self.memo:
            self.memo[key] = None
            self.memo[key] = self.derive(f, v, b, depth)
        return self.memo[key]

    def certificates(self, direct=False):
        self.link()
        local = {}
        conditional = {}
        for i, (f, v, b) in self.sites.items():
            reason = self.prove(f, v, b)
            if reason:
                local[i] = "ssa-" + reason
        if direct:
            self.direct = True
            self.memo.clear()
            for i, (f, v, b) in self.sites.items():
                if i not in local:
                    reason = self.prove(f, v, b)
                    if reason:
                        conditional[i] = "direct-" + reason
        self.metrics["materialized_functions"] = len(self.frames)
        return local, conditional, dict(self.metrics)
