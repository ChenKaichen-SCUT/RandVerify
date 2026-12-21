"""Shared 32-bit value graph, source-level obligations and concrete model checks."""

from dataclasses import dataclass
from typing import NamedTuple

from frontend import Unknown

MASK = (1 << 32) - 1
MIN = -(1 << 31)
MAX = (1 << 31) - 1


def signed(x):
    return x if x <= MAX else x - (1 << 32)


def trunc(a, b):
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def machine(op, args):
    """A word in [0, 2^32). Undefined operations have separate, earlier obligations."""
    a = args[0]
    if op == "!":
        return int(not a)
    if op == "~":
        return MASK ^ a
    if op == "?":
        return args[1] if a else args[2]
    b = args[1]
    if op == "+":
        return (a + b) & MASK
    if op == "-":
        return (a - b) & MASK
    if op == "*":
        return (a * b) & MASK
    if op == "&":
        return a & b
    if op == "|":
        return a | b
    if op == "^":
        return a ^ b
    if op == "&&":
        return int(bool(a) and bool(b))
    if op == "||":
        return int(bool(a) or bool(b))
    if op == "==":
        return int(a == b)
    if op == "!=":
        return int(a != b)
    if op[0] == "s":
        a, b = signed(a), signed(b)
    if op[1:] == "<":
        return int(a < b)
    if op[1:] == "<=":
        return int(a <= b)
    if op[1:] == ">":
        return int(a > b)
    if op[1:] == ">=":
        return int(a >= b)
    if op[1:] in ("/", "%"):
        if not b:
            return 0
        q = trunc(a, b)
        return (q if op[1:] == "/" else a - q * b) & MASK
    raise Unknown(f"unknown word operator {op}")


class Value(NamedTuple):
    ref: int
    kind: str


@dataclass(frozen=True)
class Check:
    kind: str
    path: tuple
    op: str
    a: int
    b: int
    line: int
    column: int
    function: str
    divisor: str | None
    file: str = ""

    def where(self):
        return dict(
            kind=self.kind,
            function=self.function,
            line=self.line,
            column=self.column,
            operator=self.op,
            **({"divisor_expression": self.divisor} if self.divisor is not None else {}),
            **({"file": self.file} if self.file else {}),
        )

    def violated(self, v):
        if not all(bool(v[i]) == truth for i, truth in self.path):
            return False
        if self.kind in ("unwind", "bounds", "reach"):
            return True
        if self.kind == "invariant":
            return v[self.a] != v[self.b]
        if self.kind == "zero":
            return v[self.b] == 0
        a, b = signed(v[self.a]), signed(v[self.b])
        if self.op in ("/", "%"):
            return a == MIN and b == -1
        n = a + b if self.op == "+" else a - b if self.op == "-" else a * b
        return not MIN <= n <= MAX


class Graph:
    def __init__(self):
        self.nodes = []
        self.index = {}
        self.inputs = {}
        self.checks = []
        self.summary_sites = set()
        self.ri_active = False
        self.zero = self.num(0)
        self.one = self.num(1)

    def intern(self, op, args):
        key = op, args
        if key not in self.index:
            if len(self.nodes) >= 200000:
                raise Unknown("value graph budget")
            self.index[key] = len(self.nodes)
            self.nodes.append(key)
        return self.index[key]

    def num(self, n):
        return self.intern("num", (n & MASK,))

    def var(self, name, kind):
        i = self.intern("var", (len(self.inputs),))
        self.inputs[i] = (name, kind)
        return Value(i, kind)

    def literal(self, i):
        op, args = self.nodes[i]
        return args[0] if op == "num" else None

    def node(self, op, *args):
        if op == "?" and args[1] == args[2]:
            return args[1]
        values = [self.literal(i) for i in args]
        if None not in values:
            return self.num(machine(op, values))
        return self.intern(op, args)

    def guard(self, path, ref, truth):
        if path is None:
            return None
        val = self.literal(ref)
        if val is not None:
            return path if bool(val) == truth else None
        if (ref, not truth) in path:
            return None
        if (ref, truth) in path:
            return path
        if len(path) >= 256:
            raise Unknown("path constraint budget")
        return path + ((ref, truth),)

    def condition(self, path):
        c = self.one
        for ref, truth in path:
            c = self.node("&&", c, ref if truth else self.node("!", ref))
        return c

    def replay(self, assignment):
        """Check the earliest violation on a solver assignment without Z3."""
        v = []
        for i, (op, args) in enumerate(self.nodes):
            if op == "var":
                val = assignment[i]
            elif op == "num":
                val = args[0]
            else:
                val = machine(op, [v[j] for j in args])
            v.append(val)
        for k, check in enumerate(self.checks):
            if check.violated(v):
                return k
        return None

    def witness(self, k, data):
        c = self.checks[k]

        def normalize(raw, kind):
            width = int(kind[1:] or "32")
            raw &= (1 << width) - 1
            if kind.startswith("s") and raw >= (1 << (width - 1)):
                return raw - (1 << width)
            return raw

        args = {name: normalize(data[i], kind) for i, (name, kind) in self.inputs.items()}
        return {
            **c.where(),
            "obligation": k + 1,
            "inputs": args,
            "replay": "32-bit graph",
            **({"denominator": 0} if c.kind == "zero" else {}),
        }
