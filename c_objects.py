"""Finite objects. Local references name their frame slot; borrowed targets are read-only."""

from dataclasses import dataclass

from pycparser import c_ast as C

from c_ir import Value
from c_units import reject
from frontend import Unknown


@dataclass(frozen=True)
class Aggregate:
    kind: tuple
    cells: dict


@dataclass(frozen=True)
class Pointer:
    kind: tuple
    root: str | None
    borrowed: object = None

    def target(self, s):
        return s.env[self.root] if self.root is not None else self.borrowed


def scalar(v):
    if not isinstance(v, Value) or v.ref is None:
        raise Unknown("expected initialized integer")
    return v


def isarray(v):
    return isinstance(v, Aggregate) and v.kind[0] == "array"


def cast(g, v, t):
    if not isinstance(t, str):
        raise Unknown("unsupported aggregate or pointer conversion")
    i = scalar(v).ref
    if len(t) > 1:
        width = int(t[1:])
        i = g.node("&", i, g.num((1 << width) - 1))
        if t[0] == "s":
            bit = g.num(1 << (width - 1))
            i = g.node("-", g.node("^", i, bit), bit)
    return Value(i, t)


class Objects:
    def input_object(self, key, kind):
        self.tick(None)
        if isinstance(kind, str):
            return cast(self.g, self.g.var(key, kind), kind)
        if kind[0] == "array":
            return Aggregate(
                kind, {j: self.input_object(f"{key}[{j}]", kind[1]) for j in range(kind[2])}
            )
        if kind[0] != "record":
            raise Unknown("use a wrapper providing concrete pointer storage")
        return Aggregate(
            kind, {k: self.input_object(key + "." + k, t) for k, t in self.records[kind].items()}
        )

    def bind(self, arg, t, caller):
        if isinstance(t, str):
            return cast(self.g, arg, t)
        if isinstance(arg, Pointer) and arg.kind == t:
            return Pointer(t, None, arg.target(caller))
        if isinstance(arg, Aggregate) and arg.kind == t:
            return arg
        raise Unknown("incompatible pointer or record argument")

    def initialize(self, t, init, s, zero=False):
        self.tick(init)
        if isinstance(t, str):
            if init is None:
                return Value(self.g.zero if zero else None, t)
            return cast(self.g, self.eval(init, s), t)
        if t[0] == "ptr":
            if init is None:
                raise Unknown("pointer must be initialized at declaration")
            p = self.eval(init, s)
            if not isinstance(p, Pointer) or p.kind != t:
                reject(init, "expected matching local address")
            return p
        if init is not None and not isinstance(init, C.InitList):
            if t[0] == "record":
                return self.bind(self.eval(init, s), t, s)
            reject(init, "expected array initializer")
        items = init.exprs or [] if init is not None else []
        fields = self.records[t] if t[0] == "record" else dict.fromkeys(range(t[2]), t[1])
        if len(items) > len(fields):
            raise Unknown("excess initializer")
        return Aggregate(
            t,
            {
                k: self.initialize(
                    typ, items[i] if i < len(items) else None, s, zero or init is not None
                )
                for i, (k, typ) in enumerate(fields.items())
            },
        )

    def combine(self, test, a, b):
        if isinstance(a, Aggregate) and isinstance(b, Aggregate) and a.kind == b.kind:
            return Aggregate(
                a.kind, {k: self.combine(test, a.cells[k], b.cells[k]) for k in a.cells}
            )
        return Value(self.g.node("?", test, scalar(a).ref, scalar(b).ref), a.kind)

    def index(self, base, i, n, s):
        g = self.g
        size = len(base.cells) if isarray(base) else 1
        bad = g.node("u>=", i, g.num(size))
        path = g.guard(s.path, bad, True)
        self.check("bounds", path, "[]", i, g.num(size), n)
        if not isarray(base):
            return 0, base
        pos = g.literal(i)
        if pos is not None:
            j = pos if pos < size else 0
            return j, base.cells[j]
        value = base.cells[0]
        for j in range(1, size):
            value = self.combine(g.node("==", i, g.num(j)), base.cells[j], value)
        return ("index", i), value

    def dereference(self, ptr, s, first=True):
        if not isinstance(ptr, Pointer):
            raise Unknown("expected a known pointer")
        base = ptr.target(s)
        if first and isarray(base):
            return ptr.root, [0], base.cells[0]
        return ptr.root, [], base

    def locate(self, n, s):
        if isinstance(n, C.ID) and n.name in s.env:
            return n.name, [], s.env[n.name]
        if isinstance(n, C.UnaryOp) and n.op == "*":
            return self.dereference(self.eval(n.expr, s), s)
        if isinstance(n, C.StructRef):
            if n.type == "->":
                root, steps, base = self.dereference(self.eval(n.name, s), s)
            else:
                root, steps, base = self.locate(n.name, s)
            key = n.field.name
            if not isinstance(base, Aggregate) or key not in base.cells:
                reject(n, "unknown field")
            return root, steps + [key], base.cells[key]
        if isinstance(n, C.ArrayRef):
            root, steps, base = self.locate(n.name, s)
            if isinstance(base, Pointer):
                root, steps, base = self.dereference(base, s, False)
            elif not isarray(base):
                reject(n, "expected array or pointer")
            i = scalar(self.eval(n.subscript, s)).ref
            step, item = self.index(base, i, n, s)
            return root, steps + ([step] if isarray(base) else []), item
        reject(n, "unsupported storage access")

    def address(self, n, s):
        if (
            isinstance(n, C.ArrayRef)
            and isinstance(n.subscript, C.Constant)
            and n.subscript.value == "0"
        ):
            n = n.name
            if isinstance(n, C.ID) and isarray(s.env.get(n.name)):
                return self.eval(n, s)
            reject(n, "expected base of array")
        if not isinstance(n, C.ID) or n.name not in s.env:
            reject(n, "expected local address")
        v = s.env[n.name]
        if isarray(v) or isinstance(v, Pointer):
            reject(n, "nested pointer")
        return Pointer(("ptr", v.kind), n.name)

    def store(self, loc, val, s):
        root, steps, old = loc
        if root is None:
            raise Unknown("write through borrowed parameter")
        if not isinstance(old, Value):
            raise Unknown("only word stores supported")
        new = cast(self.g, val, old.kind)

        def update(v, rest):
            if not rest:
                return new
            head, *tail = rest
            cells = v.cells.copy()
            if isinstance(head, tuple):
                for k, prev in cells.items():
                    cond = self.g.node("==", head[1], self.g.num(k))
                    cells[k] = self.combine(cond, update(prev, tail), prev)
            else:
                cells[head] = update(cells[head], tail)
            return Aggregate(v.kind, cells)

        s.env[root] = update(s.env[root], steps)
