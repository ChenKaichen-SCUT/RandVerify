"""Finite mathematical-integer programs. Compile each property to a Boolean violation DAG."""

import ast
from dataclasses import dataclass
from math import prod
from operator import add, and_, eq, floordiv, le, lt, mod, mul, not_, or_, sub, xor

from frontend import Unknown

OPS = {
    "+": add,
    "-": sub,
    "*": mul,
    "//": floordiv,
    "%": mod,
    "^": xor,
    "min": min,
    "max": max,
    "=": eq,
    "<": lt,
    "<=": le,
    "!": not_,
    "&": and_,
    "|": or_,
    "?": lambda c, a, b: a if c else b,
}
BOOL = {"=", "<", "<=", "!", "&", "|", "bool"}
ARITH = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.BitXor: "^",
}
PROPERTIES = (
    "assertion",
    "bounds",
    "conservation",
    "sorting",
    "linear",
    "affine",
    "monotone",
    "idempotent",
)


def require(ok, why):
    if not ok:
        raise Unknown(why)


def volume(box):
    return prod(b - a + 1 for a, b in box)


def literal(node):
    x = ast.literal_eval(node)
    require(
        type(x) is int and x.bit_length() <= 256, "expected an integer literal of at most 256 bits"
    )
    return x


def signature(f):
    a = f.args
    names = tuple(x.arg for x in a.args)
    require(
        not (
            f.decorator_list
            or f.returns
            or getattr(f, "type_params", ())
            or a.posonlyargs
            or a.kwonlyargs
            or a.vararg
            or a.kwarg
            or a.defaults
            or any(x.annotation for x in a.args)
        ),
        "only simple positional parameters",
    )
    require(
        len(names) == len(set(names)) and not set(names) & {"program", "spec", "min", "max", "sum"},
        "duplicate or reserved parameter",
    )
    return names


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple
    value: int | bool | None = None


class Graph:
    def __init__(self, source):
        require(len(source) <= 100000, "source limit")
        self.nodes, self.index, self.calls = [], {}, []
        self.names, self.box, self.cuts = [], [], set()
        self.funcs = {}
        self.inputs = {}
        self.work = 0
        tree = ast.parse(source)
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef):
                require(
                    stmt.name in ("program", "spec") and stmt.name not in self.funcs,
                    "unexpected function",
                )
                self.funcs[stmt.name] = stmt
                signature(stmt)
            else:
                require(
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "domain"
                    and isinstance(stmt.value, ast.Dict)
                    and not self.inputs,
                    "expected a single literal domain",
                )
                require(0 < len(stmt.value.keys) <= 64, "domain must have 1..64 axes")
                for key, val in zip(stmt.value.keys, stmt.value.values, strict=True):
                    require(
                        isinstance(key, ast.Constant)
                        and type(key.value) is str
                        and key.value not in self.inputs
                        and isinstance(val, ast.Tuple)
                        and len(val.elts) == 2,
                        "expected unique names and (lo, hi) ranges",
                    )
                    lo, hi = map(literal, val.elts)
                    require(lo <= hi, "empty range")
                    self.inputs[key.value] = (lo, hi)
        require(self.inputs and "program" in self.funcs, "missing domain or program")

    def node(self, op, *args, value=None):
        self.work += 1
        require(self.work <= 50000, "expression expansion limit")
        nd = Node(op, args, value)
        if nd not in self.index:
            require(len(self.nodes) < 10000, "DAG limit")
            self.index[nd] = len(self.nodes)
            self.nodes.append(nd)
        return self.index[nd]

    def const(self, x):
        return self.node("bool" if type(x) is bool else "int", value=x)

    def axis(self, name, limits):
        i = len(self.box)
        self.names.append(name)
        self.box.append(limits)
        require(volume(self.box).bit_length() <= 257, "probe space exceeds bit limit")
        return self.node("var", value=i)

    def scalar(self, x, boolean=False):
        require(
            type(x) is int and (self.nodes[x].op in BOOL) == boolean,
            "expected Boolean" if boolean else "expected integer",
        )
        return x

    def vector(self, x):
        require(
            isinstance(x, tuple) and 0 < len(x) <= 64,
            "expected a nonempty tuple of at most 64 integers",
        )
        return tuple(self.scalar(y) for y in x)

    def combine(self, op, terms):
        ans = self.const(op == "&")
        for y in terms:
            ans = self.node(op, ans, self.scalar(y, True))
        return ans

    def total(self, v):
        acc = self.const(0)
        for y in self.vector(v):
            acc = self.node("+", acc, y)
        return acc

    def expr(self, x, env, in_spec):
        def e(y):
            return self.expr(y, env, in_spec)

        def num(y):
            return self.scalar(e(y))

        if isinstance(x, ast.Constant):
            return self.const(x.value if type(x.value) is bool else literal(x))
        if isinstance(x, ast.Name) and x.id in env:
            return env[x.id]
        if isinstance(x, ast.Tuple):
            return self.vector(tuple(num(a) for a in x.elts))
        if isinstance(x, ast.Subscript):
            v, idx = self.vector(e(x.value)), literal(x.slice)
            require(0 <= idx < len(v), "invalid constant index")
            return v[idx]
        if isinstance(x, ast.UnaryOp):
            if isinstance(x.op, ast.Not):
                return self.node("!", self.scalar(e(x.operand), True))
            if isinstance(x.op, ast.USub):
                if isinstance(x.operand, ast.Constant):
                    return self.const(literal(x))
                return self.node("-", self.const(0), num(x.operand))
        if isinstance(x, ast.BinOp) and type(x.op) in ARITH:
            return self.node(ARITH[type(x.op)], num(x.left), num(x.right))
        if isinstance(x, ast.BoolOp):
            return self.combine("&" if isinstance(x.op, ast.And) else "|", map(e, x.values))
        if isinstance(x, ast.Compare):
            left = num(x.left)
            terms = []
            for cmp_, arg in zip(x.ops, x.comparators, strict=True):
                right = num(arg)
                op = {
                    ast.Eq: "=",
                    ast.NotEq: "=",
                    ast.Lt: "<",
                    ast.Gt: "<",
                    ast.LtE: "<=",
                    ast.GtE: "<=",
                }.get(type(cmp_))
                require(op, "unsupported comparison")
                a, b = (right, left) if isinstance(cmp_, (ast.Gt, ast.GtE)) else (left, right)
                r = self.node(op, a, b)
                terms.append(self.node("!", r) if isinstance(cmp_, ast.NotEq) else r)
                left = right
            return self.combine("&", terms)
        if isinstance(x, ast.IfExp):
            c, a, b = self.scalar(e(x.test), True), e(x.body), e(x.orelse)

            def choose(p, q):
                return self.node("?", c, self.scalar(p), self.scalar(q))

            if isinstance(a, tuple) and isinstance(b, tuple):
                require(len(a) == len(b), "conditional length mismatch")
                return tuple(choose(p, q) for p, q in zip(a, b, strict=True))
            return choose(a, b)
        if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and not x.keywords:
            name = x.func.id
            if name == "program" and in_spec:
                return self.call("program", tuple(num(y) for y in x.args))
            if name in ("min", "max") and len(x.args) == 2:
                return self.node(name, *map(num, x.args))
            if name == "sum" and len(x.args) == 1:
                return self.total(e(x.args[0]))
        raise Unknown(f"unsupported expression at line {x.lineno}")

    def call(self, name, args):
        f = self.funcs[name]
        sig = signature(f)
        require(len(sig) == len(args), "argument count")
        env = dict(zip(sig, args, strict=True))
        for stmt in f.body[:-1]:
            require(
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id not in ("program", "spec", "sum", "min", "max"),
                "only local assignments before return",
            )
            env[stmt.targets[0].id] = self.expr(stmt.value, env, name == "spec")
        last = f.body[-1]
        require(isinstance(last, ast.Return) and last.value is not None, "missing final return")
        result = self.expr(last.value, env, name == "spec")
        if name == "program":
            self.calls.append((args, result))
        return result

    def evaluate(self, point, details=False):
        require(
            len(point) == len(self.box)
            and all(
                type(x) is int and a <= x <= b for x, (a, b) in zip(point, self.box, strict=True)
            ),
            "outside probe domain",
        )
        vals = []
        for nd in self.nodes:
            if nd.op == "var":
                v = point[nd.value]
            elif not nd.args:
                v = nd.value
            else:
                v = OPS[nd.op](*(vals[j] for j in nd.args))
            vals.append(v)
        if not details:
            return vals[self.bad]

        def read(ref):
            return [vals[x] for x in ref] if isinstance(ref, tuple) else vals[ref]

        return {
            "probe": dict(zip(self.names, point, strict=True)),
            "violated": vals[self.bad],
            "calls": [{"args": read(args), "output": read(out)} for args, out in self.calls],
        }

    def decode(self, point):
        """Recover original inputs from disjoint (anchor, shifted offset) pairs."""
        if not self.shifts:
            return point
        raw = list(point)
        for j, i in self.shifts.items():
            lo, hi = self.box[j]
            raw[j] = lo + (point[i] + point[j] - 2 * lo) % (hi - lo + 1)
        return tuple(raw)

    def choose_axes(self, enable):
        self.labels = list(self.names)
        self.shifts = {}
        self.equality_axes = {}
        if not enable:
            return
        used = set()
        for nd in self.nodes:
            if nd.op != "=":
                continue
            a, b = (self.nodes[k] for k in nd.args)
            if a.op != "var" or b.op != "var" or a == b:
                continue
            i, j = sorted((a.value, b.value))
            lo, hi = self.box[i]
            if self.box[i] != self.box[j] or hi - lo < 2:
                continue
            if not used.intersection((i, j)):
                self.shifts[j] = i
                used.update((i, j))
                self.labels[j] = f"@shift({self.names[i]},{self.names[j]})"
                self.cuts.add((j, lo + 1))
            if self.shifts.get(j) == i:
                self.equality_axes[nd] = j

    def build(self, prop, metric, size, shifts=True):
        self.prop = prop
        require(prop in PROPERTIES, "unknown property")
        target = "spec" if prop == "assertion" else "program"
        require(
            target in self.funcs and set(signature(self.funcs[target])) == set(self.inputs),
            "domain must match selected entry",
        )
        order = signature(self.funcs[target])
        self.input_count = volume(self.inputs.values())
        self.beta = 1
        relation = prop in ("linear", "affine", "monotone", "idempotent")
        if metric == "auto":
            metric = "hamming" if relation else "test" if prop == "assertion" else "input"
        require(
            metric == "test"
            or (metric == "hamming" and relation)
            or (metric == "input" and not relation and prop != "assertion")
            or (metric == "coordinate" and prop == "sorting"),
            "metric unsupported for this property",
        )
        self.metric = metric

        def variables(prefix):
            return tuple(self.axis(prefix + k, self.inputs[k]) for k in order)

        x = variables("")
        f = lambda args: self.scalar(self.call("program", args))
        n, c = self.node, self.const
        conditions = []
        self.range_check = None
        if prop == "assertion":
            conditions.append(self.scalar(self.call("spec", x), True))
        elif prop == "bounds":
            require(type(size) is int and 0 < size <= 2**256, "bounds needs positive --size")
            y = f(x)
            conditions.extend([n("<=", c(0), y), n("<", y, c(size))])
        elif prop in ("conservation", "sorting"):
            out = self.vector(self.call("program", x))
            if prop == "conservation":
                conditions.append(n("=", self.total(out), self.total(x)))
            else:
                require(len(out) == len(x), "sorting needs one output per input element")
                ref = list(x)
                for i in range(1, len(x)):
                    for j in range(i, 0, -1):
                        a, b = ref[j - 1 : j + 1]
                        ref[j - 1 : j + 1] = [n("min", a, b), n("max", a, b)]
                if metric == "coordinate":
                    index = self.axis("@coordinate", (0, len(x) - 1))
                for j, (a, b) in enumerate(zip(ref, out, strict=True)):
                    check = n("=", a, b)
                    if metric == "coordinate":
                        check = n("|", n("!", n("=", index, c(j))), check)
                    conditions.append(check)
        elif prop in ("linear", "affine"):
            require(all(pair == (0, 1) for pair in self.inputs.values()), "requires bit inputs")
            y = variables("y.")
            fx, fy = f(x), f(y)
            self.range_check = (fx, 0, 1)
            mix = tuple(n("^", a, b) for a, b in zip(x, y, strict=True))
            value = n("^", fx, fy)
            self.beta = 3
            if prop == "affine":
                z = variables("z.")
                mix = tuple(n("^", a, b) for a, b in zip(mix, z, strict=True))
                value = n("^", value, f(z))
                self.beta = 4
            conditions.append(n("=", value, f(mix)))
        else:
            require(len(x) == 1, "requires one ordered input")
            ((lo, hi),) = self.box
            fx = f(x)
            self.beta = self.input_count
            if prop == "idempotent":
                self.range_check = (fx, lo, hi)
                conditions.append(n("=", fx, f((fx,))))
            else:
                i = x[0]
                for k in range((hi - lo).bit_length()):
                    width = c(2 ** (k + 1))
                    start = n("*", n("//", n("-", i, c(lo)), width), width)
                    pivot = n("min", n("+", start, c(lo + 2**k - 1)), c(hi))
                    fp = f((pivot,))
                    conditions.extend(
                        [
                            n("|", n("!", n("<", i, pivot)), n("<=", fx, fp)),
                            n("|", n("!", n("<", pivot, i)), n("<=", fp, fx)),
                        ]
                    )
        if metric != "hamming":
            self.beta = 1
        self.bad = n("!", self.combine("&", conditions))
        self.box = tuple(self.box)
        self.choose_axes(shifts)
        for nd in self.nodes:
            if nd.op not in ("=", "<", "<="):
                continue
            left, right = (self.nodes[i] for i in nd.args)
            for a, b in ((left, right), (right, left)):
                if a.op == "var" and b.op == "int" and a.value not in self.shifts:
                    lo, hi = self.box[a.value]
                    if hi - lo > 1:
                        for cut in (b.value, b.value + 1):
                            if lo < cut <= hi:
                                self.cuts.add((a.value, cut))
        return self
