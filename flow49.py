"""Fixed-shape integer tensor dataflow. The two functions are parsed, never executed."""

import ast
import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from frontend import Unknown

MAX_WORDS = 32_000_000
I64 = (1 << 63) - 1


def require(ok, message):
    if not ok:
        raise Unknown(message)


def shape(dims):
    require(
        type(dims) in (list, tuple)
        and 1 <= len(dims) <= 8
        and all(type(i) is int and 0 < i <= 10**7 for i in dims)
        and math.prod(dims) <= 10**15,
        "expected a fixed positive shape",
    )
    return tuple(dims)


def integers(data):
    a = np.asarray(data)
    require(a.dtype.kind in "iu" and 0 < a.size <= MAX_WORDS, "integer array required")
    shape(a.shape)
    require(int(a.min()) >= -I64 and int(a.max()) <= I64, "coefficient range")
    a = np.array(a, dtype=np.int64, order="C", copy=True)
    a.flags.writeable = False
    return a


def magnitude(a):
    return max(-int(a.min()), int(a.max()))


@dataclass(frozen=True, slots=True)
class Node:
    op: str
    args: tuple
    data: object
    dims: tuple
    degree: int
    groups: int
    multi: bool
    homogeneous: bool
    cost: int


class Graph:
    """Integer tensor circuit with structural sharing and conservative degree metadata."""

    def __init__(self, inputs, weights):
        require(type(inputs) is dict and len(inputs) <= 32, "input declaration")
        require(
            type(weights) is dict and not weights.keys() & inputs.keys(), "overlapping declarations"
        )
        self.nodes = []
        self.memo = {}
        self.env = {}
        self.inputs = {}
        self.weights = {}
        self.bounds = {}
        self.pairs = []
        self.total = 0
        for name, dims in inputs.items():
            self.symbol(name)
            i = len(self.inputs)
            self.inputs[name] = self.add(
                Node("input", (), name, shape(dims), 1, 1 << i, True, True, 0)
            )
            self.env[name] = self.inputs[name]
        for name, value in weights.items():
            self.symbol(name)
            a = integers(value)
            self.total += a.size
            require(self.total <= MAX_WORDS, "weight budget")
            self.weights[name] = a
            self.bounds[name] = magnitude(a)
            self.env[name] = self.add(Node("weight", (), name, a.shape, 0, 0, True, True, 0))

    def symbol(self, name):
        require(
            type(name) is str
            and name.isidentifier()
            and name
            not in ("mode", "reshape", "permute", "reference", "candidate", "inputs", "weights"),
            "invalid symbol",
        )

    def add(self, node):
        if node not in self.memo:
            require(
                len(self.nodes) < 150000 and node.degree <= 1024, "circuit size or degree budget"
            )
            self.memo[node] = len(self.nodes)
            self.nodes.append(node)
        return self.memo[node]

    def op(self, op, *args, data=None):
        a = self.nodes[args[0]]
        degree, groups, multi, hom = a.degree, a.groups, a.multi, a.homogeneous
        dims = a.dims
        cost = 0
        if op in ("+", "-", "*", "@", "mode"):
            b = self.nodes[args[1]]
            groups |= b.groups
            multi &= b.multi
            hom &= b.homogeneous
            if op in ("+", "-"):
                degree = max(degree, b.degree)
                hom &= a.groups == b.groups
            else:
                degree += b.degree
                multi &= not (a.groups & b.groups)
            if op == "@":
                require(
                    len(dims) >= 2
                    and dims[:-2] == b.dims[:-2]
                    and len(b.dims) >= 2
                    and dims[-1] == b.dims[-2],
                    "matmul shape or batch mismatch",
                )
                dims = shape((*dims[:-1], b.dims[-1]))
                cost = math.prod(dims) * a.dims[-1]
            elif op == "mode":
                require(
                    b.op == "weight"
                    and len(b.dims) == 2
                    and type(data) is int
                    and 0 <= data < len(dims)
                    and dims[data] == b.dims[1],
                    "invalid mode product",
                )
                dims = shape((*dims[:data], b.dims[0], *dims[data + 1 :]))
                cost = math.prod(dims) * b.dims[1]
            else:
                require(b.dims == dims, "elementwise shape mismatch")
                cost = math.prod(dims)
        elif op == "scale":
            require(type(data) is int and abs(data) <= I64, "integer scale")
            cost = math.prod(dims)
        elif op == "reshape":
            dims = shape(data)
            require(math.prod(dims) == math.prod(a.dims), "reshape size mismatch")
            data = dims
        elif op == "permute":
            require(
                type(data) in (tuple, list)
                and all(type(j) is int for j in data)
                and sorted(data) == list(range(len(dims))),
                "invalid permutation",
            )
            data = tuple(data)
            dims = tuple(dims[j] for j in data)
        else:
            raise Unknown("unsupported operator")
        return self.add(Node(op, args, data, dims, degree, groups, multi, hom, cost))

    def compare(self, left, right):
        require(len(left) == len(right) and len(left) > 0, "output count mismatch")
        for x, y in zip(left, right, strict=True):
            require(self.nodes[x].dims == self.nodes[y].dims, "output shapes differ")
            self.pairs.append((x, y))

    def live(self):
        require(self.pairs, "no output pairs")
        seen = set()
        stack = [i for x, y in self.pairs if x != y for i in (x, y)]
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                stack.extend(self.nodes[i].args)
        return sorted(seen)

    def fingerprint(self):
        h = sha256()
        for n in self.nodes:
            h.update(repr(n).encode())
            if n.op == "weight":
                h.update(memoryview(self.weights[n.data].astype("<i8", copy=False)).cast("B"))
        h.update(repr(self.pairs).encode())
        return h.hexdigest()


def literal(t):
    if isinstance(t, ast.Constant) and type(t.value) is int:
        return t.value
    if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.USub):
        x = literal(t.operand)
        require(type(x) is int, "negative literal")
        return -x
    if isinstance(t, (ast.List, ast.Tuple)):
        return tuple(literal(x) for x in t.elts)
    if isinstance(t, ast.Dict):
        out = {}
        for k, v in zip(t.keys, t.values, strict=True):
            require(
                isinstance(k, ast.Constant) and type(k.value) is str and k.value not in out,
                "unique string keys",
            )
            out[k.value] = literal(v)
        return out
    raise Unknown("expected literal")


def lower(g, f):
    a = f.args
    require(
        not (
            a.posonlyargs
            or a.vararg
            or a.kwonlyargs
            or a.kwarg
            or a.defaults
            or f.decorator_list
            or f.returns
            or getattr(f, "type_params", None)
        )
        and all(not x.annotation for x in a.args)
        and [x.arg for x in a.args] == list(g.inputs),
        "expected the declared inputs in order",
    )
    env = dict(g.env)

    def expr(t):
        if isinstance(t, ast.Name):
            require(t.id in env, "undefined variable")
            return env[t.id]
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.USub):
            return g.op("scale", expr(t.operand), data=-1)
        if isinstance(t, ast.BinOp) and type(t.op) in (ast.Add, ast.Sub, ast.Mult, ast.MatMult):
            if isinstance(t.op, ast.Mult):
                for k, arg in ((t.left, t.right), (t.right, t.left)):
                    if isinstance(k, ast.Constant) or (
                        isinstance(k, ast.UnaryOp) and isinstance(k.operand, ast.Constant)
                    ):
                        return g.op("scale", expr(arg), data=literal(k))
            return g.op(
                {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.MatMult: "@"}[type(t.op)],
                expr(t.left),
                expr(t.right),
            )
        if isinstance(t, ast.Call) and isinstance(t.func, ast.Name) and not t.keywords:
            op = t.func.id
            if op in ("reshape", "permute") and len(t.args) == 2:
                return g.op(op, expr(t.args[0]), data=literal(t.args[1]))
            if op == "mode" and len(t.args) == 3:
                return g.op(op, expr(t.args[0]), expr(t.args[1]), data=literal(t.args[2]))
        raise Unknown("unsupported expression")

    for line in f.body[:-1]:
        require(
            isinstance(line, ast.Assign)
            and len(line.targets) == 1
            and isinstance(line.targets[0], ast.Name),
            "expected single assignment",
        )
        name = line.targets[0].id
        g.symbol(name)
        require(name not in env, "repeated definition")
        env[name] = expr(line.value)
    ret = f.body[-1]
    require(isinstance(ret, ast.Return), "expected return")
    return (
        [expr(x) for x in ret.value.elts] if isinstance(ret.value, ast.Tuple) else [expr(ret.value)]
    )


def parse(source, external=None):
    require(len(source) <= 8000000, "source budget")
    nodes = ast.parse(source).body
    decl = {}
    funcs = {}
    for t in nodes:
        if isinstance(t, ast.FunctionDef):
            require(
                t.name in ("reference", "candidate") and t.name not in funcs, "two function names"
            )
            funcs[t.name] = t
        elif (
            isinstance(t, ast.Assign) and len(t.targets) == 1 and isinstance(t.targets[0], ast.Name)
        ):
            name = t.targets[0].id
            require(
                not funcs and name in ("inputs", "weights") and name not in decl,
                "invalid declaration",
            )
            decl[name] = literal(t.value)
        else:
            raise Unknown("unsupported statement")
    require(len(funcs) == 2 and "inputs" in decl, "missing inputs or function")
    weights = decl.get("weights", {})
    require(type(weights) is dict, "weights must be a dictionary")
    if external is not None:
        require(not weights.keys() & external.keys(), "duplicate weights")
        weights.update(external)
    g = Graph(decl["inputs"], weights)
    g.compare(lower(g, funcs["reference"]), lower(g, funcs["candidate"]))
    return g


def load_weights(path):
    from zipfile import ZipFile

    require(Path(path).stat().st_size <= 300_000_000, "weight archive size")
    with ZipFile(path) as z:
        require(sum(x.file_size for x in z.infolist()) <= 300_000_000, "weight file size")
    with np.load(path, allow_pickle=False) as z:
        require(
            len(z.files) == len(set(z.files)) and len(z.files) <= 8192,
            "duplicate or excessive arrays",
        )
        return {k: z[k] for k in z.files}
