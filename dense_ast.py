"""Static, shape-specialized lowering of two pinned SymPy matrix kernels.

Only read source files. List objects here model slots containing graph references.
No import, compilation, or evaluation of target functions is involved.
"""

import ast
from collections import Counter
from hashlib import sha256
from importlib.metadata import distribution

from frontend import Program, Unknown
from sympy_case import Term

DENSE_SHA = "4587688151de599a1e3bde0e6a5d667f5b09be3f899b24bf6da462f3e77d466b"
KERNELS = {"ddm_berk", "ddm_imatmul"}
RING = object()


def kernels():
    pkg = distribution("sympy")
    path = pkg.locate_file("sympy/polys/matrices/dense.py")
    source = path.read_text(encoding="utf-8")
    if pkg.version != "1.14.0" or sha256(source.encode()).hexdigest() != DENSE_SHA:
        raise Unknown("expected the pinned SymPy 1.14.0 dense.py")
    tree = ast.parse(source)
    found = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in KERNELS}
    if set(found) != KERNELS:
        raise Unknown("missing dense kernels")
    return found


def fixed(x):
    if type(x) is not int:
        raise Unknown("expected a statically known integer")
    return x


class Returned(Exception):
    pass


class DenseLowering:
    """Each source construct below is specialized to the pinned syntax."""

    def __init__(self, n):
        if type(n) is not int or not 1 <= n <= 20:
            raise Unknown("expected dimension 1..20")
        self.functions = kernels()
        self.calls = Counter()
        self.n = n
        names = [f"a_{i}_{j}" for i in range(n) for j in range(n)]
        self.p = Program.integer_graph(names, f"dense.ddm_berk:{n}")
        self.a = [[Term(self.p, i * n + j) for j in range(n)] for i in range(n)]
        # Keep an independent input grid for the specification.
        out = self.inline("ddm_berk", [[row[:] for row in self.a], RING])
        if len(out) != n + 1 or any(len(row) != 1 for row in out):
            raise Unknown("unexpected coefficient shape")
        self.coeff = [row[0] for row in out]
        self.kernel_nodes = len(self.p.nodes)

    def inline(self, name, args):
        fn = self.functions[name]
        self.calls[name] += 1
        env = dict(zip([p.arg for p in fn.args.args], args, strict=True))
        try:
            self.block(fn.body, env)
        except Returned as ret:
            return ret.args[0]
        return None

    def dot(self, x, y, start):
        # Drop literal zeros before propagating syntactic degree bounds.
        zero = self.p.number(0)
        acc = start
        for a, b in zip(x, y, strict=True):
            if a.i == zero or b.i == zero:
                continue
            term = a * b
            acc = term if acc.i == zero else acc + term
        return acc

    def expr(self, node, env):
        def sub(n):
            return self.expr(n, env)

        match node:
            case ast.Name(id=x):
                return env[x]
            case ast.Constant(value=c) if type(c) is int:
                return c
            case ast.Attribute(value=x, attr=k) if k in ("one", "zero") and sub(x) is RING:
                return Term(self.p, self.p.number(int(k == "one")))
            case ast.Slice(lower=lo, upper=None, step=None):
                return slice(fixed(sub(lo)), None)
            case ast.Subscript(value=x, slice=index):
                return sub(x)[sub(index)]
            case ast.List(elts=elts):
                return [sub(x) for x in elts]
            case ast.ListComp(
                elt=body,
                generators=[
                    ast.comprehension(target=ast.Name(id=key), iter=items, ifs=[], is_async=0)
                ],
            ):
                return [self.expr(body, {**env, key: v}) for v in sub(items)]
            case ast.UnaryOp(op=ast.USub(), operand=x):
                return -sub(x)
            case ast.UnaryOp(op=ast.Not(), operand=x):
                return not fixed(sub(x))
            case ast.BinOp(left=x, op=ast.Mult(), right=y):
                return sub(x) * fixed(sub(y))  # row allocation
            case ast.BinOp(left=x, op=ast.Add(), right=y):
                return fixed(sub(x)) + fixed(sub(y))
            case ast.BinOp(left=x, op=ast.Sub(), right=y):
                return fixed(sub(x)) - fixed(sub(y))
            case ast.Compare(left=x, ops=[ast.Eq()], comparators=[y]):
                return fixed(sub(x)) == fixed(sub(y))
            case ast.Compare(left=x, ops=[ast.NotEq()], comparators=[y]):
                return fixed(sub(x)) != fixed(sub(y))
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in KERNELS:
                return self.inline(name, [sub(x) for x in args])
            case ast.Call(func=ast.Name(id="len"), args=[x]):
                return len(sub(x))
            case ast.Call(func=ast.Name(id="range"), args=args):
                return range(*(fixed(sub(x)) for x in args))
            case ast.Call(
                func=ast.Name(id="list"),
                args=[ast.Call(func=ast.Name(id="zip"), args=[ast.Starred(value=x)])],
            ):
                return list(zip(*sub(x), strict=True))
            case ast.Call(func=ast.Name(id="enumerate"), args=[x]):
                return enumerate(sub(x))
            case ast.Call(func=ast.Name(id="zip"), args=[x, y]):
                return zip(sub(x), sub(y), strict=True)
            case ast.Call(
                func=ast.Name(id="sum"),
                args=[ast.Call(func=ast.Name(id="map"), args=[ast.Name(id="mul"), x, y]), start],
            ):
                return self.dot(sub(x), sub(y), sub(start))
        raise Unknown(f"unhandled kernel expression at {node.lineno}")

    def bind(self, left, value, env):
        match left:
            case ast.Name(id=name):
                env[name] = value
            case ast.Tuple(elts=items):
                for item, entry in zip(items, value, strict=True):
                    self.bind(item, entry, env)
            case ast.Subscript(value=x, slice=i):
                self.expr(x, env)[fixed(self.expr(i, env))] = value
            case _:
                raise Unknown(f"unhandled kernel update at {left.lineno}")

    def block(self, body, env):
        for node in body:
            match node:
                case ast.Expr(value=ast.Constant(value=str())):
                    pass
                case ast.Expr(value=ast.Call() as call):
                    self.expr(call, env)
                case ast.Assign(targets=[lhs], value=rhs):
                    self.bind(lhs, self.expr(rhs, env), env)
                case ast.Return(value=x):
                    raise Returned(self.expr(x, env))
                case ast.If(test=test, body=yes, orelse=no):
                    b = self.expr(test, env)
                    if type(b) is not bool:
                        raise Unknown("expected a statically known condition")
                    self.block(yes if b else no, env)
                case ast.For(target=lhs, iter=items, body=loop, orelse=[]):
                    for x in self.expr(items, env):
                        self.bind(lhs, x, env)
                        self.block(loop, env)
                case _:
                    raise Unknown(f"unhandled kernel statement at {node.lineno}")
