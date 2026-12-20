"""A pinned, trusted, shape-specialized frontend for SymPy's dense kernels.

The generic algorithms below have data-independent control for a fixed square
shape. Never use this adapter to execute arbitrary user code.
"""
from hashlib import sha256
from inspect import getsource
from operator import mul

from frontend import Program, Obligation, Unknown


def checked_library():
    import sympy
    from sympy.polys.matrices import dense
    if sympy.__version__ != "1.14.0" or dense.mul is not mul:
        raise Unknown("requires an unmodified SymPy 1.14.0 installation")
    for fn, digest in (
        (dense.ddm_berk, "a3045fe5f405f48c91e8de810b78e408a231f5d496d9691bb25481941848164b"),
        (dense.ddm_imatmul, "29d2f08a7bcb1b891861269a10e362b9b82f84836e4309214f29281f79b4e930"),
    ):
        if sha256(getsource(fn).encode()).hexdigest() != digest:
            raise Unknown("changed SymPy source: " + fn.__name__)
    return dense


class Integers:
    zero, one = 0, 1


class Term:
    __slots__ = ("p", "i")

    def __init__(self, p, i):
        self.p, self.i = p, i

    def index(self, x):
        if type(x) is int:
            return self.p.number(x)
        if type(x) is not Term or x.p is not self.p:
            raise Unknown("unexpected element of the integer ring")
        return x.i

    def __add__(self, other):
        return Term(self.p, self.p.binary("+", self.i, self.index(other), None))

    __radd__ = __add__

    def __mul__(self, other):
        return Term(self.p, self.p.binary("*", self.i, self.index(other), None))

    __rmul__ = __mul__

    def __neg__(self):
        return Term(self.p, self.p.binary("-", self.p.number(0), self.i, None))

    def __bool__(self):
        raise Unknown("data-dependent control in the specialized kernel")

    def __eq__(self, other):
        raise Unknown("data-dependent comparison in the specialized kernel")


def residuals(lib, matrix, corrupt=False):
    """Use Horner's rule to test monicity and p_A(A) = 0 over the integers."""
    n = len(matrix)
    coefficients = [row[0] for row in lib.ddm_berk(matrix, Integers)]
    if len(coefficients) != n + 1:
        raise Unknown("unexpected coefficient count")
    if corrupt:
        coefficients[-1] += 1
    yield "monic", coefficients[0] + (-1)
    acc = [[coefficients[0] if i == j else 0 for j in range(n)] for i in range(n)]
    for c in coefficients[1:]:
        out = [[c if i == j else 0 for j in range(n)] for i in range(n)]
        lib.ddm_imatmul(out, acc, matrix)
        acc = out
    for i, row in enumerate(acc):
        for j, value in enumerate(row):
            yield f"p(A)[{i},{j}] == 0", value


def build(n, corrupt=False):
    if not 1 <= n <= 20:
        raise Unknown("supported square dimensions are 1..20")
    lib = checked_library()
    names = [f"a_{i}_{j}" for i in range(n) for j in range(n)]
    p = Program.integer_graph(names, f"sympy_ch_{n}" + ("_mutant" if corrupt else ""))
    matrix = [[Term(p, i*n+j) for j in range(n)] for i in range(n)]
    for label, value in residuals(lib, matrix, corrupt):
        root = matrix[0][0].index(value)
        p.obligations.append(Obligation(0, root, label))
    return p


def native_violations(n, data, corrupt=False):
    matrix = [[data.get(f"a_{i}_{j}", 0) for j in range(n)] for i in range(n)]
    return [label for label, value in residuals(checked_library(), matrix, corrupt) if value]
