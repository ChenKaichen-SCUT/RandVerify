"""Trusted fixed-size lowering through SymPy DomainMatrix -> DDM -> dense."""
from copy import copy
from hashlib import sha256
import inspect

from frontend import Obligation, Program, Unknown
from sympy_case import Integers, Term, checked_library


def library():
    from sympy.polys.matrices.ddm import DDM
    from sympy.polys.matrices.domainmatrix import DomainMatrix
    dense = checked_library()
    for obj, expected in (
        (DomainMatrix, "32f8d647343894acd7dab0a5f2646da6221749eeb8d7fc7a38cad3afc8ac70f0"),
        (DDM, "78c294cbc5f59104c41b597b171fcbe0b1bd26ab3d974284c25610c25725e83a"),
        (dense, "4587688151de599a1e3bde0e6a5d667f5b09be3f899b24bf6da462f3e77d466b"),
    ):
        module = inspect.getmodule(obj)
        if sha256(inspect.getsource(module).encode()).hexdigest() != expected:
            raise Unknown(f"unexpected SymPy module {module.__name__}")
    return DomainMatrix, DDM


def dense_matrix(values):
    dm, ddm = library()
    n = len(values)
    return dm.from_rep(ddm(values, (n, n), Integers))


def cayley(matrix, coeff):
    """Separately written Horner evaluator, without calling SymPy matmul."""
    n = len(matrix)
    b = [[coeff[0] if i == j else 0 for j in range(n)] for i in range(n)]
    for c in coeff[1:]:
        b = [[sum((b[i][k]*matrix[k][j] for k in range(n)), c if i == j else 0)
              for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(n):
            yield f"p(A)[{i},{j}]", b[i][j]


def traces(a, coeff):
    n = len(a.rep)
    tr = sum(a.rep[i][i] for i in range(n))
    square = a.matmul(a).rep
    tr2 = sum(square[i][i] for i in range(n))
    yield "trace", coeff[1] + tr
    yield "second coefficient", 2*coeff[2] + tr2 + (-(tr*tr))


class MatrixGraph:
    """Append disjoint specification fragments to a shared coefficient graph."""
    def __init__(self, n):
        if not 2 <= n <= 20:
            raise Unknown("expected 2..20 for the matrix contract")
        self.n = n
        self.p = p = Program.integer_graph(
            [f"a_{i}_{j}" for i in range(n) for j in range(n)], f"dm:{n}")
        self.matrix = [[Term(p, n*i+j) for j in range(n)] for i in range(n)]
        self.a = dense_matrix(self.matrix)
        self.coeff = self.a.charpoly_berk()
        if len(self.coeff) != n+1:
            raise Unknown("unexpected characteristic polynomial length")
        self.parts = {"monic": [Obligation(0, self.matrix[0][0].index(self.coeff[0]+(-1)), "monic")]}

    def view(self, kind):
        requested = {"ch": ["ch"], "traces": ["traces"], "all": ["ch","traces"]}[kind]
        goals = self.parts["monic"][:]
        for k in requested:
            if k not in self.parts:
                residuals = (cayley(self.matrix, self.coeff) if k == "ch" else
                             traces(self.a, self.coeff))
                self.parts[k] = [Obligation(0, self.matrix[0][0].index(v), label)
                                 for label, v in residuals]
            goals.extend(self.parts[k])
        q = copy(self.p)
        q.entry += ":" + kind
        q.obligations = goals
        return q
