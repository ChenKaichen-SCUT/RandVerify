"""Prove the full characteristic polynomial contract of a fixed SymPy source slice."""

import argparse
import json
import math
import secrets
import sys
from fractions import Fraction
from time import perf_counter

from dense_ast import DENSE_SHA, DenseLowering
from engine import concrete_values, exact
from frontend import Obligation, Unknown
from hybrid import probability, verify_vcs

METHODS = ("det", "newton", "exact", "z3", "cvc5")


def determinant(matrix):
    """Fraction-free elimination with row pivoting, using only exact integers."""
    a = [list(row) for row in matrix]
    n = len(a)
    sign = prev = 1
    for k in range(n - 1):
        pivot = next((i for i in range(k, n) if a[i][k]), None)
        if pivot is None:
            return 0
        if k != pivot:
            a[k], a[pivot] = a[pivot], a[k]
            sign *= -1
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                x = a[i][j] * a[k][k] - a[i][k] * a[k][j]
                a[i][j], rem = divmod(x, prev)
                if rem:
                    raise Unknown("inexact determinant division")
        prev = a[k][k]
    return sign * a[-1][-1]


def powers(a):
    """Generate tr(A^i) for i=1..n without constructing every matrix power."""
    n = len(a)
    ids = range(n)
    m = math.isqrt(n - 1) + 1

    def matmul(x, y):
        return [[sum(x[i][k] * y[k][j] for k in ids) for j in ids] for i in ids]

    full = {1: a}
    for j in range(2, m + 1):
        full[j] = matmul(full[j - 1], a)
    for k in range(2 * m, n + 1, m):
        full[k] = matmul(full[k - m], full[m])
    for k in range(1, n + 1):
        if k in full:
            yield sum(full[k][i][i] for i in ids)
        else:
            r = k % m
            yield sum(full[k - r][i][j] * full[r][j][i] for i in ids for j in ids)


def newton_residuals(a, c):
    traces = list(powers(a))
    yield c[0] + (-1)
    for k in range(1, len(c)):
        yield k * c[k] + sum(c[k - i] * traces[i - 1] for i in range(1, k + 1))


def newton_graph(g):
    g.p.obligations = [
        Obligation(0, r.i, "monic" if i == 0 else f"Newton {i}")
        for i, r in enumerate(newton_residuals(g.a, g.coeff))
    ]
    return g.p


def fingerprint(g, delta):
    """Identity in the n^2 matrix entries and one extra indeterminate t."""
    p, n = g.p, g.n
    d = max([n] + [p.nodes[c.i].degree + n - i for i, c in enumerate(g.coeff)])
    size = (d * delta.denominator + delta.numerator - 1) // delta.numerator
    bits = (size - 1).bit_length()
    if bits > 4096:
        raise Unknown("probability budget needs more than 4096 bits per coordinate")
    data = [secrets.randbits(bits) for _ in p.inputs]
    t = secrets.randbits(bits)
    values = concrete_values(p, data, 0)
    c = [values[term.i] for term in g.coeff]
    lhs = 0
    for x in c:
        lhs = lhs * t + x
    a = [data[i * n : (i + 1) * n] for i in range(n)]
    rhs = determinant(
        [[(t if i == j else 0) - v for j, v in enumerate(row)] for i, row in enumerate(a)]
    )
    stats = {"total_degree_bound": d, "bits_per_coordinate": bits, "coordinates": len(data) + 1}
    if lhs != rhs:
        # Independently check a violated coefficient equation before reporting FAIL.
        bad = next((i for i, r in enumerate(newton_residuals(a, c)) if r), None)
        if bad is None:
            raise Unknown("determinant and Newton checks disagree on the witness")
        return dict(
            stats,
            verdict="FAIL",
            counterexample={
                "matrix": a,
                "t": t,
                "polynomial": lhs,
                "determinant": rhs,
                "failed_equation": bad,
            },
        )
    return dict(stats, verdict="PROBABLY_VALID", error_upper=str(Fraction(d, 1 << bits)))


def check(n, method="det", delta="1e-12", limit=500000, timeout_ms=3000):
    start = perf_counter()
    result = {"n": n, "method": method, "delta": str(delta), "dense_sha256": DENSE_SHA}
    try:
        budget = probability(delta)
        if method not in METHODS or limit < 1 or timeout_ms < 1:
            raise Unknown("invalid method or resource budget")
        g = DenseLowering(n)
        t = perf_counter()
        result.update(
            kernel_nodes=g.kernel_nodes, calls=dict(g.calls), source_ms=round((t - start) * 1000, 3)
        )
        if method != "det":
            p = newton_graph(g)
            result["obligations"] = len(p.obligations)
        t2 = perf_counter()
        result.update(nodes=len(g.p.nodes), spec_graph_ms=round((t2 - t) * 1000, 3))
        if method == "det":
            out = fingerprint(g, budget)
        elif method in ("z3", "cvc5"):
            out = exact(p, timeout_ms, backend=method)
        else:
            out = verify_vcs(
                p,
                budget,
                adaptive=True,
                deterministic=method == "exact",
                limit=limit,
                timeout_ms=timeout_ms,
            )
        result.update(out, check_ms=round((perf_counter() - t2) * 1000, 3))
        if out["verdict"] == "VALID":
            result["error_upper"] = "0"
    except (
        Unknown,
        ValueError,
        TypeError,
        RecursionError,
        IndexError,
        ImportError,
        AttributeError,
        OSError,
        OverflowError,
        MemoryError,
        KeyError,
    ) as e:
        result.update(verdict="UNKNOWN", reason=str(e) or type(e).__name__)
    result["total_ms"] = round((perf_counter() - start) * 1000, 3)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("--method", choices=METHODS, default="det")
    parser.add_argument("--delta", default="1e-12")
    parser.add_argument("--max-states", type=int, default=500000)
    parser.add_argument("--timeout-ms", type=int, default=3000)
    args = parser.parse_args()
    report = check(args.n, args.method, args.delta, args.max_states, args.timeout_ms)
    print(json.dumps(report, indent=2))
    sys.exit({"FAIL": 1, "UNKNOWN": 2}.get(report["verdict"], 0))
