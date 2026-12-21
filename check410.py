"""Optional SMT audit of static cells and support families, independently of interval analysis."""

import argparse
import json
from fractions import Fraction
from math import prod
from pathlib import Path

import z3

from frontend import Unknown
from semantics410 import Graph, require, volume

OPERATIONS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "//": lambda a, b: a / b,
    "%": lambda a, b: a % b,
    "^": lambda a, b: z3.If(a == b, 0, 1),
    "min": lambda a, b: z3.If(a <= b, a, b),
    "max": lambda a, b: z3.If(a >= b, a, b),
    "=": lambda a, b: a == b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "&": lambda a, b: z3.And(a, b),
    "|": lambda a, b: z3.Or(a, b),
}


def member(x, box):
    return z3.And(*(z3.And(lo <= v, v <= hi) for v, (lo, hi) in zip(x, box, strict=True)))


def symbolic(g, x):
    """Separate translation of the shared property DAG to Z3 integer expressions."""
    inputs = list(x)
    for j, i in g.shifts.items():
        lo, hi = g.box[j]
        inputs[j] = lo + ((x[i] - lo) + (x[j] - lo)) % (hi - lo + 1)
    vals = []
    defined = []
    for nd in g.nodes:
        op = nd.op
        args = [vals[k] for k in nd.args]
        if op == "var":
            v = inputs[nd.value]
        elif op == "int":
            v = z3.IntVal(nd.value)
        elif op == "bool":
            v = z3.BoolVal(nd.value)
        elif op == "!":
            v = z3.Not(args[0])
        elif op == "?":
            v = z3.If(*args)
        else:
            a, b = args
            if op in ("//", "%"):
                defined.append(b > 0)
            if op == "^":
                defined.extend([a >= 0, a <= 1, b >= 0, b <= 1])
            v = OPERATIONS[op](a, b)
        vals.append(v)
    if g.range_check:
        k, a, b = g.range_check
        defined.extend([a <= vals[k], vals[k] <= b])
    return vals[g.bad], z3.And(*defined)


def certificate(g, r):
    """Check a partition by containment, pairwise disjointness and exact total cardinality."""
    require(
        r["shifted_axes"] == {g.labels[j]: [g.names[i], g.names[j]] for j, i in g.shifts.items()},
        "axes",
    )
    require(1 <= len(r["partition"]) <= 128, "cell count")
    require(
        (r["probe_count"], r["input_count"], r["beta"]) == (volume(g.box), g.input_count, g.beta),
        "domain metadata",
    )
    cells = []
    counts = {"safe": 0, "violating": 0, "residual": 0}
    for row in r["partition"]:
        require(set(row["box"]) == set(g.labels), "inconsistent axes")
        box = tuple(tuple(row["box"][x]) for x in g.labels)
        for (a, b), (lo, hi) in zip(box, g.box, strict=True):
            require(type(a) is int and type(b) is int and lo <= a <= b <= hi, "invalid box")
        for other, _, _ in cells:
            require(
                any(b < c or d < a for (a, b), (c, d) in zip(box, other, strict=True)), "overlap"
            )
        kind = row["classification"]
        require(kind in counts and row["volume"] == volume(box), "cell metadata")
        counts[kind] += volume(box)
        family = []
        if kind == "residual":
            require(0 < len(row["supports"]) <= 64, "missing or excessive support family")
            for labels in row["supports"]:
                require(
                    type(labels) in (list, tuple) and len(labels) == len(set(labels)),
                    "invalid support",
                )
                family.append(tuple(g.labels.index(k) for k in labels))
            h = max(prod(box[i][1] - box[i][0] + 1 for i in s) for s in family)
            require(h == row["h"], "incorrect h")
        cells.append((box, kind, family))
    n = volume(g.box)
    require(
        sum(counts.values()) == n
        and equal_mass(r["b"], counts["violating"], n)
        and equal_mass(r["w"], counts["residual"], n),
        "missing mass or inconsistent b,w",
    )
    return cells


def equal_mass(value, n, d):
    return value == str(Fraction(n, d))


def check(source, report, timeout_ms=3000):
    require(type(timeout_ms) is int and 1 <= timeout_ms <= 60000, "timeout range")
    g = Graph(source).build(
        report["property"], report["metric"], report["size"], shifts=report["engine"] != "blackbox"
    )
    cells = certificate(g, report)
    checks = 0

    def query(phi):
        nonlocal checks
        solver = z3.Solver()
        solver.set(timeout=timeout_ms)
        solver.add(phi)
        checks += 1
        answer = solver.check()
        if answer == z3.unknown:
            raise Unknown(solver.reason_unknown())
        return solver.model() if answer == z3.sat else None

    def variables():
        return [z3.FreshInt() for _ in g.box]

    def decode(model, variables):
        raw = g.decode(tuple(model.eval(v, model_completion=True).as_long() for v in variables))
        return dict(zip(g.names, raw, strict=True))

    u = variables()
    bad, defined = symbolic(g, u)
    require(
        query(z3.And(member(u, g.box), z3.Not(defined))) is None,
        "cannot certify semantics or non-bit XOR",
    )
    for i, (box, kind, family) in enumerate(cells):
        clauses = [member(u, box), z3.Not(bad) if kind == "violating" else bad]
        escapes = []
        # Negation of forall u. bad(u) => exists S. forall v. agree_S => bad(v).
        # A separate v is needed for EACH S, but all must refer to the same u.
        for s in family:
            v = variables()
            escapes.append(v)
            clauses.extend([member(v, box), z3.Not(symbolic(g, v)[0])])
            clauses.extend(u[j] == v[j] for j in s)
        model = query(z3.And(*clauses))
        if model is not None:
            return {
                "static_evidence": "INVALID",
                "cell": i,
                "probe": decode(model, u),
                "escaping_completions": [decode(model, v) for v in escapes],
            }
    return {
        "static_evidence": "CHECKED",
        "property": g.prop,
        "metric": g.metric,
        "cells": len(cells),
        "unsat_queries": checks,
        "scope": "partition, b, w, polarity, supports and h only",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--timeout-ms", type=int, default=3000, help="per SMT query")
    a = p.parse_args()
    try:
        r = check(
            a.source.read_text(encoding="utf8"),
            json.loads(a.report.read_text(encoding="utf8")),
            a.timeout_ms,
        )
    except (
        Unknown,
        ValueError,
        TypeError,
        OverflowError,
        SyntaxError,
        RecursionError,
        KeyError,
        AttributeError,
        IndexError,
        MemoryError,
        OSError,
        z3.Z3Exception,
    ) as e:
        r = {"static_evidence": "UNKNOWN", "reason": str(e)[:300]}
    print(json.dumps(r, indent=2))
    return {"CHECKED": 0, "INVALID": 1, "UNKNOWN": 2}[r["static_evidence"]]


if __name__ == "__main__":
    raise SystemExit(main())
