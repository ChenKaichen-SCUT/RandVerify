"""Static verification of integer division and remainder in scalar C."""

import argparse
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from c_frontend import Frontend
from c_proof import screen
from c_solver import Solver
from frontend import Unknown
from hybrid import probability

ERRORS = (
    Unknown,
    ValueError,
    SyntaxError,
    RecursionError,
    ImportError,
    TypeError,
    OSError,
    OverflowError,
    MemoryError,
    RuntimeError,
    KeyError,
    IndexError,
)


def verify_c(
    source,
    entry="main",
    *,
    delta="1e-12",
    mode="adaptive",
    unwind=8,
    timeout_ms=2000,
    defines=(),
    explain=False,
    term_budget=200000,
):
    start = perf_counter()
    r = {
        "entry": entry,
        "mode": mode,
        "unwind": unwind,
        "defines": sorted(defines),
        "word_bits": 32,
        "property": "integer division and remainder by zero",
        "verdict": "UNKNOWN",
    }
    try:
        budget = probability(delta)
        if (
            mode not in ("adaptive", "exact", "smt")
            or timeout_ms <= 0
            or not 0 <= term_budget <= 2000000
        ):
            raise Unknown("invalid algorithm or timeout")
        f = Frontend(source, entry, unwind, defines)
        g = f.g
        built = perf_counter()
        r.update(
            delta=str(budget),
            functions=sorted(f.used),
            outside_scope=sorted(f.functions.keys() - f.used),
            inputs=len(g.inputs),
            nodes=len(g.nodes),
            build_ms=round((built - start) * 1000, 3),
            obligations=dict(Counter(c.kind for c in g.checks)),
        )
        solved, stats = (
            ({}, {"candidates": 0})
            if mode == "smt"
            else screen(g, budget, mode == "exact", term_budget)
        )
        r.update(random=stats, screen_ms=round((perf_counter() - built) * 1000, 3))
        solver = None
        problems = []
        found = None
        for k, c in enumerate(g.checks):
            if k in solved:
                continue
            if solver is None:
                solver = Solver(g, timeout_ms)
            status, evidence = solver.solve(k)
            if status == "proved":
                solved[k] = "smt"
            elif status == "unknown":
                problems.append(dict(c.where(), reason=evidence))
            elif evidence["kind"] == "zero":
                found = evidence
                solved.pop(found["obligation"] - 1, None)
                break
            else:
                problems.append(
                    dict(
                        evidence,
                        reason="reachable signed overflow"
                        if evidence["kind"] == "overflow"
                        else "loop bound insufficient",
                    )
                )
        r["queries"] = solver.queries if solver else 0
        r["solver_nodes"] = len(solver.values) if solver else 0
        r["discharged"] = dict(Counter(solved.values()))
        r["zero_routes"] = dict(Counter(v for k, v in solved.items() if g.checks[k].kind == "zero"))
        if explain:
            failed = found["obligation"] if found else None
            r["conditions"] = [
                dict(
                    c.where(),
                    id=k + 1,
                    route="counterexample" if k + 1 == failed else solved.get(k, "unresolved"),
                    branch_conditions=len(c.path),
                )
                for k, c in enumerate(g.checks)
            ]
        if found:
            r.update(verdict="FAIL", counterexample=found)
        elif problems:
            r.update(reason=problems[0]["reason"], issues=problems[:10], unresolved=len(problems))
        else:
            if len(solved) != len(g.checks):
                raise Unknown("missing obligations")
            risk = any(v.startswith("pit-") for v in solved.values())
            bound = Fraction(stats["joint_bound"]) if risk else Fraction(0)
            if bound > budget:
                raise Unknown("invalid probability allocation")
            r.update(verdict="PROBABLY_VALID" if risk else "VALID", error_upper=str(bound))
    except ERRORS as exc:
        r.update(verdict="UNKNOWN", reason=str(exc) or type(exc).__name__)
    r["total_ms"] = round((perf_counter() - start) * 1000, 3)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--entry", default="main")
    parser.add_argument("-D", action="append", default=[], dest="defines")
    parser.add_argument("--delta", default="1e-12")
    parser.add_argument("--unwind", type=int, default=8)
    parser.add_argument("--timeout-ms", type=int, default=2000)
    parser.add_argument("--term-budget", type=int, default=200000)
    parser.add_argument("--explain", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--exact", action="store_const", const="exact", dest="mode")
    modes.add_argument("--smt", action="store_const", const="smt", dest="mode")
    parser.set_defaults(mode="adaptive")
    args = vars(parser.parse_args())
    try:
        src = args.pop("source").read_text(encoding="utf-8-sig")
        r = verify_c(src, **args)
    except ERRORS as exc:
        r = {"verdict": "UNKNOWN", "reason": str(exc)}
    print(json.dumps(r, indent=2))
    return {"FAIL": 1, "UNKNOWN": 2}.get(r["verdict"], 0)


if __name__ == "__main__":
    sys.exit(main())
