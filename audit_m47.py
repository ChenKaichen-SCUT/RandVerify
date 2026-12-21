"""Offline record audit, independent small bit-vector oracle and proof pack integrity."""

import json
from collections import Counter
from fractions import Fraction

from audit_m42 import check
from bench47 import ARMS, BUDGET, SIZES, digest, groups, identity, inputs, totals
from bench_c import ROOT


def read(k):
    return json.loads((ROOT / f"m47-{k}.json").read_text(encoding="utf8"))


def oracle():
    import z3

    def prove(p):
        s = z3.Solver()
        s.set(timeout=5000)
        s.add(z3.Not(p))
        check(s.check() == z3.unsat, "independent arithmetic formula")

    x, y, a, b = [z3.ZeroExt(16, z3.BitVec(n, 16)) for n in "xyab"]
    prove(z3.Implies(z3.And(z3.UGT(x, y), z3.UGT(a, b)), x - y + 2 * (a - b) != 0))
    l, r, s, t = z3.BitVecs("l r s t", 64)
    prove(
        z3.Implies(s == l + 2 * r, z3.And(s + t == (l + t) + 2 * r, s + 2 * t == l + 2 * (r + t)))
    )
    cap = 2 * 64 * 65535
    prove(
        z3.Implies(
            z3.And(z3.UGT(s, 0), z3.ULE(s, cap), z3.UGT(t, 0), z3.ULE(t, cap)), s + 2 * t != 0
        )
    )

    # Concrete controls for range, recursive call, prefix and shared matrix.
    def witness(*conditions):
        solver = z3.Solver()
        solver.add(*conditions)
        check(solver.check() == z3.sat, "controlled fault witness")

    witness(x == 2, y == 1, a == x, b == y, z3.UGT(x, y), z3.UGT(a, b), x - y - (a - b) == 0)
    n, d = z3.BitVecs("n d", 32)
    witness(n == 1, d == 3, n - 1 == 0, z3.If(n != 0, 0 * d, d) == 0)
    witness(l == 1, r == 0, t == 1, s == l + 2 * r, z3.UGT(s, 0), l - t + 2 * r == 0)
    witness(s == 2, t == 1, z3.UGT(s, 0), z3.UGT(t, 0), s - 2 * t == 0)
    # Defined counterexamples to unwarranted no-wrap and truncation rules.
    check(((1 << 32) - 1 + 1) % (1 << 32) == 0 and (1 << 32) % (1 << 32) == 0, "word boundary")


def run():
    legacy = json.loads((ROOT / "m46-software.json").read_text(encoding="utf8"))
    prior = {(c["group"], c["task"]): c for c in legacy["cases"]}
    pack = read("certificates")
    sources = read("sources")
    formals = Counter()
    scope = Counter()
    risk = Fraction()
    nchecks = 0
    for suite, size in SIZES.items():
        report = read(suite)
        cases = report["cases"]
        check(len(cases) == size == len(pack[suite]) and report["suite"] == suite, "case count")
        check(
            Fraction(report["per_check"]) == BUDGET and report["totals"] == totals(cases), "totals"
        )
        if suite in sources:
            summary = sources[suite]
            check(report["dedup"] == groups(cases), "IR groups")
            check(
                len(summary["cases"]) == size and summary["summary"] == groups(summary["cases"]),
                "C groups",
            )
        else:
            for c, (_, _, src, _, _, _, _) in zip(cases, inputs(suite), strict=True):
                check(c["inputs"] == identity(src), "control changed")
        for i, c in enumerate(cases):
            proof = pack[suite][i]
            runs = c["runs"]
            check(set(runs) == set(ARMS) and c["same"], "arm coverage")
            first = runs["A"]
            if suite in sources:
                linked = summary["cases"][i]
                check(all(linked[k] == c[k] for k in ("inputs", "task", "group")), "source binding")
                check(
                    [x[1:] for x in linked["positions"]] == [x[1:] for x in c["positions"]],
                    "dedup labels",
                )
            check(len(c["positions"]) == first["sites"], "trace size")
            check(
                [sum(x[i] for x in c["positions"]) for i in (1, 2, 3)]
                == [first["baseline"], first["certified"], first["variable"]],
                "position totals",
            )
            if suite == "history":
                old = prior.pop((c["group"], c["task"]))
                check(
                    all(c["meta"][k] == old[k] for k in ("sha256", "task_sha256")),
                    "source revision",
                )
                check(
                    first["trace"] == old["exact"]["prior_trace"]
                    and first["partition"] == old["exact"]["partition"]
                    and first["baseline"] == old["exact"]["certified"],
                    "paired M4.6",
                )
                formals.update(c["formals"])
                scope.update(c["scope_study"])
            if suite == "controls":
                if c["group"] == "prefix":
                    mutant = c["task"] == "mutant"
                    check(first["certified"] == first["sites"] - int(mutant), "prefix coverage")
                    # Strong deterministic baseline: the single premise with a
                    # unit multiplier suffices for the entire safe prefix family.
                    guess = [
                        [j, 0, 1, "interval", [[0, 1]], []]
                        for j in range(first["sites"])
                        if not mutant or j != 32
                    ]
                    check(proof["goals"] == guess, "prefix shape")
                else:
                    check(first["certified"] == (3 if c["task"] == "executable" else 2), "fixture")
            if suite == "matrix":
                n = 132 - int(c["task"] == "mutant")
                check(
                    first["certified"] == n and first["checker"]["multipliers"] == 2 * n,
                    "shared matrix",
                )
                check(
                    len({tuple(map(tuple, g[4])) for g in proof["goals"]}) == n,
                    "distinct multipliers",
                )
            for arm, r in runs.items():
                check(r["accepted"] and r["arm"] == arm and proof["world"] == r["world"], "scope")
                check(
                    all(
                        r[k] == first[k]
                        for k in (
                            "sites",
                            "trace",
                            "partition",
                            "claims_hash",
                            "sites_hash",
                            "certified",
                            "new_routes",
                            "model",
                            "linked_digest",
                        )
                    ),
                    "paired arms",
                )
                check(
                    digest(proof) == r["cert_hash"] and proof["ir"] == r["linked_digest"],
                    "certificate binding",
                )
                check(
                    r["baseline"] + r["added"] == r["certified"]
                    and sum(r["new_routes"].values()) == r["added"],
                    "coverage",
                )
                check(
                    r["checker"]["rows"]
                    == r["checker"].get("farkas_rows", 0) + r["checker"].get("transfer_rows", 0),
                    "matrix",
                )
                randomized = arm in "BD" and r["checker"]["rows"] > 0
                if randomized:
                    nchecks += 1
                    check(r["checker"]["projection_bits"] == 47, "joint rank-one check")
                q = Fraction(r["risk"])
                check(q == (Fraction(1, 2**47) if randomized else 0) and q <= BUDGET, "joint bound")
                check(
                    0 <= r["random_new"] <= r["added"]
                    and (randomized or r["projected_sites"] == 0),
                    "random attribution",
                )
                risk += q
    check(
        not prior and formals == {"escape": 122, "external": 72, "no_uses": 48, "local": 12},
        "formal cohorts",
    )
    check(
        scope
        == {"eligible_external": 72, "new_formal": 51, "new_sites": 51, "former_conditional": 51},
        "entry assumption",
    )
    check(digest(read("example")) == digest(pack["controls"][1]), "demo certificate")
    check(
        risk <= Fraction(2 * sum(SIZES.values()), 2**47) <= Fraction(1, 10**12), "experiment budget"
    )
    print("Paired", sum(SIZES.values()), "cases,", nchecks, "random batches, joint risk <=", risk)
    print("C source groups", groups(sources["history"]["cases"] + sources["numerical"]["cases"]))
    oracle()
    print("Word arithmetic and fault controls checked")


if __name__ == "__main__":
    run()
