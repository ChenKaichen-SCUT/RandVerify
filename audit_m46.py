"""Offline M4.6 consistency, risk and independent word-semantic checks."""

import json
from argparse import ArgumentParser
from fractions import Fraction

from audit_m42 import check
from bench_batch46 import cases
from bench_c import ROOT
from bench_m42 import hashes
from bench_modular46 import totals
from svcomp43 import COMMIT, GROUPS, tasks


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def software(sources=False):
    report = load("m46-software.json")
    prior = load("m45-evidence.json")
    check(report["commit"] == prior["commit"] == COMMIT, "source revision")
    old = {(c["group"], c["task"]): c for c in prior["cases"]}
    if sources:
        for group in GROUPS[1:]:
            for meta, _ in tasks(group):
                row = old[group, meta["task"]]
                check(all(row[k] == meta[k] for k in ("sha256", "task_sha256")), "pinned sources")
    budget = Fraction()
    rows = report["cases"]
    for row in rows:
        base = old.pop((row["group"], row["task"]))
        check(all(base[k] == row[k] for k in ("sha256", "task_sha256")), "matched source")
        check(row["compiler"]["native_llvm"].startswith("18."), "native analyzer")
        check(
            row["same"] and row["adaptive"]["partition"] == row["exact"]["partition"],
            "paired decisions",
        )
        for mode in ("exact", "adaptive"):
            d = row[mode]
            m = d["modular"]
            check(
                d["prior_trace"] == base["trace_hash"] and d["sites"] == base["sites"],
                "old proof trace",
            )
            check(
                d["verdict"] == "UNKNOWN" and d["random_attempted"] == d["random_certified"] == 0,
                "scope",
            )
            check(
                m["previous_certified"] == base["certified"]
                and d["certified"] + d["uncertified"] == d["sites"],
                "population",
            )
            check(
                d["certified"] - m["previous_certified"]
                == m["newly_certified"]
                == sum(m["extra_routes"].values()),
                "new proofs",
            )
            cohorts = d["cohorts"]
            check(
                {k: sum(v.values()) for k, v in cohorts.items()} == base["primary"],
                "frozen cohorts",
            )
            check(
                {k: sum(v.values()) for k, v in d["cohort_widths"].items()} == base["primary"],
                "width counts",
            )
            for field, n in [
                ("proved", m["newly_certified"]),
                ("conditional", d["direct_only_extra"]),
                ("unresolved", d["uncertified"] - d["direct_only_extra"]),
            ]:
                check(sum(c.get(field, 0) for c in cohorts.values()) == n, field)
            if mode == "adaptive":
                budget += 2 * Fraction(m["batch_budget"])
    check(
        not old and len(rows) == 40 and budget <= Fraction(report["suite_delta"]), "corpus coverage"
    )
    for group in GROUPS[1:]:
        check(
            totals([r for r in rows if r["group"] == group]) == report["groups"][group],
            "group totals",
        )
    summary = totals(rows)
    check(summary == report["total"], "software totals")
    c = summary["counts"]
    check(
        (c["certified"], c["newly_certified"], c["direct_only_extra"]) == (2793, 188, 51),
        "headline",
    )
    check(
        summary["native"]["proved_reload"] == 128 and c["prior_conditional_closed"] == 60,
        "evidence classes",
    )
    print("Paired 40 task traces and exact controls.", summary["cohorts"])


def word_oracle():
    """Direct independent bit-vector formulations of the controlled examples only."""
    import z3

    x, y, z, s, t, l, r = z3.BitVecs("x y z s t l r", 32)

    def prove(claim):
        solver = z3.Solver()
        solver.set(timeout=5000)
        solver.add(z3.Not(claim))
        check(solver.check() == z3.unsat, "independent word formula")

    d = x + 2 * y
    prove(z3.Implies(d != 0, 3 * x + 6 * y != 0))
    prove(z3.Implies(z == 3 * x + 5 * y + 7, z + 3 * y == 3 * (x + y) + 5 * y + 7))
    prove(z3.Implies(z == 3 * x + 5 * y + 7, z + 5 * x == 3 * x + 5 * (y + x) + 7))
    prove(z3.Implies(z == 3 * x + 5 * y + 7, z - 3 * x - 5 * y != 0))
    prove(z3.Implies(s == l + 2 * r, s + t == (l + t) + 2 * r))
    prove(z3.Implies(s == l + 2 * r, s + 2 * t == l + 2 * (r + t)))
    modulus = 1 << 32
    # Independent explicit witnesses for the three fixture mutations.
    a, b = 1 << 31, 0
    check((a + 2 * b) % modulus != 0 and 2 * (a + 2 * b) % modulus == 0, "doubled divisor")
    a, b = 7, 0
    initial = 3 * a + 5 * b + 7
    check((initial + 4 * a - 3 * a - 5 * (b + a)) % modulus == 0, "one iteration, n=1")
    a, b = 1, 0
    buf = [0, 3 * a + 6 * b]
    check(buf[1] != 0, "initial cell")
    buf[1] = 0
    check(buf[1] == 0, "overwritten cell")
    # The 33rd call alone receives doubled arguments under s != 0.
    a, b = 0, 0
    for i in range(64):
        if i == 0:
            a = 1 << 31
        den = ((2 if i == 32 else 1) * (a + 2 * b)) % modulus
        check((den == 0) == (i == 32), "single bad instance")
    print("Word equations and controlled fault witnesses verified.")


def batches():
    rows = load("m46-batch.json")["cases"]
    missing = {
        "BROKEN_LOOP": "mod-loop",
        "BROKEN_STORE": "mod-context+entry-memory",
        "BROKEN_RATE": "mod-context",
    }
    count = 0
    for (kind, n, fault, src), row in zip(cases(), rows, strict=True):
        check(
            row["hashes"] == hashes(src)
            and (row["family"], row["size"], row["fault"]) == (kind, n, fault),
            "fixture",
        )
        labels = {"auto", "random", "exact"}
        if kind == "fixture" and not fault:
            labels.add("no_induction")
        check(set(row["results"]) == labels, "experimental controls")
        for name, d in row["results"].items():
            count += 1
            m = d["modular"]
            b = m["batch"]
            check(d["verdict"] == "UNKNOWN" and d["direct_only_extra"] == 0, "partial IR scope")
            check(
                0 <= d["random_certified"] <= d["random_attempted"] <= d["sites"],
                "distinct site coverage",
            )
            check(
                d["certified"] + d["uncertified"] == d["sites"]
                and sum(d["variable_routes"].values()) == d["certified"],
                "routes",
            )
            cap = Fraction(m["batch_budget"])
            check(2 * cap == Fraction(d["delta"]), "joint reservation")
            if b["random_rows"]:
                check(name != "exact" and b["joint_checks"] == 1, "single frozen vector")
                check(
                    Fraction(b["joint_bound"]) == Fraction(1, 1 << b["weight_bits"]) <= cap,
                    "joint probability",
                )
            if kind == "fixture":
                routes = {
                    "mod-return",
                    "mod-context",
                    "mod-context+entry-memory",
                    "mod-write-summary",
                    "mod-loop",
                }
                if fault:
                    routes.remove(missing[fault])
                if name == "no_induction":
                    routes.remove("mod-loop")
                check(
                    d["sites"] == 5 and set(d["variable_routes"]) == routes,
                    "correct withdrawn certificate",
                )
                if name == "random" and not fault:
                    check(b["random_rows"] == 7 and sum(b["phases"].values()) == 8, "deduplication")
                    check(
                        m["loops"][0]["verified"] and m["loops"][0]["backedge_paths"] == 2,
                        "both edges",
                    )
                    summaries = {e["function"]: e for e in m["summaries"]}
                    check(
                        summaries["rate"]["requires_nonzero"][0]["coefficients"]
                        == {"arg0": 1, "arg1": 2},
                        "precondition",
                    )
                    check(
                        summaries["rate"]["return_equals"]["coefficients"]
                        == {"arg0": 3, "arg1": 6},
                        "postcondition",
                    )
                    check(summaries["save"]["stores"]["offset_bytes"] == 4, "write offset")
            else:
                check(m["contracts"]["instances"] == n and d["sites"] == n + 1, "all callers")
                check(d["certified"] == n + 1 - (2 if fault else 0), "calls and returns")
                check(
                    d["variable_routes"].get("mod-context", 0) == (0 if fault else 1),
                    "all-call requirement",
                )
                if name == "random":
                    check(b["random_rows"] == 2 * n - (2 if fault else 0), "joint proof rows")
    print(count, "paired modular LLVM configurations verified.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check-sources", action="store_true")
    software(parser.parse_args().check_sources)
    word_oracle()
    batches()
