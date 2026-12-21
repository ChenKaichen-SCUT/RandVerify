"""Check recorded totals, labels, probability allocations and one template exactly."""

import argparse
import json
from collections import Counter
from fractions import Fraction

from audit_m42 import check
from bench_c import ROOT
from bench_m42 import hashes
from bench_summary43 import repeated
from c_frontend import Frontend
from c_proof import expand, lifted
from c_residue import exclude, word_graph
from svcomp43 import COMMIT, GROUPS, tasks


def audit_summary():
    record = json.loads((ROOT / "m43-summary.json").read_text(encoding="utf-8"))
    src = repeated(record["calls"], record["depth"])
    check(hashes(src) == record["hashes"], "summary benchmark hash")
    rows = record["results"]
    for method, r in rows.items():
        exact = "exact" in method
        inline = "inline" in method
        check(r["verdict"] == ("VALID" if exact else "PROBABLY_VALID"), method)
        check(Fraction(r["error_upper"]) <= Fraction(r["delta"]), "user delta")
        pool = Fraction(r["per_batch"])
        check(3 * (2 if inline else 3) * pool <= Fraction(r["delta"]), "retry allocation")
        if inline:
            check(r["obligations"]["zero"] == record["calls"], "inlined sites")
            proof = r
        else:
            proof = r["summaries"]["fee"]
            check(
                proof["calls"] == record["calls"] and proof["reuses"] == record["calls"] - 1,
                "summary reuse",
            )
            check(
                proof["universal_zero"] == proof["body_builds"] == 1 and proof["residual"] == 0,
                "one universal certificate",
            )
            check(2 * Fraction(proof["per_batch"]) <= pool, "summary budget")
        batch = proof["residue"]
        if exact:
            check("joint_bound" not in batch, "deterministic mode")
            continue
        degree = record["depth"] * (record["calls"] if inline else 1)
        check(degree == batch["degree_sum"], "degree allocation")
        check(
            Fraction(degree, 1 << batch["bits_per_coordinate"])
            == Fraction(batch["joint_bound"])
            <= Fraction(proof["per_batch"]),
            "joint bound",
        )
    # Check the universally quantified template with all formal arguments
    # independent. This single proof covers every specialization in the client.
    g = Frontend(src, "fee").g
    check(len(g.checks) == 1 and g.checks[0].kind == "zero", "leaf condition")
    d = g.checks[0].b
    q, _ = expand(g, lifted(g, [d]), {}, 2000000, extract=d)
    actual = rows["adaptive"]["summaries"]["fee"]["residue"]["checks"]["1"]
    terms = {tuple(t["factors"]): t["coeff_mod_2_32"] for t in actual["quadratic"]}
    check(q == terms and q == {(): 1, (2, 2): 1}, "exact identity for all fee inputs")
    proof = exclude(g, word_graph(g, q), ())
    check(
        proof["residues"] == actual["residues"] == [1, 2]
        and proof["modulus"] == actual["modulus"] == 4,
        "residue exclusion",
    )
    print("Verified one universal certificate for", record["calls"], "calls.")


def audit_suite(sources=False):
    record = json.loads((ROOT / "m43-svcomp.json").read_text(encoding="utf-8"))
    check(record["commit"] == COMMIT, "benchmark revision")
    rows = record["cases"]
    check(len(rows) == len({(r["group"], r["src"]) for r in rows}) == 50, "suite size")
    check(Counter(r["group"] for r in rows) == dict(zip(GROUPS, [10, 1, 29, 10])), "groups")
    if sources:
        index = {(row["group"], row["src"]): row for group in GROUPS for row, _ in tasks(group)}
        check(len(index) == 50, "source index")
        for r in rows:
            check(
                all(r.get(k) == v for k, v in index[r["group"], r["src"]].items()),
                "source hash and task metadata",
            )
        print("Checked 50 sources and their task files at the pinned revision.")
    totals = Counter()
    outcomes = Counter()
    global_risk = Fraction(0)
    for r in rows:
        a = r["adaptive"]
        global_risk += Fraction(a["delta"])
        if r["group"] == "loop-invariants":
            truth = r["properties"]["unreach-call.prp"]
            check(
                r["expected"] == truth and a["verdict"] == ("VALID" if truth else "FAIL"), r["src"]
            )
            outcomes[a["verdict"]] += 1
            if not truth:
                failure = a["counterexample"]
                values = failure["inputs"]
                n, x, y = (values[f"__VERIFIER_nondet_uchar#{i}"] for i in range(1, 4))
                check(
                    failure["kind"] == "reach" and n == 2 and (x + y) % 256 < y,
                    "independent two-step replay",
                )
            outcomes["baseline_unknown"] += int(r["without_relations"]["verdict"] == "UNKNOWN")
            continue
        b = r["exact"]
        check(a["verdict"] == b["verdict"] == "UNKNOWN", "IR scope")
        check(
            all(a[k] == b[k] for k in ("sites", "certified", "variable_routes", "cfg", "widths")),
            "same deterministic coverage",
        )
        check(
            a["random_attempted"] == a["random_certified"] == 0 and not a["batches"],
            "PIT accounting",
        )
        check(
            a["sites"] == a["certified"] + a["uncertified"] == sum(a["widths"].values()),
            "site total",
        )
        check(
            a["certified"] == a["constant_certified"] + sum(a["variable_routes"].values()),
            "proof routes",
        )
        check(
            a["variable_sites"] == sum(v for k, v in a["cfg"].items() if k.startswith("root_")),
            "operand origins",
        )
        check(a["variable_sites"] + a["cfg"].get("literal", 0) == a["sites"], "nonconstants")
        check(
            a["variable_sites"]
            == sum(
                a["cfg"].get(k, 0)
                for k in ("degree_le_1", "nonlinear", "degree_unknown", "literal_arms")
            ),
            "degrees",
        )
        totals.update(
            {
                k: a[k]
                for k in [
                    "sites",
                    "certified",
                    "constant_certified",
                    "variable_sites",
                    "random_certified",
                ]
            }
        )
        totals["lines"] += r["lines"]
    check(global_risk <= Fraction(record["delta_adaptive_suite"]), "total adaptive budget")
    check(
        totals
        == {
            "lines": 2291389,
            "sites": 3328,
            "certified": 2511,
            "constant_certified": 2410,
            "variable_sites": 918,
            "random_certified": 0,
        },
        "recorded totals",
    )
    check(outcomes == {"VALID": 9, "FAIL": 1, "baseline_unknown": 5}, "loop outcomes")
    print("SV-COMP labels and relation ablation", dict(outcomes))
    print("Partial IR certificates", dict(totals))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check-sources", action="store_true", help="download missing cached benchmark folders"
    )
    audit_suite(p.parse_args().check_sources)
    audit_summary()
