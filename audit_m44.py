"""Recheck the paired scans, risk budgets, split-prefix certificates and original witnesses."""

import json
from argparse import ArgumentParser
from fractions import Fraction

from audit_m42 import check
from bench_batch44 import prefixes
from bench_c import ROOT
from bench_flow44 import SUITES, aggregate
from bench_m42 import hashes
from c_frontend import Frontend
from c_ir import MASK
from svcomp43 import COMMIT, tasks


def audit_flow(sources=False):
    record = json.loads((ROOT / "m44-flow.json").read_text(encoding="utf-8"))
    rows = record["cases"]
    previous = json.loads((ROOT / "m43-svcomp.json").read_text(encoding="utf-8"))
    old = {(r["group"], r["task"]): r for r in previous["cases"][10:]}
    check(record["commit"] == COMMIT == previous["commit"], "SV-COMP revision")
    check(len(rows) == len({(r["group"], r["task"]) for r in rows}) == 95, "number of tasks")
    budget = Fraction(0)
    if sources:
        index = {(m["group"], m["task"]): m for group in SUITES for m, _ in tasks(group)}
        check(len(index) == len(rows), "benchmark manifests")
    for row in rows:
        key = row["group"], row["task"]
        if sources:
            check(all(row[k] == v for k, v in index[key].items()), "YAML and input fingerprint")
        a, b = row["indexed"], row["full"]
        check(row["identical"] and a["trace_hash"] == b["trace_hash"], "per-position digest")
        for k in (
            "sites",
            "certified",
            "uncertified",
            "variable_routes",
            "direct_only_routes",
            "widths",
            "constant_certified",
            "variable_sites",
            "direct_only_extra",
        ):
            check(a[k] == b[k], k)
        for r in (a, b):
            check(r["verdict"] == "UNKNOWN", "scope of arithmetic-only certificates")
            check(
                r["certified"] == r["constant_certified"] + sum(r["variable_routes"].values()),
                "accounting",
            )
            check(
                r["certified"] + r["uncertified"] == r["sites"] == sum(r["widths"].values()),
                "site count",
            )
            check(
                r["direct_only_extra"] == sum(r["direct_only_routes"].values()) <= r["uncertified"],
                "conditional certificates must be disjoint",
            )
            check(
                r["random_attempted"]
                == r["random_certified"]
                == r["affine_batch"]["random_rows"]
                == 0,
                "measured random coverage",
            )
            budget += Fraction(r["delta"])
        if key in old:
            prev = old.pop(key)
            check(
                row["sha256"] == prev["sha256"] and row["task_sha256"] == prev["task_sha256"],
                "paired input",
            )
            check(
                a["local_baseline"] == prev["adaptive"]["certified"]
                and a["sites"] == prev["adaptive"]["sites"],
                "M4.3 baseline",
            )
    check(not old and budget <= Fraction(record["budget"]), "corpus and budget")
    for g in SUITES:
        check(aggregate([r for r in rows if r["group"] == g]) == record["totals"][g], g)
    stats = aggregate([r for r in rows if r["group"] != "nla-digbench"])
    check(
        (stats["sites"], stats["local_baseline"], stats["certified"], stats["direct_only_extra"])
        == (3328, 2511, 2605, 111),
        "software totals",
    )
    print("Matched all 95 scan pairs. Software subset", stats)


def validate_prefixes(n, fault):
    """Independent word coefficients from the fully inlined program, no projection."""
    g = Frontend(prefixes(n, fault)).g
    check(len(g.inputs) == n == len(g.checks), "prefix inputs")
    coeff = {}
    # All the particular guards and divisors are homogeneous linear forms.
    for i, (op, operands) in enumerate(g.nodes):
        if op == "var":
            coeff[i] = {i: 1}
        elif i == g.zero:
            coeff[i] = {}
        elif op == "+" and all(x in coeff for x in operands):
            x, y = operands
            row = coeff[x].copy()
            for atom, c in coeff[y].items():
                row[atom] = (row.get(atom, 0) + c) & MASK
            coeff[i] = row
        elif op == "*" and g.literal(operands[0]) == 3 and operands[1] in coeff:
            coeff[i] = {atom: (3 * c) & MASK for atom, c in coeff[operands[1]].items()}
    for j, (i, c) in enumerate(zip(g.inputs, g.checks, strict=True)):
        check(c.kind == "zero" and len(c.path) == 1, "one guarded division")
        p, t = c.path[0]
        op, args = g.nodes[p]
        check(op == "!" and not t, "nonzero guard")
        prefix = coeff[args[0]]
        check(prefix == dict.fromkeys(list(g.inputs)[: j + 1], 1), "running sum")
        check(coeff[c.b] == dict.fromkeys(prefix, 2 if j == fault else 3), "exact multiplier")
    return g


def audit_batch():
    data = json.loads((ROOT / "m44-batch.json").read_text(encoding="utf-8"))
    check(len(data["cases"]) == 6, "batch experiment count")
    for row in data["cases"]:
        n, fault = row["size"], row["fault"]
        check(hashes(prefixes(n, fault)) == row["hashes"], "generated C")
        g = validate_prefixes(n, fault)
        for label, r in row["results"].items():
            batch = r["affine_batch"]
            planned = 3 if label == "exact" or label == "off" else 4
            cap = Fraction(r["per_batch"])
            check(3 * planned * cap <= Fraction(r["delta"]), "joint allocation")
            if batch["random_rows"]:
                check(label not in ("exact", "off"), "no random draws in control")
                check(
                    Fraction(1, 1 << batch["weight_bits"]) == Fraction(batch["joint_bound"]) <= cap,
                    "one weighted batch",
                )
                check(batch["random_rows"] == n - int(fault is not None), "distinct relations")
            if fault is None:
                check(
                    r["verdict"] == ("PROBABLY_VALID" if batch["random_rows"] else "VALID"), "safe"
                )
                check(sum(r["zero_routes"].values()) == n, "all zero obligations")
            elif label == "without_recenter" and r["verdict"] == "UNKNOWN":
                check(r["reason"] == "timeout", "ablation")
            else:
                check(r["verdict"] == "FAIL", "one fault")
                w = r["counterexample"]
                values = {i: w["inputs"][name] for i, (name, _) in g.inputs.items()}
                check(g.replay(values) == fault == w["inlined_obligation"] - 1, "inlined replay")
                check(
                    sum(list(values.values())[: fault + 1]) & MASK == 1 << 31,
                    "counterexample arithmetic",
                )
    print("Verified every split-prefix coefficient, risk allocation and recorded witness.")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--check-sources",
        action="store_true",
        help="verify pinned inputs, downloading missing archives",
    )
    audit_flow(p.parse_args().check_sources)
    audit_batch()
