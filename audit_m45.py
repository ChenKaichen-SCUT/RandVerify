"""Offline cross-check of M4.5 reports without trusting discovered field identities."""

import json
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction

from audit_m42 import check
from audit_m44 import validate_prefixes
from bench_c import ROOT
from bench_evidence45 import aggregate
from bench_m42 import hashes
from bench_relations45 import calibrate, cases
from c_frontend import Frontend
from c_ir import MASK
from c_summary import Summaries
from svcomp43 import COMMIT, GROUPS, tasks

MODEL = {
    "z": {"constant": 7, "terms": {"x": 3, "y": 5}},
    "w": {"constant": 9, "terms": {"x": 1, "y": 2}},
}


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def audit_census(sources=False):
    report = read("m45-evidence.json")
    reference = read("m44-flow.json")
    old = {(r["group"], r["task"]): r for r in reference["cases"] if r["group"] in GROUPS[1:]}
    check(report["commit"] == reference["commit"] == COMMIT, "revision")
    if sources:
        for group in GROUPS[1:]:
            for m, _ in tasks(group):
                src = old[m["group"], m["task"]]
                check(all(src[k] == m[k] for k in ("sha256", "task_sha256")), "archive")
    for row in report["cases"]:
        o = old.pop((row["group"], row["task"]))
        a = o["indexed"]
        check(
            o["sha256"] == row["sha256"] and o["task_sha256"] == row["task_sha256"], "paired source"
        )
        check(a["trace_hash"] == o["full"]["trace_hash"] == row["trace_hash"], "proof trace")
        check(row["verdict"] == "UNKNOWN" and row["random_attempted"] == 0, "LLVM scope")
        check(row["sites"] == a["sites"] and row["variable"] == a["variable_sites"], "sites")
        check(row["certified"] == a["certified"] and row["missing"] == a["uncertified"], "coverage")
        check(sum(row["primary"].values()) == row["missing"], "evidence census")
        check(row["primary"].get("caller-set", 0) == a["direct_only_extra"], "caller assumption")
    check(not old and len(report["cases"]) == 40, "paired software corpus")
    for group in GROUPS[1:]:
        check(
            aggregate([r for r in report["cases"] if r["group"] == group])
            == report["groups"][group],
            group,
        )
    s = aggregate(report["cases"])
    check(
        s == report["total"] and (s["missing"], s["certified"], s["variable"]) == (723, 2605, 918),
        "census total",
    )
    print("40 paired traces", s["primary"])


def coefficients(g):
    """Separate modular forward pass. Opaque expressions are independent atoms."""
    live = set()
    todo = [i for c in g.checks for i in ([c.a, c.b] if c.kind == "invariant" else [c.b])]
    while todo:
        i = todo.pop()
        if i not in live:
            live.add(i)
            op, args = g.nodes[i]
            if op in ("+", "-", "*"):
                todo.extend(args)
    forms = {}
    for i in sorted(live):
        op, args = g.nodes[i]
        if op == "num":
            value = {-1: args[0]} if args[0] else {}
        elif op in ("+", "-"):
            a, b = args
            value = forms[a].copy()
            for k, n in forms[b].items():
                v = (value.get(k, 0) + (n if op == "+" else -n)) & MASK
                if v:
                    value[k] = v
                else:
                    value.pop(k, None)
        elif op == "*" and any(g.literal(j) is not None for j in args):
            a, b = args
            if g.literal(a) is None:
                a, b = b, a
            value = {k: v for k, n in forms[b].items() if (v := g.literal(a) * n & MASK)}
        else:
            value = {i: 1}
        forms[i] = value
    kinds = Counter()
    for c in g.checks:
        if c.kind == "invariant":
            check(forms[c.a] == forms[c.b], "exact word coefficient comparison")
            kinds[c.op] += 1
        else:
            check(c.kind == "zero" and set(forms[c.b]) == {-1}, "nonzero constant")
            kinds[forms[c.b][-1]] += 1
    return kinds


def check_family(src, n, small):
    for summarize in (False, True):
        cache = (
            Summaries(Fraction(1, 16 * 10**12), "exact", 2000000, 500, True) if summarize else None
        )
        f = Frontend(src, "ledger", 0, loops="auto", ri="deterministic", summaries=cache)
        check(f.induction[0]["discovery"]["equations"] == MODEL, "both independent pivots")
        expected = Counter({"ri-base": 2, "ri-step": 4, 7: 1 if small else n, MASK - 1: 1})
        if small:
            expected[9] = 1
        if summarize:
            expected["ri-summary"] = n
        check(coefficients(f.g) == expected, "all base, backedge, summary and safety checks")


def audit_risks(r, joint):
    b = r["affine_batch"]
    cap = Fraction(r["per_batch"])
    delta = Fraction(r["delta"])
    channels = 1 + 1 + int(r["mode"] != "smt") + int(b["policy"] in ("auto", "online", "random"))
    check(len(r["attempts"]) * channels * cap <= delta, "attempt allocation")
    if "error_upper" in r:
        check(
            Fraction(r["error_upper"]) == (delta if r["verdict"] == "PROBABLY_VALID" else 0),
            "global budget",
        )
    if b["random_rows"]:
        check(
            Fraction(1, 1 << b["weight_bits"]) == Fraction(b["joint_bound"]) <= cap, "joint bound"
        )
        if joint:
            check(b["joint_checks"] == 1 and r["verdict"] == "PROBABLY_VALID", "joint success")
    if r["mode"] == "exact":
        check(not b["random_rows"], "exact control")


def audit_results(sources=False):
    report = read("m45-relations.json")
    check(report["calibration"] == calibrate(), "frozen M4.4 calibration")
    tested = 0
    for (kind, n, frontend, broken, src, configs), row in zip(
        cases(), report["cases"], strict=True
    ):
        check(
            (kind, n, frontend, broken)
            == tuple(row[k] for k in ("family", "size", "frontend", "broken")),
            "config",
        )
        check(hashes(src) == row["hashes"], "fixture")
        joint = kind != "prefix" and not broken
        if kind == "prefix":
            g = validate_prefixes(n, 31 if broken else None)
        elif broken:
            g = Frontend(src, "ledger", 2, ["BROKEN"]).g
        elif frontend == "builtin":
            check_family(src, n, kind == "ledger")
        check(set(row["results"]) == set(configs) | {"online"}, "method coverage")
        for label, r in row["results"].items():
            tested += 1
            audit_risks(r, joint)
            b = r["affine_batch"]
            if broken:
                check(r["verdict"] == "FAIL", "fault detected")
                w = r["counterexample"]
                values = {i: w["inputs"][name] & MASK for i, (name, _) in g.inputs.items()}
                k = g.replay(values)
                check(
                    k == w["inlined_obligation"] - 1 and g.checks[k].kind == "zero",
                    "inlined fault replay",
                )
                continue
            if label == "no_discovery":
                check(r["verdict"] == "UNKNOWN", "ablation")
                continue
            check(r["verdict"] in ("VALID", "PROBABLY_VALID"), "known safe")
            if joint:
                check(r["induction"][0]["discovery"]["equations"] == MODEL, "recorded loop model")
            if label in ("auto", "random", "exact", "online"):
                check(
                    r["queries"] == 0 and sum(r["zero_routes"].values()) == n + int(joint),
                    "covered zero checks",
                )
                if joint:
                    check(
                        b["phases"]
                        == {"base": 2, "step": 4, "summary": n, "summary-safety": n, "safety": 1},
                        "all stages",
                    )
                    check(b["random_rows"] in (0, 2 * n + 7), "frozen row count")
                if label == "random":
                    check(b["random_rows"] == (2 * n + 7 if joint else n), "forced random")
            if label == "auto":
                plan = b["planner"]
                check(
                    plan["work_floor"] <= row["results"]["exact"]["affine_batch"]["exact_work"],
                    "valid cost floor",
                )
                check(
                    bool(plan.get("bypass")) == (plan["work_floor"] > plan["cutoff"]), "cost choice"
                )
    paired = report["shared"]
    check(
        paired["hashes"] == next(r["hashes"] for r in report["cases"] if r["frontend"] == "clang"),
        "paired units",
    )
    for label, r in paired["results"].items():
        audit_risks(r, True)
        check(r["verdict"] == ("VALID" if label == "exact" else "PROBABLY_VALID"), "paired result")
        check(sum(r["affine_batch"]["phases"].values()) == 1031, "paired check count")
    labels = {
        r["task"]: (r["sha256"], r["expected"]) for r in read("m43-svcomp.json")["cases"][:10]
    }
    if sources:
        check(
            labels
            == {
                m["task"]: (m["sha256"], m["properties"]["unreach-call.prp"])
                for m, _ in tasks(GROUPS[0])
            },
            "official inputs",
        )
    for record in report["official"]:
        h, expected = labels.pop(record["task"])
        check(record["sha256"] == h and record["expected"] == expected, "official benchmark")
        check(record["verdict"] == ("VALID" if expected else "FAIL"), "official verdict")
    check(not labels, "all official labels")
    print(
        tested,
        "single-run source configurations, shared Clang pair, and 10 official labels verified",
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--check-sources",
        action="store_true",
        help="also recheck pinned archives, downloading if needed",
    )
    args = p.parse_args()
    audit_census(args.check_sources)
    audit_results(args.check_sources)
