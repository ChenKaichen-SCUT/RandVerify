"""Audit the single-run C evidence. No new solver run, target execution or random sampling."""

import json
from collections import Counter
from fractions import Fraction
from hashlib import sha256

from bench_c import ROOT, cases, series
from c_frontend import Frontend
from c_ir import MASK
from c_proof import facts, known_bits, prepare


def require(condition, label):
    if not condition:
        raise ValueError("inconsistent result: " + label)


def witness(g, r):
    w = r["counterexample"]
    values = {i: w["inputs"][name] & MASK for i, (name, _) in g.inputs.items()}
    k = g.replay(values)
    require(k is not None, "unconfirmed witness")
    c = g.checks[k]
    require(c.kind == "zero" and w["denominator"] == 0, "expected zero")
    require(
        (c.line, c.function, c.op) == (w["line"], w["function"], w["operator"]), "witness location"
    )


def probability_bound(g, r):
    jobs = {}
    nz = known_bits(g)
    for i, c in enumerate(g.checks):
        if c.kind != "zero" or c.b in nz:
            continue
        ctx = facts(g, c.path)
        if c.b not in ctx and g.literal(c.b) is None:
            jobs[i] = (c.b, sorted(ctx, reverse=True)[:32])
    _, pool, _ = prepare(g, jobs)
    stat = r["random"]
    total = sum(pool.values())
    require(total == stat["degree_sum"] and len(pool) == stat["candidates"], "degree/candidates")
    return Fraction(total, 1 << stat["bits_per_coordinate"])


def audit():
    recorded = json.loads((ROOT / "c-results.json").read_text(encoding="utf-8"))
    originals = {k: (src, defs, expected) for k, src, defs, expected in cases()}
    counts = Counter()
    checked = 0
    for group in ("cases", "series"):
        wanted = (
            set(originals) if group == "cases" else {f"product_{n}" for n in (2, 8, 14, 64, 512)}
        )
        for row in recorded[group]:
            label = row["case"]
            wanted.remove(label)
            if group == "cases":
                src, defs, expected = originals[label]
            else:
                n = int(label.split("_")[1])
                src, defs, expected = series(n), [], "VALID"
            require(row["expected"] == expected and row["defines"] == defs, label)
            require(sha256(src.encode()).hexdigest() == row["sha256"], label + " source")
            g = Frontend(src, defines=defs).g
            r = row["results"]["adaptive"]
            verdict = r["verdict"]
            require(
                (verdict == "PROBABLY_VALID" and expected == "VALID") or verdict == expected, label
            )
            require(
                dict(Counter(c.kind for c in g.checks)) == r["obligations"], label + " VC count"
            )
            if group == "cases":
                counts[verdict] += 1
            if verdict == "FAIL":
                witness(g, r)
            if verdict == "UNKNOWN":
                require(
                    r["issues"][0]["kind"]
                    == ("overflow" if label == "signed_overflow" else "unwind"),
                    label,
                )
            if verdict == "PROBABLY_VALID":
                bound = probability_bound(g, r)
                require(
                    bound == Fraction(r["error_upper"]) <= Fraction(recorded["delta_per_call"]),
                    label,
                )
                if group == "series":
                    require(n == r["random"]["degree_sum"], label)
                checked += 1
            if verdict == "VALID":
                require(r["error_upper"] == "0", label)
            for backend, v in row["results"].items():
                if backend != "adaptive" and v["verdict"] != "UNKNOWN":
                    require(v["verdict"] == expected, label + " " + backend)
        require(not wanted, group)
    print(dict(counts), "verified on the recorded corpus")
    print("Rechecked", checked, "probability bounds and all recorded division witnesses.")


if __name__ == "__main__":
    audit()
