"""Rebuild recorded C graphs and check witnesses, risk allocations and small certificates."""

import json
from collections import Counter
from fractions import Fraction

from audit_c import witness
from bench_m42 import ROOT, cases, hashes
from bench_modules import project
from c_frontend import Frontend
from c_proof import expand, lifted
from c_residue import exclude, word_graph


def check(ok, label):
    if not ok:
        raise ValueError(f"inconsistent evidence: {label}")


def audit_risk(g, r):
    cap = Fraction(r["per_batch"])
    check(cap * 6 <= Fraction(r["delta"]), "attempt allocation")
    check(Fraction(r["error_upper"]) <= Fraction(r["delta"]), "reported bound")
    exact = 0
    for name in ("random", "residue"):
        batch = r[name]
        if not batch.get("candidates"):
            continue
        degree = 0
        if name == "residue":
            for key, proof in batch["checks"].items():
                if "quadratic" not in proof:
                    continue
                d = g.checks[int(key) - 1].b
                data = lifted(g, [d])
                degree += max(2, data[d][2])
                terms = {
                    tuple(t["factors"]): t["coeff_mod_2_32"]
                    for t in proof["quadratic"]
                    if t["coeff_mod_2_32"]
                }
                replay = exclude(g, word_graph(g, terms), g.checks[int(key) - 1].path)
                check(
                    replay
                    and replay["modulus"] == proof["modulus"]
                    and replay["residues"] == proof["residues"],
                    "modular proof",
                )
                if data[d][2] <= 14:
                    form, _ = expand(g, data, {}, 2000000, extract=d)
                    check(form == terms, "reconstructed polynomial")
                    exact += 1
        else:
            for c in g.checks:
                if c.kind != "invariant" or c.a == c.b:
                    continue
                data = lifted(g, [c.a, c.b])
                degree += max(data[c.a][2], data[c.b][2])
                a, _ = expand(g, data, {}, 2000000, extract=c.a)
                b, _ = expand(g, data, {}, 2000000, extract=c.b)
                check(a is not None and a == b, "invariant equality")
                exact += 1
        check(degree == batch["degree_sum"], "degree")
        check(
            Fraction(degree, 1 << batch["bits_per_coordinate"])
            == Fraction(batch["joint_bound"])
            <= cap,
            "joint risk",
        )
    return exact


def audit():
    data = json.loads((ROOT / "m42-results.json").read_text(encoding="utf-8"))
    rows = {r["case"]: r for r in data["cases"]}
    counts = Counter()
    extra = 0
    for label, source, entry, flags, expected, bound in cases():
        row = rows.pop(label)
        check(
            hashes(source) == row["sources"] and entry == row["entry"] and flags == row["defines"],
            label,
        )
        a = row["results"]["adaptive"]
        counts[a["verdict"]] += 1
        for method, r in row["results"].items():
            status = r["verdict"]
            if method == "adaptive" or status != "UNKNOWN":
                check(
                    status
                    in {
                        "safe": ("VALID", "PROBABLY_VALID"),
                        "error": ("FAIL",),
                        "unknown": ("UNKNOWN",),
                    }[expected],
                    label,
                )
            if status == "FAIL" and method != "cbmc":
                g = Frontend(source, entry, bound, flags, loops="bounded").g
                witness(g, r)
            if status == "PROBABLY_VALID":
                g = Frontend(source, entry, bound, flags, loops="auto").g
                extra += audit_risk(g, r)
    check(not rows, "extra rows")
    record = json.loads((ROOT / "m42-modules.json").read_text(encoding="utf-8"))
    source = project(record["size"], record["depth"])
    check(hashes(source) == record["hashes"], "cross-unit source set")
    g = Frontend(source).g
    r = record["results"]["adaptive"]
    check(r["zero_routes"] == {"pit-residue": 64} and r["queries"] == 0, "module coverage")
    check(
        all(x["verdict"] == "VALID" for k, x in record["results"].items() if k != "adaptive"),
        "exact baselines",
    )
    extra += audit_risk(g, r)
    print(
        dict(counts),
        "plus 64 cross-unit checks. Replayed failure inputs and recomputed risk budgets.",
    )
    print(extra, "small polynomial certificates verified by exact word expansion.")


if __name__ == "__main__":
    audit()
