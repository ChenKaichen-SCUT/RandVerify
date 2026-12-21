"""Audit M4.9 records. --replay additionally rechecks the public algorithms and concrete witnesses."""

import argparse
import json
from fractions import Fraction

from alpha49 import SHA, archive, coefficients, programs, source
from bench49 import BUDGET, ROOT, SIZES, controls, summary
from bench_blas49 import LARGE
from bench_onnx49 import SHA as ONNX_SHA
from bench_onnx49 import model
from check49 import check
from flow49 import parse, require
from onnx49 import extract, prepare, sources, specialize


def read(key):
    return json.loads((ROOT / f"m49-{key}.json").read_text(encoding="utf8"))


def random_record(d):
    require(d["verdict"] == "PROBABLY_VALID" and Fraction(d["delta"]) == BUDGET, "random verdict")
    q = Fraction(d["degree"], 1 << d["bits"])
    t = d["trials"]
    require(
        0 < q < 1 and t >= 1 and q**t == Fraction(d["error_upper"]) <= BUDGET < q ** (t - 1),
        "probability",
    )
    require(d.get("arithmetic") != "int64" or d["max_bits"] <= 63, "word envelope")
    if d.get("strategy") == "tensor-projection":
        require(
            2 * d["axes"] == d["degree"]
            and d["operator_entries"] == d["input_words"] * d["output_words"],
            "tensor bound",
        )
    return q**t


def verify_records(replay=False):
    alpha = read("alpha")
    cases = alpha["cases"]
    require(
        alpha["archive"] == SHA
        and len(cases) == len({item["id"] for item in cases}) == 93
        and alpha["summary"] == summary(alpha),
        "public records",
    )
    risks = []
    for c in cases:
        require(c["exact"] and c["random"]["degree"] == 2, "bilinear control")
        risks.append(random_record(c["random"]))
    if replay:
        for c, (key, dims, scale, w) in zip(cases, programs(archive()), strict=True):
            require(
                (key, len(w["U"]), scale) == (c["id"], c["rank"], c["scale"]), "factor provenance"
            )
            g = parse(source(dims, scale), w)
            require(
                g.fingerprint() == c["random"]["graph"] and coefficients(dims, scale, w),
                "sparse replay",
            )
    print("AlphaTensor", alpha["summary"])
    onnx = read("onnx")
    require(onnx["sha256"] == ONNX_SHA and onnx["groups"] == {"1": 18, "3": 6}, "ONNX inventory")
    runs = onnx["runs"]
    ids = set()
    groups = extract(model()) if replay else None
    pack = prepare(groups) if replay else None
    qs = []
    for i, (a, b, c) in enumerate(
        zip(*(runs[k]["cases"] for k in ("exact", "random", "auto")), strict=True)
    ):
        names = a["onnx_nodes"]
        require(
            names == b["onnx_nodes"] == c["onnx_nodes"] and not ids.intersection(names),
            "slice pairing",
        )
        ids.update(names)
        require(
            a["verdict"] == c["verdict"] == "VALID"
            and c["strategy"] == "coefficients"
            and a["graph"] == b["graph"]
            and b["bits"] == 8,
            "operator proof",
        )
        qs.append(random_record(b))
        if replay:
            require([n for n, _, _ in groups[i]] == names, "original operator IDs")
            src, w = sources(groups[i], pack[f"matrix{i}"], pack[f"sum{i}"])
            require(
                specialize(w) and parse(src, w).fingerprint() == b["graph"], "operator coefficients"
            )
    require(
        len(ids) == 36 and len(qs) == 24 and sum(qs) == Fraction(runs["random"]["error_upper"]),
        "ONNX aggregate",
    )
    risks.extend(qs)
    for k in ("random_mutant", "auto_mutant"):
        d = onnx[k]["cases"][0]
        require(
            d["verdict"] == "FAIL" and d["witness"]["values"]["z"][0][0] != 0, "bad compensation"
        )
        if replay:
            src, w = sources(groups[0], pack["matrix0"], pack["sum0"].copy())
            w["correction"][0, -1] += 1
            check(parse(src, w), replay=d)
    print("ONNX", len(ids), "operators in", len(qs), "groups")
    synth = read("synthetic")
    blas = read("blas")
    require(all(b["num_threads"] == 1 for b in blas["blas"]), "thread count")
    for c, b, (name, n) in zip(
        synth["cases"], blas["cases"], ((k, n) for k, v in SIZES.items() for n in v), strict=True
    ):
        d = c["random"]
        require(
            (c["kind"], c["n"]) == (name, n)
            and c["exact"]["graph"] == d["graph"] == b["graph"]
            and c["exact"]["verdict"] == "VALID"
            and b["matched"],
            "synthetic pairing",
        )
        risks.append(random_record(d))
        if "full" in c:
            require(c["full"]["graph"] == d["graph"], "tensor materialization pairing")
            risks.append(random_record(c["full"]))
    for c, (kind, n) in zip(read("large")["cases"], LARGE.items(), strict=True):
        require(c["kind"] == kind and c["n"] == n and c["exact"] and c["matched"], "scaling")
        d = c["random"]
        risks.append(random_record(d))
        print(
            kind,
            n,
            "ratios",
            *(round(c[k] / d["total_ms"], 3) for k in ("specialist_ms", "fp64_ms")),
        )
    faults = read("faults")["cases"]
    require(
        [c["kind"] for c in faults] == ["branches", "matrix", "tensor", "bilinear", "permutation"],
        "fault set",
    )
    for c in faults:
        require(
            c["random"]["graph"] == c["exact"]["graph"]
            and all(c[k]["verdict"] == "FAIL" and c[k]["witness"] for k in ("random", "exact")),
            "fault decision",
        )
    if replay:
        for c, (name, src, w) in zip(faults, controls(), strict=True):
            require(c["kind"] == name, "fault pairing")
            g = parse(src, w)
            for k in ("random", "exact"):
                check(g, replay=c[k])
    # Reserve budgets for faults as well, even if those checks produced a witness.
    require(
        onnx["auto_mutant"]["cases"][0]["strategy"] == "coefficients",
        "deterministic pack counterexample",
    )
    calls = len(risks) + len(faults) + 1
    require(
        len(risks) == 130
        and sum(risks) <= len(risks) * BUDGET
        and calls * BUDGET < Fraction(1, 10**12),
        "aggregate risk",
    )
    print("Allocated", calls, "random checks at", str(BUDGET), "joint bound", str(calls * BUDGET))
    if replay:
        print("Public inputs and fault witnesses replayed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", action="store_true")
    verify_records(p.parse_args().replay)
