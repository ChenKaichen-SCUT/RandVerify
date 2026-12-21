"""Compare indexed versus full materialization, same bitcode and proof rules."""

import json
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from c_clang import compile_units
from c_flow import Flow
from c_llvm import certify, ingest
from svcomp43 import COMMIT, GROUPS, tasks
from verify_c import ERRORS

SUITES = (*GROUPS[1:], "nla-digbench")
CAP = Fraction(1, 10**12)
# Keep the original budget for 97 pairs. Two tasks in todo/ are outside the suite.
PER_RUN = CAP / (97 * 2)


def backend(modules, indexed, delta=PER_RUN):
    trace = []
    flow = Flow()
    data = ingest(modules, flow, indexed, trace)
    extra = flow.certificates(True)
    r = certify(data, delta, extra=extra, batch="auto", trace=trace)
    return r, trace


def compare(meta, src, fast_first):
    out = dict(meta)
    order = ["indexed", "full"] if fast_first else ["full", "indexed"]
    out["first"] = order[0]
    try:
        with compile_units({meta["src"]: src}, data_model=meta["data_model"]) as (_, modules, info):
            out["compiler"] = info
            traces = []
            for method in order:
                start = perf_counter()
                r, trace = backend(modules, method == "indexed")
                r["analysis_ms"] = round((perf_counter() - start) * 1000, 3)
                r["trace_hash"] = sha256(json.dumps(trace).encode()).hexdigest()
                traces.append(trace)
                out[method] = r
            out["identical"] = traces[0] == traces[1]
    except ERRORS as e:
        out["unsupported"] = str(e)[:180]
    return out


def aggregate(rows):
    total = Counter()
    for row in rows:
        total["tasks"] += 1
        total["lines"] += row["lines"]
        if row.get("unsupported"):
            total["unsupported"] += 1
            continue
        r = row["indexed"]
        total["matched"] += row["identical"]
        total["compile_ms"] += row["compiler"]["compile_ms"]
        total["functions"] += r["cfg"]["functions"]
        total["materialized"] += r["context_metrics"]["materialized_functions"]
        for k in (
            "sites",
            "constant_certified",
            "variable_sites",
            "local_baseline",
            "certified",
            "random_certified",
            "random_attempted",
            "direct_only_extra",
        ):
            total[k] += r[k]
        for method in ("indexed", "full"):
            total[method + "_ms"] += row[method]["analysis_ms"]
        for key, value in r["variable_routes"].items():
            total[key] += value
    return {k: round(v, 3) for k, v in total.items()}


def run(path):
    out = {"commit": COMMIT, "budget": str(CAP), "cases": [], "totals": {}}
    for group in SUITES:
        group_rows = []
        for meta, src in tasks(group):
            row = compare(meta, src, len(group_rows) % 2 == 0)
            group_rows.append(row)
            out["cases"].append(row)
            if row.get("unsupported") or not row.get("identical"):
                print(group, row["src"], row.get("unsupported", "coverage mismatch"), flush=True)
        out["totals"][group] = aggregate(group_rows)
        print(group, out["totals"][group], flush=True)
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    if len(out["cases"]) != 95:
        raise ValueError("unexpected suite size")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
