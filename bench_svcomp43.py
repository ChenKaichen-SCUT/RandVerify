"""One compilation per task. Distinguish property results from IR certificates."""

import json
import platform
from argparse import ArgumentParser
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from c_clang import cfg_counts, compile_units
from c_llvm import certify, ingest
from svcomp43 import BASE, COMMIT, GROUPS, tasks
from verify_c import ERRORS, verify_c

BUDGET = Fraction(1, 10**12)


def analyze(meta, src):
    out = dict(meta)
    reach = meta["group"] == "loop-invariants"
    try:
        with compile_units({meta["src"]: src}, data_model=meta["data_model"], reach=reach) as (
            units,
            modules,
            info,
        ):
            out["compiler"] = info
            if reach:
                info["cfg"] = cfg_counts(modules)
                out["expected"] = meta["properties"]["unreach-call.prp"]
                for label in ("adaptive", "without_relations"):
                    out[label] = verify_c(
                        units,
                        property_kind="unreach-call",
                        relations=label == "adaptive",
                        unwind=3,
                        delta=BUDGET / 50,
                    )
            else:
                start = perf_counter()
                data = ingest(modules)
                out["extract_ms"] = round((perf_counter() - start) * 1000, 3)
                for label in ("adaptive", "exact"):
                    out[label] = certify(deepcopy(data), BUDGET / 50, label)
    except ERRORS as e:
        out["unsupported"] = str(e)[:200]
    return out


def run(path):
    report = {
        "repository": BASE,
        "commit": COMMIT,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "delta_adaptive_suite": str(BUDGET),
        "cases": [],
    }
    for group in GROUPS:
        for meta, src in tasks(group):
            row = analyze(meta, src)
            report["cases"].append(row)
            r = row.get("adaptive", {})
            print(
                group,
                meta["src"],
                r.get("verdict"),
                r.get("certified"),
                r.get("sites"),
                r.get("random_certified"),
                row.get("unsupported", ""),
                flush=True,
            )
            path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if len(report["cases"]) != 50:
        raise RuntimeError("unexpected task count")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
