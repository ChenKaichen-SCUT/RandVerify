"""One additional adaptive check per paired input, using a separate risk allocation."""

import gc
import json
from collections import Counter
from fractions import Fraction

from bench48 import SUITES, digest, examples, identity
from bench_c import ROOT
from c48 import structured_cover
from c_clang import compile_units
from check48 import replay

BUDGET = Fraction(1, 1 << 52)


def run():
    report = {"delta": str(BUDGET), "suites": {}}
    for suite in SUITES:
        cases = json.loads((ROOT / f"m48-{suite}.json").read_text(encoding="utf8"))["cases"]
        records = []
        work = Counter()
        for c, (_, _, src, flags, dm, world, _) in zip(cases, examples(suite), strict=True):
            if c["inputs"] != identity(src) or c["flags"] != flags or c["world"] != world:
                raise ValueError("input")
            pair = {}

            def observe(m, trace, labels, proof, claims, pair=pair):
                pair.update(
                    digest=m.digest,
                    cert_hash=digest(proof),
                    decisions=digest(labels),
                    inventory=digest([list(t[:4]) for t in trace]),
                )

            with compile_units(src, flags, dm, modular=True, linked=True) as (_, ms, _):
                gc.collect()
                d = structured_cover(ms, arm="F", delta=BUDGET, world=world, observer=observe)
                control = c["runs"]["C"]
                if any(control[k] != v for k, v in pair.items()) or not d["structured"]["accepted"]:
                    raise ValueError("paired decisions")
                # The cold input also has to pass the independent exact consumer.
                checked = replay(ms[0], c["certificate"], world)
                if digest(checked["sites"]) != control["early_hash"]:
                    raise ValueError("standalone")
            (attempt,) = d["structured"]["attempts"]
            pair.update(
                engine_ms=d["total_ms"],
                verify_ms=attempt["verify_ms"],
                risk=d["certificate_error_upper"],
                projected_sites=d["random_certified"],
                checker=attempt["checker"],
            )
            records.append(pair)
            work.update(pair["checker"])
        report["suites"][suite] = records
        print(suite, work["checked_rows"], work["projected_rows"], flush=True)
    return report


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(
        json.dumps(run(), separators=(",", ":")) + "\n", encoding="utf8", newline="\n"
    )
