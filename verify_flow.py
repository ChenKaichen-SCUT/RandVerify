"""Compare two statically parsed integer tensor functions for all inputs of the declared shapes."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

from check49 import check
from flow49 import load_weights, parse
from frontend import Unknown


def verify(source, weights=None, method="auto", delta="1e-12", replay=None):
    start = perf_counter()
    g = parse(source, weights)
    build = perf_counter()
    d = check(g, method, delta, replay=replay)
    d.update(
        build_ms=round((build - start) * 1000, 4),
        total_ms=round((perf_counter() - start) * 1000, 4),
    )
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--weights", type=Path, help="NPZ file of fixed integer arrays")
    p.add_argument("--method", choices=("auto", "random", "full", "exact"), default="auto")
    p.add_argument("--delta", default="1e-12")
    p.add_argument("--report", type=Path, help="write a new JSON result including any witness")
    p.add_argument("--replay", type=Path, help="exactly validate a previously reported failure")
    a = p.parse_args()
    t = perf_counter()
    try:
        src = a.source.read_text(encoding="utf8")
        weights = load_weights(a.weights) if a.weights else None
        replay = json.loads(a.replay.read_text(encoding="utf8")) if a.replay else None
        if a.replay and not isinstance(replay, dict):
            raise Unknown("expected a failure record")
        d = verify(src, weights, a.method, a.delta, replay)
        d["with_io_ms"] = round(1000 * (perf_counter() - t), 4)
        if a.report:
            with a.report.open("x", encoding="utf8", newline="\n") as f:
                json.dump(d, f, indent=2)
                f.write("\n")
    except (
        Unknown,
        ValueError,
        OverflowError,
        RecursionError,
        IndexError,
        TypeError,
        KeyError,
        SyntaxError,
        MemoryError,
        OSError,
        AttributeError,
        BadZipFile,
        EOFError,
    ) as exc:
        d = {"verdict": "UNKNOWN", "reason": str(exc)[:300]}
    print(json.dumps(d, indent=2))
    return {"FAIL": 1, "UNKNOWN": 2}.get(d["verdict"], 0)


if __name__ == "__main__":
    sys.exit(main())
