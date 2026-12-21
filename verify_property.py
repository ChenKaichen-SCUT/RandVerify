"""Statically check a finite program. Read universal and proximity verdicts separately."""

import argparse
import json
from pathlib import Path

from frontend import Unknown
from semantics410 import PROPERTIES
from testing410 import verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--property", dest="prop", choices=PROPERTIES, default="assertion")
    p.add_argument(
        "--metric", choices=("auto", "test", "input", "hamming", "coordinate"), default="auto"
    )
    p.add_argument("--size", type=int, help="exclusive upper bound on the index")
    p.add_argument("--engine", choices=("auto", "exact", "random", "blackbox"), default="auto")
    p.add_argument("--task", choices=("both", "universal", "distance"), default="both")
    p.add_argument("--epsilon", default="1/100")
    p.add_argument("--delta", default="1e-6")
    p.add_argument(
        "--budget", type=int, default=512, help="maximum number of full probe evaluations (1..4096)"
    )
    p.add_argument("--boxes", type=int, default=32, help="maximum static boxes (1..128)")
    p.add_argument("--report", type=Path)
    p.add_argument("--replay", type=Path)
    args = vars(p.parse_args())
    task = args["task"]
    try:
        source = args.pop("source").read_text(encoding="utf8")
        report = args.pop("report")
        if args["replay"]:
            args["replay"] = json.loads(args["replay"].read_text(encoding="utf8"))
        result = verify(source, **args)
        if report:
            with report.open("x", encoding="utf8", newline="\n") as f:
                json.dump(result, f, indent=2)
                f.write("\n")
    except (
        Unknown,
        ValueError,
        TypeError,
        SyntaxError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
        MemoryError,
        RecursionError,
        OSError,
    ) as exc:
        result = {"verdict": "UNKNOWN", "proximity": "UNKNOWN", "reason": str(exc)[:300]}
    print(json.dumps(result, indent=2))
    if result["verdict"] == "FAIL":
        return 1
    if task == "distance":
        return 2 if result["proximity"] == "UNKNOWN" else 0
    return 2 if result["verdict"] == "UNKNOWN" else 0


if __name__ == "__main__":
    raise SystemExit(main())
