"""Reconstruct M4.8 pointer flows and arithmetic goals without search or fallback."""

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

from c47_check import verify
from c48_index import inventory, model48
from c_clang import compile_units
from c_units import load_units
from frontend import Unknown


def replay(module, cert, world="open", random=False, delta="1e-12"):
    flow, trace, _ = inventory(module, "indexed")
    model, _ = model48(module, flow, world, cert)
    claims, stats, bound, _ = verify(model, cert["proof"], random, delta)
    positions = {str(j): claims[key] for j, (*_, key) in enumerate(trace) if key in claims}
    return {
        "certificate": "ACCEPTED",
        "world": world,
        "scope": "M4.8 early evidence only",
        "sites": positions,
        "resolved_indirect": model.stats["resolved_indirect"],
        "checker": stats,
        "certificate_error_upper": bound,
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("certificate", type=Path)
    p.add_argument("source", nargs="+", type=Path)
    p.add_argument("--world", choices=("open", "executable"), default="open")
    p.add_argument("--random", action="store_true")
    p.add_argument("--delta", default="1e-12")
    p.add_argument("--data-model", choices=("LP64", "ILP32"), default="LP64")
    p.add_argument("-D", dest="defines", action="append", default=[])
    args = p.parse_args()
    try:
        if args.certificate.stat().st_size > 16000000:
            raise Unknown("certificate size budget")
        proof = json.loads(args.certificate.read_text(encoding="utf8"))
        with compile_units(
            load_units(args.source), args.defines, args.data_model, modular=True, linked=True
        ) as (_, ms, _):
            answer = replay(ms[0], proof, args.world, args.random, args.delta)
    except (
        Unknown,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        RuntimeError,
        OSError,
        OverflowError,
        MemoryError,
        ImportError,
    ) as exc:
        print(json.dumps({"certificate": "NOT_ACCEPTED", "reason": str(exc)}))
        return 2
    print(json.dumps(answer, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
