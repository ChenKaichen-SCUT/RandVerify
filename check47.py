"""Standalone M4.7 certificate checker. Runs neither search nor the M4.6 solver."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

from c47_check import verify
from c47_ir import Model
from c_clang import compile_units
from c_llvm import catalogue, read_cfg
from c_modular import NativeFlow
from c_units import load_units
from frontend import Unknown


def reconstruct(module, world):
    """Re-index typed sites from SSA without computing any legacy proof."""
    flow = NativeFlow([module])
    functions, primary = catalogue([module], flow, True)
    metrics = Counter()
    for fn in functions:
        if fn not in primary:
            continue
        defs, preds, calls, returns, divs = read_cfg(fn, metrics)
        frame = flow.register(fn, defs, preds, calls, returns)
        for b, _, ins in divs:
            _, d = ins.operands
            if str(ins.type) not in ("i32", "i64") or d.value_kind.name == "constant_int":
                continue
            node = defs.get(d)
            if node is not None and node.opcode in ("phi", "select"):
                arms = list(node.operands)[int(node.opcode == "select") :]
                if arms and all(
                    a.value_kind.name == "constant_int" and a.get_constant_value() != 0
                    for a in arms
                ):
                    continue
            flow.sites[len(flow.sites)] = (frame, d, b)
    return Model(module, flow, world)


def replay(src, cert, *, world="open", defines=(), data_model="LP64", random=False, delta="1e-12"):
    with compile_units(src, defines, data_model, modular=True, linked=True) as (_, ms, meta):
        start = perf_counter()
        model = reconstruct(ms[0], world)
        ready = perf_counter()
        claims, stats, risk, _ = verify(model, cert, random, delta)
        return {
            "certificate": "ACCEPTED",
            "world": world,
            "scope": "M4.7 evidence only, no source verdict",
            "sites": {str(i): r for i, r in claims.items()},
            "certificate_error_upper": risk,
            "checker": stats,
            "compile_ms": meta["compile_ms"],
            "reconstruct_ms": round((ready - start) * 1000, 4),
            "verify_ms": round((perf_counter() - ready) * 1000, 4),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("certificate", type=Path)
    p.add_argument("source", type=Path, nargs="+")
    p.add_argument("--world", choices=("open", "executable"), default="open")
    p.add_argument("--random", action="store_true", help="fresh random replay, exact by default")
    p.add_argument("--delta", default="1e-12")
    p.add_argument("--data-model", choices=("LP64", "ILP32"), default="LP64")
    p.add_argument("-D", dest="defines", action="append", default=[])
    opts = vars(p.parse_args())
    try:
        path = opts.pop("certificate")
        if path.stat().st_size > 16000000:
            raise Unknown("certificate size budget")
        proof = json.loads(path.read_text(encoding="utf8"))
        r = replay(load_units(opts.pop("source")), proof, **opts)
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
    print(json.dumps(r, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
