"""Command-line interface. No source module is imported or executed."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from frontend import Program, Unknown
from engine import exact, probabilistic, replay_file
from polynomial import expand, auto
from hybrid import verify_vcs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    inputs = cli.add_mutually_exclusive_group(required=True)
    inputs.add_argument("source", nargs="?", type=Path, help="UTF-8 source containing the entry contract")
    inputs.add_argument("--sympy-ch", type=int, metavar="N",
                        help="verify the pinned SymPy kernels on all N by N integer matrices")
    cli.add_argument("--entry", default="verify")
    cli.add_argument("--library", type=Path, action="append", default=[],
                     help="additional file of pure helper definitions")
    cli.add_argument("--mode", choices=("adaptive", "adaptive-exact", "hybrid", "deterministic",
                                        "cvc5", "all", "sample", "exact", "expand", "auto"),
                     default="adaptive")
    cli.add_argument("--bits", type=int, help="target error exponent (default 64)")
    cli.add_argument("--epsilon", help="minimum fraction of invalid assertions for sample mode")
    cli.add_argument("--delta", help="total error target in adaptive, hybrid or sample mode")
    cli.add_argument("--explain", action="store_true", help="show the route for each verification condition")
    cli.add_argument("--seed", type=int, help="fixed-seed experiment, excludes a certified bound")
    cli.add_argument("--max-states", type=int, default=500000)
    cli.add_argument("--timeout-ms", type=int, default=5000, help="Z3 solver check timeout")
    cli.add_argument("--replay", type=Path, help="recheck a saved FAIL JSON result")
    cli.add_argument("--out", type=Path, help="write an additional JSON report")
    args = cli.parse_args()
    if args.sympy_ch is not None and (args.library or args.entry != "verify"):
        cli.error("--sympy-ch defines its own entry and library")
    if args.delta is not None and args.mode not in ("adaptive", "hybrid", "sample"):
        cli.error("--delta requires adaptive, hybrid or sample")
    if args.mode in ("hybrid", "adaptive") and args.delta is not None and args.bits is not None:
        cli.error("choose either --bits or --delta")
    if args.seed is not None and args.mode not in ("all", "sample", "auto"):
        cli.error("--seed is only available in legacy experiment modes all, sample and auto")
    if args.explain and args.mode not in ("hybrid", "deterministic", "adaptive", "adaptive-exact"):
        cli.error("--explain requires a decomposing verifier")
    if args.bits is None:
        args.bits = 64
    if not 1 <= args.bits <= 4096:
        cli.error("--bits must be between 1 and 4096")
    if args.delta is None:
        args.delta = "0.01" if args.mode == "sample" else f"1/{1 << args.bits}"
    if args.mode == "sample" and args.epsilon is None:
        cli.error("--mode sample needs --epsilon")
    if args.mode != "sample" and args.epsilon is not None:
        cli.error("--epsilon applies only to --mode sample")
    if args.out and args.out.resolve() in {p.resolve() for p in [args.source, *args.library, args.replay] if p}:
        cli.error("refusing to overwrite an input file with the report")
    start = perf_counter()
    result = {"source": str(args.source), "entry": args.entry}
    try:
        if args.sympy_ch is not None:
            from sympy_case import build
            p = build(args.sympy_ch)
            result.update(source="sympy.polys.matrices.dense", entry=p.entry)
        else:
            p = Program(args.source.read_text(encoding="utf-8-sig"), args.entry,
                        [x.read_text(encoding="utf-8-sig") for x in args.library])
        t = perf_counter()
        if p.induction:
            result["induction"] = p.induction
            if args.mode == "sample":
                raise Unknown("sampling does not establish a loop induction proof")
        result.update({"frontend_ms": round((t-start)*1000, 3),
                       "nodes": len(p.nodes), "assertions": len(p.obligations),
                       "boolean_inputs": len(p.flags), "integer_inputs": len(p.inputs),
                       "predicates": len(p.predicates)})
        if args.replay:
            witness = json.loads(args.replay.read_text(encoding="utf-8-sig"))["witness"]
            result.update(mode="replay", **replay_file(p, witness))
        elif args.mode in ("hybrid", "deterministic", "adaptive", "adaptive-exact"):
            result.update(verify_vcs(p, args.delta, deterministic=args.mode in ("deterministic","adaptive-exact"),
                                     adaptive=args.mode.startswith("adaptive"),
                                     limit=args.max_states, timeout_ms=args.timeout_ms,
                                     explain=args.explain))
        elif args.mode in ("exact", "cvc5"):
            result.update(exact(p, args.timeout_ms, backend="cvc5" if args.mode == "cvc5" else "z3"))
        elif args.mode == "expand":
            result.update(expand(p, args.max_states, args.timeout_ms))
        elif args.mode == "auto":
            result.update(auto(p, args.bits, args.seed, args.max_states, args.timeout_ms))
        else:
            result.update(probabilistic(p, args.bits, args.epsilon, args.delta,
                                        args.seed, args.max_states, args.timeout_ms))
        result["verification_ms"] = round((perf_counter()-t)*1000, 3)
    except (Unknown, OSError, SyntaxError, RecursionError, ValueError, ZeroDivisionError,
            OverflowError, TypeError, KeyError, MemoryError, RuntimeError, ImportError) as exc:
        result.update(verdict="UNKNOWN", reason=str(exc) or type(exc).__name__)
    result["total_ms"] = round((perf_counter()-start)*1000, 3)
    report = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
    print(report)
    return {"FAIL": 1, "UNKNOWN": 2, "SEEDED_PASS": 3}.get(result["verdict"], 0)


if __name__ == "__main__":
    sys.exit(main())
