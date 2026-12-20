"""Command-line interface. No source module is imported or executed."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from frontend import Program, Unknown
from engine import exact, probabilistic, replay_file
from polynomial import expand, auto


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="UTF-8 source containing the entry contract")
    cli.add_argument("--entry", default="verify")
    cli.add_argument("--library", type=Path, action="append", default=[],
                     help="additional file of pure helper definitions")
    cli.add_argument("--mode", choices=("all", "sample", "exact", "expand", "auto"), default="auto")
    cli.add_argument("--bits", type=int, default=64, help="target algebraic error exponent")
    cli.add_argument("--epsilon", help="minimum fraction of invalid assertions for sample mode")
    cli.add_argument("--delta", default="0.01", help="total error target for sample mode")
    cli.add_argument("--seed", type=int, help="fixed-seed experiment, excludes a certified bound")
    cli.add_argument("--max-states", type=int, default=500000)
    cli.add_argument("--timeout-ms", type=int, default=5000, help="Z3 solver check timeout")
    cli.add_argument("--replay", type=Path, help="recheck a saved FAIL JSON result")
    cli.add_argument("--out", type=Path, help="write an additional JSON report")
    args = cli.parse_args()
    if args.mode == "sample" and args.epsilon is None:
        cli.error("--mode sample needs --epsilon")
    if args.mode != "sample" and args.epsilon is not None:
        cli.error("--epsilon applies only to --mode sample")
    if args.out and args.out.resolve() in {p.resolve() for p in [args.source, *args.library, args.replay] if p}:
        cli.error("refusing to overwrite an input file with the report")
    start = perf_counter()
    result = {"source": str(args.source), "entry": args.entry}
    try:
        p = Program(args.source.read_text(encoding="utf-8-sig"), args.entry,
                    [x.read_text(encoding="utf-8-sig") for x in args.library])
        t = perf_counter()
        result.update({"frontend_ms": round((t-start)*1000, 3),
                       "nodes": len(p.nodes), "assertions": len(p.obligations),
                       "boolean_inputs": len(p.flags), "integer_inputs": len(p.inputs),
                       "predicates": len(p.predicates)})
        if args.replay:
            witness = json.loads(args.replay.read_text(encoding="utf-8-sig"))["witness"]
            result.update(mode="replay", **replay_file(p, witness))
        elif args.mode == "exact":
            result.update(exact(p, args.timeout_ms))
        elif args.mode == "expand":
            result.update(expand(p, args.max_states, args.timeout_ms))
        elif args.mode == "auto":
            result.update(auto(p, args.bits, args.seed, args.max_states, args.timeout_ms))
        else:
            result.update(probabilistic(p, args.bits, args.epsilon, args.delta,
                                        args.seed, args.max_states, args.timeout_ms))
        result["verification_ms"] = round((perf_counter()-t)*1000, 3)
    except (Unknown, OSError, SyntaxError, RecursionError, ValueError, ZeroDivisionError,
            OverflowError, TypeError, KeyError, MemoryError) as exc:
        result.update(verdict="UNKNOWN", reason=str(exc) or type(exc).__name__)
    result["total_ms"] = round((perf_counter()-start)*1000, 3)
    report = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
    print(report)
    return {"FAIL": 1, "UNKNOWN": 2, "SEEDED_PASS": 3}.get(result["verdict"], 0)


if __name__ == "__main__":
    sys.exit(main())
