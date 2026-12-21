"""Statically verify integer division and remainder in a closed subset of C."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

from c_batch import prove as prove_batch
from c_frontend import Frontend
from c_induct import UnsupportedInduction
from c_proof import screen
from c_residue import residues
from c_solver import Solver
from c_summary import Summaries, replay_full
from c_units import Preprocessed, load_units
from frontend import Unknown
from hybrid import probability

ERRORS = (
    Unknown,
    ValueError,
    SyntaxError,
    RecursionError,
    ImportError,
    TypeError,
    OSError,
    OverflowError,
    MemoryError,
    RuntimeError,
    KeyError,
    IndexError,
    AttributeError,
)


def _attempt(
    source,
    entry="main",
    *,
    delta="1e-12",
    mode="adaptive",
    unwind=8,
    timeout_ms=2000,
    defines=(),
    explain=False,
    term_budget=200000,
    loops="auto",
    infer=True,
    use_residues=True,
    relations=True,
    property_kind="division",
    summaries=True,
    batch="auto",
    recenter=True,
    ri=None,
):
    start = perf_counter()
    r = {
        "entry": entry,
        "mode": mode,
        "unwind": unwind,
        "defines": sorted(defines),
        "word_bits": 32,
        "property": "unreach-call"
        if property_kind == "unreach-call"
        else "integer division and remainder by zero",
        "verdict": "UNKNOWN",
    }
    try:
        budget = probability(delta)
        if (
            mode not in ("adaptive", "exact", "smt")
            or timeout_ms <= 0
            or not 0 <= term_budget <= 2000000
        ):
            raise Unknown("invalid algorithm or timeout")
        reach = property_kind == "unreach-call"
        if property_kind not in ("division", "unreach-call") or (
            reach and (not isinstance(source, Preprocessed) or entry != "main")
        ):
            raise Unknown("unreach-call requires --frontend clang and main")
        target = "reach" if reach else "zero"
        cache = (
            Summaries(budget, mode, term_budget, timeout_ms, use_residues)
            if summaries and mode != "smt"
            else None
        )
        f = Frontend(
            source,
            entry,
            unwind,
            defines,
            loops,
            infer,
            relations=relations,
            ri=ri,
            reach=reach,
            summaries=cache,
        )
        g = f.g
        r["summaries"] = cache.report if cache else {}
        r["summary_queries"] = sum(item["queries"] for item in r["summaries"].values())
        r.update(induction=f.induction, loop_mode=loops)
        built = perf_counter()
        r.update(
            delta=str(budget),
            functions=sorted(f.used),
            outside_scope=sorted(f.functions.keys() - f.used),
            inputs=len(g.inputs),
            nodes=len(g.nodes),
            build_ms=round((built - start) * 1000, 3),
            obligations=dict(Counter(c.kind for c in g.checks)),
        )
        batch_solved, r["affine_batch"] = prove_batch(g, budget, batch, term_budget, explain)
        solved, stats = (
            ({}, {"candidates": 0})
            if mode == "smt"
            else screen(g, budget, mode == "exact", term_budget, skip=batch_solved)
        )
        solved.update(batch_solved)
        if use_residues and mode != "smt":
            r["residue"] = residues(g, solved, budget, mode == "exact", term_budget)
        r.update(random=stats, screen_ms=round((perf_counter() - built) * 1000, 3))
        solver = None
        problems = []
        found = None
        for k, c in enumerate(g.checks):
            if k in solved:
                continue
            if solver is None:
                solver = Solver(g, timeout_ms, recenter=recenter and mode != "smt")
            status, evidence = solver.solve(k, target)
            if status == "proved":
                solved[k] = "smt"
            elif status == "unknown":
                problems.append(dict(c.where(), reason=evidence))
            elif f.induction:
                problems.append(dict(c.where(), reason="inductive obligation not established"))
                break
            elif evidence["kind"] == target:
                found = evidence
                solved.pop(found["obligation"] - 1, None)
                break
            else:
                problems.append(
                    dict(
                        evidence,
                        reason={
                            "zero": "division before property could be established",
                            "overflow": "reachable signed overflow",
                            "bounds": "array index not proven in bounds",
                            "unwind": "loop bound insufficient",
                        }[evidence["kind"]],
                    )
                )
        r["queries"] = solver.queries if solver else 0
        r["pivots"] = solver.pivots if solver else 0
        r["solver_nodes"] = len(solver.values) if solver else 0
        r["discharged"] = dict(Counter(solved.values()))
        r["zero_routes"] = dict(Counter(v for k, v in solved.items() if g.checks[k].kind == "zero"))
        if explain:
            failed = found["obligation"] if found else None
            r["conditions"] = [
                dict(
                    c.where(),
                    id=k + 1,
                    route="counterexample" if k + 1 == failed else solved.get(k, "unresolved"),
                    branch_conditions=len(c.path),
                )
                for k, c in enumerate(g.checks)
            ]
        if found:
            if r["summaries"]:
                found = replay_full(source, entry, unwind, defines, reach, found)
            r.update(verdict="FAIL", counterexample=found)
        elif problems:
            r.update(reason=problems[0]["reason"], issues=problems[:10], unresolved=len(problems))
        else:
            if len(solved) != len(g.checks):
                raise Unknown("missing obligations")
            risk = (cache and cache.risk) or any(
                v.startswith("pit-") or v == "batch-affine" for v in solved.values()
            )
            r.update(verdict="PROBABLY_VALID" if risk else "VALID")
    except ERRORS as exc:
        r.update(verdict="UNKNOWN", reason=str(exc) or type(exc).__name__)
        if isinstance(exc, UnsupportedInduction):
            r["bounded_retry"] = True
    r["total_ms"] = round((perf_counter() - start) * 1000, 3)
    return r


def verify_c(
    source,
    entry="main",
    *,
    delta="1e-12",
    mode="adaptive",
    unwind=8,
    timeout_ms=2000,
    defines=(),
    explain=False,
    term_budget=200000,
    loops="auto",
    use_residues=True,
    relations=True,
    property_kind="division",
    summaries=True,
    frontend="builtin",
    data_model="LP64",
    batch="auto",
    context="local",
    scan="indexed",
    recenter=True,
    discovery="auto",
    arm=None,
    world="open",
    emit_certificate=None,
    check_certificate=None,
):
    """Preallocate all random budgets, including retries after inconclusive induction."""
    start = perf_counter()
    advanced = (
        arm is not None
        or world != "open"
        or emit_certificate is not None
        or check_certificate is not None
    )
    special = context in ("certified", "structured")
    if (advanced and not special) or (special and frontend != "llvm"):
        return {
            "verdict": "UNKNOWN",
            "reason": "certificate controls require --frontend llvm and certified or structured context",
        }
    if frontend != "builtin":
        from c_clang import compile_and_verify

        return compile_and_verify(
            source,
            frontend=frontend,
            data_model=data_model,
            entry=entry,
            delta=delta,
            mode=mode,
            unwind=unwind,
            timeout_ms=timeout_ms,
            defines=defines,
            explain=explain,
            term_budget=term_budget,
            loops=loops,
            use_residues=use_residues,
            relations=relations,
            property_kind=property_kind,
            summaries=summaries,
            batch=batch,
            context=context,
            scan=scan,
            recenter=recenter,
            discovery=discovery,
            arm=arm,
            world=world,
            emit_certificate=emit_certificate,
            check_certificate=check_certificate,
        )
    try:
        if context == "modular":
            raise Unknown("modular context needs --frontend llvm")
        target = probability(delta)
        if discovery not in ("auto", "off", "deterministic", "random"):
            raise Unknown("invalid relation discovery mode")
        if batch not in ("auto", "online", "off", "exact", "random"):
            raise Unknown("invalid affine batch policy")
        if mode == "smt":
            batch = "off"
        elif mode == "exact" and batch != "off":
            batch = "exact"
        if loops not in ("auto", "bounded", "induct"):
            raise Unknown("expected auto, bounded or induct")
    except ERRORS as exc:
        return {"verdict": "UNKNOWN", "reason": str(exc)}
    # Reserve one extra attempt only for a potential speculative loop translation.
    texts = source.values() if isinstance(source, dict) else (source,)
    discover = (
        relations
        and discovery != "off"
        and loops != "bounded"
        and any(isinstance(s, str) and re.search(r"\b(?:while|do|for)\b", s) for s in texts)
    )
    ri = (
        ("deterministic" if mode != "adaptive" or discovery == "deterministic" else "random")
        if discover
        else None
    )
    schedule = [(loops, True, ri)]
    if ri:
        schedule.append((loops, True, None))
    if loops != "bounded":
        schedule.extend([(loops, False, None), ("bounded", False, None)])
    budget = target / (
        len(schedule)
        * (
            1
            + int(use_residues)
            + int(summaries and mode != "smt")
            + int(batch in ("random", "auto", "online"))
        )
    )
    history = []
    bounded_retry = False
    retry_legacy = False
    for style, infer, discovery_mode in schedule:
        if ri and infer and not discovery_mode and not retry_legacy:
            continue
        if bounded_retry and style != "bounded":
            continue
        r = _attempt(
            source,
            entry,
            delta=budget,
            mode=mode,
            unwind=unwind,
            timeout_ms=timeout_ms,
            defines=defines,
            explain=explain,
            term_budget=term_budget,
            loops=style,
            infer=infer,
            use_residues=use_residues,
            property_kind=property_kind,
            relations=relations,
            summaries=summaries,
            batch=batch,
            recenter=recenter,
            ri=discovery_mode,
        )
        history.append(
            {
                "loops": style,
                "infer": infer,
                "discovery": discovery_mode,
                "joint": r.get("affine_batch", {}).get("phases"),
                "rejected": r.get("affine_batch", {}).get("rejected", False),
                "verdict": r["verdict"],
                "reason": r.get("reason"),
                "ms": r["total_ms"],
            }
        )
        bounded_retry = r.get("bounded_retry", False)
        # A speculative translation may exhaust a resource before returning its graph.
        retry_legacy = bool(discovery_mode) and (
            "induction" not in r or any(i["discovery"].get("equations") for i in r["induction"])
        )
        if r["verdict"] != "UNKNOWN" or not (r.get("induction") or bounded_retry or retry_legacy):
            break
    r.update(
        attempts=history,
        delta=str(target),
        per_batch=str(budget),
        total_ms=round((perf_counter() - start) * 1000, 3),
    )
    if r["verdict"] in ("VALID", "PROBABLY_VALID"):
        r["error_upper"] = str(target if r["verdict"] == "PROBABLY_VALID" else 0)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        nargs="+",
        help="C translation units and explicitly supplied local headers",
    )
    parser.add_argument("--entry", default="main")
    parser.add_argument(
        "--frontend",
        choices=("builtin", "clang", "llvm"),
        default="builtin",
        help="Clang preprocessed C proof, or LLVM module-wide partial coverage only",
    )
    parser.add_argument("--data-model", choices=("ILP32", "LP64"), default="LP64")
    parser.add_argument(
        "--property", dest="property_kind", choices=("division", "unreach-call"), default="division"
    )
    parser.add_argument("--no-relations", dest="relations", action="store_false")
    parser.add_argument(
        "--discovery",
        choices=("auto", "off", "random", "deterministic"),
        default="auto",
        help="multivariate loop proposals. Exact verification always uses deterministic proposals.",
    )
    parser.add_argument("--no-summaries", dest="summaries", action="store_false")
    parser.add_argument(
        "--no-recenter",
        dest="recenter",
        action="store_false",
        help="disable the bijective change of variables for SMT",
    )
    parser.add_argument(
        "--batch",
        choices=("auto", "online", "off", "exact", "random"),
        default="auto",
        help="guard-dependent affine proof batch, --exact disables random draws",
    )
    parser.add_argument(
        "--context",
        choices=("off", "local", "direct", "modular", "certified", "structured"),
        default="local",
        help="LLVM only. structured checks local evidence before building residual proof obligations",
    )
    parser.add_argument(
        "--arm",
        choices=tuple("ABCDEF"),
        help="C by default. In structured mode E uses fixed projections, F adaptively projects unchecked rows",
    )
    parser.add_argument(
        "--world",
        choices=("open", "executable"),
        default="open",
        help="executable assumes main is the only external entry and no hidden calls",
    )
    cert = parser.add_mutually_exclusive_group()
    cert.add_argument("--emit-certificate", type=Path)
    cert.add_argument("--check-certificate", type=Path)
    parser.add_argument(
        "--scan",
        choices=("indexed", "full"),
        default="indexed",
        help="LLVM only. Inspect typed functions on demand or visit every function",
    )
    parser.add_argument("-D", action="append", default=[], dest="defines")
    parser.add_argument("--delta", default="1e-12")
    parser.add_argument("--unwind", type=int, default=8)
    parser.add_argument("--loops", choices=("auto", "induct", "bounded"), default="auto")
    parser.add_argument("--no-residues", dest="use_residues", action="store_false")
    parser.add_argument("--timeout-ms", type=int, default=2000)
    parser.add_argument("--term-budget", type=int, default=200000)
    parser.add_argument("--explain", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--exact", action="store_const", const="exact", dest="mode")
    modes.add_argument("--smt", action="store_const", const="smt", dest="mode")
    parser.set_defaults(mode="adaptive")
    args = vars(parser.parse_args())
    try:
        src = load_units(args.pop("source"))
        r = verify_c(src, **args)
    except ERRORS as exc:
        r = {"verdict": "UNKNOWN", "reason": str(exc)}
    print(json.dumps(r, indent=2))
    return {"FAIL": 1, "UNKNOWN": 2}.get(r["verdict"], 0)


if __name__ == "__main__":
    sys.exit(main())
