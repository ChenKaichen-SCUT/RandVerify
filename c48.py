"""M4.8. Check the light proof first, then solve only uncovered LLVM sites."""

import json
from collections import Counter
from pathlib import Path
from time import perf_counter, perf_counter_ns

from c47 import ms
from c47_check import Reject, verify
from c47_propose import Search
from c48_index import inventory, model48
from c_ir import Check, Graph
from c_llvm import Slice
from c_modular import finish_modular
from frontend import Unknown
from hybrid import probability

ARMS = tuple("ABCDEF")


def residual(flow, indices, budget, terms, residues, scan, discovery):
    if not indices:
        return {}, {}, 0
    start = perf_counter()
    graph = Graph()
    original = flow.sites
    selected = {}
    parts = {}
    trace = []
    widths = Counter()
    for j, i in enumerate(indices):
        f, v, b = original[i]
        if f.fn not in parts:
            parts[f.fn] = Slice(graph, f.defs, f.preds)
        part = parts[f.fn]
        guard = part.guards(b)
        value = part.word(v)
        selected[j] = (f, v, b)
        widths[str(v.type)] += 1
        trace.append([j])
        graph.checks.append(Check("zero", guard, flow.site_ops[i], graph.one, value, 0, 0, "", ""))
    counts = Counter(sites=len(indices))
    pending = {}
    conditional = {}

    def observe(trace, remaining, extra, cond, flow, g):
        for j, row in enumerate(trace):
            if j in extra:
                pending[indices[j]] = "mod-" + extra[j]
            elif j not in remaining:
                pending[indices[j]] = row[-1]
        conditional.update({indices[j]: v for j, v in cond.items()})

    flow.sites = selected
    try:
        r = finish_modular(
            flow,
            (graph, counts, widths),
            trace,
            budget,
            "exact",
            terms,
            residues,
            "exact",
            scan,
            discovery,
            False,
            observe,
            start,
        )
        if r["certified"] != len(pending) or r["direct_only_extra"] != len(conditional):
            raise Unknown("residual trace mismatch")
    finally:
        flow.sites = original
    return pending, conditional, len(graph.nodes)


def structured_cover(
    modules,
    *,
    arm="C",
    world="open",
    delta="1e-12",
    explain=False,
    provided=None,
    emit=None,
    term_budget=200000,
    use_residues=True,
    scan="indexed",
    discovery="auto",
    observer=None,
    solve_all=False,
):
    if len(modules) != 1 or arm not in ARMS or (provided is not None and emit is not None):
        raise Unknown("invalid structured configuration")
    if discovery not in ("off", "auto", "deterministic", "random"):
        raise Unknown("invalid discovery mode")
    start = perf_counter_ns()
    budget = probability(delta)
    module = modules[0]
    flow, trace, widths = inventory(module, scan)
    info = {"arm": arm, "world": world, "index_ms": ms(start), "replay": provided is not None}
    t = perf_counter_ns()
    m, targets = model48(module, flow, world, provided)
    info.update(model_ms=ms(t), model=dict(m.stats), digest=m.digest)
    cert = None
    claims = {}
    risk = "0"
    projected = set()
    info["attempts"] = []
    for strategy in [arm, "A"] if arm != "A" and provided is None else [arm]:
        attempt = {"arm": strategy}
        info["attempts"].append(attempt)
        t = perf_counter_ns()
        try:
            if provided is None:
                producer = Search(m, strategy in "CDF", fixed=strategy == "E")
                attempt["propagate_ms"] = ms(t)
                t = perf_counter_ns()
                proof = producer.propose()
                attempt["search_ms"] = ms(t)
                attempt["analysis"] = dict(producer.stats)
                del producer
            else:
                proof = provided["proof"]
            t = perf_counter_ns()
            claims, stats, risk, projected = verify(
                m, proof, strategy in "BD", budget, adaptive=strategy == "F"
            )
            attempt.update(checker=stats, verify_ms=ms(t))
            cert = {"format": "rv48.1", "targets": targets, "proof": proof}
            break
        except Unknown as exc:
            if provided is not None:
                raise
            attempt["rejected"] = str(exc)
    info["accepted"] = cert is not None
    if cert is None and emit is not None:
        raise Reject("no accepted certificate for export")
    rest = [i for i in flow.sites if solve_all or i not in claims]
    t = perf_counter_ns()
    late, conditional, nodes = residual(
        flow, rest, budget, term_budget, use_residues, scan, discovery
    )
    if solve_all:
        for i in claims:
            late.pop(i, None)
            conditional.pop(i, None)
    info.update(
        residual_ms=ms(t),
        residual_nodes=nodes,
        residual_sites=len(rest),
        residual_proved=len(late),
        early=len(claims),
        modeled=len(flow.sites),
        early_routes=dict(Counter(claims.values())),
        materialized=len(flow.frames),
    )
    variable_routes = Counter("cert-" + route for route in claims.values())
    variable_routes.update(late.values())
    counts = Counter(key for *_, key in trace if type(key) is str)
    if counts["literal-arms"]:
        variable_routes["literal-arms"] = counts["literal-arms"]
    proven = counts["literal"] + sum(variable_routes.values())
    n = len(trace)
    variables = n - counts["literal"] - counts["zero-literal"]
    verdicts = [
        "literal"
        if key == "literal"
        else "literal-arms"
        if key == "literal-arms"
        else "early"
        if key in claims
        else "exact"
        if key in late
        else "conditional"
        if key in conditional
        else "unknown"
        for *_, key in trace
    ]
    if sum(k not in ("conditional", "unknown") for k in verdicts) != proven:
        raise Unknown("invalid evidence accounting")
    elapsed = ms(start)
    if observer:
        observer(m, trace, verdicts, cert, claims)
    if explain:
        info["sites"] = verdicts
        live = set(cert["proof"]["parameters"]) if cert else set()
        info["assumptions"] = [
            {
                "function": fn,
                "arg_nonzero": arg,
                "type": ty,
                "closure": m.status[i],
                "pointer_flow": m.pointer_flags.get(fn),
                "entry_proved": i in live,
            }
            for i, (fn, arg, ty) in enumerate(m.labels)
        ]
        info["targets"] = targets
    if emit is not None:
        with Path(emit).open("x", encoding="utf8", newline="\n") as file:
            json.dump(cert, file, indent=2)
    return {
        "verdict": "UNKNOWN",
        "reason": "partial IR coverage only, no source verdict",
        "scope": "linked LLVM with main as sole entry and no hidden calls or replacement definitions"
        if world == "executable"
        else "LLVM local arithmetic evidence under open linkage",
        "context_mode": "structured",
        "mode": arm,
        "scan": scan,
        "sites": n,
        "widths": dict(widths),
        "variable_sites": variables,
        "certified": proven,
        "constant_certified": counts["literal"],
        "uncertified": n - proven,
        "direct_only_extra": len(conditional),
        "direct_only_routes": dict(Counter(conditional.values())),
        "variable_routes": dict(variable_routes),
        "delta": str(budget),
        "certificate_error_upper": risk,
        "random_certified": len(projected),
        "structured": info,
        "total_ms": elapsed,
    }
