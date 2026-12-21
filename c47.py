"""M4.7. A fixed exact M4.6 baseline plus separately certifiable LLVM conclusions."""

import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

from c47_check import Reject, verify
from c47_ir import Model
from c_modular import modular_cover
from frontend import Unknown
from hybrid import probability

ARMS = ("A", "B", "C", "D")


def ms(t):
    return round((perf_counter_ns() - t) / 1e6, 4)


def solve(m, arm, delta, provided=None, sample=None):
    if arm not in ARMS:
        raise Unknown("unknown arm")
    random_analysis = arm in ("C", "D")
    random_check = arm in ("B", "D")
    report = {"arm": arm, "replay": provided is not None}
    t = perf_counter_ns()
    if provided is None:
        from c47_propose import Search

        producer = Search(m, random_analysis)
        report["propagate_ms"] = ms(t)
        if sample:
            sample("propagate")
        t = perf_counter_ns()
        cert = producer.propose()
        report["search_ms"] = ms(t)
        report["analysis"] = dict(producer.stats)
        if sample:
            sample("search")
        del producer
    else:
        cert = provided
    t = perf_counter_ns()
    try:
        claims, stats, bound, projected = verify(m, cert, random_check, delta)
        report.update(checker=stats, risk=bound, accepted=True)
    except Reject as exc:
        claims, projected = {}, set()
        report.update(accepted=False, reason=str(exc), checker={}, risk="0")
    report["verify_ms"] = ms(t)
    if sample:
        sample("verify")
    return report, claims, projected, cert


def certified_cover(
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
    sample=None,
):
    if len(modules) != 1:
        raise Unknown("certified mode requires one linked module")
    budget = probability(delta)
    if provided is not None and emit is not None:
        raise Unknown("choose replay or export")
    t = perf_counter_ns()
    original = []

    def snapshot(trace, remaining, extra, conditional, flow, graph):
        original.extend((trace, remaining, extra, conditional, flow))

    base = modular_cover(
        modules,
        delta=budget,
        mode="exact",
        batch="exact",
        term_budget=term_budget,
        use_residues=use_residues,
        scan=scan,
        discovery=discovery,
        observer=snapshot,
    )
    baseline_ms = ms(t)
    trace, remaining, extra, conditional, flow = original
    if sample:
        sample("baseline")
    t0 = perf_counter_ns()
    m = Model(modules[0], flow, world)
    model_ms = ms(t0)
    if sample:
        sample("model")
    r, claims, projected, cert = solve(m, arm, budget, provided, sample)
    added = {i: route for i, route in claims.items() if i in remaining and i not in extra}
    cond = {i: v for i, v in conditional.items() if i not in added}
    r.update(
        baseline_ms=baseline_ms,
        model_ms=model_ms,
        model=dict(m.stats),
        baseline=base["certified"],
        world=world,
        linked_digest=m.digest,
        added=len(added),
        new_routes=dict(Counter(added.values())),
        conditional_closed=len(conditional) - len(cond),
        projected_sites=len(projected),
    )
    new_random = len(projected.intersection(added))
    total = ms(t)
    if observer:
        observer(m, trace, remaining, extra, conditional, claims, added, cert)
    if explain:
        r["assumptions"] = [
            {
                "function": name,
                "arg_nonzero": j,
                "type": ty,
                "closure": m.status[p],
                "entry_proved": r["accepted"] and p in cert["parameters"],
            }
            for p, (name, j, ty) in enumerate(m.labels)
        ]
        r["site_evidence"] = {str(i): route for i, route in claims.items()}
    if emit is not None and r["accepted"]:
        # Avoid clobbering input files. A replay does not trust this file.
        with Path(emit).open("x", encoding="utf8") as out:
            json.dump(cert, out, ensure_ascii=True, indent=2)
    routes = Counter(base["variable_routes"])
    routes.update("cert-" + v for v in added.values())
    base.update(
        context_mode="certified",
        mode=arm,
        certificates=r,
        delta=str(budget),
        certificate_error_upper=r["risk"],
        certified=base["certified"] + len(added),
        uncertified=base["uncertified"] - len(added),
        direct_only_extra=len(cond),
        direct_only_routes=dict(Counter(cond.values())),
        variable_routes=dict(routes),
        random_certified=new_random,
        random_attempted=len(projected),
        rho=new_random / base["sites"] if base["sites"] else None,
        rho_variable=new_random / base["variable_sites"] if base["variable_sites"] else None,
        total_ms=total,
    )
    if not r["accepted"]:
        base["reason"] = r["reason"] + ". Showing only the fixed exact baseline"
    if world == "executable":
        base["scope"] = (
            "linked LLVM executable assuming only main enters externally, with no hidden calls or replacement definitions"
        )
    return base
