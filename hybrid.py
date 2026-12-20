"""One precommitted routing plan, simultaneous bounds and an exact ablation."""
from collections import Counter
from fractions import Fraction
import secrets

from engine import Evaluator, bounded, exact, recover
from frontend import Unknown
from polynomial import arithmetic_slice, coefficients


def probability(value):
    """Read a decimal/scientific/fractional error budget without rounding."""
    raw = str(value)
    if len(raw) > 4096:
        raise Unknown("excessive delta length")
    if "e" in raw.lower() and abs(int(raw.lower().split("e")[-1])) > 4096:
        raise Unknown("excessive delta exponent")
    try:
        q = Fraction(raw)
    except (ValueError, ZeroDivisionError) as e:
        raise Unknown("delta must be a positive rational below 1") from e
    if not 0 < q < 1:
        raise Unknown("delta must be a positive rational below 1")
    return q


def allocation(p, goals, delta):
    # A shared point need not give independent events. Bound their union.
    d = [p.nodes[a.root].degree + p.nodes[a.root].flags.bit_count() for a in goals]
    units = sum(d)
    q = max(1, units) * delta.denominator
    limit = (q + delta.numerator - 1) // delta.numerator
    width = max(1, (limit - 1).bit_length())
    if width > 4096:
        raise Unknown("probability budget needs more than 4096 bits per coordinate")
    return width, d, Fraction(units, 1 << width)


def partition(p):
    """Route by the transitive product overlap of each VC, before random draws."""
    risk = bytearray(len(p.nodes))
    for i, n in enumerate(p.nodes):
        if n.op not in ("num", "in"):
            width = (p.nodes[n.a].flags & p.nodes[n.b].flags).bit_count() if n.op == "*" else 0
            risk[i] = min(255, max(risk[n.a], risk[n.b], width))
    return ["smt" if a.kind != "equality" else
            "sparse" if risk[a.root] >= 6 else "identity" for a in p.obligations]


def straight_line(p, live, data, limit):
    """Flag-free shared circuit, in one topological pass."""
    if len(live) > limit:
        raise Unknown("arithmetic slice exceeds the state limit")
    values = [0] * len(p.nodes)
    for i in live:
        n = p.nodes[i]
        if n.op == "num":
            x = n.a
        elif n.op == "in":
            x = data[n.a]
        elif n.op == "+":
            x = values[n.a] + values[n.b]
        elif n.op == "-":
            x = values[n.a] - values[n.b]
        elif n.op == "*":
            x = values[n.a] * values[n.b]
        else:
            raise Unknown("non-arithmetic node in straight-line slice")
        values[i] = bounded(x)
    return values


def verify_vcs(p, delta="1/18446744073709551616", *, deterministic=False,
               limit=500_000, timeout_ms=5000, explain=False):
    """No sampling, no reseeding. Fail closed on unsupported or exhausted work."""
    mode = "deterministic" if deterministic else "hybrid"
    paths = partition(p)
    groups = {k: [a for a, r in zip(p.obligations, paths) if r == k]
              for k in ("identity", "sparse", "smt")}
    report = {"mode": mode, "plan": {k: len(g) for k, g in groups.items()},
              "obligations": len(paths), "refined": 0}
    pending = groups["smt"][:]
    status, bounds = {}, {}
    accepted = 0
    total = Fraction(0)

    def finish(verdict, **info):
        report["verdict"] = verdict
        for key in ("reason", "line", "assertion", "witness", "vc_witness", "failed_id"):
            if key in info:
                report[key] = info[key]
        if "failed_id" in info:
            failed = p.obligations[info["failed_id"]-1]
            status[id(failed)] = "FAIL" if verdict == "FAIL" else "INVALID_VC"
        if verdict in ("PROBABLY_VALID", "VALID"):
            report["error_upper"] = str(total if accepted else 0)
            report["discharged"] = dict(Counter(status.values()))
            if len(status) != len(paths):
                raise AssertionError("some obligations are unresolved")
        if explain:
            report["conditions"] = [
                {"id": i+1, "line": a.line, "label": a.label, "route": paths[i],
                 "status": status.get(id(a), "UNRESOLVED"),
                 **({"allocated_upper": bounds[id(a)]} if id(a) in bounds else {})}
                for i, a in enumerate(p.obligations)]
        return report

    try:
        if not paths or limit < 1 or timeout_ms < 1:
            raise Unknown("expected verification conditions and positive budgets")
        rnd = [] if deterministic else groups["identity"]
        if not deterministic:
            target = probability(delta)
            report["requested_delta"] = str(target)
        if rnd:
            width, degrees, total = allocation(p, rnd, target)
            report["random"] = {"bits_per_coordinate": width, "degree_sum": sum(degrees),
                                "simultaneous_upper": str(total), "source": "system"}
            if explain:
                bounds = {id(a): str(Fraction(d, 1 << width)) for a, d in zip(rnd, degrees)}
            data = [secrets.randbits(width) for _ in p.inputs]
            guarded = any(p.nodes[a.root].flags for a in rnd)
            weights = [secrets.randbits(width) for _ in range(len(p.flags)+len(p.predicates))] if guarded else []
            ev = Evaluator(p, data, weights, limit)
            if not guarded:
                live = arithmetic_slice(p, rnd)
                values = straight_line(p, live, data, limit)
                report["random"]["states"] = len(live)
            for a in rnd:
                value = ev.evaluate(a.root) if guarded else values[a.root]
                if value == 0:
                    accepted += 1
                    status[id(a)] = "PROBABLY_VALID"
                elif p.nodes[a.root].flags >> len(p.flags):
                    pending.append(a)
                else:
                    return finish(**recover(ev, a.root))
            if guarded:
                report["random"]["states"] = len(ev.memo)
            report["refined"] = len(pending) - len(groups["smt"])

        # The deterministic control replaces only the identity computation.
        for key in (("sparse", "identity") if deterministic else ("sparse",)):
            goals = groups[key]
            if not goals:
                continue
            stats, residual = coefficients(p, goals, limit, arithmetic_slice(p, goals))
            if "verdict" in stats:
                return finish(**stats)
            report[key + "_exact"] = {"work": stats["term_work"], "peak_terms": stats["max_terms"]}
            left = {id(a) for a in residual}
            for a in goals:
                if id(a) not in left:
                    status[id(a)] = "VALID_SPARSE"
            pending.extend(residual)
            report["refined"] += len(residual)
        report["smt_conditions"] = len(pending)
        if pending:
            out = exact(p, timeout_ms, pending)
            report["smt_nodes"] = out["smt_nodes"]
            report["solver_ms"] = out["solver_ms"]
            if out["verdict"] != "VALID":
                return finish(**out)
            for a in pending:
                status[id(a)] = "VALID_SMT"
        return finish("PROBABLY_VALID" if accepted else "VALID")
    except (Unknown, ValueError, OverflowError, MemoryError, RecursionError) as exc:
        return finish("UNKNOWN", reason=str(exc) or type(exc).__name__)
