"""Soundness budgets for a fixed program. Keep verification and proximity as separate claims."""

from fractions import Fraction
from itertools import product
from secrets import randbelow

from hybrid import probability
from semantics410 import Graph, require, volume
from supports410 import axes, design, partition

LIMIT = 4096
GRID = 1 << 48


def sample_count(h, risk, limit):
    """Smallest n satisfying (1-1/h)^n <= risk, or None above the cap."""
    if h == 1:
        return 1
    # Bernoulli's inequality rules out very large h before exponentiation.
    if limit < h * (1 - risk):
        return None

    def sufficient(n):
        return (h - 1) ** n * risk.denominator <= h**n * risk.numerator

    if not sufficient(limit):
        return None
    lo, hi = 0, limit
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if sufficient(mid):
            hi = mid
        else:
            lo = mid
    return hi


def small_tail(n, k, p, alpha):
    """Conservative binomial lower tail. Round p DOWN, compare using integers."""
    require(0 <= k <= n <= LIMIT and 0 <= p <= 1, "invalid binomial tail")
    a = int(p * GRID)
    if k == n or a == 0:
        return False
    if a == GRID:
        return True
    bound = (alpha.numerator << (48 * n)) // alpha.denominator
    term = (GRID - a) ** n
    total = term
    for j in range(k):
        if total > bound:
            return False
        term = term * (n - j) * a // ((j + 1) * (GRID - a))
        total += term
    return total <= bound


def distance(b, w, beta, eps, risk, n=0, k=0, witness_floor=0):
    """b <= q <= b+w and q/beta <= d <= q. Samples only describe the unresolved part."""
    lo = max(b / beta, witness_floor)
    hi = b + w
    if hi < eps:
        return "EPSILON_CLOSE", "exact_upper"
    if lo >= eps:
        return "EPSILON_FAR", "exact_lower"
    if n and w:
        close = (eps - b) / w
        far = (beta * eps - b) / w
        if 0 < close <= 1 and small_tail(n, k, close, risk / 2):
            return "EPSILON_CLOSE", "binomial_lower_tail"
        if 0 <= far < 1 and small_tail(n, n - k, 1 - far, risk / 2):
            return "EPSILON_FAR", "binomial_upper_tail"
    return "UNKNOWN", "insufficient_separation"


def draw(box):
    return tuple(a + randbelow(b - a + 1) for a, b in box)


def mixed_draw(cells, total):
    ticket = randbelow(total)
    for cell in cells:
        count = volume(cell.box)
        if ticket < count:
            return draw(cell.box)
        ticket -= count
    raise AssertionError("inconsistent residual mass")


def plan(cells, engine, risk, remaining):
    actions = []
    for cell in cells:
        n = sample_count(cell.h, risk, remaining)
        if engine == "exact" or (engine == "auto" and (n is None or cell.cost <= n)):
            actions.append(("cover", cell.cost))
        else:
            actions.append(("iid", n))
    return actions


def changed_inputs(g, record):
    """A repair of the function must hit this set of original calls."""
    calls = record["calls"]
    if g.prop == "monotone":
        x = calls[0]["args"][0]
        y = calls[0]["output"]
        for pivot in calls[1:]:
            a = pivot["args"][0]
            b = pivot["output"]
            if (x - a) * (y - b) < 0:
                return {(x,), (a,)}
        raise AssertionError("missing inversion")
    # Includes the endogenous second input of the idempotence test.
    return {tuple(call["args"]) for call in calls}


def verify(
    source,
    prop="assertion",
    metric="auto",
    size=None,
    engine="auto",
    task="both",
    epsilon="1/100",
    delta="1e-6",
    budget=512,
    boxes=32,
    replay=None,
):
    require(
        engine in ("auto", "exact", "random", "blackbox")
        and task in ("both", "universal", "distance"),
        "unknown strategy",
    )
    require(
        type(budget) is int and 1 <= budget <= LIMIT and type(boxes) is int and 1 <= boxes <= 128,
        "invalid probe or partition limit",
    )
    require(max(len(str(delta)), len(str(epsilon))) <= 256, "precision limit")
    eps, risk = probability(epsilon), probability(delta)
    require(max(x.denominator.bit_length() for x in (eps, risk)) < 4096, "precision limit")
    urisk = drisk = risk / 2 if task == "both" else risk
    g = Graph(source).build(prop, metric, size, shifts=engine != "blackbox")
    cells = partition(g, boxes, engine == "blackbox")
    population = volume(g.box)
    report = {
        "property": prop,
        "metric": g.metric,
        "size": size if prop == "bounds" else None,
        "probe_count": population,
        "input_count": g.input_count,
        "beta": g.beta,
        "nodes": len(g.nodes),
        "shifted_axes": {g.labels[j]: [g.names[i], g.names[j]] for j, i in g.shifts.items()},
        "verdict": "UNKNOWN",
        "proximity": "UNKNOWN",
    }
    if replay is not None:
        require(
            isinstance(replay, dict)
            and replay.get("verdict") == "FAIL"
            and all(replay.get(key) == report[key] for key in ("property", "metric", "size")),
            "incompatible report",
        )
        w = replay["witness"]
        point = tuple(w["probe"][name] for name in g.names)
        checked = g.evaluate(point, True)
        require(checked["violated"] and checked == w, "failure did not replay")
        report.update(verdict="FAIL", witness=checked, proof="replayed_on_current_program")
        return report
    report.update(
        engine=engine,
        task=task,
        epsilon=str(eps),
        delta=str(risk),
        budget=budget,
        delta_universal=str(urisk) if task != "distance" else "0",
        delta_distance=str(drisk) if task != "universal" else "0",
    )
    residual = []
    bad_mass = 0
    bad_point = None
    details = []
    for box, t in cells:
        count = volume(box)
        row = {"box": dict(zip(g.labels, box, strict=True)), "volume": count}
        if t.lo:
            bad_mass += count
            bad_point = tuple(a for a, _ in box)
            row["classification"] = "violating"
        elif not t.hi:
            row["classification"] = "safe"
        else:
            cell = design(box, t.yes)
            row.update(
                classification="residual",
                supports=[[g.labels[i] for i in axes(s)] for s in cell.supports],
                h=cell.h,
                cover_cost=cell.cost,
            )
            residual.append(cell)
        details.append(row)
    unresolved = sum(volume(cell.box) for cell in residual)
    b, w = Fraction(bad_mass, population), Fraction(unresolved, population)
    report.update(partition=details, b=str(b), w=str(w))
    witness = None
    used_inputs = set()
    disjoint = []
    hit_cells = set()
    used = 0

    def probe(point):
        nonlocal used, witness
        used += 1
        original = g.decode(point)
        violation = g.evaluate(original)
        if violation:
            if witness is None or (g.metric == "hamming" and len(disjoint) < 64):
                record = g.evaluate(original, True)
                if witness is None:
                    witness = record
                if g.metric == "hamming":
                    changed = changed_inputs(g, record)
                    if used_inputs.isdisjoint(changed):
                        disjoint.append(record["probe"])
                        used_inputs.update(changed)
            for j, cell in enumerate(residual):
                if j not in hit_cells and all(
                    a <= x <= z for x, (a, z) in zip(point, cell.box, strict=True)
                ):
                    hit_cells.add(j)
                    break
        return int(violation)

    if bad_point is not None:
        require(probe(bad_point), "static violation failed replay")
    actions = plan(residual, engine, urisk, budget)
    affordable = all(n is not None for _, n in actions) and sum(n for _, n in actions) <= budget
    proving = task != "distance" and not witness and affordable
    random_plan = any(kind == "iid" for kind, _ in actions)
    report["universal_plan"] = [{"method": kind, "probes": n} for kind, n in actions]
    report["universal_fits_budget"] = affordable
    census = engine == "exact" and task != "universal" and 0 < unresolved <= budget - used
    # With one unresolved cell, uniform iid draws serve both tests, at fixed sample size.
    share = bool(proving and task == "both" and len(residual) == 1 and random_plan)
    if census:
        tally = sum(
            probe(point)
            for cell in residual
            for point in product(*(range(a, z + 1) for a, z in cell.box))
        )
        report["census_q"] = str(Fraction(tally + bad_mass, population))
    elif proving and not share:
        for cell, (kind, n) in zip(residual, actions, strict=True):
            points = cell.rows() if kind == "cover" else (draw(cell.box) for _ in range(n))
            if any(probe(point) for point in points):
                break
    elif task == "universal" and not witness and not affordable and engine != "exact":
        # Incomplete verification may still expose a real violation.
        for j in range(budget):
            if probe(draw(residual[j % len(residual)].box)):
                break

    k = n = 0
    if task != "universal" and engine != "exact" and unresolved:
        # Never derive a frequency from directed probes. The count is frozen before
        # this stream. If share=True always run the full universal plan too.
        want = distance(b, w, g.beta, eps, drisk)[0] == "UNKNOWN"
        if share:
            n = budget if want else actions[0][1]
        elif want and not (proving and not witness):
            n = budget - used
        if n:
            k = sum(probe(mixed_draw(residual, unresolved)) for _ in range(n))
    require(used <= budget, "probe accounting failure")
    report.update(queries=used, conditional_iid=n, conditional_failures=k, shared_stream=share)
    if witness:
        report.update(verdict="FAIL", witness=witness, proof="exact_counterexample")
    elif census:
        report.update(verdict="VALID", proof="residual_census")
    elif not residual:
        report.update(verdict="VALID", proof="intervals")
    elif proving:
        if random_plan:
            report.update(verdict="PROBABLY_VALID", proof="stratified_hit_bound")
        else:
            report.update(verdict="VALID", proof="complete_support_cover")
    else:
        report["proof"] = "no_universal_decision"

    # Deterministic evidence for the distance is meaningful even if a witness exists.
    if task != "universal":
        # Each distinct hit cell contains an entire violating cylinder. Do not
        # add two cylinders within a cell, since their intersection may be large.
        lower = b + sum(
            Fraction(volume(residual[j].box), population * residual[j].h) for j in hit_cells
        )
        upper = b + w
        if census:
            lower = upper = Fraction(report["census_q"])
        if report["verdict"] == "VALID":
            lower = upper = Fraction(0)
        floor = max(lower / g.beta, Fraction(len(disjoint), g.input_count))
        report.update(
            deterministic_distance_bounds=[str(floor), str(upper)],
            hit_residual_cells=sorted(hit_cells),
        )
        if disjoint:
            report["disjoint_witness_probes"] = disjoint
        status, basis = (
            distance(lower, 0, g.beta, eps, drisk, witness_floor=floor)
            if census
            else distance(b, w, g.beta, eps, drisk, n, k, floor)
        )
        if report["verdict"] == "VALID":
            status, basis = "EPSILON_CLOSE", "exact_universal"
        if report["verdict"] == "PROBABLY_VALID" and status == "UNKNOWN":
            status, basis = "EPSILON_CLOSE", "inherited_universal_event"
        report.update(proximity=status, distance_proof=basis)
    return report
