"""Exact, randomized and sampled assertion verification for the supported fragment."""
import math
import random
import secrets
import time
from fractions import Fraction
from frontend import Program, Unknown

MAX_BITS = 300_000


def bounded(n):
    if n.bit_length() > MAX_BITS:
        raise Unknown("integer bit budget exceeded")
    return n


def calculate(op, x, y, w=0):
    if op == "+":
        return x + y
    if op == "-":
        return x - y
    if op == "*":
        return x * y
    if op == "mix":
        return y + w * (x - y)
    raise Unknown("invalid arithmetic operator")


class Evaluator:
    """Weighted sum on Boolean assignments, restricted to the queried DAG slices."""

    def __init__(self, p, data, weights, limit=500_000):
        self.p, self.data, self.weights, self.limit = p, data, weights, limit
        self.memo = {}
        self.overlap_splits = 0

    def key(self, index, yes, no):
        mask = self.p.nodes[index].flags
        return index, yes & mask, no & mask

    def evaluate(self, root, yes=0, no=0):
        key = self.key(root, yes, no)
        # Iterative postorder so generated programs can be deep.
        stack = [(key, None)]
        memo = self.memo
        while stack:
            k, action = stack.pop()
            if k in memo:
                continue
            if len(memo) + len(stack) >= self.limit:
                raise Unknown("conditioned circuit state budget exceeded")
            if action:
                op, l, r, w = action
                memo[k] = (memo[l] if op == "copy" else
                           bounded(calculate(op, memo[l], memo[r], w)))
                continue
            idx, t, f = k
            n = self.p.nodes[idx]
            if n.op == "in":
                memo[k] = self.data[n.a]
                continue
            if n.op == "num":
                memo[k] = bounded(n.a)
                continue
            known = t | f
            if n.op == "if" and n.bit & known:
                child = self.key(n.a if t & n.bit else n.b, t, f)
                stack.extend([(k, ("copy", child, None, None)), (child, None)])
                continue

            if n.op == "if":
                bit = n.bit
                l, r = self.key(n.a, t | bit, f), self.key(n.b, t, f | bit)
                op, w = "mix", self.weights[bit.bit_length() - 1]
            else:
                overlap = 0
                if n.op == "*":
                    overlap = self.p.nodes[n.a].flags & self.p.nodes[n.b].flags & ~known
                if overlap:
                    # E[XY] = E[X]E[Y] only on disjoint remaining flag sets.
                    # Condition a shared flag first, using the SAME value on both sides.
                    self.overlap_splits += 1
                    bit = overlap & -overlap
                    l, r = self.key(idx, t | bit, f), self.key(idx, t, f | bit)
                    op, w = "mix", self.weights[bit.bit_length() - 1]
                else:
                    l, r = self.key(n.a, t, f), self.key(n.b, t, f)
                    op, w = n.op, 0
            stack.extend([(k, (op, l, r, w)), (r, None), (l, None)])
        return memo[key]


def concrete_values(p, data, yes):
    """Independent forward evaluation with ordinary Boolean choices, no random weights."""
    values = []
    flags = [bool(yes & (1 << i)) for i in range(len(p.flags))]
    for n in p.nodes:
        if n.op == "num":
            v = n.a
        elif n.op == "in":
            v = data[n.a]
        elif n.op == "if":
            v = values[n.a if p.guard_value(n.bit, flags, values) else n.b]
        else:
            v = calculate(n.op, values[n.a], values[n.b])
        values.append(bounded(v))
    return values


def replay(p, data, yes):
    values = concrete_values(p, data, yes)
    return next((a for a in p.obligations if values[a.root] != 0), None)


def report_witness(p, data, yes):
    hit = replay(p, data, yes)
    if hit is None:
        raise Unknown("concrete replay did not confirm the counterexample")
    if any(abs(x).bit_length() > 10_000 for x in data):
        raise Unknown("witness too large for JSON")
    witness = {"entry": p.entry, "defaults": {"int": 0, "bool": False},
               "integers": {k: v for k, v in zip(p.inputs, data) if v},
               "true_flags": [k for j, k in enumerate(p.flags) if yes & (1 << j)]}
    location = {"line": hit.line, "assertion": hit.label,
                "failed_id": next(i+1 for i, a in enumerate(p.obligations) if a is hit)}
    if p.induction:
        return {**location, "verdict": "UNKNOWN", "vc_witness": witness,
                "reason": "failed induction obligation; reachability is not established"}
    return {**location, "verdict": "FAIL", "witness": witness}


def replay_file(p, witness):
    if witness["entry"] != p.entry:
        raise Unknown("witness refers to a different function")
    ints = witness["integers"]
    true = set(witness["true_flags"])
    if (set(ints) - set(p.inputs) or true - set(p.flags)
            or any(type(x) is not int for x in ints.values())):
        raise Unknown("unknown parameter or malformed witness")
    data = [ints.get(k, 0) for k in p.inputs]
    yes = sum(1 << j for j, k in enumerate(p.flags) if k in true)
    return report_witness(p, data, yes)


def recover(ev, root):
    """A nonzero affine combination has at least one nonzero endpoint."""
    p, yes, no = ev.p, 0, 0
    rest = p.nodes[root].flags
    for guess in (0, rest):
        if replay(p, ev.data, guess):
            yes = guess
            break
    else:
        while rest:
            bit = rest & -rest
            rest ^= bit
            if ev.evaluate(root, yes, no | bit) != 0:
                no |= bit
            else:
                yes |= bit
    # Keep a small replay case where possible. Never report without confirming it.
    data = ev.data[:]
    if replay(p, [0] * len(data), yes):
        data = [0] * len(data)
    else:
        for i in range(min(24, len(data))):
            old = data[i]
            for value in (0, 1, -1):
                data[i] = value
                if replay(p, data, yes):
                    break
            else:
                data[i] = old
    return report_witness(p, data, yes)


def sample_plan(n, eps, delta):
    """Conservative hypergeometric budget, computed without floating-point rounding."""
    if not 0 < eps <= 1 or not 0 < delta < 1:
        raise Unknown("require 0 < epsilon <= 1 and 0 < delta < 1")
    bad = math.ceil(n * eps)
    # Upper-round the probability at each step with enough fixed-point precision.
    scale = (1 << 64) * (n + 1) * delta.denominator
    bound = scale
    for i in range(n):
        denom = n - i
        bound = (bound * max(0, denom - bad) + denom - 1) // denom
        if 2 * bound * delta.denominator <= scale * delta.numerator:
            return i + 1, Fraction(bound, scale)
    return n, Fraction(0)


def probabilistic(p, bits=64, eps=None, delta="0.01", seed=None, limit=500_000,
                  timeout_ms=5000):
    if not 1 <= bits <= 4096:
        raise Unknown("bits must be between 1 and 4096")
    rng = secrets.SystemRandom() if seed is None else random.Random(seed)
    n = len(p.obligations)
    miss = Fraction(0)
    indices = range(n)
    if eps is not None:
        eps, delta = Fraction(str(eps)), Fraction(str(delta))
        count, miss = sample_plan(n, eps, delta)
        indices = sorted(rng.sample(range(n), count))
        while Fraction(1, 1 << bits) > delta / 2:
            bits += 1
            if bits > 4096:
                raise Unknown("delta too small for the bit budget")
    degree = max(p.nodes[a.root].degree + p.nodes[a.root].flags.bit_count()
                 for a in p.obligations)
    width = bits + (max(1, degree) - 1).bit_length()
    ev = Evaluator(p, [rng.getrandbits(width) for _ in p.inputs],
                   [rng.getrandbits(width) for _ in range(len(p.flags) + len(p.predicates))], limit)
    checked, failure = 0, None
    pending = []
    for idx in indices:
        a = p.obligations[idx]
        checked += 1
        if ev.evaluate(a.root) != 0:
            if p.nodes[a.root].flags >> len(p.flags):
                # A counterexample on an abstract guard may be infeasible.
                pending.append(a)
                continue
            failure = recover(ev, a.root)
            break
    result = {"mode": "sample" if eps is not None else "all",
              "checked": checked, "degree_bound": degree, "random_bits_per_value": width,
              "states": len(ev.memo), "overlap_splits": ev.overlap_splits,
              "randomness": "system" if seed is None else "fixed seed (experiment only)"}
    if failure:
        return {**result, **failure}
    if pending:
        outcome = exact(p, timeout_ms, pending)
        result.update(refined=len(pending), solver_ms=outcome.get("solver_ms"),
                      smt_nodes=outcome["smt_nodes"])
        if outcome["verdict"] != "VALID" or len(pending) == n:
            return {**result, **outcome, "mode": "sample+smt" if eps is not None else "all+smt"}
    result["verdict"] = "PROBABLY_VALID" if eps is None else "SAMPLE_PASS"
    if seed is not None:
        result["verdict"] = "SEEDED_PASS"
        result["seed"] = seed
    else:
        result["algebraic_error_bound"] = f"2^-{bits}"
        if eps is not None:
            result.update({"epsilon": str(eps), "min_bad_assertions": math.ceil(n * eps),
                           "sampling_miss_upper": float(miss), "total_error_bound": str(delta)})
    return result


def dependency_slice(p, assertions):
    """Follow both data edges and exact control predicates for SMT refinement."""
    todo = [a.root for a in assertions]
    live = set()
    while todo:
        i = todo.pop()
        if i in live:
            continue
        live.add(i)
        n = p.nodes[i]
        if n.op in ("num", "in"):
            continue
        todo.extend((n.a, n.b))
        if n.op == "if" and n.bit.bit_length() > len(p.flags):
            _, x, y = p.predicates[n.bit.bit_length()-1-len(p.flags)]
            todo.extend((x, y))
    return sorted(live)


def exact(p, timeout_ms=5000, assertions=None, backend="z3"):
    """Deterministic SMT baseline and optional fallback, on the identical circuit."""
    try:
        if backend == "cvc5":
            import cvc5.pythonic as z3
        elif backend == "z3":
            import z3
        else:
            raise Unknown("unsupported SMT backend")
    except ImportError as exc:
        raise Unknown("install cvc5 or z3-solver to enable this backend") from exc
    if timeout_ms <= 0:
        raise Unknown("timeout_ms must be positive")
    goals = p.obligations if assertions is None else assertions
    live = dependency_slice(p, goals)
    flags, inputs, values = {}, {}, {}
    for idx in live:
        n = p.nodes[idx]
        if n.op == "in":
            inputs[n.a] = v = z3.Int(f"x{n.a}")
        elif n.op == "num":
            v = z3.IntVal(n.a)
        elif n.op == "if":
            k = n.bit.bit_length() - 1
            if k < len(p.flags) and k not in flags:
                flags[k] = z3.Bool(f"f{k}")
            v = z3.If(p.guard_value(n.bit, flags, values), values[n.a], values[n.b])
        else:
            v = calculate(n.op, values[n.a], values[n.b])
        values[idx] = v
    solver = z3.Solver()
    if backend == "cvc5":
        solver.set("tlimit-per", timeout_ms)
    else:
        solver.set(timeout=timeout_ms)
    violations = [values[a.root] != 0 for a in goals]
    solver.add(violations[0] if len(violations) == 1 else z3.Or(violations))
    start = time.perf_counter()
    decision = solver.check()
    stats = {"mode": "exact", "backend": backend, "smt_nodes": len(live),
             "solver_ms": round((time.perf_counter() - start)*1000, 3)}
    if decision == z3.unsat:
        return {**stats, "verdict": "VALID"}
    if decision == z3.unknown:
        return {**stats, "verdict": "UNKNOWN", "reason": str(solver.reason_unknown())}
    model = solver.model()
    data = [0] * len(p.inputs)
    for i, x in inputs.items():
        data[i] = model.eval(x, model_completion=True).as_long()
    yes = sum(1 << i for i, b in flags.items() if z3.is_true(model.eval(b, model_completion=True)))
    return {**stats, **report_witness(p, data, yes)}
