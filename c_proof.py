"""Transfer nonzero guards through lifted polynomial identities. No test of sampled C inputs."""

import secrets
from fractions import Fraction

from c_ir import MASK, MAX, MIN, signed

POLY = {"+", "-", "*"}


def facts(g, path):
    """Necessary nonzero words for paths with this truth-value prefix."""
    seen, nonzero = set(), set()
    todo = list(path)
    while todo:
        i, truth = todo.pop()
        if (i, truth) in seen:
            continue
        seen.add((i, truth))
        op, args = g.nodes[i]
        if truth:
            nonzero.add(i)
        if op == "!":
            todo.append((args[0], not truth))
        elif (truth and op in ("&&", "*", "&")) or (not truth and op == "||"):
            todo.extend((x, truth) for x in args)
        elif (truth and op in ("!=", "s<", "s>", "u<", "u>")) or (
            not truth and op in ("==", "s<=", "s>=", "u<=", "u>=")
        ):
            a, b = args
            if a == g.zero or b == g.zero:
                todo.append((a if b == g.zero else b, True))
            else:
                # The subtraction is in the proof domain, modulo 2^32.
                todo.append((g.node("-", a, b), True))
                todo.append((g.node("-", b, a), True))
    return nonzero


def no_overflow(g, c):
    a, b = g.literal(c.a), g.literal(c.b)
    if c.op in ("/", "%"):
        return (a is not None and signed(a) != MIN) or (b is not None and signed(b) != -1)
    if a is None or b is None:
        return False
    x, y = signed(a), signed(b)
    return MIN <= {"+": x + y, "-": x - y, "*": x * y}[c.op] <= MAX


def known_bits(g):
    """Sound but incomplete nonzero tests on the least significant bit."""
    low = []
    nz = set()
    for i, (op, args) in enumerate(g.nodes):
        bit = None
        if op == "num":
            bit = args[0] & 1
            if args[0]:
                nz.add(i)
        elif op == "~" and low[args[0]] is not None:
            bit = 1 - low[args[0]]
        elif op in ("+", "-", "*", "&", "|", "^"):
            x, y = [low[k] for k in args]
            if op in ("*", "&"):
                if 0 in (x, y):
                    bit = 0
                elif x == y == 1:
                    bit = 1
            elif op == "|":
                if 1 in (x, y):
                    bit = 1
                elif x == y == 0:
                    bit = 0
                if any(k in nz for k in args):
                    nz.add(i)
            elif x is not None and y is not None:
                bit = x ^ y
        elif op == "?" and args[1] in nz and args[2] in nz:
            nz.add(i)
        low.append(bit)
        if bit == 1:
            nz.add(i)
    return nz


def arith(op, x, y):
    return x + y if op == "+" else x - y if op == "-" else x * y


def lifted(g, roots):
    """P_i(0), P_i(1), degree bound on the lift over Z. Other word nodes become atoms."""
    live = set()
    todo = list(roots)
    while todo:
        i = todo.pop()
        if i in live:
            continue
        live.add(i)
        op, args = g.nodes[i]
        if op in POLY:
            todo.extend(args)
    data = {}
    for i in sorted(live):
        op, args = g.nodes[i]
        if op == "num":
            data[i] = (args[0], args[0], 0)
        elif op in POLY:
            a, b = [data[k] for k in args]
            deg = a[2] + b[2] if op == "*" else max(a[2], b[2])
            u, v = arith(op, a[0], b[0]), arith(op, a[1], b[1])
            if deg > 100000 or max(u.bit_length(), v.bit_length()) > 8192:
                raise OverflowError
            data[i] = (u, v, deg)
        else:
            data[i] = (0, 1, 1)
    return data


def prepare(g, jobs, equalities=()):
    """Precommit the entire candidate family before any randomness is used."""
    roots = {g.zero}
    for _, d, h in equalities:
        roots.update((d, h))
    for d, context in jobs.values():
        roots.add(d)
        roots.update(context)
    data = lifted(g, roots)
    plans = {}
    pool = {}
    for k, d, h in equalities:
        deg = max(data[d][2], data[h][2])
        if deg and data[d][:2] == data[h][:2]:
            key = (d, h, 1, 0)
            plans[k] = [key]
            pool[key] = deg
    for k, (d, context) in jobs.items():
        x0, x1, dx = data[d]
        if not dx:
            continue
        # A zero right-hand side encodes the constant certificate d == P_d(0).
        for h in (g.zero, *context):
            y0, y1, dy = data[h]
            for sign in (1,) if h == g.zero else (1, -1):
                offset = x0 - sign * y0
                if h == g.zero:
                    if not (offset & MASK):
                        continue
                elif offset & MASK:
                    continue
                if x1 - sign * y1 != offset:
                    continue
                key = (d, h, sign, offset)
                plans.setdefault(k, []).append(key)
                pool[key] = max(dx, dy)
                if len(pool) > 50000:
                    raise OverflowError
    return plans, pool, data


def expand(g, data, plans, limit, *, extract=None):
    """Same certificates as the randomized pass, checked as sparse word polynomials."""
    forms = {}
    work = 0

    def add(d, key, v):
        x = (d.get(key, 0) + v) & MASK
        if x:
            d[key] = x
        else:
            d.pop(key, None)

    for i, (_, _, degree) in data.items():
        op, args = g.nodes[i]
        if op == "num":
            out = {(): args[0]} if args[0] else {}
        elif op not in POLY:
            out = {(i,): 1}
        else:
            a, b = [forms[v] for v in args]
            cost = len(a) * len(b) if op == "*" else len(a) + len(b)
            if work + cost > limit or degree > 256:
                return None, work
            work += cost
            if op == "*":
                out = {}
                for x, v in a.items():
                    for y, w in b.items():
                        add(out, tuple(sorted(x + y)), v * w)
            else:
                out = a.copy()
                for key, v in b.items():
                    add(out, key, v if op == "+" else -v)
        forms[i] = out
    if extract is not None:
        return forms[extract], work
    passed = {}
    for k, keys in plans.items():
        for d, h, sign, offset in keys:
            cost = len(forms[d]) + len(forms[h])
            if work + cost > limit:
                return None, work
            work += cost
            diff = forms[d].copy()
            add(diff, (), -offset)
            for key, v in forms[h].items():
                add(diff, key, -sign * v)
            if not diff:
                passed[k] = (
                    "sparse-invariant"
                    if g.checks[k].kind == "invariant"
                    else ("sparse-constant" if h == g.zero else "sparse-guard")
                )
                break
    return passed, work


def screen(g, delta, deterministic, term_budget, *, attempted=None, skip=()):
    """Exact word facts first, randomized equality transfer next, all other VCs to SMT."""
    solved = {}
    jobs = {}
    equalities = []
    nz = known_bits(g)
    for k, c in enumerate(g.checks):
        if k in skip:
            continue
        if c.kind == "overflow" and no_overflow(g, c):
            solved[k] = "constant-range"
        if c.kind == "invariant":
            if c.a == c.b:
                solved[k] = "reflexive"
            else:
                equalities.append((k, c.a, c.b))
        if c.kind != "zero":
            continue
        if c.b in nz:
            solved[k] = "bits"
            continue
        context = facts(g, c.path)
        if c.b in context:
            solved[k] = "guard"
        elif g.literal(c.b) is None:
            jobs[k] = (c.b, sorted(context, reverse=True)[:32])
    stats = {"candidates": 0}
    if not jobs and not equalities:
        return solved, stats
    try:
        plans, pool, data = prepare(g, jobs, equalities)
        if not pool:
            return solved, stats
        cap = term_budget if deterministic else min(term_budget, 2 * len(data))
        passed, work = expand(g, data, plans, cap)
        stats.update(
            planned=len(pool),
            sparse_limit=cap,
            sparse_work=work,
            sparse_complete=passed is not None,
        )
        if passed is not None:
            solved.update(passed)
            return solved, stats
        if deterministic:
            return solved, stats
        degree = sum(pool.values())
        bits = (
            (degree * delta.denominator + delta.numerator - 1) // delta.numerator - 1
        ).bit_length()
        if bits > 4096:
            raise OverflowError
        if attempted is not None:
            attempted.update(plans)
        stats.update(
            candidates=len(pool),
            degree_sum=degree,
            bits_per_coordinate=bits,
            joint_bound=str(Fraction(degree, 1 << bits)),
        )
        # Use exact integers. Applying Schwartz-Zippel in the wrapping word ring is unsound.
        values = {}
        for i in data:
            op, args = g.nodes[i]
            if op == "num":
                value = args[0]
            elif op in POLY:
                value = arith(op, values[args[0]], values[args[1]])
            else:
                value = secrets.randbits(bits)
            if value.bit_length() > 65536:
                raise OverflowError
            values[i] = value
        for k, keys in plans.items():
            for d, h, sign, offset in keys:
                if values[d] - sign * values[h] == offset:
                    solved[k] = (
                        "pit-invariant"
                        if g.checks[k].kind == "invariant"
                        else ("pit-constant" if h == g.zero else "pit-guard")
                    )
                    break
    except (OverflowError, OSError):
        stats = {
            "candidates": 0,
            "fallback": "identity resource limit or random source unavailable",
        }
    return solved, stats
