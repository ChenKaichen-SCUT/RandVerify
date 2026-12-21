"""Exact bases or independent integer projections of a frozen multi-output circuit."""

import math
import secrets
from copy import copy
from fractions import Fraction
from itertools import islice, product
from time import perf_counter

import numpy as np

from flow49 import I64, MAX_WORDS, Node, magnitude, require
from frontend import Unknown
from hybrid import probability


def independent(shape, bits):
    """Uniform over a power-of-two box. No caller-controlled seed."""
    require(1 <= bits <= 62, "coordinate width")
    raw = secrets.token_bytes(8 * math.prod(shape))
    return (np.frombuffer(raw, dtype=np.int64) & ((1 << bits) - 1)).reshape(shape)


def trials(degree, bits, limit):
    require(degree > 0 and 1 << bits > degree, "insufficient sampling width")
    q = Fraction(degree, 1 << bits)
    e = q
    r = 1
    while e > limit:
        require(r < 256, "probability budget needs too many trials")
        e *= q
        r += 1
    return r, e


def matrix_projection(g):
    """Right-multiply both constant matrix programs by one fresh variable per pair."""
    if g.inputs or not all(len(g.nodes[a].dims) == 2 for a, _ in g.pairs):
        return None
    if any(g.nodes[i].op not in ("weight", "@", "+", "-", "scale") for i in g.live()):
        return None
    h = copy(g)
    h.nodes = g.nodes.copy()
    h.memo = g.memo.copy()
    h.inputs = {}
    h.pairs = []
    done = {}

    def apply(i, x):
        if (i, x) in done:
            return done[i, x]
        n = h.nodes[i]
        if n.op == "@":
            y = apply(n.args[0], apply(n.args[1], x))
        elif n.op in ("+", "-"):
            y = h.op(n.op, apply(n.args[0], x), apply(n.args[1], x))
        elif n.op == "scale":
            y = h.op("scale", apply(n.args[0], x), data=n.data)
        else:
            y = h.op("@", i, x)
        done[i, x] = y
        return y

    for j, (left, right) in enumerate(g.pairs):
        if left == right:
            h.pairs.append((left, right))
            continue
        name = f"$column{j}"
        x = h.add(Node("input", (), name, (g.nodes[left].dims[-1], 1), 1, 1 << j, True, True, 0))
        h.inputs[name] = x
        h.compare([apply(left, x)], [apply(right, x)])
    return h


def envelope(g, live, base):
    sizes = {}
    peak = 0
    for i in live:
        n = g.nodes[i]
        args = [sizes[j] for j in n.args]
        if n.op == "input":
            m = base
        elif n.op == "weight":
            m = g.bounds[n.data]
        elif n.op in ("+", "-"):
            m = sum(args)
        elif n.op in ("*", "@", "mode"):
            m = args[0] * args[1]
            if n.op == "@":
                m *= g.nodes[n.args[0]].dims[-1]
            elif n.op == "mode":
                m *= g.nodes[n.args[1]].dims[1]
        elif n.op == "scale":
            m = args[0] * abs(n.data)
        else:
            m = args[0]
        require(m.bit_length() < 32768, "integer magnitude budget")
        sizes[i] = m
        peak = max(peak, m)
    return peak


def work(g, live):
    return sum(g.nodes[i].cost for i in live)


def basis(g):
    active = 0
    zero = 0
    for x, y in g.pairs:
        if x == y:
            continue
        a, b = g.nodes[x], g.nodes[y]
        if not (a.multi and b.multi):
            return None
        active |= a.groups | b.groups
        if not (a.homogeneous and b.homogeneous and a.groups == b.groups):
            zero |= a.groups | b.groups
    return {
        name: range(-int(bool(zero & g.nodes[j].groups)), math.prod(g.nodes[j].dims))
        for name, j in g.inputs.items()
        if active & g.nodes[j].groups
    }


def standard(g, domain, block, affine):
    if affine:
        # A jointly affine function is determined by zero and the union of
        # the coordinate bases. Avoid a Cartesian product across inputs.
        def units():
            yield (-1,) * len(domain)
            for k, name in enumerate(domain):
                for j in range(domain[name].stop):
                    yield (-1,) * k + (j,) + (-1,) * (len(domain) - k - 1)

        grid = units()
    else:
        grid = product(*domain.values())
    while chunk := list(islice(grid, block)):
        points = {}
        for (name, _), indices in zip(domain.items(), zip(*chunk, strict=True), strict=True):
            dims = g.nodes[g.inputs[name]].dims
            data = np.zeros((len(chunk), math.prod(dims)), dtype=np.int64)
            for r, j in enumerate(indices):
                if j >= 0:
                    data[r, j] = 1
            points[name] = data.reshape((len(chunk), *dims))
        yield points


def evaluate(g, live, points, big=False):
    """Leading dimension is the trial dimension. Constants have batch size one."""
    values = {}
    for i in live:
        n = g.nodes[i]
        xs = [values[j] for j in n.args]
        if n.op in ("input", "weight"):
            x = points[n.data] if n.op == "input" else g.weights[n.data][None]
            if big:
                x = x.astype(object)
        elif n.op == "+":
            x = xs[0] + xs[1]
        elif n.op == "-":
            x = xs[0] - xs[1]
        elif n.op == "*":
            x = xs[0] * xs[1]
        elif n.op == "scale":
            x = xs[0] * n.data
        elif n.op == "@":
            a, b = xs
            if a.ndim == 3 and a.shape[0] == 1 and b.shape[-1] == 1 and b.shape[0] > 1:
                x = (b[:, :, 0] @ a[0].T)[:, :, None]
            else:
                if b.shape[-1] >= 32:
                    b = np.ascontiguousarray(b.swapaxes(-1, -2)).swapaxes(-1, -2)
                x = a @ b
        elif n.op == "permute":
            x = xs[0].transpose((0, *(j + 1 for j in n.data)))
        elif n.op == "reshape":
            x = xs[0].reshape((xs[0].shape[0], *n.dims))
        elif n.op == "mode":
            x = np.moveaxis(xs[0], n.data + 1, -1) @ xs[1][0].T
            x = np.moveaxis(x, -1, n.data + 1)
        else:
            raise Unknown("invalid evaluator opcode")
        values[i] = x
    for k, (left, right) in enumerate(g.pairs):
        if left == right:
            continue
        a, b = values[left], values[right]
        neq = a != b
        if np.any(neq):
            pos = tuple(map(int, np.unravel_index(int(neq.argmax()), neq.shape)))
            return pos[0], {
                "output": k,
                "index": list(pos[1:]),
                "reference": int(a[(pos[0] % len(a), *pos[1:])]),
                "candidate": int(b[(pos[0] % len(b), *pos[1:])]),
            }
    return None


def concrete(g, points, projected):
    """A rejection always comes with a reproducible exact evaluation."""
    live = g.live()
    require(
        set(points) == {g.nodes[i].data for i in live if g.nodes[i].op == "input"}, "witness inputs"
    )
    total = sum(math.prod(g.nodes[i].dims) for i in live)
    require(total <= MAX_WORDS, "witness size")
    for name, x in points.items():
        require(x.shape == (1, *g.nodes[g.inputs[name]].dims), "witness shape")
    largest = max((magnitude(x) for x in points.values()), default=0)
    use_big = work(g, live) <= 10_000_000 or envelope(g, live, largest) > I64
    require(not use_big or work(g, live) <= 25_000_000, "exact witness work limit")
    bad = evaluate(g, live, points, use_big)
    require(bad is not None, "witness does not separate the outputs")
    return {
        "kind": "matrix-column" if projected else "input",
        "values": {k: x[0].tolist() for k, x in points.items()},
        **bad[1],
    }


def generic(g, method, budget, coordinate_bits):
    projected = False
    live = g.live()
    domain = basis(g)
    count = math.prod(map(len, domain.values())) if domain is not None else None
    affine = bool(domain and len(domain) > 1 and max(g.nodes[i].degree for i in live) == 1)
    if affine:
        count = 1 + sum(r.stop for r in domain.values())
    if not g.inputs and method != "exact" and (method == "random" or work(g, live) > 50000):
        reduced = matrix_projection(g)
        if reduced:
            projected = True
            g = reduced
            live = g.live()
    degree = max(g.nodes[i].degree for i in live)
    exact = method == "exact" or not degree
    bits = 0
    error = Fraction()
    if not exact:
        bits = min(
            coordinate_bits, max(2, (degree * budget.denominator // budget.numerator).bit_length())
        )
        if envelope(g, live, (1 << bits) - 1) > I64:
            lo, hi = 0, bits
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if envelope(g, live, (1 << mid) - 1) <= I64:
                    lo = mid
                else:
                    hi = mid
            if (1 << lo) > degree:
                bits = lo
        rounds, error = trials(degree, bits, budget)
        if method == "auto" and not projected and count is not None and count <= rounds:
            exact = True
    if exact:
        require(count is not None, "exact bases require group-multiaffine outputs")
        rounds = count
        bits = 0
        error = Fraction()
    bound = envelope(g, live, (1 << bits) - 1 if bits else 1)
    big = bound > I64
    size = sum(math.prod(g.nodes[i].dims) for i in live if g.nodes[i].degree)
    fixed = sum(math.prod(g.nodes[i].dims) for i in live if not g.nodes[i].degree)
    limit = 4_000_000 if big else MAX_WORDS
    require(fixed + size <= limit and rounds <= 1_000_000, "evaluation storage budget")
    require(
        work(g, live) * rounds <= (25_000_000 if big else 15_000_000_000), "evaluation work budget"
    )
    block = min(512, max(1, (limit - fixed) // max(size, 1)))

    def random_points():
        for offset in range(0, rounds, block):
            yield {
                g.nodes[i].data: independent((min(block, rounds - offset), *g.nodes[i].dims), bits)
                for i in live
                if g.nodes[i].op == "input"
            }

    stats = {
        "strategy": ("basis" if degree else "constant")
        if exact
        else ("matrix-column" if projected else "polynomial"),
        "degree": degree,
        "bits": bits,
        "trials": rounds,
        "basis_points": count,
        "max_bits": bound.bit_length(),
        "arithmetic": "python-int" if big else "int64",
        "work_upper": work(g, live) * rounds,
        "point_words": size,
    }
    t = perf_counter()
    for points in standard(g, domain, block, affine) if exact else random_points():
        bad = evaluate(g, live, points, big)
        if bad is not None:
            row, _ = bad
            one = {k: a[row : row + 1] for k, a in points.items()}
            witness = concrete(g, one, projected)
            return {**stats, "verdict": "FAIL", "witness": witness, "error_upper": "0"}
    return {
        **stats,
        "verdict": "VALID" if exact else "PROBABLY_VALID",
        "eval_ms": round(1000 * (perf_counter() - t), 4),
        "error_upper": str(error),
    }


def check(g, method="auto", delta="1e-12", *, replay=None, coordinate_bits=62):
    start = perf_counter()
    require(type(coordinate_bits) is int and 1 <= coordinate_bits <= 62, "coordinate width")
    require(method in ("auto", "exact", "random", "full"), "unknown method")
    budget = probability(delta)
    live = g.live()
    key = g.fingerprint()
    base = {
        "graph": key,
        "method": method,
        "delta": str(budget),
        "nodes": len(g.nodes),
        "live": len(live),
        "outputs": len(g.pairs),
        "weight_words": g.total,
        "input_words": sum(math.prod(g.nodes[i].dims) for i in g.inputs.values()),
        "output_words": sum(math.prod(g.nodes[i].dims) for i, _ in g.pairs),
    }
    from separable49 import check_terms, replay_terms, separate

    if replay is not None:
        require(replay["graph"] == key, "witness belongs to another graph")
        w = replay["witness"]
        if w["kind"] == "tensor-entry":
            witness = replay_terms(g, w)
        else:
            from flow49 import integers

            col = w["kind"] == "matrix-column"
            h = matrix_projection(g) if col else g
            require(h is not None, "invalid projection witness")
            witness = concrete(h, {k: integers(a)[None] for k, a in w["values"].items()}, col)
        require(w == witness, "inconsistent witness")
        result = {"verdict": "FAIL", "strategy": "replay", "witness": witness, "error_upper": "0"}
    elif not live:
        result = {"verdict": "VALID", "strategy": "identical", "error_upper": "0"}
    elif method != "full" and (paths := separate(g)):
        result = check_terms(g, paths, method, budget)
    else:
        result = generic(g, "random" if method == "full" else method, budget, coordinate_bits)
    return {**base, **result, "check_ms": round(1000 * (perf_counter() - start), 4)}
