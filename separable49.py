"""Sums of tensor mode products, checked without constructing the input tensor."""

import math
from time import perf_counter

import numpy as np

from check49 import independent, trials
from flow49 import I64, MAX_WORDS, magnitude, require


def separate(g):
    """Represent a linear output as a signed sum of Kronecker products."""
    pairs = [(a, b) for a, b in g.pairs if a != b]
    if len(pairs) != 1:
        return None
    a, b = pairs[0]
    chain = ((),) * len(g.nodes[a].dims)
    todo = [(a, 1, chain), (b, -1, chain)]
    paths = []
    root = None
    cost = 0
    while todo:
        cost += 1
        if cost > 20000 or len(paths) > 64:
            return None
        i, c, axes = todo.pop()
        n = g.nodes[i]
        if n.op == "input":
            if root is not None and root != i:
                return None
            root = i
            paths.append((c, axes))
        elif n.op == "mode":
            j = n.data
            new = (*axes[:j], (n.args[1], *axes[j]), *axes[j + 1 :])
            todo.append((n.args[0], c, new))
        elif n.op in ("+", "-"):
            todo.append((n.args[0], c, axes))
            todo.append((n.args[1], c if n.op == "+" else -c, axes))
        elif n.op == "scale":
            require(c.bit_length() < 8192, "scale budget")
            todo.append((n.args[0], c * n.data, axes))
        else:
            return None
    if not paths or not any(any(axes) for _, axes in paths):
        return None
    return root, g.nodes[a].dims, paths


def weight(g, i):
    return g.weights[g.nodes[i].data]


def dot(a, b):
    # Both factors are actual integers. Scalar reductions can exceed int64.
    return sum(x * y for x, y in zip(a.tolist(), b.tolist(), strict=True))


def bound(g, paths):
    peak = 1
    sizes = {}
    for _, axes in paths:
        for chain in axes:
            k = 1
            for i in chain:
                if i not in sizes:
                    w = weight(g, i)
                    sizes[i] = magnitude(w) * w.shape[1]
                k *= sizes[i]
                require(k.bit_length() < 4096, "mode product range")
                peak = max(peak, k)
    return peak


def compose(g, src, paths):
    """Explicit per-axis composition, shared by equal chains."""
    cache = {}
    words = ops = 0
    for _, axes in paths:
        for n, chain in zip(src, axes, strict=True):
            if (n, chain) in cache:
                continue
            if not chain:
                words += n * n
                require(words <= MAX_WORDS, "identity materialization budget")
                x = np.eye(n, dtype=np.int64)
            else:
                x = weight(g, chain[0])
                for i in chain[1:]:
                    a = weight(g, i)
                    words += a.shape[0] * x.shape[1]
                    ops += a.shape[0] * a.shape[1] * x.shape[1]
                    require(words <= MAX_WORDS and ops <= 15_000_000_000, "mode composition budget")
                    x = a @ np.ascontiguousarray(x.T).T
            cache[n, chain] = x
    return [[cache[n, chain] for n, chain in zip(src, axes, strict=True)] for _, axes in paths], ops


def frobenius(x, y):
    if magnitude(x) * magnitude(y) * x.size <= I64:
        return int(np.sum(x * y, dtype=np.int64))
    return dot(x.ravel(), y.ravel())


def gram(maps, paths):
    """Norm squared of the implicit difference operator. Also yields a separating functional."""
    k = len(paths)
    memo = {}
    found = None
    norm = 0
    for p in range(k):
        dual = []
        for matrices in maps:
            row = []
            for x, y in zip(matrices, maps[p], strict=True):
                key = tuple(sorted((id(x), id(y))))
                if key not in memo:
                    memo[key] = frobenius(x, y)
                row.append(memo[key])
            dual.append(row)
        inner = sum(c * math.prod(r) for (c, _), r in zip(paths, dual, strict=True))
        if inner and found is None:
            found = dual
        norm += paths[p][0] * inner
    require(norm >= 0 and bool(norm) == (found is not None), "inconsistent tensor norm")
    return found


def entry(g, axes, rows, cols):
    result = 1
    for chain, r, c in zip(axes, rows, cols, strict=True):
        if chain:
            col = weight(g, chain[0])[:, c].astype(object)
            for i in chain[1:]:
                col = weight(g, i).astype(object) @ col
            result *= int(col[r])
        else:
            result *= int(r == c)
    return result


def replay_terms(g, w):
    data = separate(g)
    require(data is not None, "unsupported tensor witness")
    root, out, paths = data
    rows, cols = w["row"], w["column"]
    for z, dims in ((rows, out), (cols, g.nodes[root].dims)):
        require(
            type(z) is list
            and len(z) == len(dims)
            and all(type(i) is int and 0 <= i < n for i, n in zip(z, dims, strict=True)),
            "tensor index",
        )
    diff = sum(c * entry(g, axes, rows, cols) for c, axes in paths)
    require(diff != 0, "tensor witness does not separate")
    return {
        "kind": "tensor-entry",
        "input": g.nodes[root].data,
        "row": rows,
        "column": cols,
        "difference": diff,
    }


def locate(g, maps, paths, dual):
    """Fix one pair of coordinates at a time while keeping the contraction nonzero."""
    rows = []
    cols = []
    fixed = [c for c, _ in paths]
    for j in range(len(dual[0])):
        factors = [c * math.prod(r[j + 1 :]) for c, r in zip(fixed, dual, strict=True)]
        matrices = [m[j] for m in maps]
        for u in range(matrices[0].shape[0]):
            values = sum(c * m[u].astype(object) for c, m in zip(factors, matrices, strict=True))
            if np.any(values):
                v = int(np.argmax(values != 0))
                rows.append(u)
                cols.append(v)
                fixed = [c * int(m[u, v]) for c, m in zip(fixed, matrices, strict=True)]
                break
    return replay_terms(g, {"row": rows, "column": cols})


def check_terms(g, data, method, budget):
    root, out, paths = data
    src = g.nodes[root].dims
    require(sum(src) + sum(out) <= 2_000_000, "mode vector budget")
    peak = bound(g, paths)
    require(peak <= I64, "mode-product range exceeds int64")
    d = 2 * len(src)
    bits = min(60, (I64 // peak + 1).bit_length() - 1)
    scalar_ops = sum(weight(g, i).size for _, axes in paths for a in axes for i in a)
    require(scalar_ops <= 80_000_000, "mode work limit")
    info = {
        "paths": len(paths),
        "axes": len(src),
        "degree": d,
        "operator_entries": math.prod(src) * math.prod(out),
    }
    start = perf_counter()
    if method == "exact" or (1 << bits) <= d or (method == "auto" and scalar_ops < 4096):
        maps, ops = compose(g, src, paths)
        dual = gram(maps, paths)
        info.update(strategy="tensor-gram", composition_macs=ops)
        error = 0
    else:
        rounds, error = trials(d, bits, budget)
        info.update(
            strategy="tensor-projection",
            trials=rounds,
            bits=bits,
            projection_macs=scalar_ops * rounds,
        )
        dual = None
        for _ in range(rounds):
            vs = [independent((n,), bits) for n in src]
            us = [independent((m,), bits) for m in out]
            samples = []
            cache = {}
            for _, axes in paths:
                row = []
                for j, chain in enumerate(axes):
                    if (j, chain) not in cache:
                        x = vs[j]
                        for i in chain:
                            x = weight(g, i) @ x
                        cache[j, chain] = dot(x, us[j])
                    row.append(cache[j, chain])
                samples.append(row)
            if sum(c * math.prod(r) for (c, _), r in zip(paths, samples, strict=True)):
                dual = samples
                maps, _ = compose(g, src, paths)
                break
    info["eval_ms"] = round(1000 * (perf_counter() - start), 4)
    if dual is not None:
        return {
            **info,
            "verdict": "FAIL",
            "error_upper": "0",
            "witness": locate(g, maps, paths, dual),
        }
    return {**info, "verdict": "PROBABLY_VALID" if error else "VALID", "error_upper": str(error)}
