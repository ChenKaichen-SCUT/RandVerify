"""Finite proof checks with independent truth tables and rational probability sums. No timing."""

import json
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path

from semantics410 import Graph, volume
from supports410 import axes, design, partition
from testing410 import distance, sample_count, verify

EXAMPLES = Path(__file__).parent / "examples" / "m410"


def example(name):
    return (EXAMPLES / (name + ".py")).read_text(encoding="utf8")


def points(box):
    return product(*(range(lo, hi + 1) for lo, hi in box))


def check_cells(g):
    seen = set()
    for box, t in partition(g, 32):
        vals = {x: g.evaluate(g.decode(x)) for x in points(box)}
        assert seen.isdisjoint(vals)
        seen.update(vals)
        for x, bad in vals.items():
            family = t.yes if bad else t.no
            assert any(
                all(v == bad or any(x[i] != y[i] for i in axes(mask)) for y, v in vals.items())
                for mask in family
            )
        if t.yes:
            d = design(box, t.yes)
            rows = list(d.rows())
            assert len(rows) == d.cost
            assert any(vals[x] for x in rows) == any(vals.values())
            if any(vals.values()):
                assert sum(vals.values()) * d.h >= len(vals)
    assert len(seen) == volume(g.box)


def hamming(f, targets):
    return min(F(sum(a != b for a, b in zip(f, t, strict=True)), len(f)) for t in targets)


def table_program(f):
    expr = str(f[-1])
    for i in reversed(range(len(f) - 1)):
        expr = f"{f[i]} if x=={i} else ({expr})"
    return f'domain={{"x": (0, {len(f) - 1})}}\ndef program(x): return {expr}'


def check_chains(prop, n, m):
    functions = list(product(range(m), repeat=n))
    if prop == "monotone":
        valid = [t for t in functions if tuple(sorted(t)) == t]
    else:
        valid = [t for t in functions if all(t[t[i]] == t[i] for i in range(n))]
    for f in functions:
        src = table_program(f)
        g = Graph(src).build(prop, "auto", None)
        check_cells(g)
        d = hamming(f, valid)
        q = F(sum(g.evaluate((i,)) for i in range(n)), n)
        assert d <= q <= g.beta * d
        result = verify(src, prop, engine="exact", boxes=1, epsilon="1/3")
        lo, hi = map(F, result["deterministic_distance_bounds"])
        assert lo <= d <= hi
        assert result["verdict"] == ("FAIL" if d else "VALID")
    return len(functions)


def check_bits(prop):
    bits = list(product((0, 1), repeat=2))
    valid = [
        tuple((a * x) ^ (b * y) ^ c for x, y in bits)
        for a, b in bits
        for c in range(1 if prop == "linear" else 2)
    ]
    functions = list(product((0, 1), repeat=4))
    for f in functions:
        src = (
            'domain={"x":(0,1),"y":(0,1)}\ndef program(x,y): return '
            f"({f[0]} if y==0 else {f[1]}) if x==0 else ({f[2]} if y==0 else {f[3]})"
        )
        g = Graph(src).build(prop, "auto", None)
        d = hamming(f, valid)
        failures = 0
        for p in points(g.box):
            x, y = 2 * p[0] + p[1], 2 * p[2] + p[3]
            if prop == "linear":
                bad = f[x] ^ f[y] ^ f[x ^ y]
            else:
                z = 2 * p[4] + p[5]
                bad = f[x] ^ f[y] ^ f[z] ^ f[x ^ y ^ z]
            assert g.evaluate(p) == bool(bad)
            failures += bad
        q = F(failures, volume(g.box))
        assert d <= q <= g.beta * d
        result = verify(src, prop, engine="exact", boxes=1)
        lo, hi = map(F, result["deterministic_distance_bounds"])
        assert lo <= d <= hi
    return len(functions)


def check_tails():
    cases = 0
    for b, w in [(F(0), F(1)), (F(1, 8), F(1, 2))]:
        for beta in (1, 3):
            for n in (1, 8, 27):
                for eps in (F(1, 8), F(1, 3), F(1, 2), F(3, 4)):
                    alpha = F(1, 10)
                    decisions = [distance(b, w, beta, eps, alpha, n, k)[0] for k in range(n + 1)]
                    for j in range(33):
                        theta = F(j, 32)
                        q = b + w * theta
                        for d in {q, q / beta}:
                            wrong = "EPSILON_FAR" if d < eps else "EPSILON_CLOSE"
                            error = sum(
                                comb(n, k) * theta**k * (1 - theta) ** (n - k)
                                for k, outcome in enumerate(decisions)
                                if outcome == wrong
                            )
                            assert error <= alpha / 2
                            cases += 1
    return cases


def audit():
    if not __debug__:
        raise RuntimeError("run without -O")
    counts = {
        "monotone_5_to_3": check_chains("monotone", 5, 3),
        "idempotent_4_to_4": check_chains("idempotent", 4, 4),
        "linear_2_bits": check_bits("linear"),
        "affine_2_bits": check_bits("affine"),
        "tail_cases": check_tails(),
    }
    guarded = example("guarded").replace("1073741823", "3")
    for src in [guarded, guarded.replace("a * b == 1", "a * b == 0")]:
        check_cells(Graph(src).build("assertion", "auto", None))
    n = sample_count(4, F(1, 10**6), 512)
    assert F(3, 4) ** n <= F(1, 10**6) < F(3, 4) ** (n - 1)
    counts["universal_n_h4_delta_1e-6"] = n
    for metric in ("input", "coordinate"):
        r = verify(example("sort_lost"), "sorting", metric, engine="exact")
        counts["sort_lost_" + metric] = r["census_q"]
    assert counts["sort_lost_input"] == "55/72" and counts["sort_lost_coordinate"] == "55/216"
    return counts


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
