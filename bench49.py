"""Single-run paired experiments, verified failure controls and independent baselines."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np

from alpha49 import SHA, archive, coefficients, programs, source
from check49 import check
from flow49 import parse
from verify_flow import verify

BUDGET = Fraction(1, 10**15)
ROOT = Path(__file__).resolve().parent
SIZES = {"branches": (128, 512, 1024), "matrix": (256, 768, 1536), "tensor": (64, 192, 384)}


def timed(fn, *args):
    t = perf_counter()
    value = fn(*args)
    return value, round(1000 * (perf_counter() - t), 4)


def trials_alpha():
    import scipy.sparse

    data = archive()
    cases, ms = timed(lambda: list(programs(data)))
    out = []
    for j, (name, dim, scale, w) in enumerate(cases):
        row = {"id": name, "rank": len(w["U"]), "scale": scale}
        src = source(dim, scale)
        for method in ("exact", "random") if j % 2 else ("random", "exact"):
            if method == "random":
                row["random"] = verify(src, w, "random", BUDGET)
            else:
                row["exact"], row["exact_ms"] = timed(coefficients, dim, scale, w)
        if not row["exact"] or row["random"]["verdict"] != "PROBABLY_VALID":
            raise ValueError(name)
        out.append(row)
    return {"archive": SHA, "scipy": scipy.__version__, "decode_ms": ms, "cases": out}


def make_case(kind, n, broken=False):
    rng = np.random.default_rng(n + 49)

    def ints(r, c):
        return rng.integers(-2, 3, (r, c), dtype=np.int64)

    if kind == "matrix":
        a, b = ints(n, n), ints(n, n)
        c = a @ np.ascontiguousarray(b.T).T
        src = """inputs = {}
def reference():
    return A @ B
def candidate():
    return C
"""
        weights = {"A": a, "B": b, "C": c}
    elif kind == "branches":
        # n residual branches of rank two, folded into one dense operator.
        weights = {}
        left = ints(n, 2 * n)
        right = ints(2 * n, n)
        code = [f'inputs = {{"x": ({n},1)}}', "def reference(x):"]
        for j in range(n):
            weights[f"A{j}"] = left[:, 2 * j : 2 * j + 2]
            weights[f"B{j}"] = right[2 * j : 2 * j + 2]
            prev = "x" if j == 0 else f"s{j - 1}"
            code.append(f"    s{j} = {prev} + A{j} @ (B{j} @ x)")
        code.extend([f"    return s{n - 1}", "def candidate(x):", "    return C @ x", ""])
        src = "\n".join(code)
        c = left @ np.ascontiguousarray(right.T).T
        c[np.diag_indices(n)] += 1
        weights["C"] = c
    elif kind == "tensor":
        weights = {}
        for k in range(3):
            a, b = ints(n, n), ints(n, n)
            weights[f"A{k}"] = a
            weights[f"B{k}"] = b
            weights[f"C{k}"] = b @ np.ascontiguousarray(a.T).T
        c = weights["C1"]
        src = f"""inputs = {{"x": ({n},{n},{n})}}
def reference(x):
    first = mode(mode(mode(x,A0,0),A1,1),A2,2)
    return mode(mode(mode(first,B1,1),B0,0),B2,2)
def candidate(x):
    return mode(mode(mode(x,C2,2),C1,1),C0,0)
"""
    else:
        raise ValueError(kind)
    if broken:
        c[-1, 0] += 1
    return src, weights


def optimized(kind, n, w):
    """Independent exact product checks for the given benchmark generators only."""
    if kind == "matrix":
        return np.array_equal(w["A"] @ np.ascontiguousarray(w["B"].T).T, w["C"])
    if kind == "branches":
        a = np.concatenate([w[f"A{i}"] for i in range(n)], axis=1)
        b = np.concatenate([w[f"B{i}"] for i in range(n)], axis=0)
        c = a @ np.ascontiguousarray(b.T).T
        c[np.diag_indices(n)] += 1
        return np.array_equal(c, w["C"])
    return all(
        np.array_equal(w[f"B{i}"] @ np.ascontiguousarray(w[f"A{i}"].T).T, w[f"C{i}"])
        for i in range(3)
    )


def trials_synthetic():
    out = []
    for key, sizes in SIZES.items():
        for j, n in enumerate(sizes):
            src, w = make_case(key, n)
            item = {"kind": key, "n": n}
            for method in ("random", "exact") if j % 2 == 0 else ("exact", "random"):
                item[method] = verify(src, w, method, BUDGET)
            good, item["specialist_ms"] = timed(optimized, key, n, w)
            if (
                not good
                or item["exact"]["verdict"] != "VALID"
                or item["random"]["verdict"] != "PROBABLY_VALID"
            ):
                raise ValueError((key, n))
            if key == "tensor" and n == 64:
                item["full"] = verify(src, w, "full", BUDGET)
            print(
                key,
                n,
                item["exact"]["total_ms"],
                item["random"]["total_ms"],
                item["specialist_ms"],
                flush=True,
            )
            out.append(item)
    return out


def controls():
    for kind, n in (("branches", 48), ("matrix", 48), ("tensor", 16)):
        yield kind, *make_case(kind, n, True)
    for key, dim, scale, w in programs(archive()):
        if key == "3,4,5":
            w["W"] = w["W"].copy()
            w["W"][0, 0] += 1
            if coefficients(dim, scale, w):
                raise ValueError("mutation")
            yield "bilinear", source(dim, scale), w
            break
    yield (
        "permutation",
        """inputs={"x":(4,4)}
def reference(x):
    return x, x
def candidate(x):
    return x, permute(x,(1,0))
""",
        {},
    )


def faults():
    records = []
    for name, src, w in controls():
        g = parse(src, w)
        record = {"kind": name}
        for method in ("exact", "random"):
            r = check(g, method, BUDGET)
            if r["verdict"] != "FAIL" or check(g, replay=r)["verdict"] != "FAIL":
                raise ValueError(name)
            record[method] = r
        records.append(record)
    return records


def summary(report):
    data = report["cases"]
    random = sum(c["random"]["total_ms"] for c in data)
    exact = sum(c["exact_ms"] for c in data)
    return {
        "n": len(data),
        "rank": sum(c["rank"] for c in data),
        "exact_ms": round(exact, 4),
        "random_ms": round(random, 4),
        "pipeline_ratio": round((exact + report["decode_ms"]) / (random + report["decode_ms"]), 3),
        "faster": sum(c["random"]["total_ms"] < c["exact_ms"] for c in data),
        "bound": str(sum(Fraction(c["random"]["error_upper"]) for c in data)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("alpha", "synthetic", "faults"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = {"suite": a.suite, "delta": str(BUDGET), "numpy": np.__version__}
    if a.suite == "alpha":
        data.update(trials_alpha())
        data["summary"] = summary(data)
        print(data["summary"])
    else:
        data["cases"] = trials_synthetic() if a.suite == "synthetic" else faults()
    a.out.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf8", newline="\n")
