"""Deterministic source generators for verification benchmarks."""
import argparse
from pathlib import Path


def signature(n, integers="x: int, y: int"):
    return f"def verify({integers}, " + ", ".join(f"f{i}: bool" for i in range(n)) + "):"


def router(n):
    # Each route is a different linear map. The sum is invariant on all 2^n paths.
    lines = [signature(n), "    a, b = x, y"]
    for i in range(n):
        lines += [f"    if f{i}:", f"        a, b = {i%3+2} * a + b, -{i%3+1} * a",
                  "    else:", "        a, b = b, a"]
    lines += ['    assert a + b == x + y, "routes conserve the total"']
    return "\n".join(lines) + "\n"


def inductive(n):
    """Arbitrary integer trip count, n independently selected routes per iteration."""
    inner = ["    " + line for line in router(n).splitlines()[2:-1]]
    lines = [signature(n, "x: int, y: int, steps: int"), "    a, b = x, y", "    i = 0",
             "    while i < steps:", "        invariant(i >= 0)",
             "        invariant(b == x + y - a)", "        decreases(steps - i)",
             *inner, "        i += 1", '    assert a + b == x + y, "loop conserves total"']
    return "\n".join(lines) + "\n"


def ledger(n):
    # A single entry with many independent transfer obligations, no loops in the input.
    lines = [signature(n, "x: int, y: int, unit: int")]
    for i in range(n):
        lines += [f"    if f{i}:", f"        fee = {i+2} * unit",
                  "    else:", f"        fee = unit - {i+1}",
                  "    left = x - fee", "    right = y + fee",
                  f'    assert left + right == x + y, "ledger {i}"']
    return "\n".join(lines) + "\n"


def network(n):
    """n independent ten-stage routers in one function."""
    lines = [signature(10*n)]
    for g in range(n):
        lines += ["    a, b = x, y"]
        for i in range(10):
            scale = 2 + (i + g) % 3
            lines += [f"    if f{g*10+i}:", f"        a, b = {scale} * a + b, -{scale-1} * a",
                      "    else:", "        a, b = b, a"]
        lines += [f'    assert a + b == x + y, "route {g}"']
    return "\n".join(lines) + "\n"


def guarded(n):
    """Many balance laws, plus one condition that requires the actual order predicate."""
    lines = ["def verify(a: int, b: int, amount: int):"]
    for i in range(n):
        lines += [f"    fee = amount + {i}",
                  "    if fee <= a:",
                  "        left, right = a - fee, b + fee",
                  "    else:",
                  "        left, right = a, b",
                  f'    assert left + right == a + b, "balance {i}"']
    lines += ["    if a >= 0:", '        assert left >= 0, "nonnegative final source"']
    return "\n".join(lines) + "\n"


def rare(n):
    # Exactly one Boolean assignment activates a discrepancy for x != 0.
    lines = [signature(n, "x: int"), "    value = x"]
    for i in range(n):
        guard = f"f{i}" if i % 2 == 0 else f"not f{i}"
        lines += [f"    value = value if {guard} else 0"]
    lines += ['    assert value == 0, "unreachable residual"']
    return "\n".join(lines) + "\n"


def overlap(n):
    # Multiplication of correlated operands forces the general weighted evaluator
    # to split all flags. Exact polynomial expansion can be cheaper in this case.
    lines = [signature(n), "    a, b = x, y"]
    for i in range(n):
        lines += [f"    if f{i}:", f"        a += {i+2}", f"        b -= {i+1}"]
    lines += ['    assert (a + b) * (a + b) == a*a + 2*a*b + b*b, "square"']
    return "\n".join(lines) + "\n"


CASES = {f.__name__: f for f in (router, ledger, rare, overlap, network, guarded, inductive)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("size", type=int)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.size < 1:
        parser.error("positive size required")
    with args.destination.open("x", encoding="utf-8") as stream:
        stream.write(CASES[args.case](args.size))
