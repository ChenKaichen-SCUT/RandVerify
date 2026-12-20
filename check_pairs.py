"""Pair each generated performance case with a one-line error. No user code is loaded."""
import json
import traceback
from pathlib import Path
from sys import argv

import cases
from engine import exact, probabilistic
from frontend import Program, Unknown
from polynomial import expand
from test_verifier import trusted_function


def pairs():
    # Each change violates one assertion. In overlap12 the change is to the spec.
    for name, src, old, new in (
        ("ledger4096", cases.ledger(4096), "right = y + fee", "right = y + fee + 1"),
        ("guarded2048", cases.guarded(2048), "if fee <= a:", "if fee <= a + 1:"),
        ("network128", cases.network(128), "if f1274:\n        a, b = 4 * a + b,",
         "if f1274:\n        a, b = 4 * a + b + 1,"),
        ("router256", cases.router(256), "if f128:\n        a, b = 4 * a + b,",
         "if f128:\n        a, b = 4 * a + b + 1,"),
        ("overlap12", cases.overlap(12), "a*a + 2*a*b + b*b", "a*a + a*b + b*b"),
    ):
        before, found, after = src.rpartition(old)
        if not found:
            raise ValueError(f"missing mutation site in {name}")
        yield name, src, before + new + after


def native_line(fn, witness):
    kwargs = dict(witness["integers"])
    kwargs.update(dict.fromkeys(witness["true_flags"], True))
    args = [kwargs.get(name, kind()) for name, kind in fn.__annotations__.items()]
    try:
        fn(*args)
    except AssertionError as e:
        return traceback.extract_tb(e.__traceback__)[-1].lineno
    return None


def run(repeats=5):
    report = {"repeats": repeats, "z3_check_ms": 1500, "cases": {}}
    for name, original, variant in pairs():
        methods = {
            "all": lambda p: probabilistic(p, timeout_ms=1500),
            "expand": lambda p: expand(p, 2_000_000 if name == "network128" else 500_000, 1500),
            "z3": lambda p: exact(p, 1500),
        }
        data = report["cases"][name] = {}
        baseline = trusted_function(original, "verify")
        for key, src in (("original", original), ("variant", variant)):
            fn = trusted_function(src, "verify")
            p = Program(src)
            data[key] = {method: [] for method in methods}
            for method, check in methods.items():
                for _ in range(repeats):
                    try:
                        r = check(p)
                    except Unknown as e:
                        r = {"verdict": "UNKNOWN", "reason": str(e)}
                    obs = {k: r[k] for k in ("verdict", "line", "reason", "witness") if k in r}
                    if r["verdict"] == "FAIL":
                        obs["native_line"] = native_line(fn, r["witness"])
                        obs["original_native_line"] = native_line(baseline, r["witness"])
                    data[key][method].append(obs)
    return report


if __name__ == "__main__":
    result = json.dumps(run(), indent=2)
    if len(argv) == 2:
        with Path(argv[1]).open("x", encoding="utf-8") as f:
            f.write(result + "\n")
    else:
        print(result)
