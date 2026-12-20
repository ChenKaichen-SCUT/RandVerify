"""Run with python -B -m unittest -v in this directory."""
import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
from unittest import TestCase, main, mock

import cases
from engine import Evaluator, exact, probabilistic, replay_file, sample_plan
from frontend import Program, Unknown
from polynomial import auto, expand

HERE = Path(__file__).parent
EXAMPLES = HERE / "examples"


def example(name):
    return Program((EXAMPLES / f"{name}.py").read_text(encoding="utf-8"))


def trusted_function(generated_text, name):
    # Only the small, fixed generators below. The CLI never executes source code.
    env = {"__builtins__": {"bool": bool, "int": int, "range": range}}
    exec(compile(generated_text, "<generated-test>", "exec", optimize=0), env)
    return env[name]


class Verification(TestCase):
    def test_weighted_sum_against_explicit_paths(self):
        rng = Random(32)
        weights = (5, -3, 7, 2)
        for _ in range(64):
            body = ["def f(x, y, a, b, c, d):", "    v = x", "    w = y"]
            for j in range(7):
                flag = rng.choice(("a", "b", "c", "d", "not a", "not c"))
                expr = rng.choice(["v * w", "x - v", "w - 2 * v", "v + w + 3", "w * y"])
                body.append(f"    v, w = ({expr}, v - x) if {flag} else (w, v + y)")
            body.append("    return v * w + v - 3 * w")
            helper = "\n".join(body)
            f = trusted_function(helper, "f")
            source = (helper + "\ndef verify(x: int, y: int, a: bool, b: bool, c: bool, d: bool):"
                      "\n    assert f(x, y, a, b, c, d) == 0\n")
            p = Program(source)
            root = p.obligations[0].root
            for x, y in [(1, 2), (-4, 3), (0, 0), (2, -2)]:
                ev = Evaluator(p, [x, y], weights)
                expected = 0
                for mask in range(16):
                    bs = [bool(mask & (1 << i)) for i in range(4)]
                    val = f(x, y, *bs)
                    expected += val * math.prod(r if flag else 1-r for r, flag in zip(weights, bs))
                    self.assertEqual(ev.evaluate(root, mask, 15 ^ mask), val)
                self.assertEqual(ev.evaluate(root), expected)

    def test_incompatible_and_reused_guards(self):
        p = Program("""def verify(x: int, f: bool):
    y = x if f else 0
    z = x if not f else 0
    assert y*z == 0
    if f:
        if not f:
            assert 1 == 2
        assert y == x
""")
        self.assertGreater(probabilistic(p)["overlap_splits"], 0)
        self.assertEqual(probabilistic(p)["verdict"], "PROBABLY_VALID")
        self.assertEqual(expand(p)["verdict"], "VALID")
        self.assertEqual(exact(p)["verdict"], "VALID")

    def test_unreachable_numeric_branch(self):
        p = Program("""def verify(x: int):
    if x < 5:
        if x > 10:
            assert 0 == 1
""")
        for check in (probabilistic, expand, exact):
            self.assertEqual(check(p)["verdict"], "VALID")

    def test_guarded_batch(self):
        p = Program(cases.guarded(128))
        res = probabilistic(p)
        self.assertEqual(res["refined"], 1)
        self.assertEqual(res["verdict"], "PROBABLY_VALID")
        self.assertEqual(res["smt_nodes"], 10)
        self.assertEqual(expand(p)["verdict"], "VALID")

    def test_numeric_counterexample(self):
        p = Program("""def verify(x: int, y: int, f: bool):
    value = x if f else y
    if value >= 7:
        if value < 9:
            assert value != 8
""")
        for check in (probabilistic, expand, exact):
            result = check(p)
            self.assertEqual(result["verdict"], "FAIL")
            w = result["witness"]
            self.assertEqual(w["integers"]["x" if "f" in w["true_flags"] else "y"], 8)
            self.assertEqual(replay_file(p, w)["line"], 5)

    def test_rare64_native_replay(self):
        source = cases.rare(64)
        p = Program(source)
        result = probabilistic(p, seed=84)
        witness = result["witness"]
        self.assertEqual(witness["integers"], {"x": 1})
        flags = [i % 2 == 0 for i in range(64)]
        self.assertEqual(witness["true_flags"], [f"f{i}" for i in range(0, 64, 2)])
        native = trusted_function(source, "verify")
        with self.assertRaises(AssertionError):
            native(1, *flags)
        for i in range(64):
            flags[i] = not flags[i]
            native(1, *flags)
            flags[i] = not flags[i]
        self.assertEqual(replay_file(p, witness)["line"], 67)
        bad = dict(witness, integers={})
        with self.assertRaises(Unknown):
            replay_file(p, bad)

    def test_mutants_and_native_replay(self):
        for n in range(1, 11):
            src = cases.router(n)
            correct = Program(src)
            self.assertEqual(expand(correct)["verdict"], "VALID")
            self.assertEqual(probabilistic(correct, seed=2*n)["verdict"], "SEEDED_PASS")
            for stage in range(n):
                lines = src.splitlines()
                lines[3 + 4*stage] += " + 1"
                mutated = "\n".join(lines)
                native = trusted_function(mutated, "verify")
                p = Program(mutated)
                for check in (expand, lambda model: probabilistic(model, seed=10*n+stage), exact):
                    r = check(p)
                    self.assertEqual(r["verdict"], "FAIL")
                    w = r["witness"]
                    flags = [k in w["true_flags"] for k in p.flags]
                    with self.assertRaises(AssertionError):
                        native(*[w["integers"].get(k, 0) for k in p.inputs], *flags)

    def test_seeded_is_not_a_bound(self):
        p = example("transfer")
        fixed = probabilistic(p, seed=0)
        self.assertNotIn("algebraic_error_bound", fixed)
        self.assertEqual(fixed["verdict"], "SEEDED_PASS")
        self.assertEqual(probabilistic(p)["algebraic_error_bound"], "2^-64")

    def test_failure_budget(self):
        for n in range(1, 100):
            for eps in (Fraction(1, 7), Fraction(2, 3), Fraction(1, 100), Fraction(1)):
                delta = Fraction(1, 20)
                bad = math.ceil(n * eps)
                q, bound = sample_plan(n, eps, delta)
                true = Fraction(math.comb(n - bad, q), math.comb(n, q))
                self.assertLessEqual(true, bound)
                self.assertLessEqual(bound, delta / 2)
        p = Program(cases.ledger(1000))
        r = probabilistic(p, eps=".1", delta=".01")
        self.assertEqual(r["verdict"], "SAMPLE_PASS")
        self.assertLess(r["checked"], 60)
        self.assertEqual(r["min_bad_assertions"], 100)

    def test_difficult_shape(self):
        p = Program(cases.overlap(10))
        self.assertEqual(auto(p)["mode"], "expand")
        self.assertEqual(auto(p)["verdict"], "VALID")
        with self.assertRaises(Unknown):
            probabilistic(p, limit=20)

    def test_unknown_is_not_pass(self):
        with mock.patch("engine.exact", return_value={"verdict": "UNKNOWN", "smt_nodes": 2,
                                                       "reason": "timeout"}):
            r = probabilistic(example("guarded"), seed=1)
            self.assertEqual(r["verdict"], "UNKNOWN")

    def test_unsupported_inputs(self):
        for code in ("while f:\n        x += 1", "print(x)", "x = x / 2", "x *= 1.0",
                     "x = x // 2", "if f:\n        y = x\n    assert y == x",
                     "assert x == 1 == 2", "x = z"):
            with self.subTest(code=code), self.assertRaises(Unknown):
                Program(f"def verify(x: int, f: bool):\n    {code}\n    assert x == x\n")

    def test_one_decimal_counterexample(self):
        p = Program("def verify(x: int):\n    assert x * (x-1) == 0\n")
        self.assertEqual(expand(p)["witness"]["integers"], {"x": 2})

    def test_independent_comparison_recheck(self):
        p = Program("""def verify(x: int, b: bool):
    if x <= 0:
        y = -x
    else:
        y = x
    if b:
        y *= 2
    assert y >= 0
""")
        for check in (probabilistic, expand, exact):
            self.assertEqual(check(p)["verdict"], "VALID")

    def test_budget_fallback(self):
        p = example("transfer")
        r = auto(p, limit=2)
        self.assertEqual((r["mode"], r["verdict"]), ("exact", "VALID"))
        self.assertEqual(len(r["fallbacks"]), 2)


if __name__ == "__main__":
    main()
