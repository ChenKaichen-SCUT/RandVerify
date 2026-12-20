"""Soundness boundaries for single-snapshot proofs and the dense source slice."""

import math
import sys
from fractions import Fraction
from importlib.metadata import PackageNotFoundError, version
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock, skipUnless

from bench_static import hierarchy, shop
from dense_ast import DenseLowering
from engine import concrete_values
from frontend import Unknown
from hybrid import verify_vcs
from static_matrix import (
    check,
    determinant,
    fingerprint,
    newton_graph,
    newton_residuals,
)
from static_verify import load_snapshot, verify_snapshot

try:
    HAS_SYMPY = version("sympy") == "1.14.0"
except PackageNotFoundError:
    HAS_SYMPY = False

ENTRY = "shop.orders.settle"


class SnapshotTests(TestCase):
    def test_shop_and_transitive_risk(self):
        data = shop("original")
        r = verify_snapshot(*data, delta="1e-20")
        self.assertEqual(r["verdict"], "PROBABLY_VALID")
        self.assertEqual(r["attempts"][1]["calls_replaced"], {"shop.money.transfer": 2})
        self.assertEqual(Fraction(r["error_upper"]), Fraction(1, 10**20))
        self.assertEqual(
            Fraction(r["allocated_per_attempt"]) * r["attempt_cap"], Fraction(1, 10**20)
        )
        self.assertEqual(len(r["reachable"]), 3)
        self.assertFalse(r["outside_scope"])
        with mock.patch("secrets.randbits", side_effect=AssertionError):
            for inline in (False, True):
                out = verify_snapshot(*data, inline=inline, deterministic=True)
                self.assertEqual(out["verdict"], "VALID")
                self.assertEqual(out["error_upper"], "0")

    def test_nested_counterexample(self):
        r = verify_snapshot(*shop("false_property"), deterministic=True)
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["attempts"][-2]["status"], "REFINE")
        x = r["properties"][ENTRY]["counterexample"]
        self.assertTrue(x["arguments"]["enabled"])
        self.assertGreater(x["result"][1], x["arguments"]["pair"][1])
        self.assertEqual(sum(x["result"]), sum(x["arguments"]["pair"]))
        self.assertEqual(x["checked_on"], "fully inlined graph")

    def test_weak_summary_cannot_prove_a_failure(self):
        r = verify_snapshot(*shop("disabled"), deterministic=True)
        self.assertEqual([x["status"] for x in r["attempts"]], ["VALID", "REFINE", "VALID"])
        self.assertNotIn("counterexample", r["properties"][ENTRY])

    def test_no_assuming_helper_precondition(self):
        s = {"m": "def absval(x:int): return x if x>=0 else -x\ndef f(x:int): return absval(x)"}
        p = {"m.f": {"ensures": ["result == x"]}}
        l = {"m.absval": {"requires": ["x >= 0"], "ensures": ["result == x"]}}
        r = verify_snapshot(s, p, l, deterministic=True)
        self.assertEqual(r["verdict"], "FAIL")
        self.assertLess(r["properties"]["m.f"]["counterexample"]["arguments"]["x"], 0)

    def test_bad_lemma_is_optional(self):
        s = {"m": "def h(x:int): return x\ndef f(x:int): return h(x)"}
        p = {"m.f": {"ensures": ["result == x"]}}
        r = verify_snapshot(s, p, {"m.h": {"ensures": ["result == x + 1"]}}, deterministic=True)
        self.assertEqual(r["attempts"][0]["status"], "REJECTED_LEMMA")
        self.assertEqual(r["attempts"][1]["calls_replaced"], {})
        self.assertEqual(r["verdict"], "VALID")

    def test_shape_matters(self):
        s = {"m": "def h(x): return len(x)\ndef f(x:tuple[int,int]): return h(x)"}
        p = {"m.f": {"ensures": ["result == 1"]}}
        l = {"m.h": {"types": {"x": "tuple[int]"}, "ensures": ["result == 1"]}}
        r = verify_snapshot(s, p, l, deterministic=True)
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["attempts"][1]["calls_replaced"], {})

    def test_multiple_roots_and_boolean_value(self):
        s = {"m": "def f(x:int): return x > 0\ndef g(x:int): return f(x)"}
        p = {"m.f": {"requires": ["x>0"], "ensures": ["result"]}, "m.g": {"ensures": ["result"]}}
        r = verify_snapshot(s, p, deterministic=True)
        self.assertEqual(r["properties"]["m.f"]["status"], "VALID")
        self.assertIs(r["properties"]["m.g"]["counterexample"]["result"], False)
        self.assertEqual(r["verdict"], "FAIL")

    def test_no_vacuity_no_execution(self):
        p = {"m.f": {"requires": ["x>0", "x<0"], "ensures": ["result==1"]}}
        source = "def f(x:int): return x"
        r = verify_snapshot({"m": source}, p)
        self.assertEqual(r["verdict"], "UNKNOWN")
        self.assertIn("no admissible", r["attempts"][0]["reason"])
        p["m.f"].pop("requires")
        self.assertEqual(
            verify_snapshot({"m": "raise AssertionError\n" + source}, p)["verdict"], "UNKNOWN"
        )
        self.assertEqual(verify_snapshot({"m": source}, p, delta="0")["verdict"], "UNKNOWN")
        self.assertEqual(
            verify_snapshot({"m": "def f(x:int): return f(x)"}, p)["verdict"], "UNKNOWN"
        )
        p["m.f"]["ensures"] = ["exec('pass')"]
        self.assertEqual(verify_snapshot({"m": source}, p)["verdict"], "UNKNOWN")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "case.json"
            path.write_text('{"modules":{},"properties":{},"properties":{}}', encoding="utf-8")
            with self.assertRaises(Unknown):
                load_snapshot(path)

    def test_modular_composition(self):
        data = hierarchy(6)
        r = verify_snapshot(*data, deterministic=True)
        q = verify_snapshot(*data, inline=True, deterministic=True)
        self.assertEqual((r["verdict"], q["verdict"]), ("VALID", "VALID"))
        self.assertLess(sum(x["nodes"] for x in r["attempts"]), q["attempts"][0]["nodes"])
        self.assertEqual(sum(sum(a["calls_replaced"].values()) for a in r["attempts"]), 12)


class FoldTests(TestCase):
    def test_all_lengths(self):
        for inline in (False, True):
            r = verify_snapshot(*shop("all_orders"), deterministic=True, inline=inline)
            self.assertEqual(r["verdict"], "VALID")
            self.assertEqual(r["attempts"][-1]["induction"]["step"], 5)

    def test_bad_transfer_reachable_prefix(self):
        r = verify_snapshot(*shop("all_orders_bug"), deterministic=True)
        self.assertEqual(r["verdict"], "FAIL")
        x = r["properties"][ENTRY]["counterexample"]
        self.assertEqual(len(x["arguments"]["orders"]), 1)
        self.assertEqual(sum(x["result"]), 1 + sum(x["arguments"]["pair"]))

    def test_unreachable_head_is_inconclusive(self):
        s = {
            "m": """def keep(x:int,xs:tuple[int,...]):
    for i in range(len(xs)):
        x = 0 if x == 0 else -1
    return x
"""
        }
        p = {"m.keep": {"requires": ["x==0"], "ensures": ["result>=0"]}}
        r = verify_snapshot(s, p, deterministic=True)
        self.assertEqual(r["verdict"], "UNKNOWN")
        self.assertNotIn("counterexample", r["properties"]["m.keep"])
        p["m.keep"]["ensures"] = ["result==0"]
        self.assertEqual(verify_snapshot(s, p, deterministic=True)["verdict"], "VALID")

    def test_empty_prefix_and_restricted_rule(self):
        src = """def keep(x:int,xs:tuple[int,...]):
    for i in range(len(xs)):
        x = 0
    return x
"""
        p = {"m.keep": {"ensures": ["result==0"]}}
        r = verify_snapshot({"m": src}, p, deterministic=True)
        self.assertEqual(r["properties"]["m.keep"]["counterexample"]["arguments"]["xs"], ())
        for rhs in ("i", "len(xs)", "xs[0]", "0\n        i = 0", "0\n        xs = (0,)"):
            bad = src.replace("x = 0", "x = " + rhs)
            self.assertEqual(verify_snapshot({"m": bad}, p)["verdict"], "UNKNOWN")
        p["m.keep"]["ensures"] = ["result == len(xs)"]
        self.assertEqual(verify_snapshot({"m": src}, p)["verdict"], "UNKNOWN")


def leibniz(a):
    n = len(a)
    return sum(
        (-1) ** sum(perm[i] > perm[j] for i in range(n) for j in range(i + 1, n))
        * math.prod(a[i][perm[i]] for i in range(n))
        for perm in permutations(range(n))
    )


class ReferenceTests(TestCase):
    def test_pivots_and_singular(self):
        for x in product(range(-1, 2), repeat=4):
            a = [x[:2], x[2:]]
            self.assertEqual(determinant(a), leibniz(a))
        for a in ([[0, 2, 1], [3, 1, 4], [1, 7, 2]], [[1, 1, 2], [1, 1, 3], [0, 1, 1]]):
            self.assertEqual(determinant(a), leibniz(a))


@skipUnless(HAS_SYMPY, "needs the pinned SymPy source")
class DenseSourceTests(TestCase):
    def test_no_target_import_and_exact(self):
        with mock.patch.dict(sys.modules, {"sympy": None}):
            for n in (1, 3, 4):
                self.assertEqual(check(n, "exact")["verdict"], "VALID")
            r = check(5, "det", delta="1e-24")
            self.assertEqual(r["verdict"], "PROBABLY_VALID")
            self.assertEqual(r["total_degree_bound"], 5)
            self.assertLessEqual(Fraction(r["error_upper"]), Fraction(1, 10**24))
            self.assertEqual(check(21)["verdict"], "UNKNOWN")

    def test_independent_permutation_formula(self):
        for n in range(1, 6):
            g = DenseLowering(n)
            data = [(i * i + 3 * i + 1) % 11 - 5 for i in range(n * n)]
            a = [data[i * n : (i + 1) * n] for i in range(n)]
            values = concrete_values(g.p, data, 0)
            c = [values[v.i] for v in g.coeff]
            self.assertEqual(list(newton_residuals(a, c)), [0] * (n + 1))
            for t in range(-1, n):
                mat = [
                    [(t if i == j else 0) - v for j, v in enumerate(row)] for i, row in enumerate(a)
                ]
                self.assertEqual(sum(x * t ** (n - i) for i, x in enumerate(c)), leibniz(mat))

    def test_corrupt_constant_coefficient(self):
        g = DenseLowering(4)
        g.coeff[-1] += 1
        r = fingerprint(g, Fraction(1, 10**12))
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["counterexample"]["failed_equation"], 4)
        self.assertEqual(verify_vcs(newton_graph(g), deterministic=True)["verdict"], "FAIL")
