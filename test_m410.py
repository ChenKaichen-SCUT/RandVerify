import copy
import importlib.util
import unittest
from fractions import Fraction as F
from itertools import product
from math import comb
from unittest.mock import patch

from audit_m410 import check_cells, example, points, table_program
from frontend import Unknown
from semantics410 import Graph
from supports410 import analyze, design, family
from testing410 import distance, sample_count, small_tail, verify


class PropertyTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("z3"), "optional SMT audit")
    def test_certificate_refutation(self):
        from check410 import check

        src = example("diagonal").replace("a * b == 1", "a * b == 0")
        r = verify(src)
        self.assertEqual(check(src, r)["static_evidence"], "CHECKED")
        r["partition"][0].update(supports=[["a"], ["b"]], h=2)
        refutation = check(src, r)
        self.assertEqual(refutation["static_evidence"], "INVALID")
        self.assertEqual(len(refutation["escaping_completions"]), 2)
        self.assertEqual(refutation["probe"]["a"], 1)
        self.assertEqual(refutation["probe"]["b"], 1)
        for v, axis in zip(refutation["escaping_completions"], ("a", "b"), strict=True):
            self.assertEqual(v[axis], 1)
            self.assertFalse(v["a"] and v["b"])
        r["partition"].pop()
        with self.assertRaises(Unknown):
            check(src, r)

    @unittest.skipUnless(importlib.util.find_spec("z3"), "optional SMT audit")
    def test_static_checker(self):
        from check410 import check

        for name, prop in [
            ("guarded", "assertion"),
            ("rare_index", "bounds"),
            ("affine", "linear"),
            ("sort_lost", "sorting"),
            ("ordered", "idempotent"),
            ("ordered", "monotone"),
        ]:
            src = example(name)
            self.assertEqual(check(src, verify(src, prop, size=32))["static_evidence"], "CHECKED")

    def test_diagonal(self):
        src = example("diagonal")
        r = verify(src, budget=4)
        self.assertEqual((r["verdict"], r["probe_count"], r["queries"]), ("VALID", 2**62, 4))
        self.assertEqual(r["w"], "1/1073741824")
        self.assertEqual(r["partition"][0]["supports"], [["a", "b"]])
        broken = src.replace("a * b == 1", "a * b == 0")
        r = verify(broken, budget=4)
        self.assertEqual((r["verdict"], r["proximity"]), ("FAIL", "EPSILON_CLOSE"))
        self.assertEqual(verify(broken, replay=r, engine="blackbox")["verdict"], "FAIL")

    def test_signed_shifted_domains(self):
        for start in range(-3, 3):
            src = f"""domain={{'x':({start},{start + 3}),'y':({start},{start + 3}),'z':(0,2),'w':(0,2)}}
def program(x,y,z,w):
    return y if x==y or z!=w else (x-w)
def spec(x,y,z,w):
    return program(x,y,z,w)>-1 or (y!=x and w+z<=1) or x==0
"""
            g = Graph(src).build("assertion", "auto", None)
            self.assertEqual(len(g.shifts), 2)
            self.assertEqual({g.decode(x) for x in points(g.box)}, set(points(g.box)))
            for a, b, c, d in points(g.box):
                x, y, z, w = g.decode((a, b, c, d))
                self.assertEqual(x == y, b == start)
                self.assertEqual(z == w, d == 0)
            check_cells(g)
            r = verify(src, engine="exact", boxes=1)
            expected = str(F(sum(map(g.evaluate, points(g.box))), 144))
            self.assertEqual(r["deterministic_distance_bounds"], [expected, expected])

    def test_rare_failure_and_replay(self):
        src = example("rare_index")
        r = verify(src, "bounds", size=32, budget=1)
        self.assertEqual((r["verdict"], r["proximity"]), ("FAIL", "EPSILON_CLOSE"))
        self.assertEqual(r["deterministic_distance_bounds"], ["1/1073741824"] * 2)
        self.assertEqual(verify(src, "bounds", size=32, replay=r)["witness"], r["witness"])
        for bad in [-1, 0.0, True, 7]:
            q = copy.deepcopy(r)
            q["witness"]["probe"]["key"] = bad
            with self.assertRaises(Unknown):
                verify(src, "bounds", size=32, replay=q)
        with self.assertRaises(Unknown):
            verify(src, "bounds", size=33, replay=r)

    def test_guard(self):
        src = example("guarded")
        r = verify(src, task="universal", budget=4)
        self.assertEqual((r["verdict"], r["queries"]), ("VALID", 4))
        self.assertEqual(r["partition"][0]["supports"], [["a", "b"], ["c", "d"]])
        self.assertEqual(r["w"], "1/1073741824")
        self.assertEqual(verify(src, task="universal", budget=3)["verdict"], "UNKNOWN")
        self.assertEqual(
            verify(src, task="universal", budget=49, engine="random")["verdict"], "PROBABLY_VALID"
        )
        self.assertEqual(verify(src, task="universal", engine="blackbox")["verdict"], "UNKNOWN")
        self.assertEqual(verify(src, task="universal", boxes=1)["verdict"], "UNKNOWN")
        defect = src.replace("a * b == 1", "a * b == 0")
        r = verify(defect, budget=4)
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["deterministic_distance_bounds"], ["1/4294967296", "1/1073741824"])

    def test_clique(self):
        r = verify(example("local_checks"), task="universal", budget=49)
        self.assertEqual((r["verdict"], r["queries"]), ("PROBABLY_VALID", 49))
        self.assertEqual(r["partition"][0]["cover_cost"], 1024)
        self.assertEqual(r["partition"][0]["h"], 4)

    def test_separate_claims(self):
        r = verify(example("reshape"), "conservation", task="both", epsilon="1/20")
        self.assertEqual((r["verdict"], r["proximity"]), ("UNKNOWN", "EPSILON_CLOSE"))
        self.assertEqual(r["distance_proof"], "binomial_lower_tail")
        r = verify(example("reshape"), "conservation", task="both", epsilon="1/100")
        self.assertEqual((r["verdict"], r["proximity"]), ("UNKNOWN", "UNKNOWN"))

    def test_shared_stream(self):
        r = verify(example("local_checks"), budget=55)
        self.assertTrue(r["shared_stream"])
        self.assertEqual((r["queries"], r["conditional_iid"]), (55, 55))
        self.assertEqual(r["distance_proof"], "inherited_universal_event")
        self.assertEqual(r["delta_universal"], "1/2000000")

    def test_packing(self):
        src = table_program([1, 0, 3, 2])
        r = verify(src, "idempotent", epsilon="1/2", engine="exact", boxes=1)
        self.assertEqual(len(r["disjoint_witness_probes"]), 2)
        self.assertEqual(r["proximity"], "EPSILON_FAR")
        hub = table_program([1, 0, 0, 0, 0, 0, 0, 0])
        r = verify(hub, "idempotent", epsilon="1/2", engine="exact", boxes=1)
        self.assertEqual(r["census_q"], "1")
        self.assertEqual(r["proximity"], "UNKNOWN")
        self.assertEqual(
            verify(hub, "idempotent", metric="test", epsilon="1/2", engine="exact", boxes=1)[
                "proximity"
            ],
            "EPSILON_FAR",
        )

    def test_straight_and_relational(self):
        for src, prop, verdict in [
            ("sort3", "sorting", "VALID"),
            ("sort_lost", "sorting", "FAIL"),
            ("ordered", "monotone", "VALID"),
            ("ordered", "idempotent", "VALID"),
            ("affine", "linear", "FAIL"),
            ("affine", "affine", "VALID"),
        ]:
            self.assertEqual(verify(example(src), prop)["verdict"], verdict)
        rel = 'domain={"i":(0,4),"j":(0,4)}\ndef program(x): return 4-x\ndef spec(i,j): return i>j or program(i)<=program(j)'
        self.assertEqual(verify(rel)["verdict"], "FAIL")
        self.assertEqual(
            verify("domain={'x':(0,0)}\ndef program(x): return 2", "monotone")["verdict"], "VALID"
        )

    def test_unsupported(self):
        for src, prop in [
            ("domain={'x':(0,1)}\ndef program(x): return x+1", "idempotent"),
            ("domain={'x':(0,1)}\ndef program(x): return x*9", "linear"),
            ("domain={'x':(0,2)}\ndef program(x): return x", "affine"),
            ("domain={'x':(0,1)}\ndef program(x): return x%0", "bounds"),
            ("domain={'x':(0,1)}\ndef program(x): return __import__('sys')", "bounds"),
            ("domain={'x':(0,1)}\ndef program(x): return program(x)", "bounds"),
            ("domain={'x':(0,1),'x':(1,2)}\ndef program(x): return 0", "bounds"),
            ("domain={'x':(0,1)}\ndef program(x): return 12 / x", "bounds"),
            ("domain={'x':(0,1)}\ndef program(x): return (x,x)", "sorting"),
        ]:
            with self.assertRaises(Unknown):
                verify(src, prop, size=8)
        for opts in [
            {"budget": 0},
            {"budget": 4100},
            {"boxes": 0},
            {"delta": "0"},
            {"epsilon": "1"},
            {"metric": "input"},
            {"metric": "hamming"},
        ]:
            with self.assertRaises(Unknown):
                verify(example("guarded"), **opts)

    def test_mixed_domains(self):
        d = design(((-3, 0), (1, 6), (0, 1), (5, 12)), (3, 6, 12))
        for i, j in [(0, 1), (1, 2), (2, 3)]:
            projections = {(row[i], row[j]) for row in d.rows()}
            self.assertEqual(
                projections, set(product(*(range(d.box[k][0], d.box[k][1] + 1) for k in [i, j])))
            )
        self.assertEqual(family(range(1, 100), 127), (127,))

    def test_semantics(self):
        src = """domain={'x':(-2,2),'y':(0,2),'z':(0,1)}
def program(x,y,z):
    t = x * y - 1
    return (t // 2, t % 3) if z != 0 else (min(x,y), max(y,-x))
def spec(x,y,z):
    t = program(x,y,z)
    return not ((t[0] < -1 or t[1] > 1) and x<=y) or (y^z)==1
"""
        g = Graph(src).build("assertion", "auto", None)
        check_cells(g)
        for x, y, z in product(range(-2, 3), range(3), range(2)):
            t = x * y - 1
            a, b = (t // 2, t % 3) if z else (min(x, y), max(y, -x))
            self.assertEqual(g.evaluate((x, y, z)), ((a < -1 or b > 1) and x <= y) and (y ^ z) != 1)
        self.assertEqual(analyze(g, g.box).deps, 7)

    def test_tail_control(self):
        for h in [1, 2, 4, 12, 81, 10**50]:
            for alpha in (F(1, 2), F(1, 1000000)):
                n = sample_count(h, alpha, 256)
                if n is None:
                    self.assertGreater(F(h - 1, h) ** 256, alpha)
                else:
                    self.assertLessEqual(F(h - 1, h) ** n, alpha)
                    self.assertGreater(F(h - 1, h) ** (n - 1), alpha)
        for p in (F(0), F(1), F(1, 3), F(1, 2**52), F(999, 1000)):
            for k in range(18):
                exact = sum(comb(17, i) * p**i * (1 - p) ** (17 - i) for i in range(k + 1))
                if small_tail(17, k, p, F(1, 10)):
                    self.assertLessEqual(exact, F(1, 10))
        self.assertEqual(distance(F(1, 4), F(0), 1, F(1, 4), F(1, 10))[0], "EPSILON_FAR")

    def test_histogram_is_not_a_proof(self):
        with patch("testing410.mixed_draw", return_value=(3,)):
            r = verify(example("residual"), task="distance", budget=20, epsilon="1/4")
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["distance_proof"], "binomial_upper_tail")
        with patch("testing410.mixed_draw", return_value=(0,)):
            r = verify(example("residual"), task="distance", budget=100, epsilon="1/4")
        self.assertEqual((r["verdict"], r["proximity"]), ("UNKNOWN", "EPSILON_CLOSE"))


if __name__ == "__main__":
    unittest.main()
