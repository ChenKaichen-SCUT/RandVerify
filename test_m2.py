"""Adaptive choice, symbolic interfaces, incremental soundness and sample budgets."""
from fractions import Fraction
import importlib.util
from itertools import product
from pathlib import Path
from unittest import TestCase, mock, skipUnless

import cases
from engine import exact, replay
from frontend import Program
from hybrid import verify_vcs
from modules import Modules
from planner import affine_zero, components, probe_states
from polynomial import expand
from project import Session, manifest
from test_verifier import trusted_function


class PlannerTests(TestCase):
    def test_affine_and_nonidentity(self):
        p = Program(cases.router(21))
        with mock.patch("secrets.randbits", side_effect=AssertionError):
            r = verify_vcs(p, adaptive=True)
            self.assertEqual(r["discharged"], {"VALID_AFFINE":1})
        for i in range(5):
            lines = cases.router(5).splitlines()
            lines[3+4*i] += " + 1"
            p = Program("\n".join(lines))
            self.assertFalse(affine_zero(p, p.obligations[0].root, 10**5)[0])
            self.assertEqual(verify_vcs(p, adaptive=True)["verdict"], "FAIL")

    def test_components_merge_diamond(self):
        p = Program("""def verify(a: int, b: int, c: int):
    x = a+b
    y = b+c
    assert x == b+a
    assert y == c+b
    assert x+y == a+b+b+c
    assert c == c
""")
        self.assertEqual(sorted(len(g) for g,_ in components(p,p.obligations)), [1,3])
        r = verify_vcs(p, adaptive=True, explain=True)
        self.assertEqual(len(r["conditions"]), 4)
        self.assertEqual(r["planner"]["components"], 2)

    def test_cost_probe(self):
        p = Program(cases.overlap(7))
        with mock.patch("secrets.randbits", side_effect=AssertionError):
            r = verify_vcs(p, adaptive=True)
        self.assertEqual(r["verdict"], "VALID")
        self.assertGreater(r["planner"]["state_probes"], 0)
        self.assertEqual(probe_states(p, p.obligations, 200000),
                         self.direct_states(p))
        self.assertEqual(verify_vcs(Program(cases.parity(10)), adaptive=True)["plan"], {"identity":1})

    def direct_states(self, p):
        from engine import probabilistic
        return probabilistic(p, seed=713)["states"]

    def test_support_and_dimension_witness(self):
        for n in range(1,9):
            p = Program(cases.parity(n))
            self.assertEqual(len(p.nodes), 7*n+5)
            self.assertEqual(expand(p)["max_terms"], 2**n)
            self.assertEqual(p.nodes[p.obligations[0].root].degree, n)
            queries = [[i-2*j for j in range(n)] for i in range(n)]
            factors = [(1, -queries[i][i]) for i in range(n)]
            bad = trusted_function(cases.parity(n, factors), "verify")
            for point in queries:
                bad(*point)
            with self.assertRaises(AssertionError):
                bad(*([n+1]*n))
            # A zero factor is the identically zero member of the same family.
            zero = Program(cases.parity(n, factors[:-1]+[(0,0)]))
            self.assertEqual(expand(zero)["verdict"], "VALID")

    def test_unreachable_guard_refined(self):
        p = Program("""def verify(x: int):
    if x > 2:
        if x < 1:
            assert x == x+1
""")
        self.assertEqual(verify_vcs(p, adaptive=True)["verdict"],"VALID")


class SessionTests(TestCase):
    def setUp(self):
        self.m, self.e = manifest(Path(__file__).parent/"examples/shop/project.json")

    def test_transitive_change_and_repair(self):
        s = Session()
        first = s.check(self.m,self.e)
        self.assertEqual(first["submitted"],13)
        self.assertEqual(first["verdict"],"PROBABLY_VALID")
        same = s.check(self.m,self.e)
        self.assertEqual((same["submitted"],same["trials"]),(0,first["trials"]))
        changed = self.m.copy()
        changed["shop.money"] = self.m["shop.money"].replace("b += amount","b += amount + 1")
        bad = s.check(changed,self.e)
        self.assertEqual((bad["verdict"],bad["submitted"],bad["reused"]),("FAIL",1,12))
        self.assertEqual(s.check(changed,self.e)["verdict"],"FAIL")
        self.assertEqual(s.check(self.m,self.e)["submitted"],0)
        missing = changed.copy()
        del missing["shop.orders"]
        self.assertEqual(s.check(missing,self.e)["verdict"],"UNKNOWN")
        self.assertEqual(s.check(self.m,self.e)["reused"],13)

    def test_only_guard_changes(self):
        m = {"a":"def f(x: int):\n    if x > 0:\n        assert x >= 0"}
        s = Session()
        self.assertEqual(s.check(m,["a.f"])["verdict"],"VALID")
        m["a"] = m["a"].replace("x > 0","x < 0")
        self.assertEqual(s.check(m,["a.f"])["verdict"],"FAIL")

    def test_patch_after_error_never_reverts(self):
        s = Session()
        self.assertEqual(s.update({})["verdict"], "UNKNOWN")
        self.assertEqual(s.check(self.m, self.e)["submitted"], 13)
        self.assertEqual(s.update({"shop.money":"def broken("})["verdict"], "UNKNOWN")
        self.assertEqual(s.update({})["verdict"], "UNKNOWN")
        self.assertEqual(s.update({"shop.money":None})["verdict"], "UNKNOWN")
        self.assertEqual(s.update({"shop.money":self.m["shop.money"]})["reused"],13)
        self.assertEqual(s.update({}, [self.e[1]])["reused"], 1)

    def test_same_overlap_different_algorithms(self):
        small, large = [verify_vcs(Program(cases.skew(n)),adaptive=True) for n in (2,11)]
        self.assertEqual(small["verdict"],"VALID")
        self.assertEqual(large["verdict"],"PROBABLY_VALID")

    def test_relink_and_alias_booleans(self):
        m = {"a":"def move(x, f, g):\n    return (x if f else 0) + (x if g else 0)",
             "b":"def move(x, f, g):\n    return x+1",
             "c":"from a import move as op\ndef f(x: int, q: bool):\n    assert op(x,q,not q)==x"}
        s = Session()
        self.assertEqual(s.check(m,["c.f"])["verdict"],"VALID")
        m["c"] = m["c"].replace("from a","from b")
        self.assertEqual(s.check(m,["c.f"])["verdict"],"FAIL")

    def test_new_comparison_operands_survive_summary(self):
        src = {"m":"""def nonnegative(x):
    return x >= 0

def absolute(x):
    return x if nonnegative(x) else -x
""","c":"""from m import absolute, nonnegative
def f(x: int, y: int):
    if not nonnegative(x-y):
        assert absolute(x-y) == y-x
    assert absolute(x+y) >= 0
"""}
        b = Modules()
        b.load(src)
        p = b.compile("c.f")
        for x,y in product(range(-3,4),repeat=2):
            self.assertIsNone(replay(p, [x,y],0))
        self.assertEqual(exact(p)["verdict"], "VALID")

    def test_reuse_under_changed_positions_and_proof_status(self):
        s = Session("1/8", explain=True)
        entries = ["p.verify"]
        m = {"p":cases.parity(4)}
        first = s.check(m,entries)
        self.assertEqual(first["verdict"],"PROBABLY_VALID")
        m["p"] = "\n\n" + m["p"]
        r = s.check(m,entries)
        self.assertEqual(r["submitted"],0)
        self.assertFalse(r["entries"][entries[0]]["graph_hit"])
        evidence = r["entries"][entries[0]]["evidence"][0]
        self.assertTrue(evidence["reused"])
        self.assertEqual(evidence["proof_trial"],1)
        self.assertEqual(evidence["line"],14)
        self.assertEqual(r["error_upper"],"1/8")

    def test_inconclusive_attempts_spend_budget(self):
        s = Session("1e-4",limit=1)
        spent = Fraction(0)
        for j in range(1,9):
            r = s.check({"a":cases.parity(5)},["a.verify"])
            self.assertEqual(r["verdict"],"UNKNOWN")
            self.assertEqual(r["trials"], j)
            self.assertEqual(r["reused"], 0)
            spent += Fraction(r["entries"]["a.verify"]["reserved"])
            self.assertEqual(spent, Fraction(j,10000*(j+1)))

    def test_closed_module_failures(self):
        for text in ["import absent\ndef f(): assert absent.g(0)==0",
                     "def f(x: int): assert f(x)==x",
                     "def f(x: int): assert x[0]==0",
                     "def f(x: tuple[int,int]): assert x[2]==0",
                     "def f(x: tuple[int,int], i: int): assert x[i]==1",
                     "from a import *\ndef f(x:int): assert x==0",
                     "x=0\ndef f(): assert x==0"]:
            self.assertEqual(Session().check({"m":text},["m.f"])["verdict"],"UNKNOWN")

    @skipUnless(importlib.util.find_spec("sympy"), "optional SymPy")
    def test_full_library_and_extension(self):
        s = Session(exact=True)
        for kind, count in [("ch",10), ("all",2),("traces",0)]:
            out = s.check({},["dm:3:"+kind])
            self.assertEqual((out["verdict"],out["submitted"]), ("VALID",count))
        from matrix_case import dense_matrix, traces, cayley
        for values in ([0]*9, list(range(9)), [1,3,0,2,7,-5,1,0,3]):
            x = [values[i:i+3] for i in (0,3,6)]
            dm = dense_matrix(x)
            c = dm.charpoly_berk()
            self.assertFalse(any(y for _,y in traces(dm,c)))
            self.assertFalse(any(y for _,y in cayley(x,c)))
            c[-1] += 1
            self.assertTrue(any(y for _,y in cayley(x,c)))
