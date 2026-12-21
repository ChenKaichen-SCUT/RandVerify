"""Adversarial induction candidates, summary contracts, machine semantics and online routing."""

import random
from fractions import Fraction
from unittest import TestCase, mock

from bench_batch44 import prefixes
from bench_relations45 import calibrate, family, ledger
from c_batch import cone, exact_rows, planner, support_floor
from c_ir import Graph
from c_ri import P
from verify_c import verify_c

EXAMPLE = """
unsigned f(unsigned x, unsigned y, unsigned n) {
    unsigned z=3u*x+5u*y+7u;
    while(n) {
        --n;
        if(n&1u) {x += y; z += 3u*y;}
        else {y += x; z += 5u*x;}
    }
    return 64u/(z-3u*x-5u*y);
}"""


class InterpretationTests(TestCase):
    def test_three_variable_relation(self):
        r = verify_c(EXAMPLE, "f", batch="random", unwind=0)
        self.assertEqual(r["verdict"], "PROBABLY_VALID")
        self.assertEqual(r["queries"], 0)
        d = r["induction"][0]["discovery"]
        self.assertEqual(d["images"], 2)
        self.assertEqual(d["equations"], {"z": {"constant": 7, "terms": {"x": 3, "y": 5}}})
        self.assertEqual(r["affine_batch"]["phases"], {"base": 1, "step": 2, "safety": 1})
        for opts in ({"discovery": "off"}, {"relations": False}, {"loops": "bounded"}):
            self.assertEqual(verify_c(EXAMPLE, "f", unwind=0, **opts)["verdict"], "UNKNOWN")

    def test_unchanged_parameters_and_negative_coefficients(self):
        src = """unsigned f(unsigned a,unsigned x,unsigned y,unsigned n){
            unsigned z=9u+a+2u*x-5u*y;
            for(unsigned i=0u;i<n;++i) {
                x+=a; y+=x; z+=2u*a-5u*x;
            }
            return 3u/(z-a-2u*x+5u*y);
        }"""
        r = verify_c(src, "f", batch="random", unwind=0)
        self.assertEqual(r["verdict"], "PROBABLY_VALID")
        eq = r["induction"][0]["discovery"]["equations"]
        self.assertEqual(eq["z"], {"constant": 9, "terms": {"x": 2, "a": 1, "y": -5}})

    def test_fresh_loop_inputs(self):
        src = """extern unsigned nondet_uint(void);
            unsigned f(unsigned x,unsigned y){
                unsigned z=3u*x+y+6u;
                while(nondet_uint()){
                    unsigned t=nondet_uint();
                    x+=t; y-=t; z+=2u*t;
                }
                return 3u/(z-3u*x-y);
            }"""
        r = verify_c(src, "f", batch="random", unwind=0)
        self.assertEqual(r["verdict"], "PROBABLY_VALID")
        self.assertEqual(r["zero_routes"], {"batch-affine": 1})

    def test_nested_break_guard_is_not_a_backedge(self):
        code = EXAMPLE.replace("--n;", "if(n==1u){z=3u*x+5u*y;break;}--n;")
        r = verify_c(code, "f", batch="random", unwind=1)
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["counterexample"]["inputs"]["n"], 1)

    def test_bad_step_reject_and_replay(self):
        code = EXAMPLE.replace("z += 5u*x", "z += 4u*x")

        def false_model(f, *args):
            if not f.ri:
                return {}, {}
            eq = {"z": {"constant": 7, "terms": {"x": 3, "y": 5}}}
            return eq, {"equations": eq}

        with (
            mock.patch("c_induct.infer", side_effect=false_model),
            mock.patch("secrets.randbits", return_value=1),
        ):
            r = verify_c(code, "f", unwind=1, batch="random")
        self.assertTrue(r["attempts"][0]["rejected"])
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["counterexample"]["inputs"]["n"], 1)
        self.assertEqual(r["counterexample"]["inputs"]["x"], 7)

    def test_field_collision_not_a_word_proof(self):
        # P*x vanishes in every discovery observation but is not zero on machine words.
        code = EXAMPLE.replace("+7u;", f"+7u+{P}u*x;")
        with mock.patch("secrets.randbits", return_value=1):
            r = verify_c(code, "f", unwind=0, batch="random")
        self.assertTrue(r["attempts"][0]["rejected"])
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["counterexample"]["inputs"]["x"], (1 << 31) + 7)

    def test_degenerate_proposals_are_not_evidence(self):
        with mock.patch("secrets.randbelow", return_value=0):
            r = verify_c(EXAMPLE, "f", unwind=0, batch="random")
        self.assertEqual(r["verdict"], "UNKNOWN")
        self.assertNotIn("error_upper", r)

    def test_signed_overflow_remains_separate(self):
        src = """int f(int x,int y,unsigned n){
            int z=x+y+1;
            while(n){--n; x+=y; z+=y;}
            return 9/(z-x-y);
        }"""
        self.assertEqual(verify_c(src, "f", batch="random", unwind=0)["verdict"], "UNKNOWN")

    def test_narrow_value_is_not_a_word_pivot(self):
        src = """unsigned f(unsigned x,unsigned y,unsigned n){
            unsigned char z=3u*x+5u*y+7u;
            while(n){--n;x+=y;z+=3u*y;}
            return 1u/z;
        }"""
        self.assertEqual(verify_c(src, "f", unwind=0)["verdict"], "FAIL")


class JointTests(TestCase):
    def test_loop_and_summaries_share_one_draw_vector(self):
        r = verify_c(ledger(), "ledger", batch="random", unwind=0, explain=True)
        self.assertEqual(r["verdict"], "PROBABLY_VALID")
        b = r["affine_batch"]
        self.assertEqual(
            b["phases"], {"base": 2, "step": 4, "summary": 2, "summary-safety": 2, "safety": 1}
        )
        self.assertEqual(
            (b["joint_checks"], b["random_rows"], len(b["rows_by_obligation"])), (1, 11, 11)
        )
        self.assertEqual(r["queries"] + r["summary_queries"], 0)
        self.assertEqual(
            r["summaries"]["combine"]["postcondition"], {"constant": 0, "terms": {"a": 3, "b": 1}}
        )
        self.assertEqual(r["summaries"]["payout"]["residual"], 1)
        self.assertTrue(all(c["route"] == "batch-affine" for c in r["conditions"]))

    def test_postcondition_cannot_mask_wrong_return(self):
        src = ledger()
        src["account.c"] = src["account.c"].replace("4u*a", "5u*a")

        def fake(g, inputs, result, randomize):
            if [g.inputs[i][0] for i in inputs] == ["a", "b"]:
                return {"terms": {"a": 3, "b": 1}, "constant": 0}

        with (
            mock.patch("c_summary.project_return", side_effect=fake),
            mock.patch("secrets.randbits", return_value=1),
        ):
            r = verify_c(src, "ledger", batch="random", unwind=0)
        self.assertTrue(r["attempts"][0]["rejected"])
        self.assertEqual(r["verdict"], "FAIL")
        self.assertIn("inlined", r["counterexample"]["replay"])

    def test_no_draw_under_exact(self):
        with (
            mock.patch("secrets.randbits", side_effect=AssertionError),
            mock.patch("secrets.randbelow", side_effect=AssertionError),
        ):
            r = verify_c(
                ledger(), "ledger", mode="exact", batch="random", discovery="random", unwind=0
            )
        self.assertEqual((r["verdict"], r["error_upper"]), ("VALID", "0"))
        self.assertEqual(r["induction"][0]["discovery"]["method"], "deterministic")

    def test_no_random_source(self):
        with (
            mock.patch("secrets.randbelow", side_effect=OSError),
            mock.patch("secrets.randbits", side_effect=OSError),
        ):
            r = verify_c(ledger(), "ledger", unwind=0)
        self.assertEqual(r["verdict"], "UNKNOWN")

    def test_branch_fault_in_real_fixture(self):
        r = verify_c(ledger(), "ledger", batch="random", unwind=2, defines=["BROKEN"])
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["counterexample"]["function"], "payout")
        self.assertIn("fully inlined", r["counterexample"]["replay"])
        self.assertNotIn("@loop", str(r["counterexample"]))

    def test_distinct_relations_same_risk(self):
        for n in (8, 64):
            r = verify_c(family(n), "ledger", batch="random", delta="1e-20", unwind=0)
            b = r["affine_batch"]
            self.assertEqual(b["random_rows"], 2 * n + 7)
            self.assertLessEqual(Fraction(b["joint_bound"]), Fraction(r["per_batch"]))
            self.assertEqual(16 * Fraction(r["per_batch"]), Fraction(r["delta"]))
            self.assertEqual(r["verdict"], "PROBABLY_VALID")

    def test_sequential_loops(self):
        src = EXAMPLE.replace("return 64u", "while(x>1u){--x;z-=3u;} return 64u")
        r = verify_c(src, "f", unwind=0, batch="random")
        self.assertEqual(r["verdict"], "PROBABLY_VALID")
        self.assertEqual(len(r["induction"]), 2)
        self.assertEqual(r["affine_batch"]["phases"]["base"], 2)
        self.assertEqual(r["affine_batch"]["phases"]["step"], 3)

    def test_deterministic_discovery_random_validation(self):
        with mock.patch("secrets.randbelow", side_effect=AssertionError):
            r = verify_c(ledger(), "ledger", unwind=0, discovery="deterministic", batch="random")
        self.assertEqual(r["verdict"], "PROBABLY_VALID")
        self.assertEqual(r["induction"][0]["discovery"]["method"], "deterministic")


class RoutingTests(TestCase):
    def test_calibration_and_small_legacy_case(self):
        self.assertEqual(planner(1, {}, {}, 44, 200)["price"], calibrate()["coefficient"])
        r = verify_c(prefixes(64))
        self.assertEqual(r["verdict"], "VALID")
        self.assertEqual(r["zero_routes"], {"exact-affine": 64})
        bad = verify_c(prefixes(64, 31), timeout_ms=500)
        self.assertEqual(bad["verdict"], "FAIL")
        self.assertEqual(bad["zero_routes"], {"exact-affine": 63})

    def test_bypass_is_justified(self):
        src = family(96)
        a = verify_c(src, "ledger", unwind=0)
        b = verify_c(src, "ledger", unwind=0, mode="exact")
        x = a["affine_batch"]["planner"]
        self.assertTrue(x["bypass"])
        self.assertGreater(x["work_floor"], x["cutoff"])
        self.assertLessEqual(x["work_floor"], b["affine_batch"]["exact_work"])
        self.assertEqual(a["verdict"], "PROBABLY_VALID")
        self.assertEqual(b["verdict"], "VALID")

    def test_overlap_and_cancellation_never_inflate_lower_bound(self):
        rng = random.Random(710)
        for _ in range(100):
            g = Graph()
            ids = [g.var(str(i), "u").ref for i in range(8)] + [g.zero, g.one]
            for _ in range(72):
                op = rng.choice("+-*")
                a = rng.choice(ids)
                b = g.num(rng.randrange(-3, 4)) if op == "*" else rng.choice(ids)
                ids.append(g.node(op, a, b))
            ids.extend([g.node("-", ids[-1], ids[-1]), g.node("*", g.zero, ids[-1])])
            graph = cone(g, ids)
            fixed = {j: (x, g.zero, 1, 1) for j, x in enumerate(ids)}
            info = {}
            exact_rows(g, graph, {}, 200000, info, fixed)
            for cap in (0, 37, 200000):
                self.assertLessEqual(support_floor(g, graph, fixed, cap), info["exact_work"])

    def test_opaque_gate_preserves_pending_vc(self):
        r = verify_c("unsigned f(unsigned x,unsigned y){if(!x)return 0;return 7u/y;}", "f")
        self.assertEqual(r["affine_batch"]["pruned_pairs"], 1)
        self.assertEqual(r["verdict"], "FAIL")

    def test_invalid_mode(self):
        self.assertEqual(verify_c(EXAMPLE, "f", discovery="bogus")["verdict"], "UNKNOWN")
