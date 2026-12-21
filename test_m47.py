"""Tamper tests and paired semantic controls for certifiable discovery."""

import json
import secrets
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import SkipTest, TestCase, mock

from c47 import certified_cover, solve
from c47_check import Reject, difference_rows, exact_rows, random_rows, verify
from c47_ir import Circuit, components
from c47_propose import Search
from c_clang import compile_units, toolchain
from cases47 import family, fixture, matrix
from check47 import replay
from frontend import Unknown
from llvm_native import ROOT, build, execute
from verify_c import verify_c


class MatrixChecks(TestCase):
    def test_difference_identity_against_full_expansion(self):
        rng = Random(450)
        d = Circuit()
        inputs = [d.atom(0, 255) for _ in range(10)]
        pool = inputs.copy()
        rows = []
        for _ in range(150):
            a, b = rng.choices(pool, k=2)
            k = rng.choice([-7, 2, 9])
            v = d.combine(a, k, b, -1)
            pool.append(v)
            rows.append(((v, 1), (a, -k), (b, 1)))
        for limit in (0, 96):
            difference_rows(d.nodes, rows, {}, limit)
        exact_rows(d.nodes, rows)
        # Equal, nonzero residuals: the anchor must still be checked.
        wrong = [(*r, (inputs[0], 1)) for r in rows]
        for test in (exact_rows, lambda n, r: difference_rows(n, r, {})):
            with self.assertRaises(Reject):
                test(d.nodes, wrong)
            with self.assertRaises(Reject):
                test(d.nodes, rows[:-1] + wrong[-1:])

    def test_projection_joint_error_exhaustive(self):
        d = Circuit()
        a, b = d.atom(0, 9), d.atom(0, 9)
        # A rank-one incorrect matrix accepts exactly 1/8 of all 3-bit pairs.
        passed = 0
        for x in range(8):
            for y in range(8):
                with mock.patch.object(secrets, "randbits", side_effect=[x, y]):
                    try:
                        self.assertEqual(
                            random_rows(
                                d.nodes, [((a, k), (b, -k)) for k in (1, 3, 12)], Fraction(1, 8)
                            ),
                            3,
                        )
                    except Reject:
                        continue
                    passed += 1
        self.assertEqual(passed, 8)

    def test_iterative_components(self):
        graph = {i: {i + 1} for i in range(1700)}
        graph[1700] = {1699}
        parts = components(graph)
        self.assertEqual((len(parts), parts[0], parts[-1]), (1700, {0}, {1699, 1700}))


def capture(src, **kw):
    if isinstance(src, str):
        src = {"example.c": src}
    out = []

    def save(m, tr, remaining, extra, cond, claims, added, cert):
        out.extend([m, cert])

    with compile_units(src, modular=True, linked=True) as (_, ms, _):
        result = certified_cover(ms, observer=save, **kw)
    # Neither the checker nor the producer needs a live LLVM pointer.
    return result, *out


RANGE = """unsigned f(unsigned short x,unsigned short y,unsigned short a,unsigned short b) {
    if (x>y && a>b) return 73u/((x-y)+2*(a-b));
    return 0;
}"""


class CertifiedTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            prefix = tuple(toolchain()[1][:-1])
            for name in ("llvm-config-18", "llvm-link-18", "clang++-18"):
                execute([*prefix, name, "--version"], ROOT)
        except Unknown as exc:
            raise SkipTest(str(exc)) from exc
        build(prefix)

    def test_farkas_matrix_and_budget(self):
        result, m, cert = capture(RANGE)
        r = result["certificates"]
        self.assertEqual((r["baseline"], r["added"], r["checker"]["multipliers"]), (0, 1, 2))
        self.assertEqual(r["risk"], "0")
        self.assertEqual(result["verdict"], "UNKNOWN")
        for arm in "ABCD":
            d, c, _, new = solve(m, arm, "1e-17")
            self.assertEqual((cert, c), (new, {0: "farkas"}))
            self.assertLessEqual(Fraction(d["risk"]), Fraction("1e-17"))
            self.assertEqual(d["risk"] == "0", arm in "AC")

    def test_negative_or_forged_multipliers(self):
        _, m, cert = capture(RANGE)
        for weight in (0, -1, True, 3, 1 << 64):
            c = deepcopy(cert)
            c["goals"][0][4][0][1] = weight
            with self.assertRaises(Reject):
                verify(m, c)
        c = deepcopy(cert)
        c["goals"][0][4] = []
        with self.assertRaises(Reject):
            verify(m, c)
        c = deepcopy(cert)
        c["goals"][0][1] = -1
        with self.assertRaises(Reject):
            verify(m, c)

    def test_slack_is_deterministic(self):
        _, m, cert = capture(
            "unsigned f(unsigned short a,unsigned short b){if (a>=b) return 17u/(a-b);return 0;}"
        )
        self.assertFalse(cert["goals"])
        cert["goals"] = [[0, 0, 1, "interval", [[0, 1]], []]]
        with (
            mock.patch.object(secrets, "randbits", side_effect=AssertionError),
            self.assertRaisesRegex(Reject, "slack"),
        ):
            verify(m, cert, True)

    def test_deliberate_discovery_collision(self):
        _, m, _ = capture("unsigned f(unsigned x,unsigned y){if(x!=0)return 7u/y;return 0;}")
        with mock.patch.object(secrets, "randbits", return_value=0):
            bad = Search(m, True).propose()
        self.assertTrue(bad["goals"])
        with self.assertRaises(Reject):
            verify(m, bad)
        with (
            mock.patch.object(secrets, "randbits", side_effect=range(1, 100)),
            self.assertRaises(Reject),
        ):
            verify(m, bad, True)
        report, claims, _, _ = solve(m, "C", "0.01", bad)
        self.assertFalse(report["accepted"])
        self.assertFalse(claims)

    def test_no_draws_in_A_and_distinct_draws_in_D(self):
        _, m, _ = capture(RANGE)
        with mock.patch.object(secrets, "randbits", side_effect=AssertionError):
            solve(m, "A", "0.01")
        with mock.patch.object(secrets, "randbits", wraps=secrets.randbits) as fn:
            solve(m, "D", "0.01")
        self.assertEqual(
            [args.args[0] for args in fn.call_args_list], [61] * m.dag.natoms + [7] * m.dag.natoms
        )

    def test_wrapping_and_truncation(self):
        src = """unsigned f(unsigned a,unsigned b,unsigned long x){
          unsigned z=0;
          if (a>0) z+=1u/(a+1u);
          if (x!=0) z+=1u/(unsigned)x;
          if (a>b) z+=1u/(2u*(a-b));
          if (a>=b) z+=1u/(a-b);
          return z;
        }"""
        r, m, c = capture(src)
        self.assertEqual((r["sites"], r["certified"]), (4, 0))
        self.assertFalse(verify(m, c)[0])

    def test_signed_strict_and_false_arm(self):
        src = """unsigned f(int x,int y){
          if (x<=y) return 0;
          return 1u/((unsigned)x-(unsigned)y);
        }"""
        _, m, c = capture(src)
        self.assertEqual(len(verify(m, c)[0]), 1)
        _, m, c = capture(src.replace("x<=y", "x<y"))
        self.assertFalse(verify(m, c)[0])

    def test_context_coverage_and_entry(self):
        r, m, c = capture(fixture(), world="open")
        self.assertEqual((r["sites"], r["certified"]), (3, 2))
        self.assertIn("external", m.status.values())
        rejected = next(k for k, v in m.status.items() if v == "external")
        c["parameters"].append(rejected)
        with self.assertRaises(Reject):
            verify(m, c)
        r, m, c = capture(fixture(), world="executable")
        self.assertEqual(r["certified"], 3)
        self.assertEqual(m.stats["recursive_scc"], 2)
        self.assertEqual(verify(m, c)[1]["call_edges"], 4)
        c["goals"] = c["goals"][:1]
        with self.assertRaisesRegex(Reject, "uncovered"):
            verify(m, c)

    def test_mutual_recursion_and_bad_root(self):
        src = """static unsigned b(unsigned x,unsigned n);
        static unsigned a(unsigned x,unsigned n){if(n)return b(x,n-1);return 1u/x;}
        static unsigned b(unsigned x,unsigned n){return a(x,n);}
        unsigned f(void){return a(7,9);}"""
        result, m, cert = capture(src)
        self.assertEqual(
            (m.stats["recursive_scc"], result["certified"], len(cert["parameters"])), (1, 1, 2)
        )
        result, _, _ = capture(src + "unsigned bad(void){return b(0,2);}")
        self.assertEqual(result["certified"], 0)

    def test_escaped_pointer_is_open(self):
        r, m, c = capture(
            """static unsigned f(unsigned x){return 5/x;}
         unsigned (*ptr)(unsigned)=f;
         int main(void){return f(3)+ptr(0);}""",
            world="executable",
        )
        self.assertEqual(r["certified"], 0)
        self.assertIn("escape", m.status.values())
        self.assertGreater(m.stats["indirect"], 0)
        self.assertFalse(verify(m, c)[0])

    def test_prefix_equivalences_and_mutation(self):
        for broken in (False, True):
            result, m, c = capture(family(32, broken))
            self.assertEqual(result["certified"], 32 - int(broken))
            self.assertGreater(m.stats["return_instantiations"], 0)
            self.assertLessEqual(verify(m, c)[1]["checker_cells"], 8)
            a = Search(m, False)
            b = Search(m, True)
            self.assertEqual(a.propose(), b.propose())
            self.assertGreater(a.stats["summary_cells"], b.stats["summary_cells"])

    def test_export_replay_rebind(self):
        options = {"frontend": "llvm", "context": "certified", "arm": "C"}
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "proof.json"
            self.assertEqual(verify_c(RANGE, emit_certificate=p, **options)["certified"], 1)
            cert = json.loads(p.read_text())
            with mock.patch.object(Search, "propose", side_effect=AssertionError):
                d = verify_c(RANGE, check_certificate=p, **options)
                self.assertTrue(d["certificates"]["replay"])
                self.assertEqual(d["certified"], 1)
                bad = verify_c(RANGE.replace("73u", "71u"), check_certificate=p, **options)
                self.assertFalse(bad["certificates"]["accepted"])
            cert["world"] = "executable"
            p.write_text(json.dumps(cert))
            self.assertFalse(
                verify_c(RANGE, check_certificate=p, **options)["certificates"]["accepted"]
            )

    def test_invalid_cli_combinations(self):
        self.assertIn("require", verify_c(RANGE, arm="D")["reason"])
        r = verify_c(RANGE, frontend="llvm", context="certified", world="executable")
        self.assertIn("main", r["reason"])

    def test_standalone_needs_no_previous_solver(self):
        src = fixture()
        _, _, cert = capture(src, world="executable")
        with (
            mock.patch.object(Search, "propose", side_effect=AssertionError),
            mock.patch("c47.modular_cover", side_effect=AssertionError),
            mock.patch.object(secrets, "randbits", side_effect=AssertionError),
        ):
            r = replay(src, cert, world="executable")
        self.assertEqual((len(r["sites"]), r["certificate_error_upper"]), (3, "0"))
        with self.assertRaises(Reject):
            replay(src, cert, world="open")

    def test_shared_matrix_cannot_use_one_multiplier_for_all(self):
        r, m, c = capture(matrix(5, 5))
        self.assertEqual(r["certified"], 20)
        self.assertEqual(r["certificates"]["checker"]["multipliers"], 40)
        self.assertEqual(len({g.rows for g in m.goals}), 1)
        self.assertEqual(len({tuple(map(tuple, g[4])) for g in c["goals"]}), 20)
        c["goals"][-1][4] = c["goals"][0][4]
        with self.assertRaises(Reject):
            verify(m, c)
        self.assertEqual(capture(matrix(5, 5, True))[0]["certified"], 19)

    def test_replay_is_independent_of_caller_materialization_order(self):
        src = {
            "order.c": """static unsigned f(unsigned v){return 3/v;}
          unsigned first(void){return f(9);}
          unsigned second(unsigned x){if(x==0)return 0;return f(x)+45/x;}
          unsigned third(void){return f(7);}"""
        }
        _, _, a = capture(src, scan="full")
        _, _, b = capture(src, scan="indexed")
        self.assertEqual(a, b)
        self.assertEqual(replay(src, a)["certificate"], "ACCEPTED")
