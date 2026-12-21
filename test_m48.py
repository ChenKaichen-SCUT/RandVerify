"""Differential, corruption and LLVM coverage controls for M4.8."""

from copy import deepcopy
from fractions import Fraction
from random import Random
from types import SimpleNamespace
from unittest import SkipTest, TestCase, mock

from bench_rows48 import mixed, scenarios
from c47_check import Reject, difference_rows, exact_rows, verify
from c47_ir import Circuit, Goal
from c47_propose import Search
from c48 import structured_cover
from c48_points import PointerGraph
from c_clang import compile_units, toolchain
from cases47 import fixture
from check48 import replay
from frontend import Unknown
from llvm_native import ROOT, build, execute
from session48 import Session


class Rows(TestCase):
    def test_adaptive_only_projects_unchecked_rows_and_dependent_contracts(self):
        d = Circuit()
        args = [d.atom(0, 255) for _ in range(64)]
        left = right = 0
        for a, b in zip(args, reversed(args), strict=True):
            left = d.combine(left, 1, a, 1)
            right = d.combine(right, 1, b, 1)
        goals = [
            Goal(32, (d.combine(left, k),), (), (d.combine(right, k),), None) for k in range(2, 34)
        ]
        goals.extend([Goal(32, (), (), (), 0), Goal(32, (), (), (), 1)])
        m = SimpleNamespace(
            dag=d,
            digest="fixture",
            world="open",
            rules={0: [0], 1: [31]},
            labels=[None, None],
            sites={j: j for j in range(34)},
            goals=goals,
        )
        cert = {
            "format": "rv47.1",
            "ir": "fixture",
            "world": "open",
            "parameters": [0, 1],
            "goals": [[i, 0, 1, "transfer", 0] for i in range(32)],
        }
        with mock.patch("secrets.randbits", return_value=1) as sample:
            proved, stats, risk, risky = verify(m, cert, adaptive=True)
        self.assertEqual(len(proved), 34)
        self.assertEqual(sample.call_count, 64)
        self.assertLessEqual(Fraction(risk), Fraction("1e-12"))
        k = stats["checked_rows"]
        self.assertGreater(k, 0)
        self.assertEqual(k + stats["projected_rows"], 32)
        self.assertEqual(risky, set(range(k, 32)) | {33})
        bad = deepcopy(cert)
        bad["goals"][-1][2] = -1
        with (
            mock.patch("secrets.randbits", return_value=1),
            self.assertRaisesRegex(Reject, "projected"),
        ):
            verify(m, bad, adaptive=True)
        bad = deepcopy(cert)
        bad["goals"][0][2] = -1
        with mock.patch("secrets.randbits", side_effect=AssertionError), self.assertRaises(Reject):
            verify(m, bad, adaptive=True)
        cert["goals"] = cert["goals"][:1]
        cert["parameters"] = [0]
        with mock.patch("secrets.randbits", side_effect=AssertionError):
            _, stats, risk, risky = verify(m, cert, adaptive=True)
            self.assertEqual((stats["checked_rows"], risk, risky), (1, "0", set()))

    def test_one_outlier_does_not_poison_tail(self):
        with mock.patch("c47_check.exact_rows", side_effect=AssertionError):
            for _, label, nodes, rows in scenarios():
                stats = {}
                difference_rows(nodes, iter(rows), stats)
                self.assertEqual(stats["checked_rows"], len(rows))
                self.assertEqual(stats.get("local_rows", 0), int(label == "outlier"))
                self.assertNotIn("full_expansion", stats)
                self.assertEqual(bool(stats["reordered_rows"]), label == "alternating")

    def test_bad_anchor_outlier_or_successor(self):
        nodes, rows = mixed(128)
        for j in (0, 63, 64, 65, -1):
            bad = rows.copy()
            bad[j] = (*bad[j], (1, -1))
            with self.assertRaises(Reject):
                difference_rows(nodes, bad, {})
            with self.assertRaises(Reject):
                exact_rows(nodes, bad)

    def test_exact_boundary(self):
        d = Circuit()
        a = d.atom(0, 1)
        x = a
        for _ in range(96):
            x = d.combine(x, 1, a, 1)
        for limit in (0, 95, 96):
            stats = {}
            difference_rows(d.nodes, [((x, 1), (a, -97))], stats, limit)
            self.assertEqual(stats.get("fallback_rows", 0), int(limit < 96))
            self.assertEqual(stats["difference_steps"], limit)
        with self.assertRaises(Reject):
            difference_rows(d.nodes, [], {}, -1)

    def test_signed_disjoint_fragments(self):
        d = Circuit()
        a, b, c, e = [d.atom(0, 5) for _ in range(4)]
        x, y = d.combine(a, 1, b, 1), d.combine(c, 1, e, 1)
        s = ((x, 1), (a, -1), (b, -1), (y, 1), (c, -1), (e, -1))
        other = tuple((i, k * (-5 if i in (x, a, b) else 17)) for i, k in s)
        stats = {}
        difference_rows(d.nodes, [s, other], stats, limit=0)
        self.assertEqual((stats["fragment_hits"], stats["fragment_cache"]), (2, 2))
        with self.assertRaises(Reject):
            difference_rows(d.nodes, [s, (*other, (e, 1))], {}, limit=0)

    def test_differential_interleaving_and_sparsity(self):
        rng = Random(48)
        for _ in range(12):
            d = Circuit()
            pool = [d.atom(0, 10) for _ in range(12)]
            rows = []
            for _ in range(60):
                a, b = rng.choices(pool, k=2)
                p, q = rng.choices([-9, -1, 0, 2, 7], k=2)
                x = d.combine(a, p, b, q)
                pool.append(x)
                rows.append(((x, 1), (a, -p), (b, -q)))
            rng.shuffle(rows)
            exact_rows(d.nodes, rows)
            for limit in (0, 1, 7, 96):
                difference_rows(d.nodes, rows, {}, limit)
            j = rng.randrange(len(rows))
            rows[j] = (*rows[j], (rng.randrange(1, 13), 1))
            with self.assertRaises(Reject):
                exact_rows(d.nodes, rows)
            for limit in (0, 1, 7, 96):
                with self.assertRaises(Reject):
                    difference_rows(d.nodes, rows, {}, limit)

    def test_fixed_projection_collision_is_not_a_proof(self):
        # E labels the first two atoms 3 and 11. 11x and 3y collide.
        d = Circuit()
        x, y = d.atom(0, 9), d.atom(0, 9)
        t, r = d.combine(x, 11), d.combine(y, 3)
        m = SimpleNamespace(
            dag=d,
            digest="fixture",
            world="open",
            rules={},
            labels=[],
            sites={0: 0},
            goals=[Goal(32, (t,), (), (r,), None)],
        )
        with mock.patch("secrets.randbits", side_effect=AssertionError):
            cert = Search(m, False, fixed=True).propose()
            self.assertTrue(cert["goals"])
            with self.assertRaises(Reject):
                verify(m, cert)
            self.assertFalse(Search(m, False).propose()["goals"])


SOURCE = (ROOT / "examples/c/m48/dispatch.c").read_text(encoding="utf8")
PAIR = """typedef unsigned (*op)(unsigned);
static unsigned a(unsigned x){return 9/x;}
static unsigned b(unsigned x){return 7%x;}
"""


def units(src=SOURCE):
    return compile_units({"dispatch.c": src}, modular=True, linked=True)


def capture(ms, **kwargs):
    out = []

    def save(m, tr, labels, cert, claims):
        out.append(cert)

    d = structured_cover(ms, observer=save, explain=True, **kwargs)
    return d, out[0]


class Structured(TestCase):
    def test_incremental_header_change_revokes_callee_contract(self):
        files = fixture()
        files["config.h"] = "#define Q 7\n"
        files["driver.c"] = '#include "config.h"\n' + files["driver.c"].replace(
            "quanta(7,", "quanta(Q,"
        )
        session = Session()

        def step(proved, hits, native, reused, world="executable"):
            d = session.verify(files, world=world, explain=True)
            self.assertEqual(d["certified"], proved)
            self.assertEqual(d["compiler"]["unit_hits"], hits)
            self.assertEqual(d["compiler"]["native_hit"], native)
            self.assertEqual(d["structured"]["replay"], reused)
            self.assertEqual(d["certificate_error_upper"], "0")

        step(3, 0, False, False)
        step(3, 2, True, True)
        step(2, 2, True, False, "open")
        step(3, 2, True, False)
        files["config.h"] = "#define Q 0\n"
        step(2, 1, False, False)
        files["config.h"] = "#define Q 7\n"
        step(3, 2, False, False)

    @classmethod
    def setUpClass(cls):
        try:
            prefix = tuple(toolchain()[1][:-1])
            for name in ("llvm-config-18", "llvm-link-18", "clang++-18"):
                execute([*prefix, name, "--version"], ROOT)
        except Unknown as exc:
            raise SkipTest(str(exc)) from exc
        build(prefix)

    def test_early_only_and_no_search_replay(self):
        with units() as (_, ms, _), mock.patch("c48.finish_modular", side_effect=AssertionError):
            d, cert = capture(ms)
            self.assertEqual(d["structured"]["sites"], ["early"] * 4)
            self.assertEqual(d["verdict"], "UNKNOWN")
            self.assertEqual(d["structured"]["model"]["resolved_indirect"], 2)
            self.assertEqual(d["structured"]["residual_nodes"], 0)
            for arm in "ABCDE":
                r, proof = capture(ms, arm=arm, scan="full")
                self.assertEqual(proof, cert)
                self.assertEqual(Fraction(r["certificate_error_upper"]) == 0, arm in "ACE")
            with (
                mock.patch("c48.Search", side_effect=AssertionError),
                mock.patch.object(PointerGraph, "propose", side_effect=AssertionError),
                mock.patch("secrets.randbits", side_effect=AssertionError),
            ):
                self.assertEqual(len(replay(ms[0], cert)["sites"]), 4)
                self.assertEqual(structured_cover(ms, provided=cert)["certified"], 4)

    def test_missing_pointer_destination_or_context(self):
        with units() as (_, ms, _):
            _, proof = capture(ms)
            c = deepcopy(proof)
            next(s for _, s in c["targets"] if len(s) > 1).pop()
            with self.assertRaisesRegex(Reject, "uncovered pointer flow"):
                replay(ms[0], c)
            c = deepcopy(proof)
            c["targets"].pop()
            with self.assertRaisesRegex(Reject, "missing pointer"):
                replay(ms[0], c)
            c = deepcopy(proof)
            c["targets"][0][1] = c["targets"][1][1]
            with self.assertRaisesRegex(Reject, "wrong function seed"):
                replay(ms[0], c)
            c = deepcopy(proof)
            c["proof"]["goals"].pop()
            with self.assertRaisesRegex(Reject, "uncovered caller"):
                structured_cover(ms, provided=c)
            for key in ("world", "ir"):
                c = deepcopy(proof)
                c["proof"][key] = "mismatch"
                with self.assertRaisesRegex(Reject, "program or scope"):
                    replay(ms[0], c)

    def test_residual_retains_only_missing(self):
        src = (
            SOURCE
            + "unsigned unguarded(unsigned x){ return 3/x; }\nunsigned k(unsigned x){return x/3;}\n"
        )
        with units(src) as (_, ms, _):
            d, cert = capture(ms)
            r = d["structured"]
            self.assertEqual(
                (d["certified"], d["sites"], r["early"], r["residual_sites"]), (5, 6, 4, 1)
            )
            self.assertEqual(r["sites"].count("unknown"), 1)
            full, other = capture(ms, scan="full", solve_all=True)
            self.assertEqual(cert, other)
            self.assertEqual(full["structured"]["residual_sites"], 5)
            self.assertEqual(full["structured"]["sites"], r["sites"])

    def test_retry_only_generated_claims(self):
        with units() as (_, ms, _):
            _, cert = capture(ms)
            bad = deepcopy(cert["proof"])
            bad["goals"][0][2] = 0
            with mock.patch.object(Search, "propose", side_effect=[bad, cert["proof"]]):
                d = structured_cover(ms)
                self.assertEqual(d["certified"], 4)
                self.assertEqual([a["arm"] for a in d["structured"]["attempts"]], ["C", "A"])
            with mock.patch.object(Search, "propose", return_value=bad):
                r = structured_cover(ms)["structured"]
                self.assertFalse(r["accepted"])
                self.assertEqual((r["early"], r["residual_sites"]), (0, 4))

    def test_phi_select_and_direct_bad_context(self):
        for assignment in ("op p=j?a:b;", "op p; if(j) p=a; else p=b;"):
            src = PAIR + "unsigned f(unsigned j){" + assignment + "return p(3)+a(0);}"
            with units(src) as (_, ms, _):
                d, cert = capture(ms)
                self.assertEqual((d["sites"], d["certified"]), (2, 1))
                self.assertEqual(len(replay(ms[0], cert)["sites"]), 1)
                self.assertEqual(d["structured"]["model"]["resolved_indirect"], 1)

    def test_slot_store_enumeration_and_escape(self):
        base = PAIR + "static op slot=a; unsigned f(void){return slot(7);} "
        for extra, expected in [
            ("void set(void){slot=b;}", 2),
            ("void set(op v){slot=v;}", 0),
            ("op *leak(void){return &slot;}", 0),
            ("op leak(void){return a;}", 0),
            ("void set(void){slot=b;} unsigned alt(void){return slot(0);}", 0),
        ]:
            with self.subTest(extra=extra), units(base + extra) as (_, ms, _):
                d, _ = capture(ms)
                self.assertEqual(d["certified"], expected)

    def test_public_wrapper_and_external_transfer(self):
        for extra in (
            "unsigned wrap(op p){return p(7);} unsigned use(void){return wrap(a);}",
            "extern unsigned send(op); unsigned use(void){return send(a);}",
            "unsigned use(unsigned j, op z){op p=j?a:z;return p(5);}",
        ):
            with units(PAIR + extra) as (_, ms, _):
                d, _ = capture(ms)
                self.assertEqual(d["certified"], 0)

    def test_legacy_loop_memory_residual(self):
        src = {
            name: (ROOT / "examples/c/m46" / name).read_text(encoding="utf8")
            for name in ("modular.c", "loop.c")
        }
        with compile_units(src, modular=True, linked=True) as (_, ms, _):
            d, _ = capture(ms)
            self.assertEqual(d["structured"]["residual_proved"], 5)
            self.assertEqual(d["certified"], d["sites"])
