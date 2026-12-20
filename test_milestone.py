"""Semantic routing, simultaneous error control and external integration tests."""
from fractions import Fraction
from itertools import product
from pathlib import Path
from unittest import TestCase, mock, skipUnless
import importlib.util
import json
import subprocess
import sys

import cases
from dafny_export import method
from engine import exact, replay
from frontend import Program, Unknown
from hybrid import allocation, probability, verify_vcs
from milestone import mixed, native
from test_verifier import trusted_function

ROOT = Path(__file__).resolve().parent
MIX = mixed(2)


class Guarantees(TestCase):
    def test_global_accounting(self):
        p = Program(MIX)
        for delta in ("1e-28", ".001", "1/3", "0.999"):
            out = verify_vcs(p, delta, explain=True)
            self.assertEqual(out["plan"], {"identity": 3, "sparse": 1, "smt": 1})
            self.assertEqual(out["smt_conditions"], 2)
            self.assertEqual(out["refined"], 1)
            self.assertEqual(out["verdict"], "PROBABLY_VALID")
            self.assertEqual(out["discharged"], {"PROBABLY_VALID": 2, "VALID_SPARSE": 1, "VALID_SMT": 2})
            allocated = sum(Fraction(c.get("allocated_upper", 0)) for c in out["conditions"])
            self.assertEqual(allocated, Fraction(out["error_upper"]))
            self.assertLessEqual(allocated, Fraction(delta))

    def test_exact_control_never_draws(self):
        with mock.patch("secrets.randbits", side_effect=AssertionError):
            out = verify_vcs(Program(MIX), deterministic=True)
            self.assertEqual((out["verdict"], out["error_upper"]), ("VALID", "0"))
            self.assertEqual(verify_vcs(Program(cases.overlap(8)))["verdict"], "VALID")

    def test_shared_sample_finite_experiment(self):
        # Exactly enumerate the entire probability space for two correlated VCs.
        p = Program("def verify(x: int):\n    assert x == 0\n    assert x - 1 == 0")
        width, degrees, bound = allocation(p, p.obligations, Fraction(1, 2))
        self.assertEqual((width, degrees, bound), (2, [1, 1], Fraction(1, 2)))
        for x in range(1 << width):
            with mock.patch("secrets.randbits", return_value=x):
                self.assertEqual(verify_vcs(p, "1/2")["verdict"], "FAIL")
        single = Program("def verify(x: int): assert x == 0")
        results = []
        for x in range(4):
            with mock.patch("secrets.randbits", return_value=x):
                results.append(verify_vcs(single, "1/4")["verdict"])
        self.assertEqual(results.count("PROBABLY_VALID"), 1)
        self.assertEqual(results.count("FAIL"), 3)

    def test_invalid_probability_fail_closed(self):
        p = Program(cases.router(1))
        for v in ("0", "1", "-.1", "nan", "1/0", "1e-2000", "1e-10000000", ""):
            self.assertEqual(verify_vcs(p, v)["verdict"], "UNKNOWN")
        self.assertEqual(probability("1e-100"), Fraction(1, 10**100))

    def test_counterexample_and_exact_refinement(self):
        for n, src in [("rare64", cases.rare(64)), ("mixed16_fault", mixed(2, True))]:
            p = Program(src)
            r = verify_vcs(p, explain=True)
            self.assertEqual(r["verdict"], "FAIL")
            self.assertTrue(native(p, n, src, r))
            self.assertNotIn("error_upper", r)

    def test_unreachable_predicates_and_smaller_slice(self):
        p = Program("""def verify(a: int, b: int):
    k = (a+b)*(a-b)
    assert k == a*a-b*b
    if a < 0:
        if a >= 0:
            assert a + 1 == a
""")
        r = verify_vcs(p)
        self.assertEqual((r["refined"], r["smt_conditions"]), (1, 1))
        self.assertLess(r["smt_nodes"], len(p.nodes))
        self.assertEqual(r["verdict"], "PROBABLY_VALID")

    def test_budget_and_solver_fail_closed(self):
        for text in [cases.network(3), cases.overlap(8), "def verify(a: int): assert a*a == a*a"]:
            r = verify_vcs(Program(text), limit=1)
            self.assertEqual(r["verdict"], "UNKNOWN")
            self.assertNotIn("error_upper", r)
        with mock.patch("hybrid.exact", return_value={"verdict": "UNKNOWN", "smt_nodes": 1,
                                                    "solver_ms": 10, "reason": "timeout"}):
            r = verify_vcs(Program(MIX))
            self.assertEqual(r["verdict"], "UNKNOWN")
            self.assertNotIn("error_upper", r)

    def test_loop_replay_against_native(self):
        text = """def verify(a: int, b: int, enabled: bool):
    for i in range(1, 7, 2):
        if enabled:
            a = a + b * i
        assert a >= 0
"""
        p = Program(text)
        self.assertEqual(len(p.obligations), 3)
        fn = trusted_function(text, "verify")
        for a, b, flag in product(range(-3, 4), range(-3, 4), [False, True]):
            try:
                fn(a, b, flag)
            except AssertionError:
                failed = True
            else:
                failed = False
            self.assertEqual(replay(p, [a,b], int(flag)) is not None, failed)
        for src in ["for i in range(a): pass", "for i in range(0, 4, 0): pass",
                    "for i in range(3): break", "range=3\n    for i in range(3): pass"]:
            with self.assertRaises(Unknown):
                Program(f"def verify(a: int):\n    {src}\n    assert a == a")

    def test_dafny_restores_guard(self):
        p = Program("def verify(a: int):\n    if a >= 0:\n        assert a+1 > 0")
        dfy = method(p)
        self.assertIn(" >= ", dfy)
        self.assertIn(" > ", dfy)
        self.assertNotIn("assume", dfy)
        self.assertEqual(dfy.count("assert "), 1)

    def test_induction_covers_all_input_sizes(self):
        p = Program((ROOT / "examples/odd_sum.py").read_text(encoding="utf-8"))
        self.assertEqual(p.induction, {"loop_line": 8, "initial": 3, "step": 5,
                                       "exit": 2, "eliminated": ["total"]})
        self.assertEqual(p.inputs, ["n", "scale", "loop#i"])
        r = verify_vcs(p, "1e-18", explain=True)
        self.assertEqual(r["discharged"], {"PROBABLY_VALID": 3, "VALID_SMT": 7})
        self.assertEqual(verify_vcs(p, deterministic=True)["verdict"], "VALID")
        self.assertEqual(exact(p)["verdict"], "VALID")

    def test_proof_gap_cannot_report_program_bug(self):
        src = (ROOT / "examples/odd_sum.py").read_text(encoding="utf-8")
        for text in (src.replace("        invariant(i <= bound)\n", ""),
                     src.replace("decreases(bound - i)", "decreases(i)"),
                     src.replace("i += 1", "i += 2"),
                     src.replace("total = 0", "total = 1")):
            p = Program(text)
            for check in (verify_vcs, exact, lambda g: verify_vcs(g, deterministic=True)):
                r = check(p)
                self.assertEqual(r["verdict"], "UNKNOWN")
                self.assertIn("vc_witness", r)
                self.assertNotIn("witness", r)
                self.assertNotIn("error_upper", r)

    def test_no_unsound_cyclic_substitution(self):
        p = Program("""def verify():
    i = 0
    j = 0
    while i < 2:
        invariant(i == j)
        invariant(j == i)
        decreases(2-i)
        i += 1
        j += 2
    assert i == j
""")
        self.assertEqual(p.induction["eliminated"], [])
        self.assertEqual(verify_vcs(p)["verdict"], "UNKNOWN")

    def test_induction_rejects_unsupported_loops(self):
        src = (ROOT / "examples/odd_sum.py").read_text(encoding="utf-8")
        for text in (src.replace("        decreases(bound - i)\n", ""),
                     src.replace("i += 1", "i = (1, 2)"),
                     src.replace("i += 1", "break"),
                     src.replace("i += 1", "while i < 2: i += 1"),
                     src.replace("i += 1", "other = i")):
            with self.assertRaises(Unknown):
                Program(text)

    def test_cli_contract_and_library(self):
        for entry, expected in (("no_overdraft","FAIL"), ("within_balance","VALID"),
                                ("conservation","PROBABLY_VALID")):
            r = subprocess.run([sys.executable, "-B", "verify.py", "examples/transfer_properties.py",
                                "--library", "examples/transfer.py", "--entry", entry, "--delta",
                                "1/1000000", "--mode", "hybrid", "--explain"],
                               cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(json.loads(r.stdout)["verdict"], expected)
            self.assertEqual(r.returncode, int(expected=="FAIL"))

    @skipUnless(importlib.util.find_spec("cvc5"), "optional cvc5")
    def test_cvc5(self):
        self.assertEqual(exact(Program(cases.router(2)), backend="cvc5")["verdict"], "VALID")
        self.assertEqual(exact(Program(cases.rare(4)), backend="cvc5")["verdict"], "FAIL")

    @skipUnless(importlib.util.find_spec("sympy"), "optional SymPy")
    def test_pinned_sympy_against_concrete_integer_execution(self):
        from sympy_case import build, native_violations
        for fault in (False, True):
            p = build(3, fault)
            for values in ([0]*9, list(range(-4,5)), [3,-1,0,0,1,2,-4,2,5]):
                actual = native_violations(3, dict(zip(p.inputs, values)), fault)
                err = replay(p, values, 0)
                self.assertEqual(actual[0] if actual else None, err.label if err else None)
            self.assertEqual(verify_vcs(p, deterministic=True)["verdict"], "FAIL" if fault else "VALID")
