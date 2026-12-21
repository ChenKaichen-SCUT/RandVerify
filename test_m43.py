"""Relational cutpoints, summary specialization, Clang and local LLVM certificates."""

from fractions import Fraction
from pathlib import Path
from unittest import SkipTest, TestCase, mock

from bench_summary43 import repeated
from c_clang import toolchain, version
from c_llvm import cover
from frontend import Unknown
from verify_c import verify_c

EX = Path(__file__).resolve().parent / "examples" / "c" / "m43"


class RelationTests(TestCase):
    def test_affine_requires_relations(self):
        src = "unsigned f(unsigned x,unsigned n){unsigned y=3*x+7;while(n){x++; y+=3u;--n;}return 1u/(y-3*x);}"
        a = verify_c(src, "f", unwind=0)
        self.assertEqual(a["verdict"], "VALID")
        self.assertIn(("affine", "x", "y", 1, 3), a["induction"][0]["relations"])
        self.assertEqual(verify_c(src, "f", unwind=0, relations=False)["verdict"], "UNKNOWN")
        fault = verify_c(src.replace("+=3u", "+=2u"), "f")
        self.assertEqual(fault["verdict"], "FAIL")
        self.assertEqual(fault["counterexample"]["inputs"]["n"], 7)

    def test_noninvertible_step(self):
        src = (
            "unsigned f(unsigned n){unsigned x=0,y=0;while(n){x+=2;y+=4;--n;}return 1u/(y-2*x+7u);}"
        )
        r = verify_c(src, "f", unwind=0)
        self.assertEqual(r["verdict"], "VALID")
        self.assertIn(("affine", "x", "y", 2, 4), r["induction"][0]["relations"])

    def test_relations_on_all_back_edges(self):
        src = "unsigned f(unsigned n){unsigned x=0,y=1;while(n){--n; x++; if(!n)continue; y++;} return 1u/(y-x);}"
        r = verify_c(src, "f")
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["counterexample"]["inputs"]["n"], 1)
        self.assertEqual(r["attempts"][-1]["loops"], "bounded")

    def test_narrow_truncation_invalidates_word_relation(self):
        body = "unsigned f(unsigned n){unsigned char v=255; unsigned i=0;while(i<n){v++;++i;} return 1u/v;}"
        r = verify_c(body, "f")
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["counterexample"]["inputs"]["n"], 1)

    def test_inequality_sum(self):
        src = """extern unsigned char __VERIFIER_nondet_uchar(void);
        unsigned f(unsigned char n){
            unsigned i=0,s=0; unsigned char v=0;
            while(i<n){v=__VERIFIER_nondet_uchar(); s+=v; i++;}
            return 10u/(65026u-s);
        }"""
        r = verify_c(src, "f", unwind=0)
        self.assertEqual(r["verdict"], "VALID")
        self.assertIn(("scaled_le", "s", "i", 255), r["induction"][0]["relations"])
        self.assertEqual(verify_c(src, "f", relations=False, unwind=0)["verdict"], "UNKNOWN")

    def test_signed_ub_is_not_discharged_by_a_relation(self):
        src = "int f(int x,unsigned n){int y=x;while(n){--n; x++; y++;} return 5;}"
        self.assertEqual(verify_c(src, "f", unwind=1)["verdict"], "UNKNOWN")

    def test_wide_typedef_cannot_be_used_as_word(self):
        src = "typedef unsigned long Big; typedef Big B; int f(int x){B n=x; return 7/n;}"
        self.assertEqual(verify_c(src, "f")["verdict"], "UNKNOWN")


class SummaryTests(TestCase):
    def test_universal_once(self):
        src = (EX / "usage.c").read_text(encoding="utf-8")
        for mode in ("adaptive", "exact"):
            r = verify_c(src, "total", mode=mode)
            self.assertEqual(r["verdict"], "VALID")
            self.assertEqual(r["summaries"]["adjust"]["reuses"], 1)
            self.assertEqual(r["summaries"]["adjust"]["universal_zero"], 1)
            self.assertEqual(verify_c(src, "total", summaries=False)["obligations"]["zero"], 2)

    def test_no_assumptions_leak(self):
        src = """unsigned h(unsigned x){return 1u/x;}
        unsigned f(unsigned x,unsigned y){
            if(!x)return 1u;
            unsigned a=h(x);
            return a+h(y);
        }"""
        for summaries in [False, True]:
            r = verify_c(src, "f", summaries=summaries)
            self.assertEqual(r["verdict"], "FAIL")
            self.assertNotEqual(r["counterexample"]["inputs"]["x"], 0)
            self.assertEqual(r["counterexample"]["inputs"]["y"], 0)
        self.assertEqual(r["summaries"]["h"]["residual"], 1)
        self.assertIn("fully inlined", r["counterexample"]["replay"])
        self.assertEqual(verify_c(src.replace("!x", "!x || !y"), "f")["verdict"], "VALID")

    def test_return_dag_and_conversion(self):
        src = """unsigned h(unsigned char d){if(d)return 1;return 0;}
        unsigned f(unsigned x){return h(1u)/h(x);}"""
        r = verify_c(src, "f")
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["counterexample"]["inputs"]["x"] % 256, 0)

    def test_exclude_nondeterminism_and_borrowed_values(self):
        for decl, call in [
            (
                "extern unsigned nondet_uint(void); unsigned h(unsigned x){return nondet_uint();}",
                "h(x)",
            ),
            ("unsigned h(unsigned *p){return *p;}", "h(&x)"),
        ]:
            r = verify_c(decl + f"unsigned f(unsigned x){{return {call}+{call};}}", "f")
            self.assertEqual(r["verdict"], "VALID")
            self.assertEqual(r["summaries"], {})

    def test_repeat_risk_charged_once(self):
        src = repeated(6, 8)
        r = verify_c(src, delta="1e-20")
        self.assertEqual(r["verdict"], "PROBABLY_VALID")
        report = r["summaries"]["fee"]
        self.assertEqual(report["universal"], {"pit-residue": 1})
        self.assertEqual(report["calls"], 6)
        self.assertLessEqual(
            Fraction(report["residue"]["joint_bound"]), Fraction(report["per_batch"])
        )
        self.assertLessEqual(2 * Fraction(report["per_batch"]), Fraction(r["per_batch"]))
        self.assertLessEqual(9 * Fraction(r["per_batch"]), Fraction(r["delta"]))
        with mock.patch("secrets.randbits", side_effect=AssertionError):
            self.assertEqual(verify_c(src, mode="exact")["verdict"], "VALID")

    def test_summary_signed_conditions(self):
        src = "int h(int x){return x+1;} int f(int x){return h(x) ? h(0) : 0;}"
        self.assertEqual(verify_c(src, "f")["verdict"], "UNKNOWN")
        self.assertEqual(verify_c(src.replace("h(x) ?", "h(x&255) ?"), "f")["verdict"], "VALID")


class LLVMTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import llvmlite.binding as llvm
        except ImportError as exc:
            raise SkipTest("llvmlite optional") from exc
        cls.llvm = llvm

    def check_ir(self, ir):
        with self.llvm.parse_assembly(ir) as mod:
            mod.verify()
            r = cover([mod])
        self.assertEqual(r["verdict"], "UNKNOWN")
        return r

    def test_true_and_false_edges(self):
        text = """define i32 @f(i32 %x){
            %c=icmp ne i32 %x,0
            br i1 %c, label %yes, label %no
        yes:
            %y=udiv i32 5,%x
            ret i32 %y
        no:
            ret i32 0
        }"""
        self.assertEqual(self.check_ir(text)["variable_routes"], {"guard": 1})
        self.assertEqual(self.check_ir(text.replace("icmp ne", "icmp eq"))["certified"], 0)

    def test_guard_not_imported_at_join(self):
        text = """define i32 @f(i32 %x){
            %c=icmp ne i32 %x,0
            br i1 %c, label %yes, label %no
        yes:
            br label %done
        no:
            br label %done
        done:
            %y=urem i32 7,%x
            ret i32 %y
        }"""
        self.assertEqual(self.check_ir(text)["certified"], 0)

    def test_wide_low_bits_and_constants(self):
        r = self.check_ir("""define i64 @f(i64 %x){
            %p=mul i64 %x,%x
            %q=add i64 %p,1
            %a=udiv i64 1, %q
            %b=urem i64 %a,4294967296
            ret i64 %b
        }""")
        self.assertEqual(r["certified"], 2)
        self.assertEqual(r["variable_routes"], {"residue": 1})

    def test_never_truncate_nonzero_guard(self):
        text = """define i64 @f(i64 %x){
            %c=icmp ne i64 %x,0
            br i1 %c, label %yes, label %no
        yes:
            %d=sub i64 %x,4294967296
            %y=udiv i64 7,%d
            ret i64 %y
        no:
            ret i64 0
        }"""
        self.assertEqual(self.check_ir(text)["certified"], 0)

    def test_no_divisions(self):
        r = self.check_ir("define i32 @g(){ret i32 7}")
        self.assertIsNone(r["rho"])
        self.assertIsNone(r["rho_variable"])


class ClangTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from llvmlite import binding

            cls.llvm = binding

            for cmd in toolchain():
                version(tuple(cmd))
        except (ImportError, Unknown, OSError) as e:
            raise SkipTest("requires optional Clang, opt and llvmlite") from e

    def test_cpp_and_cfg(self):
        src = {"affine.c": (EX / "affine.c").read_text(encoding="utf-8")}
        r = verify_c(src, "compute", frontend="clang", unwind=0)
        self.assertEqual(r["verdict"], "VALID")
        self.assertGreater(r["compiler"]["cfg"]["blocks"], 1)
        r = verify_c(src, "compute", defines=["BROKEN"], frontend="clang")
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["counterexample"]["inputs"]["n"], 7)
        self.assertEqual(r["counterexample"]["file"], "affine.c")

    def test_clang_rejects_type_errors(self):
        r = verify_c("int f(void){int x;int x;return 1;}", "f", frontend="clang")
        self.assertEqual(r["verdict"], "UNKNOWN")
        self.assertIn("compiler rejected", r["reason"])

    def test_reach_not_division(self):
        s = "extern void reach_error(void); int main(void){reach_error();return 0;}"
        r = verify_c(s, frontend="clang", property_kind="unreach-call", data_model="ILP32")
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["counterexample"]["kind"], "reach")
        self.assertNotIn("denominator", r["counterexample"])
        wrong = s.replace("int main", "void __VERIFIER_assert(int x){reach_error();} int main")
        self.assertEqual(
            verify_c(wrong, frontend="clang", property_kind="unreach-call")["verdict"], "UNKNOWN"
        )

    def test_ir_is_partial_even_after_source_folding(self):
        r = verify_c("int f(int x){return 3/0;}", frontend="llvm")
        self.assertEqual(r["verdict"], "UNKNOWN")
        self.assertIn("scope", r)

    def test_llvm_positive_control(self):
        data = repeated(2, 8)
        a = verify_c(data, frontend="llvm")
        b = verify_c(data, frontend="llvm", mode="exact")
        self.assertEqual(a["random_attempted"], 1)
        self.assertEqual(a["random_certified"], 1)
        self.assertEqual(a["variable_routes"], {"pit-residue": 1})
        self.assertEqual(b["variable_routes"], {"sparse-residue": 1})
        self.assertEqual(a["sites"], 1)
        self.assertEqual(a["verdict"], "UNKNOWN")
