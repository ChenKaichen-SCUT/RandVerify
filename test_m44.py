"""Regression, adversarial sampling, exhaustive finite oracles and SSA controls."""

from fractions import Fraction
from itertools import product
from pathlib import Path
from unittest import SkipTest, TestCase, mock

from bench_batch44 import prefixes
from bench_flow44 import backend
from c_batch import cone, reverse_check
from c_ir import Graph
from verify_c import verify_c


def guarded(d, h="x", **options):
    return verify_c(
        "unsigned f(unsigned x,unsigned y){if(!(" + h + "))return 0;return 1u/(" + d + ");}",
        "f",
        **options,
    )


class BatchTests(TestCase):
    def test_units_and_direction(self):
        for opts in ("exact", "random"):
            for h, d in [("x", "3u*x"), ("x+x", "x"), ("x-y", "5u*x-5u*y"), ("x", "0xffffffffu*x")]:
                r = guarded(d, h, batch=opts)
                self.assertEqual(r["verdict"], "VALID" if opts == "exact" else "PROBABLY_VALID")
                self.assertEqual(r["queries"], 0)
            self.assertEqual(guarded("x+x", batch=opts)["verdict"], "FAIL")
            self.assertEqual(guarded("6u*x", "3u*x", batch=opts)["verdict"], "FAIL")

    def test_branch_context_and_alias(self):
        src = "unsigned f(unsigned x,unsigned y){if(!x)return 0; if(x!=y)return 0; return 42u/(y+y+y);}"
        self.assertEqual(verify_c(src, "f")["zero_routes"], {"exact-affine": 1})
        self.assertEqual(verify_c(src.replace("x!=y", "x==y"), "f")["verdict"], "FAIL")
        r = guarded("y ? y+y+y : 7u", "x")
        self.assertEqual(r["zero_routes"], {"exact-affine": 1})
        self.assertEqual(guarded("y ? y+y+y : y", "x")["verdict"], "FAIL")

    def test_no_dropped_arm(self):
        for h, d in [("x", "x?0u:7u"), ("x", "y?x:0u"), ("x", "y?y:y+0u")]:
            self.assertEqual(guarded(d, h, batch="random")["verdict"], "FAIL")
        self.assertEqual(guarded("x ? x : 1u", "y")["verdict"], "VALID")

    def test_frozen_candidates_rejected(self):
        # Both proposal draws assign identical values to independent x,y.
        # The nonzero validation weight must expose the invented equality.
        with mock.patch("c_batch.secrets.randbits", side_effect=[9, 9, 17, 17, 1]):
            r = guarded("y", "x", batch="random")
        self.assertTrue(r["affine_batch"]["rejected"])
        self.assertEqual(r["verdict"], "FAIL")

    def test_wrong_batch_with_constant(self):
        g = Graph()
        x = g.var("x", "u").ref
        plus = g.node("+", x, g.one)
        minus = g.node("-", x, g.one)
        cone_ = cone(g, [plus, minus])
        rows = [(plus, x, 1, 1), (minus, x, 1, 1)]
        # Opposite residues cancel only when both weights coincide.
        accepted = 0
        for pair in product(range(4), repeat=2):
            with mock.patch("c_batch.secrets.randbits", side_effect=pair):
                accepted += int(reverse_check(g, cone_, rows, 2))
        self.assertEqual(accepted, 4)

    def test_good_rows_cannot_hide_one_bad_row(self):
        g = Graph()
        x, y = [g.var(v, "u").ref for v in ("x", "y")]
        d = g.node("*", x, g.num(3))
        dy = g.node("+", y, d)
        rows = [(d, x, 1, 3), (dy, x, 1, 3)]
        graph = cone(g, [dy])
        for a, b in product(range(4), repeat=2):
            with mock.patch("c_batch.secrets.randbits", side_effect=[a, b]):
                self.assertEqual(reverse_check(g, graph, rows, 2), b == 0)
        with mock.patch("c_batch.secrets.randbits", return_value=0):
            self.assertFalse(reverse_check(g, graph, [(d, x, 1, 2)], 2))

    def test_no_word_ring_cancellation(self):
        g = Graph()
        x = g.var("x", "u").ref
        d = g.node("*", x, g.num(0x80000001))
        with mock.patch("c_batch.secrets.randbits", return_value=2):
            self.assertFalse(reverse_check(g, cone(g, [d]), [(d, x, 1, 1)], 3))

    def test_unavailable_entropy_falls_back(self):
        with mock.patch("secrets.randbits", side_effect=OSError):
            r = guarded("x+x+x", batch="random")
            self.assertEqual(r["verdict"], "VALID")
            self.assertEqual(r["zero_routes"], {"smt": 1})

    def test_exact_flag_suppresses_draws(self):
        with mock.patch("secrets.randbits", side_effect=AssertionError):
            r = verify_c(prefixes(48), batch="random", mode="exact")
            self.assertEqual(r["verdict"], "VALID")
            self.assertEqual(r["zero_routes"], {"exact-affine": 48})

    def test_global_budget_does_not_scale_with_rows(self):
        for n in (32, 64):
            r = verify_c(prefixes(n), delta="1e-18", batch="random")
            self.assertEqual(r["verdict"], "PROBABLY_VALID")
            b = r["affine_batch"]
            self.assertEqual(b["random_rows"], n)
            self.assertLessEqual(Fraction(b["joint_bound"]), Fraction(r["per_batch"]))
            self.assertLessEqual(12 * Fraction(r["per_batch"]), Fraction(r["delta"]))
            self.assertEqual(b["weight_bits"], 64)

    def test_composed_summary(self):
        root = Path(__file__).resolve().parent / "examples" / "c" / "m44"
        src = {p.name: p.read_text(encoding="utf-8") for p in root.iterdir()}
        r = verify_c(src, "total")
        self.assertEqual(r["verdict"], "VALID")
        self.assertEqual(r["summaries"]["charge"]["dependencies"], ["quotient"])
        req = r["summaries"]["charge"]["requires_nonzero"]
        self.assertEqual(req, [{"formal": "scale", "path_conditions": 1, "origin": "quotient"}])
        bad = verify_c(src, "total", defines=["BROKEN"], batch="random")
        self.assertEqual(bad["verdict"], "FAIL")
        self.assertEqual(bad["counterexample"]["function"], "quotient")
        self.assertIn("fully inlined", bad["counterexample"]["replay"])

    def test_no_transitive_cache_for_nondeterminism(self):
        src = """extern unsigned nondet_uint(void);
        unsigned q(void){return nondet_uint();}
        unsigned h(void){return q();}
        int main(void){return h()==h();}"""
        r = verify_c(src)
        self.assertEqual(r["verdict"], "VALID")
        self.assertEqual(r["inputs"], 2)
        self.assertEqual(r["summaries"], {})

    def test_one_fault_and_pivot_replay(self):
        # Preserve coverage of the random path even when the online policy chooses exact.
        r = verify_c(prefixes(64, 31), timeout_ms=500, batch="random")
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["zero_routes"], {"batch-affine": 63})
        self.assertEqual(r["pivots"], 1)
        bad = r["counterexample"]
        self.assertEqual(bad["obligation"], 32)
        self.assertEqual(
            sum(bad["inputs"][f"nondet_uint#{i + 1}"] for i in range(32)) % (1 << 32), 1 << 31
        )

    def test_pivot_inverse_nonzero_offset(self):
        src = """extern unsigned nondet_uint(void);
        int main(void){
            unsigned x=nondet_uint(),y=nondet_uint();
            unsigned a=nondet_uint(),b=nondet_uint(),c=nondet_uint();
            unsigned d=nondet_uint(),e=nondet_uint(),f=nondet_uint();
            if(!((y+7)-x))return 0;
            if(y!=2u)return 0;
            return 1u/((y+7)-x-1u);
        }"""
        r = verify_c(src)
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["pivots"], 1)
        self.assertEqual(r["counterexample"]["inputs"]["nondet_uint#1"], 8)

    def test_exhaustive_word_high_bits(self):
        # 32-bit input image is exactly {0,2^28,...,15*2^28}.
        for a, b in product((1, 2, 3, 6, 9), repeat=2):
            r = guarded(f"{a}u*(x&0xf0000000u)", f"{b}u*(x&0xf0000000u)", batch="random")
            unsafe = any(b * x % 16 and a * x % 16 == 0 for x in range(16))
            self.assertEqual(r["verdict"] == "FAIL", unsafe)
            self.assertNotEqual(r["verdict"], "UNKNOWN")


class FlowTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from llvmlite import binding

            cls.llvm = binding
        except ImportError as e:
            raise SkipTest("optional llvmlite") from e

    def both(self, *ir):
        mods = []
        try:
            for snippet in ir:
                m = self.llvm.parse_assembly(snippet)
                mods.append(m)
                m.verify()
            a, ta = backend(mods, True)
            b, tb = backend(mods, False)
            self.assertEqual(ta, tb)
            self.assertEqual(a["certified"], b["certified"])
            self.assertEqual(a["verdict"], "UNKNOWN")
            return a
        finally:
            for m in mods:
                m.close()

    def test_multifile_all_direct_only(self):
        f = "define i32 @divisor(i32 %d){%q=udiv i32 17,%d ret i32 %q}"
        c = """declare i32 @divisor(i32)
        define i32 @wrap(i32 %x){%r=call i32 @divisor(i32 %x) ret i32 %r}
        define i32 @first(){%r=call i32 @wrap(i32 7) ret i32 %r}
        define i32 @second(){%r=call i32 @wrap(i32 9) ret i32 %r}"""
        r = self.both(f, c)
        self.assertEqual(r["certified"], 0)
        self.assertEqual(r["direct_only_extra"], 1)
        self.assertEqual(self.both(f, c.replace("i32 9", "i32 0"))["direct_only_extra"], 0)
        self.assertEqual(self.both(f)["direct_only_extra"], 0)

    def test_cyclic_direct_calls_do_not_bootstrap(self):
        x = """define i32 @foo(i32 %d){%q=udiv i32 17,%d %next=call i32 @foo(i32 %d) ret i32 %q}"""
        self.assertEqual(self.both(x)["direct_only_extra"], 0)

    def test_internal_return(self):
        x = """define internal i32 @odd(i32 %x){%d=or i32 %x,1 ret i32 %d}
        define i32 @test(i32 %x){%v=call i32 @odd(i32 %x) %r=udiv i32 1,%v ret i32 %r}"""
        self.assertEqual(self.both(x)["certified"], 1)
        self.assertEqual(self.both(x.replace("internal ", ""))["certified"], 0)

    def test_store_barrier(self):
        x = """declare void @side()
        define i32 @f(ptr %a,ptr %b){
        store i32 3,ptr %a
        INSERT
        %d=load i32,ptr %a
        %r=udiv i32 1,%d
        ret i32 %r}"""
        self.assertEqual(self.both(x.replace("INSERT", ""))["certified"], 1)
        for ins in ("store i32 0,ptr %a", "store i32 0,ptr %b", "call void @side()"):
            self.assertEqual(self.both(x.replace("INSERT", ins))["certified"], 0)
        self.assertEqual(
            self.both(x.replace("INSERT", "").replace("load i32", "load volatile i32"))[
                "certified"
            ],
            0,
        )

    def test_phi_arm_guards(self):
        x = """define i32 @f(i32 %x){
        entry:
        %c=icmp ne i32 %x,0
        br i1 %c,label %join,label %fix
        fix:
        br label %join
        join:
        %d=phi i32 [%x,%entry],[1,%fix]
        %y=udiv i32 5,%d
        ret i32 %y}"""
        self.assertEqual(self.both(x)["certified"], 1)
        self.assertEqual(self.both(x.replace("icmp ne", "icmp eq"))["certified"], 0)

    def test_wide_signed_guard_and_narrowing(self):
        x = """define i64 @f(i64 %x){
        %c=icmp sgt i64 %x, 0
        br i1 %c,label %go,label %out
        go:
        %d=udiv i64 3,%x
        ret i64 %d
        out:
        ret i64 0}"""
        self.assertEqual(self.both(x)["certified"], 1)
        self.assertEqual(self.both(x.replace("sgt", "sge"))["certified"], 0)
        narrow = x.replace(
            "%d=udiv i64 3,%x", "%v=trunc i64 %x to i8 %w=zext i8 %v to i64 %d=udiv i64 3,%w"
        )
        self.assertEqual(self.both(narrow)["certified"], 0)

    def test_unusual_function_name_and_constant(self):
        x = 'define i32 @"with space"(){%r=udiv i32 8,2 ret i32 %r}'
        self.assertEqual(self.both(x)["constant_certified"], 1)

    def test_no_missing_indexed_sites(self):
        x = """define i32 @a(i32 %x){ret i32 %x}
        define i32 @b(i32 %x){%r=srem i32 %x,2 ret i32 %r}
        define i32 @c(i32 %x){%r=sdiv i32 %x,5 ret i32 %r}"""
        r = self.both(x)
        self.assertEqual(r["sites"], 2)
        self.assertEqual(r["context_metrics"]["materialized_functions"], 2)
