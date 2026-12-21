"""Scalar C static verification, guard transfer, overflow and branch regressions."""

from fractions import Fraction
from itertools import product
from pathlib import Path
from unittest import TestCase, mock

from bench_c import series
from c_ir import MASK, MAX, MIN, machine
from verify_c import verify_c

EX = Path(__file__).resolve().parent / "examples" / "c"


def body(code, **opts):
    return verify_c("int f(int x) {" + code + "}", "f", **opts)


def unsigned(code, **opts):
    return verify_c("unsigned f(unsigned x,unsigned y) {" + code + "}", "f", **opts)


class CFrontTests(TestCase):
    def test_original_and_fixed(self):
        src = (EX / "division.c").read_text()
        hit = verify_c(src)
        self.assertEqual(hit["verdict"], "FAIL")
        self.assertEqual(hit["counterexample"]["inputs"], {"nondet_int#1": 0})
        self.assertEqual(hit["counterexample"]["line"], 9)
        r = verify_c(src, defines=["FIXED"])
        self.assertEqual(r["verdict"], "VALID")
        self.assertEqual(r["zero_routes"], {"guard": 1})

    def test_rare_and_wrapping(self):
        for exp, target in [("x-123456789u", 123456789), ("x+1u", MASK), ("x+0xffffffff", 1)]:
            r = unsigned(f"return 1u/({exp});")
            self.assertEqual(r["verdict"], "FAIL")
            self.assertEqual(r["counterexample"]["inputs"]["x"], target)

    def test_short_circuit_ternary(self):
        for exp in ("x && 1/x", "!x || 1%x", "x==0 ? 10 : 4/x", "0 && 1/0", "1 || 1%0"):
            self.assertEqual(body("return " + exp + ";")["verdict"], "VALID", exp)
        for exp in ("x || 1/x", "!x && 1%x", "x ? 0 : 12/x", "x & (12/x)"):
            self.assertEqual(body("return " + exp + ";")["verdict"], "FAIL", exp)

    def test_early_return_guard_and_writes(self):
        self.assertEqual(body("if (!x) return 0; return 12 / x;")["verdict"], "VALID")
        self.assertEqual(body("if (!x) return 0; x=0; return 12 / x;")["verdict"], "FAIL")
        self.assertEqual(
            unsigned("if (x!=0u) x-=1u; else return 0; return 9u/x;")["counterexample"]["inputs"][
                "x"
            ],
            1,
        )
        self.assertEqual(unsigned("if (x==y) return 0; return 9u/(y-x);")["verdict"], "VALID")

    def test_compound_and_modulo(self):
        for op in ("/", "%"):
            r = body(f"int a=7; a {op}= x; return a;")
            self.assertEqual(r["verdict"], "FAIL")
            self.assertEqual(r["counterexample"]["operator"], op)
        self.assertEqual(body("return 2/((-7%3)+1);")["verdict"], "FAIL")
        self.assertEqual(body("return 2/((-7/3)+2);")["verdict"], "FAIL")

    def test_prior_ub_does_not_give_a_false_witness(self):
        r = body("if(x!=2147483647)return 0; int a=x+1; return a/0;")
        self.assertEqual(r["verdict"], "UNKNOWN")
        self.assertNotIn("counterexample", r)
        for op in ("/", "%"):
            r = body(f"if(x!=-1)return 0; return (-2147483647-1){op}x;")
            self.assertEqual(r["verdict"], "UNKNOWN")
            self.assertEqual(r["issues"][0]["kind"], "overflow")
        r = body("int y=x-123456789; return 1/y;")
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["counterexample"]["inputs"]["x"], 123456789)

    def test_int32_and_conversions(self):
        for code in ("return -x;", "return x*x;", "return x+1;", "return x-1;"):
            self.assertEqual(body(code)["verdict"], "UNKNOWN")
        self.assertEqual(body("return ((unsigned)x)<1u ? 1 : 10/x;")["verdict"], "VALID")
        self.assertEqual(body("return x < 0u ? 1 : 1/x;")["verdict"], "FAIL")
        self.assertEqual(body("if(x!= -7) return 0; return 1/((x%3)+1);")["verdict"], "FAIL")
        self.assertEqual(body("if(x!= -7) return 0; return 1/((x/3)+2);")["verdict"], "FAIL")

    def test_loops_and_unwind(self):
        code = "int v=0;for(int i=1;i<=4;i++){v+=1/i;} return v;"
        self.assertEqual(body(code, unwind=4)["verdict"], "VALID")
        self.assertIn("loop bound", body(code, unwind=3)["reason"])
        self.assertEqual(body("for(int i=2;i>=0;i--) x=4/i; return x;")["verdict"], "FAIL")
        code = "int i=0; while(i<6){i++; if(i==3)continue; if(i==4)break; x=1/(3-i);} return x;"
        self.assertEqual(body(code)["verdict"], "VALID")
        self.assertEqual(body("while(x){x=1;} return 4;", loops="bounded")["verdict"], "UNKNOWN")
        self.assertEqual(body("while(x){x=1;} return 4;")["verdict"], "VALID")

    def test_helpers_and_path_merge(self):
        src = (EX / "contract.c").read_text()
        r = verify_c(src, "compute")
        self.assertEqual(r["functions"], ["compute", "scale"])
        self.assertEqual(r["verdict"], "VALID")
        src = "int h(int a){if(a==0)return 1;return a;} int f(int x){return 2/h(x);}"
        self.assertEqual(verify_c(src, "f")["verdict"], "VALID")
        self.assertEqual(verify_c(src.replace("return 1;", "return 0;"), "f")["verdict"], "FAIL")
        self.assertEqual(body("int d; if (x) d=3; else d=0; return 3/d;")["verdict"], "FAIL")

    def test_fail_closed(self):
        for code in (
            "int a;return 1/a;",
            "return 1/2.0;",
            "return x<<1;",
            "return 1/(x++);",
            "return f(x);",
            "int* p;return 1/(*p);",
            "return 1/2147483648;",
            "return 1/unknown(x);",
            "return 1/0L;",
            "static int d=1;return 1/d;",
        ):
            self.assertEqual(body(code)["verdict"], "UNKNOWN", code)
        for src in (
            "#include <stdio.h>\nint main(void){return 1;}",
            "#define D 1\nint main(void){return 4/D;}",
            "int f(int x){return 1/x;}",
            "int main(void){}\\\n",
            "",
            "int main(void) {",
        ):
            self.assertEqual(verify_c(src)["verdict"], "UNKNOWN", src)
        self.assertEqual(body("return 1/x;", delta="0")["verdict"], "UNKNOWN")

    def test_multiple_denominators_and_scope(self):
        r = body("int z = x ? 12/x : 1; return 1/z;", explain=True)
        self.assertEqual(r["obligations"]["zero"], 2)
        self.assertEqual(r["verdict"], "FAIL")
        self.assertGreater(abs(r["counterexample"]["inputs"]["x"]), 12)
        r = body("return (x%3) ? 4/(x%3) : 0;", mode="smt")
        self.assertEqual(r["verdict"], "VALID")

    def test_concrete_boundary(self):
        self.assertEqual(machine("s/", [(-7) & MASK, 3]), (-2) & MASK)
        self.assertEqual(machine("s%", [(-7) & MASK, 3]), MASK)
        self.assertEqual(machine("+", [MASK, 1]), 0)
        self.assertEqual(machine("s<", [MIN & MASK, MAX]), 1)
        self.assertEqual(machine("u<", [MIN & MASK, MAX]), 0)


class AlgebraTests(TestCase):
    def test_product_transfer(self):
        for src in [(EX / "product.c").read_text(), series(12)]:
            r = verify_c(src, delta="1e-30")
            self.assertEqual(r["verdict"], "PROBABLY_VALID")
            self.assertEqual(r["zero_routes"], {"pit-guard": 1})
            self.assertEqual(r["queries"], 0)
            self.assertLessEqual(Fraction(r["error_upper"]), Fraction(1, 10**30))
            with mock.patch("secrets.randbits", side_effect=AssertionError):
                self.assertEqual(verify_c(src, mode="exact")["verdict"], "VALID")

    def test_lifted_constant(self):
        r = unsigned("return 4u/((x+y)*(x-y)-x*x+y*y+6u);", term_budget=0)
        self.assertEqual(r["zero_routes"], {"pit-constant": 1})
        self.assertEqual(r["verdict"], "PROBABLY_VALID")
        r = unsigned("return 3u / (x*2u + 1u);")
        self.assertEqual(r["zero_routes"], {"bits": 1})

    def test_guard_does_not_imply_converse(self):
        for code in (
            "if (!x)return 0; return 8u/(x*y);",
            "if (!(x|y))return 0; return 8u/x;",
            "if (x && y) return 8u/(x*y); return 0;",
            "if(x==0u)return 0; return 1u/(x*2u);",
        ):
            self.assertEqual(unsigned(code)["verdict"], "FAIL", code)
        self.assertEqual(unsigned("if (!(x*y))return 0; return 8u/x;")["verdict"], "VALID")

    def test_simultaneous_bound(self):
        code = """if(!x) return 0; if (!y) return 0;
            unsigned a=42u/((x+y)*(x-y)-x*x+y*y+x);
            return a/((x+y)*(x-y)-x*x+y*y+y);"""
        r = unsigned(code, term_budget=0, delta="1/1000000000000000000")
        self.assertEqual(r["zero_routes"], {"pit-guard": 2})
        self.assertGreaterEqual(r["random"]["candidates"], 2)
        self.assertLessEqual(Fraction(r["error_upper"]), Fraction(r["delta"]))

    def test_artificial_collision_and_fallback(self):
        # At 0 and 1 the lifted denominator equals -2, but x=2 is a root.
        code = "return 42u/(x*(x-1u)-2u);"
        with mock.patch("secrets.randbits", return_value=0):
            self.assertEqual(unsigned(code, term_budget=0)["verdict"], "PROBABLY_VALID")
        with mock.patch("secrets.randbits", return_value=2):
            self.assertEqual(unsigned(code, term_budget=0)["verdict"], "FAIL")
        with mock.patch("secrets.randbits", side_effect=OSError):
            self.assertEqual(unsigned(code, term_budget=0)["verdict"], "FAIL")
        self.assertEqual(unsigned(code, mode="exact")["verdict"], "FAIL")

    def test_exhaustive_masked_domain(self):
        # Variables reduced to three low bits. Compare all x,y in [0,7]^2.
        funs = [
            ("a", lambda a, b: a),
            ("b", lambda a, b: b),
            ("a+b", lambda a, b: a + b),
            ("a-b", lambda a, b: a - b),
            ("a*b", lambda a, b: a * b),
            ("a|b", lambda a, b: a | b),
            ("a&b", lambda a, b: a & b),
            ("a*(b+1u)", lambda a, b: a * (b + 1)),
            ("a*b+a", lambda a, b: a * b + a),
        ]
        for (h, guard), (d, den) in product(funs, repeat=2):
            code = f"unsigned a=x&7u,b=y&7u; if (!({h}))return 0; return 1u/({d});"
            hit = any(
                guard(a, b) & MASK and not den(a, b) & MASK for a, b in product(range(8), repeat=2)
            )
            result = unsigned(code)
            self.assertEqual(result["verdict"] == "FAIL", hit, code)
            self.assertNotEqual(result["verdict"], "UNKNOWN", code)
            if hit:
                inputs = result["counterexample"]["inputs"]
                a, b = inputs["x"] & 7, inputs["y"] & 7
                self.assertTrue(guard(a, b) & MASK)
                self.assertEqual(den(a, b) & MASK, 0)
