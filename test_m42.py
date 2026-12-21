"""Residue certificates, induction refinements and closed C storage semantics."""

from fractions import Fraction
from unittest import TestCase, mock

from bench_m42 import snapshot
from verify_c import verify_c


def verify(body, **kw):
    return verify_c(
        "#include <stdint.h>\nunsigned f(unsigned x,unsigned y){" + body + "}", "f", **kw
    )


class NonzeroTests(TestCase):
    def test_square_without_guard(self):
        result = verify("return 42u/(x*x+1u);")
        self.assertEqual(result["verdict"], "VALID")
        self.assertEqual(result["queries"], 0)
        proof = result["residue"]["checks"][1]
        self.assertEqual((proof["modulus"], proof["residues"]), (4, [1, 2]))
        self.assertEqual(verify("return 42u/(x*x-1u);")["verdict"], "FAIL")

    def test_path_equalities_only(self):
        r = verify("if((x&3u)!=2u)return 0; return 42u/x;")
        self.assertEqual(r["zero_routes"], {"residue": 1})
        self.assertEqual(r["residue"]["checks"][1]["residues"], [2])
        self.assertEqual(verify("if(x==1u)return 0; return 1u/x;")["verdict"], "FAIL")
        self.assertEqual(verify("if(x<=7u)return 0; return 1u/(x-8u);")["verdict"], "FAIL")

    def test_no_false_safe_on_small_domains(self):
        # Exhaustively compare every pair of four-bit residues for these templates.
        for c in range(16):
            for guard in ("", "if ((a&3u)!=2u)return 0;"):
                r = verify(f"unsigned a=x&15u,b=y&15u;{guard}return 1u/((a*a + 2u*b + {c}u)&15u);")
                hit = any(
                    (not guard or a % 4 == 2) and ((a * a + 2 * b + c) % 16 == 0)
                    for a in range(16)
                    for b in range(16)
                )
                self.assertEqual(r["verdict"], "FAIL" if hit else "VALID", (c, guard))

    def test_hidden_support_and_exact_control(self):
        src = snapshot("quadratic.c")
        r = verify_c(src, delta="1e-30")
        self.assertEqual(r["verdict"], "PROBABLY_VALID")
        self.assertEqual(r["zero_routes"], {"pit-residue": 1})
        self.assertLessEqual(Fraction(r["residue"]["joint_bound"]), Fraction(r["per_batch"]))
        self.assertLessEqual(6 * Fraction(r["per_batch"]), Fraction(r["delta"]))
        with mock.patch("secrets.randbits", side_effect=AssertionError):
            e = verify_c(src, mode="exact")
            self.assertEqual(e["zero_routes"], {"sparse-residue": 1})
        self.assertEqual(verify_c(src, defines=["BROKEN"])["verdict"], "FAIL")

    def test_discovery_alone_is_not_a_certificate(self):
        # At zero both discovery gradients of y*y*(y-1) vanish. Interpolation will
        # omit y and propose x*x+1, which is false for this polynomial.
        code = "return 1u/(x*x+1u+y*y*(y-1u));"
        # Two discovery points (1,0) miss y. A fresh point (2,2) refutes the candidate.
        with mock.patch("secrets.randbits", side_effect=[1, 0, 1, 0, 2, 2]):
            r = verify(code, term_budget=0)
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["residue"]["candidates"], 1)
        self.assertEqual(r["queries"], 1)

    def test_random_unavailable(self):
        with mock.patch("secrets.randbits", side_effect=OSError):
            r = verify_c(snapshot("quadratic.c"))
        self.assertEqual(r["verdict"], "VALID")
        self.assertEqual(r["zero_routes"], {"smt": 1})


class InductiveTests(TestCase):
    def test_unbounded_stream(self):
        s = snapshot("stream.c")
        r = verify_c(s)
        self.assertEqual(r["verdict"], "PROBABLY_VALID")
        self.assertEqual(r["discharged"]["pit-invariant"], 1)
        self.assertEqual(r["induction"][0]["equalities"], [("d", "g")])
        self.assertNotIn("unwind", r["obligations"])
        self.assertEqual(verify_c(s, mode="exact")["verdict"], "VALID")
        self.assertEqual(verify_c(s, loops="bounded")["verdict"], "UNKNOWN")

    def test_reachable_failure(self):
        r = verify_c(snapshot("stream.c"), defines=["BROKEN"])
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["attempts"][-1]["loops"], "bounded")
        self.assertNotIn("@loop", str(r["counterexample"]))

    def test_arbitrary_loop_count(self):
        code = "unsigned d=1u; for(unsigned i=0u;i<x;i++){d=d+2u*y;}return 1u/d;"
        r = verify(code, unwind=0)
        self.assertEqual(r["verdict"], "VALID")
        self.assertEqual(r["induction"][0]["parity"], {"d": 1})
        self.assertEqual(verify(code, unwind=0, loops="bounded")["verdict"], "UNKNOWN")

    def test_bad_head_is_not_a_bug(self):
        code = "unsigned d=1; while(x>0u){d=1u; x--;} return 12u/d;"
        r = verify(code, unwind=2)
        self.assertEqual(r["verdict"], "VALID")
        code = "unsigned d=1; while(x>0u){ d = d ? 2u : 0u; x--; }return 1u/d;"
        r = verify(code, unwind=2)
        self.assertEqual(r["verdict"], "UNKNOWN")
        self.assertNotIn("counterexample", r)

    def test_symbolic_countdown_control(self):
        for loop in ("while(x){x-=1u;d+=2u;}", "for(unsigned i=x;i>0u;--i)d+=2u;"):
            r = verify("unsigned d=1u;" + loop + "return 1u/d;", unwind=0)
            self.assertEqual(r["verdict"], "VALID")
            self.assertEqual(r["induction"][0]["parity"], {"d": 1})

    def test_failure_beyond_bound(self):
        code = "unsigned d=7; while (x>0u) { d--; x--; }return 1u/d;"
        r = verify(code, unwind=3)
        self.assertEqual(r["verdict"], "UNKNOWN")
        self.assertNotIn("counterexample", r)
        self.assertEqual(verify(code, unwind=7)["counterexample"]["inputs"]["x"], 7)

    def test_reject_bad_candidate_then_weaken(self):
        # Distinct known strides now yield an affine invariant immediately.
        known = verify("unsigned a=1,b=1;while(x>0u){a+=1u; b+=2u; --x;} return 42u/(a|1u);")
        self.assertEqual(known["verdict"], "VALID")
        self.assertIn(("affine", "a", "b", 1, 2), known["induction"][0]["relations"])
        r = verify("unsigned a=1,b=1;while(x>0u){a+=1u; b+=y; --x;} return 42u/(a|1u);")
        self.assertEqual(r["verdict"], "VALID")
        self.assertEqual(len(r["attempts"]), 2)
        self.assertFalse(r["attempts"][-1]["infer"])

    def test_loop_exit_break_and_continue(self):
        code = "while(x>0u){if(x==5u)break; --x; if(x==2u)continue; y=42u/(x|1u);}return y/(x+1u);"
        self.assertEqual(verify(code, unwind=0)["verdict"], "VALID")
        self.assertEqual(verify("do {x=0;} while(x);return 4u/x;")["verdict"], "FAIL")


class ObjectTests(TestCase):
    def test_no_silent_array_parameter_evaluation(self):
        src = (
            "unsigned h(unsigned x, unsigned data[10u/x]){return data[0];}"
            "unsigned f(unsigned x){unsigned d[1]={0};return h(x,d);}"
        )
        self.assertEqual(verify_c(src, "f")["verdict"], "UNKNOWN")
        for bound in ("1", ""):
            self.assertEqual(verify_c(src.replace("10u/x", bound), "f")["verdict"], "VALID")

    def test_unsupported_predefined_conditions(self):
        for flag in ("__STDC__", "UINT32_MAX", "INT16_C", "INT_FAST8_MAX", "SIZE_MAX"):
            src = f"#ifdef {flag}\nreturn 42u/x;\n#else\nreturn 0;\n#endif\n"
            self.assertEqual(verify("\n" + src)["verdict"], "UNKNOWN", flag)

    def test_cross_unit(self):
        src = snapshot("request.c", "score.c", "rates.h")
        r = verify_c(src, "estimate", unwind=0)
        self.assertEqual(r["verdict"], "VALID")
        self.assertEqual(r["obligations"]["zero"], 2)
        self.assertEqual(r["induction"][0]["parity"], {"d": 1})
        r = verify_c(src, "estimate", defines=["BROKEN"])
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["counterexample"]["file"], "score.c")
        self.assertEqual(r["counterexample"]["inputs"]["n"], 0)
        r = verify_c(src, "estimate", defines=["MISSING_BOUNDS"])
        self.assertEqual(r["verdict"], "UNKNOWN")
        self.assertIn("bounds", r["reason"])

    def test_no_silent_linking(self):
        src = snapshot("request.c", "score.c", "rates.h")
        del src["rates.h"]
        self.assertEqual(verify_c(src, "estimate")["verdict"], "UNKNOWN")
        src = {"a.c": "int f(int x){return h(x);}", "b.c": "int h(int x){return 1/x;}"}
        self.assertEqual(verify_c(src, "f")["verdict"], "UNKNOWN")
        src["a.c"] = "int h(unsigned);" + src["a.c"]
        self.assertEqual(verify_c(src, "f")["verdict"], "UNKNOWN")

    def test_local_alias_and_repeated_writes(self):
        self.assertEqual(
            verify("unsigned *p=&x; unsigned *q=p; *p=1; *q=0;return 3u/x;")["verdict"], "FAIL"
        )
        self.assertEqual(verify("unsigned *p=&x; x=3u;return 8u/(*p);")["verdict"], "VALID")
        self.assertEqual(
            verify("unsigned a[2]={1,1};unsigned *p=a;p[x&1]=0;return 1u/a[x&1];")["verdict"],
            "FAIL",
        )

    def test_bounded_array_fallback(self):
        r = verify(
            "unsigned a[2]={1,1}; if(x>2u)return 0; for(unsigned k=0;k<x;k++)a[k]=2;return 1u/a[0];",
            unwind=2,
        )
        self.assertEqual(r["verdict"], "VALID")
        self.assertEqual(r["loop_mode"], "bounded")

    def test_arrays_and_records(self):
        r = verify(
            "struct V{unsigned d;}; struct V a[2]={{1},{2}}; a[x&1].d = 0; return 3u/a[x&1].d;"
        )
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(verify("unsigned a[3]={1u};return 2u/a[1];")["verdict"], "FAIL")
        self.assertEqual(verify("unsigned a[3]={1u};return 2u/a[3];")["verdict"], "UNKNOWN")
        self.assertEqual(verify("unsigned a[2];a[0]=1;return 3u/a[1];")["verdict"], "UNKNOWN")
        self.assertEqual(
            verify("unsigned a[2]={3,4}; if(x>1u)return 0; return 12u/a[x];")["verdict"], "VALID"
        )

    def test_standard_width_promotions(self):
        self.assertEqual(verify("uint8_t d=255;return 3/(d+1);")["verdict"], "VALID")
        self.assertEqual(verify("uint8_t d=255;d++;return 3/d;")["verdict"], "FAIL")
        self.assertEqual(verify("int8_t d=255;return 3/(d+1);")["verdict"], "FAIL")
        self.assertEqual(verify("uint16_t a=65535,b=65535;return 3/(a*b);")["verdict"], "UNKNOWN")
        self.assertEqual(
            verify("uint16_t d=x; if(x!=65536u)return 0;return 9u/d;")["verdict"], "FAIL"
        )
        r = verify_c("#include <stdint.h>\nint f(int8_t x){return 1/(x+1);}", "f")
        self.assertEqual(r["counterexample"]["inputs"]["x"], -1)

    def test_switch_fallthrough(self):
        src = "switch(x){case 1: y=1; case 2:y-=1;break; default:return 0;}return 2u/y;"
        self.assertEqual(verify(src)["verdict"], "FAIL")
        src = "switch(x){case 1: y=1; case 2:y|=1;break; default:return 0;}return 2u/y;"
        self.assertEqual(verify(src)["verdict"], "VALID")

    def test_reject_unsupported_memory(self):
        for src in [
            "int f(int *p){return 1/(*p);}",
            "int f(int x){int *p=0;return x/(*p);}",
            "int f(int x){int *p=&x;return 1/(*(p+1));}",
            "int h(int *p){*p=0;return 1;}int f(int x){h(&x);return 1/x;}",
            "#include <stdint.h>\nint f(uint64_t x){return 1/x;}",
        ]:
            self.assertEqual(verify_c(src, "f")["verdict"], "UNKNOWN", src)
