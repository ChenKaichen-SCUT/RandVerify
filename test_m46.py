"""Controls for the LLVM-native proof boundary. Never interpret an unproved site as a bug."""

from fractions import Fraction
from unittest import SkipTest, TestCase, mock

from bench_batch46 import family, fixture
from bench_relations45 import ledger
from c_clang import compile_units, toolchain
from c_modular import modular_cover
from frontend import Unknown
from llvm_native import build
from verify_c import verify_c


def analyze(src, **kwargs):
    if isinstance(src, str):
        src = {"input.c": src}
    with compile_units(src, modular=True) as (_, modules, _):
        return modular_cover(modules, explain=True, **kwargs)


class ModularTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            prefix = toolchain()[1][:-1]
        except Unknown as exc:
            raise SkipTest(str(exc)) from exc
        # Only a missing SDK is optional. A broken build must fail the test.
        from llvm_native import ROOT, execute

        try:
            for name in ("llvm-config-18", "clang++-18"):
                execute([*prefix, name, "--version"], ROOT)
        except Unknown as exc:
            raise SkipTest(str(exc)) from exc
        build(tuple(prefix))

    def test_composed_proof_and_budget(self):
        r = analyze(fixture(), batch="random", delta="1e-21")
        self.assertEqual((r["sites"], r["certified"], r["random_certified"]), (5, 5, 5))
        self.assertEqual(r["verdict"], "UNKNOWN")
        d = r["modular"]
        self.assertEqual(d["induction"]["verified"], 1)
        self.assertEqual(d["batch"]["joint_checks"], 1)
        self.assertEqual(
            d["batch"]["phases"], {"base": 1, "step": 2, "safety": 3, "summary-safety": 2}
        )
        self.assertEqual(d["batch"]["random_rows"], 7)
        self.assertLessEqual(Fraction(d["batch"]["joint_bound"]), Fraction(d["batch_budget"]))
        self.assertEqual(2 * Fraction(d["batch_budget"]), Fraction(r["delta"]))
        self.assertEqual(Fraction(r["certificate_error_upper"]), Fraction(r["delta"]))
        contracts = {s["function"]: s for s in d["summaries"]}
        self.assertEqual(
            contracts["rate"]["requires_nonzero"][0]["coefficients"], {"arg0": 1, "arg1": 2}
        )
        self.assertEqual(contracts["rate"]["return_equals"]["coefficients"], {"arg0": 3, "arg1": 6})
        self.assertEqual(contracts["save"]["stores"]["offset_bytes"], 4)
        self.assertEqual(d["native"]["noalias_skips"], 1)
        self.assertEqual(d["loops"][0]["backedge_paths"], 2)

    def test_exact_no_random_and_no_loop(self):
        with compile_units(fixture(), modular=True) as (_, ms, _):
            with (
                mock.patch("secrets.randbits", side_effect=AssertionError),
                mock.patch("secrets.randbelow", side_effect=AssertionError),
            ):
                r = modular_cover(ms, mode="exact", batch="random")
            self.assertEqual((r["certified"], r["certificate_error_upper"]), (5, "0"))
            self.assertEqual(modular_cover(ms, discovery="off")["certified"], 4)

    def test_closed_set_and_indirect_escape(self):
        src = """static unsigned foo(unsigned d){return 1u/d;}
             unsigned f(unsigned x){ if(!x)return 0; return foo(x); }"""
        self.assertEqual(analyze(src)["certified"], 1)
        for s in [src.replace("static ", ""), src + " unsigned (*escape)(unsigned)=foo;"]:
            r = analyze(s)
            self.assertEqual((r["certified"], r["direct_only_extra"]), (0, 1))
        self.assertEqual(analyze(src + "unsigned other(void){return foo(0u);}")["certified"], 0)

    def test_same_unit_wrappers_need_entire_call_chain(self):
        src = """static unsigned foo(unsigned d){return 1u/d;}
               static unsigned bar(unsigned d){return foo(d);}
               unsigned main2(void){return bar(1u);}"""
        self.assertEqual(analyze(src)["certified"], 1)
        r = analyze(src.replace("static unsigned bar", "unsigned bar"))
        self.assertEqual((r["certified"], r["direct_only_extra"]), (0, 1))

    def test_cross_module_is_conditional(self):
        r = analyze(ledger(), batch="random")
        self.assertEqual((r["sites"], r["certified"], r["direct_only_extra"]), (2, 1, 1))
        self.assertEqual(r["modular"]["induction"]["arms"], 2)
        self.assertEqual(r["modular"]["induction"]["relations"], 2)

    def test_reload_after_disjoint_store(self):
        src = """struct P {unsigned d,x;};
               unsigned f(struct P*p){if(!p->d)return 0;p->x=0;return 1u/p->d;}"""
        r = analyze(src)
        self.assertEqual(r["modular"]["native"]["proved_reload"], 1)
        self.assertEqual(r["certified"], 1)
        self.assertEqual(analyze(src.replace("p->x=0", "p->d=0"))["certified"], 0)

    def test_possible_alias_and_restrict(self):
        src = """unsigned f(unsigned *p,unsigned *q){
                 if(!*p)return 3;*q=0;return 3u/(*p);}"""
        self.assertEqual(analyze(src)["certified"], 0)
        r = analyze(src.replace("*p,unsigned", "*restrict p,unsigned"))
        self.assertEqual(r["certified"], 1)
        self.assertGreater(r["modular"]["native"]["reloads"], 0)

    def test_nonplain_and_clobber(self):
        src = """extern void edit(unsigned*);
               unsigned f(unsigned *p){ if(!*p)return 0;edit(p);return 7u/(*p);}"""
        self.assertEqual(analyze(src)["certified"], 0)
        v = analyze("unsigned f(volatile unsigned *p){if(!*p)return 0;return 9u / *p;}")
        self.assertEqual(v["certified"], 0)
        self.assertGreaterEqual(v["modular"]["native"]["nonplain"], 2)
        a = analyze("unsigned f(_Atomic(unsigned)*p){if(!*p)return 0;return 1u / *p;}")
        self.assertEqual(a["certified"], 0)

    def test_every_memory_phi_arm(self):
        src = "unsigned f(unsigned*p,unsigned x){if(x)*p=3u;else *p=7u;return 9u / *p;}"
        r = analyze(src)
        self.assertEqual(r["certified"], 1)
        self.assertEqual(r["modular"]["native"]["nonzero_joins"], 1)
        self.assertEqual(analyze(src.replace("*p=7u", "*p=0u"))["certified"], 0)

    def test_writer_offset_and_intervening_store(self):
        src = """static void put(unsigned*p,unsigned x){p[1]=3u*x;}
          unsigned f(unsigned*p,unsigned*q,unsigned x){
              if(!x)return 0;put(p,x);return 9u/p[1];}"""
        self.assertEqual(analyze(src)["certified"], 1)
        self.assertEqual(analyze(src.replace("9u/p[1]", "9u/p[0]"))["certified"], 0)
        self.assertEqual(analyze(src.replace("put(p,x);", "put(p,x);*q=0;"))["certified"], 0)
        self.assertEqual(analyze(src.replace("p[1]=3u*x;", "p[1]=3u*x;p[1]=0;"))["certified"], 0)

    def test_entry_read_requires_all_calls(self):
        src = """static unsigned f(unsigned*p){return 1u/p[1];}
               unsigned g(unsigned*p){p[1]=3;p[0]=0;return f(p);}"""
        self.assertEqual(analyze(src)["certified"], 1)
        self.assertEqual(analyze(src + "unsigned h(unsigned*p){return f(p);}")["certified"], 0)
        self.assertEqual(analyze(src.replace("p[1]=3", "p[1]=0"))["certified"], 0)

    def test_low_word_must_not_inherit_full_guard(self):
        src = """static unsigned long r(unsigned long x){return 3ul*x;}
             unsigned long f(unsigned long x){
                 if(!x)return 0;return 19ul/(unsigned)r(x);}"""
        self.assertEqual(analyze(src)["certified"], 0)
        ok = src.replace("if(!x)", "if(!(unsigned)x)")
        self.assertEqual(analyze(ok)["certified"], 1)

    def test_wide_loop_projection_and_wrong_backedge(self):
        src = fixture()["loop.c"].replace("unsigned ", "unsigned long ")
        r = analyze(src, batch="random")
        self.assertEqual(r["certified"], 1)
        self.assertEqual(r["modular"]["loops"][0]["projection_bits"], 32)
        bad = src.replace("#ifdef BROKEN_LOOP", "#ifndef BROKEN_LOOP")
        self.assertEqual(analyze(bad)["certified"], 0)

    def test_rejected_loop_rows_never_authorize_a_site(self):
        src = fixture()["loop.c"].replace("+ 7u;", "+ 7u + 2147483647u*x;")
        with mock.patch("secrets.randbits", return_value=1):
            r = analyze(src, batch="random")
        self.assertTrue(r["modular"]["batch"]["rejected"])
        self.assertEqual((r["certified"], r["modular"]["induction"]["verified"]), (0, 0))
        self.assertEqual(analyze(src, mode="exact")["certified"], 0)

    def test_backedge_path_limit_no_partial_acceptance(self):
        branches = "".join(f"if(n&{1 << i}u){{x+=y;z+=3u*y;}}" for i in range(5))
        src = (
            "unsigned f(unsigned x,unsigned y,unsigned n){unsigned z=3u*x+y+7u;while(n){--n;"
            + branches
            + "}return 7u/(z-3u*x-y);}"
        )
        r = analyze(src, batch="random")
        self.assertEqual(r["certified"], 0)
        self.assertEqual(r["modular"]["induction"].get("skipped"), 1)

    def test_discard_changed_bitcode_layout(self):
        src = "unsigned f(unsigned*p,unsigned x){if(x)*p=3u;else *p=7u;return 9u / *p;}"
        with compile_units({"f.c": src}, modular=True) as (_, ms, _):
            ms[0].rv46["functions"][0]["opcodes"].insert(0, "icmp")
            r = modular_cover(ms)
            self.assertEqual(r["certified"], 0)
            self.assertEqual(r["modular"]["native"]["discarded_functions"], 1)

    def test_all_contexts_and_random_attempt_count(self):
        with compile_units(family(32, True), modular=True) as (_, ms, _):
            for scan in ("full", "indexed"):
                r = modular_cover(ms, batch="random", scan=scan)
                self.assertEqual((r["certified"], r["sites"]), (31, 33))
                self.assertLessEqual(r["random_attempted"], r["sites"])
                self.assertNotIn("context", r["modular"]["extra_routes"])

    def test_requires_explicit_llvm_mode(self):
        self.assertEqual(verify_c("int main(){return 0;}", context="modular")["verdict"], "UNKNOWN")
        with (
            compile_units({"a.c": "int main(){return 0;}"}) as (_, ms, _),
            self.assertRaises(Unknown),
        ):
            modular_cover(ms)
