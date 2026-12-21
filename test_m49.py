"""Semantic checks for the two M4.9 verification targets. No network or model downloads."""

import json
from copy import deepcopy
from fractions import Fraction
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock, skipUnless

import numpy as np

from alpha49 import coefficients, programs
from bench49 import make_case
from check49 import check, evaluate, trials
from flow49 import load_weights, parse
from frontend import Unknown
from onnx49 import extract, prepare, validate
from verify_flow import verify

EX = Path(__file__).resolve().parent / "examples" / "m49"


def example(key):
    return (EX / (key + ".rv")).read_text(encoding="utf8")


def pair(a, b, inputs='{"x":(2,1)}'):
    return (
        f"inputs={inputs}\ndef reference(x):\n    return {a}\ndef candidate(x):\n    return {b}\n"
    )


class GraphTests(TestCase):
    def test_examples(self):
        for key in ("fusion", "matrix", "bilinear", "tensor"):
            src = example(key)
            with mock.patch("secrets.token_bytes", side_effect=AssertionError):
                d = verify(src, method="exact")
                self.assertEqual((d["verdict"], d["error_upper"]), ("VALID", "0"))
            d = verify(src, method="random", delta="1/100000000000000000")
            self.assertEqual(d["verdict"], "PROBABLY_VALID")
            self.assertLessEqual(Fraction(d["error_upper"]), Fraction(1, 10**17))

    def test_valid_identity(self):
        d = verify(pair("x", "x"))
        self.assertEqual((d["verdict"], d["strategy"]), ("VALID", "identical"))

    def test_reject_opaque_or_unsupported(self):
        for src in (
            pair("x", "x/3"),
            pair("x", "x+2.0"),
            pair("x", "x.T"),
            pair("x", "reshape(x,(2,2))"),
            pair("x", "permute(x,(0,0))"),
            pair("x", "y"),
            pair("x", "x@x"),
            "import os\n" + pair("x", "x"),
            pair("x", "print(x)"),
            pair("x", "x").replace("candidate(x)", "candidate(k)"),
            pair("x", "x").replace("return x", "x=2*x\n    return x", 1),
            pair("x", "x").replace("2,1", "True,1"),
            pair("x", "x").replace("2,1", "0,1"),
        ):
            with self.subTest(src=src), self.assertRaises(Unknown):
                parse(src)
        for d in ("0", "1", "-0.01", "nan"):
            with self.assertRaises(Unknown):
                verify(pair("x", "x"), delta=d)

    def test_npz(self):
        with TemporaryDirectory() as td:
            file = Path(td) / "w.npz"
            np.savez(file, a=np.eye(2, dtype=np.int64))
            d = verify(pair("a@x", "x"), load_weights(file), "exact")
            self.assertEqual(d["verdict"], "VALID")
            np.savez(file, a=np.eye(2, dtype=float))
            with self.assertRaises(Unknown):
                parse(pair("a@x", "x"), load_weights(file))
            np.savez(file, a=np.array([None], dtype=object))
            with self.assertRaises(ValueError):
                load_weights(file)

    def test_graph_bound_report_and_tampering(self):
        src = example("broken")
        d = json.loads(json.dumps(verify(src, method="random")))
        self.assertEqual(d["verdict"], "FAIL")
        self.assertEqual(verify(src, replay=d)["witness"], d["witness"])
        for field, bad in (("column", [99, 0, 0]), ("row", [0, 0, 0]), ("difference", 0)):
            corrupt = deepcopy(d)
            corrupt["witness"][field] = bad
            with self.assertRaises(Unknown):
                verify(src, replay=corrupt)
        with self.assertRaises(Unknown):
            verify(example("tensor"), replay=d)

    def test_matrix_witness(self):
        src = example("matrix").replace("139", "138")
        with mock.patch("secrets.token_bytes", side_effect=lambda n: b"\x01" * n):
            d = verify(src, method="random")
        self.assertEqual(d["witness"]["kind"], "matrix-column")
        self.assertEqual(verify(src, replay=d)["verdict"], "FAIL")
        self.assertEqual(verify(src, method="exact")["verdict"], "FAIL")
        src = src.replace("return A @ B", "return A, A @ B").replace("return C", "return A, C")
        with mock.patch("secrets.token_bytes", side_effect=lambda n: b"\x01" * n):
            self.assertEqual(verify(src, method="random")["witness"]["output"], 1)

    def test_large_coefficient_no_silent_wrap(self):
        src = pair("4294967296 * (4294967296 * x)", "0*x")
        for method in ("exact", "random"):
            d = verify(src, method=method)
            self.assertEqual((d["arithmetic"], d["verdict"]), ("python-int", "FAIL"))
            self.assertGreaterEqual(abs(d["witness"]["reference"]), 1 << 64)
            self.assertEqual(verify(src, replay=d)["verdict"], "FAIL")

    def test_tensors_and_summed_terms(self):
        w = {"a": [[1, 2], [0, 1]], "b": [[2, 1], [3, 1]], "c": [[3, 3], [3, 2]]}
        src = pair("mode(x,a,0)+mode(x,b,0)", "mode(x,c,0)")
        for method in ("exact", "random", "full"):
            d = verify(src, w, method)
            self.assertIn(d["verdict"], ("VALID", "PROBABLY_VALID"))
        self.assertEqual(verify(src, w, "exact")["strategy"], "tensor-gram")
        w["c"][0][0] += 1
        for method in ("exact", "random", "full"):
            result = verify(src, w, method)
            self.assertEqual(result["verdict"], "FAIL")
            self.assertEqual(verify(src, w, replay=result)["verdict"], "FAIL")

    def test_tensor_matches_dense_kronecker(self):
        rng = np.random.default_rng(149)
        for n in (2, 3, 4):
            src, w = make_case("tensor", n, True)
            g = parse(src, w)
            v = check(g, "exact")["witness"]
            x = np.zeros((1, n, n, n), dtype=np.int64)
            x[(0, *v["column"])] = 1
            a, b, c = [w[f"B{i}"] @ w[f"A{i}"] for i in range(3)]
            diff = np.kron(np.kron(a, b), c) - np.kron(np.kron(w["C0"], w["C1"]), w["C2"])
            self.assertEqual(
                (diff @ x.ravel()).reshape((n, n, n))[tuple(v["row"])], v["difference"]
            )
            for _ in range(4):
                x = rng.integers(-4, 5, size=(1, n, n, n))
                self.assertEqual(
                    evaluate(g, g.live(), {"x": x}) is not None, bool((diff @ x.ravel()).any())
                )

    def test_batched_matmul_and_shared_output(self):
        src = """inputs={"x":(2,2,3),"y":(2,3,2)}
def reference(x,y):
    return x,x@y
def candidate(x,y):
    return x,permute(permute(y,(0,2,1)) @ permute(x,(0,2,1)), (0,2,1))
"""
        d = verify(src, method="exact")
        self.assertEqual((d["basis_points"], d["outputs"], d["verdict"]), (144, 2, "VALID"))
        self.assertEqual(verify(src, method="random")["degree"], 2)

    def test_affine_joint_base_includes_zero(self):
        src = """inputs={"x":(2,1),"y":(2,1)}
def reference(x,y):
    return x+y
def candidate(x,y):
    return y+x
"""
        r = verify(src, method="exact")
        self.assertEqual((r["basis_points"], r["verdict"]), (5, "VALID"))
        # Both singleton vectors map to the same answer, zero separates.
        src = pair("x", "x - W @ x + one")
        d = verify(src, {"one": [[1], [1]], "W": [[1, 1], [1, 1]]}, "exact")
        self.assertEqual(d["witness"]["values"]["x"], [[0], [0]])

    def test_repeated_input_needs_polynomial(self):
        src = pair("x*x", "x")
        with self.assertRaises(Unknown):
            verify(src, method="exact")
        with mock.patch("secrets.token_bytes", side_effect=lambda n: b"\x02" * n):
            self.assertEqual(verify(src, method="random")["verdict"], "FAIL")

    def test_projection_error_by_exhaustion(self):
        # One nonzero linear form repeated in two outputs, one shared point.
        g = parse(pair("x,x", "W@x,W@x"), {"W": [[0, 1], [1, 0]]})
        count = 0
        for a, b in product(range(4), repeat=2):
            with mock.patch(
                "check49.independent", return_value=np.array([[[a], [b]]], dtype=np.int64)
            ):
                d = check(g, "random", Fraction(1, 3), coordinate_bits=2)
            count += int(d["verdict"] == "PROBABLY_VALID")
        self.assertEqual(count, 4)
        self.assertEqual(trials(1, 2, Fraction(1, 16)), (2, Fraction(1, 16)))
        with self.assertRaises(Unknown):
            trials(4, 2, Fraction(1, 16))

    def test_adaptive_tiny_foregoes_randomness(self):
        with mock.patch("secrets.token_bytes", side_effect=AssertionError):
            self.assertEqual(verify(example("tensor"))["verdict"], "VALID")
            self.assertEqual(verify(example("matrix"))["verdict"], "VALID")

    def test_fused_batch_replay_on_mutation(self):
        for kind in ("matrix", "branches", "tensor"):
            src, w = make_case(kind, 8, True)
            for method in ("exact", "random"):
                d = verify(src, w, method)
                self.assertEqual(verify(src, w, replay=d)["verdict"], "FAIL")
                self.assertEqual(d["verdict"], "FAIL")

    def test_budget_fail_closed(self):
        with self.assertRaises(Unknown):
            verify(pair("x", "2*x", '{"x":(9999999,999)}'), method="random")

    def test_untrusted_archive(self):
        with self.assertRaises(Unknown):
            list(programs(b"not pinned"))

    @skipUnless(find_spec("scipy"), "requires scipy")
    def test_independent_tensor_oracle(self):
        weights = {
            "U": np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.int64),
            "V": np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.int64),
            "W": np.array([[1, 0, 0, 1]]),
        }
        self.assertTrue(coefficients((1, 2, 1), 1, weights))
        weights["W"][0, 1] = 1
        self.assertFalse(coefficients((1, 2, 1), 1, weights))


class OnnxTests(TestCase):
    def group(self):
        return [
            [
                (1, np.array([[1, 2], [-2, 4]], dtype=np.int8), np.array([2, -1], dtype=np.int8)),
                (2, np.array([[1], [2]], dtype=np.int8), np.array(2, dtype=np.int8)),
            ]
        ]

    def test_nonzero_scalar_and_per_column_offsets(self):
        g = self.group()
        pack = prepare(g)
        for method in ("exact", "random", "auto"):
            r = validate(g, pack, method)
            self.assertIn(r["verdict"], ("VALID", "PROBABLY_VALID"))
        pack["matrix0"][0, 2] += 2
        with mock.patch("secrets.token_bytes", side_effect=AssertionError):
            d = validate(g, pack, "auto")["cases"][0]
            self.assertEqual((d["verdict"], d["witness"]["values"]["z"]), ("FAIL", [[0]]))
        r = validate(g, pack, "exact")
        self.assertEqual(r["verdict"], "FAIL")

    def test_reject_overflow_and_omission(self):
        g = self.group()
        pack = prepare(g)
        pack["matrix0"][0, 0] = 1 << 29
        with self.assertRaises(Unknown):
            validate(g, pack)
        del pack["sum0"]
        with self.assertRaises(Unknown):
            validate(g, pack)

    @skipUnless(find_spec("onnx"), "requires onnx")
    def test_onnx_static_extraction(self):
        import onnx
        from onnx import TensorProto as T
        from onnx import helper as h
        from onnx import numpy_helper

        def v(name, t, d):
            return h.make_tensor_value_info(name, t, d)

        nodes = [
            h.make_node("DynamicQuantizeLinear", ["x"], ["a", "s", "z"]),
            h.make_node("MatMulInteger", ["a", "b", "z", "q"], ["y"]),
        ]
        init = [
            numpy_helper.from_array(np.array([[1], [-1]], np.int8), name="b"),
            numpy_helper.from_array(np.array([1], np.int8), name="q"),
        ]
        graph = h.make_graph(
            nodes, "test", [v("x", T.FLOAT, [1, 2])], [v("y", T.INT32, [1, 1])], init
        )
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 11)])
        g = extract(model.SerializeToString())
        self.assertEqual(validate(g, prepare(g))["verdict"], "VALID")
        model.graph.initializer[0].data_location = onnx.TensorProto.EXTERNAL
        with self.assertRaises(Unknown):
            extract(model.SerializeToString())
