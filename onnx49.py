"""Verify a packed integer projection against selected ONNX MatMulInteger slices.

Only the indicated operators, with pre-quantized uint8 rows and scalar zero
points, are covered. No model inference or loading of external tensor files.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from check49 import check, concrete
from flow49 import load_weights, magnitude, parse, require
from frontend import Unknown
from hybrid import probability


def extract(data):
    import onnx
    from onnx import TensorProto as T
    from onnx import numpy_helper

    model = onnx.load_model_from_string(data)
    graph = model.graph
    require(
        not model.functions
        and not graph.sparse_initializer
        and [s.version for s in model.opset_import if s.domain == ""] == [11],
        "expected default opset 11",
    )
    require(
        all(not w.external_data and w.data_location == T.DEFAULT for w in graph.initializer),
        "embedded initializers only",
    )
    onnx.checker.check_model(model)
    blocked = {x.name for x in graph.input}
    const = {w.name: w for w in graph.initializer if w.name not in blocked}
    quant = {
        (n.output[0], n.output[2])
        for n in graph.node
        if n.op_type == "DynamicQuantizeLinear" and n.domain == "" and len(n.output) == 3
    }
    groups = defaultdict(list)
    for i, n in enumerate(graph.node):
        if n.domain or n.op_type != "MatMulInteger":
            continue
        require(len(n.input) == 4 and not n.attribute, "expected explicit quantization")
        x, b, z, q = n.input
        require((x, z) in quant and b in const and q in const, "unsupported activation or kernel")
        require(const[b].data_type == const[q].data_type == T.INT8, "expected int8 kernel")
        w, zero = [numpy_helper.to_array(const[k]) for k in (b, q)]
        require(
            w.ndim == 2 and min(w.shape) > 0 and zero.shape in ((), (w.shape[1],)),
            "weight zero point",
        )
        require(w.shape[0] * 255 * 255 <= 2**31 - 1, "MatMulInteger accumulator bound")
        groups[x, z].append((i, w, zero))
    require(groups, "no supported MatMulInteger")
    return list(groups.values())


def prepare(groups):
    """Untrusted candidate prepacker. Sum columns before applying the zero-point correction."""
    out = {}
    for i, group in enumerate(groups):
        raw = np.hstack([w for _, w, _ in group]).astype(np.int32)
        zero = np.concatenate([np.broadcast_to(z, (w.shape[1],)) for _, w, z in group]).astype(
            np.int32
        )
        out[f"matrix{i}"] = raw - zero
        out[f"sum{i}"] = raw.sum(axis=0, keepdims=True, dtype=np.int32) - raw.shape[0] * zero
    return out


def sources(group, m, s):
    ref = np.concatenate([w.astype(np.int64) - zero for _, w, zero in group], axis=1)
    k, n = ref.shape
    require(
        m.shape == (k, n) and s.shape == (1, n) and m.dtype.kind in "iu" and s.dtype.kind in "iu",
        "invalid packed shapes or types",
    )
    require(
        max(magnitude(m), magnitude(s)) <= 2**31 - 1
        and 255 * (k * magnitude(m) + magnitude(s)) <= 2**31 - 1,
        "candidate accumulator bound",
    )
    text = f"""inputs={{"x":(1,{k}),"z":(1,1)}}
def reference(x,z):
    return (x - z @ ones) @ original
def candidate(x,z):
    return x @ packed - z @ correction
"""
    return text, {
        "original": ref,
        "ones": np.ones((1, k), dtype=np.int64),
        "packed": m,
        "correction": s,
    }


def specialize(w):
    return bool(
        np.array_equal(w["packed"], w["original"])
        and np.array_equal(w["correction"], w["original"].sum(axis=0, keepdims=True))
    )


def exact_slice(src, w):
    if specialize(w):
        return {"verdict": "VALID", "strategy": "coefficients", "error_upper": "0"}
    # Coefficients of x and z are independent. Isolate a single mismatch
    # without randomizing a known failure or enumerating an entire basis.
    x = np.zeros((1, 1, w["packed"].shape[0]), dtype=np.int64)
    z = np.zeros((1, 1, 1), dtype=np.int64)
    delta = w["packed"] != w["original"]
    if delta.any():
        x[0, 0, int(delta.argmax()) // delta.shape[1]] = 1
    else:
        z[0, 0, 0] = 1
    g = parse(src, w)
    return {
        "verdict": "FAIL",
        "strategy": "coefficients",
        "error_upper": "0",
        "graph": g.fingerprint(),
        "witness": concrete(g, {"x": x, "z": z}, False),
    }


def validate(groups, pack, method="auto", delta="1e-12"):
    require(method in ("auto", "random", "exact"), "unknown method")
    require(
        set(pack) == {f"{name}{i}" for i in range(len(groups)) for name in ("matrix", "sum")},
        "missing or extra pack entries",
    )
    budget = probability(delta)
    t = perf_counter()
    cases = []
    risk = 0
    verdict = "VALID"
    for i, group in enumerate(groups):
        src, w = sources(group, pack[f"matrix{i}"], pack[f"sum{i}"])
        if method == "auto":
            d = exact_slice(src, w)
        else:
            d = check(parse(src, w), method, budget / len(groups), coordinate_bits=8)
        if d["verdict"] == "FAIL":
            a = d["witness"]["values"]
            require(
                all(0 <= v <= 255 for row in a.values() for v in row[0]), "invalid uint8 witness"
            )
            verdict = "FAIL"
        risk += probability(d["error_upper"]) if d["error_upper"] != "0" else 0
        cases.append({"onnx_nodes": [n for n, _, _ in group], **d})
    return {
        "scope": "MatMulInteger groups only, arbitrary uint8 activation rows and scalar zero points",
        "verdict": "PROBABLY_VALID" if risk and verdict == "VALID" else verdict,
        "method": method,
        "delta": str(budget),
        "error_upper": str(risk),
        "cases": cases,
        "total_ms": round(1000 * (perf_counter() - t), 4),
    }


def main():
    from google.protobuf.message import DecodeError
    from onnx.checker import ValidationError

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("pack", type=Path)
    p.add_argument("--prepare", action="store_true", help="write a new candidate pack")
    p.add_argument("--delta", default="1e-12")
    p.add_argument("--method", choices=("auto", "random", "exact"), default="auto")
    a = p.parse_args()
    try:
        groups = extract(a.model.read_bytes())
        if a.prepare:
            with a.pack.open("xb") as f:
                np.savez(f, **prepare(groups))
        r = validate(groups, load_weights(a.pack), a.method, a.delta)
    except (
        Unknown,
        DecodeError,
        ValidationError,
        BadZipFile,
        ValueError,
        OSError,
        MemoryError,
        KeyError,
        IndexError,
        TypeError,
        RuntimeError,
        OverflowError,
        EOFError,
    ) as e:
        r = {"verdict": "UNKNOWN", "reason": str(e)[:300]}
    print(json.dumps(r, indent=2))
    return {"FAIL": 1, "UNKNOWN": 2}.get(r["verdict"], 0)


if __name__ == "__main__":
    sys.exit(main())
