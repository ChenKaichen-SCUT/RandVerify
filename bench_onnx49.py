"""Real quantized weights, generated activation fusion and a corrupted test-only pack."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from bench49 import BUDGET, ROOT, timed
from flow49 import require
from onnx49 import extract, prepare, validate

REV = "751bff37182d3f1213fa05d7196b954e230abad9"
URL = f"https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/{REV}/onnx/model_quantized.onnx"
SHA = "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1"
CACHE = ROOT / "bench-out" / "minilm49.onnx"


def model():
    if CACHE.exists():
        data = CACHE.read_bytes()
    else:
        from svcomp43 import fetch

        data = fetch(URL)
    require(sha256(data).hexdigest() == SHA, "model digest mismatch")
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True, parents=True)
        CACHE.write_bytes(data)
    return data


def run():
    import onnx

    data = model()
    groups, parse_ms = timed(extract, data)
    pack, pack_ms = timed(prepare, groups)
    out = {
        "sha256": SHA,
        "revision": REV,
        "onnx": onnx.__version__,
        "extract_ms": parse_ms,
        "prepare_ms": pack_ms,
        "groups": dict(Counter(map(len, groups))),
        "runs": {},
    }
    for method in ("auto", "random", "exact"):
        d = validate(groups, pack, method, BUDGET * len(groups))
        require(
            d["verdict"] == ("PROBABLY_VALID" if method == "random" else "VALID"), "disagreement"
        )
        print(method, d["total_ms"], d["verdict"], flush=True)
        out["runs"][method] = d
    one = prepare(groups[:1])
    one["sum0"][0, -1] += 1
    for method in ("auto", "random"):
        r = validate(groups[:1], one, method, BUDGET)
        require(r["verdict"] == "FAIL", "expected bad pack rejected")
        out[method + "_mutant"] = r
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(
        json.dumps(run(), separators=(",", ":")) + "\n", encoding="utf8", newline="\n"
    )
