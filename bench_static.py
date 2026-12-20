"""One cold Python process per configuration. Targets are never imported."""

import argparse
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parent
SHOP = ROOT / "examples" / "shop"
DELTA = "1e-12"
LIMIT = 2_000_000
TIMEOUT_MS = 3000


def hierarchy(depth):
    """Two calls per layer with one repeated interface property."""
    if depth < 1:
        raise ValueError("positive depth required")
    signature = "def route(pair: tuple[int, int], x: int, on: bool):\n"
    sources = {
        "layer0": signature
        + """    a, b = pair
    if on:
        a -= (x+1)*(x+2)
        b += x*x + 3*x + 2
    return a, b
"""
    }
    for i in range(1, depth + 1):
        sources[f"layer{i}"] = (
            f"from layer{i - 1} import route as inner\n"
            + signature
            + """    mid = inner(pair, x, on)
    return inner(mid, x+1, on)
"""
        )
    prop = {"ensures": ["result[0] + result[1] == pair[0] + pair[1]"]}
    summary = {"ensures": ["result[1] == pair[0] + pair[1] - result[0]"]}
    lemmas = {f"layer{i}.route": summary for i in range(depth)}
    return sources, {f"layer{depth}.route": prop}, lemmas


def shop(case):
    file = "all_orders.json" if case.startswith("all_orders") else "static.json"
    manifest = json.loads((SHOP / file).read_text(encoding="utf-8"))
    sources = {k: (SHOP / v).read_text(encoding="utf-8") for k, v in manifest["modules"].items()}
    p = manifest["properties"]["shop.orders.settle"]
    if case in ("disabled", "false_property"):
        p["ensures"] = ["result[1] == pair[1]"]
        p["requires"] += ["not enabled" if case == "disabled" else "enabled"]
        p["requires"] += [f"orders[{i}][{j}] >= 0" for i in (0, 1) for j in (0, 1)]
    elif case in ("extra_unit", "all_orders_bug"):
        name = "shop.money"
        sources[name] = sources[name].replace("b += amount", "b += amount + 1")
    elif case not in ("original", "all_orders"):
        raise ValueError(case)
    return sources, manifest["properties"], manifest["lemmas"]


def cold(script, *args):
    cmd = [sys.executable, "-B", str(ROOT / script), *map(str, args)]
    start = perf_counter()
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30, check=False)
    except subprocess.TimeoutExpired:
        return {
            "process_ms": round((perf_counter() - start) * 1000, 2),
            "verdict": "UNKNOWN",
            "reason": "30 s external time limit",
        }
    elapsed = round((perf_counter() - start) * 1000, 2)
    if p.returncode not in (0, 1, 2) or not p.stdout:
        raise RuntimeError(p.stderr or str(p.returncode))
    report = json.loads(p.stdout)
    if p.returncode != {"FAIL": 1, "UNKNOWN": 2}.get(report["verdict"], 0):
        raise ValueError("exit code mismatch")
    return dict(report, process_ms=elapsed)


def snapshot(data, mode):
    sources, properties, lemmas = data
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        modules = {}
        for k, source in sources.items():
            modules[k] = k + ".py"
            (folder / modules[k]).write_text(source, encoding="utf-8")
        path = folder / "snapshot.json"
        path.write_text(
            json.dumps({"modules": modules, "properties": properties, "lemmas": lemmas}),
            encoding="utf-8",
        )
        opts = ["--" + x for x in mode.split() if x != "modular"]
        return cold(
            "static_verify.py",
            path,
            "--delta",
            DELTA,
            "--max-states",
            LIMIT,
            "--timeout-ms",
            TIMEOUT_MS,
            *opts,
        )


def suite():
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {k: version(k) for k in ["sympy", "z3-solver", "cvc5"]},
        "delta_per_run": DELTA,
        "max_states": LIMIT,
        "solver_timeout_ms": TIMEOUT_MS,
        "shop": [],
        "layers": [],
        "matrix": [],
    }

    def record(group, row):
        result[group].append(row)
        print(
            group,
            row.get("case", row.get("depth", row.get("n"))),
            row.get("configuration", row.get("method")),
            row["verdict"],
            row["process_ms"],
            row.get("reason", ""),
            flush=True,
        )

    for name in (
        "original",
        "disabled",
        "false_property",
        "extra_unit",
        "all_orders",
        "all_orders_bug",
    ):
        modes = (
            ["modular", "modular exact", "inline exact"]
            if name in ("original", "all_orders")
            else ["modular"]
        )
        for mode in modes:
            r = snapshot(shop(name), mode)
            record("shop", dict(r, case=name, configuration=mode))
    for d in (8, 14, 16):
        for mode in ("modular", "modular exact", "inline"):
            r = snapshot(hierarchy(d), mode)
            attempts = r.pop("attempts", [])
            row = {
                k: r[k]
                for k in ["verdict", "process_ms", "total_ms", "error_upper", "reason"]
                if k in r
            }
            if attempts:
                row["nodes"] = sum(a["nodes"] for a in attempts)
                row["replaced"] = sum(sum(a["calls_replaced"].values()) for a in attempts)
                if attempts[-1].get("reason"):
                    row["reason"] = attempts[-1]["reason"]
            record("layers", dict(row, depth=d, configuration=mode))
    for n in (3, 6, 20):
        methods = ["det", "newton", "exact"]
        if n <= 6:
            methods += ["z3", "cvc5"]
        for method in methods:
            r = cold(
                "static_matrix.py",
                n,
                "--method",
                method,
                "--delta",
                DELTA,
                "--max-states",
                LIMIT,
                "--timeout-ms",
                TIMEOUT_MS,
            )
            record("matrix", dict(r, n=n, method=method))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(suite(), indent=2) + "\n", encoding="utf-8")
