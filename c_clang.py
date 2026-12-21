"""Compile staged translation units, ingest verified LLVM CFGs, preserve C for VCs."""

import re
import shutil
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from c_units import Preprocessed
from frontend import Unknown


def toolchain():
    clang = shutil.which("clang-18") or shutil.which("clang")
    opt = shutil.which("opt-18") or shutil.which("opt")
    if clang and opt:
        return [clang], [opt]
    if sys.platform == "win32" and shutil.which("wsl.exe"):
        prefix = ["wsl.exe", "-d", "Ubuntu", "--exec"]
        return prefix + ["clang-18"], prefix + ["opt-18"]
    raise Unknown("install Clang and opt 18 natively or in WSL Ubuntu")


def run(args, cwd):
    try:
        r = subprocess.run(args, cwd=cwd, capture_output=True, timeout=90, check=False)
    except subprocess.TimeoutExpired as e:
        raise Unknown("compiler time limit") from e
    if r.returncode:
        detail = (r.stderr or r.stdout).decode("utf-8", "replace")
        msg = next((line for line in detail.splitlines() if "error:" in line), detail)
        raise Unknown("compiler rejected translation unit: " + msg[:350])
    return r.stdout


def harness_declarations(text):
    # Only attributes on this external prototype lie outside pycparser's grammar.
    return re.sub(
        r"(?m)^(extern void __assert_fail\([^;\n]*?\))\s+__attribute__\s*\(\(__nothrow__\s*,\s*__leaf__\)\)\s+__attribute__\s*\(\(__noreturn__\)\);",
        r"\1;",
        text,
    )


@lru_cache(maxsize=4)
def version(command):
    return run([*command, "--version"], Path.cwd()).decode("utf-8", "replace").splitlines()[0]


@contextmanager
def staging():
    tmp = TemporaryDirectory(dir=Path.cwd(), prefix="rv-clang-")
    try:
        yield Path(tmp.name)
    finally:
        # A WSL process can release its working-directory handle shortly
        # after subprocess.run returns to Windows.
        for wait in (0, 0.025, 0.1, 0.5):
            if wait:
                sleep(wait)
            try:
                tmp.cleanup()
                break
            except OSError as e:
                if getattr(e, "winerror", None) != 32 or wait == 0.5:
                    raise


@contextmanager
def compile_units(
    sources, defines=(), data_model="LP64", reach=False, *, modular=False, linked=False, cache=None
):
    import llvmlite.binding as llvm

    if data_model not in ("ILP32", "LP64"):
        raise Unknown("unsupported data model")
    if not all(re.fullmatch(r"[A-Za-z_]\w*(?:=[0-9]+)?", d) for d in defines):
        raise Unknown("expected a presence flag or integer macro definition")
    if not sources or any(not re.fullmatch(r"[\w][\w.-]*\.[chi]", name) for name in sources):
        raise Unknown("use distinct simple C, i and header basenames")
    names = [k for k in sources if k.endswith((".c", ".i"))]
    if not names or (defines and any(n.endswith(".i") for n in names)):
        raise Unknown("expected a C unit, or preprocessed units without -D")
    if reach and len(names) != 1:
        raise Unknown("unreach-call requires one translation unit")
    clang, opt = toolchain()
    start = perf_counter()
    units, modules = Preprocessed(), []
    meta = {
        "data_model": data_model,
        "llvm_reader": list(llvm.llvm_version_info),
        "units": len(names),
    }
    meta["compiler"] = version(tuple(clang))
    if cache is not None:
        if not (modular and linked):
            raise Unknown("session cache requires linked LLVM analysis")
        meta["unit_hits"] = 0
        meta["native_hit"] = False
    with staging() as root:
        for name, text in sources.items():
            (root / name).write_text(text, encoding="utf-8", newline="\n")
        base = [*clang, "-std=gnu11", "-ffreestanding", "-m32" if data_model == "ILP32" else "-m64"]
        try:
            for idx, name in enumerate(names):
                src = name
                if name.endswith(".c"):
                    src = f".rv{idx}.i"
                    run([*base, "-E", *["-D" + d for d in defines], name, "-o", src], root)
                key = name[:-2] + ".c"
                if key in units:
                    raise Unknown("duplicate translation unit stem")
                text = (root / src).read_text(encoding="utf-8")
                units[key] = harness_declarations(text) if reach else text
                cmd = [
                    *base,
                    "-x",
                    "cpp-output",
                    "-O0",
                    "-Xclang",
                    "-disable-O0-optnone",
                    "-c",
                    "-emit-llvm",
                    src,
                    "-o",
                    ".rv.bc",
                ]
                passes = [*opt, "-passes=mem2reg,verify", ".rv.bc", "-o", ".rv.ssa"]
                cached = None
                if cache is not None:
                    # Always preprocess first, including external headers. Match actual
                    # compiler input bytes, not source timestamps or normalized text.
                    cache_key = (
                        name,
                        tuple(cmd),
                        tuple(passes),
                        meta["compiler"],
                        (root / src).read_bytes(),
                    )
                    cached = cache.get(cache_key)
                if cached is None:
                    run(cmd, root)
                    run(passes, root)
                    if cache is not None:
                        cache.put(cache_key, (root / ".rv.ssa").read_bytes())
                else:
                    meta["unit_hits"] += 1
                    (root / ".rv.ssa").write_bytes(cached)
                if linked and len(names) > 1:
                    (root / ".rv.ssa").replace(root / f".rv{idx}.ssa")
                    if idx + 1 < len(names):
                        continue
                    run(
                        [
                            *opt[:-1],
                            "llvm-link-18",
                            *(f".rv{i}.ssa" for i in range(len(names))),
                            "-o",
                            ".rv.ssa",
                        ],
                        root,
                    )
                    meta["linked_units"] = len(names)
                blob = (root / ".rv.ssa").read_bytes()
                m = llvm.parse_bitcode(blob)
                if linked:
                    from hashlib import sha256

                    m.rv47_digest = sha256(blob).hexdigest()
                modules.append(m)
                m.verify()
                if modular:
                    from llvm_native import attach

                    native = perf_counter()
                    if cache is not None and cache.linked == blob:
                        cache.restore(m, meta)
                    else:
                        meta["native_llvm"] = attach(m, root, opt)
                        if cache is not None:
                            cache.remember(blob, m, meta)
                    meta["native_ms"] = round(
                        meta.get("native_ms", 0) + (perf_counter() - native) * 1000, 3
                    )
                meta["triple"] = m.triple
            meta["compile_ms"] = round((perf_counter() - start) * 1000, 3)
            yield units, modules, meta
        finally:
            for m in modules:
                m.close()


def cfg_counts(modules):
    counts = Counter()
    for m in modules:
        for f in m.functions:
            if f.is_declaration:
                continue
            counts["functions"] += 1
            for b in f.blocks:
                counts["blocks"] += 1
                last = None
                for last in b.instructions:
                    counts["instructions"] += 1
                    if last.opcode in ("sdiv", "udiv", "srem", "urem"):
                        counts["integer_divrem"] += 1
                if last is not None:
                    counts["edges"] += sum(
                        op.value_kind.name == "basic_block" for op in last.operands
                    )
    return dict(counts)


def compile_and_verify(source, *, frontend="clang", data_model="LP64", **opts):
    from verify_c import ERRORS, verify_c

    start = perf_counter()
    meta = {}
    try:
        if isinstance(source, str):
            source = {"input.c": source}
        reach = opts.get("property_kind") == "unreach-call"
        certified = opts.get("context") in ("certified", "structured")
        modular = opts.get("context") == "modular" or certified
        if modular and frontend != "llvm":
            raise Unknown("modular context needs --frontend llvm")
        with compile_units(
            source, opts.pop("defines", ()), data_model, reach, modular=modular, linked=certified
        ) as (
            units,
            modules,
            meta,
        ):
            if frontend == "llvm":
                from c_llvm import cover

                if reach or opts.get("entry") != "main" or opts.get("mode") == "smt":
                    raise Unknown("LLVM coverage is module-wide, division only, without SMT")
                if certified:
                    import json

                    if opts["context"] == "structured":
                        from c48 import structured_cover as certified_cover
                    else:
                        from c47 import certified_cover

                    exact = opts.get("mode") == "exact"
                    arm = opts.get("arm") or ("A" if exact else "C")
                    if (exact and arm != "A") or opts.get("batch", "auto") != "auto":
                        raise Unknown("use --arm for certified runs, --exact implies A")
                    file = opts.get("check_certificate")
                    provided = None
                    if file is not None:
                        path = Path(file)
                        if path.stat().st_size > 16000000:
                            raise Unknown("certificate size budget")
                        provided = json.loads(path.read_text(encoding="utf8"))
                        if not isinstance(provided, dict):
                            raise Unknown("expected certificate object")
                    result = certified_cover(
                        modules,
                        arm=arm,
                        world=opts.get("world", "open"),
                        delta=opts["delta"],
                        explain=opts.get("explain", False),
                        provided=provided,
                        emit=opts.get("emit_certificate"),
                        term_budget=opts["term_budget"],
                        use_residues=opts["use_residues"],
                        scan=opts["scan"],
                        discovery=opts["discovery"] if opts["relations"] else "off",
                    )
                else:
                    result = cover(
                        modules,
                        opts.get("delta", "1e-12"),
                        opts.get("mode", "adaptive"),
                        opts.get("term_budget", 200000),
                        opts.get("use_residues", True),
                        context=opts.get("context", "local"),
                        batch=opts.get("batch", "auto"),
                        scan=opts.get("scan", "indexed"),
                        discovery=opts.get("discovery", "auto")
                        if opts.get("relations", True)
                        else "off",
                        explain=opts.get("explain", False),
                    )
            elif frontend == "clang":
                meta["cfg"] = cfg_counts(modules)
                result = verify_c(units, **opts)
            else:
                raise Unknown("unknown front end")
    except ERRORS as exc:
        result = {"verdict": "UNKNOWN", "reason": str(exc)}
    if "total_ms" in result:
        result["engine_ms"] = result["total_ms"]
    result.update(
        frontend=frontend, compiler=meta, total_ms=round((perf_counter() - start) * 1000, 3)
    )
    return result
