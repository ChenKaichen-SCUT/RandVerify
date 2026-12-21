"""Build and run the local, read-only LLVM analysis against exactly the staged SSA file."""

import json
import os
import shlex
import shutil
import subprocess
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from frontend import Unknown

ROOT = Path(__file__).resolve().parent


def execute(argv, root, timeout=100):
    try:
        proc = subprocess.run(argv, cwd=root, timeout=timeout, capture_output=True, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Unknown("modular LLVM analysis needs clang++-18 and llvm-18-dev") from e
    if proc.returncode:
        raise Unknown("LLVM analysis failed: " + proc.stderr.decode(errors="replace")[:600])
    return proc.stdout


@lru_cache(maxsize=4)
def build(prefix):
    config = [*prefix, "llvm-config-18"]
    version = execute([*config, "--version"], ROOT).decode().strip()
    if not version.startswith("18."):
        raise Unknown("LLVM 18 development files required")
    source = ROOT / "llvm46.cpp"
    key = sha256(
        source.read_bytes() + (ROOT / "llvm48.inc").read_bytes() + version.encode()
    ).hexdigest()[:16]
    out = ROOT / "bench-out" / "native" / ("rv-llvm-" + key)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        target = out.with_suffix("." + str(os.getpid()) + ".tmp")
        flags = execute(
            [*config, "--cxxflags", "--link-shared", "--ldflags", "--libs", "--system-libs"], ROOT
        )
        try:
            execute(
                [
                    *prefix,
                    "clang++-18",
                    source.name,
                    *shlex.split(flags.decode()),
                    "-O1",
                    "-o",
                    target.relative_to(ROOT).as_posix(),
                ],
                ROOT,
                180,
            )
            target.replace(out)
        finally:
            target.unlink(missing_ok=True)
    return out, version


def attach(module, root, opt):
    prefix = tuple(opt[:-1])
    binary, version = build(prefix)
    local = root / ".rv-analysis"
    if not local.exists():
        shutil.copy2(binary, local)
    doc = json.loads(execute([*prefix, "./.rv-analysis", ".rv.ssa"], root))
    definitions = [f for f in module.functions if not f.is_declaration]
    if [f.name for f in definitions] != [s["name"] for s in doc["functions"]]:
        raise Unknown("LLVM sidecar and bitcode disagree on definitions")
    module.rv46 = doc
    return version


if __name__ == "__main__":
    from c_clang import toolchain

    print(build(tuple(toolchain()[1][:-1])))
