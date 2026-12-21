"""Download the pinned SV-Benchmarks subsets, keeping third-party code out of Git."""

import argparse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path

REF = "svcomp26"
COMMIT = "7efe28dd29576b46927b7a34e8f742bd90966a75"
BASE = "https://gitlab.com/sosy-lab/benchmarking/sv-benchmarks"
CACHE = Path(__file__).resolve().parent / "bench-out" / "sv43"
CORE = "coreutils-v8.31"
CORE_PROGRAMS = ["comm", "csplit", "cut", "env", "join", "ln", "nl", "od", "split", "uniq"]
GROUPS = ("loop-invariants", "sqlite", "busybox-1.22.0", CORE)


def fetch(url):
    import requests

    with requests.get(url, timeout=80, stream=True) as r:
        r.raise_for_status()
        data = bytearray()
        for block in r.iter_content(1 << 16):
            data += block
            if len(data) > 48_000_000:
                raise ValueError("unexpectedly large archive")
        return bytes(data)


def download(group, folder=CACHE):
    if group not in (*GROUPS, "nla-digbench"):
        raise ValueError("unknown benchmark group")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (group + ".zip")
    if target.exists():
        return target
    if group == CORE:
        archive = BytesIO()

        def raw(name):
            return fetch(f"{BASE}/-/raw/{COMMIT}/c/{CORE}/{name}")

        names = [f"{p}_3args_ok.{s}" for p in CORE_PROGRAMS for s in ("yml", "c")]
        with (
            ThreadPoolExecutor(4) as pool,
            zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z,
        ):
            z.comment = COMMIT.encode()
            for name, data in zip(names, pool.map(raw, names)):
                z.writestr("c/" + CORE + "/" + name, data)
        data = archive.getvalue()
    else:
        data = fetch(f"{BASE}/-/archive/{REF}/sv-benchmarks-{REF}.zip?path=c/{group}")
    with zipfile.ZipFile(BytesIO(data)) as z:
        if z.testzip() is not None:
            raise ValueError("bad archive")
    target.write_bytes(data)
    return target


def tasks(group, folder=CACHE):
    import yaml

    with zipfile.ZipFile(download(group, folder)) as z:
        if z.comment.decode() != COMMIT:
            raise ValueError("SV-COMP source revision changed")
        for key in sorted(z.namelist()):
            if not key.endswith(".yml") or key.split("/")[-2] != group:
                continue
            meta = z.read(key)
            task = yaml.safe_load(meta)
            if not isinstance(task, dict) or "input_files" not in task:
                continue
            name = task["input_files"]
            if not isinstance(name, str) or "/" in name or "\\" in name:
                raise ValueError("expected a single file")
            properties = {
                Path(p["property_file"]).name: p.get("expected_verdict") for p in task["properties"]
            }
            if group == "busybox-1.22.0" and False in properties.values():
                continue
            src = z.read(key.rsplit("/", 1)[0] + "/" + name)
            yield (
                {
                    "group": group,
                    "src": name,
                    "task": key.split("/")[-1],
                    "data_model": task["options"]["data_model"],
                    "properties": properties,
                    "lines": len(src.splitlines()),
                    "sha256": sha256(src).hexdigest(),
                    "task_sha256": sha256(meta).hexdigest(),
                },
                src.decode("utf-8"),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    opts = p.parse_args()
    for group in opts.groups:
        rows = [m for m, s in tasks(group)]
        print(group, len(rows), sum(m["lines"] for m in rows))
