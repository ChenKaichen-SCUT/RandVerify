"""Rebuild witnesses for recorded hashes, or independently replay the saved pack.

Outside the timed runs. Binds the archived proposal to the evidence digest
in all four arms. Only verified, byte-for-byte matching proposals are saved.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

from bench47 import ARMS, SIZES, digest, identity, inputs
from bench_c import ROOT
from c47_check import verify
from c_clang import compile_units
from check47 import reconstruct


def check_all(path, create):
    payload = {} if create else json.loads(path.read_text(encoding="utf8"))
    for suite in SIZES:
        meta = json.loads((ROOT / f"m47-{suite}.json").read_text(encoding="utf8"))["cases"]
        if create:
            payload[suite] = []
        if not create and len(payload[suite]) != len(meta):
            raise ValueError("pack size")
        for i, (row, (group, task, src, flags, dm, world, _)) in enumerate(
            zip(meta, inputs(suite), strict=True)
        ):
            if (group, task, identity(src)) != (row["group"], row["task"], row["inputs"]):
                raise ValueError("source binding")
            with compile_units(src, flags, dm, modular=True, linked=True) as (_, ms, _):
                m = reconstruct(ms[0], world)
                if create:
                    from c47_propose import Search

                    cert = Search(m, True).propose()
                    payload[suite].append(cert)
                else:
                    cert = payload[suite][i]
                claims, _, risk, _ = verify(m, cert)
                for arm in ARMS:
                    run = row["runs"][arm]
                    if (
                        risk != "0"
                        or run["cert_hash"] != digest(cert)
                        or run["claims_hash"] != digest(sorted(claims.items()))
                    ):
                        raise ValueError(f"replay mismatch in {group}, {task}, {arm}")
        print(suite, len(meta), "replayed exactly", flush=True)
    if create:
        path.write_text(
            json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf8", newline="\n"
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--create", action="store_true")
    p.add_argument("--pack", type=Path, default=ROOT / "m47-certificates.json")
    args = p.parse_args()
    check_all(args.pack, args.create)
