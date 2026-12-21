"""One cold check, unchanged replay and paired single-translation-unit edit."""

import json

from bench47 import digest, identity
from numerical47 import project
from session48 import Session


def run():
    files, flags = project("libpng")
    session = Session()
    out = {}

    def record(name, engine):
        result = engine.verify(files, defines=flags, explain=True)
        info = result["structured"]
        if result["certificate_error_upper"] != "0" or not info["accepted"]:
            raise ValueError("unverified session evidence")
        out[name] = {
            "inputs": identity(files),
            "flags": flags,
            "compiler": result["compiler"],
            "ir": info["digest"],
            "replay": info["replay"],
            "early": info["early"],
            "trace": digest(info["sites"]),
            "sites": result["sites"],
            "certified": result["certified"],
            "engine_ms": result["engine_ms"],
            "total_ms": result["total_ms"],
        }

    record("initial", session)
    record("unchanged", session)
    files["png.c"] += (
        "\nunsigned rv48_sample_count(unsigned short k){return 1024u/((unsigned)k+1u);}\n"
    )
    record("edited", session)
    record("cold_edited", Session())
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
