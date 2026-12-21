"""Check whether declared C translation units can be read. No proof or bug queries."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

from c_units import Units, load_units
from frontend import Unknown


def probe(source):
    records = {}
    for name, text in source.items():
        records[name] = {
            "lines": len(text.splitlines()),
            "sha256": sha256(text.encode()).hexdigest(),
            "continued_lines": text.count("\\\n"),
            "includes": re.findall(r"^\s*#\s*include\s+([<\"][^>\"]+[>\"])", text, re.MULTILINE),
        }
    report = {"operation": "parse and link only", "sources": records}
    units = Units()
    try:
        units.link(source, ())
        report.update(status="parsed", functions=len(units.functions))
    except (Unknown, RecursionError, ValueError) as exc:
        report.update(status="unsupported", reason=str(exc))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(probe(load_units(args.paths)), indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
