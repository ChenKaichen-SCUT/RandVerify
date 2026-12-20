"""Translate the shared, exact VC graph to a Dafny method over int and bool."""
import argparse
import operator
from pathlib import Path
from engine import dependency_slice
from frontend import Program


def method(p):
    args = [f"x{i}: int" for i in range(len(p.inputs))]
    args.extend(f"b{i}: bool" for i in range(len(p.flags)))
    out = ["method Check(" + ", ".join(args) + ")", "{"]
    comparisons = {operator.eq: "==", operator.ne: "!=", operator.le: "<=",
                   operator.ge: ">=", operator.lt: "<", operator.gt: ">"}
    for i in dependency_slice(p, p.obligations):
        n = p.nodes[i]
        if n.op == "in":
            rhs = f"x{n.a}"
        elif n.op == "num":
            rhs = str(n.a)
        elif n.op == "if":
            k = n.bit.bit_length() - 1
            if k < len(p.flags):
                guard = f"b{k}"
            else:
                op, x, y = p.predicates[k-len(p.flags)]
                guard = f"v{x} {comparisons[op]} v{y}"
            rhs = f"if {guard} then v{n.a} else v{n.b}"
        else:
            rhs = f"v{n.a} {n.op} v{n.b}"
        out.append(f"  var v{i}: int := {rhs};")
    for j, a in enumerate(p.obligations):
        out.append(f"  assert v{a.root} == 0; // VC {j+1}, source line {a.line}")
    return "\n".join(out + ["}", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--library", type=Path, action="append", default=[])
    cli.add_argument("--entry", default="verify")
    cli.add_argument("output", type=Path)
    opt = cli.parse_args()
    g = Program(opt.source.read_text(encoding="utf-8-sig"), opt.entry,
                [x.read_text(encoding="utf-8-sig") for x in opt.library])
    with opt.output.open("x", encoding="utf-8") as file:
        file.write(method(g))
