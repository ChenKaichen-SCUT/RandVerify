"""Read a native site inventory once, retaining stable IDs for the residual solver."""

from collections import Counter, defaultdict

from c47_check import require
from c47_ir import Model
from c48_points import PointerGraph
from c_flow import literal
from c_llvm import read_cfg
from c_modular import NativeFlow
from frontend import Unknown


class IndexedFlow(NativeFlow):
    def ensure(self, symbol):
        if symbol not in self.catalog:
            return None
        fn = self.catalog[symbol]
        if fn not in self.frames:
            defs, preds, calls, returns, divs = read_cfg(fn, self.metrics)
            if any(literal(list(x.operands)[1]) is None for _, _, x in divs):
                raise Unknown("native index omitted a variable site")
            self.register(fn, defs, preds, calls, returns)
            self.link()
        return self.frames[fn]


def inventory(module, scan):
    if scan not in ("indexed", "full"):
        raise Unknown("invalid scan")
    flow = IndexedFlow([module])
    flow.site_ops = {}
    refs = defaultdict(list)
    for fn, info in flow.native.items():
        if "sites48" not in info:
            raise Unknown("missing LLVM site inventory")
        for target in info["calls"]:
            refs[target].append(fn)
    flow.prepare(list(flow.native), refs)
    trace = []
    widths = Counter()
    for n, (fn, info) in enumerate(flow.native.items()):
        sites = info["sites48"]
        if scan == "full" or any(k < 0 for _, _, k in sites):
            defs, preds, calls, returns, divs = read_cfg(fn, flow.metrics)
            f = flow.register(fn, defs, preds, calls, returns)
            if len(divs) != len(sites):
                raise Unknown("division inventory mismatch")
        else:
            divs = None
        for j, (op, w, k) in enumerate(sites):
            ty = "i" + str(w) if w else "other"
            key = "unmodeled"
            if divs is not None:
                b, actual, ins = divs[j]
                _, v = ins.operands
                integer = literal(v)
                if (
                    actual != op
                    or (w and str(ins.type) != ty)
                    or (-1 if integer is None else int(integer != 0)) != k
                ):
                    raise Unknown("division type or literal mismatch")
            if k >= 0:
                key = "literal" if k else "zero-literal"
            elif w in (32, 64):
                node = f.defs.get(v)
                if node is not None and node.opcode in ("phi", "select"):
                    branches = list(node.operands)[int(node.opcode == "select") :]
                    if branches and all(literal(a) for a in branches):
                        key = "literal-arms"
                if key == "unmodeled":
                    key = len(flow.sites)
                    flow.sites[key] = (f, v, b)
                    flow.site_ops[key] = op
            widths[ty] += 1
            trace.append((n, j, op, ty, key))
    return flow, trace, widths


def model48(module, flow, world, provided=None):
    graph = PointerGraph(module, world)
    if provided is None:
        targets = graph.propose()
    else:
        require(
            type(provided) is dict
            and set(provided) == {"format", "targets", "proof"}
            and provided["format"] == "rv48.1"
            and type(provided["proof"]) is dict,
            "structured schema",
        )
        targets = provided["targets"]
    edges = graph.check(targets)
    m = Model(module, flow, world, pointer_calls=edges)
    m.stats.update(graph.stats)
    m.pointer_flags = graph.flags
    return m, targets
