"""Closed, explicit Python modules and reusable pure function summaries."""
import ast
from collections import Counter

from frontend import Flag, Program, Unknown


def parse_module(name, source):
    """Resolve call sites to qualified names without importing a target."""
    tree = ast.parse(source)
    bindings, defs = {}, []
    reserved = {"len", "range", "invariant", "decreases"}

    def bind(local, qualified):
        if local in bindings or local in reserved:
            raise Unknown(f"redefined module symbol {local} in {name}")
        bindings[local] = qualified

    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            bind(n.name, name+"."+n.name)
            defs.append(n)
        elif isinstance(n, ast.ImportFrom):
            if n.module == "__future__" and not n.level:
                continue
            prefix = name.split(".")
            if n.level > len(prefix)-1:
                raise Unknown("relative import outside the project")
            parent = prefix[:-n.level] if n.level else []
            if n.module:
                parent.append(n.module)
            for a in n.names:
                if a.name == "*":
                    raise Unknown("wildcard imports are unsupported")
                bind(a.asname or a.name, ".".join(parent+[a.name]))
        elif isinstance(n, ast.Import):
            for a in n.names:
                root = a.name.split(".")[0]
                bind(a.asname or root, a.name if a.asname else root)
        elif not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                  and isinstance(n.value.value, str)):
            raise Unknown(f"unsupported top-level statement in {name}:{n.lineno}")

    result = {}
    for fn in defs:
        local = {v.arg for v in fn.args.args}
        local.update(v.id for v in ast.walk(fn) if isinstance(v, ast.Name) and isinstance(v.ctx, ast.Store))
        refs = set()
        for call in ast.walk(fn):
            if not isinstance(call, ast.Call):
                continue
            base = call.func
            path = []
            while isinstance(base, ast.Attribute):
                path.append(base.attr)
                base = base.value
            if not isinstance(base, ast.Name) or base.id in local:
                raise Unknown(f"indirect or shadowed call in {name}:{call.lineno}")
            if not path and base.id in reserved:
                continue
            if base.id not in bindings:
                raise Unknown(f"unresolved call {base.id} in {name}:{call.lineno}")
            dest = ".".join([bindings[base.id], *reversed(path)])
            call.func = ast.copy_location(ast.Name(dest, ast.Load()), call.func)
            refs.add(dest)
        fn.name = bindings[fn.name]
        result[fn.name] = fn, tuple(sorted(refs)), ast.dump(fn), ast.dump(fn, include_attributes=True)
    return result


def shape(arg):
    if isinstance(arg, tuple):
        return tuple(shape(x) for x in arg)
    if isinstance(arg, Flag):
        return "bool"
    if type(arg) is int:
        return "int"
    raise Unknown("invalid helper argument")


def tree_map(arg, fn):
    return tuple(tree_map(x, fn) for x in arg) if isinstance(arg, tuple) else fn(arg)


class Linked(Program):
    def __init__(self, builder, name):
        self._init_graph("", name)
        self.builder = builder
        self.functions = builder.symbols
        self.check_range_binding = builder.functions

    def call(self, f, argv, is_entry=False):
        if is_entry:
            return super().call(f, argv, True)
        summary, output = self.builder.summary(f.name, shape(tuple(argv)))
        inputs, switches = [], []

        def append(arg):
            (switches if isinstance(arg, Flag) else inputs).append(arg)

        tree_map(tuple(argv), append)
        values = []
        mapped = {}

        def guard(bit):
            index = bit.bit_length()-1
            if index < len(switches):
                return switches[index]
            if bit not in mapped:
                op, a, b = summary.predicates[index-len(switches)]
                mapped[bit] = Flag(1 << (len(self.flags)+len(self.predicates)))
                self.predicates.append((op, values[a], values[b]))
            return mapped[bit]

        for n in summary.nodes:
            if n.op == "num":
                v = self.number(n.a)
            elif n.op == "in":
                v = inputs[n.a]
            elif n.op == "if":
                v = self.choice(guard(n.bit), values[n.a], values[n.b], f)
            else:
                v = self.binary(n.op, values[n.a], values[n.b], f)
            values.append(v)

        def translate(item):
            if isinstance(item, Flag):
                original = guard(item.bit)
                return Flag(original.bit, original.negated ^ item.negated)
            return values[item]

        return tree_map(output, translate)

    def detach(self):
        self.builder = None
        self.functions = {}
        self.check_range_binding = set()
        self.loop = None


class Modules:
    """Session-local template cache. Equality of complete structures decides reuse."""
    def __init__(self):
        self.sources = {}
        self.parsed = {}
        self.summary_cache = {}
        self.versions = {}
        self.serial = 0

    def load(self, snapshot):
        self.stats = Counter()
        self.revisions = {}
        self.active = set()
        defs = {}
        parsed = {}
        for name, text in snapshot.items():
            if not all(part.isidentifier() for part in name.split(".")) or not isinstance(text, str):
                raise Unknown("expected module names and source strings")
            if text == self.sources.get(name):
                parsed[name] = self.parsed[name]
                self.stats["modules_reused"] += 1
            else:
                parsed[name] = parse_module(name, text)
                self.stats["modules_parsed"] += 1
            defs.update(parsed[name])
        self.sources, self.parsed, self.defs = dict(snapshot), parsed, defs
        self.symbols = {k: [(0, d[0])] for k, d in defs.items()}
        self.functions = {d[0] for d in defs.values()}

    def version(self, name):
        if name in self.revisions:
            return self.revisions[name]
        if name not in self.defs:
            raise Unknown(f"missing definition {name}")
        if name in self.active or len(self.active) >= 100:
            raise Unknown(f"recursive or too deep dependency at {name}")
        self.active.add(name)
        _, refs, body, _ = self.defs[name]
        key = (name, body, tuple(self.version(child) for child in refs))
        self.active.remove(name)
        if key not in self.versions:
            self.serial += 1
            self.versions[key] = self.serial
        self.revisions[name] = self.versions[key]
        return self.revisions[name]

    def summary(self, name, types):
        key = self.version(name), types
        if key not in self.summary_cache:
            p = Linked(self, name)

            def formal(t):
                if t == "bool":
                    p.flags.append(f"b{len(p.flags)}")
                    return Flag(1 << (len(p.flags)-1))
                p.inputs.append(f"x{len(p.inputs)}")
                return p.new("in", len(p.inputs)-1, 0, 0, 0, 1)

            argv = tree_map(types, formal)
            output = Program.call(p, self.defs[name][0], argv)
            p.detach()
            self.summary_cache[key] = p, output
            self.stats["summaries_built"] += 1
        else:
            self.stats["summaries_reused"] += 1
        return self.summary_cache[key]

    def compile(self, name):
        self.version(name)
        p = Linked(self, name)
        p.compile_entry(self.defs[name][0])
        p.detach()
        return p
