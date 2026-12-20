"""Parse selected pure Python functions into an acyclic arithmetic/choice circuit."""
import ast
import operator
from dataclasses import dataclass

COMPARISONS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
               ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


class Unknown(Exception):
    """Unsupported syntax, exhausted budget or a solver with no decision."""


@dataclass(frozen=True)
class Flag:
    bit: int
    negated: bool = False


@dataclass(frozen=True, slots=True)
class Node:
    op: str
    a: int
    b: int
    bit: int
    flags: int
    degree: int  # in integer inputs only, after any fixed Boolean assignment


@dataclass(frozen=True)
class Obligation:
    line: int
    root: int
    label: str
    kind: str = "equality"


class Program:
    def _init_graph(self, source, entry):
        self.entry = entry
        self.source = source
        self.functions = {}
        self.check_range_binding = set()
        self.nodes = []
        self.obligations = []
        self.flags = []
        self.predicates = []
        self.inputs = []
        self.constants = {}
        self.stack = []
        self.calls = 0
        self.unrolls = 0
        self.induction = None

    @classmethod
    def integer_graph(cls, names, entry):
        """Build an empty straight-line graph for a trusted shape adapter."""
        p = cls.__new__(cls)
        p._init_graph("", entry)
        p.inputs = list(names)
        if len(set(p.inputs)) != len(p.inputs):
            raise Unknown("duplicate integer input")
        for i in range(len(p.inputs)):
            p.new("in", i, 0, 0, 0, 1)
        return p

    def __init__(self, source, entry="verify", libraries=()):
        self._init_graph(source, entry)
        for num, text in enumerate([source, *libraries]):
            # Parsing is deliberately separate from executing any top-level code.
            tree = ast.parse(text)
            may_use_range = "range" in text or "len" in text or not text.isascii()
            for f in tree.body:
                if isinstance(f, ast.FunctionDef):
                    self.functions.setdefault(f.name, []).append((num, f))
                    if may_use_range:
                        self.check_range_binding.add(f)
        if len(self.functions.get(entry, [])) != 1 or self.functions[entry][0][0]:
            raise Unknown(f"expected one entry function {entry!r} in the main source")
        fn = self.functions[entry][0][1]
        self.compile_entry(fn)

    def input_value(self, name, annotation):
        if isinstance(annotation, ast.Name) and annotation.id == "bool":
            self.flags.append(name)
            return Flag(1 << (len(self.flags)-1))
        if isinstance(annotation, ast.Name) and annotation.id == "int":
            self.inputs.append(name)
            return self.new("in", len(self.inputs)-1, 0, 0, 0, 1)
        if (isinstance(annotation, ast.Subscript) and isinstance(annotation.value, ast.Name)
                and annotation.value.id == "tuple"):
            types = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
            return tuple(self.input_value(f"{name}[{i}]", t) for i, t in enumerate(types))
        self.fail(annotation, "entry parameters require int, bool or fixed tuple annotations")

    def compile_entry(self, fn):
        self.loop = next((s for s in fn.body if isinstance(s, ast.While)), None)
        if self.loop and (sum(isinstance(s, ast.While) for s in ast.walk(fn)) != 1
                          or any(isinstance(s, ast.Return) for s in ast.walk(fn))):
            self.fail(fn, "expected one top-level while and no entry return")
        argv = [self.input_value(arg.arg, arg.annotation) for arg in fn.args.args]
        self.call(fn, argv, is_entry=True)
        if not self.obligations:
            raise Unknown("entry contains no supported assertions")

    @staticmethod
    def fail(n, message):
        raise Unknown(f"line {getattr(n, 'lineno', '?')}: {message}")

    def new(self, op, a, b, bit, flags, degree):
        if len(self.nodes) >= 500_000 or degree > 1_000_000:
            raise Unknown("circuit size or degree budget exceeded")
        self.nodes.append(Node(op, a, b, bit, flags, degree))
        return len(self.nodes) - 1

    def number(self, k):
        if k not in self.constants:
            self.constants[k] = self.new("num", k, 0, 0, 0, 0)
        return self.constants[k]

    def integer(self, value, n):
        if type(value) is not int:
            self.fail(n, "expected an integer expression")
        return value

    def binary(self, op, a, b, n):
        x, y = self.nodes[self.integer(a, n)], self.nodes[self.integer(b, n)]
        d = x.degree + y.degree if op == "*" else max(x.degree, y.degree)
        return self.new(op, a, b, 0, x.flags | y.flags, d)

    def choice(self, flag, a, b, n):
        if a == b:
            return a
        if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
            return tuple(self.choice(flag, x, y, n) for x, y in zip(a, b))
        if flag.negated:
            a, b = b, a
        x, y = self.nodes[self.integer(a, n)], self.nodes[self.integer(b, n)]
        return self.new("if", a, b, flag.bit, x.flags | y.flags | flag.bit,
                        max(x.degree, y.degree))

    def condition(self, n, env):
        v = self.expr(n, env)
        if not isinstance(v, Flag):
            self.fail(n, "expected a Boolean flag or integer comparison")
        return v

    def guard_value(self, bit, flags, values):
        """Reinstate the exact predicate under ordinary or SMT semantics."""
        k = bit.bit_length() - 1
        if k < len(self.flags):
            return flags[k]
        op, x, y = self.predicates[k - len(self.flags)]
        return op(values[x], values[y])

    def static_int(self, expr, env):
        if isinstance(expr, ast.Constant) and type(expr.value) is int:
            return expr.value
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
            return -self.static_int(expr.operand, env)
        value = self.nodes[self.integer(self.expr(expr, env), expr)]
        if value.op != "num":
            self.fail(expr, "expected a fixed integer index or range bound")
        return value.a

    def expr(self, n, env):
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return self.number(n.value)
        if isinstance(n, ast.Tuple):
            return tuple(self.expr(e, env) for e in n.elts)
        if isinstance(n, ast.Subscript):
            base = self.expr(n.value, env)
            index = self.static_int(n.slice, env)
            if not isinstance(base, tuple) or not -len(base) <= index < len(base):
                self.fail(n, "expected an in-bounds fixed tuple index")
            return base[index]
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in COMPARISONS:
            a = self.integer(self.expr(n.left, env), n)
            b = self.integer(self.expr(n.comparators[0], env), n)
            bit = 1 << (len(self.flags) + len(self.predicates))
            self.predicates.append((COMPARISONS[type(n.ops[0])], a, b))
            return Flag(bit)
        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.USub):
                return self.binary("-", self.number(0), self.expr(n.operand, env), n)
            if isinstance(n.op, ast.Not):
                v = self.condition(n.operand, env)
                return Flag(v.bit, not v.negated)
        if isinstance(n, ast.BinOp):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}.get(type(n.op))
            if op:
                return self.binary(op, self.expr(n.left, env), self.expr(n.right, env), n)
        if isinstance(n, ast.IfExp):
            return self.choice(self.condition(n.test, env), self.expr(n.body, env),
                               self.expr(n.orelse, env), n)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            if n.func.id == "len" and n.func.id not in self.functions and n.func.id not in env and len(n.args) == 1:
                seq = self.expr(n.args[0], env)
                if isinstance(seq, tuple):
                    return self.number(len(seq))
            candidates = self.functions.get(n.func.id, [])
            if len(candidates) == 1:
                return self.call(candidates[0][1], [self.expr(x, env) for x in n.args])
        self.fail(n, f"unsupported or unbound expression {ast.unparse(n)[:100]}")

    def assign(self, target, value, env):
        if isinstance(target, ast.Name):
            if target.id in self.functions:
                self.fail(target, "assignment shadows a function")
            env[target.id] = value
        elif (isinstance(target, ast.Tuple) and isinstance(value, tuple)
              and len(target.elts) == len(value)):
            for t, v in zip(target.elts, value):
                self.assign(t, v, env)
        else:
            self.fail(target, "only names and fixed tuple unpacking are supported")

    def statements(self, body, env, guards, is_entry):
        for index, n in enumerate(body):
            if isinstance(n, ast.Assign) and len(n.targets) == 1:
                self.assign(n.targets[0], self.expr(n.value, env), env)
            elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}.get(type(n.op))
                if op is None:
                    self.fail(n, "unsupported augmented assignment")
                v = self.binary(op, self.expr(n.target, env), self.expr(n.value, env), n)
                self.assign(n.target, v, env)
            elif isinstance(n, ast.While):
                if not is_entry or n is not self.loop or guards:
                    self.fail(n, "expected one top-level while in the entry")
                from induction import lower
                lower(self, n, env, body[index+1:])
                return
            elif isinstance(n, ast.For):
                it = n.iter
                if (n.orelse or not isinstance(n.target, ast.Name)
                        or not isinstance(it, ast.Call) or not isinstance(it.func, ast.Name)
                        or it.func.id != "range" or "range" in self.functions or "range" in env
                        or it.keywords or not 1 <= len(it.args) <= 3):
                    self.fail(n, "expected a fixed range")
                args = [self.static_int(x, env) for x in it.args]
                if len(args) == 3 and args[2] == 0:
                    self.fail(n, "zero range step")
                for i in range(*args):
                    self.unrolls += 1
                    if self.unrolls > 100_000:
                        self.fail(n, "loop expansion budget exceeded")
                    self.assign(n.target, self.number(i), env)
                    self.statements(n.body, env, guards, is_entry)
            elif isinstance(n, ast.If):
                cond = self.condition(n.test, env)
                # Save only the locals that either branch may update. Copying the
                # whole environment is quadratic on long chains of independent flags.
                names = sorted({v.id for v in ast.walk(n)
                                if isinstance(v, ast.Name) and isinstance(v.ctx, ast.Store)})
                original = {k: env[k] for k in names if k in env}
                self.statements(n.body, env, guards + [cond], is_entry)
                yes = {k: env[k] for k in names if k in env}
                for name in names:
                    env.pop(name, None)
                env.update(original)
                inv = Flag(cond.bit, not cond.negated)
                self.statements(n.orelse, env, guards + [inv], is_entry)
                for name in names:
                    if name in yes and name in env:
                        env[name] = self.choice(cond, yes[name], env[name], n)
                    else:
                        env.pop(name, None)
            elif isinstance(n, ast.Assert) and is_entry:
                t = n.test
                kind = "equality"
                if n.msg and not (isinstance(n.msg, ast.Constant) and type(n.msg.value) is str):
                    self.fail(n, "assert message must be a string literal")
                if (isinstance(t, ast.Compare) and len(t.ops) == 1
                        and isinstance(t.ops[0], ast.Eq)):
                    diff = self.binary("-", self.expr(t.left, env), self.expr(t.comparators[0], env), t)
                else:
                    kind = "predicate"
                    diff = self.choice(self.condition(t, env), self.number(0), self.number(1), t)
                for guard in reversed(guards):
                    diff = self.choice(guard, diff, self.number(0), n)
                label = n.msg.value if n.msg else ast.unparse(t)[:160]
                self.obligations.append(Obligation(n.lineno, diff, label, kind))
            elif isinstance(n, ast.Pass):
                continue
            else:
                self.fail(n, f"unsupported statement {type(n).__name__} in {self.stack[-1]}")

    def call(self, f, argv, is_entry=False):
        self.calls += 1
        if self.calls > 100_000 or len(self.stack) >= 100 or f.name in self.stack:
            self.fail(f, "recursive call or inlining budget exceeded")
        a = f.args
        if (f.decorator_list or a.defaults or a.kwonlyargs or a.vararg or a.kwarg
                or a.posonlyargs or len(a.args) != len(argv)):
            self.fail(f, "expected undecorated functions with fixed positional arguments")
        env = {n.arg: v for n, v in zip(a.args, argv)}
        if len(env) != len(argv) or env.keys() & self.functions.keys():
            self.fail(f, "duplicate argument or argument shadows a function")
        if f in self.check_range_binding and any(
                isinstance(s, ast.Name) and s.id in ("range", "len") and isinstance(s.ctx, ast.Store)
                for s in ast.walk(f)):
            self.fail(f, "local name shadows a built-in")
        self.stack.append(f.name)
        body = f.body[:]
        if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body.pop(0)
        if (body and isinstance(body[-1], ast.If) and len(body[-1].body) == 1
                and len(body[-1].orelse) == 1 and isinstance(body[-1].body[0], ast.Return)
                and isinstance(body[-1].orelse[0], ast.Return)):
            last = body.pop()
            x, y = last.body[0].value, last.orelse[0].value
            if x is None or y is None:
                self.fail(last, "expected return values on both sides")
            body.append(ast.copy_location(ast.Return(ast.copy_location(
                ast.IfExp(last.test, x, y), last)), last))
        ret = body.pop() if body and isinstance(body[-1], ast.Return) else None
        if not is_entry and (not ret or not ret.value):
            self.fail(f, "helpers must end with a return value")
        self.statements(body, env, [], is_entry)
        value = self.expr(ret.value, env) if ret and ret.value else None
        self.stack.pop()
        return value
