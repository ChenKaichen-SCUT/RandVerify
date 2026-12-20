"""Sufficient syntactic checks for unbounded, index-independent tuple folds."""

import ast
from dataclasses import dataclass, replace

from frontend import Unknown


@dataclass
class Fold:
    sequence: int
    state: int
    element: ast.expr

    def specialize(self, contract, n):
        types = list(contract.types)
        types[self.sequence] = ast.Subscript(
            ast.Name("tuple", ast.Load()), ast.Tuple([self.element] * n, ast.Load()), ast.Load()
        )
        return replace(contract, types=tuple(types))


def recognize(fn, c):
    sequences = []
    for i, t in enumerate(c.types):
        match t:
            case ast.Subscript(
                value=ast.Name(id="tuple"), slice=ast.Tuple(elts=[item, ast.Constant(value=val)])
            ) if val is ...:
                sequences.append((i, item))
    if not sequences:
        return None
    if len(sequences) != 1:
        raise Unknown("expected one variable-length tuple per fold")
    j, item = sequences[0]
    names = [x.arg for x in fn.args.args]
    seq = names[j]
    body = fn.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    match body:
        case [
            ast.For(
                target=ast.Name(id=index),
                iter=ast.Call(
                    func=ast.Name(id="range"),
                    keywords=[],
                    args=[
                        ast.Call(func=ast.Name(id="len"), keywords=[], args=[ast.Name(id=source)])
                    ],
                ),
                orelse=[],
            ) as loop,
            ast.Return(value=ast.Name(id=state)),
        ]:
            if (
                source != seq
                or state not in names
                or state == seq
                or index in names
                or len(set(names)) != len(names)
            ):
                raise Unknown("expected a separate accumulator, index and sequence")
        case _:
            raise Unknown("expected a range(len(sequence)) fold and a returned accumulator")
    for clause in c.requires + c.ensures:
        if any(isinstance(x, ast.Name) and x.id == seq for x in ast.walk(clause)):
            raise Unknown("fold contracts cannot inspect the sequence")
    # Run a symbolic one-item step only if indices and the original sequence
    # are observable exclusively through sequence[index].
    nodes = [node for stmt in loop.body for node in ast.walk(stmt)]
    allowed = set()
    for node in nodes:
        match node:
            case ast.Subscript(value=ast.Name(id=s), slice=ast.Name(id=i), ctx=ast.Load()) if (
                s,
                i,
            ) == (seq, index):
                allowed.update([node.value, node.slice])
    for node in nodes:
        if not isinstance(node, ast.Name):
            continue
        if node.id in (seq, index) and node not in allowed:
            raise Unknown("fold depends on an index or the sequence as a whole")
        if node.id in names and node.id != state and isinstance(node.ctx, ast.Store):
            raise Unknown("only the accumulator may be reassigned among fold parameters")
    return Fold(j, names.index(state), item)
