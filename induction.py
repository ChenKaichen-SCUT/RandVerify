"""Lower a single annotated while-loop to initiation, step and exit VCs."""
import ast


def marker(stmt, name):
    call = stmt.value if isinstance(stmt, ast.Expr) else None
    return (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == name and len(call.args) == 1 and not call.keywords)


def lower(p, loop, env, suffix):
    if loop.orelse or any(k in p.functions or k in env for k in ("invariant", "decreases")):
        p.fail(loop, "while-else or a shadowed annotation name")
    body = list(loop.body)
    clauses = []
    while body and marker(body[0], "invariant"):
        clauses.append(body.pop(0).value.args[0])
    if not clauses or not body or not marker(body[0], "decreases"):
        p.fail(loop, "expected invariant(...) clauses followed by decreases(...)")
    rank = body.pop(0).value.args[0]
    mutable = sorted({s.id for stmt in body for s in ast.walk(stmt)
                      if isinstance(s, ast.Name) and isinstance(s.ctx, ast.Store)})
    if not mutable or any(type(env.get(k)) is not int for k in mutable):
        p.fail(loop, "loop writes must refer to previously initialized integer locals")

    def check(expr, line, phase, state, guards):
        assertion = ast.copy_location(ast.Assert(expr, ast.Constant(phase)), line)
        p.statements([assertion], state, guards, True)

    def compare(a, op, b):
        return ast.copy_location(ast.Compare(a, [op], [b]), rank)

    # Initiation runs in the actual pre-loop state.
    for i, clause in enumerate(clauses):
        check(clause, clause, f"init {i+1}", env, [])
    cut = len(p.obligations)

    # Eliminate a variable using I: v = e only if e mentions no eliminated
    # variable. Check I in full on entry and after the body, even for these v.
    candidates = {}
    for i, t in enumerate(clauses):
        if (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)
                and isinstance(t.left, ast.Name) and t.left.id in mutable):
            candidates.setdefault(t.left.id, (i, t.comparators[0]))
    solved = {k: (i, rhs) for k, (i, rhs) in candidates.items()
              if not any(isinstance(s, ast.Name) and s.id in candidates for s in ast.walk(rhs))}
    head = env.copy()
    for k in mutable:
        if k not in solved:
            head[k] = p.new("in", len(p.inputs), 0, 0, 0, 1)
            p.inputs.append("loop#" + k)
    for k, (_, rhs) in solved.items():
        head[k] = p.integer(p.expr(rhs, head), rhs)
    discharged = {i for i, _ in solved.values()}
    hypotheses = [p.condition(t, head) for i, t in enumerate(clauses) if i not in discharged]
    enter = p.condition(loop.test, head)
    guards = hypotheses + [enter]
    after = head.copy()
    old = "@old_rank"
    after[old] = p.integer(p.expr(rank, head), rank)
    saved = ast.Name(old, ast.Load())
    check(compare(saved, ast.GtE(), ast.Constant(0)), rank, "rank bounded", after, guards)
    p.statements(body, after, guards, True)
    if any(type(after.get(k)) is not int for k in mutable):
        p.fail(loop, "the loop must preserve integer local types")
    for i, clause in enumerate(clauses):
        check(clause, clause, f"preserve {i+1}", after, guards)
    check(compare(rank, ast.Lt(), saved), rank, "rank decreases", after, guards)
    step = len(p.obligations)
    leave = type(enter)(enter.bit, not enter.negated)
    p.statements(suffix, head.copy(), hypotheses + [leave], True)
    if len(p.obligations) == step:
        p.fail(loop, "expected at least one post-loop assertion")
    p.induction = {"loop_line": loop.lineno, "eliminated": sorted(solved), "initial": cut,
                   "step": step-cut, "exit": len(p.obligations)-step}
