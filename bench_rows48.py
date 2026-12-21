"""One pass per exact checker. No LLVM compilation or candidate discovery."""

import heapq
import json
from time import perf_counter_ns

from c47_check import difference_rows, exact_rows, require
from c47_ir import Circuit


# Frozen control from m4.7-certifiable:c47_check.py.
def legacy_rows(nodes, rows, stats, limit=96):
    """An invertible row transform. Check R_0, R_i - R_(i-1) in order.

    The previous row is an identity of coefficient vectors, never an assumption
    about the previous guard holding on the current path. Expand largest SSA
    number first to cancel common prefixes before materializing their columns.
    """
    previous = ()
    visits = peak = 0
    for row in rows:
        todo = []
        acc = {}

        def push(i, c, acc=acc, todo=todo):
            if i and c:
                if i not in acc:
                    heapq.heappush(todo, -i)
                acc[i] = acc.get(i, 0) + c

        for i, c in row:
            push(i, c)
        for i, c in previous:
            push(i, -c)
        count = 0
        while todo:
            peak = max(peak, len(acc))
            i = -heapq.heappop(todo)
            c = acc.pop(i)
            if not c:
                continue
            require(nodes[i] is not None, "nonzero difference at input")
            x, a, y, b = nodes[i]
            push(x, a * c)
            push(y, b * c)
            visits += 1
            count += 1
            if count > limit:
                # Include every row, also those preceding the expensive one.
                stats["full_expansion"] = 1
                stats["checker_cells"] = exact_rows(nodes, rows)
                return
        previous = row
    stats.update(difference_steps=visits, checker_cells=peak)


def mixed(n, hard=True):
    dag = Circuit()
    l = r = s = 0
    rows = []
    for j in range(n):
        if hard and j == n // 2:
            terms = [dag.atom(0, 9) for _ in range(129)]
            x = y = 0
            for t, u in zip(terms, reversed(terms), strict=True):
                x = dag.combine(x, 1, t, 1)
                y = dag.combine(y, 1, u, 1)
            rows.append(((x, 1), (y, -1)))
        a = dag.atom(0, 9)
        if j % 2:
            r = dag.combine(r, 1, a, 1)
        else:
            l = dag.combine(l, 1, a, 1)
        s = dag.combine(s, 1, a, 1 + j % 2)
        d = dag.combine(l, 1, r, 2)
        rows.append(((d, 1), (s, -1)))
    return dag.nodes, rows


def scenarios():
    for size in (128, 768):
        for scenario in ("ordered", "alternating", "outlier"):
            nodes, rows = mixed(size, scenario == "outlier")
            if scenario == "alternating":
                half = size // 2
                rows = [r for pair in zip(rows[:half], rows[half:], strict=True) for r in pair]
            yield size, scenario, nodes, rows


def run():
    for n, scenario, nodes, rows in scenarios():
        item = {"n": n, "case": scenario, "nodes": len(nodes), "rows": len(rows)}
        for name, check in (("legacy", legacy_rows), ("local", difference_rows)):
            stats = {}
            start = perf_counter_ns()
            check(nodes, rows, stats)
            stats["ms"] = round((perf_counter_ns() - start) / 1e6, 4)
            item[name] = stats
        yield item


if __name__ == "__main__":
    print(json.dumps(list(run()), indent=2))
