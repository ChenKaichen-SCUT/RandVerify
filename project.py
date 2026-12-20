"""Incremental verification over explicit module snapshots in one process."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import sys
from time import perf_counter

from frontend import Unknown
from hybrid import probability, verify_vcs
from modules import Modules


class Session:
    """Lifetime risk budget. One caller at a time. Nothing is unpickled from disk."""
    def __init__(self, delta="1/18446744073709551616", *, exact=False,
                 limit=500_000, timeout_ms=5000, explain=False):
        self._delta = probability(delta)
        self._exact = exact
        self.limit, self.timeout_ms, self.explain = limit, timeout_ms, explain
        self.trials = 0
        self.modules = Modules()
        self.graphs = {}
        self.matrices = {}
        self.ids = {}
        self.proofs = {}
        self._snapshot = None

    def fingerprints(self, p):
        """Intern concrete semantic terms. Dict equality resolves hash collisions."""
        ids = []
        for n in p.nodes:
            if n.op == "num":
                key = ("num", n.a)
            elif n.op == "in":
                key = ("int", p.inputs[n.a])
            elif n.op == "if":
                k = n.bit.bit_length()-1
                if k < len(p.flags):
                    guard = ("bool", p.flags[k])
                else:
                    op, x, y = p.predicates[k-len(p.flags)]
                    guard = (op.__name__, ids[x], ids[y])
                key = ("if", guard, ids[n.a], ids[n.b])
            else:
                key = (n.op, ids[n.a], ids[n.b])
            ids.append(self.ids.setdefault(key, len(self.ids)))
        return [("vc", ids[a.root]) for a in p.obligations]

    def graph(self, name):
        if name.startswith("dm:"):
            from matrix_case import MatrixGraph
            _, order, kind = name.split(":")
            n = int(order)
            if kind not in ("ch", "traces", "all") or str(n) != order:
                raise Unknown("expected dm:N:ch, dm:N:traces or dm:N:all")
            had_graph = n in self.matrices
            if not had_graph:
                self.matrices[n] = MatrixGraph(n)
            p = self.matrices[n].view(kind)
            keys = [("dm-1.14.0", n, a.label) for a in p.obligations]
            return p, keys, had_graph
        pinned = name.startswith("sympy:")
        if pinned:
            from sympy_case import build
            n = int(name.split(":")[1])
            if name != f"sympy:{n}":
                raise Unknown("expected sympy:N")
            revision = "sympy-1.14.0-ch", n
        else:
            revision = self.modules.version(name), self.modules.defs[name][3]
        old = self.graphs.get(name)
        if old is not None and old[0] == revision:
            return old[1], old[2], True
        p = build(n) if pinned else self.modules.compile(name)
        keys = ([(revision, i) for i in range(len(p.obligations))] if pinned
                else self.fingerprints(p))
        self.graphs[name] = revision, p, keys
        return p, keys, False

    def _check_entry(self, name):
        start = perf_counter()
        p, keys, graph_hit = self.graph(name)
        built = perf_counter()
        known = [self.proofs.get(k) for k in keys]
        fresh = [a for a, cert in zip(p.obligations, known) if cert is None]
        entry = {"graph_hit": graph_hit, "nodes": len(p.nodes), "conditions": len(keys),
                 "reused": len(keys)-len(fresh), "submitted": len(fresh),
                 "graph_ms": round((built-start)*1000, 4)}
        if p.induction:
            entry["induction"] = p.induction
        if fresh:
            # Reserve before any draw. Failed, aborted and inconclusive attempts
            # do not refund the slot. The sum for any number of attempts is <= delta.
            self.trials += 1
            j = self.trials
            budget = self._delta / (j * (j+1))
            entry["trial"] = j
            entry["reserved"] = str(budget if not self._exact else 0)
            out = verify_vcs(p, budget, adaptive=True, deterministic=self._exact,
                             selected=fresh, explain=True, limit=self.limit,
                             timeout_ms=self.timeout_ms)
            entry["plan"] = out.get("plan", {})
            if out["verdict"] not in ("VALID", "PROBABLY_VALID"):
                for k in ("reason", "assertion", "line", "witness", "vc_witness", "failed_id"):
                    if k in out:
                        entry[k] = out[k]
                entry["verdict"] = out["verdict"]
                entry["ms"] = round((perf_counter()-start)*1000, 4)
                return entry
            if Fraction(out["error_upper"]) > budget:
                raise AssertionError("underfunded verification")
            for c in out["conditions"]:
                key = keys[c["id"]-1]
                self.proofs[key] = (c["status"], j)
        evidence = [self.proofs[k] for k in keys]
        kinds = Counter(s for s, _ in evidence)
        entry["discharged"] = dict(kinds)
        entry["verdict"] = "PROBABLY_VALID" if kinds["PROBABLY_VALID"] else "VALID"
        if self.explain:
            entry["evidence"] = [
                {"line": a.line, "assertion": a.label, "status": status,
                 "proof_trial": trial, "reused": hit is not None}
                for a, hit, (status, trial) in zip(p.obligations, known, evidence)]
        entry["ms"] = round((perf_counter()-start)*1000, 4)
        return entry

    def update(self, changes, entries=None):
        """Apply a patch to the last requested snapshot. A null value deletes a module."""
        if self._snapshot is None or not isinstance(changes, dict):
            return {"verdict": "UNKNOWN", "reason": "provide a full snapshot before changes"}
        previous, requested = self._snapshot
        sources = previous.copy()
        for key, src in changes.items():
            if src is None:
                sources.pop(key, None)
            else:
                sources[key] = src
        return self.check(sources, requested if entries is None else entries)

    def check(self, sources, entries):
        """Each request is a full snapshot. Omitted modules cannot be linked."""
        start = perf_counter()
        rows = {}
        try:
            if (not isinstance(sources, dict) or not isinstance(entries, (tuple, list))
                    or not entries or not all(isinstance(k, str) for k in entries)
                    or not all(isinstance(k, str) for k in sources)):
                raise Unknown("expected a set of modules and at least one qualified entry")
            # A syntax error in an edited module must not revert later patches to
            # the previous successfully parsed snapshot.
            self._snapshot = (dict(sources), tuple(entries))
            self.modules.load(sources)
            for name in dict.fromkeys(entries):
                rows[name] = self._check_entry(name)
            verdicts = {r["verdict"] for r in rows.values()}
            verdict = next(v for v in ("FAIL", "UNKNOWN", "PROBABLY_VALID", "VALID") if v in verdicts)
            result = {"verdict": verdict, "modules": dict(self.modules.stats)}
            if verdict in ("VALID", "PROBABLY_VALID"):
                result["error_upper"] = str(0 if verdict == "VALID" else self._delta)
        except (Unknown, ValueError, SyntaxError, RecursionError, TypeError, OSError,
                ImportError, OverflowError, MemoryError, RuntimeError, KeyError) as exc:
            result = {"verdict": "UNKNOWN", "reason": str(exc) or type(exc).__name__}
        result.update(entries=rows, session_delta=str(self._delta), trials=self.trials,
                      scope="entire session", total_ms=round((perf_counter()-start)*1000, 4),
                      submitted=sum(r["submitted"] for r in rows.values()),
                      reused=sum(r["reused"] for r in rows.values()))
        return result


def manifest(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return {name: (path.parent/file).read_text(encoding="utf-8-sig")
            for name, file in data["modules"].items()}, data["entries"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path, nargs="*")
    parser.add_argument("--jsonl", action="store_true", help="read source snapshots or changes from stdin")
    parser.add_argument("--delta", default="1/18446744073709551616")
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument("--max-states", type=int, default=500000)
    opt = parser.parse_args()
    if opt.jsonl == bool(opt.snapshots):
        parser.error("choose either manifests or --jsonl")
    try:
        session = Session(opt.delta, exact=opt.exact, limit=opt.max_states,
                          timeout_ms=opt.timeout_ms, explain=opt.explain)
    except (Unknown, ValueError) as exc:
        parser.error(str(exc))
    code = 0
    for request in (sys.stdin if opt.jsonl else opt.snapshots):
        try:
            if opt.jsonl:
                data = json.loads(request)
                if not isinstance(data, dict) or ("changes" in data) == ("sources" in data):
                    raise ValueError("provide exactly one of sources and changes")
                if "changes" in data:
                    out = session.update(data["changes"], data.get("entries"))
                else:
                    out = session.check(data["sources"], data["entries"])
            else:
                sources, entries = manifest(request)
                out = session.check(sources, entries)
        except (KeyError, OSError, ValueError, TypeError, AttributeError) as exc:
            out = {"verdict": "UNKNOWN", "reason": str(exc)}
        print(json.dumps(out, indent=None if opt.jsonl else 2), flush=True)
        code = max(code, {"FAIL": 1, "UNKNOWN": 2}.get(out["verdict"], 0))
    return code


if __name__ == "__main__":
    sys.exit(main())
