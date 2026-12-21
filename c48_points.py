"""Finite function-pointer flow proofs from native LLVM use facts.

An eligible component has no unknown incoming origin or unmodelled sink.
The untrusted worklist proposes sets. The consumer checks local inclusions
without running that worklist and reconstructs every call obligation itself.
"""

from collections import Counter, defaultdict, deque

from c47_check import index, require, sequence


class PointerGraph:
    def __init__(self, module, world):
        native = module.rv46
        self.rows = rows = native["pointer48"]
        self.roots = {r["root"]: i for i, r in enumerate(rows) if r["kind"] == "function"}
        self.flags = {}
        self.active = set()
        self.stats = Counter(pointer_nodes=len(rows), pointer_roots=len(self.roots))
        incoming = [[] for r in rows]
        for i, r in enumerate(rows):
            for j in r["edges"]:
                incoming[j].append(i)
        seen = set()
        for i in self.roots.values():
            if i in seen:
                continue
            todo = [i]
            part = []
            errors = set()
            has_call = False
            signatures = set()
            roots = []
            while todo:
                j = todo.pop()
                if j in seen:
                    continue
                seen.add(j)
                part.append(j)
                n = rows[j]
                if n["blocked"]:
                    errors.add(n["blocked"])
                if n["kind"] == "public-argument" and world != "executable":
                    errors.add("public-argument")
                if n["inputs"] != len(incoming[j]):
                    errors.add("unknown-input")
                if n["kind"] == "function":
                    roots.append(n["root"])
                    signatures.add(n["signature"])
                for _, _, sig, _ in n["ends"]:
                    has_call = True
                    signatures.add(sig)
                todo.extend(n["edges"])
                todo.extend(incoming[j])
            if native["stats"]["asm"]:
                errors.add("assembly")
            if len(signatures) != 1:
                errors.add("signature")
            if not errors and not has_call:
                errors.add("no-call")
            if len(roots) * len(part) > 65536:
                errors.add("budget")
            if not errors:
                self.active.update(part)
            for fn in roots:
                self.flags[fn] = "+".join(sorted(errors)) if errors else "bounded"
        self.stats["bounded_nodes"] = len(self.active)

    def propose(self):
        sets = {i: set() for i in self.active}
        pending = deque()
        for j in self.roots.values():
            if j in sets:
                pending.append((j, j))
        while pending:
            j, f = pending.popleft()
            if f in sets[j]:
                continue
            sets[j].add(f)
            pending.extend((k, f) for k in self.rows[j]["edges"])
        return [[i, sorted(sets[i])] for i in sorted(sets)]

    def check(self, witness):
        rows = self.rows
        values = {}
        for item in sequence(witness, len(self.active)):
            require(len(sequence(item, 2)) == 2, "pointer row")
            key, targets = item
            i = index(key, len(rows))
            require(i in self.active and i not in values, "unmodelled or repeated pointer")
            labels = set()
            for root in sequence(targets, len(self.roots)):
                r = index(root, len(rows))
                require(
                    r in self.active and rows[r]["kind"] == "function" and r not in labels,
                    "invalid pointer target",
                )
                labels.add(r)
            require(bool(labels), "empty pointer set")
            values[i] = labels
        require(values.keys() == self.active, "missing pointer row")
        endpoints = defaultdict(list)
        call_edges = defaultdict(set)
        for i, labels in values.items():
            r = rows[i]
            if r["kind"] == "function":
                require(labels == {i}, "wrong function seed")
            for j in r["edges"]:
                require(labels <= values[j], "uncovered pointer flow")
            for caller, ins, sig, indirect in r["ends"]:
                self.stats["resolved_indirect"] += int(indirect)
                for k in sorted(labels):
                    require(rows[k]["signature"] == sig, "wrong call signature")
                    name = rows[k]["root"]
                    endpoints[name].append((caller, ins))
                    call_edges[caller].add(name)
                    self.stats["target_edges"] += 1
        return endpoints, call_edges
