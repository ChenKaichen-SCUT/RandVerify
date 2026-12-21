"""Incremental linked verification for a single process with a stable toolchain."""

import json
from collections import OrderedDict
from copy import deepcopy
from time import perf_counter_ns

from c47 import ms
from c48 import structured_cover
from c_clang import compile_units


class _Cache:
    """Local compiler products only. Do not load cache entries from other processes."""

    def __init__(self, capacity):
        self.entries = OrderedDict()
        self.capacity = capacity
        self.total = 0
        self.linked = None
        self.cert = None

    def get(self, key):
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key]
        return None

    def put(self, key, ssa):
        size = len(key[-1]) + len(ssa)
        if size > self.capacity:
            return
        while self.total + size > self.capacity:
            old, data = self.entries.popitem(last=False)
            self.total -= len(old[-1]) + len(data)
        self.entries[key] = ssa
        self.total += size

    def remember(self, blob, module, meta):
        # A change anywhere in the linked program invalidates all use, memory,
        # SCC and proof facts, even if a certified function itself did not change.
        self.cert = None
        self.linked = None
        self.native = json.dumps(module.rv46)
        self.version = meta["native_llvm"]
        self.linked = blob

    def restore(self, module, meta):
        module.rv46 = json.loads(self.native)
        meta.update(native_llvm=self.version, native_hit=True)


class Session:
    """Single-threaded LLVM 18 C checks with fresh preprocessing and exact replay.

    Unit budget counts input and output bytes. Additionally keep just the last
    linked module's raw native facts and early proof. Never cache a verdict.
    """

    def __init__(self, unit_bytes=64 << 20):
        self._cache = _Cache(unit_bytes)

    def verify(self, sources, *, defines=(), data_model="LP64", world="open", explain=False):
        start = perf_counter_ns()
        cache = self._cache
        with compile_units(
            sources, defines, data_model, modular=True, linked=True, cache=cache
        ) as (_, ms_, meta):
            cert = cache.cert
            if cert and cert["proof"]["world"] != world:
                cert = None

            def save(m, trace, labels, proof, claims):
                cache.cert = deepcopy(proof)

            result = structured_cover(
                ms_, world=world, arm="C", provided=cert, observer=save, explain=explain
            )
        result.update(compiler=meta, engine_ms=result["total_ms"], total_ms=ms(start))
        return result
