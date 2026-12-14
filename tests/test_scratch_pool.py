# test_scratch_pool.py — the GPU scratch-buffer pool behind
# Runtime::alloc_scratch(): MG_SCRATCH_POOL_MB sizing, empty_cache(),
# purgeable caching (buffers are volatile only while cached, and a buffer
# macOS discarded is dropped, never reused), least-recently-released
# eviction, Metal memory really freed by eviction and empty_cache(),
# emptying the pool and then retrying once when an allocation fails, and
# results that do not depend on the pool.
#
# MG_SCRATCH_POOL_MB is read once, when the runtime is constructed, so its
# variants run in subprocesses. In-process tests use whatever pool the
# ambient environment configured and skip when it is disabled.
# SPDX-License-Identifier: Apache-2.0
import functools
import json
import time

import numpy as np
import pytest

from conftest import has_gpu, run_python

mg = pytest.importorskip("metal_graph")
core = mg._core

KIB = 1024
MIB = 1024 * KIB
# Metal suballocates buffers smaller than a page from shared pages, which
# ignore purgeable state and may stay allocated after the buffer is freed.
PAGE = 16 * KIB
NON_VOLATILE = 2  # MTL::PurgeableStateNonVolatile
STATS_KEYS = {"capacity_bytes", "cached_bytes", "entries", "entry_bytes",
              "volatile_entries", "hits", "misses", "purged"}

# Subprocess baseline: pin off ambient settings that change what the pool
# does. An empty MG_SCRATCH_POOL_MB means unset (the default capacity).
BASE_ENV = {"MG_REQUIRE_GPU": "1", "MG_FORCE_CPU": "0",
            "MG_DEBUG_POISON_SCRATCH": "0", "MG_SCRATCH_POOL_MB": ""}


def stats():
    s = core._scratch_pool_stats()
    assert set(s) == STATS_KEYS
    assert s["entries"] == len(s["entry_bytes"])
    assert s["cached_bytes"] == sum(s["entry_bytes"])
    assert 0 <= s["volatile_entries"] <= s["entries"]
    return s


def _require_gpu():
    if not has_gpu():
        pytest.skip("no Metal device")


def _freed_since(base, expected, timeout=2.0):
    """Bytes of Metal allocation freed since `base`. Waits up to `timeout`
    seconds for at least `expected`, in case Metal drops its own references
    to buffers that a finished command buffer used a little later."""
    deadline = time.monotonic() + timeout
    while True:
        freed = base - core._debug_device_allocated_bytes()
        if freed >= expected or time.monotonic() >= deadline:
            return freed
        time.sleep(0.01)


@pytest.fixture
def pool():
    """In-process pool: skip without a GPU or when the environment
    disabled it; leave it empty for the next test."""
    _require_gpu()
    if stats()["capacity_bytes"] == 0:
        pytest.skip("scratch pool disabled by the environment")
    mg.empty_cache()
    yield
    mg.empty_cache()


@pytest.fixture
def gpu_mode(pool):
    mg.set_execution("gpu")
    yield
    mg.set_execution("auto")


@pytest.fixture(scope="module")
def gpu_graph():
    # Big enough for the GPU top-k select (V >= 4096) and for scratch
    # buffers of at least 16 KiB: Metal suballocates smaller buffers, and
    # those ignore purgeable state.
    rng = np.random.default_rng(7)
    n, m = 20000, 200000
    src = rng.integers(0, n // 2, m).astype(np.uint32)  # upper half dangles
    dst = rng.integers(0, n, m).astype(np.uint32)
    return mg.Graph.from_edges(src, dst, num_vertices=n)


def _queries(n, rng_seed=9, batch=11):
    rng = np.random.default_rng(rng_seed)
    offs = np.zeros(batch + 1, np.uint64)
    np.cumsum(rng.integers(1, 4, batch), out=offs[1:])
    seeds = rng.integers(0, n, int(offs[-1])).astype(np.uint32)
    weights = rng.uniform(0.5, 1.5, int(offs[-1])).astype(np.float32)
    return seeds, weights, offs


def _result(code, env, timeout=300):
    r = run_python(code, env, timeout=timeout)
    assert r.returncode == 0, r.stderr
    lines = [s for s in r.stdout.splitlines() if s.startswith("RESULT ")]
    assert lines, r.stdout + r.stderr
    return json.loads(lines[-1][len("RESULT "):])


# ---------------------------------------------------------------------------
# empty_cache() and the pool in this process
# ---------------------------------------------------------------------------

def test_empty_cache_is_public_and_leaves_the_pool_empty():
    assert "empty_cache" in mg.__all__
    assert mg.empty_cache.__doc__
    released = mg.empty_cache()
    assert type(released) is int and released >= 0
    s = stats()
    assert s["cached_bytes"] == 0 and s["entries"] == 0
    assert mg.empty_cache() == 0


@pytest.mark.gpu
def test_empty_cache_releases_what_a_gpu_run_cached(gpu_mode, gpu_graph):
    first = mg.pagerank(gpu_graph, tol=1e-9, max_iter=50)
    assert mg.last_run_info()["path"] == "gpu"
    before = stats()
    assert before["entries"] > 0 and before["cached_bytes"] > 0
    assert before["cached_bytes"] <= before["capacity_bytes"]
    # The V-sized buffers (80 KB) are cached purgeable, so macOS can reclaim
    # them without empty_cache().
    big = sum(b >= 64 * KIB for b in before["entry_bytes"])
    assert big > 0 and before["volatile_entries"] >= big

    device_before = core._debug_device_allocated_bytes()
    released = mg.empty_cache()
    assert type(released) is int
    assert released == before["cached_bytes"]
    # The buffers are freed, not just forgotten: Metal's allocation drops by
    # at least the page-sized ones (each rounded up to whole pages).
    paged = sum(b for b in before["entry_bytes"] if b >= PAGE)
    assert _freed_since(device_before, paged) >= paged
    after = stats()
    assert after["cached_bytes"] == 0 and after["entries"] == 0
    assert after["capacity_bytes"] == before["capacity_bytes"]
    assert mg.empty_cache() == 0

    # The pool stays enabled: the next run refills it, the one after
    # reuses those buffers, and neither changes a bit of the result.
    second = mg.pagerank(gpu_graph, tol=1e-9, max_iter=50)
    refilled = stats()
    assert refilled["entries"] > 0
    third = mg.pagerank(gpu_graph, tol=1e-9, max_iter=50)
    assert stats()["hits"] > refilled["hits"]
    assert first.tobytes() == second.tobytes() == third.tobytes()


@pytest.mark.gpu
def test_buffers_in_use_are_non_volatile(pool):
    # A volatile buffer in use could lose its contents to memory pressure
    # mid-computation (e.g. between two command batches), so every buffer
    # handed out must be non-volatile, whichever way it was obtained.
    nbytes = 256 * KIB  # >= PAGE, so the buffer honors purgeable state
    assert core._debug_scratch_cycle(nbytes) == NON_VOLATILE  # fresh
    s0 = stats()
    assert s0["entry_bytes"] == [nbytes] and s0["volatile_entries"] == 1
    assert core._debug_scratch_cycle(nbytes) == NON_VOLATILE  # reused
    s1 = stats()
    assert s1["hits"] == s0["hits"] + 1
    assert s1["volatile_entries"] == 1  # volatile again once released
    assert core._debug_purge_scratch_pool() == 1
    # The replacement for a buffer macOS discarded.
    assert core._debug_scratch_cycle(nbytes) == NON_VOLATILE
    s2 = stats()
    assert s2["purged"] == s1["purged"] + 1
    assert s2["misses"] == s1["misses"] + 1


@pytest.mark.gpu
def test_discarded_buffers_are_dropped_not_reused(pool):
    nbytes = 256 * KIB  # >= PAGE, so the buffer honors purgeable state
    core._debug_scratch_cycle(nbytes)
    s0 = stats()
    assert s0["entry_bytes"] == [nbytes]
    assert s0["volatile_entries"] == 1  # cached buffers are purgeable
    # What macOS may do to a cached (volatile) buffer under memory pressure.
    assert core._debug_purge_scratch_pool() == 1
    core._debug_scratch_cycle(nbytes)
    s1 = stats()
    assert s1["purged"] == s0["purged"] + 1
    assert s1["hits"] == s0["hits"]
    assert s1["misses"] == s0["misses"] + 1
    assert s1["entry_bytes"] == [nbytes]  # the fresh replacement is cached
    core._debug_scratch_cycle(nbytes)  # an intact cached buffer is reused
    s2 = stats()
    assert s2["hits"] == s1["hits"] + 1
    assert s2["purged"] == s1["purged"]


@pytest.mark.gpu
def test_results_identical_after_cached_buffers_are_discarded(gpu_mode,
                                                              gpu_graph):
    seeds, weights, offs = _queries(gpu_graph.num_vertices)

    def run():
        arrays = [mg.pagerank(gpu_graph, tol=1e-9, max_iter=50)]
        arrays += mg.ppr_topk(gpu_graph, seeds, weights, offs, k=16,
                              tol=1e-9, max_iter=60)
        arrays += mg.hits(gpu_graph, tol=1e-9, max_iter=50)
        assert mg.last_run_info()["path"] == "gpu"
        return [np.ascontiguousarray(a).tobytes() for a in arrays]

    expected = run()
    assert core._debug_purge_scratch_pool() > 0
    before = stats()
    assert run() == expected
    assert stats()["purged"] > before["purged"]


@pytest.mark.gpu
def test_failed_allocation_empties_the_pool_then_retries_once(pool):
    # fail_allocations=n makes the hook's first n Metal allocations fail as
    # if the device were out of memory. 512 KiB is outside 256 KiB's reuse
    # window (and vice versa), so each request below allocates.
    old, new = 256 * KIB, 512 * KIB
    core._debug_scratch_cycle(old)
    assert stats()["entry_bytes"] == [old]
    # One failure: the pool is emptied, then the retry succeeds. Retrying
    # before emptying would leave `old` cached; not retrying would raise.
    assert core._debug_scratch_cycle(new, fail_allocations=1) == NON_VOLATILE
    assert stats()["entry_bytes"] == [new]
    # Two failures: the one retry fails too, so out of memory, with the pool
    # emptied. (A second retry would have succeeded.)
    with pytest.raises(RuntimeError, match="allocation failed"):
        core._debug_scratch_cycle(old, fail_allocations=2)
    s = stats()
    assert s["entries"] == 0 and s["cached_bytes"] == 0
    # A real failure (no Metal device can allocate 2**62 bytes) also leaves
    # the pool empty.
    core._debug_scratch_cycle(old)
    with pytest.raises(RuntimeError, match="allocation failed"):
        core._debug_scratch_cycle(1 << 62)
    s = stats()
    assert s["entries"] == 0 and s["cached_bytes"] == 0
    # Injected failures a call did not use do not outlive it (this request
    # is served from the pool), and the pool keeps caching afterwards.
    core._debug_scratch_cycle(old)
    core._debug_scratch_cycle(old, fail_allocations=2)
    assert core._debug_scratch_cycle(new) == NON_VOLATILE
    assert stats()["entry_bytes"] == [old, new]


# ---------------------------------------------------------------------------
# MG_SCRATCH_POOL_MB (subprocess-isolated)
# ---------------------------------------------------------------------------

CAPACITY_CODE = r"""
import json
import metal_graph as mg
print("RESULT " + json.dumps(mg._core._scratch_pool_stats()["capacity_bytes"]))
"""


@functools.lru_cache(maxsize=None)
def _capacity(pool_mb, poison="0"):
    return _result(CAPACITY_CODE, {**BASE_ENV, "MG_SCRATCH_POOL_MB": pool_mb,
                                   "MG_DEBUG_POISON_SCRATCH": poison})


@pytest.mark.gpu
@pytest.mark.parametrize("pool_mb,expected", [
    ("0", 0),
    ("-4", 0),
    ("3", 3 * MIB),
    ("2048", 2048 * MIB),  # above the 1 GiB default ceiling
    ("17592186044416", 2**64 - 1),  # 2**44 MiB saturates instead of wrapping
])
def test_pool_size_knob(pool_mb, expected):
    _require_gpu()
    assert _capacity(pool_mb) == expected


@pytest.mark.gpu
@pytest.mark.parametrize("pool_mb", ["abc", "8MB", "1.5", "0x10"])
def test_unparsable_pool_size_keeps_the_default(pool_mb):
    _require_gpu()
    default = _capacity("")
    assert 0 < default <= 1 << 30
    assert _capacity(pool_mb) == default


@pytest.mark.gpu
def test_poisoned_scratch_bypasses_the_pool():
    _require_gpu()
    assert _capacity("", poison="1") == 0


CPU_ONLY_CODE = r"""
import json
import numpy as np
import metal_graph as mg
assert not mg.has_gpu()
g = mg.Graph.from_edges(np.array([0, 1, 2], np.uint32),
                        np.array([1, 2, 0], np.uint32), num_vertices=3)
mg.pagerank(g)
mg.hits(g)
released = mg.empty_cache()
print("RESULT " + json.dumps({"released": released,
                              "stats": mg._core._scratch_pool_stats()}))
"""


def test_cpu_only_mode_has_no_pool():
    r = _result(CPU_ONLY_CODE, {"MG_FORCE_CPU": "1", "MG_REQUIRE_GPU": "0",
                                "MG_SCRATCH_POOL_MB": "64"})
    assert r["released"] == 0
    assert r["stats"] == {"capacity_bytes": 0, "cached_bytes": 0,
                          "entries": 0, "volatile_entries": 0,
                          "entry_bytes": [], "hits": 0, "misses": 0,
                          "purged": 0}


# Two passes of every GPU operation that allocates scratch, empty_cache(),
# and a third pass; reports pool snapshots and per-operation output digests.
WORKLOAD_CODE = r"""
import hashlib
import json
import numpy as np
import metal_graph as mg
from metal_graph import _core

out = {"init": _core._scratch_pool_stats(), "max_cached": 0, "max_entry": 0}


def note():
    s = _core._scratch_pool_stats()
    assert s["cached_bytes"] == sum(s["entry_bytes"]), s
    out["max_cached"] = max(out["max_cached"], s["cached_bytes"])
    out["max_entry"] = max([out["max_entry"]] + s["entry_bytes"])
    return s


mg.set_execution("gpu")
rng = np.random.default_rng(23)
n, m = 20000, 200000
src = rng.integers(0, n // 2, m).astype(np.uint32)  # upper half dangles
dst = rng.integers(0, n, m).astype(np.uint32)
w = rng.uniform(0.0, 2.0, m).astype(np.float32)
w[::7] = 0.0
graphs = [mg.Graph.from_edges(src, dst, weights=wt, num_vertices=n)
          for wt in (None, w)]
pers = rng.uniform(0.0, 1.0, n)
pers[rng.integers(0, n, n // 3)] = 0.0
B = 11
offs = np.zeros(B + 1, np.uint64)
np.cumsum(rng.integers(1, 4, B), out=offs[1:])
seeds = rng.integers(0, n, int(offs[-1])).astype(np.uint32)
sw = rng.uniform(0.5, 1.5, int(offs[-1])).astype(np.float32)


def workload():
    digests = {}
    for gi, g in enumerate(graphs):
        runs = {
            "pagerank": lambda: [mg.pagerank(g, tol=1e-9, max_iter=60)],
            "personalized": lambda: [mg.pagerank(
                g, tol=1e-9, max_iter=60, personalization=pers)],
            "ppr_topk": lambda: list(mg.ppr_topk(
                g, seeds, sw, offs, k=32, tol=1e-9, max_iter=100)),
            "hits": lambda: list(mg.hits(g, tol=1e-9, max_iter=60)),
            "wcc": lambda: [mg.experimental.wcc(g)],
        }
        for name, run in runs.items():
            arrays = run()
            assert mg.last_run_info()["path"] == "gpu", name
            h = hashlib.sha1()
            for a in arrays:
                h.update(np.ascontiguousarray(a).tobytes())
            digests[f"{gi}:{name}"] = h.hexdigest()
            note()
    return digests


first = workload()
second = workload()
out["populated"] = note()
out["released"] = mg.empty_cache()
out["trimmed"] = _core._scratch_pool_stats()
out["released_again"] = mg.empty_cache()
third = workload()
out["final"] = note()
out["digests"] = [first, second, third]
print("RESULT " + json.dumps(out))
"""


@functools.lru_cache(maxsize=None)
def _workload(pool_mb):
    return _result(WORKLOAD_CODE, {**BASE_ENV, "MG_SCRATCH_POOL_MB": pool_mb})


@pytest.mark.gpu
def test_default_pool_caches_reuses_and_trims():
    _require_gpu()
    r = _workload("")
    cap = r["init"]["capacity_bytes"]
    assert 0 < cap <= 1 << 30
    populated = r["populated"]
    assert populated["entries"] > 0
    assert populated["hits"] > 0  # later passes reused cached buffers
    assert MIB < r["max_cached"] <= cap  # more than the 1 MiB case may keep
    assert r["released"] == populated["cached_bytes"]
    assert r["trimmed"]["cached_bytes"] == 0
    assert r["trimmed"]["entries"] == 0
    assert r["released_again"] == 0
    assert r["final"]["entries"] > 0  # still pooling after empty_cache()
    first, second, third = r["digests"]
    assert first == second == third


@pytest.mark.gpu
def test_disabled_pool_never_caches():
    _require_gpu()
    r = _workload("0")
    for key in ("init", "populated", "trimmed", "final"):
        s = r[key]
        assert s["capacity_bytes"] == 0, key
        assert s["cached_bytes"] == 0 and s["entries"] == 0, key
        assert s["hits"] == 0 and s["misses"] == 0, key
    assert r["max_cached"] == 0
    assert r["released"] == 0 and r["released_again"] == 0
    first, second, third = r["digests"]
    assert first == second == third


@pytest.mark.gpu
def test_small_pool_respects_its_capacity():
    _require_gpu()
    r = _workload("1")
    assert r["init"]["capacity_bytes"] == MIB
    assert 0 < r["max_cached"] <= MIB
    assert r["max_entry"] <= MIB
    assert r["populated"]["entries"] > 0
    assert r["populated"]["hits"] > 0
    first, second, third = r["digests"]
    assert first == second == third


@pytest.mark.gpu
def test_results_do_not_depend_on_the_pool():
    _require_gpu()
    pooled = _workload("")["digests"][0]
    assert len(pooled) == 10  # 5 operations x {unweighted, weighted}
    assert _workload("0")["digests"][0] == pooled
    assert _workload("1")["digests"][0] == pooled


# A request for n bytes reuses the smallest cached buffer of n..1.25 n +
# 4 KiB bytes; none of these sizes falls in another's window except 290 KiB,
# which takes the 300 KiB buffer.
LRU_CODE = r"""
import json
from metal_graph import _core
snaps = []
for kib in (300, 100, 200, 290, 500, 2048, 150):
    _core._debug_scratch_cycle(kib * 1024)
    snaps.append(_core._scratch_pool_stats())
print("RESULT " + json.dumps(snaps))
"""


@pytest.mark.gpu
def test_eviction_is_least_recently_released_first():
    _require_gpu()
    snaps = _result(LRU_CODE, {**BASE_ENV, "MG_SCRATCH_POOL_MB": "1"})
    assert [[b // KIB for b in s["entry_bytes"]] for s in snaps] == [
        [300],
        [300, 100],
        [300, 100, 200],
        # Reusing the 300 KiB buffer makes it the most recently released.
        [100, 200, 300],
        # Caching 500 KiB overflows 1 MiB: the oldest (100 KiB) goes first.
        [200, 300, 500],
        # Larger than the whole pool: freed, never cached.
        [200, 300, 500],
        # 200 KiB is outside 150 KiB's window, so a new buffer is allocated,
        # and caching it evicts the oldest again.
        [300, 500, 150],
    ]
    assert [s["hits"] for s in snaps] == [0, 0, 0, 1, 1, 1, 1]
    assert [s["misses"] for s in snaps] == [1, 2, 3, 3, 4, 5, 6]
    assert all(s["cached_bytes"] <= MIB for s in snaps)


# 300, 500 and 700 KiB fall in none of each other's reuse windows, so every
# cycle allocates a new buffer, and caching it under a 1 MiB cap evicts
# older ones. Reports Metal's allocation after each cycle and after
# empty_cache(), relative to the start.
FREED_CODE = r"""
import json
import metal_graph as mg
from metal_graph import _core
device_bytes = _core._debug_device_allocated_bytes
base = device_bytes()
growth = []
for _ in range(8):
    for kib in (300, 500, 700):
        _core._debug_scratch_cycle(kib * 1024)
        growth.append(device_bytes() - base)
stats = _core._scratch_pool_stats()
released = mg.empty_cache()
print("RESULT " + json.dumps({"growth": growth, "stats": stats,
                              "released": released,
                              "trimmed": device_bytes() - base}))
"""


@pytest.mark.gpu
def test_evicted_and_trimmed_buffers_are_freed():
    _require_gpu()
    r = _result(FREED_CODE, {**BASE_ENV, "MG_SCRATCH_POOL_MB": "1"})
    s = r["stats"]
    assert s["capacity_bytes"] == MIB
    assert s["misses"] == 24 and s["hits"] == 0  # ~12 MiB allocated in all
    assert s["entry_bytes"] == [700 * KIB]
    # Evicted buffers are freed: Metal never holds more than the pool's
    # capacity, plus page rounding (at most 2 buffers are cached at once).
    assert len(r["growth"]) == 24
    assert max(r["growth"]) <= MIB + 4 * PAGE
    # And so are the ones empty_cache() releases.
    assert r["released"] == 700 * KIB
    assert r["trimmed"] <= PAGE
