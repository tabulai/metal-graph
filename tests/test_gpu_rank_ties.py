# test_gpu_rank_ties.py — GPU PageRank / ppr_topk numerics regressions.
#
# * Exact rank ties stay exact on the GPU. The rescaled iteration stores
#   contrib = rank / ows, and audit boundaries also write the raw rank to a
#   separate buffer that is emitted, so outputs are never rebuilt as
#   fl(fl(r / ows) * ows), which shifted tied vertices with different
#   out-degrees by 1-3 ulps and broke the ascending-id tie rule (e.g. 790 of
#   4000 top-k ids differed from the CPU path on a star).
# * The emitted raw rank is the FINAL iterate, also when max_iter stops a
#   run mid-way, and batched PPR lanes that freeze at an earlier audit
#   boundary keep theirs while the other lanes continue (raw stores are
#   lane-masked in every degree bin).
# * Isolated seeds enter the dangling mass analytically, so many isolated
#   seeds per query keep base-level fp32 accuracy (a serial fp32 sum over
#   them gave ~2-3e-5 L1 error, ~75x more, at ~1000 seeds per query).
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from conftest import has_gpu, run_python

mg = pytest.importorskip("metal_graph")

pytestmark = pytest.mark.gpu

ALPHA = 0.85
TOPK_TIE_SLACK = 2048  # MG_TOPK_TIE_SLACK: cap = k + slack candidate slots


@pytest.fixture
def gpu_env(monkeypatch):
    if not has_gpu():
        pytest.skip("no Metal device")
    for name in ("MG_E_GPU_MIN", "MG_E_GPU_MIN_PPR", "MG_E_GPU_MIN_PAGERANK",
                 "MG_GPU_TOPK", "MG_PPR_SPARSE_MAX_VERTICES",
                 "MG_PPR_SPARSE_MAX_EDGES"):
        monkeypatch.delenv(name, raising=False)
    yield monkeypatch
    mg.set_execution("auto")



@pytest.mark.parametrize("personalized", [False, True])
def test_first_gpu_pagerank_and_parallel_gather_match_repeated_runs(
        gpu_env, personalized):
    # A fresh process exercises the early initialization dispatch. Rebuild
    # the graph with one host thread so the serial and parallel gather plans
    # must agree, including tiled rows in different chunks.
    run = run_python(f"""
import os

import metal_graph as mg
import numpy as np

cycle = np.arange(60_000, dtype=np.uint32)
spokes = np.arange(5_000, dtype=np.uint32)
hubs = np.array([13_000, 31_000, 49_000], dtype=np.uint32)
extra_src = np.arange(6_000, 12_000, dtype=np.uint32)
src = np.concatenate([cycle, np.tile(spokes, hubs.size), extra_src])
dst = np.concatenate([np.roll(cycle, -1), np.repeat(hubs, spokes.size),
                      60_000 + extra_src % 1_300])
weights = None
personalization = None
if {personalized!r}:
    weights = np.ones(src.size, dtype=np.float32)
    weights[::131] = 0.0
    personalization = {{0: 0.75, 69_990: 0.25}}

def build():
    return mg.Graph.from_edges(src, dst, weights=weights, num_vertices=70_000)

def pagerank(graph):
    ranks = mg.pagerank(graph, personalization=personalization,
                        tol=1e-10, max_iter=17)
    info = mg.last_run_info()
    assert info["path"] == "gpu"
    return ranks, info["iterations"]

def ppr(graph):
    return mg.ppr_topk(graph, [0, 49_000, 69_990], [1.0, 1.0, 1.0],
                       [0, 2, 3], k=32, max_iter=9)

mg.set_execution("gpu")
parallel = build()
first_ranks, first_iters = pagerank(parallel)
repeat_ranks, repeat_iters = pagerank(parallel)
assert first_iters == repeat_iters
np.testing.assert_array_equal(first_ranks, repeat_ranks)
ids, scores = ppr(parallel)

os.environ["MG_THREADS"] = "1"
serial = build()
serial_ranks, serial_iters = pagerank(serial)
assert first_iters == serial_iters
np.testing.assert_array_equal(first_ranks, serial_ranks)
serial_ids, serial_scores = ppr(serial)
np.testing.assert_array_equal(ids, serial_ids)
np.testing.assert_array_equal(scores, serial_scores)
""", {"MG_REQUIRE_GPU": "1", "MG_THREADS": "4", "MG_DEBUG_POISON_SCRATCH": "1"})
    assert run.returncode == 0, run.stdout + run.stderr


def _star(n_leaves, first_leaf=1, n_vertices=None, weighted=False):
    """Hub 0 -> leaves first_leaf..first_leaf+L-1; leaf i -> hub with
    (i % 5) + 1 parallel edges.

    Every leaf has the same single in-edge, so all leaf ranks are exactly
    equal, while their out-degrees (1..5) and out-weight sums differ. Ids
    outside the star are isolated vertices."""
    leaves = np.arange(first_leaf, first_leaf + n_leaves, dtype=np.uint32)
    back = np.repeat(leaves, leaves % 5 + 1)
    src = np.concatenate([np.zeros(n_leaves, np.uint32), back])
    dst = np.concatenate([leaves, np.zeros(back.size, np.uint32)])
    w = None
    if weighted:
        # Hub edges all weigh 1.5 (keeps the leaves tied); every back edge
        # weighs 0.75, so the leaves' out-weight sums are 0.75..3.75.
        w = np.where(src == 0, 1.5, 0.75).astype(np.float32)
    n = n_vertices if n_vertices is not None else first_leaf + n_leaves
    return mg.Graph.from_edges(src, dst, weights=w, directed=True,
                               num_vertices=n)


@pytest.mark.parametrize("audit", ["1", "3", "5"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("personalized", [False, True])
def test_gpu_pagerank_keeps_exact_leaf_ties(gpu_env, audit, weighted,
                                            personalized):
    gpu_env.setenv("MG_PR_AUDIT_INTERVAL", audit)
    n_leaves = 2000
    g = _star(n_leaves, weighted=weighted)
    pers = None
    if personalized:
        pers = np.zeros(n_leaves + 1, np.float32)
        pers[0] = 1.0
    mg.set_execution("gpu")
    r = np.asarray(mg.pagerank(g, alpha=ALPHA, tol=1e-9, max_iter=200,
                               personalization=pers))
    assert mg.last_run_info()["path"] == "gpu"
    leaves = r[1:]
    assert np.unique(leaves).size == 1, np.unique(leaves)
    order = np.argsort(-r, kind="stable")
    assert order[0] == 0
    np.testing.assert_array_equal(order[1:11], np.arange(1, 11))
    mg.set_execution("cpu")
    r_cpu = np.asarray(mg.pagerank(g, alpha=ALPHA, tol=1e-9, max_iter=200,
                                   personalization=pers))
    np.testing.assert_allclose(r, r_cpu, rtol=2e-5, atol=1e-9)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("personalized", [False, True])
def test_gpu_pagerank_zero_in_degree_vertices_tie(gpu_env, weighted,
                                                  personalized):
    # Every vertex without in-edges gets rank p[v] * ((1 - a) + a * D),
    # whatever its out-degree; with uniform teleport these are all equal.
    # Sources have out-degrees 1..13; ids above them are isolated vertices.
    rng = np.random.default_rng(5)
    core, n_src, n_iso = 3000, 3000, 1500
    n = core + n_src + n_iso
    src = [rng.integers(0, core, 24000)]
    dst = [rng.integers(0, core, 24000)]
    sources = np.arange(core, core + n_src)
    for z in sources:
        deg = int(z % 13) + 1
        src.append(np.full(deg, z))
        dst.append(rng.integers(0, core, deg))
    src = np.concatenate(src).astype(np.uint32)
    dst = np.concatenate(dst).astype(np.uint32)
    w = rng.uniform(0.25, 4.0, src.size).astype(np.float32) if weighted else None
    g = mg.Graph.from_edges(src, dst, weights=w, directed=True, num_vertices=n)
    zero_in = np.nonzero(np.bincount(dst, minlength=n) == 0)[0]
    assert zero_in.size >= n_src + n_iso
    pers = None
    if personalized:  # equal teleport weight on every zero-in-degree vertex
        pers = np.full(n, 0.5, np.float32)
        pers[zero_in] = 2.0
    mg.set_execution("gpu")
    r = np.asarray(mg.pagerank(g, alpha=ALPHA, tol=1e-8, max_iter=200,
                               personalization=pers))
    assert np.unique(r[zero_in]).size == 1
    mg.set_execution("cpu")
    r_cpu = np.asarray(mg.pagerank(g, alpha=ALPHA, tol=1e-8, max_iter=200,
                                   personalization=pers))
    np.testing.assert_allclose(r, r_cpu, rtol=2e-5, atol=1e-10)


def _ppr(g, queries, k, weights=None, **kw):
    seeds = np.concatenate([np.asarray(q, np.uint32) for q in queries])
    offs = np.zeros(len(queries) + 1, np.uint64)
    np.cumsum([len(q) for q in queries], out=offs[1:])
    w = np.ones(seeds.size, np.float32) if weights is None else weights
    ids, scores = mg.ppr_topk(g, seeds, w, offs, k=k, alpha=ALPHA, **kw)
    return np.asarray(ids).copy(), np.asarray(scores).copy()


def _gpu_vs_cpu_topk(gpu_env, g, queries, k, gpu_topk, **kw):
    gpu_env.setenv("MG_GPU_TOPK", gpu_topk)
    mg.set_execution("gpu")
    ids_g, sc_g = _ppr(g, queries, k, **kw)
    assert mg.last_run_info()["path"] == "gpu"
    mg.set_execution("cpu")
    ids_c, sc_c = _ppr(g, queries, k, **kw)
    np.testing.assert_array_equal(ids_g, ids_c)
    np.testing.assert_allclose(sc_g, sc_c, rtol=2e-5, atol=1e-9)
    return ids_g


# k = 4000 cuts through the leaves. With 6000 leaves the >=-threshold class
# fits cap = k + 2048 (pass-0 compaction); with 12000 it overflows cap, so
# the lane compacts only the strictly greater scores and the host fills the
# tie tail by scanning users in ascending order.
@pytest.mark.parametrize("n_leaves", [6000, 12000])
@pytest.mark.parametrize("gpu_topk", ["1", "0"])  # radix select / CPU oracle
@pytest.mark.parametrize("audit", ["1", "5"])
def test_gpu_ppr_topk_tie_cut_matches_cpu(gpu_env, n_leaves, gpu_topk, audit):
    gpu_env.setenv("MG_PR_AUDIT_INTERVAL", audit)
    k = 4000
    g = _star(n_leaves)
    queries = [[0], [0, 1, 2], [5, 6], [0]]
    ids = _gpu_vs_cpu_topk(gpu_env, g, queries, k, gpu_topk, tol=1e-9,
                           max_iter=200)
    np.testing.assert_array_equal(ids[0], np.arange(k))  # hub, then leaves


@pytest.mark.parametrize("gpu_topk", ["1", "0"])
def test_gpu_ppr_topk_tie_fill_at_high_ids(gpu_env, gpu_topk):
    # 3000 tied leaves at the top of the id range overflow cap = 64 + 2048:
    # strict-greater lanes with a nonzero threshold whose host tie fill scans
    # almost every user id. Nine queries make one full tile and one partial.
    n, n_leaves, k = 8000, 3000, 64
    g = _star(n_leaves, first_leaf=n - n_leaves, n_vertices=n)
    queries = [[0]] * 4 + [[0, n - 1]] * 3 + [[0, n - 2, n - 3]] * 2
    ids = _gpu_vs_cpu_topk(gpu_env, g, queries, k, gpu_topk, tol=1e-9,
                           max_iter=200)
    np.testing.assert_array_equal(ids[0][1:], np.arange(n - n_leaves,
                                                        n - n_leaves + k - 1))


# The hub plus n tied leaves form the >=-threshold class at the k-th score:
# n + 1 = cap - 1, cap (still fits) and cap + 1 (strict-greater tie fill).
@pytest.mark.parametrize("extra", [-2, -1, 0])
def test_gpu_ppr_topk_tie_class_at_cap_boundary(gpu_env, extra):
    k = 64
    n_leaves = k + TOPK_TIE_SLACK + extra
    g = _star(n_leaves, n_vertices=4500)
    _gpu_vs_cpu_topk(gpu_env, g, [[0], [0, 3]], k, "1", tol=1e-9,
                     max_iter=200)


@pytest.mark.parametrize("max_iter", [7, 12])  # last audit batch is short
def test_gpu_fixed_budget_emits_final_iterate(gpu_env, max_iter):
    # tol is unreachable, so both paths run exactly max_iter iterations and
    # must agree to fp32 accuracy: an emitted iterate from any earlier
    # iteration is ~1e-3 off here.
    gpu_env.setenv("MG_PR_AUDIT_INTERVAL", "5")
    rng = np.random.default_rng(31)
    n = 5000
    src = rng.integers(0, n, 40000).astype(np.uint32)
    dst = (rng.integers(0, n, 40000) ** 2 % n).astype(np.uint32)  # skewed
    g = mg.Graph.from_edges(src, dst, directed=True, num_vertices=n)
    pers = rng.random(n).astype(np.float32)
    kw = dict(alpha=ALPHA, tol=1e-300, max_iter=max_iter)
    for p in (None, pers):
        out = {}
        for path in ("gpu", "cpu"):
            mg.set_execution(path)
            out[path] = np.asarray(mg.pagerank(g, personalization=p, **kw))
            assert mg.last_run_info()["iterations"] == max_iter
        np.testing.assert_allclose(out["gpu"], out["cpu"], rtol=1e-5,
                                   atol=1e-12)
    queries = [rng.integers(0, n, 3) for _ in range(10)]
    for k in (64, n):  # radix select, and full vectors through the sink
        out = {}
        for path in ("gpu", "cpu"):
            mg.set_execution(path)
            out[path] = _dense(*_ppr(g, queries, k, tol=1e-300,
                                     max_iter=max_iter), n)
            assert mg.last_run_info()["iterations"] == max_iter
        np.testing.assert_allclose(out["gpu"], out["cpu"], rtol=2e-5,
                                   atol=1e-9)


def _core_and_chains(n_vertices, seed=21):
    """Random 400-vertex core plus short chains, a dangling vertex with
    in-degree 2000 (one threadgroup per vertex) and one with in-degree 6000
    (2048-edge tiles), padded with isolated vertices to n_vertices."""
    rng = np.random.default_rng(seed)
    core = 400
    src = [rng.integers(0, core, 5000)]
    dst = [rng.integers(0, core, 5000)]
    nxt, heads = core, []
    for length in (1, 2, 3, 6, 10, 20):
        chain = np.arange(nxt, nxt + length + 1)
        src.append(chain[:-1])
        dst.append(chain[1:])
        heads.append(int(nxt))
        nxt += length + 1
    hubs = []
    for indeg in (2000, 6000):
        src.append(rng.integers(0, core, indeg))
        dst.append(np.full(indeg, nxt))
        hubs.append(int(nxt))
        nxt += 1
    assert nxt <= n_vertices
    g = mg.Graph.from_edges(np.concatenate(src).astype(np.uint32),
                            np.concatenate(dst).astype(np.uint32),
                            directed=True, num_vertices=n_vertices)
    return g, core, heads, hubs


def _dense(ids, scores, n):
    out = np.zeros((ids.shape[0], n), np.float64)
    for q in range(ids.shape[0]):
        keep = ids[q] >= 0
        out[q, ids[q][keep]] = scores[q][keep]
    return out


@pytest.mark.parametrize("audit", ["1", "2", "5"])
def test_batched_lanes_freezing_early_keep_raw_rank(gpu_env, audit):
    # Chain and hub queries converge within the first boundaries (a dangling
    # hub seed keeps all of its mass); core queries keep iterating, so those
    # lanes sit frozen through later raw stores, including the stores of the
    # threadgroup-per-vertex and tiled bins that hold the two hubs. Each lane
    # must equal its solo run bit for bit and the fp64 CPU result to fp32
    # accuracy (an overwritten frozen lane would not).
    gpu_env.setenv("MG_PR_AUDIT_INTERVAL", audit)
    n = 4500  # >= 4096, so k = 16 takes the GPU radix select
    g, core, heads, hubs = _core_and_chains(n)
    rng = np.random.default_rng(8)
    queries = [[hubs[0]], rng.integers(0, core, 3), [heads[2]],
               rng.integers(0, core, 2), [hubs[1]], [heads[3], heads[1]],
               rng.integers(0, core, 4), [heads[4]], [hubs[0], heads[5]],
               rng.integers(0, core, 2)]
    kw = dict(tol=1e-10, max_iter=300)
    for k in (n, 16):  # full vectors (sink path) and the radix select
        mg.set_execution("gpu")
        ids, sc = _ppr(g, queries, k, **kw)
        lane_iters = []
        for q, query in enumerate(queries):
            ids_q, sc_q = _ppr(g, [query], k, **kw)
            lane_iters.append(mg.last_run_info()["iterations"])
            np.testing.assert_array_equal(ids_q[0], ids[q])
            assert sc_q[0].tobytes() == sc[q].tobytes()
        assert len(set(lane_iters[:8])) > 1  # lanes froze at different times
        mg.set_execution("cpu")
        ids_c, sc_c = _ppr(g, queries, k, **kw)
        np.testing.assert_allclose(_dense(ids, sc, n), _dense(ids_c, sc_c, n),
                                   rtol=0, atol=2e-6)


def _ppr_reference(src, dst, n, seeds_per_query):
    out_deg = np.bincount(src, minlength=n).astype(np.float64)
    dangling = out_deg == 0
    safe = np.where(dangling, 1.0, out_deg)
    refs = []
    for q in seeds_per_query:
        p = np.zeros(n)
        np.add.at(p, q, 1.0)
        p /= p.sum()
        r = p.copy()
        for _ in range(500):
            contrib = np.where(dangling, 0.0, r / safe)
            acc = np.bincount(dst, weights=contrib[src], minlength=n)
            r_new = ALPHA * acc + ((1 - ALPHA) + ALPHA * r[dangling].sum()) * p
            if np.abs(r_new - r).sum() < 1e-15:
                r = r_new
                break
            r = r_new
        refs.append(r)
    return np.asarray(refs)


def test_many_isolated_seeds_accuracy_and_tile_independence(gpu_env):
    rng = np.random.default_rng(13)
    core, n = 2000, 8192  # ids >= 2000 are isolated vertices
    src = rng.integers(0, core, 16000).astype(np.uint32)
    dst = rng.integers(0, core, 16000).astype(np.uint32)
    g = mg.Graph.from_edges(src, dst, directed=True, num_vertices=n)
    isolated = np.ones(n, bool)
    isolated[src] = False
    isolated[dst] = False
    # One tile: six queries with ~900 isolated seeds each, a query without
    # isolated seeds and one whose seeds are all isolated (it is a fixed
    # point and freezes at the first audit boundary).
    queries = [rng.choice(n, 1500, replace=False) for _ in range(6)]
    queries.insert(3, rng.choice(np.nonzero(~isolated)[0], 40, replace=False))
    queries.append(rng.choice(np.nonzero(isolated)[0], 300, replace=False))
    assert min(int(isolated[q].sum()) for q in queries[:3]) > 800
    assert not isolated[queries[3]].any() and isolated[queries[7]].all()
    mg.set_execution("gpu")
    kw = dict(tol=1e-12, max_iter=200)
    ids, sc = _ppr(g, queries, n, **kw)  # k = V: full vectors (sink path)
    got = _dense(ids, sc, n)
    ref = _ppr_reference(src, dst, n, queries)
    l1 = np.abs(got - ref).sum(axis=1)
    # fp32 noise is ~3e-7 here; summing the isolated seeds serially in fp32
    # gave ~2-3e-5.
    assert l1.max() < 1.5e-6, l1
    # Isolated seeds are handled per lane: each row equals its solo run.
    for k in (n, 64):
        if k != n:
            ids, sc = _ppr(g, queries, k, **kw)  # radix select
        for q in (0, 3, 5, 7):
            ids_q, sc_q = _ppr(g, [queries[q]], k, **kw)
            np.testing.assert_array_equal(ids_q[0], ids[q])
            assert sc_q[0].tobytes() == sc[q].tobytes()


def test_isolated_only_seeds_keep_their_weights(gpu_env):
    # A query whose seeds are all isolated is a fixed point: rank == p.
    rng = np.random.default_rng(2)
    src = rng.integers(0, 3000, 20000).astype(np.uint32)
    dst = rng.integers(0, 3000, 20000).astype(np.uint32)
    n = 6000
    g = mg.Graph.from_edges(src, dst, directed=True, num_vertices=n)
    seeds = np.asarray([4000, 4500, 5999], np.uint32)
    weights = np.asarray([1.0, 2.0, 5.0], np.float32)
    offs = np.asarray([0, 3], np.uint64)
    mg.set_execution("gpu")
    ids, sc = mg.ppr_topk(g, seeds, weights, offs, k=4, alpha=ALPHA, tol=1e-9,
                          max_iter=100)
    np.testing.assert_array_equal(np.asarray(ids)[0, :3], [5999, 4500, 4000])
    np.testing.assert_allclose(np.asarray(sc)[0, :3], [0.625, 0.25, 0.125],
                               rtol=1e-6)
    assert np.asarray(sc)[0, 3] == 0.0
