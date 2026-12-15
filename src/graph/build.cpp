// build.cpp — Graph::build (plan §5): validate, symmetrize (undirected),
// canonical renumber by out-degree descending, deterministic CSR fill,
// per-orientation worklists, dangling/out_weight_sum, lazy IN transpose.
// SPDX-License-Identifier: Apache-2.0

#include "graph.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "../kernels/mg_params.h"

namespace mg {
namespace {

constexpr uint64_t k_max_stored_edges = (1ull << 31) - 1;  // int32 id ceiling
constexpr uint64_t k_max_vertices = (1ull << 31) - 1;  // int32 outputs (ids,
                                                       // parents, comp)

// Private-row scratch budget in uint32 slots: max(128 MB, 8 B per item).
constexpr std::size_t k_hist_budget_min_slots = std::size_t(32) << 20;
// Row pitch V + 16: with V = 2^k every private row would otherwise start on
// the same cache sets and the column-wise reduction would thrash.
constexpr std::size_t k_hist_row_pad = 16;

// Degree histogram over n items: for_keys(b, e, inc) calls inc(k) once per
// key occurrence of items [b, e). Counts are exact and order-independent.
// Each contiguous item chunk (one per thread) counts into its OWN row (no
// atomics: hub counters, and the degree-descending canonical ids packed into
// one cache line, would otherwise serialize every thread); rows are summed
// column-wise. Falls back to shared relaxed atomics when the scratch budget
// cannot give every chunk a row (very large V relative to the item count).
template <typename ForKeys>
std::vector<uint32_t> histogram(uint32_t v_count, std::size_t n,
                                const ForKeys& for_keys) {
  std::vector<uint32_t> deg(v_count);  // value-init to 0
  if (n == 0) return deg;
  const std::size_t chunks = parallel_chunks(n);
  if (chunks <= 1) {
    uint32_t* d = deg.data();
    for_keys(std::size_t(0), n, [d](uint32_t k) { ++d[k]; });
    return deg;
  }
  const std::size_t pitch = std::size_t(v_count) + k_hist_row_pad;
  if (chunks * pitch > std::max(k_hist_budget_min_slots, 2 * n)) {
    std::vector<std::atomic<uint32_t>> deg_a(v_count);  // value-init to 0
    parallel_for(n, [&](std::size_t b, std::size_t e) {
      for_keys(b, e, [&deg_a](uint32_t k) {
        deg_a[k].fetch_add(1, std::memory_order_relaxed);
      });
    });
    for (uint32_t v = 0; v < v_count; ++v)
      deg[v] = deg_a[v].load(std::memory_order_relaxed);
    return deg;
  }
  const std::size_t per = (n + chunks - 1) / chunks;
  // Uninitialized: each row is zeroed by the thread that fills it.
  std::unique_ptr<uint32_t[]> cnt(new uint32_t[chunks * pitch]);
  parallel_for(
      chunks,
      [&](std::size_t cb, std::size_t ce) {
        for (std::size_t c = cb; c < ce; ++c) {
          uint32_t* row = cnt.get() + c * pitch;
          std::fill(row, row + v_count, 0u);
          const std::size_t b = std::min(n, c * per);
          const std::size_t e = std::min(n, b + per);
          for_keys(b, e, [row](uint32_t k) { ++row[k]; });
        }
      },
      1);
  parallel_for(
      v_count,
      [&](std::size_t vb, std::size_t ve) {
        uint32_t* d = deg.data();
        for (std::size_t c = 0; c < chunks; ++c) {
          const uint32_t* row = cnt.get() + c * pitch;
          for (std::size_t v = vb; v < ve; ++v) d[v] += row[v];
        }
      },
      work_grain(v_count, uint64_t(v_count) * chunks));
  return deg;
}

// Build one Orientation from the stored canonical edge list. `key` is the
// CSR row vertex (canon_src for OUT, canon_dst for IN), `val` the stored
// column. Deterministic: row_offsets from an exclusive prefix over degrees,
// then a SEQUENTIAL fill in stored-edge order (stable edge order is what
// PageRank determinism rests on — no atomic cursors).
Orientation build_orientation(uint32_t v_count,
                              const std::vector<uint32_t>& key,
                              const std::vector<uint32_t>& val,
                              const std::vector<float>& w, bool weighted,
                              const std::vector<uint32_t>* orig,
                              const char* tag) {
  Runtime& rt = Runtime::instance();
  const uint64_t es = key.size();
  const std::string pre = std::string("mg_") + tag + "_";
  Orientation o;
  o.e_stored = es;

  std::vector<uint32_t> deg =
      histogram(v_count, key.size(),
                [&](std::size_t b, std::size_t e, auto&& inc) {
                  for (std::size_t i = b; i < e; ++i) inc(key[i]);
                });

  o.row_offsets = rt.alloc(sizeof(uint32_t) * (uint64_t(v_count) + 1),
                           (pre + "row_offsets").c_str());
  uint32_t* row = o.row_offsets->as<uint32_t>();
  uint32_t acc = 0;
  for (uint32_t v = 0; v < v_count; ++v) {
    row[v] = acc;
    acc += deg[v];
  }
  row[v_count] = acc;  // == es

  o.col_indices =
      rt.alloc(sizeof(uint32_t) * es, (pre + "col_indices").c_str());
  uint32_t* col = o.col_indices->as<uint32_t>();
  float* wp = nullptr;
  if (weighted) {  // allocate even when es == 0 so weights is never null
    o.weights = rt.alloc(sizeof(float) * es, (pre + "weights").c_str());
    wp = o.weights->as<float>();
  }
  uint32_t* op = nullptr;
  if (orig) {
    o.edge_orig = rt.alloc(sizeof(uint32_t) * es, (pre + "edge_orig").c_str());
    op = o.edge_orig->as<uint32_t>();
  }

  std::vector<uint32_t> cursor(row, row + v_count);
  for (uint64_t i = 0; i < es; ++i) {
    const uint32_t slot = cursor[key[i]]++;
    col[slot] = val[i];
    if (wp) wp[slot] = w[i];
    if (op) op[slot] = (*orig)[i];
  }

  // Degree-bin worklists, ascending canonical id within each bin.
  uint32_t ng = 0, nh = 0, nm = 0, nl = 0, nz = 0;
  uint64_t n_tiles64 = 0;
  for (uint32_t v = 0; v < v_count; ++v) {
    const uint32_t d = deg[v];
    if (d >= MG_BIN_HUGE_MIN) {
      ++ng;
      n_tiles64 += (uint64_t(d) + MG_HUGE_TILE_EDGES - 1) / MG_HUGE_TILE_EDGES;
    } else if (d >= MG_BIN_HIGH_MIN)
      ++nh;
    else if (d >= MG_BIN_MID_MIN)
      ++nm;
    else if (d >= 1)
      ++nl;
    else
      ++nz;
  }
  const uint32_t nt = static_cast<uint32_t>(n_tiles64);  // <= E/TILE + n_huge
  o.wl_high = rt.alloc(sizeof(uint32_t) * nh, (pre + "wl_high").c_str());
  o.wl_mid = rt.alloc(sizeof(uint32_t) * nm, (pre + "wl_mid").c_str());
  o.wl_low = rt.alloc(sizeof(uint32_t) * nl, (pre + "wl_low").c_str());
  o.zero_list = rt.alloc(sizeof(uint32_t) * nz, (pre + "zero_list").c_str());
  o.wl_huge = rt.alloc(sizeof(uint32_t) * ng, (pre + "wl_huge").c_str());
  o.tile_owner = rt.alloc(sizeof(uint32_t) * nt, (pre + "tile_owner").c_str());
  o.tile_first_edge =
      rt.alloc(sizeof(uint32_t) * nt, (pre + "tile_first_edge").c_str());
  o.huge_tile_off = rt.alloc(sizeof(uint32_t) * (uint64_t(ng) + 1),
                             (pre + "huge_tile_off").c_str());
  uint32_t* ph = o.wl_high->as<uint32_t>();
  uint32_t* pm = o.wl_mid->as<uint32_t>();
  uint32_t* pl = o.wl_low->as<uint32_t>();
  uint32_t* pz = o.zero_list->as<uint32_t>();
  uint32_t* pg = o.wl_huge->as<uint32_t>();
  uint32_t* pto = o.tile_owner->as<uint32_t>();
  uint32_t* ptf = o.tile_first_edge->as<uint32_t>();
  uint32_t* pgo = o.huge_tile_off->as<uint32_t>();
  uint32_t gi = 0, ti = 0;
  for (uint32_t v = 0; v < v_count; ++v) {
    const uint32_t d = deg[v];
    if (d >= MG_BIN_HUGE_MIN) {
      pgo[gi] = ti;
      *pg++ = v;
      for (uint32_t first = row[v]; first < row[v + 1];
           first += MG_HUGE_TILE_EDGES) {
        pto[ti] = gi;
        ptf[ti] = first;
        ++ti;
      }
      ++gi;
    } else if (d >= MG_BIN_HIGH_MIN)
      *ph++ = v;
    else if (d >= MG_BIN_MID_MIN)
      *pm++ = v;
    else if (d >= 1)
      *pl++ = v;
    else
      *pz++ = v;
  }
  pgo[gi] = ti;
  o.n_high = nh;
  o.n_mid = nm;
  o.n_low = nl;
  o.n_zero = nz;
  o.n_huge = ng;
  o.n_tiles = nt;
  return o;
}

}  // namespace

std::shared_ptr<Graph> Graph::build(const uint32_t* src, const uint32_t* dst,
                                    const float* weights, uint64_t n_edges,
                                    uint32_t n_vertices, bool directed) {
  if (n_vertices > k_max_vertices)
    throw_invalid("num_vertices exceeds 2^31-1 (v0.1 int32 id limit)");
  if (n_edges > k_max_stored_edges)
    throw_invalid("input edge count exceeds 2^31-1 (v0.1 int32 id limit)");
  // Validation (parallel; flags, not throws, from worker threads).
  std::atomic<bool> bad_index{false}, bad_weight{false};
  parallel_for(n_edges, [&](std::size_t b, std::size_t e) {
    for (std::size_t i = b; i < e; ++i) {
      if (src[i] >= n_vertices || dst[i] >= n_vertices) {
        bad_index.store(true, std::memory_order_relaxed);
        return;
      }
      if (weights) {
        const float w = weights[i];
        if (!std::isfinite(w) || w < 0.0f) {
          bad_weight.store(true, std::memory_order_relaxed);
          return;
        }
      }
    }
  });
  if (bad_index.load())
    throw_invalid("edge endpoint index out of range (>= num_vertices)");
  if (bad_weight.load())
    throw_invalid("edge weights must be finite and >= 0");

  auto g = std::make_shared<Graph>();
  g->V = n_vertices;
  g->E_input = n_edges;
  g->directed = directed;
  g->weighted = (weights != nullptr);
  const uint32_t V = n_vertices;

  // USER-space out-degrees over the STORED (symmetrized) edge set.
  std::vector<uint32_t> deg_user =
      directed ? histogram(V, n_edges,
                           [&](std::size_t b, std::size_t e, auto&& inc) {
                             for (std::size_t i = b; i < e; ++i) inc(src[i]);
                           })
               : histogram(V, n_edges,
                           [&](std::size_t b, std::size_t e, auto&& inc) {
                             for (std::size_t i = b; i < e; ++i) {
                               inc(src[i]);
                               if (src[i] != dst[i]) inc(dst[i]);
                             }
                           });

  // Canonical order: stable sort by out-degree DESCENDING (stable => equal
  // degrees keep ascending user index).
  g->user_of_canon.resize(V);
  std::iota(g->user_of_canon.begin(), g->user_of_canon.end(), 0u);
  std::stable_sort(
      g->user_of_canon.begin(), g->user_of_canon.end(),
      [&](uint32_t a, uint32_t b) { return deg_user[a] > deg_user[b]; });
  g->canon_of_user.resize(V);
  for (uint32_t c = 0; c < V; ++c) g->canon_of_user[g->user_of_canon[c]] = c;

  // Stored canonical edge list (kept for the lazy transpose). Undirected:
  // u!=v stored both ways (forward then reverse, input order), self-loops
  // once; the ORIGINAL input edge id rides along. k_hop's edge-parallel
  // induced-edge marking relies on the resulting orig-id layout (directed:
  // orig id == stored position; undirected: nondecreasing) — see graph.hpp.
  uint64_t e_stored = n_edges;
  if (!directed) {
    uint64_t n_self = 0;
    for (uint64_t i = 0; i < n_edges; ++i) n_self += (src[i] == dst[i]);
    e_stored = 2 * n_edges - n_self;
  }
  if (e_stored > k_max_stored_edges)
    throw_invalid("stored edge count exceeds 2^31-1 (v0.1 int32 id limit)");

  g->edges_src_canon_.resize(e_stored);
  g->edges_dst_canon_.resize(e_stored);
  if (g->weighted) g->edges_w_.resize(e_stored);
  g->edges_orig_id_.resize(e_stored);
  if (directed) {
    parallel_for(n_edges, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i) {
        g->edges_src_canon_[i] = g->canon_of_user[src[i]];
        g->edges_dst_canon_[i] = g->canon_of_user[dst[i]];
        if (weights) g->edges_w_[i] = weights[i];
        g->edges_orig_id_[i] = static_cast<uint32_t>(i);
      }
    });
  } else {
    uint64_t s = 0;
    for (uint64_t i = 0; i < n_edges; ++i) {
      const uint32_t cu = g->canon_of_user[src[i]];
      const uint32_t cv = g->canon_of_user[dst[i]];
      g->edges_src_canon_[s] = cu;
      g->edges_dst_canon_[s] = cv;
      if (weights) g->edges_w_[s] = weights[i];
      g->edges_orig_id_[s] = static_cast<uint32_t>(i);
      ++s;
      if (cu != cv) {
        g->edges_src_canon_[s] = cv;
        g->edges_dst_canon_[s] = cu;
        if (weights) g->edges_w_[s] = weights[i];
        g->edges_orig_id_[s] = static_cast<uint32_t>(i);
        ++s;
      }
    }
  }

  g->out_ = build_orientation(V, g->edges_src_canon_, g->edges_dst_canon_,
                              g->edges_w_, g->weighted, &g->edges_orig_id_,
                              "out");

  // out_weight_sum (canonical): CSR row sums, or out-degree when unweighted.
  Runtime& rt = Runtime::instance();
  g->out_weight_sum = rt.alloc(sizeof(float) * uint64_t(V),
                               "mg_out_weight_sum");
  float* ows = g->out_weight_sum->as<float>();
  const uint32_t* row = g->out_.row_offsets->as<uint32_t>();
  if (g->weighted) {
    const float* wp = g->out_.weights->as<float>();
    std::atomic<bool> bad_weight_sum{false};
    std::atomic<bool> unsafe_rescale{false};
    parallel_for(
        V,
        [&](std::size_t b, std::size_t e) {
          for (std::size_t c = b; c < e; ++c) {
            float s = 0.0f;
            for (uint32_t k = row[c]; k < row[c + 1]; ++k) s += wp[k];
            if (!std::isfinite(s)) {
              bad_weight_sum.store(true, std::memory_order_relaxed);
              ows[c] = 0.0f;
              continue;
            }
            // Flush subnormal sums to zero: GPU fp32 runs flush-to-zero, so
            // a subnormal ows would make kernels drop the vertex's
            // contribution while the host skips it in dangling_list —
            // silent mass loss. Flushing here classifies such vertices as
            // dangling on BOTH paths.
            const float w = (s < FLT_MIN) ? 0.0f : s;
            ows[c] = w;
            if (w > 0.0f && (w < 1e-12f || w > 1e12f)) {
              unsafe_rescale.store(true, std::memory_order_relaxed);
            }
          }
        },
        work_grain(V, uint64_t(V) + e_stored));
    if (bad_weight_sum.load(std::memory_order_relaxed))
      throw_invalid(
          "outgoing edge weights must have a finite float32 sum per vertex");
    g->ows_safe_rescale = !unsafe_rescale.load(std::memory_order_relaxed);
  } else {
    parallel_for(V, [&](std::size_t b, std::size_t e) {
      for (std::size_t c = b; c < e; ++c)
        ows[c] = static_cast<float>(row[c + 1] - row[c]);
    });
  }

  // dangling_list: canonical ids with out_weight_sum == 0, ascending.
  // (Weighted vertices whose outgoing weights sum to 0 count as dangling.)
  uint32_t nd = 0;
  for (uint32_t c = 0; c < V; ++c) nd += (ows[c] == 0.0f);
  g->dangling_list = rt.alloc(sizeof(uint32_t) * nd, "mg_dangling_list");
  uint32_t* dl = g->dangling_list->as<uint32_t>();
  for (uint32_t c = 0; c < V; ++c)
    if (ows[c] == 0.0f) *dl++ = c;
  g->n_dangling = nd;

  return g;
}

const Orientation& Graph::orientation(Dir d) {
  if (d == Dir::out || !directed) return out_;
  std::call_once(in_once_, [this] { build_in_orientation(); });
  return *in_;
}

namespace {

// Target cost (edges + vertices) per CPU gather item, equal to the huge-row
// tile size. Fixed so that the decomposition (and every fp64 result) is
// independent of the thread count. M4 Max sweep (cpu mode, rmat16/kg/
// rmat18): 8192..32768 within ~3%, 2048-4096 up to 9% slower.
constexpr uint64_t k_cpu_gather_item_cost = MG_HUGE_TILE_EDGES;

CpuGatherPlan build_cpu_gather_plan(const uint32_t* row, uint32_t V) {
  CpuGatherPlan p;
  constexpr uint32_t tile = MG_HUGE_TILE_EDGES;
  uint32_t v = 0;
  while (v < V) {
    const uint32_t deg = row[v + 1] - row[v];
    if (deg >= MG_BIN_HUGE_MIN) {
      p.huge.push_back(v);
      p.huge_off.push_back(p.n_slots);
      for (uint64_t e = row[v]; e < row[v + 1]; e += tile) {
        const uint32_t e1 = static_cast<uint32_t>(
            std::min<uint64_t>(row[v + 1], e + tile));
        p.items.push_back({v, v + 1, static_cast<uint32_t>(e), e1,
                           static_cast<int32_t>(p.n_slots++)});
      }
      ++v;
      continue;
    }
    uint32_t v1 = v;
    uint64_t acc = 0;
    while (v1 < V) {
      const uint32_t d = row[v1 + 1] - row[v1];
      if (d >= MG_BIN_HUGE_MIN) break;
      const uint64_t c = static_cast<uint64_t>(d) + 1;
      if (v1 > v && acc + c > k_cpu_gather_item_cost) break;
      acc += c;
      ++v1;
    }
    p.items.push_back({v, v1, row[v], row[v1], -1});
    v = v1;
  }
  p.huge_off.push_back(p.n_slots);
  return p;
}

}  // namespace

const CpuGatherPlan& Graph::cpu_gather_plan(Dir d) {
  const Dir key = directed ? d : Dir::out;  // undirected: one shared CSR
  const int i = static_cast<int>(key);
  std::call_once(cpu_plan_once_[i], [this, key, i] {
    const Orientation& o = orientation(key);
    cpu_plan_[i] = std::make_unique<CpuGatherPlan>(
        build_cpu_gather_plan(o.row_offsets->as<uint32_t>(), V));
  });
  return *cpu_plan_[i];
}

namespace {

enum GpuGatherBin : uint8_t {
  kGpuTiled,
  kGpuTg,
  kGpuSg32,
  kGpuSg16,
  kGpuSg8,
  kGpuSg4,
  kGpuThread,
  kGpuZeroActive,
  kGpuIsolated,
  kGpuBinCount,
};

GpuGatherBin gpu_gather_bin(uint32_t degree, bool isolated) {
  if (degree >= MG_PR_TILED_MIN) return kGpuTiled;
  if (degree >= MG_PR_TG_MIN) return kGpuTg;
  if (degree >= MG_PR_SG32_MIN) return kGpuSg32;
  if (degree >= MG_PR_SG16_MIN) return kGpuSg16;
  if (degree >= MG_PR_SG8_MIN) return kGpuSg8;
  if (degree >= MG_PR_SG4_MIN) return kGpuSg4;
  if (degree != 0) return kGpuThread;
  return isolated ? kGpuIsolated : kGpuZeroActive;
}

struct GpuGatherChunk {
  std::array<uint32_t, kGpuBinCount> vertices{};
  uint32_t tiles = 0;
  uint32_t active_dangling = 0;
};

GpuGatherPlan build_gpu_gather_plan(const Orientation& o,
                                    const uint32_t* out_row, const float* ows,
                                    uint32_t V, bool split_isolated) {
  Runtime& rt = Runtime::instance();
  GpuGatherPlan p;
  const uint32_t* row = o.row_offsets->as<uint32_t>();
  // Count in contiguous ranges, then give each range a disjoint span of
  // each list. Prefixing in range order keeps the lists in canonical order
  // regardless of thread count or scheduling.
  const std::size_t chunks = parallel_chunks(V, 16384);
  const std::size_t per_chunk = (std::size_t{V} + chunks - 1) / chunks;
  std::vector<GpuGatherChunk> ranges(chunks);
  auto for_chunks = [&](const auto& fn) {
    parallel_for(
        chunks,
        [&](std::size_t cb, std::size_t ce) {
          for (std::size_t c = cb; c < ce; ++c) {
            const auto begin = static_cast<uint32_t>(c * per_chunk);
            const auto end = static_cast<uint32_t>(
                std::min<std::size_t>(V, (c + 1) * per_chunk));
            fn(ranges[c], begin, end);
          }
        },
        1);
  };
  auto bin_of = [&](uint32_t v, uint32_t degree) {
    return gpu_gather_bin(
        degree, split_isolated && degree == 0 && out_row[v] == out_row[v + 1]);
  };

  for_chunks([&](GpuGatherChunk& range, uint32_t begin, uint32_t end) {
    GpuGatherChunk count;
    for (uint32_t v = begin; v < end; ++v) {
      const uint32_t degree = row[v + 1] - row[v];
      const GpuGatherBin bin = bin_of(v, degree);
      ++count.vertices[bin];
      if (bin == kGpuTiled) count.tiles += ceil_div_u32(degree, MG_PR_TILE_EDGES);
      if (ows[v] == 0.0f && bin != kGpuIsolated) ++count.active_dangling;
    }
    range = count;
  });

  GpuGatherChunk total;
  for (auto& range : ranges) {
    for (std::size_t bin = 0; bin < kGpuBinCount; ++bin) {
      range.vertices[bin] = std::exchange(
          total.vertices[bin], total.vertices[bin] + range.vertices[bin]);
    }
    range.tiles = std::exchange(total.tiles, total.tiles + range.tiles);
    range.active_dangling = std::exchange(
        total.active_dangling, total.active_dangling + range.active_dangling);
  }
  std::array<uint32_t, kGpuBinCount> offsets;
  std::exclusive_scan(total.vertices.begin(), total.vertices.end(),
                      offsets.begin(), 0u);
  for (auto& range : ranges) {
    for (std::size_t bin = 0; bin < kGpuBinCount; ++bin) {
      range.vertices[bin] += offsets[bin];
    }
  }

  p.n_tiled = total.vertices[kGpuTiled];
  p.n_tiles = total.tiles;
  p.off_tg = offsets[kGpuTg];
  p.n_tg = total.vertices[kGpuTg];
  p.off_sg32 = offsets[kGpuSg32];
  p.n_sg32 = total.vertices[kGpuSg32];
  p.off_sg16 = offsets[kGpuSg16];
  p.n_sg16 = total.vertices[kGpuSg16];
  p.off_sg8 = offsets[kGpuSg8];
  p.n_sg8 = total.vertices[kGpuSg8];
  p.off_sg4 = offsets[kGpuSg4];
  p.n_sg4 = total.vertices[kGpuSg4];
  p.off_th = offsets[kGpuThread];
  p.n_th = total.vertices[kGpuThread];
  p.off_zact = offsets[kGpuZeroActive];
  p.n_zact = total.vertices[kGpuZeroActive];
  p.off_iso = offsets[kGpuIsolated];
  p.n_iso = total.vertices[kGpuIsolated];
  p.n_active_dangling = total.active_dangling;

  BufferPtr dummy = rt.dummy();
  p.vertices = V ? rt.alloc(sizeof(uint32_t) * uint64_t(V), "mg_gpu_wl") : dummy;
  p.tile_owner = p.n_tiles
                     ? rt.alloc(sizeof(uint32_t) * p.n_tiles, "mg_gpu_towner")
                     : dummy;
  p.tile_first_edge =
      p.n_tiles ? rt.alloc(sizeof(uint32_t) * p.n_tiles, "mg_gpu_tfirst")
                : dummy;
  p.tiled_tile_off =
      p.n_tiled ? rt.alloc(sizeof(uint32_t) * (uint64_t(p.n_tiled) + 1),
                           "mg_gpu_toff")
                : dummy;
  p.active_dangling =
      p.n_active_dangling
          ? rt.alloc(sizeof(uint32_t) * p.n_active_dangling, "mg_gpu_adangling")
          : dummy;

  uint32_t* vertices = p.vertices->as<uint32_t>();
  uint32_t* tile_owner = p.tile_owner->as<uint32_t>();
  uint32_t* tile_first = p.tile_first_edge->as<uint32_t>();
  uint32_t* tiled_off = p.tiled_tile_off->as<uint32_t>();
  uint32_t* active_dangling = p.active_dangling->as<uint32_t>();
  for_chunks([&](const GpuGatherChunk& range, uint32_t begin, uint32_t end) {
    GpuGatherChunk next = range;
    for (uint32_t v = begin; v < end; ++v) {
      const GpuGatherBin bin = bin_of(v, row[v + 1] - row[v]);
      const uint32_t slot = next.vertices[bin]++;
      vertices[slot] = v;
      if (ows[v] == 0.0f && bin != kGpuIsolated) {
        active_dangling[next.active_dangling++] = v;
      }
      if (bin == kGpuTiled) {
        tiled_off[slot] = next.tiles;
        for (uint32_t e = row[v]; e < row[v + 1]; e += MG_PR_TILE_EDGES) {
          tile_owner[next.tiles] = slot;
          tile_first[next.tiles++] = e;
        }
      }
    }
  });
  if (p.n_tiled) tiled_off[p.n_tiled] = p.n_tiles;
  return p;
}

}  // namespace

const GpuGatherPlan& Graph::gpu_gather_plan(Dir d) {
  const Dir key = directed ? d : Dir::out;
  const int i = static_cast<int>(key);
  std::call_once(gpu_plan_once_[i], [this, key, i] {
    const Orientation& o = orientation(key);
    const bool split_iso = (!directed || key == Dir::in);
    gpu_plan_[i] = std::make_unique<GpuGatherPlan>(build_gpu_gather_plan(
        o, out_.row_offsets->as<uint32_t>(), out_weight_sum->as<float>(), V,
        split_iso));
  });
  return *gpu_plan_[i];
}

const CpuInTileKeys& Graph::cpu_in_tile_keys() {
  std::call_once(in_tile_keys_once_, [this] {
    in_tile_keys_ = std::make_unique<CpuInTileKeys>(make_cpu_in_tile_keys());
  });
  return *in_tile_keys_;
}

// Same huge-row and tile rule as build_cpu_gather_plan over the IN rows.
// Undirected: IN == OUT, whose edge_orig gives the keys directly. Directed:
// IN row v lists the stored edges with dst v in stored order, where the
// original id IS the stored position, so tile t of v starts at the stored
// position of v's (t * TILE)-th in-edge. Found in parallel: per-chunk
// counts of each huge row's edges, an exclusive prefix over the chunks,
// then each chunk writes the keys that fall inside it (each key exactly
// once; the values do not depend on the chunking).
CpuInTileKeys Graph::make_cpu_in_tile_keys() const {
  constexpr uint32_t tile = MG_HUGE_TILE_EDGES;
  CpuInTileKeys t;
  t.key_off.push_back(0);
  if (!directed) {
    const uint32_t* row = out_.row_offsets->as<uint32_t>();
    const uint32_t* orig = out_.edge_orig->as<uint32_t>();
    for (uint32_t v = 0; v < V; ++v) {
      if (row[v + 1] - row[v] < MG_BIN_HUGE_MIN) continue;
      t.huge.push_back(v);
      for (uint64_t e = uint64_t{row[v]} + tile; e < row[v + 1]; e += tile)
        t.first_orig.push_back(orig[e]);
      t.key_off.push_back(static_cast<uint32_t>(t.first_orig.size()));
    }
    return t;
  }
  const std::vector<uint32_t>& dst = edges_dst_canon_;
  const std::size_t n = dst.size();
  if (n != out_.e_stored) {  // edge list freed (see graph.hpp)
    t.ok = false;
    return t;
  }
  // In-degrees, then reused as vertex -> huge-row index (kNone otherwise).
  constexpr uint32_t kNone = 0xFFFFFFFFu;
  std::vector<uint32_t> hrow =
      histogram(V, n, [&](std::size_t b, std::size_t e, auto&& inc) {
        for (std::size_t i = b; i < e; ++i) inc(dst[i]);
      });
  for (uint32_t v = 0; v < V; ++v) {
    const uint32_t d = hrow[v];
    hrow[v] = kNone;
    if (d < MG_BIN_HUGE_MIN) continue;
    hrow[v] = static_cast<uint32_t>(t.huge.size());
    t.huge.push_back(v);
    t.key_off.push_back(t.key_off.back() + (d - 1) / tile);
  }
  const std::size_t nh = t.huge.size();
  if (nh == 0) return t;
  t.first_orig.resize(t.key_off.back());
  const std::size_t chunks = parallel_chunks(n);  // same rule as histogram
  const std::size_t per = (n + chunks - 1) / chunks;
  // base[c * nh + h]: edges of huge row h stored before chunk c.
  std::vector<uint32_t> base(chunks * nh, 0);
  auto per_chunk = [&](auto&& body) {
    parallel_for(
        chunks,
        [&](std::size_t cb, std::size_t ce) {
          for (std::size_t c = cb; c < ce; ++c)
            body(c, std::min(n, c * per), std::min(n, c * per + per));
        },
        1);
  };
  per_chunk([&](std::size_t c, std::size_t b, std::size_t e) {
    std::vector<uint32_t> cnt(nh, 0);  // private: no false sharing
    for (std::size_t i = b; i < e; ++i) {
      const uint32_t h = hrow[dst[i]];
      if (h != kNone) ++cnt[h];
    }
    std::copy(cnt.begin(), cnt.end(), base.begin() + c * nh);
  });
  for (std::size_t h = 0; h < nh; ++h) {
    uint32_t acc = 0;
    for (std::size_t c = 0; c < chunks; ++c) {
      const uint32_t x = base[c * nh + h];
      base[c * nh + h] = acc;
      acc += x;
    }
  }
  per_chunk([&](std::size_t c, std::size_t b, std::size_t e) {
    std::vector<uint32_t> k(base.begin() + c * nh,
                            base.begin() + (c + 1) * nh);
    for (std::size_t i = b; i < e; ++i) {
      const uint32_t h = hrow[dst[i]];
      if (h == kNone) continue;
      const uint32_t pos = k[h]++;
      if (pos % tile == 0 && pos > 0)
        t.first_orig[t.key_off[h] + pos / tile - 1] = static_cast<uint32_t>(i);
    }
  });
  return t;
}

// Lazy transpose: same deterministic counting sort keyed by canon_dst.
// Weights carried; edge_orig NOT materialized for IN.
void Graph::build_in_orientation() {
  in_ = std::make_unique<Orientation>(build_orientation(
      V, edges_dst_canon_, edges_src_canon_, edges_w_, weighted, nullptr,
      "in"));
}

}  // namespace mg
