/* mg.h — metal-graph stable C ABI (v0.1).
 *
 * The C ABI works in DENSE USER INDEX space: vertices are 0..num_vertices-1.
 * External-ID mapping (int64/str) is a binding-layer concern (see the
 * Python package). All functions return mg_status; mg_last_error_message()
 * gives a thread-local description of the most recent failure.
 *
 * `edge_types` / `time_range` style filters are reserved for v0.2 and have
 * no C entry points yet.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef MG_H
#define MG_H

#include <stddef.h>
#include <stdint.h>

#include "mg_version.h"

#ifndef MG_API
#if defined(__GNUC__) || defined(__clang__)
#define MG_API __attribute__((visibility("default")))
#else
#define MG_API
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum mg_status {
  MG_OK = 0,
  MG_INVALID_ARGUMENT = 1,
  MG_OUT_OF_MEMORY = 2,
  MG_NO_GPU = 3,
  MG_INTERNAL_ERROR = 4,
  MG_NOT_IMPLEMENTED = 5,
} mg_status;

typedef enum mg_exec_mode {
  MG_EXEC_AUTO = 0,
  MG_EXEC_GPU = 1,
  MG_EXEC_CPU = 2,
} mg_exec_mode;

typedef enum mg_direction {
  MG_DIR_OUT = 0,
  MG_DIR_IN = 1,
  MG_DIR_BOTH = 2,
} mg_direction;

typedef enum mg_stop_reason {
  MG_STOP_NOT_APPLICABLE = 0,
  MG_STOP_CONVERGED = 1,
  MG_STOP_MAX_ITER = 2,
  MG_STOP_EMPTY_GRAPH = 3,
} mg_stop_reason;

typedef struct mg_graph mg_graph; /* opaque */

MG_API const char* mg_version(void);
MG_API const char* mg_last_error_message(void);

/* Global per-operation planner mode (plan §6). */
MG_API mg_status mg_set_execution(mg_exec_mode mode);

/* Telemetry for the last operation on this thread: path 0=gpu 1=cpu. */
MG_API mg_status mg_last_run(int* out_path, int* out_iterations,
                            double* out_ms);

/* Convergence of the last recorded algorithm run on this thread.
 * Currently only HITS reports it. Read before another algorithm overwrites
 * the telemetry. HITS argument-validation failures preserve the prior record.
 * All output pointers may be NULL. out_converged is 1 (yes), 0 (no), or -1
 * (not applicable). out_final_delta_l1 is the last audited L1 hub change.
 * Before any run and after operations other than HITS: NOT_APPLICABLE, -1,
 * and NaN. Empty/edgeless HITS: EMPTY_GRAPH, 1, and 0 (by convention).
 * Convergence on the final allowed iteration reports CONVERGED, not MAX_ITER.
 * This accessor leaves the existing mg_last_run ABI unchanged. */
MG_API mg_status mg_last_run_convergence(int* out_converged,
                                        mg_stop_reason* out_stop_reason,
                                        double* out_final_delta_l1);

/* Release every GPU scratch buffer cached for reuse by later GPU calls (the
 * process-wide pool sized by MG_SCRATCH_POOL_MB) and store their total size
 * in bytes in *out_released_bytes. out_released_bytes may be NULL; it is set
 * to 0 when the call fails. The pool stays enabled and refills as later GPU
 * calls release their scratch. Buffers in use by concurrent calls are not
 * affected. CPU-only mode (or a disabled pool) returns MG_OK and 0 bytes. */
MG_API mg_status mg_empty_cache(uint64_t* out_released_bytes);

/* Build an immutable snapshot from COO. weights may be NULL (unweighted).
 * Duplicate edges and self-loops are kept; non-finite/negative weights
 * rejected. */
MG_API mg_status mg_graph_create_from_coo(
    const uint32_t* src, const uint32_t* dst, const float* weights,
    uint64_t num_edges, uint32_t num_vertices, int directed,
    mg_graph** out_graph);
MG_API void mg_graph_destroy(mg_graph* g);

MG_API mg_status mg_graph_num_vertices(const mg_graph* g, uint32_t* out);
MG_API mg_status mg_graph_num_edges(const mg_graph* g, uint64_t* out);

/* Full-vector PageRank. personalization: NULL or finite float[V] (>=0,
 * finite sum>0).
 * out_rank: caller-allocated float[V]. */
MG_API mg_status mg_pagerank(mg_graph* g, double alpha, double tol,
                            int max_iter, const float* personalization,
                            float* out_rank, int* out_iterations);

/* HITS hub/authority centrality. Edge weights are ignored; duplicate edges
 * count as separate links. out_hubs/out_authorities: caller-allocated
 * float[V], L1-normalized for nonempty graphs with edges. Both convergence
 * and max_iter exhaustion return MG_OK with the current scores; inspect
 * mg_last_run_convergence() to distinguish them. Convergence is a strict
 * L1 hub change < num_vertices * tol, checked every MG_HITS_AUDIT_INTERVAL
 * iterations (default 5) and always on the final permitted iteration. */
MG_API mg_status mg_hits(mg_graph* g, double tol, int max_iter,
                        float* out_hubs, float* out_authorities,
                        int* out_iterations);

/* Batched personalized PageRank with top-k. Queries packed CSR-style:
 * query q owns seeds[offsets[q]..offsets[q+1]). out_ids: int32[B*k]
 * (row-major, -1 padded), out_scores: float[B*k]. Seed weights must be
 * finite and >=0 with a positive sum per query. */
MG_API mg_status mg_ppr_topk(
    mg_graph* g, const uint32_t* seeds, const float* seed_weights,
    const uint64_t* offsets, uint32_t num_queries, uint32_t k, double alpha,
    double tol, int max_iter, int32_t* out_ids, float* out_scores);

/* Multi-source BFS. out_dist/out_parent: caller-allocated int32[V], -1 for
 * unreachable / no parent. */
MG_API mg_status mg_bfs(mg_graph* g, const uint32_t* sources,
                        uint32_t num_sources, mg_direction direction,
                        int32_t* out_dist, int32_t* out_parent);

/* Bounded k-hop. Two-call pattern: pass NULL out buffers to receive counts,
 * then call again with buffers of (at least) that size. Vertices are user
 * indices ascending; edges are original input edge ids ascending.
 * max_vertices/max_edges: 0 = unlimited. */
MG_API mg_status mg_khop(
    mg_graph* g, const uint32_t* seeds, uint32_t num_seeds, uint32_t k,
    mg_direction direction, uint32_t max_vertices, uint64_t max_edges,
    uint32_t* out_vertices, uint32_t* inout_num_vertices,
    uint32_t* out_edges, uint64_t* inout_num_edges);

/* Weakly connected components (experimental tier, plan §7).
 * out_comp: caller-allocated int32[V]; canonical-partition ids. */
MG_API mg_status mg_wcc(mg_graph* g, int32_t* out_comp,
                        int* out_num_components);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* MG_H */
