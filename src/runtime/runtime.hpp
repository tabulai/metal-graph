// runtime.hpp — Metal device/runtime layer: device, queue, pipeline cache,
// tracked-buffer allocator, command-batch helper, planner + telemetry.
//
// v0.1 synchronization protocol (plan §6): individually tracked MTLBuffers
// (default hazard tracking), ONE command queue, serial compute encoders.
// The CPU reads results only after commit_and_wait() at operation
// boundaries. Encoder breaks are REQUIRED before any dispatch that consumes
// GPU-written indirect arguments (CommandBatch::break_encoder()).
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../common/mg_common.hpp"

// metal-cpp forward-includable header (namespaces MTL/NS). Implementation
// TU (src/runtime/metalcpp_impl.cpp) defines the *_PRIVATE_IMPLEMENTATION
// macros exactly once.
#include <Metal/Metal.hpp>

namespace mg {

// ---------------------------------------------------------------------------
// Buffer: shared-storage MTLBuffer when a GPU exists, plain heap otherwise.
// data() is always a valid CPU pointer of byte_size() bytes.
// ---------------------------------------------------------------------------
class Buffer {
 public:
  virtual ~Buffer() = default;
  virtual void* data() = 0;
  virtual std::size_t byte_size() const = 0;
  virtual MTL::Buffer* mtl() = 0;  // nullptr in CPU-only mode

  template <typename T>
  T* as() {
    return static_cast<T*>(data());
  }
};
using BufferPtr = std::shared_ptr<Buffer>;

enum class ExecMode : int { autom = 0, gpu = 1, cpu = 2 };
enum class ExecPath : int { gpu = 0, cpu = 1 };

// Operation families with their own auto-planner GPU threshold (stored
// edges). Defaults (Runtime::e_gpu_min): 1'000'000 for numeric and traversal
// operations, preserving the original CPU fp64 range for pagerank/hits;
// khop never (CPU vertex discovery beats a GPU BFS at every measured size;
// induced-edge extraction is a host pass on both paths). Env precedence:
// MG_E_GPU_MIN_<OP> > MG_E_GPU_MIN (global override for every op) > per-op
// default.
enum class PlanOp : int { generic = 0, pagerank, hits, ppr, bfs, wcc, khop };

enum class StopReason { not_applicable, converged, max_iter, empty_graph };

// Telemetry for the last executed operation (planner assertion in tests).
struct RunInfo {
  std::string op;
  ExecPath path = ExecPath::cpu;
  int iterations = 0;   // pagerank/HITS iterations; WCC passes; BFS levels
  double elapsed_ms = 0.0;
  // Only HITS reports convergence so far. Each operation starts with these
  // defaults so an unrelated run cannot retain a previous HITS outcome.
  StopReason stop_reason = StopReason::not_applicable;
  double final_delta_l1 = std::numeric_limits<double>::quiet_NaN();
};

// Snapshot of the alloc_scratch() buffer pool (tests and diagnostics).
struct ScratchPoolStats {
  std::size_t capacity_bytes = 0;  // 0: no pool (disabled or CPU-only)
  std::size_t cached_bytes = 0;    // nominal size of the cached buffers
  std::size_t entries = 0;
  // Cached buffers macOS may reclaim (volatile, or already emptied). Metal
  // suballocates buffers under one page (16 KiB) and keeps those resident.
  std::size_t volatile_entries = 0;
  uint64_t hits = 0;     // alloc_scratch() calls served from the pool
  uint64_t misses = 0;   // pooled alloc_scratch() calls that allocated
  uint64_t purged = 0;   // cached buffers dropped because macOS discarded them
  std::vector<std::size_t> entry_bytes;  // per cached buffer, oldest first
};

// ---------------------------------------------------------------------------
// Runtime singleton
// ---------------------------------------------------------------------------
class CommandBatch;

class Runtime {
 public:
  // Creates the Metal device + queue + library on first use.
  // MG_FORCE_CPU=1 disables the GPU entirely (buffers become heap memory).
  // MG_REQUIRE_GPU=1 turns "no Metal device" into a hard Error(no_gpu).
  static Runtime& instance();

  bool has_gpu() const;
  bool has_submitted_commands() const;
  MTL::Device* device() const;        // nullptr in CPU-only mode
  MTL::CommandQueue* queue() const;   // nullptr in CPU-only mode

  // Cached compute pipeline. `weighted` / `uniform_p` / `store_raw` map to
  // the function constants MG_FC_WEIGHTED / MG_FC_UNIFORM_P /
  // MG_FC_STORE_RAW; kernels that do not declare a constant ignore the flag
  // (cache key includes every flag regardless).
  MTL::ComputePipelineState* pipeline(const char* kernel_name,
                                      bool weighted = false,
                                      bool uniform_p = false,
                                      bool store_raw = false);
  // threadExecutionWidth of a pipeline (for sgs_per_tg host computations).
  uint32_t exec_width(MTL::ComputePipelineState* p) const;

  // Shared-mode tracked buffer (zero-initialized: MG guarantees this).
  // When Metal cannot allocate a buffer (here or in alloc_scratch), the
  // scratch pool is emptied and the allocation retried once before
  // Error(out_of_memory).
  BufferPtr alloc(std::size_t bytes, const char* label);
  // Same, but contents are UNSPECIFIED: for scratch that the host or the GPU
  // fully writes before any read. Skipping the zero-fill skips its host
  // first-touch page faults, the dominant cost of a fresh V-sized buffer.
  // MG_DEBUG_POISON_SCRATCH=1 fills these buffers with 0xFF bytes instead.
  //
  // On a GPU, released scratch buffers return to a bounded process-wide
  // pool and serve later requests of a similar size. Cached buffers are
  // purgeable: macOS may discard them under memory pressure, and such a
  // buffer is dropped rather than reused. Capacity: MG_SCRATCH_POOL_MB
  // (MiB, read once at construction; 0 or negative disables the pool),
  // default min(recommendedMaxWorkingSetSize / 8, 1 GiB). The pool is
  // bypassed under MG_DEBUG_POISON_SCRATCH=1.
  BufferPtr alloc_scratch(std::size_t bytes, const char* label);
  // 16-byte dummy buffer for never-dereferenced bindings.
  BufferPtr dummy() const;

  // ---- scratch pool ----
  // Releases every cached scratch buffer and returns their total nominal
  // size in bytes (0 without a pool). The pool stays enabled; buffers in
  // use are unaffected and are cached again when released.
  std::size_t empty_cache();
  ScratchPoolStats scratch_pool_stats() const;
  // Test hook: discards the contents of every cached buffer, as macOS may
  // under memory pressure. Returns the number of buffers affected.
  std::size_t debug_purge_scratch_pool();
  // Test hook: the calling thread's next `n` Metal buffer allocations (from
  // alloc or alloc_scratch, retries included) fail as if the device were
  // out of memory; 0 cancels any that remain.
  void debug_fail_next_allocations(unsigned n);

  // ---- planner ----
  void set_mode(ExecMode m);
  ExecMode mode() const;
  // Base decision per operation: GPU iff mode==gpu, or mode==auto &&
  // has_gpu() && stored_edges >= e_gpu_min(op). Algorithms may apply a
  // documented bounded preflight (BFS's tiny-component CPU latency path)
  // before using this route. mode==gpu bypasses such preflights and errors
  // without a device.
  ExecPath plan(uint64_t stored_edges, PlanOp op = PlanOp::generic) const;
  // Per-op threshold (see PlanOp); UINT64_MAX = never GPU under auto.
  uint64_t e_gpu_min(PlanOp op = PlanOp::generic) const;

  // ---- telemetry ----
  void record_run(const RunInfo& info);
  RunInfo last_run() const;

  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

 private:
  friend class CommandBatch;

  Runtime();
  BufferPtr make_buffer(std::size_t bytes, const char* label, bool zero);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// CommandBatch: one MTLCommandBuffer with serial compute encoders.
// Dispatches within one encoder are serial (memory effects ordered).
// Call break_encoder() before a dispatch that consumes indirect args
// written by an earlier dispatch in this batch.
// ---------------------------------------------------------------------------
class CommandBatch {
 public:
  explicit CommandBatch(Runtime& rt);
  ~CommandBatch();

  // Bind-and-dispatch helpers. Params are copied via setBytes at buffer
  // index 0; `buffers` are bound at indices 1..n in order (matching the
  // mg_params.h binding tables). Pass Runtime::dummy() (never nullptr) for
  // unused slots.
  void dispatch(MTL::ComputePipelineState* pso, const void* params,
                std::size_t params_size, std::initializer_list<Buffer*> buffers,
                uint32_t threadgroups, uint32_t threads_per_tg);

  void dispatch_indirect(MTL::ComputePipelineState* pso, const void* params,
                         std::size_t params_size,
                         std::initializer_list<Buffer*> buffers,
                         Buffer* args, std::size_t args_byte_offset,
                         uint32_t threads_per_tg);

  void break_encoder();  // end current encoder; next dispatch opens a new one

  // After commit(), wait() surfaces GPU errors. Destruction waits if a
  // submitted batch has not been waited on, including on exceptional exit.
  // Keep any scratch buffers bound to the batch alive until then.
  void commit();
  void wait();
  void commit_and_wait();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mg
