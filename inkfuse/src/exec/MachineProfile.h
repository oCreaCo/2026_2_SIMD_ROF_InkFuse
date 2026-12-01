#ifndef INKFUSE_MACHINEPROFILE_H
#define INKFUSE_MACHINEPROFILE_H

#include <cstddef>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace inkfuse {

/// What the JIT compiler gets for one pipeline (PipelineExecutor::jitWork): the inputs of the compile time model.
struct JitWork {
   /// Suboperators of the pipeline.
   size_t subops = 0;
   /// JIT fragments. Each is compiled by its own clang process, all at the same time.
   size_t fragments = 0;
   /// Suboperators of the fragment in front of a SIMD split: its loop is lowered to AVX-512.
   size_t simd_subops = 0;
   /// SIMD aggregation: groups x aggregate states, the accumulators its loop is unrolled into. 0 without it.
   size_t simd_agg_cells = 0;
};

/// Machine constants and primitive costs of the cost models of the term project (fragment pruning, SIMD split):
/// what the machine costs, independent of the queries. `calibrate` measures the machine constants on the machine,
/// with the worker count and under the CPU / memory binding the queries run with. Their defaults are the values
/// measured on the project's server (SF100, 20 workers, CPUs 0-19, memory node 0). The primitive and compilation
/// costs come from a profile file: scripts/make_general_profile.py fits them to a run of the calibration workload
/// (exec/Calibration.h, inkfuse_bench -calibration_rows). The pruning needs them.
struct MachineProfile {
   /// Worker threads the profile was measured with.
   size_t threads = 20;
   /// Read-only memory bandwidth of a table scan by all workers (morsels of shared columns), the best over 1, 4 and
   /// 8 columns. No scan reads faster, so bytes / bytes_per_second is a lower bound of a scan's time.
   double bytes_per_second = 85.6e9;
   /// Fixed time of an interpreted pipeline that processes (almost) no rows: thread start, state setup.
   /// An upper estimate (90th percentile).
   double pipeline_overhead_seconds = 1.2e-3;
   /// Fixed cost of compiling a JIT fragment without contention: an empty function with the runtime definitions
   /// (C generation + clang + dlopen). A lower bound of every fragment's compilation.
   /// Default: below the fastest fragment of the SF100 runs (86.2 ms).
   double min_compile_seconds = 86e-3;
   /// Branches and stores of a fused filter loop on one core, in core cycles: the constants of the SIMD split's cost
   /// model (SimdCutChoice). `calibrate` times standalone kernels compiled like the generated code (clang-14
   /// -march=native -O3, loops not vectorized) and converts the times with the core clock it measures.
   /// - `branch_miss_cycles`: one mispredict of a branch.
   /// - `branch_miss_curve`: mispredicts per row of a branch whose outcome is i.i.d. with pass rate q, as points
   ///   (q, misses) in ascending q from 0 to 1 (branchMissRate).
   /// - `misses_per_transition`: mispredicts per change of a branch's outcome between consecutive rows. On clustered
   ///   or sorted rows a branch only misses where its outcome changes.
   /// - `stlf_cycles_per_passing_row`: a row that packs three values into one key buffer and copies the key: the
   ///   copy reads what the stores wrote, store-to-load forwarding fails and the load waits.
   /// - `boundary_cycles_per_byte`: a byte of a row written into a 512-row column buffer and read back (the boundary
   ///   of two JIT fragments).
   /// - `core_cycles_per_ns`: the core clock while the kernels ran (0: not measured).
   double branch_miss_cycles = 22.5;
   std::vector<std::pair<double, double>> branch_miss_curve = {{0.0, 0.0}, {0.01, 0.0180}, {0.05, 0.0642}, {0.15, 0.1780},
                                                               {0.30, 0.3594}, {0.50, 0.5003}, {0.70, 0.3517}, {0.85, 0.1673},
                                                               {0.95, 0.0573}, {0.99, 0.0123}, {1.0, 0.0}};
   double misses_per_transition = 1.12;
   double stlf_cycles_per_passing_row = 21.8;
   double boundary_cycles_per_byte = 0.165;
   double core_cycles_per_ns = 0;
   /// Primitive costs: CPU time of one worker for
   /// - one call of an interpreted suboperator on a morsel, whatever the rows (`nanos_per_call`),
   /// - one input row of a suboperator, by Suboperator::id() (`nanos_per_row`), with the row in the cache, and
   /// - one byte of a table column brought into the cache (`memory_nanos_per_byte`): the first suboperator of a
   ///   morsel that reads a column waits for it (QueryExecutor::firstReads).
   /// Not measured by `calibrate`: derived from the suboperator profile of the interpreted backend (inkfuse_bench
   /// backend interpreted_prof) on the calibration workload. Empty by default; the fragment pruning needs them.
   double nanos_per_call = 0;
   std::map<std::string, double> nanos_per_row;
   double memory_nanos_per_byte = 0;
   /// A filter's suboperators (ColumnFilterLogic) cost `filter_base_nanos + filter_miss_nanos * b(q)` per input row:
   /// q is the filter's pass rate and b the miss rate of its branch (branchMissRate). Their
   /// compaction loop branches on every row (measured: 0.4 ns per row at q = 0.002, 4.5 ns at q = 0.54).
   /// Both 0: the filters are looked up in `nanos_per_row` like every other suboperator.
   double filter_base_nanos = 0;
   double filter_miss_nanos = 0;
   /// General cost model: a primitive whose cost depends on the hash table it touches, as points in ascending table
   /// size (OpEstimate::table_bytes): nanos per row interpreted and in compiled code. Between two points the cost is
   /// linear in log2(bytes), outside the calibrated sizes it is the nearest point's.
   struct TablePoint {
      double bytes = 0;
      double nanos = 0;
      double compiled_nanos = 0;
      /// The same for a row whose key is not in the table (a join probe that misses): no row of the table is
      /// read. As `nanos` and `compiled_nanos` if the calibration has no such lookups of the primitive.
      double miss_nanos = 0;
      double compiled_miss_nanos = 0;
   };
   std::map<std::string, std::vector<TablePoint>> table_nanos;
   /// General cost model: an aggregate state updated by row after row costs its dependency chain through memory
   /// (load, operation, store): nanos per row. A row costs the larger of its primitive cost and the chain cost
   /// times the share of rows in one chain (OpEstimate::dominant).
   std::map<std::string, double> chain_nanos;
   /// Compiled code. The calibration cannot time a primitive inside a compiled pipeline, so the compiled time of
   /// its pipelines is fitted to the interpreted costs of their primitives by class (filters, expressions,
   /// aggregate states, key packers, runtime functions; scripts/make_general_profile.py). A pipeline then costs
   /// - per row of a primitive its compiled cost: `compiled_nanos_per_row`, the compiled values of a table curve,
   ///   `compiled_chain_nanos`; a filter's suboperators `compiled_filter_ratio` times their interpreted cost,
   /// - `compiled_row_nanos` per input row of the pipeline: the loop itself,
   /// - `compiled_memory_ratio` times the interpreted wait for the table columns, and no calls.
   /// A primitive without a compiled cost in the profile costs what it does interpreted.
   std::map<std::string, double> compiled_nanos_per_row;
   std::map<std::string, double> compiled_chain_nanos;
   double compiled_filter_ratio = 1;
   double compiled_row_nanos = 0;
   double compiled_memory_ratio = 1;
   /// SIMD aggregation replaces the suboperators of its aggregation (key packers, lookup, states): one row then
   /// costs `simd_agg_row_nanos + cells * simd_agg_cell_nanos` (cells: JitWork::simd_agg_cells).
   double simd_agg_row_nanos = 0;
   double simd_agg_cell_nanos = 0;
   /// Compilation of a pipeline, from the start of the query until its last JIT fragment is ready, every fragment
   /// on its own CPU. Linear in what the compiler gets (JitWork):
   ///   compile_base_seconds + subops * compile_seconds_per_subop
   ///   + (fragments - 1) * compile_seconds_per_fragment
   ///   + simd_subops * compile_seconds_per_simd_subop
   ///   + compile_simd_agg_seconds + simd_agg_cells * compile_seconds_per_simd_agg_cell   (SIMD aggregation only)
   /// Scalar code hardly matters next to the fixed cost of a clang run; explicit SIMD code does.
   /// compile_base_seconds = 0: not calibrated, `compileSeconds` is `min_compile_seconds`.
   double compile_base_seconds = 0;
   double compile_seconds_per_subop = 0;
   double compile_seconds_per_fragment = 0;
   double compile_seconds_per_simd_subop = 0;
   double compile_simd_agg_seconds = 0;
   double compile_seconds_per_simd_agg_cell = 0;
   /// Runtime tasks between the pipelines, by kind: `build` (a join allocates and fills its hash table) and `merge`
   /// (an aggregation merges the tables of the workers, each of which holds every group). Wall seconds of the task
   /// with `threads` workers, as points in ascending table size (OpEstimate::table_bytes).
   std::map<std::string, std::vector<std::pair<double, double>>> task_seconds;
   /// Cost per row of a suboperator that touches a hash table of `table_bytes` (0: none, or unknown): the profile's
   /// value. A primitive with a table curve and an unknown table costs its largest point. `match`: share of the
   /// rows whose key is in the table (a join's probe, OpEstimate::match; 1 otherwise). `dominant`: share of the
   /// rows in one chain of aggregate state updates (OpEstimate::dominant; 0 otherwise).
   /// A suboperator the calibration did not see costs what the most expensive known one of its family does: the
   /// known ids that share the longest prefix of `_`-separated tokens with it (key_packer_Date_ByteArray: the other
   /// key packers). Without a common token that is every primitive of the profile: it must not look cheap.
   double rowNanos(const std::string& id, double table_bytes = 0, double match = 1, double dominant = 0) const;
   /// The same in compiled code.
   double compiledRowNanos(const std::string& id, double table_bytes = 0, double match = 1, double dominant = 0) const;
   double compileSeconds(const JitWork& work) const;
   /// Wall seconds of a runtime task of `kind` on a hash table of `table_bytes`: between two points of
   /// `task_seconds` linear in the logarithms of size and time, below the smallest table its time (the fixed cost of
   /// a task), above the largest proportional to the size. 0 without points of the kind or without a size.
   double taskSeconds(const std::string& kind, double table_bytes) const;
   /// Mispredicts per row of a branch with pass rate q whose outcome differs from the previous row's with rate
   /// `transitions`: min(b(q), misses_per_transition * transitions), b(q) linear between the points of
   /// `branch_miss_curve`. On i.i.d. rows (transitions = 2 q (1 - q)) the minimum is b(q).
   double branchMissRate(double q, double transitions) const;

   /// Measure bytes_per_second, pipeline_overhead_seconds, min_compile_seconds with `threads_` workers and the
   /// constants of the fused filter loop on one core (branch_miss_cycles ... core_cycles_per_ns).
   /// Runs tiny queries and compilations named `calib_<pid>_*`, so no other query may run at the same time.
   static MachineProfile calibrate(size_t threads_);
   /// Text file, one `<key> <value>`, `branch_miss <q> <misses per row>`,
   /// `prim <suboperator id> <nanos per row> [<compiled nanos per row>]`,
   /// `ht <suboperator id> <table bytes> <nanos per row> <compiled nanos per row> [<the two for a miss>]`,
   /// `chain <suboperator id> <nanos per row> [<compiled nanos per row>]` or
   /// `task <kind> <table bytes> <seconds>` per line.
   /// Lines starting with `#` are skipped.
   static MachineProfile load(const std::string& path);
   void save(const std::string& path) const;
};

/// Process-wide profile the pruning reads. Tools set it before running a query.
MachineProfile& machineProfile();

}

#endif //INKFUSE_MACHINEPROFILE_H
