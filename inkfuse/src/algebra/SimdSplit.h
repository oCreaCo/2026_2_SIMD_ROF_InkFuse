#ifndef INKFUSE_SIMDSPLIT_H
#define INKFUSE_SIMDSPLIT_H

#include "algebra/PlanEstimator.h"
#include <cstddef>
#include <optional>

namespace inkfuse {

struct Pipeline;

/// Configuration of the ROFSimd / HybridROFSimd modes (term project, Step 2): the SIMD split with the cut chosen by
/// the cost model and lowered to AVX-512, the SIMD aggregation and the Q19 filter split.
struct SimdSplitConfig {
   /// Q19 plan variant: split the lineitem filter into a numeric filter (l_quantity) followed by
   /// a string filter (l_shipinstruct, l_shipmode). The string predicates then only run on the rows that
   /// pass the numeric one, and the numeric filter can be cut by the SIMD split pass.
   /// The tools set it for the Step 2 modes; the other modes keep the original plan.
   bool filter_split = false;
   /// SIMD aggregation: the hash aggregation of a JIT fragment is lowered to AVX-512 if its estimated group count
   /// is at most `simd_agg_max_groups` (see simdAggGroups, lowerSimdAggWhile).
   size_t simd_agg_max_groups = 8;
};

/// Cost model that chooses the SIMD cut of a pipeline. All terms are cycles per input row of the pipeline.
/// The data dependent inputs are the estimates of the pipeline's first filter (PlanEstimator: pass rate and the
/// branches of the fused loop, from the table statistics). Without them (no statistics, or a predicate the sample
/// cannot evaluate) no pipeline is cut.
/// The constants are those of the machine profile (MachineProfile::calibrate measures them on the machine).
/// - S_fused = P * sum_i reach_i * b(q_i, t_i): mispredicts of the fused loop's predicate branches,
///   b(q, t) = miss rate of a branch with pass rate q whose outcome changes between two consecutive rows with
///   rate t (MachineProfile::branchMissRate), P = cycles per mispredict (branch_miss_cycles).
/// - H = pass_rate * c_stlf (stlf_cycles_per_passing_row) if the fused loop packs two or more values into one
///   scratch pad key after the filter
///   (before any further filter).
///   The packed key is read back as a whole, store-to-load forwarding fails, and this stall hides the
///   mispredicts: the fused loop costs about max(H, S_fused) instead of H + S_fused.
/// - gain = max(H, S_fused) - H - c_boundary * pass_rate * bytes   (compaction removes the branches;
///   c_boundary: boundary_cycles_per_byte)
/// The cut is made if the gain exceeds `min_gain`, otherwise the pipeline stays fused.
struct SimdCutChoice {
   /// The filter has estimates.
   bool has_stats = false;
   /// The legal cut position behind the filter (index of the first suboperator of the second fragment), if any.
   std::optional<size_t> cut;
   /// Bytes per passing row crossing the cut.
   size_t bytes = 0;
   /// The fused loop packs two or more values into one scratch pad key after the filter.
   bool multi_pack = false;
   double s_fused = 0;
   double h = 0;
   std::optional<double> gain;
   /// The cut, if it is made.
   std::optional<size_t> chosen;

   /// Cycles per row the gain must exceed: a margin for the model's error, not a property of the machine.
   static constexpr double min_gain = 1.0;
};

/// Process-wide configuration of the ROFSimd modes. A benchmark knob: tools set it before running
/// a query, the executor reads it when setting up a pipeline.
SimdSplitConfig& simdSplitConfig();

/// SIMD split pass (term project, Step 2). ROF's SIMD rule adapted to InkFuse: if a table scan
/// pipeline starts with a prefix of SIMD-able predicates that ends in a filter, start a new JIT
/// fragment at that filter (JIT·SIMD | JIT). The pass marks the first suboperator of the second
/// fragment with `ROFStrategy::SplitJIT`. Only the ROFSimd / HybridROFSimd execution modes honor the marker.
///
/// Rules (PROJECT_PLAN §5.2):
/// - The pipeline starts with a TScanDriver. Only the first filter is considered (one cut per pipeline).
/// - Every suboperator before the filter is a TScanIUProvider or a comparison / AND / OR over
///   fixed-size numeric, date, char or bool IUs. At least one such predicate exists.
/// - The cut lies in the first JIT interval, i.e. before any existing ROF (AOT) interval.
/// - The cut lies behind the filter: behind the ColumnFilterLogic suboperators that follow the scope. The predicate
///   fragment writes only the rows that pass (compaction). It is only legal if the next suboperator has no incoming
///   strong link, is not an existing ROF interval and is not a materialize_tuple (repipeRequired cannot start a
///   fragment there).
/// - No FuseChunkSink after the cut (e.g. of a Print) consumes an IU that crosses the cut: the boundary sink
///   would write the same FuseChunk column (found with l_point).
/// - A legal cut is made if the cost model of SimdCutChoice gains from it: cut or no cut.
/// @param estimates estimates of the plan's operators (nullptr, or none for this pipeline's filter: no cut).
/// @param choice if set, receives the cost-model terms.
/// @return the index of the marked suboperator, if any.
/// A pipeline that is already marked keeps its cut: a second call returns it (`choice` is then not filled).
std::optional<size_t> markSimdSplit(Pipeline& pipe, const PlanEstimates* estimates, SimdCutChoice* choice = nullptr);

/// The cut markSimdSplit marks, or has marked, without changing the pipeline: for the decisions that are made before
/// a pipeline is set up (PipelineExecutor::jitWork for the fragment pruning).
std::optional<size_t> simdSplitCut(const Pipeline& pipe, const PlanEstimates* estimates, SimdCutChoice* choice = nullptr);

/// SIMD aggregation (term project, Step 2): the number of groups to keep in registers for the hash aggregation that
/// `pipe` feeds, 0 if the SIMD aggregation does not apply. It applies if the aggregation packs its group key into
/// a simple key of at most 8 bytes and its estimated group count is at most `simd_agg_max_groups`. A wrong count is
/// not a wrong result: rows of further groups take the scalar path of the generated code.
size_t simdAggGroups(const Pipeline& pipe, const PlanEstimates* estimates);

}

#endif //INKFUSE_SIMDSPLIT_H
