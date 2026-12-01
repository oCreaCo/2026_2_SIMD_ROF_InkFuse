#include "exec/QueryExecutor.h"
#include "algebra/Aggregation.h"
#include "algebra/ProbeCut.h"
#include "algebra/SimdSplit.h"
#include "algebra/suboperators/ColumnFilter.h"
#include "algebra/suboperators/sources/HashTableSource.h"
#include "algebra/suboperators/sources/TableScanSource.h"
#include "exec/FuseChunk.h"
#include "exec/MachineProfile.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <list>
#include <thread>
#include <unordered_map>
#include <vector>

namespace inkfuse::QueryExecutor {

namespace {

struct RuntimeStats {
   size_t single_threaded_micros;
   size_t multi_threaded_micros;
};

RuntimeStats runRuntimeTask(ExecutionContext& ctx, const PipelineDAG::RuntimeTask& task, size_t num_threads) {
   // Run the setup.
   auto st_start = std::chrono::steady_clock::now();
   task.prepare_function(ctx, num_threads);
   auto st_stop = std::chrono::steady_clock::now();
   // Run the parallel workers.
   std::vector<std::thread> workers;
   workers.reserve(num_threads);
   for (size_t k = 0; k < num_threads; ++k) {
      workers.emplace_back(task.worker_function, std::ref(ctx), k);
   }
   // Wait for them to be done.
   for (auto& worker : workers) {
      worker.join();
   }
   auto mt_stop = std::chrono::steady_clock::now();
   size_t st_micros = std::chrono::duration_cast<std::chrono::microseconds>(st_stop - st_start).count();
   size_t mt_micros = std::chrono::duration_cast<std::chrono::microseconds>(mt_stop - st_stop).count();
   return RuntimeStats{
      .single_threaded_micros = st_micros,
      .multi_threaded_micros = mt_micros,
   };
}

/// Fragment pruning: the cost of a pipeline, interpreted and compiled, with the constants of machineProfile() and the
/// estimates of the plan's operators (PlanEstimator, from the table statistics):
///   wall = max(CPU / workers, read bytes / bytes_per_second) + pipeline_overhead_seconds
/// - CPU: `primitiveCpuSeconds`, the calls and rows of every suboperator times the cost of its primitive, plus the
///   wait for the table columns it reads first.
/// - Memory: a floor as well. All workers together do not read faster than the bandwidth.
/// - Fixed: `pipeline_overhead_seconds` per pipeline (thread start, state setup). Compiled code does not save it.
/// - `MachineProfile::compileSeconds`: when the code of a pipeline is ready after the start of the query.

/// The estimate of the relational operator a suboperator comes from, nullptr if the statistics do not know it.
const OpEstimate* findEstimate(const PlanEstimates* estimates, const Suboperator& subop) {
   if (!estimates) {
      return nullptr;
   }
   const auto it = estimates->find(subop.getSourceOp());
   return it != estimates->end() && it->second.known ? &it->second : nullptr;
}

/// Bytes of the hash table of the relational operator a suboperator comes from (a join's build side, an
/// aggregation's groups; OpEstimate::table_bytes), 0 if it has none or there are no estimates.
double tableBytes(const PlanEstimates* estimates, const Suboperator& subop) {
   if (!estimates) {
      return 0;
   }
   const auto it = estimates->find(subop.getSourceOp());
   return it != estimates->end() ? it->second.table_bytes : 0.0;
}

/// Input rows and bytes per row of a pipeline from the schema, the plan and the estimates. nullopt if unknown.
std::optional<std::pair<double, double>> estimateInput(const Pipeline& pipe, const PlanEstimates* estimates) {
   const auto& subops = pipe.getSubops();
   if (const auto* scan = dynamic_cast<const TScanDriver*>(subops[0].get())) {
      // Schema: the scanned relation and the widths of the read columns (8 bytes for a string pointer).
      double bytes = 0;
      for (const auto& subop : subops) {
         if (dynamic_cast<const TScanIUProvider*>(subop.get())) {
            bytes += subop->getIUs()[0]->type->numBytes();
         }
      }
      return std::make_pair(static_cast<double>(scan->relationSize()), bytes);
   }
   if (dynamic_cast<const AtomicHashTableSource*>(subops[0].get())) {
      // Term project (TPC-H 22 queries): the continuation of a left outer join. It reads the join's hash table
      // once and handles at most the rows of the build side (those no probe row found).
      if (!estimates || !estimates->count(subops[0]->getSourceOp())) {
         return std::nullopt;
      }
      const OpEstimate& join = estimates->at(subops[0]->getSourceOp());
      const double rows = std::max(1.0, join.build_rows);
      return std::make_pair(rows, join.table_bytes / rows);
   }
   const bool ht_source = dynamic_cast<const SimpleHashTableSource*>(subops[0].get()) || dynamic_cast<const ComplexHashTableSource*>(subops[0].get());
   const auto* agg = dynamic_cast<const Aggregation*>(subops[0]->getSourceOp());
   if (!ht_source || !agg) {
      return std::nullopt;
   }
   // The estimated groups of the aggregation (PlanEstimator: at most the rows that reach it and the bound of the
   // group key's width, also if the statistics cannot estimate the keys). Without estimates only the key's bound.
   if (estimates) {
      if (const auto it = estimates->find(agg); it != estimates->end()) {
         return std::make_pair(it->second.rows_out, static_cast<double>(agg->entryBytes()));
      }
   }
   const size_t groups = agg->maxGroupsFromKeyWidth();
   if (groups == SIZE_MAX) {
      return std::nullopt;
   }
   return std::make_pair(static_cast<double>(groups), static_cast<double>(agg->entryBytes()));
}

/// Primitive cost model: CPU seconds of all workers together for the interpreted pipeline over `rows` input rows.
/// Every interpreted suboperator is called once per morsel and handles the rows that reach it: all rows in front of
/// the first filter, then the product of the pass rates of the filters in front of it (the estimates of the
/// relational operators the filters come from; a join's match filter is a filter). A filter's own suboperators
/// still read its input, and their cost per row depends on the filter's pass rate through the branch miss rate
/// (MachineProfile::filter_miss_nanos). A suboperator of a join or an aggregation costs what its primitive costs on
/// a hash table of the estimated size (MachineProfile::table_nanos); a join's lookups by the estimated share of
/// rows whose key is in the table (OpEstimate::match), an aggregate state at least its dependency chain
/// (MachineProfile::chain_nanos) for the share of rows that update one group (OpEstimate::dominant).
/// A filter without an estimate passes every row and its branch is as unpredictable as possible (upper bound).
/// The primitive costs are those of rows in the cache. The suboperator that reads a table column first also waits
/// for the memory (MachineProfile::memory_nanos_per_byte): the column's width per row it reads, at most a cache
/// line per row behind a filter that leaves few rows.
/// `compiled`: the same rows in compiled code (see MachineProfile): the compiled cost of every primitive, the loop
/// per input row, no calls. `simd_agg_cells` > 0: the pipeline's aggregation runs as SIMD aggregation with that
/// many cells, which replaces its suboperators.
double primitiveCpuSeconds(const Pipeline& pipe, double rows, const PlanEstimates* estimates, const MachineProfile& profile, bool compiled = false, size_t simd_agg_cells = 0) {
   const auto& subops = pipe.getSubops();
   const auto first_reads = firstReads(pipe);
   const double morsels = std::ceil(rows / static_cast<double>(DEFAULT_CHUNK_SIZE));
   const bool filter_model = profile.filter_base_nanos > 0 || profile.filter_miss_nanos > 0;
   const RelAlgOp* simd_agg = compiled && simd_agg_cells ? subops.back()->getSourceOp() : nullptr;
   bool simd_agg_counted = false;
   double fraction = 1.0;
   double nanos = compiled ? rows * profile.compiled_row_nanos : 0.0;
   // The estimate of the filter whose suboperators are being visited.
   const OpEstimate* filter = nullptr;
   bool in_filter = false;
   for (size_t k = 0; k < subops.size(); ++k) {
      const auto& subop = subops[k];
      const bool logic = dynamic_cast<const ColumnFilterLogic*>(subop.get()) != nullptr;
      if (in_filter && !logic) {
         // Behind the last suboperator of the filter.
         fraction *= filter ? filter->passRate() : 1.0;
         in_filter = false;
      }
      if (dynamic_cast<const ColumnFilterScope*>(subop.get())) {
         filter = findEstimate(estimates, *subop);
         in_filter = true;
      }
      if (!subop->outgoingStrongLinks()) {
         // An interpreted suboperator (PipelineExecutor::setUpInterpreted).
         // A join: the share of its rows whose key is in the table. An aggregation: the share of rows in one chain.
         const OpEstimate* op = findEstimate(estimates, *subop);
         const double table_bytes = tableBytes(estimates, *subop);
         const double match = op ? op->match : 1.0;
         const double dominant = op ? op->dominant : 0.0;
         double row_nanos;
         if (logic && filter_model) {
            // The branch of the compaction loop: a pass rate of 0.5 on i.i.d. rows is the worst case.
            const double miss_rate = filter && in_filter ? profile.branchMissRate(filter->passRate(), filter->transitionRate()) : profile.branchMissRate(0.5, 0.5);
            row_nanos = (profile.filter_base_nanos + profile.filter_miss_nanos * miss_rate) * (compiled ? profile.compiled_filter_ratio : 1.0);
         } else {
            row_nanos = compiled ? profile.compiledRowNanos(subop->id(), table_bytes, match, dominant) : profile.rowNanos(subop->id(), table_bytes, match, dominant);
         }
         if (simd_agg && subop->getSourceOp() == simd_agg) {
            // Replaced by the SIMD aggregation: its cost at the first of these suboperators.
            row_nanos = simd_agg_counted ? 0.0 : profile.simd_agg_row_nanos + static_cast<double>(simd_agg_cells) * profile.simd_agg_cell_nanos;
            simd_agg_counted = true;
         }
         nanos += (compiled ? 0.0 : morsels * profile.nanos_per_call) + rows * fraction * row_nanos;
         // A filter's suboperator reads the rows that pass.
         const double read_fraction = fraction * (logic && filter && in_filter ? filter->passRate() : 1.0);
         for (const double width : first_reads[k]) {
            nanos += rows * std::min(width, 64.0 * read_fraction) * profile.memory_nanos_per_byte * (compiled ? profile.compiled_memory_ratio : 1.0);
         }
      }
   }
   return 1e-9 * nanos;
}

/// Fragment pruning: what the cost model says about one pipeline.
struct PipelineCost {
   /// Wall seconds on all workers without the fixed pipeline time, interpreted and compiled. -1: no estimate.
   double interpreted = -1;
   double compiled = -1;
   /// Seconds from the start of the query until the code of all its JIT fragments is ready.
   double compile = 0;
   /// Its JIT fragments: one reserved CPU each (compile core limit).
   size_t fragments = 0;
   /// Wall seconds of the runtime tasks that run after it (estimateRuntimeTask).
   double task = 0;
};

/// Fragment pruning: the estimated end of the query, in seconds after its start, if exactly the pipelines in
/// `compiled` are compiled. The timeline of the hybrid backends with the compile core limit:
/// - All fragments start compiling with the query, each on its own reserved CPU: k = their number (at most
///   workers - 1). While any of them compiles, the interpreter has workers - k CPUs.
/// - The pipelines run one after the other. A pruned pipeline runs interpreted.
/// - A compiled pipeline runs interpreted on workers - k CPUs until its code is ready, then in the hybrid loop on all
///   workers: of every 40 morsels 4 run compiled, 4 interpreted and 32 on the faster path
///   (PipelineExecutor::runSwimlane).
/// - After a pipeline its runtime tasks run (a join's hash table build, an aggregation's merge). The compilations
///   go on meanwhile, so the code of the pipelines behind a long task is ready when they start.
/// A pipeline without an estimate takes no time.
double estimateQueryEnd(const std::vector<PipelineCost>& costs, const std::vector<bool>& compiled, size_t threads, double overhead) {
   size_t k = 0;
   double last_code = 0;
   for (size_t idx = 0; idx < costs.size(); ++idx) {
      if (compiled[idx]) {
         k += costs[idx].fragments;
         last_code = std::max(last_code, costs[idx].compile);
      }
   }
   k = std::min(k, threads - 1);
   const double warm_rate = static_cast<double>(threads - k) / static_cast<double>(threads);
   double now = 0;
   for (size_t idx = 0; idx < costs.size(); ++idx) {
      const PipelineCost& cost = costs[idx];
      now += overhead;
      if (cost.interpreted > 0) {
         // The interpreter without the reserved CPUs: until this pipeline's code is ready, or the last code of the
         // query for a pruned pipeline.
         const double slow = std::max(0.0, (compiled[idx] ? cost.compile : last_code) - now);
         if (slow * warm_rate >= cost.interpreted) {
            now += cost.interpreted / warm_rate;
         } else {
            const double rest = cost.interpreted - slow * warm_rate;
            const double ratio = cost.compiled / cost.interpreted;
            now += slow + rest * (compiled[idx] ? (4 * ratio + 4 + 32 * std::min(1.0, ratio)) / 40 : 1.0);
         }
      }
      now += cost.task;
   }
   return now;
}

/// Fragment pruning: the pipelines to compile, the set with the earliest estimated end of the query. Decided once,
/// before the query runs: the set fixes the reserved CPUs. A pipeline without an estimate is always compiled.
/// All subsets of the pipelines whose compiled code is faster than the interpreter are tried (of the 16 with the
/// largest possible saving, if there are more).
std::vector<bool> chooseCompiledPipelines(const std::vector<PipelineCost>& costs, size_t threads, double overhead) {
   std::vector<bool> best(costs.size(), false);
   std::vector<size_t> candidates;
   for (size_t idx = 0; idx < costs.size(); ++idx) {
      if (costs[idx].interpreted < 0) {
         best[idx] = true;
      } else if (costs[idx].compiled < costs[idx].interpreted) {
         candidates.push_back(idx);
      }
   }
   if (candidates.size() > 16) {
      std::partial_sort(candidates.begin(), candidates.begin() + 16, candidates.end(), [&](size_t a, size_t b) {
         return costs[a].interpreted - costs[a].compiled > costs[b].interpreted - costs[b].compiled;
      });
      candidates.resize(16);
   }
   const std::vector<bool> forced = best;
   double best_end = estimateQueryEnd(costs, best, threads, overhead);
   for (uint32_t pick = 1; pick < (1u << candidates.size()); ++pick) {
      std::vector<bool> set = forced;
      for (size_t j = 0; j < candidates.size(); ++j) {
         if (pick >> j & 1) {
            set[candidates[j]] = true;
         }
      }
      const double end = estimateQueryEnd(costs, set, threads, overhead);
      if (end < best_end) {
         best_end = end;
         best = std::move(set);
      }
   }
   return best;
}

/// Fragment pruning: what the cost model says about every pipeline of a plan run in the hybrid mode `mode`.
std::vector<PipelineCost> pipelineCosts(const PipelineDAG& dag, PipelineExecutor::ExecutionMode mode, const PlanEstimates* estimates, size_t num_threads) {
   const MachineProfile& profile = machineProfile();
   if (profile.nanos_per_row.empty()) {
      throw std::runtime_error("hybridExcludeShortPipelines() needs a machine profile with primitive costs");
   }
   const auto& pipes = dag.getPipelines();
   std::vector<PipelineCost> costs(pipes.size());
   for (size_t idx = 0; idx < pipes.size(); ++idx) {
      PipelineCost& cost = costs[idx];
      // What the JIT compiler gets for this pipeline, with the Step 2 decisions. Nothing is marked on the
      // pipeline here: setUpFusedAsync makes the same decisions when it sets up a compiled pipeline.
      const JitWork work = PipelineExecutor::jitWork(*pipes[idx], mode, estimates);
      cost.fragments = work.fragments;
      cost.compile = profile.compileSeconds(work);
      if (const auto input = estimateInput(*pipes[idx], estimates)) {
         const auto [rows, bytes] = *input;
         const double memory = rows * bytes / profile.bytes_per_second;
         cost.interpreted = std::max(primitiveCpuSeconds(*pipes[idx], rows, estimates, profile) / static_cast<double>(num_threads), memory);
         cost.compiled = std::max(primitiveCpuSeconds(*pipes[idx], rows, estimates, profile, true, work.simd_agg_cells) / static_cast<double>(num_threads), memory);
      }
   }
   for (const auto& task : dag.getRuntimeTasks()) {
      costs.at(task.after_pipe).task += estimateRuntimeTask(task, estimates, num_threads).seconds;
   }
   return costs;
}

} // namespace

std::vector<std::vector<double>> firstReads(const Pipeline& pipe) {
   const auto& subops = pipe.getSubops();
   std::vector<std::vector<double>> reads(subops.size());
   // Table columns no suboperator read yet.
   std::unordered_map<const IU*, double> unread;
   // Read by suboperators that run inside the next interpreted one (strong links).
   std::vector<double> pending;
   for (size_t k = 0; k < subops.size(); ++k) {
      const auto& subop = subops[k];
      if (dynamic_cast<const TScanIUProvider*>(subop.get())) {
         unread.emplace(subop->getIUs()[0], static_cast<double>(subop->getIUs()[0]->type->numBytes()));
         continue;
      }
      for (const IU* iu : subop->getSourceIUs()) {
         if (const auto it = unread.find(iu); it != unread.end()) {
            pending.push_back(it->second);
            unread.erase(it);
         }
      }
      if (!subop->outgoingStrongLinks()) {
         reads[k] = std::move(pending);
         pending.clear();
      }
   }
   return reads;
}

RuntimeTaskEstimate estimateRuntimeTask(const PipelineDAG::RuntimeTask& task, const PlanEstimates* estimates, size_t num_threads) {
   RuntimeTaskEstimate result;
   if (!estimates || !task.op) {
      return result;
   }
   const auto it = estimates->find(task.op);
   if (it == estimates->end()) {
      return result;
   }
   const OpEstimate& est = it->second;
   const bool merge = dynamic_cast<const Aggregation*>(task.op) != nullptr;
   result.kind = merge ? "merge" : "build";
   result.table_bytes = est.table_bytes;
   result.seconds = machineProfile().taskSeconds(result.kind, est.table_bytes);
   const double entries = static_cast<double>(num_threads) * est.rows_out;
   if (merge && entries > est.rows_in) {
      result.seconds *= est.rows_in / entries;
   }
   return result;
}

double estimateEnd(PipelineExecutor::QueryControlBlock& control_block, PipelineExecutor::ExecutionMode mode, size_t num_threads, bool compile) {
   if (!control_block.estimates) {
      control_block.estimates = std::make_shared<const PlanEstimates>(estimatePlan(*control_block.root));
   }
   if (mode != PipelineExecutor::ExecutionMode::Hybrid) {
      // The probe cuts of the plan that runs (StepwiseExecutor::prepareQuery).
      applyProbeCutRule(control_block.dag, *control_block.estimates);
   }
   const std::vector<PipelineCost> costs = pipelineCosts(control_block.dag, mode, control_block.estimates.get(), num_threads);
   const double overhead = machineProfile().pipeline_overhead_seconds;
   std::vector<bool> compiled(costs.size());
   if (compile) {
      compiled = chooseCompiledPipelines(costs, num_threads, overhead);
   } else {
      // A pipeline without an estimate is always compiled.
      for (size_t idx = 0; idx < costs.size(); ++idx) {
         compiled[idx] = costs[idx].interpreted < 0;
      }
   }
   return estimateQueryEnd(costs, compiled, num_threads, overhead);
}

StepwiseExecutor::StepwiseExecutor(PipelineExecutor::QueryControlBlockArc control_block_, PipelineExecutor::ExecutionMode mode, const std::string& qname, size_t num_threads_)
   : control_block(std::move(control_block_)), mode(mode), qname(qname), num_threads(num_threads_) {
}

void StepwiseExecutor::prepareQuery() {
   const auto& pipes = control_block->dag.getPipelines();
   const bool hybrid = mode == PipelineExecutor::ExecutionMode::Hybrid || mode == PipelineExecutor::ExecutionMode::HybridROF ||
      mode == PipelineExecutor::ExecutionMode::HybridROFSimd;
   const bool step2 = mode == PipelineExecutor::ExecutionMode::ROFSimd || mode == PipelineExecutor::ExecutionMode::HybridROFSimd;
   // The modes of the term project whose compiled path is a ROF plan.
   const bool rof_plan = mode == PipelineExecutor::ExecutionMode::HybridROF || step2;
   // General cost model: the decisions of this query (probe cut, SIMD split, SIMD aggregation, fragment pruning) read
   // the estimates of the plan's operators. They are made here, before any pipeline runs, from the table statistics.
   if (!control_block->estimates && (rof_plan || (hybrid && hybridExcludeShortPipelines()))) {
      control_block->estimates = std::make_shared<const PlanEstimates>(estimatePlan(*control_block->root));
   }
   if (rof_plan) {
      // Step 1: only the probes of hash tables estimated to exceed the cache stay cut. First: the decisions below
      // read the plan that runs.
      applyProbeCutRule(control_block->dag, *control_block->estimates);
   }
   const PlanEstimates* estimates = control_block->estimates.get();
   // Compile core limit: the compile jobs of all pipelines wait until the number of reserved CPUs is known.
   std::shared_ptr<PipelineExecutor::CompileSchedule> schedule;
   if (hybrid && hybridCompileByQueryFragments()) {
      schedule = std::make_shared<PipelineExecutor::CompileSchedule>();
   }
   // Fragment pruning: decide which pipelines are compiled, once and before any of them runs: the set fixes the CPUs
   // reserved for the compiler. It is the set with the earliest estimated end of the query (`estimateQueryEnd`): the
   // code of a pipeline has to save more time than its compilation takes from the interpreter. The inputs are the
   // estimates of the plan's operators (table statistics) and the machine profile (primitive costs interpreted and
   // compiled, compilation time), so a wrong decision comes from a wrong estimate or from what the timeline leaves
   // out (see there).
   exclusions.assign(pipes.size(), {});
   size_t expected_fragments = 0;
   if (hybrid && hybridExcludeShortPipelines()) {
      const MachineProfile& profile = machineProfile();
      const std::vector<PipelineCost> costs = pipelineCosts(control_block->dag, mode, estimates, num_threads);
      const std::vector<bool> compiled = chooseCompiledPipelines(costs, num_threads, profile.pipeline_overhead_seconds);
      for (size_t idx = 0; idx < pipes.size(); ++idx) {
         const PipelineCost& cost = costs[idx];
         exclusions[idx].excluded = compiled[idx] ? 0 : 1;
         exclusions[idx].est_compile_microseconds = 1e6 * cost.compile;
         if (cost.interpreted >= 0) {
            exclusions[idx].est_wall_microseconds = 1e6 * (cost.interpreted + profile.pipeline_overhead_seconds);
            exclusions[idx].est_compiled_wall_microseconds = 1e6 * (cost.compiled + profile.pipeline_overhead_seconds);
         }
         expected_fragments += compiled[idx] ? cost.fragments : 0;
      }
   }
   for (size_t idx = 0; idx < pipes.size(); ++idx) {
      // Step 1: Set up the executors for the pipelines.
      const auto& pipe = pipes[idx];
      const auto pipe_mode = exclusions[idx].excluded ? PipelineExecutor::ExecutionMode::Interpreted : mode;
      // TODO(benjamin) - run with multiple threads
      auto& executor = executors.emplace_back(*pipe, num_threads, pipe_mode, qname + "_pipe_" + std::to_string(idx), control_block);
      if (schedule) {
         executor.setCompileSchedule(schedule);
      }
      // If we have to generate code, already kick off asynchronous compilation.
      // This hides compilation latency much better than kicking it off at the beginning of each pipeline.
      switch (pipe_mode) {
         case PipelineExecutor::ExecutionMode::Fused:
            executor.preparePipeline(PipelineExecutor::ExecutionMode::Fused);
            break;
         case PipelineExecutor::ExecutionMode::Hybrid:
            executor.preparePipeline(PipelineExecutor::ExecutionMode::Fused);
            break;
         case PipelineExecutor::ExecutionMode::ROF:
         case PipelineExecutor::ExecutionMode::HybridROF:
            executor.preparePipeline(PipelineExecutor::ExecutionMode::ROF);
            break;
         case PipelineExecutor::ExecutionMode::ROFSimd:
         case PipelineExecutor::ExecutionMode::HybridROFSimd:
            executor.preparePipeline(PipelineExecutor::ExecutionMode::ROFSimd);
            break;
         default:
            break;
      }
   }
   if (schedule) {
      // Compile core limit: one CPU per JIT fragment of the whole query (all compile at once). Pruned pipelines have
      // no fragments. Leave at least one worker.
      size_t k = 0;
      for (const auto& executor : executors) {
         k += executor.jitFragments();
      }
      // The pruning counted the same fragments.
      assert(!hybridExcludeShortPipelines() || k == expected_fragments);
      k = std::min(k, num_threads - 1);
      for (auto& executor : executors) {
         executor.setReservedCompileCores(k);
      }
      schedule->open(k, num_threads - k);
   }
}

PipelineExecutor::PipelineStats StepwiseExecutor::runQuery() {
   PipelineExecutor::PipelineStats total_stats;
   size_t pipeline_idx = 0;
   const std::vector<PipelineDAG::RuntimeTask>& rt_tasks = control_block->dag.getRuntimeTasks();
   auto rt_tasks_it = rt_tasks.begin();
   for (auto& executor : executors) {
      // Step 2: Run the pipelines.
      const auto pipe_stats = executor.runPipeline();
      total_stats.codegen_microseconds += pipe_stats.codegen_microseconds;
      // Instrumentation: keep the per-pipeline records.
      for (const auto& record : pipe_stats.pipelines) {
         total_stats.pipelines.push_back(record);
         total_stats.pipelines.back().pipeline_idx = pipeline_idx;
         if (pipeline_idx < exclusions.size()) {
            total_stats.pipelines.back().compile_excluded = exclusions[pipeline_idx].excluded;
            total_stats.pipelines.back().est_wall_microseconds = exclusions[pipeline_idx].est_wall_microseconds;
            total_stats.pipelines.back().est_compiled_wall_microseconds = exclusions[pipeline_idx].est_compiled_wall_microseconds;
            total_stats.pipelines.back().est_compile_microseconds = exclusions[pipeline_idx].est_compile_microseconds;
         }
      }
      // Run all tasks belonging to this pipeline.
      while (rt_tasks_it != rt_tasks.end() && rt_tasks_it->after_pipe <= pipeline_idx) {
         assert(rt_tasks_it->after_pipe == pipeline_idx);
         ExecutionContext& ctx = *executor.context;
         const auto stats = runRuntimeTask(ctx, *rt_tasks_it, num_threads);
         total_stats.runtime_microseconds_st += stats.single_threaded_micros;
         total_stats.runtime_microseconds_mt += stats.multi_threaded_micros;
         if (!pipe_stats.pipelines.empty()) {
            total_stats.pipelines.back().runtime_microseconds_st += stats.single_threaded_micros;
            total_stats.pipelines.back().runtime_microseconds_mt += stats.multi_threaded_micros;
         }
         rt_tasks_it++;
      }
      pipeline_idx++;
   }
   return total_stats;
}

PipelineExecutor::PipelineStats runQuery(PipelineExecutor::QueryControlBlockArc control_block_, PipelineExecutor::ExecutionMode mode, const std::string& qname, size_t num_threads) {
   StepwiseExecutor executor(std::move(control_block_), mode, qname, num_threads);
   // Kick off preparation.
   executor.prepareQuery();
   // And instantly start execution - the backend will wait if compilation is not done yet.
   return executor.runQuery();
}

} // namespace inkfuse
