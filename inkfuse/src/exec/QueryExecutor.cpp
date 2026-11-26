#include "exec/QueryExecutor.h"
#include "algebra/Aggregation.h"
#include "algebra/ProbeCut.h"
#include "algebra/suboperators/sources/TableScanSource.h"
#include "exec/MachineProfile.h"

#include <algorithm>
#include <chrono>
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
   // The decisions of this query (Step 1: probe cut, Step 2) read the estimates of the plan's operators. They are made
   // here, before any pipeline runs, from the table statistics.
   if (!control_block->estimates && rof_plan) {
      control_block->estimates = std::make_shared<const PlanEstimates>(estimatePlan(*control_block->root));
   }
   if (rof_plan) {
      // Step 1: only the probes of hash tables estimated to exceed the cache stay cut. First: the decisions below
      // read the plan that runs.
      applyProbeCutRule(control_block->dag, *control_block->estimates);
   }
   // Compile core limit: the compile jobs of all pipelines wait until the number of reserved CPUs is known.
   std::shared_ptr<PipelineExecutor::CompileSchedule> schedule;
   if (hybrid && hybridCompileByQueryFragments()) {
      schedule = std::make_shared<PipelineExecutor::CompileSchedule>();
   }
   for (size_t idx = 0; idx < pipes.size(); ++idx) {
      // Step 1: Set up the executors for the pipelines.
      const auto& pipe = pipes[idx];
      // TODO(benjamin) - run with multiple threads
      auto& executor = executors.emplace_back(*pipe, num_threads, mode, qname + "_pipe_" + std::to_string(idx), control_block);
      if (schedule) {
         executor.setCompileSchedule(schedule);
      }
      // If we have to generate code, already kick off asynchronous compilation.
      // This hides compilation latency much better than kicking it off at the beginning of each pipeline.
      switch (mode) {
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
      // Compile core limit: one CPU per JIT fragment of the whole query (all compile at once). Leave at least one
      // worker.
      size_t k = 0;
      for (const auto& executor : executors) {
         k += executor.jitFragments();
      }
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
