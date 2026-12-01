#ifndef INKFUSE_QUERYEXECUTOR_H
#define INKFUSE_QUERYEXECUTOR_H

#include "exec/PipelineExecutor.h"
#include <list>

namespace inkfuse {

/// Central query executor responsible for executing a query through incremental fusion.
namespace QueryExecutor {

/// Executor that allows pre-compiling the query (crudely). Needed to get clean perf counters
/// for the evaluation.
struct StepwiseExecutor {
   StepwiseExecutor(PipelineExecutor::QueryControlBlockArc control_block_, PipelineExecutor::ExecutionMode mode, const std::string& qname, size_t num_threads_ = 1);

   /// Prepare the query, kicking off compilation.
   void prepareQuery();
   /// Run the query, perfoming the actual execution. Returns aggregated (summed) pipeline statistics.
   PipelineExecutor::PipelineStats runQuery();

   private:
   PipelineExecutor::QueryControlBlockArc control_block;
   PipelineExecutor::ExecutionMode mode;
   const std::string& qname;
   std::list<PipelineExecutor> executors;
   size_t num_threads;
   /// Fragment pruning, per pipeline: the decision and the estimates behind it (see PipelineRecord).
   struct Pruning {
      int excluded = 0;
      double est_wall_microseconds = -1;
      double est_compiled_wall_microseconds = -1;
      double est_compile_microseconds = -1;
   };
   std::vector<Pruning> exclusions;
};

/// Term project (general cost model): for every suboperator of `pipe`, the widths in bytes of the table columns it
/// is the first interpreted suboperator to read. It waits for the memory (MachineProfile::memory_nanos_per_byte);
/// the suboperators behind it find the morsel's rows in the cache.
std::vector<std::vector<double>> firstReads(const Pipeline& pipe);

/// Term project (general cost model): a runtime task between two pipelines as the cost model sees it.
struct RuntimeTaskEstimate {
   /// `build` (a join's hash table) or `merge` (the tables of an aggregation's workers): the kinds of
   /// MachineProfile::task_seconds. Empty: the statistics do not know the task's operator.
   std::string kind;
   /// Estimated bytes of the hash table (OpEstimate::table_bytes).
   double table_bytes = 0;
   /// Estimated wall seconds with `num_threads` workers. 0 without an estimate.
   double seconds = 0;
};
/// From the estimate of the task's operator and the machine profile. A merge of the profile reads every group from
/// every worker; here a worker cannot hold more entries than it saw rows, so the time is scaled by
/// rows / (workers * groups) if that is below 1. Too high if the group key is clustered in the scan order: every
/// group is then in the table of one worker (the statistics do not know that).
RuntimeTaskEstimate estimateRuntimeTask(const PipelineDAG::RuntimeTask& task, const PlanEstimates* estimates, size_t num_threads);

/// Term project (general cost model): when the fragment pruning expects the query to end, in seconds after its
/// start, if the plan runs in the hybrid mode `mode`: with the pipelines the pruning would compile, or, with
/// `compile` false, in the interpreter (no pipeline with an estimate is compiled). Needs the machine profile;
/// estimates the plan from the table statistics unless the control block has its estimates already.
/// A plan rewrite that pays off only in compiled code is decided with it (the Q19 filter split of Step 2, slower in
/// the interpreter): the tools run the rewritten plan if it is estimated to end before the original plan in the
/// interpreter, otherwise the original plan. The two plans are not compared with both compiled: the estimates of
/// compiled code are too inaccurate to rank two plans.
double estimateEnd(PipelineExecutor::QueryControlBlock& control_block, PipelineExecutor::ExecutionMode mode, size_t num_threads, bool compile = true);

/// Run a complete query to completion. Returns aggregated (summed) pipeline statistics.
PipelineExecutor::PipelineStats runQuery(PipelineExecutor::QueryControlBlockArc control_block_, PipelineExecutor::ExecutionMode mode, const std::string& qname = "query", size_t num_threads = 1);
};

}

#endif //INKFUSE_QUERYEXECUTOR_H
