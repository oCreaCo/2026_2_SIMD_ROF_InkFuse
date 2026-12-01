#ifndef INKFUSE_PIPELINEEXECUTOR_H
#define INKFUSE_PIPELINEEXECUTOR_H

#include "algebra/Pipeline.h"
#include "algebra/PlanEstimator.h"
#include "algebra/RelAlgOp.h"
#include "common/Barrier.h"
#include "exec/InterruptableJob.h"
#include "exec/MachineProfile.h"
#include "exec/runners/CompiledRunner.h"
#include "exec/runners/PipelineRunner.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <map>
#include <mutex>
#include <utility>

namespace inkfuse {

namespace QueryExecutor {
struct StepwiseExecutor;
};

struct InterruptableJob;

/// Term project, compile core limit: the Hybrid modes reserve one CPU per JIT fragment of the query for background
/// compilation, k = min(all JIT fragments of the query, #workers - 1). A fragment is one single-threaded clang
/// process, and all fragments compile at once from the start of the query.
/// The compile threads, and the clang processes they spawn, run on the CPUs of the last k workers (a worker is
/// pinned to the CPU of its thread id). In pipelines reading a table scan, those k workers wait instead of
/// interpreting during the warm-up and join once the pipeline's code is ready. Other sources (e.g. HashTableSource)
/// hand every thread its own morsels, there all workers run as before.
bool& hybridCompileByQueryFragments();
/// Term project, fragment pruning: the Hybrid modes compile only the pipelines whose code makes the query end
/// earlier, counting the CPUs their compilation takes from the interpreter. Judged once, before the query runs, from
/// the schema (rows of the scanned table, widths of the read columns), the plan (suboperators, filters, the group
/// key of an aggregation read by the pipeline), the estimates of the plan's operators from the table statistics
/// (algebra/PlanEstimator.h) and the machine profile (machineProfile(), exec/MachineProfile.h; it must contain
/// primitive costs). The other pipelines run interpreted, and their fragments do not count for the compile core
/// limit. See QueryExecutor::StepwiseExecutor::prepareQuery.
bool& hybridExcludeShortPipelines();
/// Term project: the Interpreted mode records, per interpreted suboperator of a pipeline, the calls, the input and
/// output rows and the time over all workers (PipelineRecord::subops). Calibration of the pruning cost model; one
/// clock read per suboperator and morsel. The other modes ignore it.
bool& interpreterProfiling();

/// The pipeline executor takes a full pipeline and runs it.
/// It uses the PipelineRunners in the background to execute a fraction of the overall pipeline.
struct PipelineExecutor {
   /// Control block keeping a relational algebra tree alive until all pipelines and
   /// their spawned background tasks are done executing.
   struct QueryControlBlock {
      explicit QueryControlBlock(RelAlgOpPtr root_) : root(std::move(root_)) {
         root->decay(dag);
      }

      /// The root of the algebra tree.
      RelAlgOpPtr root;
      /// The PipelineDAG that was produced by the algebra tree.
      PipelineDAG dag;
      /// Term project (general cost model): what the table statistics say about the operators of the plan. Set by
      /// StepwiseExecutor::prepareQuery for the modes that decide with them, unless it is already set.
      std::shared_ptr<const PlanEstimates> estimates;
   };
   using QueryControlBlockArc = std::shared_ptr<QueryControlBlock>;

   /// Compile core limit: holds the background compile jobs of one query until its reserved CPUs are known, then
   /// pins them there. Shared with the detached compile threads.
   struct CompileSchedule {
      /// Called once every fragment of the query is known: the compile jobs run on the CPUs [first_cpu, first_cpu + k[.
      /// k = 0 does not pin.
      void open(size_t k, size_t first_cpu);
      /// Block until `open`, then pin the calling thread to the reserved CPUs. Returns false if `interrupt` fires
      /// first (the pipeline no longer needs the code).
      bool acquire(const InterruptableJob& interrupt);

      private:
      std::mutex lock;
      std::condition_variable cv;
      bool opened = false;
      size_t cpus = 0;
      size_t first_cpu = 0;
   };

   /// Which execution mode should be chosen for this pipeline?
   enum class ExecutionMode : uint8_t {
      /// In fused mode, the complete pipeline gets compiled and then executed.
      Fused,
      /// In interpreted mode, we only use the pre-compiled fragments to run the query.
      Interpreted,
      /// In ROF mode, we use relaxed operator fusion based on the heuristics introduced by the
      /// `ROFScopeGuard`s.
      ROF,
      /// In hybrid mode, we switch between fused and interpreted execution based on runtime statistics.
      Hybrid,
      /// Like hybrid mode, but the compiled path runs the ROF plan instead of the fully fused pipeline. Of the ROF
      /// plan's cuts only those at the probes of hash tables estimated to exceed the cache are kept
      /// (algebra/ProbeCut.h). Unlike ROF, the probe section is compiled too: JIT (.. hash + prefetch) | JIT (lookup
      /// ..) instead of JIT | AOT probe | JIT. Term project, Step 1.
      HybridROF,
      /// Like the compiled path of HybridROF, and with the SIMD split (table scan pipelines with SIMD-able
      /// predicates are additionally cut at the first filter where the cost model says so, JIT·SIMD | JIT) and
      /// the SIMD aggregation. The decisions read the table statistics. Term project, Step 2.
      ROFSimd,
      /// Like HybridROF, but the compiled path runs the ROFSimd plan. Term project, Step 2.
      HybridROFSimd,
   };

   /// Term project (general cost model): what setUpFusedAsync hands to the JIT compiler for `pipe` when the
   /// pipeline runs in `mode` (a hybrid mode counts its compiled path), the input of MachineProfile::compileSeconds.
   /// The Step 1 and 2 modes compile the probe section too (JIT | JIT); the Step 2 modes count the SIMD split
   /// setUpFusedAsync marks (or has marked). The pipeline is not changed: the fragment pruning asks before
   /// the pipeline is set up.
   static JitWork jitWork(const Pipeline& pipe, ExecutionMode mode, const PlanEstimates* estimates);

   /// Create a new pipeline executor.
   /// @param pipe_ the backing pipe to be executed
   /// @param mode_ the execution mode to execute the pipeline in
   /// @param full_name_ the name of the full compiled binary
   PipelineExecutor(Pipeline& pipe_, size_t num_threads_, ExecutionMode mode_ = ExecutionMode::Hybrid, std::string full_name_ = "", QueryControlBlockArc control_block_ = nullptr);

   ~PipelineExecutor() noexcept;

   const ExecutionContext& getExecutionContext() const;

   /// Prepare the pipeline. Triggers asynchronous compilation for
   /// compiled/hybrid mode.
   /// Does not have to be called before `runPipeline`, but allows kicking
   /// off asynchronous preparation work.
   void preparePipeline(ExecutionMode prep_mode);

   /// Compile core limit (hybridCompileByQueryFragments): set by StepwiseExecutor::prepareQuery. The schedule before
   /// `preparePipeline`, the reserved cores (decided from all pipelines' fragments) before `runPipeline`.
   void setCompileSchedule(std::shared_ptr<CompileSchedule> schedule_) { schedule = std::move(schedule_); }
   void setReservedCompileCores(size_t k) { reserved_compile_cores = k; }
   /// Number of JIT fragments of this pipeline.
   size_t jitFragments() const { return compile_state.size(); }

   /// Statistics about the execution of a finished pipeline.
   struct PipelineStats {
      /// How many microseconds was execution stalled on waiting for code generation?
      size_t codegen_microseconds = 0;
      /// How much time was spent in runtime tasks (single threaded part)?
      size_t runtime_microseconds_st = 0;
      /// How much time was spent in runtime tasks (multi threaded part)?
      size_t runtime_microseconds_mt = 0;

      // ---- Instrumentation (term project, Phase 1). Does not influence execution. ----
      /// Number of morsels and tuples that took one execution path.
      struct MorselCount {
         size_t morsels = 0;
         size_t tuples = 0;
      };
      /// Morsel counts of one worker thread in the hybrid backend, split by why a path was taken.
      struct HybridThreadStats {
         /// Interpreted before the compiled code was ready.
         MorselCount warmup_interpreted;
         /// Forced trials (the first `compile_trials` + `interpret_trials` of every 40 morsels).
         MorselCount trial_compiled;
         MorselCount trial_interpreted;
         /// The remaining morsels, run with the path of higher measured throughput.
         MorselCount chosen_compiled;
         MorselCount chosen_interpreted;
      };
      /// Statistics of a single pipeline.
      struct PipelineRecord {
         /// Index of the pipeline within the query (set by the QueryExecutor).
         size_t pipeline_idx = 0;
         /// Wall-clock time of `runPipeline`, i.e. without runtime tasks after the pipeline.
         size_t wall_microseconds = 0;
         /// Same as `PipelineStats::codegen_microseconds`, for this pipeline only.
         size_t codegen_microseconds = 0;
         /// Was the generated code of all JIT fragments ready when the pipeline finished?
         /// Always false for the interpreted backend.
         bool compiled_ready = false;
         /// Background compilation time (repipe + C generation + clang + dlopen) of all JIT fragments,
         /// from the first kick-off to the last fragment being ready. -1 if not ready.
         int64_t compile_microseconds = -1;
         /// When the last JIT fragment became ready, relative to the start of `runPipeline`.
         /// Negative if the code was ready before the pipeline started. Only valid if `compiled_ready`.
         int64_t compile_ready_offset_microseconds = 0;
         /// Hybrid backend only: per worker thread morsel counts, indexed by thread id.
         std::vector<HybridThreadStats> hybrid_threads;
         /// interpreterProfiling(): one entry per interpreted suboperator, summed over the workers.
         struct SubopProfile {
            /// Index and id of the suboperator in the pipeline.
            size_t subop_idx = 0;
            std::string id;
            size_t calls = 0;
            /// Rows of the suboperator's first non-void input column (the morsel size for a source), and of its
            /// first non-void output column.
            size_t rows_in = 0;
            size_t rows_out = 0;
            size_t nanos = 0;
         };
         std::vector<SubopProfile> subops;
         /// Fragment pruning (hybridExcludeShortPipelines()): 0 compiled, 1 pruned (the estimated end of the query is
         /// not earlier with its code). Set by the QueryExecutor.
         int compile_excluded = 0;
         /// What the pruning estimated: the wall time on all workers interpreted and compiled (incl. the fixed
         /// pipeline time), and when the pipeline's code is ready after the start of the query. -1 if none.
         double est_wall_microseconds = -1;
         double est_compiled_wall_microseconds = -1;
         double est_compile_microseconds = -1;
         /// The runtime tasks that ran after the pipeline (a join's hash table build, an aggregation's merge): their
         /// single-threaded and multi-threaded part. Set by the QueryExecutor.
         size_t runtime_microseconds_st = 0;
         size_t runtime_microseconds_mt = 0;
      };
      /// One record per executed pipeline, in execution order.
      std::vector<PipelineRecord> pipelines;
   };
   /// Run the full pipeline to completion.
   PipelineStats runPipeline();

   /// Run only a single morsel.
   /// @return true if there are more morsels.
   Suboperator::PickMorselResult runMorsel(size_t thread_id);

   private:
   /// Run a full morsel through the compiled path.
   Suboperator::PickMorselResult runFusedMorsel(size_t thread_id);
   /// Run a full morsel through the interpreted path.
   Suboperator::PickMorselResult runInterpretedMorsel(size_t thread_id);
   /// Run a full morsel through the ROF path.
   Suboperator::PickMorselResult runROFMorsel(size_t thread_id);

   /// Is this one of the hybrid modes switching between interpreted and compiled execution?
   bool isHybrid() const { return mode == ExecutionMode::Hybrid || mode == ExecutionMode::HybridROF || mode == ExecutionMode::HybridROFSimd; }
   /// The preparation mode for the compiled path of a hybrid mode: Fused for Hybrid, ROF for HybridROF,
   /// ROFSimd for HybridROFSimd.
   ExecutionMode hybridCompiledMode() const {
      if (mode == ExecutionMode::HybridROF) {
         return ExecutionMode::ROF;
      }
      if (mode == ExecutionMode::HybridROFSimd) {
         return ExecutionMode::ROFSimd;
      }
      return ExecutionMode::Fused;
   }
   /// Hybrid modes: are all JIT fragments compiled? Takes every fragment's `compiled_lock`.
   bool allFragmentsReady();
   /// HybridROFSimd: undo the interpreter's zero-copy scans for this thread, so that the FuseChunk
   /// columns of scanned IUs point to their own buffers again. A JIT fragment may write these columns
   /// through a FuseChunkSink; without this, it would write into the table.
   void restoreZeroCopyColumns(size_t thread_id);

   // Run a morsel and retry it if the `restart_flag` gets set to true.
   // This is needed to defend against e.g. hash table resizes without
   // massively complicating the generated code.
   void runMorselWithRetry(PipelineRunner& runner, size_t thread_id);

   /// After preparation in `runPipeline`, schedules the worker threads performing
   /// query processing. Waits for all worker threads to be done.
   void runSwimlanes();
   /// Execution loop for a thread. Called after preparation in `runPipeline`.
   /// @param compile_prep_barrier If we are in hybrid mode, a OnceBarrier is used
   ///            to synchronize all threads around preparation of the compiled runner.
   /// @param warmup_exhausted Set once a warm-up worker ran out of morsels. Releases the workers that wait on
   ///            a reserved compile core (Phase 8b): their pipeline ends before its code is ready.
   void threadSwimlane(size_t thread_id, OnceBarrier& compile_prep_barrier, std::atomic<bool>& warmup_exhausted);

   /// Set up interpreted state in a synchronous way.
   void setUpInterpreted();
   /// Set up fused state in an asynchronous way. There might be multiple
   /// compilation jobs if we are performing ROF.
   /// Returns a handle to the threads performing asynchronous compilation.
   std::vector<std::thread> setUpFusedAsync(ExecutionMode mode);
   /// Clean up the fuse chunks for a new morsel.
   void cleanUp(size_t thread_id);

   /// Asynchronous state used for background compilation that may outlive this PipelineExecutor.
   struct AsyncCompileState {
      AsyncCompileState(QueryControlBlockArc control_block_, std::shared_ptr<ExecutionContext> context_, std::pair<size_t, size_t> jit_interval_)
         : context(std::move(context_)), control_block(std::move(control_block_)), jit_interval(jit_interval_){};

      /// Which suboperator indices are covered by this code fragment?
      std::pair<size_t, size_t> jit_interval;
      /// Lock protecting shared state with the background thread doing async compilation.
      std::mutex compiled_lock;
      /// Compiled fragments identified by [start, end[ index pairs.
      std::unique_ptr<CompiledRunner> compiled;
      /// Control block - frees relational algebra tree once all pipelines including their
      /// async compilation is done.
      QueryControlBlockArc control_block;
      /// AsyncCompileState needs to keep the execution context alive.
      std::shared_ptr<ExecutionContext> context;
      /// Compilation interrupt. Allows aborting compilation if interpretation
      /// is done before the compiled code is ready.
      InterruptableJob interrupt;
      /// Was fused mode set up successfully? Atomic since this is done asynchronously.
      bool fused_set_up = false;
      /// Instrumentation: when compilation of this fragment was kicked off and when it became ready.
      /// `compile_done` is protected by `compiled_lock` and only valid if `fused_set_up`.
      std::chrono::steady_clock::time_point compile_start;
      std::chrono::steady_clock::time_point compile_done;
   };

   /// Execution context. Unified across all runners as fuse chunks have to be shared.
   std::shared_ptr<ExecutionContext> context;
   /// Control block - frees relational algebra tree once all pipelines including their
   /// async compilation is done.
   QueryControlBlockArc control_block;
   /// Shared compilation state with the background thread doing code generation.
   /// We need multiple `compile_state`s per pipeline to account for multiple ROF
   /// fragments.
   std::vector<std::shared_ptr<AsyncCompileState>> compile_state;
   /// Backing pipeline.
   Pipeline& pipe;
   /// Interpreters for the different sub-operators.
   std::vector<PipelineRunnerPtr> interpreters;
   /// For every suboperator, the optional interpreter index.
   std::vector<std::optional<size_t>> interpreter_offsets;
   /// Backing execution mode.
   ExecutionMode mode;
   /// Potential full name of the generated program.
   std::string full_name;
   /// Was the pipeline set-up started for the interpreted mode?
   bool interpreter_setup_started = false;
   /// Was the pipeline set-up started for the compiled mode?
   bool compiler_setup_started = false;
   /// Did the SIMD split pass cut this pipeline (ROFSimd / HybridROFSimd)? Only then do the boundary sinks write
   /// columns that the interpreter's ZeroCopyScan rebinds, so only then HybridROFSimd restores them.
   bool simd_split = false;
   /// Compile core limit: CPUs reserved for compilation, decided per query from the fragments
   /// (setReservedCompileCores). 0 without the limit.
   size_t reserved_compile_cores = 0;
   /// Does the pipeline read a table scan? Only then the workers on the reserved cores wait during the warm-up:
   /// any worker can pick its morsels. Other sources (HashTableSource) hand every thread its own.
   bool scan_source = false;
   /// Compile core limit: shared by the pipelines of the query (nullptr: compile right away, not pinned).
   std::shared_ptr<CompileSchedule> schedule;

   /// The background thread performing compilation.
   std::vector<std::thread> compilation_jobs;
   /// Instrumentation: per-thread morsel counts of the hybrid backend. Every worker thread
   /// writes only its own slot, once, at the end of its swimlane.
   std::vector<PipelineStats::HybridThreadStats> hybrid_thread_stats;
   /// interpreterProfiling(): suboperator index of every interpreter, and the per worker profiles.
   std::vector<size_t> interpreter_subops;
   std::vector<std::vector<PipelineStats::PipelineRecord::SubopProfile>> subop_thread_profiles;
   /// Like runInterpretedMorsel, but times every interpreter and counts its rows into `profile`.
   /// `columns`: the worker's input and output column of every interpreter (nullptr if none), resolved by the caller.
   Suboperator::PickMorselResult runInterpretedMorselProfiled(size_t thread_id, std::vector<PipelineStats::PipelineRecord::SubopProfile>& profile, const std::vector<std::pair<const Column*, const Column*>>& columns);

   /// Query executor is responsible for running runtime tasks. It needs access to the
   /// ExecutionContext.
   friend struct QueryExecutor::StepwiseExecutor;
};

}

#endif //INKFUSE_PIPELINEEXECUTOR_H
