#include "PerfEvent.hpp"
#include "algebra/SimdSplit.h"
#include "common/Helpers.h"
#include "common/TPCH.h"
#include "exec/Calibration.h"
#include "exec/MachineProfile.h"
#include "exec/QueryExecutor.h"
#include "gflags/gflags.h"
#include "interpreter/FragmentCache.h"
#include "storage/TableStatistics.h"
#include <chrono>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// String since it can be smaller than 1 - e.g. 0.01.
DEFINE_string(scale_factor, "1", "scale factor in the data directory");
DEFINE_int32(repetitions, 10, "how often each query should be run");
DEFINE_bool(perf_events, false, "should we collect perf events for each query?");
DEFINE_int32(threads, 0, "number of worker threads, 0 = all hardware threads");
DEFINE_string(backends, "", "comma separated backends to run (default: all)");
DEFINE_string(queries, "", "comma separated queries to run (default: all)");
DEFINE_string(machine_profile, "", "machine profile of the fragment pruning cost model (exec/MachineProfile.h); default: built-in constants");
DEFINE_string(calibrate_machine_profile, "", "measure the machine constants with -threads workers before loading the data (they replace those of -machine_profile, its primitive costs stay), write the profile to this file and use it");
DEFINE_uint64(calibration_rows, 0, "calibration workload of the machine profile (exec/Calibration.h): run its plans on generated tables with this many fact rows instead of the TPC-H queries on the data directory");
DEFINE_bool(interleave, false, "rep-major order: each rep runs every query on all backends back to back, backend order rotated per rep (Phase 8)");

namespace {

using namespace inkfuse;

const std::string usage_message = R"(inkfuse benchmarking tool:
Run as ./inkfuse_bench <scale_factor> <repetitions>
Generates result files 'result_inkfuse_<mode>_<scale_factor>.csv'

We generate one file for each mode {Interpreted, Fused, Hybrid},
indicating the different execution backends.

Make sure data for ingest is loaded in 'data' directory in the script's working
directory. Clang-14 needs to be installed as it's used for code generation.

If you want to demo inkfuse in a more interactive way try out the inkfuse_runner
binary instead.
)";

/// The queries used for benchmarking. -calibration_rows replaces them with the calibration plans.
std::vector<std::pair<std::string, std::function<std::unique_ptr<Print>(const Schema&)>>> queries = {
   {"q1", tpch::q1},
   {"q2", tpch::q2},
   {"q3", tpch::q3},
   {"q4", tpch::q4},
   {"q5", tpch::q5},
   {"q6", tpch::q6},
   {"q7", tpch::q7},
   {"q8", tpch::q8},
   {"q9", tpch::q9},
   {"q10", tpch::q10},
   {"q11", tpch::q11},
   {"q12", tpch::q12},
   {"q13", tpch::q13},
   {"q14", tpch::q14},
   {"q15", tpch::q15},
   {"q16", tpch::q16},
   {"q17", tpch::q17},
   {"q18", tpch::q18},
   {"q19", tpch::q19},
   {"q20", tpch::q20},
   {"q21", tpch::q21},
   {"q22", tpch::q22},
   {"q_bigjoin", tpch::q_bigjoin},
};

/// The execution modes used for benchmarking.
struct Backend {
   std::string name;
   PipelineExecutor::ExecutionMode mode;
   /// Hybrid modes: compile core limit, one reserved CPU per JIT fragment of the query (hybridCompileByQueryFragments()).
   bool core_limit = false;
   /// Hybrid modes: fragment pruning (hybridExcludeShortPipelines(), needs -machine_profile with primitive costs).
   bool pruning = false;
   /// Interpreted mode: record time and rows per suboperator (subops_*.csv, calibration of the pruning cost model).
   bool profile_suboperators = false;
};

/// The Step 2 modes (ROFSimd, HybridROFSimd) run the Q19 plan with the filter split. Their decisions and the
/// fragment pruning read the table statistics collected after loading (storage/TableStatistics.h).
/// The names keep the suffixes of the measurement records: auto = cut chosen by the cost model,
/// fs = Q19 filter split, agg = SIMD aggregation, ccj = compile core limit, ex2 = fragment pruning.
const std::vector<Backend> backends = {
   {"hybrid", PipelineExecutor::ExecutionMode::Hybrid},
   {"interpreted", PipelineExecutor::ExecutionMode::Interpreted},
   {"fused", PipelineExecutor::ExecutionMode::Fused},
   {"rof", PipelineExecutor::ExecutionMode::ROF},
   // Step 1.
   {"hybrid_rof", PipelineExecutor::ExecutionMode::HybridROF},
   // Step 2, and its compiled path alone (static).
   {"rof_simd_auto_fs_agg", PipelineExecutor::ExecutionMode::ROFSimd},
   {"hybrid_rof_simd_auto_fs_agg", PipelineExecutor::ExecutionMode::HybridROFSimd},
   // Step 2 with the optimizations: compile core limit, fragment pruning, both (the final configuration).
   {"hybrid_rof_simd_auto_fs_agg_ccj", PipelineExecutor::ExecutionMode::HybridROFSimd, true},
   {"hybrid_rof_simd_auto_fs_agg_ex2", PipelineExecutor::ExecutionMode::HybridROFSimd, false, true},
   {"hybrid_rof_simd_auto_fs_agg_ccj_ex2", PipelineExecutor::ExecutionMode::HybridROFSimd, true, true},
   // Calibration of the pruning cost model: the interpreted backend with the suboperator profile.
   // Its latency includes the profiling overhead.
   {"interpreted_prof", PipelineExecutor::ExecutionMode::Interpreted, false, false, true},
};

}

int main(int argc, char* argv[]) {
   gflags::SetUsageMessage(usage_message);
   gflags::ParseCommandLineFlags(&argc, &argv, true);

   const auto sf = FLAGS_scale_factor;
   const auto reps = FLAGS_repetitions;
   const auto perf_events = FLAGS_perf_events;

   const auto num_threads = perf_events ? 1 : (FLAGS_threads > 0 ? static_cast<unsigned>(FLAGS_threads) : std::max(1u, std::thread::hardware_concurrency()));
   std::cout << "Running on " << num_threads << " threads." << std::endl;

   // Populate the fragment cache.
   std::cout << "Generating & Loading Fragments ..." << std::endl;
   FragmentCache::instance();

   // Machine profile of the fragment pruning cost model (Phase 9): measured here, loaded, or the built-in constants.
   if (!FLAGS_machine_profile.empty()) {
      machineProfile() = MachineProfile::load(FLAGS_machine_profile);
   }
   if (!FLAGS_calibrate_machine_profile.empty()) {
      // The measured constants replace the loaded ones; the primitive costs of -machine_profile stay.
      const MachineProfile measured = MachineProfile::calibrate(num_threads);
      machineProfile().threads = measured.threads;
      machineProfile().bytes_per_second = measured.bytes_per_second;
      machineProfile().pipeline_overhead_seconds = measured.pipeline_overhead_seconds;
      machineProfile().min_compile_seconds = measured.min_compile_seconds;
      machineProfile().branch_miss_cycles = measured.branch_miss_cycles;
      machineProfile().branch_miss_curve = measured.branch_miss_curve;
      machineProfile().misses_per_transition = measured.misses_per_transition;
      machineProfile().stlf_cycles_per_passing_row = measured.stlf_cycles_per_passing_row;
      machineProfile().boundary_cycles_per_byte = measured.boundary_cycles_per_byte;
      machineProfile().core_cycles_per_ns = measured.core_cycles_per_ns;
      machineProfile().save(FLAGS_calibrate_machine_profile);
   }
   std::cout << "Machine profile: " << machineProfile().threads << " threads, " << machineProfile().bytes_per_second / 1e9 << " GB/s, pipeline overhead "
             << machineProfile().pipeline_overhead_seconds * 1e3 << " ms, min compile " << machineProfile().min_compile_seconds * 1e3 << " ms, mispredict "
             << machineProfile().branch_miss_cycles << " cycles" << std::endl;

   // Load data.
   std::cout << "Loading Data ..." << std::endl;
   auto schema = FLAGS_calibration_rows > 0 ? calibrationSchema(FLAGS_calibration_rows) : tpch::getTPCHSchema();
   if (FLAGS_calibration_rows > 0) {
      queries.clear();
      for (const auto& plan : calibrationPlans()) {
         queries.emplace_back(plan.name, plan.build);
      }
   }
   {
      auto start = std::chrono::steady_clock::now();
      if (FLAGS_calibration_rows == 0) {
         helpers::loadDataInto(schema, "data", true);
      }
      auto end = std::chrono::steady_clock::now();
      std::cout << "Loaded after " << std::chrono::duration_cast<std::chrono::seconds>(end - start).count() << " seconds" << std::endl;
      // General cost model: the table statistics, once per loaded database.
      collectStatistics(schema);
      std::cout << "Table statistics after " << std::chrono::duration<double>(std::chrono::steady_clock::now() - end).count() << " seconds" << std::endl;
   }

   // If we are collecting perf events, set up the collector.
   BenchmarkParameters params;
   std::ofstream perf_outfile;
   if (perf_events) {
      const std::string perf_f_name = "inkfuse_bench_perf_result_" + sf + ".csv";
      perf_outfile.open(perf_f_name);
      if (!perf_outfile.is_open()) {
         throw std::runtime_error("Could not open result file " + perf_f_name);
      }
   }
   params.setParam("name", "inkfuse_microbenchmark");
   params.setParam("sf", sf);
   bool write_header = true;

   std::set<std::string> selected;
   {
      std::stringstream bs(FLAGS_backends);
      std::string b;
      while (std::getline(bs, b, ',')) {
         selected.insert(b);
      }
   }

   auto is_selected = [&](const Backend& backend) { return selected.empty() || selected.count(backend.name); };
   std::set<std::string> selected_queries;
   {
      std::stringstream qs(FLAGS_queries);
      std::string q;
      while (std::getline(qs, q, ',')) {
         selected_queries.insert(q);
      }
   }
   auto is_query_selected = [&](size_t k) { return selected_queries.empty() || selected_queries.count(queries[k].first); };

   /// State of one backend over the whole benchmark.
   struct BackendRun {
      const Backend* backend;
      SimdSplitConfig simd;
      // Measurements. Pairs of (total_time <milliseconds>, compilation_stalled <microseconds>).
      // Term project (Phase 9): total_time keeps microseconds (fractional ms) for the short SF1 queries.
      std::vector<std::vector<std::pair<double, size_t>>> measurements;
      // Instrumentation outputs (term project, Phase 1). Written outside the timed region.
      std::ofstream pipeline_outfile;
      std::ofstream hybrid_outfile;
      std::ofstream subop_outfile;
   };

   auto set_up = [&](const Backend& backend) {
      BackendRun run{&backend, SimdSplitConfig{}, std::vector<std::vector<std::pair<double, size_t>>>(queries.size())};
      const auto backend_mode = backend.mode;
      if (backend_mode == PipelineExecutor::ExecutionMode::ROFSimd || backend_mode == PipelineExecutor::ExecutionMode::HybridROFSimd) {
         // Step 2: the Q19 filter split.
         run.simd.filter_split = true;
      }
      if (!perf_events) {
         const std::string p_name = "pipelines_inkfuse_" + backend.name + "_" + sf + ".csv";
         run.pipeline_outfile.open(p_name);
         if (!run.pipeline_outfile.is_open()) {
            throw std::runtime_error("Could not open result file " + p_name);
         }
         run.pipeline_outfile << "engine,query,sf,rep,pipeline,wall_us,codegen_us,compiled_ready,compile_us,compile_ready_offset_us,compile_excluded,est_wall_us,subops,fragments,simd_subops,simd_agg_cells,est_compiled_wall_us,est_compile_us,runtime_st_us,runtime_mt_us,task,task_bytes,est_runtime_us,est_end_us,alt_est_end_us,alt_ran\n";
         if (backend_mode == PipelineExecutor::ExecutionMode::Hybrid || backend_mode == PipelineExecutor::ExecutionMode::HybridROF ||
             backend_mode == PipelineExecutor::ExecutionMode::HybridROFSimd) {
            const std::string h_name = "hybrid_morsels_inkfuse_" + backend.name + "_" + sf + ".csv";
            run.hybrid_outfile.open(h_name);
            if (!run.hybrid_outfile.is_open()) {
               throw std::runtime_error("Could not open result file " + h_name);
            }
            run.hybrid_outfile << "engine,query,sf,rep,pipeline,thread,"
                               << "warmup_interp_morsels,warmup_interp_tuples,"
                               << "trial_compiled_morsels,trial_compiled_tuples,"
                               << "trial_interp_morsels,trial_interp_tuples,"
                               << "chosen_compiled_morsels,chosen_compiled_tuples,"
                               << "chosen_interp_morsels,chosen_interp_tuples\n";
         }
         if (backend.profile_suboperators) {
            const std::string s_name = "subops_inkfuse_" + backend.name + "_" + sf + ".csv";
            run.subop_outfile.open(s_name);
            if (!run.subop_outfile.is_open()) {
               throw std::runtime_error("Could not open result file " + s_name);
            }
            run.subop_outfile << "engine,query,sf,rep,pipeline,subop,id,calls,rows_in,rows_out,nanos,table_bytes,first_read_bytes,dominant\n";
         }
      }
      return run;
   };

   /// Run query k once. `run_id` makes the generated code names unique (q<N>_<run_id>).
   auto run_one = [&](BackendRun& run, size_t k, int32_t rep, size_t run_id) {
      const std::string& backend_name = run.backend->name;
      const auto backend_mode = run.backend->mode;
      simdSplitConfig() = run.simd;
      hybridCompileByQueryFragments() = run.backend->core_limit;
      hybridExcludeShortPipelines() = run.backend->pruning;
      interpreterProfiling() = run.backend->profile_suboperators;
      params.setParam("backend", backend_name);
      const auto& [q_name, query_f] = queries[k];
      params.setParam("query", q_name);
      params.setParam("rep", std::to_string(rep));
      auto root = query_f(schema);
      auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(std::move(root));
      // Step 2 with the fragment pruning: the filter split of Q19 pays off only in compiled code, in the
      // interpreter the plan with the split is slower. It runs if its estimated end, with the pipelines the pruning
      // compiles, is earlier than that of the plan without the split in the interpreter. Otherwise the plan without
      // the split runs, in the same mode. Both estimates are made inside the measured time.
      PipelineExecutor::QueryControlBlockArc alt_plan;
      if (run.backend->pruning && run.simd.filter_split && q_name == "q19") {
         simdSplitConfig().filter_split = false;
         alt_plan = std::make_shared<PipelineExecutor::QueryControlBlock>(query_f(schema));
         simdSplitConfig().filter_split = true;
      }
      // Pipelines CSV: the estimated end of the plan of the backend's configuration and of the alternative in the
      // interpreter (-1 without an alternative), and whether the alternative ran.
      double est_end = -1;
      double alt_est_end = -1;
      bool alt_ran = false;
      const auto start = std::chrono::steady_clock::now();
      if (alt_plan) {
         est_end = QueryExecutor::estimateEnd(*control_block, backend_mode, num_threads);
         alt_est_end = QueryExecutor::estimateEnd(*alt_plan, backend_mode, num_threads, false);
         if (alt_est_end <= est_end) {
            control_block = std::move(alt_plan);
            alt_ran = true;
         }
      }
      PipelineExecutor::PipelineStats query_stats;
      if (perf_events) {
         if (num_threads != 1) {
            throw std::runtime_error("Measuring InkFuse with perf events only support a single thread.");
         }
         // Split into compilation and execution as we don't want compilation to populate
         // perf metrics.
         QueryExecutor::StepwiseExecutor exec(control_block, backend_mode, q_name + "_" + std::to_string(run_id));
         exec.prepareQuery();
         // Wait until compilation is definitely done.
         std::this_thread::sleep_for(std::chrono::milliseconds(200));
         // And now perfom the actual execution, measuring the CPU metrics.
         PerfEventBlock block(perf_outfile, 1, params, write_header);
         query_stats = exec.runQuery();
         write_header = false;
      } else {
         query_stats = QueryExecutor::runQuery(control_block, backend_mode, q_name + "_" + std::to_string(run_id), num_threads);
      }
      const auto stop = std::chrono::steady_clock::now();
      const double millis = std::chrono::duration<double, std::milli>(stop - start).count();
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      run.measurements[k].emplace_back(millis, query_stats.codegen_microseconds);
      if (perf_events) {
         // A codegen stall would mean the 200 ms wait was too short.
         std::cout << "perf " << backend_name << " " << q_name << " rep " << rep << " codegen_us " << query_stats.codegen_microseconds << "\n";
      } else {
         // Inputs of the machine profile's fit: what the JIT compiler gets for a pipeline (compilation time), the
         // hash table a suboperator touches (primitive cost by table size).
         std::shared_ptr<const PlanEstimates> estimates = control_block->estimates;
         if (!estimates && run.backend->profile_suboperators) {
            estimates = std::make_shared<const PlanEstimates>(estimatePlan(*control_block->root));
         }
         for (const auto& p : query_stats.pipelines) {
            Pipeline& pipe = *control_block->dag.getPipelines()[p.pipeline_idx];
            const JitWork work = PipelineExecutor::jitWork(pipe, backend_mode, estimates.get());
            // The runtime task after the pipeline (a pipeline has one sink, so at most one): its estimate.
            QueryExecutor::RuntimeTaskEstimate task;
            for (const auto& rt_task : control_block->dag.getRuntimeTasks()) {
               if (rt_task.after_pipe == p.pipeline_idx) {
                  task = QueryExecutor::estimateRuntimeTask(rt_task, estimates.get(), num_threads);
               }
            }
            run.pipeline_outfile << "inkfuse_" << backend_name << "," << q_name << "," << sf << "," << rep << ","
                                 << p.pipeline_idx << "," << p.wall_microseconds << "," << p.codegen_microseconds << ","
                                 << p.compiled_ready << "," << p.compile_microseconds << "," << p.compile_ready_offset_microseconds << ","
                                 << p.compile_excluded << "," << p.est_wall_microseconds << "," << work.subops << "," << work.fragments << ","
                                 << work.simd_subops << "," << work.simd_agg_cells << "," << p.est_compiled_wall_microseconds << ","
                                 << p.est_compile_microseconds << "," << p.runtime_microseconds_st << "," << p.runtime_microseconds_mt << ","
                                 << task.kind << "," << task.table_bytes << "," << 1e6 * task.seconds << ","
                                 << (est_end < 0 ? -1.0 : 1e6 * est_end) << "," << (alt_est_end < 0 ? -1.0 : 1e6 * alt_est_end) << "," << alt_ran << "\n";
            for (size_t t = 0; t < p.hybrid_threads.size(); ++t) {
               const auto& h = p.hybrid_threads[t];
               run.hybrid_outfile << "inkfuse_" << backend_name << "," << q_name << "," << sf << "," << rep << ","
                                  << p.pipeline_idx << "," << t << ","
                                  << h.warmup_interpreted.morsels << "," << h.warmup_interpreted.tuples << ","
                                  << h.trial_compiled.morsels << "," << h.trial_compiled.tuples << ","
                                  << h.trial_interpreted.morsels << "," << h.trial_interpreted.tuples << ","
                                  << h.chosen_compiled.morsels << "," << h.chosen_compiled.tuples << ","
                                  << h.chosen_interpreted.morsels << "," << h.chosen_interpreted.tuples << "\n";
            }
            const auto first_reads = QueryExecutor::firstReads(pipe);
            for (const auto& s : p.subops) {
               const auto est = estimates->find(pipe.getSubops()[s.subop_idx]->getSourceOp());
               double first_read_bytes = 0;
               for (const double width : first_reads[s.subop_idx]) {
                  first_read_bytes += width;
               }
               run.subop_outfile << "inkfuse_" << backend_name << "," << q_name << "," << sf << "," << rep << "," << p.pipeline_idx << ","
                                 << s.subop_idx << "," << s.id << "," << s.calls << "," << s.rows_in << "," << s.rows_out << "," << s.nanos << ","
                                 << (est != estimates->end() ? est->second.table_bytes : 0.0) << "," << first_read_bytes << ","
                                 << (est != estimates->end() ? est->second.dominant : 0.0) << "\n";
            }
         }
         run.pipeline_outfile.flush();
         run.hybrid_outfile.flush();
         run.subop_outfile.flush();
      }
   };

   // Note: if perf_events is set, the result duration is unreliable since we sleep to let
   // code generation finish. Don't print the measurements in that case to not allow misuse.
   auto write_results = [&](const BackendRun& run) {
      if (perf_events) {
         return;
      }
      const std::string f_name = "result_inkfuse_" + run.backend->name + "_" + sf + ".csv";
      std::ofstream outfile;
      outfile.open(f_name);
      if (!outfile.is_open()) {
         throw std::runtime_error("Could not open result file " + f_name);
      }
      for (size_t k = 0; k < queries.size(); ++k) {
         const auto& [q_name, _] = queries[k];
         for (auto& measurement : run.measurements[k]) {
            outfile << "inkfuse_" << run.backend->name << "," << q_name << "," << sf << "," << std::fixed << std::setprecision(3) << measurement.first << ","
                    << measurement.second << "\n";
         }
      }
      outfile.close();
   };

   if (!FLAGS_interleave) {
      // Benchmark each backend.
      for (const auto& backend : backends) {
         if (!is_selected(backend)) {
            continue;
         }
         auto run = set_up(backend);
         std::cout << "Benchmarking backend " << backend.name << "\n";
         for (size_t k = 0; k < queries.size(); ++k) {
            if (!is_query_selected(k)) {
               continue;
            }
            std::cout << "Benchmarking query " << queries[k].first << "\n";
            for (int32_t rep = 0; rep < reps; ++rep) {
               run_one(run, k, rep, rep);
            }
         }
         write_results(run);
      }
   } else {
      // Term project Phase 8: one sequential pass per backend shifts the results by the position in the process
      // (results/phase7/interleave_rof_auto/). Here every rep runs each query on all backends back to back.
      std::vector<BackendRun> runs;
      for (const auto& backend : backends) {
         if (is_selected(backend)) {
            runs.push_back(set_up(backend));
         }
      }
      const size_t n = runs.size();
      for (int32_t rep = 0; rep < reps; ++rep) {
         std::cout << "Benchmarking rep " << rep << "\n";
         for (size_t k = 0; k < queries.size(); ++k) {
            if (!is_query_selected(k)) {
               continue;
            }
            for (size_t j = 0; j < n; ++j) {
               const size_t idx = (rep + j) % n;
               run_one(runs[idx], k, rep, rep * n + idx);
            }
         }
      }
      for (const auto& run : runs) {
         write_results(run);
      }
   }

   return 0;
}
