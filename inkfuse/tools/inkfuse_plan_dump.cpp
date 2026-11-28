// Term project, Phase 3: dump the suboperator DAG of TPC-H pipelines and simulate JIT | JIT cuts.
// Does not execute anything. For every pipeline it prints the suboperators with their strong links
// and ROF strategy. For every cut k (default: before each ColumnFilterScope and right after its
// ColumnFilterLogics) it repipes [0, k[ and [k, n[ with `repipeRequired`, the same call the ROF
// backend uses, prints the boundary IUs and writes the generated C of both fragments.
#include "algebra/CompilationContext.h"
#include "algebra/Aggregation.h"
#include "algebra/Pipeline.h"
#include "algebra/PlanEstimator.h"
#include "algebra/ProbeCut.h"
#include "algebra/SimdSplit.h"
#include "algebra/suboperators/ColumnFilter.h"
#include "algebra/suboperators/sinks/FuseChunkSink.h"
#include "algebra/suboperators/sources/TableScanSource.h"
#include "codegen/backend_c/BackendC.h"
#include "common/Helpers.h"
#include "common/TPCH.h"
#include "exec/MachineProfile.h"
#include "exec/PipelineExecutor.h"
#include "gflags/gflags.h"
#include "storage/TableStatistics.h"
#include <chrono>
#include <cxxabi.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>

DEFINE_string(queries, "q6,q19", "comma separated TPC-H queries");
DEFINE_string(out, "plan_dump", "output directory for the generated C fragments");
DEFINE_bool(rof_fragments, false, "instead of simulating cuts, list the JIT fragments of the existing ROF backend and their boundary sinks");
DEFINE_bool(filter_split, false, "build the Q19 plan with the lineitem filter split (numeric filter in front of the string filter)");
DEFINE_string(data, "", "directory with the .tbl files: load them and collect the table statistics");
DEFINE_int32(sample_runs, 128, "with -data: runs of the statistics sample per relation");
DEFINE_int32(sample_run_length, 32, "with -data: consecutive rows per run of the statistics sample");
DEFINE_string(sample_seeds, "42", "with -data: seed of the statistics sample; -estimates takes a comma separated list and prints one section per seed");
DEFINE_string(machine_profile, "", "machine profile (exec/MachineProfile.h) whose constants the decisions use; default: built-in constants");
DEFINE_bool(estimates, false, "instead of simulating cuts, print what the plan estimator derives from the table statistics for every pipeline (needs -data)");
DEFINE_bool(simd_splits, false, "like -rof_fragments, but for the ROFSimd backend: run the SIMD split pass and dump every JIT fragment's C as that backend generates it (the decisions need the table statistics: -data, else the tables are empty: no SIMD split, no probe is cut)");

namespace {

using namespace inkfuse;
using ROFStrategy = Suboperator::OptimizationProperties::ROFStrategy;

const std::map<std::string, decltype(tpch::q1)*> queries = {
   {"q1", tpch::q1}, {"q3", tpch::q3}, {"q4", tpch::q4}, {"q5", tpch::q5}, {"q6", tpch::q6},
   {"q13", tpch::q13}, {"q14", tpch::q14}, {"q18", tpch::q18}, {"q19", tpch::q19}, {"q_bigjoin", tpch::q_bigjoin},
   {"q10", tpch::q10}, {"q11", tpch::q11}, {"q12", tpch::q12}, {"q17", tpch::q17},
   {"q2", tpch::q2}, {"q7", tpch::q7}, {"q8", tpch::q8}, {"q9", tpch::q9}, {"q15", tpch::q15},
   {"q16", tpch::q16}, {"q20", tpch::q20}, {"q21", tpch::q21}, {"q22", tpch::q22},
   {"l_count", tpch::l_count}, {"l_point", tpch::l_point}};

std::string className(const Suboperator& op) {
   int status = 0;
   char* name = abi::__cxa_demangle(typeid(op).name(), nullptr, nullptr, &status);
   std::string res = status == 0 ? name : typeid(op).name();
   free(name);
   return res.substr(res.rfind("::") == std::string::npos ? 0 : res.rfind("::") + 2);
}

/// Stable short names for IUs: the IU name if it has one, otherwise iu<N> in order of appearance.
std::map<const IU*, std::string> names;

std::string iuName(const IU* iu) {
   if (!names.count(iu)) {
      const std::string fresh = iu->name.empty() ? "iu" + std::to_string(names.size()) : iu->name;
      names[iu] = fresh;
   }
   return names[iu];
}

std::string iuDesc(const IU* iu) {
   return iuName(iu) + ":" + iu->type->id() + "(" + std::to_string(iu->type->numBytes()) + "B)";
}

const char* rofName(ROFStrategy s) {
   switch (s) {
      case ROFStrategy::Default: return "";
      case ROFStrategy::BeginVectorized: return "BeginVec";
      case ROFStrategy::EndVectorized: return "EndVec";
   }
   return "?";
}

void printSubops(const Pipeline& pipe, const std::string& indent) {
   const auto& subops = pipe.getSubops();
   for (size_t k = 0; k < subops.size(); ++k) {
      const auto& op = *subops[k];
      std::cout << indent << k << "\t" << className(op) << "\t" << op.id()
                << "\tstrong_in=" << op.incomingStrongLinks() << " strong_out=" << op.outgoingStrongLinks()
                << "\trof=" << rofName(op.getOptimizationProperties().rof_strategy) << "\tin=[";
      for (auto iu : op.getSourceIUs()) std::cout << iuDesc(iu) << " ";
      std::cout << "]\tout=[";
      for (auto iu : op.getIUs()) std::cout << iuDesc(iu) << " ";
      std::cout << "]\n";
   }
}

/// Repipe [start, end[ like the ROF backend, print it and dump its C code.
void dumpFragment(const Pipeline& pipe, size_t start, size_t end, const std::string& name, OptimizationHints hints = {}) {
   auto frag = pipe.repipeRequired(start, end);
   size_t sink_bytes = 0;
   std::cout << "    fragment [" << start << "," << end << "[ -> " << name << ".c\n";
   printSubops(*frag, "      ");
   for (const auto& op : frag->getSubops()) {
      if (dynamic_cast<const FuseChunkSink*>(op.get())) sink_bytes += op->getSourceIUs()[0]->type->numBytes();
   }
   std::cout << "      materialized bytes per row (FuseChunkSinks): " << sink_bytes << "\n";
   // Codegen aborts the process (uncatchable) if an input IU has no provider, so check first.
   bool complete = true;
   for (const auto& op : frag->getSubops()) {
      for (auto iu : op->getSourceIUs()) {
         if (!frag->tryGetProvider(*iu)) {
            std::cout << "      MISSING PROVIDER: " << op->id() << " needs " << iuDesc(iu) << "\n";
            complete = false;
         }
      }
   }
   if (!complete) {
      std::cout << "      CODEGEN SKIPPED\n";
      return;
   }
   BackendC backend;
   CompilationContext comp(name, *frag, hints);
   comp.compile();
   auto program = backend.generate(comp.getProgram());
   program->dump();
   std::filesystem::copy_file("/tmp/" + name + ".c", FLAGS_out + "/" + name + ".c", std::filesystem::copy_options::overwrite_existing);
}

/// The estimates of the plan estimator per pipeline, in the line formats of the earlier per-query statistics files:
///   rows <query> <pipeline> <input rows>
///   sel <query> <pipeline> {<pass rate of every filter, in pipeline order; ? if unknown>}
///   cut <query> <pipeline> <pass rate> <#branches> {<reach> <pass> <transitions>}   (first filter with branches)
///   trans <query> <pipeline> <transitions of the whole predicate of that filter>
///   groups <query> <pipeline> <groups of the pipeline's aggregation>
/// and the decisions the Step 1 and Step 2 modes take with them:
///   probe <query> <pipeline> <bytes of the join's hash table> <1: the probe stays cut, 0: not>   (every hash join probe)
///   split <query> <pipeline> <cut position or -> <S_fused> <H> <gain>   (pipelines with a legal cut)
///   simdagg <query> <pipeline> <groups in registers>                                          (SIMD aggregation)
void dumpEstimates(const std::string& q, PipelineExecutor::QueryControlBlock& control_block) {
   const auto start = std::chrono::steady_clock::now();
   const PlanEstimates estimates = estimatePlan(*control_block.root);
   const double micros = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
   // Repeated: without the first touch of the sample and of the allocator.
   const auto again = std::chrono::steady_clock::now();
   for (size_t k = 0; k < 20; ++k) {
      estimatePlan(*control_block.root);
   }
   const double warm = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - again).count() / 20;
   std::cout << "# " << q << ": estimated in " << micros << " us (repeated: " << warm << " us)\n";
   const auto& pipes = control_block.dag.getPipelines();
   // Step 1: the probes (pipeline, first suboperator) and what the probe cut rule does with them. Applied first, as
   // in StepwiseExecutor::prepareQuery: the Step 2 decisions below read the plan that runs.
   std::vector<std::pair<size_t, const Suboperator*>> probes;
   for (size_t p = 0; p < pipes.size(); ++p) {
      for (const auto& op : pipes[p]->getSubops()) {
         if (op->getOptimizationProperties().rof_strategy == ROFStrategy::BeginVectorized) {
            probes.emplace_back(p, op.get());
         }
      }
   }
   applyProbeCutRule(control_block.dag, estimates);
   for (const auto& [p, op] : probes) {
      const auto est = estimates.find(op->getSourceOp());
      std::cout << "probe " << q << " " << p << " " << (est == estimates.end() ? 0.0 : est->second.table_bytes) << " "
                << (op->getOptimizationProperties().rof_strategy == ROFStrategy::BeginVectorized) << "\n";
   }
   for (size_t p = 0; p < pipes.size(); ++p) {
      const auto& subops = pipes[p]->getSubops();
      auto find = [&](const Suboperator& op) -> const OpEstimate* {
         auto it = estimates.find(op.getSourceOp());
         return it == estimates.end() ? nullptr : &it->second;
      };
      if (const OpEstimate* source = find(*subops[0])) {
         std::cout << "rows " << q << " " << p << " " << source->rows_out << "\n";
      }
      std::stringstream sel;
      bool cut_printed = false;
      for (const auto& op : subops) {
         if (!dynamic_cast<const ColumnFilterScope*>(op.get())) {
            continue;
         }
         const OpEstimate* est = find(*op);
         if (!est || !est->known) {
            sel << " ?";
            continue;
         }
         sel << " " << est->passRate();
         if (!cut_printed && !est->branches.empty()) {
            std::cout << "cut " << q << " " << p << " " << est->passRate() << " " << est->branches.size();
            for (const auto& branch : est->branches) {
               std::cout << " " << branch.reach << " " << branch.pass << " " << branch.transitions;
            }
            std::cout << "\ntrans " << q << " " << p << " " << est->transitionRate() << "\n";
            cut_printed = true;
         }
      }
      if (!sel.str().empty()) {
         std::cout << "sel " << q << " " << p << sel.str() << "\n";
      }
      if (dynamic_cast<const Aggregation*>(subops.back()->getSourceOp())) {
         const OpEstimate* est = find(*subops.back());
         std::cout << "groups " << q << " " << p << " " << (est && est->known ? std::to_string(est->rows_out) : "?") << "\n";
      }
      SimdCutChoice choice;
      const auto cut = markSimdSplit(*pipes[p], &estimates, &choice);
      if (choice.cut) {
         auto opt = [](const auto& v) { return v ? std::to_string(*v) : std::string("-"); };
         std::cout << "split " << q << " " << p << " " << opt(cut) << " " << choice.s_fused << " " << choice.h << " " << opt(choice.gain) << "\n";
      }
      if (const size_t groups = simdAggGroups(*pipes[p], &estimates)) {
         std::cout << "simdagg " << q << " " << p << " " << groups << "\n";
      }
   }
}

}

int main(int argc, char* argv[]) {
   gflags::ParseCommandLineFlags(&argc, &argv, true);
   std::filesystem::create_directories(FLAGS_out);
   simdSplitConfig().filter_split = FLAGS_filter_split;
   if (!FLAGS_machine_profile.empty()) {
      machineProfile() = MachineProfile::load(FLAGS_machine_profile);
   }
   auto schema = tpch::getTPCHSchema();
   std::vector<std::string> query_names;
   std::stringstream qs(FLAGS_queries);
   std::string q;
   while (std::getline(qs, q, ',')) {
      query_names.push_back(q);
   }
   if (!FLAGS_data.empty()) {
      helpers::loadDataInto(schema, FLAGS_data, true);
      std::stringstream seeds(FLAGS_sample_seeds);
      std::string seed;
      while (std::getline(seeds, seed, ',')) {
         const auto start = std::chrono::steady_clock::now();
         collectStatistics(schema, FLAGS_sample_runs, FLAGS_sample_run_length, std::stoull(seed));
         std::cerr << "statistics collected in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
         if (!FLAGS_estimates) {
            break;
         }
         std::cout << "## seed " << seed << "\n";
         for (const auto& name : query_names) {
            names.clear();
            PipelineExecutor::QueryControlBlock control_block(queries.at(name)(schema));
            dumpEstimates(name, control_block);
         }
      }
   }
   if (FLAGS_estimates) {
      return 0;
   }
   for (const auto& q : query_names) {
      names.clear();
      auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(queries.at(q)(schema));
      const auto& pipes = control_block->dag.getPipelines();
      // What StepwiseExecutor::prepareQuery derives from the table statistics.
      const PlanEstimates estimates = estimatePlan(*control_block->root);
      if (FLAGS_simd_splits) {
         // The probe cuts of the Step 2 modes.
         applyProbeCutRule(control_block->dag, estimates);
      }
      for (size_t p = 0; p < pipes.size(); ++p) {
         const auto& pipe = *pipes[p];
         std::cout << "== " << q << " pipeline " << p << " (" << pipe.getSubops().size() << " suboperators)\n";
         if (FLAGS_rof_fragments || FLAGS_simd_splits) {
            // Same interval logic and hints as PipelineExecutor::setUpFusedAsync (ROF / ROFSimd branch). The ROFSimd
            // backend compiles the probe section too (JIT | JIT at the lookup), the ROF backend has an AOT probe.
            bool simd_split = false;
            size_t simd_agg_groups = 0;
            if (FLAGS_simd_splits) {
               SimdCutChoice choice;
               const auto split = markSimdSplit(*pipes[p], &estimates, &choice);
               simd_split = split.has_value();
               simd_agg_groups = simdAggGroups(pipe, &estimates);
               if (simd_agg_groups) {
                  std::cout << "  SIMD aggregation: " << simd_agg_groups << " groups\n";
               }
               std::cout << "  SIMD split: " << (split ? std::to_string(*split) + " (" + pipe.getSubops()[*split]->id() + ")" : "none") << "\n";
               if (choice.cut) {
                  auto opt = [](const auto& v) { return v ? std::to_string(*v) : std::string("-"); };
                  std::cout << "  cost model: stats=" << (choice.has_stats ? "yes" : "no") << " cut=" << opt(choice.cut)
                            << " bytes=" << choice.bytes << " multi_pack=" << choice.multi_pack
                            << " S_fused=" << choice.s_fused << " H=" << choice.h << " gain=" << opt(choice.gain)
                            << " chosen=" << opt(choice.chosen) << "\n";
               }
            }
            const auto& subops = pipe.getSubops();
            std::vector<std::pair<size_t, size_t>> jit;
            size_t start = 0;
            bool in_vec = false;
            for (size_t k = 0; k < subops.size(); ++k) {
               const auto strat = subops[k]->getOptimizationProperties().rof_strategy;
               if (strat == ROFStrategy::SplitJIT) {
                  jit.emplace_back(start, k);
                  start = k;
               }
               if (FLAGS_simd_splits) {
                  if (strat == ROFStrategy::EndVectorized) {
                     jit.emplace_back(start, k);
                     start = k;
                  }
                  continue;
               }
               if (strat == ROFStrategy::BeginVectorized) {
                  in_vec = true;
                  jit.emplace_back(start, k);
               }
               if (strat == ROFStrategy::EndVectorized) {
                  start = k + 1;
                  in_vec = false;
               }
            }
            if (!in_vec) jit.emplace_back(start, subops.size());
            for (auto [s0, e0] : jit) {
               auto frag = pipe.repipeRequired(s0, e0);
               std::cout << "  JIT [" << s0 << "," << e0 << "[ sinks:";
               for (const auto& op : frag->getSubops()) {
                  if (!dynamic_cast<const FuseChunkSink*>(op.get())) continue;
                  const IU* iu = op->getSourceIUs()[0];
                  const bool scan_iu = dynamic_cast<const TScanIUProvider*>(&pipe.getProvider(*iu)) != nullptr;
                  std::cout << " " << iuDesc(iu) << (scan_iu ? "[SCAN_IU]" : "");
               }
               std::cout << "\n";
               if (FLAGS_simd_splits) {
                  OptimizationHints hints;
                  hints.sink_local_counter = simd_split;
                  hints.force_vectorize_loop = e0 < subops.size() && subops[e0]->getOptimizationProperties().rof_strategy == ROFStrategy::SplitJIT;
                  hints.explicit_simd_loop = hints.force_vectorize_loop;
                  hints.simd_agg_groups = simd_agg_groups;
                  dumpFragment(pipe, s0, e0, "simd_" + q + "_p" + std::to_string(p) + "_" + std::to_string(s0) + "_" + std::to_string(e0), hints);
               }
            }
            continue;
         }
         printSubops(pipe, "  ");
         // Candidate cuts: before every ColumnFilterScope (A) and after its ColumnFilterLogics (B).
         const auto& subops = pipe.getSubops();
         for (size_t k = 0; k < subops.size(); ++k) {
            if (!dynamic_cast<const ColumnFilterScope*>(subops[k].get())) continue;
            size_t b = k + 1;
            while (b < subops.size() && dynamic_cast<const ColumnFilterLogic*>(subops[b].get())) ++b;
            for (auto [label, cut] : {std::pair{"A", k}, std::pair{"B", b}}) {
               if (cut == 0 || cut >= subops.size()) continue;
               const std::string base = "plandump_" + q + "_p" + std::to_string(p) + "_cut" + label + std::to_string(cut);
               std::cout << "  -- cut " << label << " at " << cut << " (scope at " << k << ")\n";
               dumpFragment(pipe, 0, cut, base + "_a");
               dumpFragment(pipe, cut, subops.size(), base + "_b");
            }
         }
      }
   }
   return 0;
}
