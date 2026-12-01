#include "algebra/Print.h"
#include "algebra/SimdSplit.h"
#include "common/Helpers.h"
#include "common/TPCH.h"
#include "exec/MachineProfile.h"
#include "exec/QueryExecutor.h"
#include "gflags/gflags.h"
#include "interpreter/FragmentCache.h"
#include "storage/Relation.h"
#include "storage/TableStatistics.h"
#include <chrono>
#include <deque>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <vector>

DEFINE_string(machine_profile, "", "machine profile of the fragment pruning cost model (exec/MachineProfile.h)");
DEFINE_bool(profile_suboperators, false, "Interpreted mode: time every suboperator (Phase 9 calibration; the profile itself is only written by inkfuse_bench)");
DEFINE_bool(hybrid_exclude_short_pipelines, false, "Hybrid modes: fragment pruning, do not compile pipelines whose code cannot pay off (needs -machine_profile with primitive costs)");
DEFINE_bool(hybrid_compile_by_query_fragments, false, "Hybrid modes: compile core limit, one reserved CPU per JIT fragment of the query");
DEFINE_int32(result_precision, 6, "significant digits of the floating-point numbers in the printed result rows (17: exact, for result checks)");

namespace {

using namespace inkfuse;

const std::string help = R"(inkfuse runner commands:
help - show this message
exit - exit the program
load sf<X> - load TPC-H data in "/sf<X>"
show - show what scale factor that got loaded
mute - don't show query text
unmute - do show query text
threads <K> - set number of worker threads to k, default 1  
mode <ExecMode> - change default execution mode  
run q<N> [mode <ExecMode>] - run TPC-H query <N> on the loaded sf<X>
                             optional ExecMode in {Compiled, Interpreted, Hybrid, ROF}
                             default Hybrid.
)";

bool mute = false;

/// Term project: the TPC-H queries upstream does not have (TPCH22.cpp).
const std::unordered_map<std::string, std::unique_ptr<Print> (*)(const Schema&)> added_queries{
   {"q2", tpch::q2},
   {"q7", tpch::q7},
   {"q8", tpch::q8},
   {"q9", tpch::q9},
   {"q10", tpch::q10},
   {"q11", tpch::q11},
   {"q12", tpch::q12},
   {"q15", tpch::q15},
   {"q16", tpch::q16},
   {"q17", tpch::q17},
   {"q20", tpch::q20},
   {"q21", tpch::q21},
   {"q22", tpch::q22},
};

std::vector<std::string> splitCommand(const std::string& command) {
   std::vector<std::string> elems;
   std::istringstream input(command);
   std::string item;
   while (std::getline(input, item, ' ')) {
      elems.push_back(item);
   }
   return elems;
}

/// `alternative`: the original plan of a query whose plan `root` is rewritten for compiled code. It runs instead of
/// `root` unless `root` is estimated to end before the alternative in the interpreter (QueryExecutor::estimateEnd).
void runQuery(const std::string& q_name, std::unique_ptr<Print> root, PipelineExecutor::ExecutionMode mode, size_t num_threads, std::unique_ptr<Print> alternative = nullptr) {
   static size_t q_id = 0;
   std::ifstream input("q/" + q_name + ".sql");
   if (!mute && input.is_open()) {
      std::stringstream str;
      str << input.rdbuf();
      std::cout << "Running query\n"
                << str.str() << std::endl;
   }
   auto* printer = root->printer.get();
   printer->setOstream(std::cout);
   auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(std::move(root));
   PipelineExecutor::QueryControlBlockArc other;
   auto* other_printer = printer;
   if (alternative) {
      other_printer = alternative->printer.get();
      other_printer->setOstream(std::cout);
      other = std::make_shared<PipelineExecutor::QueryControlBlock>(std::move(alternative));
   }
   auto start = std::chrono::steady_clock::now();
   if (other && QueryExecutor::estimateEnd(*other, mode, num_threads, false) <= QueryExecutor::estimateEnd(*control_block, mode, num_threads)) {
      control_block = std::move(other);
      printer = other_printer;
   }
   auto stats = QueryExecutor::runQuery(control_block, mode, q_name + "_" + std::to_string(q_id++), num_threads);
   auto stop = std::chrono::steady_clock::now();
   std::cout << "Produced " << printer->num_rows << " rows after ";
   std::cout << std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count() << "ms";
   std::cout << " (" << stats.codegen_microseconds << " codegen micros; ";
   std::cout << stats.runtime_microseconds_st << " runtime micros st; ";
   std::cout << stats.runtime_microseconds_mt << " runtime micros mt)\n";
}

} // namespace

// InkFuse main binary to have some fun with queries.
int main(int argc, char* argv[]) {
   gflags::SetUsageMessage("inkfuse_runner");
   gflags::ParseCommandLineFlags(&argc, &argv, true);
   inkfuse::hybridCompileByQueryFragments() = FLAGS_hybrid_compile_by_query_fragments;
   inkfuse::hybridExcludeShortPipelines() = FLAGS_hybrid_exclude_short_pipelines;
   inkfuse::interpreterProfiling() = FLAGS_profile_suboperators;
   if (!FLAGS_machine_profile.empty()) {
      inkfuse::machineProfile() = inkfuse::MachineProfile::load(FLAGS_machine_profile);
   }

   std::cout.precision(FLAGS_result_precision);

   std::cout << "Starting Up ..." << std::endl;

   // Populate the fragment cache.
   FragmentCache::instance();

   std::cout << "Fragments Loaded - Ready to Go\n"
             << std::endl;

   // Only ingest data once and share it across tests.
   std::optional<Schema> loaded;
   std::string loaded_name;

   size_t thread_count = 1;
   PipelineExecutor::ExecutionMode default_mode = PipelineExecutor::ExecutionMode::Hybrid;
   auto parse_mode = [](std::string str) -> std::optional<PipelineExecutor::ExecutionMode> {
      // Term project, Step 2: ROFSimd and HybridROFSimd run the Q19 plan with the filter split. The other modes keep
      // the original plan.
      simdSplitConfig() = SimdSplitConfig{};
      simdSplitConfig().filter_split = str == "ROFSimd" || str == "HybridROFSimd";
      if (str == "Compiled") {
         return PipelineExecutor::ExecutionMode::Fused;
      } else if (str == "Interpreted") {
         return PipelineExecutor::ExecutionMode::Interpreted;
      } else if (str == "Hybrid") {
         return PipelineExecutor::ExecutionMode::Hybrid;
      } else if (str == "HybridROF") {
         return PipelineExecutor::ExecutionMode::HybridROF;
      } else if (str == "ROF") {
         return PipelineExecutor::ExecutionMode::ROF;
      } else if (str == "ROFSimd") {
         return PipelineExecutor::ExecutionMode::ROFSimd;
      } else if (str == "HybridROFSimd") {
         return PipelineExecutor::ExecutionMode::HybridROFSimd;
      } else {
         return std::nullopt;
      }
   };

   for (std::string command; std::getline(std::cin, command);) {
      std::vector<std::string> split = splitCommand(command);
      try {
         if (split.empty()) {
            continue;
         } else if (split[0] == "exit") {
            break;
         } else if (split[0] == "mute") {
            mute = true;
         } else if (split[0] == "unmute") {
            mute = false;
         } else if (split[0] == "help") {
            std::cout << help << std::endl;
         } else if (split[0] == "show") {
            if (loaded_name.empty()) {
               std::cout << "No data loaded" << std::endl;
            } else {
               std::cout << "Loaded scale factor " << loaded_name << std::endl;
            }
         } else if (split[0] == "load") {
            if (split.size() < 2) {
               std::cout << "invoke 'load' as 'load sf<X>'\n"
                         << std::endl;
            } else if (!loaded_name.empty()) {
               std::cout << "already loaded " << loaded_name
                         << std::endl;
            } else {
               std::cout << "Loading data at " << split[1] << std::endl;
               auto start = std::chrono::steady_clock::now();
               loaded = tpch::getTPCHSchema();
               helpers::loadDataInto(*loaded, split[1], true);
               // General cost model: the table statistics, once per loaded database.
               collectStatistics(*loaded);
               auto end = std::chrono::steady_clock::now();
               std::cout << "Loaded after " << std::chrono::duration_cast<std::chrono::seconds>(end - start).count() << " seconds" << std::endl;
               loaded_name = split[1];
            }
         } else if (split[0] == "threads") {
            if (split.size() < 2) {
               std::cout << "invoke 'load' as 'load <K>'\n"
                         << std::endl;
            } else {
               std::cout << "Setting threads to " << split[1] << std::endl;
               thread_count = std::stoull(split[1]);
            }
         } else if (split[0] == "mode") {
            if (split.size() < 2) {
               std::cout << "invoke 'mode' as 'mode <ExecMode>' where <ExecMode> in {Compiled|Interpreted|Hybrid|ROF}\n"
                         << std::endl;
            } else {
               std::optional<PipelineExecutor::ExecutionMode> res = parse_mode(split[1]);
               if (res) {
                  std::cout << "Setting default mode to " << split[1] << std::endl;
                  default_mode = *res;
               } else {
                  std::cout << "Unrecognized execution mode - we only support {Compiled|Interpreted|Hybrid|ROF}\n"
                            << std::endl;
                  continue;
               }
            }
         } else if (split[0] == "run") {
            auto mode = default_mode;
            if (loaded_name.empty()) {
               std::cout << "You need to load data first through `load sf<X>`\n"
                         << std::endl;
            } else if (split.size() < 2) {
               std::cout << "invoke 'run' as 'run q<N> [mode {Compiled|Interpreted|Hybrid}]'\n"
                         << std::endl;
            } else {
               if (split.size() > 2 && split[2] == "mode") {
                  std::optional<PipelineExecutor::ExecutionMode> res = parse_mode(split[3]);
                  if (!res) {
                     std::cout << "Unrecognized execution mode - we only support {Compiled|Interpreted|Hybrid|ROF}\n"
                               << std::endl;
                     continue;
                  }
                  mode = *res;
               }
               if (split[1] == "q1") {
                  auto q = tpch::q1(*loaded);
                  runQuery("q1", std::move(q), mode, thread_count);
               } else if (split[1] == "q3") {
                  auto q = tpch::q3(*loaded);
                  runQuery("q3", std::move(q), mode, thread_count);
               } else if (split[1] == "q4") {
                  auto q = tpch::q4(*loaded);
                  runQuery("q4", std::move(q), mode, thread_count);
               } else if (split[1] == "q5") {
                  auto q = tpch::q5(*loaded);
                  runQuery("q5", std::move(q), mode, thread_count);
               } else if (split[1] == "q6") {
                  auto q = tpch::q6(*loaded);
                  runQuery("q6", std::move(q), mode, thread_count);
               } else if (split[1] == "q13") {
                  auto q = tpch::q13(*loaded);
                  runQuery("q13", std::move(q), mode, thread_count);
               } else if (split[1] == "q14") {
                  auto q = tpch::q14(*loaded);
                  runQuery("q14", std::move(q), mode, thread_count);
               } else if (split[1] == "q18") {
                  auto q = tpch::q18(*loaded);
                  runQuery("q18", std::move(q), mode, thread_count);
               } else if (split[1] == "q19") {
                  auto q = tpch::q19(*loaded);
                  // Step 2 with the fragment pruning: the plan without the filter split is the alternative.
                  std::unique_ptr<Print> unsplit;
                  if (mode == PipelineExecutor::ExecutionMode::HybridROFSimd && hybridExcludeShortPipelines()) {
                     simdSplitConfig().filter_split = false;
                     unsplit = tpch::q19(*loaded);
                     simdSplitConfig().filter_split = true;
                  }
                  runQuery("q19", std::move(q), mode, thread_count, std::move(unsplit));
               } else if (split[1] == "q_bigjoin") {
                  auto q = tpch::q_bigjoin(*loaded);
                  runQuery("q_bigjoin", std::move(q), mode, thread_count);
               } else if (split[1] == "l_count") {
                  auto q = tpch::l_count(*loaded);
                  runQuery("l_count", std::move(q), mode, thread_count);
               } else if (split[1] == "l_point") {
                  auto q = tpch::l_point(*loaded);
                  runQuery("l_point", std::move(q), mode, thread_count);
               } else if (auto added = added_queries.find(split[1]); added != added_queries.end()) {
                  runQuery(split[1], added->second(*loaded), mode, thread_count);
               } else {
                  std::cout << "Unrecognized query - we only support {q1, q3, q4, q5, q6, q13, q14, q18, q19, l_count, l_point}\n";
               }
            }
         } else {
            std::cout << "Unknown command - type 'help' to see supported commands" << std::endl;
         }
      } catch (const std::exception& e) {
         std::cout << "Command failed with: " << e.what() << std::endl;
      }
      std::cout << std::endl;
   }

   return 0;
}
