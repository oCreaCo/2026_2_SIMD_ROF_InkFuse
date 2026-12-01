#include "algebra/Aggregation.h"
#include "algebra/ProbeCut.h"
#include "algebra/SimdSplit.h"
#include "algebra/suboperators/ColumnFilter.h"
#include "algebra/suboperators/sinks/CountingSink.h"
#include "common/Helpers.h"
#include "common/TPCH.h"
#include "exec/MachineProfile.h"
#include "exec/QueryExecutor.h"
#include "gtest/gtest.h"
#include "storage/TableStatistics.h"
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <unistd.h>

namespace inkfuse {

namespace {

// Parametrized over query-id and execution mode.
class TPCHQueriesTestT : public ::testing::TestWithParam<std::tuple<std::string, PipelineExecutor::ExecutionMode>> {
   public:
   static void SetUpTestCase() {
      // Only ingest data once and share it across tests.
      schema = new Schema(tpch::getTPCHSchema());
      helpers::loadDataInto(*schema, "test/tpch/testdata", true);
   }

   static void TearDownTestCase() {
      // Only ingest data once and share it across tests.
      delete schema;
      schema = nullptr;
   }

   static Schema* schema;
};

Schema* TPCHQueriesTestT::schema = nullptr;

using FunctionT = std::function<std::unique_ptr<Print>(const Schema&)>;
const std::unordered_map<std::string, FunctionT> generator_map{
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
   {"l_count", tpch::l_count},
   {"l_point", tpch::l_point},
};

std::unordered_map<std::string, size_t> expected_rows{
   {"q1", 4},
   // Despite LIMIT 10, only 8 rows quality on the tiny SF
   {"q3", 8},
   {"q4", 5},
   // One result for JAPAN
   {"q5", 1},
   {"q6", 1},
   // Term project: the row counts of the added queries are those of DuckDB on the test data
   // (reproduce/sql/q<N>.sql). An aggregate without group keys over no rows returns no row (q17, like q19).
   {"q10", 45},
   {"q11", 0},
   {"q12", 2},
   // Term project: 26 upstream, where the outer join lost the row of the customers without order (c_count = 0).
   {"q13", 27},
   {"q14", 1},
   {"q17", 0},
   {"q2", 0},
   {"q7", 0},
   {"q8", 2},
   // The test data (SF 0.001, 10 suppliers) repeats 60 keys of partsupp, so the profit of q9 depends on the copy
   // the primary key join finds. The groups do not.
   {"q9", 66},
   {"q15", 1},
   {"q16", 34},
   {"q20", 0},
   {"q21", 0},
   {"q22", 7},
   {"q18", 0},
   {"q19", 0},
   {"q_bigjoin", 1},
   {"l_count", 1},
   {"l_point", 6},
};

TEST_P(TPCHQueriesTestT, run) {
   std::string test_name = std::get<0>(GetParam());
   const FunctionT& query_generator = generator_map.at(test_name);
   auto root = query_generator(*schema);
   auto& printer = root->printer;
   auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(std::move(root));
   std::stringstream stream;
   printer->setOstream(stream);
   // Run the query on 8 threads by default.
   QueryExecutor::runQuery(control_block, std::get<1>(GetParam()), test_name, 8);
   std::cout << "Result set \n"
             << stream.str() << "\n\n";
   EXPECT_EQ(printer->num_rows, expected_rows.at(test_name));
}

INSTANTIATE_TEST_CASE_P(
   tpch_queries,
   TPCHQueriesTestT,
   ::testing::Combine(
      ::testing::Values("q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15", "q16", "q17", "q18", "q19", "q20", "q21", "q22", "l_count", "q_bigjoin", "l_point"),
      ::testing::Values(
         PipelineExecutor::ExecutionMode::Fused,
         PipelineExecutor::ExecutionMode::Interpreted,
         PipelineExecutor::ExecutionMode::ROF,
         PipelineExecutor::ExecutionMode::Hybrid,
         PipelineExecutor::ExecutionMode::HybridROF,
         PipelineExecutor::ExecutionMode::ROFSimd,
         PipelineExecutor::ExecutionMode::HybridROFSimd)),
   [](const ::testing::TestParamInfo<std::tuple<std::string, PipelineExecutor::ExecutionMode>>& info) -> std::string {
      return std::get<0>(info.param) + "_mode_" + std::to_string(static_cast<uint8_t>(std::get<1>(info.param)));
   });

// Term project, Step 1: the probe cut rule (algebra/ProbeCut.h). Every hash table of the test data fits into the
// cache, so the tests above run the modes of the term project without a cut at a probe. Here the cache size is set:
// with 0 every probe stays cut (the plan of the ROF backend), with the maximum none does.
class TPCHProbeCutTestT : public ::testing::TestWithParam<std::tuple<std::string, PipelineExecutor::ExecutionMode, bool>> {
   public:
   static void SetUpTestCase() { TPCHQueriesTestT::SetUpTestCase(); }
   static void TearDownTestCase() { TPCHQueriesTestT::TearDownTestCase(); }
};

// The probes of a plan that are cut: the first suboperator of every ROF interval.
std::vector<const Suboperator*> cutProbes(const PipelineDAG& dag) {
   std::vector<const Suboperator*> res;
   for (const auto& pipe : dag.getPipelines()) {
      for (const auto& subop : pipe->getSubops()) {
         if (subop->getOptimizationProperties().rof_strategy == Suboperator::OptimizationProperties::ROFStrategy::BeginVectorized) {
            res.push_back(subop.get());
         }
      }
   }
   return res;
}

TEST_P(TPCHProbeCutTestT, run) {
   const std::string test_name = std::get<0>(GetParam());
   const auto mode = std::get<1>(GetParam());
   const bool cut = std::get<2>(GetParam());
   auto root = generator_map.at(test_name)(*TPCHQueriesTestT::schema);
   auto& printer = root->printer;
   auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(std::move(root));
   std::stringstream stream;
   printer->setOstream(stream);
   const size_t probes = cutProbes(control_block->dag).size();
   EXPECT_GT(probes, 0);
   const size_t cache_bytes = probeCutCacheBytes();
   probeCutCacheBytes() = cut ? 0 : std::numeric_limits<size_t>::max();
   // A name of its own keeps the generated /tmp/<name>.so apart from the other tests'.
   QueryExecutor::runQuery(control_block, mode, test_name + (cut ? "_pcut_" : "_pfused_") + std::to_string(static_cast<int>(mode)), 8);
   probeCutCacheBytes() = cache_bytes;
   EXPECT_EQ(cutProbes(control_block->dag).size(), cut ? probes : 0);
   EXPECT_EQ(printer->num_rows, expected_rows.at(test_name));
}

INSTANTIATE_TEST_CASE_P(
   tpch_probe_cut,
   TPCHProbeCutTestT,
   ::testing::Combine(
      ::testing::Values("q3", "q4", "q5", "q14", "q18", "q19", "q_bigjoin"),
      ::testing::Values(
         PipelineExecutor::ExecutionMode::HybridROF,
         PipelineExecutor::ExecutionMode::ROFSimd,
         PipelineExecutor::ExecutionMode::HybridROFSimd),
      ::testing::Bool()),
   [](const ::testing::TestParamInfo<std::tuple<std::string, PipelineExecutor::ExecutionMode, bool>>& info) -> std::string {
      return std::get<0>(info.param) + "_mode_" + std::to_string(static_cast<uint8_t>(std::get<1>(info.param))) + (std::get<2>(info.param) ? "_cut" : "_fused");
   });

// The rule keeps the cut of exactly the probes whose estimated hash table is larger than the cache. The ROF backend
// does not apply the rule.
TEST(ProbeCutRuleTest, by_table_size) {
   Schema schema = tpch::getTPCHSchema();
   helpers::loadDataInto(schema, "test/tpch/testdata", true);
   PipelineExecutor::QueryControlBlock control_block(generator_map.at("q5")(schema));
   const PlanEstimates estimates = estimatePlan(*control_block.root);
   const std::vector<const Suboperator*> probes = cutProbes(control_block.dag);
   ASSERT_EQ(probes.size(), 5);
   // The smallest hash table as the cache: its probe is fused, the probes of the larger tables stay cut.
   double smallest = std::numeric_limits<double>::max();
   for (const Suboperator* probe : probes) {
      ASSERT_GT(estimates.at(probe->getSourceOp()).table_bytes, 0);
      smallest = std::min(smallest, estimates.at(probe->getSourceOp()).table_bytes);
   }
   const size_t cache_bytes = probeCutCacheBytes();
   // Without an estimate, and with a cache of unknown size, every probe stays cut.
   EXPECT_EQ(applyProbeCutRule(control_block.dag, PlanEstimates{}), 0);
   probeCutCacheBytes() = 0;
   EXPECT_EQ(applyProbeCutRule(control_block.dag, estimates), 0);
   EXPECT_EQ(cutProbes(control_block.dag).size(), 5);
   probeCutCacheBytes() = static_cast<size_t>(smallest);
   const size_t fused = applyProbeCutRule(control_block.dag, estimates);
   probeCutCacheBytes() = cache_bytes;
   EXPECT_GT(fused, 0);
   EXPECT_LT(fused, 5);
   const std::vector<const Suboperator*> kept = cutProbes(control_block.dag);
   EXPECT_EQ(kept.size(), 5 - fused);
   for (const Suboperator* probe : probes) {
      const bool is_kept = std::find(kept.begin(), kept.end(), probe) != kept.end();
      EXPECT_EQ(is_kept, estimates.at(probe->getSourceOp()).table_bytes > smallest);
   }
   // No ROF interval is left half marked.
   for (const auto& pipe : control_block.dag.getPipelines()) {
      size_t begins = 0;
      size_t ends = 0;
      for (const auto& subop : pipe->getSubops()) {
         begins += subop->getOptimizationProperties().rof_strategy == Suboperator::OptimizationProperties::ROFStrategy::BeginVectorized;
         ends += subop->getOptimizationProperties().rof_strategy == Suboperator::OptimizationProperties::ROFStrategy::EndVectorized;
      }
      EXPECT_EQ(begins, ends);
   }
}

// Term project, compile core limit: Hybrid modes with one reserved CPU per JIT fragment of the query (at most
// 7 of the 8 workers' CPUs). On the tiny test data most pipelines end before their code is ready, which exercises
// the wake-up of the waiting workers.
class TPCHCompileCoreLimitTestT : public TPCHQueriesTestT {};

TEST_P(TPCHCompileCoreLimitTestT, run) {
   std::string test_name = std::get<0>(GetParam());
   auto root = generator_map.at(test_name)(*schema);
   auto& printer = root->printer;
   auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(std::move(root));
   std::stringstream stream;
   printer->setOstream(stream);
   hybridCompileByQueryFragments() = true;
   // A name of its own keeps the generated /tmp/<name>.so apart from the other tests'.
   QueryExecutor::runQuery(control_block, std::get<1>(GetParam()), test_name + "_ccq_" + std::to_string(static_cast<int>(std::get<1>(GetParam()))), 8);
   hybridCompileByQueryFragments() = false;
   EXPECT_EQ(printer->num_rows, expected_rows.at(test_name));
}

INSTANTIATE_TEST_CASE_P(
   tpch_compile_core_limit,
   TPCHCompileCoreLimitTestT,
   ::testing::Combine(
      ::testing::Values("q1", "q3", "q4", "q5", "q6", "q14", "q18", "q19", "l_count", "q_bigjoin", "l_point"),
      ::testing::Values(
         PipelineExecutor::ExecutionMode::Hybrid,
         PipelineExecutor::ExecutionMode::HybridROF,
         PipelineExecutor::ExecutionMode::HybridROFSimd)),
   [](const ::testing::TestParamInfo<std::tuple<std::string, PipelineExecutor::ExecutionMode>>& info) -> std::string {
      return std::get<0>(info.param) + "_mode_" + std::to_string(static_cast<uint8_t>(std::get<1>(info.param)));
   });

// Term project, fragment pruning with the compile core limit. The compilation time of the machine profile is the
// parameter: with 1 us the code of every pipeline is ready at once, with 10 s no code is ready before the test data
// is processed, so every pipeline with an estimate is pruned. The estimates come from the table statistics of the
// test data.
class TPCHFragmentPruningTestT : public ::testing::TestWithParam<std::tuple<std::string, PipelineExecutor::ExecutionMode, size_t>> {
   public:
   static void SetUpTestCase() {
      TPCHQueriesTestT::SetUpTestCase();
      collectStatistics(*TPCHQueriesTestT::schema);
   }
   static void TearDownTestCase() { TPCHQueriesTestT::TearDownTestCase(); }
};

TEST_P(TPCHFragmentPruningTestT, run) {
   std::string test_name = std::get<0>(GetParam());
   auto root = generator_map.at(test_name)(*TPCHQueriesTestT::schema);
   auto& printer = root->printer;
   auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(std::move(root));
   std::stringstream stream;
   printer->setOstream(stream);
   hybridCompileByQueryFragments() = true;
   hybridExcludeShortPipelines() = true;
   const MachineProfile saved_profile = machineProfile();
   machineProfile().compile_base_seconds = 1e-6 * static_cast<double>(std::get<2>(GetParam()));
   // Made-up primitive costs: 100 ns per call, 2 ns per row for every suboperator, compiled code 4 times faster.
   machineProfile().nanos_per_call = 100;
   machineProfile().nanos_per_row = {{"any", 2.0}};
   machineProfile().compiled_nanos_per_row = {{"any", 0.5}};
   const auto stats = QueryExecutor::runQuery(control_block, std::get<1>(GetParam()), test_name + "_ccx_" + std::to_string(static_cast<int>(std::get<1>(GetParam()))) + "_" + std::to_string(std::get<2>(GetParam())), 8);
   machineProfile() = saved_profile;
   hybridExcludeShortPipelines() = false;
   hybridCompileByQueryFragments() = false;
   EXPECT_EQ(printer->num_rows, expected_rows.at(test_name));
   if (std::get<2>(GetParam()) >= 10'000'000) {
      // Only pipelines with an estimate are pruned, and every one that ends before its code is ready is.
      // Without an estimate (a source that is neither a table nor an aggregation) a pipeline stays compiled.
      for (const auto& p : stats.pipelines) {
         if (p.compile_excluded != 0) {
            EXPECT_GE(p.est_wall_microseconds, 0) << "pipeline " << p.pipeline_idx;
         }
         if (p.est_wall_microseconds >= 0 && p.est_wall_microseconds < 1e7) {
            EXPECT_NE(p.compile_excluded, 0) << "pipeline " << p.pipeline_idx;
         }
      }
   }
}

INSTANTIATE_TEST_CASE_P(
   tpch_fragment_pruning,
   TPCHFragmentPruningTestT,
   ::testing::Combine(
      ::testing::Values("q1", "q3", "q4", "q5", "q6", "q14", "q18", "q19", "l_count", "q_bigjoin", "l_point"),
      ::testing::Values(
         PipelineExecutor::ExecutionMode::Hybrid,
         PipelineExecutor::ExecutionMode::HybridROF,
         PipelineExecutor::ExecutionMode::HybridROFSimd),
      ::testing::Values(size_t{1}, size_t{10'000'000})),
   [](const ::testing::TestParamInfo<std::tuple<std::string, PipelineExecutor::ExecutionMode, size_t>>& info) -> std::string {
      return std::get<0>(info.param) + "_mode_" + std::to_string(static_cast<uint8_t>(std::get<1>(info.param))) + "_bound_" + std::to_string(std::get<2>(info.param));
   });

// Term project, fragment pruning: a pipeline that reads an aggregation the statistics cannot estimate. In Q13 the
// group key of the first aggregation comes out of an outer join and the key of the second is a count. Their groups
// are estimated by the upper bound, the rows that reach the aggregation (1500 orders in the test data), not by the
// 2^32 values a 4 byte key can take: with 2 ns per row and suboperator such a pipeline takes far less than 1 s.
TEST(TPCHUnknownGroupsTest, q13) {
   auto schema = tpch::getTPCHSchema();
   helpers::loadDataInto(schema, "test/tpch/testdata", true);
   collectStatistics(schema);
   auto root = tpch::q13(schema);
   auto& printer = root->printer;
   auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(std::move(root));
   std::stringstream stream;
   printer->setOstream(stream);
   hybridCompileByQueryFragments() = true;
   hybridExcludeShortPipelines() = true;
   const MachineProfile saved_profile = machineProfile();
   machineProfile().compile_base_seconds = 10;
   machineProfile().nanos_per_call = 100;
   machineProfile().nanos_per_row = {{"any", 2.0}};
   machineProfile().compiled_nanos_per_row = {{"any", 0.5}};
   const auto stats = QueryExecutor::runQuery(control_block, PipelineExecutor::ExecutionMode::HybridROFSimd, "q13_ccu");
   machineProfile() = saved_profile;
   hybridExcludeShortPipelines() = false;
   hybridCompileByQueryFragments() = false;
   size_t aggregation_sources = 0;
   for (const auto& p : stats.pipelines) {
      const auto& source = *control_block->dag.getPipelines()[p.pipeline_idx]->getSubops()[0];
      if (dynamic_cast<const Aggregation*>(source.getSourceOp())) {
         aggregation_sources++;
         EXPECT_GE(p.est_wall_microseconds, 0) << "pipeline " << p.pipeline_idx;
         EXPECT_LT(p.est_wall_microseconds, 1e6) << "pipeline " << p.pipeline_idx;
         EXPECT_NE(p.compile_excluded, 0) << "pipeline " << p.pipeline_idx;
      }
   }
   EXPECT_EQ(aggregation_sources, 2);
}

// Term project, fragment pruning: a runtime task between two pipelines (hash table build, aggregation merge) lets
// the compilations go on. With made-up task times of at least 100 s and a compilation time of 10 s, the code of
// every pipeline behind the first task is ready when the pipeline starts: it is compiled if its code is faster.
// The pipelines up to that task end before any code is ready and stay pruned.
class TPCHPruningBehindTaskTestT : public ::testing::TestWithParam<std::string> {
   public:
   static void SetUpTestCase() {
      TPCHQueriesTestT::SetUpTestCase();
      collectStatistics(*TPCHQueriesTestT::schema);
   }
   static void TearDownTestCase() { TPCHQueriesTestT::TearDownTestCase(); }
};

TEST_P(TPCHPruningBehindTaskTestT, run) {
   const std::string test_name = GetParam();
   auto root = generator_map.at(test_name)(*TPCHQueriesTestT::schema);
   auto& printer = root->printer;
   auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(std::move(root));
   std::stringstream stream;
   printer->setOstream(stream);
   hybridCompileByQueryFragments() = true;
   hybridExcludeShortPipelines() = true;
   const MachineProfile saved_profile = machineProfile();
   machineProfile().compile_base_seconds = 10;
   machineProfile().nanos_per_call = 100;
   machineProfile().nanos_per_row = {{"any", 2.0}};
   machineProfile().compiled_nanos_per_row = {{"any", 0.5}};
   machineProfile().task_seconds = {{"build", {{1.0, 100.0}}}, {"merge", {{1.0, 100.0}}}};
   const auto stats = QueryExecutor::runQuery(control_block, PipelineExecutor::ExecutionMode::HybridROFSimd, test_name + "_cct");
   machineProfile() = saved_profile;
   hybridExcludeShortPipelines() = false;
   hybridCompileByQueryFragments() = false;
   EXPECT_EQ(printer->num_rows, expected_rows.at(test_name));
   const auto& tasks = control_block->dag.getRuntimeTasks();
   ASSERT_FALSE(tasks.empty());
   size_t compiled = 0;
   for (const auto& p : stats.pipelines) {
      if (p.est_wall_microseconds < 0) {
         continue;
      }
      if (p.pipeline_idx <= tasks.front().after_pipe) {
         EXPECT_NE(p.compile_excluded, 0) << "pipeline " << p.pipeline_idx;
      } else if (p.est_compiled_wall_microseconds < p.est_wall_microseconds) {
         EXPECT_EQ(p.compile_excluded, 0) << "pipeline " << p.pipeline_idx;
         compiled++;
      }
   }
   EXPECT_GT(compiled, 0);
}

INSTANTIATE_TEST_CASE_P(
   tpch_pruning_behind_task,
   TPCHPruningBehindTaskTestT,
   ::testing::Values("q3", "q4", "q5", "q14", "q19"));

// Term project (general cost model): QueryExecutor::estimateEnd is the end of the query the fragment pruning
// expects, for both plans of Q19 (with and without the filter split of Step 2).
// - With a compilation of 1 us the code is ready at once and 4 times faster: the end with the pipelines the pruning
//   compiles is earlier than the end in the interpreter (`compile` false).
// - With a compilation of 10 s every pipeline with an estimate is pruned and the test profile has no task times:
//   both ends are the sum of the estimated interpreted times of the pipelines the query then runs with.
class TPCHEstimateEndTest : public ::testing::Test {
   public:
   static void SetUpTestCase() {
      TPCHQueriesTestT::SetUpTestCase();
      collectStatistics(*TPCHQueriesTestT::schema);
   }
   static void TearDownTestCase() { TPCHQueriesTestT::TearDownTestCase(); }
};

TEST_F(TPCHEstimateEndTest, q19_plans) {
   hybridCompileByQueryFragments() = true;
   hybridExcludeShortPipelines() = true;
   const MachineProfile saved_profile = machineProfile();
   machineProfile().compile_base_seconds = 10;
   machineProfile().nanos_per_call = 100;
   machineProfile().nanos_per_row = {{"any", 2.0}};
   machineProfile().compiled_nanos_per_row = {{"any", 0.5}};
   const auto mode = PipelineExecutor::ExecutionMode::HybridROFSimd;
   std::vector<double> ends;
   for (const bool split : {false, true}) {
      simdSplitConfig().filter_split = split;
      auto root = generator_map.at("q19")(*TPCHQueriesTestT::schema);
      simdSplitConfig().filter_split = false;
      auto& printer = root->printer;
      auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(std::move(root));
      std::stringstream stream;
      printer->setOstream(stream);
      machineProfile().compile_base_seconds = 1e-6;
      EXPECT_LT(QueryExecutor::estimateEnd(*control_block, mode, 1), QueryExecutor::estimateEnd(*control_block, mode, 1, false));
      machineProfile().compile_base_seconds = 10;
      ends.push_back(QueryExecutor::estimateEnd(*control_block, mode, 1));
      EXPECT_DOUBLE_EQ(QueryExecutor::estimateEnd(*control_block, mode, 1, false), ends.back());
      const auto stats = QueryExecutor::runQuery(control_block, mode, std::string("q19_end_") + (split ? "split" : "unsplit"));
      EXPECT_EQ(printer->num_rows, expected_rows.at("q19"));
      double sum = 0;
      for (const auto& p : stats.pipelines) {
         if (p.est_wall_microseconds >= 0) {
            EXPECT_NE(p.compile_excluded, 0) << "pipeline " << p.pipeline_idx;
            sum += p.est_wall_microseconds;
         } else {
            sum += 1e6 * machineProfile().pipeline_overhead_seconds;
         }
      }
      EXPECT_GT(ends.back(), 0);
      EXPECT_NEAR(1e6 * ends.back(), sum, 1.0) << (split ? "split" : "unsplit");
   }
   // The two plans cost differently.
   EXPECT_NE(ends[0], ends[1]);
   machineProfile() = saved_profile;
   hybridExcludeShortPipelines() = false;
   hybridCompileByQueryFragments() = false;
}

// The runtime task curve of the machine profile: between two points linear in the logarithms of size and time,
// below the smallest table its time, above the largest proportional to the size. It is saved and loaded.
TEST(MachineProfileTest, task_seconds) {
   MachineProfile profile;
   profile.nanos_per_row = {{"any", 1.0}};
   profile.task_seconds["build"] = {{1e3, 1e-3}, {1e5, 1e-1}};
   const std::string path = "/tmp/inkfuse_test_profile_" + std::to_string(getpid()) + ".txt";
   profile.save(path);
   const MachineProfile loaded = MachineProfile::load(path);
   std::filesystem::remove(path);
   EXPECT_DOUBLE_EQ(loaded.taskSeconds("build", 10), 1e-3);
   EXPECT_NEAR(loaded.taskSeconds("build", 1e4), 1e-2, 1e-9);
   EXPECT_NEAR(loaded.taskSeconds("build", 4e5), 4e-1, 1e-9);
   EXPECT_EQ(loaded.taskSeconds("build", 0), 0);
   EXPECT_EQ(loaded.taskSeconds("merge", 1e4), 0);
}

// The first filter of a pipeline, nullptr if it has none.
const Suboperator* firstFilter(const Pipeline& pipe) {
   for (const auto& subop : pipe.getSubops()) {
      if (dynamic_cast<const ColumnFilterScope*>(subop.get())) {
         return subop.get();
      }
   }
   return nullptr;
}

// An estimate of a filter with the given pass rate and branches {reach, pass rate} on i.i.d. rows.
OpEstimate filterEstimate(double pass_rate, const std::vector<std::pair<double, double>>& branches) {
   OpEstimate est;
   est.rows_in = 1;
   est.rows_out = pass_rate;
   est.known = true;
   for (const auto& [reach, pass] : branches) {
      est.branches.push_back({reach, pass, 2 * pass * (1 - pass)});
   }
   return est;
}

// Term project, Step 2: ROFSimd / HybridROFSimd with the table statistics of the test data (the cost model cuts
// q6 p0 and q4 p1 behind the filter, the aggregation of q1 p0 is lowered to SIMD) and the Q19 plan with the filter
// split.
class TPCHStep2TestT : public ::testing::TestWithParam<std::tuple<std::string, PipelineExecutor::ExecutionMode>> {
   public:
   static void SetUpTestCase() {
      schema = new Schema(tpch::getTPCHSchema());
      helpers::loadDataInto(*schema, "test/tpch/testdata", true);
      collectStatistics(*schema);
   }

   static void TearDownTestCase() {
      delete schema;
      schema = nullptr;
   }

   static Schema* schema;
};

Schema* TPCHStep2TestT::schema = nullptr;

TEST_P(TPCHStep2TestT, run) {
   std::string test_name = std::get<0>(GetParam());
   simdSplitConfig() = SimdSplitConfig{};
   simdSplitConfig().filter_split = true;
   auto root = generator_map.at(test_name)(*schema);
   auto& printer = root->printer;
   auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(std::move(root));
   std::stringstream stream;
   printer->setOstream(stream);
   // The number keeps the generated /tmp/<name>.so apart from the other tests' (Hybrid compile threads may still be
   // running).
   const std::string name = test_name + "_" + std::to_string(static_cast<int>(std::get<1>(GetParam())));
   QueryExecutor::runQuery(control_block, std::get<1>(GetParam()), name, 8);
   simdSplitConfig() = SimdSplitConfig{};
   EXPECT_EQ(printer->num_rows, expected_rows.at(test_name));
   if (test_name == "q1" && std::get<1>(GetParam()) == PipelineExecutor::ExecutionMode::ROFSimd) {
      // The aggregation of q1 p0 is lowered: the generated C of its JIT fragment holds the group masks.
      size_t found = 0;
      for (const auto& entry : std::filesystem::directory_iterator("/tmp")) {
         const std::string file = entry.path().filename().string();
         if (file.rfind(name + "_pipe_0_", 0) == 0 && entry.path().extension() == ".c") {
            std::ifstream in(entry.path());
            const std::string code((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXPECT_NE(code.find("simd_agg_m0 = _mm512_mask_cmpeq_epi64_mask"), std::string::npos) << file;
            EXPECT_EQ(code.find("SIMD aggregation not applied"), std::string::npos) << file;
            found++;
         }
      }
      EXPECT_EQ(found, 1);
   }
}

INSTANTIATE_TEST_CASE_P(
   tpch_step2,
   TPCHStep2TestT,
   ::testing::Combine(
      ::testing::Values("q1", "q3", "q4", "q5", "q6", "q14", "q18", "q19", "l_count", "q_bigjoin", "l_point"),
      ::testing::Values(PipelineExecutor::ExecutionMode::ROFSimd, PipelineExecutor::ExecutionMode::HybridROFSimd)),
   [](const ::testing::TestParamInfo<std::tuple<std::string, PipelineExecutor::ExecutionMode>>& info) -> std::string {
      return std::get<0>(info.param) + "_mode_" + std::to_string(static_cast<uint8_t>(std::get<1>(info.param)));
   });

// The cut choices of the cost model with the exact filter statistics of SF10 (results/phase7/stats, i.i.d. rows).
// Only Q6 p0 and Q4 p1 are cut (behind the filter); every other candidate stays fused. Also checks the code features
// the pass computes, and that asking what the JIT gets (the fragment pruning does, before the pipeline is set up)
// leaves the decision as it is.
TEST(SimdSplitChoiceTest, choices) {
   // (query, pipeline) -> pass rate of its first filter, branches {reach, pass rate} of the fused loop.
   const std::map<std::pair<std::string, size_t>, std::pair<double, std::vector<std::pair<double, double>>>> sf10{
      {{"q1", 0}, {0.985939, {{1.0, 0.985939}}}},
      {{"q3", 1}, {0.485963, {{1.0, 0.485963}}}},
      {{"q3", 2}, {0.539029, {{1.0, 0.539029}}}},
      {{"q4", 0}, {0.038245, {{1.0, 0.038245}}}},
      {{"q4", 1}, {0.632303, {{1.0, 0.632303}}}},
      {{"q5", 4}, {0.151728, {{1.0, 0.151728}}}},
      {{"q6", 0}, {0.018992, {{1.0, 0.151688}, {0.151688, 0.545385}, {0.082728, 0.499744}, {0.041343, 0.459380}}}},
      {{"q14", 1}, {0.012490, {{1.0, 0.012490}}}},
   };
   const Schema schema = tpch::getTPCHSchema();
   const std::map<std::pair<std::string, size_t>, size_t> expected_cuts{{{"q6", 0}, 17}, {{"q4", 1}, 7}};
   std::map<std::pair<std::string, size_t>, SimdCutChoice> choices;
   for (const auto& [query, generator] : generator_map) {
      auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(generator(schema));
      const auto& pipes = control_block->dag.getPipelines();
      for (size_t p = 0; p < pipes.size(); ++p) {
         PlanEstimates estimates;
         if (const auto stats = sf10.find({query, p}); stats != sf10.end()) {
            estimates[firstFilter(*pipes[p])->getSourceOp()] = filterEstimate(stats->second.first, stats->second.second);
         }
         const JitWork before = PipelineExecutor::jitWork(*pipes[p], PipelineExecutor::ExecutionMode::ROFSimd, &estimates);
         SimdCutChoice choice;
         const auto cut = markSimdSplit(*pipes[p], &estimates, &choice);
         const auto expected = expected_cuts.find({query, p});
         if (expected == expected_cuts.end()) {
            EXPECT_FALSE(cut.has_value()) << query << " pipeline " << p;
         } else {
            EXPECT_EQ(cut, std::optional<size_t>{expected->second}) << query << " pipeline " << p;
            EXPECT_EQ(before.simd_subops, expected->second) << query << " pipeline " << p;
         }
         // A second call finds the same cut, and the JIT gets what was counted before the cut was marked.
         EXPECT_EQ(markSimdSplit(*pipes[p], &estimates), cut) << query << " pipeline " << p;
         const JitWork after = PipelineExecutor::jitWork(*pipes[p], PipelineExecutor::ExecutionMode::ROFSimd, &estimates);
         EXPECT_EQ(before.fragments, after.fragments) << query << " pipeline " << p;
         EXPECT_EQ(before.simd_subops, after.simd_subops) << query << " pipeline " << p;
         choices[{query, p}] = choice;
      }
   }
   auto at = [&](const std::string& query, size_t p) { return choices.at({query, p}); };
   // Boundary bytes per passing row as in the plan dumps (results/phase6/plans).
   EXPECT_EQ(at("q6", 0).bytes, 16);
   EXPECT_EQ(at("q1", 0).bytes, 34);
   EXPECT_EQ(at("q4", 1).bytes, 4);
   // No legal cut where the filter is followed by materialize_tuple (the build side of q4).
   EXPECT_FALSE(at("q4", 0).cut.has_value());
   // The key packing consumers that hide mispredicts.
   EXPECT_TRUE(at("q3", 2).multi_pack);
   EXPECT_TRUE(at("q14", 1).multi_pack);
   EXPECT_FALSE(at("q4", 1).multi_pack);
   EXPECT_FALSE(at("q6", 0).multi_pack);
   // No estimate, no cut (l_point has a candidate filter but no estimate here).
   EXPECT_FALSE(at("l_point", 0).has_stats);
   EXPECT_FALSE(at("l_point", 0).chosen.has_value());
}

// A branch whose outcome rarely changes from one row to the next is predictable whatever its pass rate (sorted or
// clustered rows): the same filter that is cut on i.i.d. rows stays fused.
TEST(SimdSplitChoiceTest, clustered_rows) {
   const Schema schema = tpch::getTPCHSchema();
   auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(generator_map.at("q4")(schema));
   Pipeline& pipe = *control_block->dag.getPipelines()[1];
   PlanEstimates estimates;
   OpEstimate& est = estimates[firstFilter(pipe)->getSourceOp()];
   est = filterEstimate(0.632303, {{1.0, 0.632303}});
   est.branches[0].transitions = 0.001;
   est.transitions = 0.001;
   SimdCutChoice choice;
   EXPECT_FALSE(markSimdSplit(pipe, &estimates, &choice).has_value());
   EXPECT_TRUE(choice.has_stats);
}

// The plan estimator on statistics whose sample holds every row of the test data: the estimates are exact.
TEST(PlanEstimatorTest, full_sample) {
   Schema schema = tpch::getTPCHSchema();
   helpers::loadDataInto(schema, "test/tpch/testdata", true);
   collectStatistics(schema, 1024, 32);
   // The groups of the query's aggregation are the rows of its result (Q3 has no more than its LIMIT).
   for (const std::string query : {"q1", "q3", "q4", "q5"}) {
      PipelineExecutor::QueryControlBlock control_block(generator_map.at(query)(schema));
      const PlanEstimates estimates = estimatePlan(*control_block.root);
      size_t aggregations = 0;
      for (const auto& [op, est] : estimates) {
         if (dynamic_cast<const Aggregation*>(op)) {
            EXPECT_TRUE(est.known) << query;
            EXPECT_DOUBLE_EQ(est.rows_out, static_cast<double>(expected_rows.at(query))) << query;
            aggregations++;
         }
      }
      EXPECT_EQ(aggregations, 1) << query;
   }
   // Q6: the filter on l_shipdate (range), l_discount (range) and l_quantity is four branches of the fused loop
   // (the two bounds of a float column stay two branches), each reached by the rows that pass the ones before.
   PipelineExecutor::QueryControlBlock q6(generator_map.at("q6")(schema));
   const PlanEstimates estimates = estimatePlan(*q6.root);
   const OpEstimate& filter = estimates.at(firstFilter(*q6.dag.getPipelines()[0])->getSourceOp());
   ASSERT_EQ(filter.branches.size(), 4);
   EXPECT_DOUBLE_EQ(filter.branches[0].reach, 1.0);
   for (size_t k = 1; k < 4; ++k) {
      EXPECT_NEAR(filter.branches[k].reach, filter.branches[k - 1].reach * filter.branches[k - 1].pass, 1e-12);
   }
   EXPECT_NEAR(filter.passRate(), filter.branches[3].reach * filter.branches[3].pass, 1e-12);
   EXPECT_GT(filter.passRate(), 0);
}
}

}
