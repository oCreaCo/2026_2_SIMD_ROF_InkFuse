#include "algebra/Aggregation.h"
#include "algebra/suboperators/ColumnFilter.h"
#include "algebra/suboperators/sinks/CountingSink.h"
#include "common/Helpers.h"
#include "common/TPCH.h"
#include "exec/MachineProfile.h"
#include "exec/QueryExecutor.h"
#include "gtest/gtest.h"
#include "storage/TableStatistics.h"
#include <filesystem>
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
         PipelineExecutor::ExecutionMode::Hybrid)),
   [](const ::testing::TestParamInfo<std::tuple<std::string, PipelineExecutor::ExecutionMode>>& info) -> std::string {
      return std::get<0>(info.param) + "_mode_" + std::to_string(static_cast<uint8_t>(std::get<1>(info.param)));
   });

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
