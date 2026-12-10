#include "algebra/suboperators/sinks/CountingSink.h"
#include "common/Helpers.h"
#include "common/TPCH.h"
#include "exec/QueryExecutor.h"
#include "gtest/gtest.h"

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
}

}
