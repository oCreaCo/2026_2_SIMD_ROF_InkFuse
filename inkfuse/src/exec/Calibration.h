#ifndef INKFUSE_CALIBRATION_H
#define INKFUSE_CALIBRATION_H

#include "algebra/Print.h"
#include "storage/Relation.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace inkfuse {

/// Term project (general cost model): the calibration workload of the machine profile. Generated tables and plans
/// that run the interpreter's primitives one at a time; nothing of it depends on the queries the profile is used
/// for (exec/MachineProfile.h).
///
/// Tables:
/// - `fact`: i0..i3 (int), f0..f3 (double) and d0..d3 (date) uniform in [1, calibration_domain], c0 / c1 (char, 2
///   values each), s0 (8 strings of 3 to 24 characters), g<b> (int, uniform in [0, 2^b[: group keys) and k<b>
///   (int, uniform over the keys of dim<b>: foreign key to it).
/// - `dim<b>`: 3/4 * 2^b rows (calibrationDimRows) with key (int, unique, shuffled), pay (double) and tag (int).
struct CalibrationPlan {
   std::string name;
   std::function<std::unique_ptr<Print>(const Schema&)> build;
};

/// Values of the numeric columns of `fact` are uniform in [1, calibration_domain].
constexpr int calibration_domain = 1000;
/// log2 of the group counts and of the dimension table sizes: hash tables from the first level cache to memory.
constexpr size_t calibration_group_bits[] = {2, 8, 12, 16, 20};
constexpr size_t calibration_dim_bits[] = {10, 13, 16, 19, 22, 24};
/// Rows of dim<bits>. A join's hash table has the next power of two of twice its rows as slots (Join.cpp
/// allocHashTable), so it is between a quarter and a half full, and the length of a lookup's probe chain depends on
/// that. 3/4 * 2^bits rows fill 3/8 of 2^(bits + 1) slots: the middle.
constexpr uint64_t calibrationDimRows(size_t bits) { return 3ull << (bits - 2); }

/// The tables, with `rows` rows of `fact` (at least the largest dimension table: every row of it is probed).
Schema calibrationSchema(size_t rows);
/// The plans. An expression under test is evaluated twice on the same columns: its first instance reads them from
/// memory, like the first suboperator of a real pipeline that touches a column, its second one finds them in the
/// cache. The difference is the cost of the memory (MachineProfile::memory_nanos_per_byte).
/// - rcmp_<type>_<op>, ccmp_<type>_<op>: comparison with a constant / of two columns, then a filter.
/// - rarith_<type>_<op>, carith_<type>_<op>: arithmetic with a constant / of two columns, then a sum.
/// - logic_and, logic_or.
/// - filter_<percent>: a filter on i0 against the <percent> quantile that passes one column of every type.
/// - str_eq, str_in: string predicates.
/// - join_<b>, semi_<b>: join of fact with dim<b> (inner, left semi). Like the aggregations behind a filter that
///   passes every row: their suboperators find the rows in the cache, as behind the filter of a real pipeline.
///   joinmiss_<b>, semimiss_<b>: the same with a probe key no dimension row has.
/// - agg_<b>, agg_char, agg_date, agg_str: aggregation with 2^b groups / with a two-char, a date and a string key,
///   then an aggregation over the groups (reads every group). agg_char_<n>: the two-char key with n summed columns.
/// - chain_<n>: n additions in a row (a fragment of n suboperators).
std::vector<CalibrationPlan> calibrationPlans();

}

#endif //INKFUSE_CALIBRATION_H
