#ifndef INKFUSE_TABLESTATISTICS_H
#define INKFUSE_TABLESTATISTICS_H

#include "storage/Relation.h"
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace inkfuse {

/// Term project (general cost model): sampled rows of a relation with the values of all columns.
/// `references[k]` holds, for the k-th foreign key of the relation, the referenced row of every sample row, again
/// with its own references. The sample of a table therefore is a sample of its foreign key joins (a join synopsis):
/// a predicate over the columns of joined tables is evaluated on rows that really belong together, so the
/// correlation between the tables is kept.
struct RelationSample {
   const StoredRelation* rel = nullptr;
   /// Is there a row at this position? False where a foreign key has no referenced row.
   std::vector<char> valid;
   /// The values of one column as numbers: integers, dates, chars and floats as double. A string column is
   /// dictionary encoded: `numbers[k]` is the index of the string in `dictionary` (the distinct strings of the
   /// sample), so that a string predicate is evaluated once per distinct string.
   struct Column {
      std::vector<double> numbers;
      std::vector<std::string> dictionary;
   };
   /// One entry per column of `rel`, in column order.
   std::vector<Column> columns;
   /// One entry per foreign key of `rel`, in the order of StoredRelation::foreign_keys.
   std::vector<std::unique_ptr<RelationSample>> references;
};

/// Term project (general cost model): statistics of a stored relation. Collected once after loading, independent of
/// the queries.
struct TableStatistics {
   size_t rows = 0;
   /// Distinct values per column (HyperLogLog over all rows, standard error 1.6 %).
   std::vector<double> distinct;
   /// The sample is taken in runs of `run_length` consecutive rows, in table order. Two neighbours within a run are
   /// neighbours in the table: the sample also shows how often the outcome of a predicate changes from one row to
   /// the next, which a sample of single rows cannot (clustered or sorted data).
   size_t run_length = 0;
   RelationSample sample;
};

/// Collect the statistics of every relation of the schema: `sample_runs` runs of `run_length` rows per relation
/// (all rows of a smaller relation).
void collectStatistics(Schema& schema, size_t sample_runs = 128, size_t run_length = 32, uint64_t seed = 42);

}

#endif //INKFUSE_TABLESTATISTICS_H
