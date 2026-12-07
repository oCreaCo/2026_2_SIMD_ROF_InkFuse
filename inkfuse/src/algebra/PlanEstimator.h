#ifndef INKFUSE_PLANESTIMATOR_H
#define INKFUSE_PLANESTIMATOR_H

#include "algebra/RelAlgOp.h"
#include <unordered_map>
#include <vector>

namespace inkfuse {

/// Term project (general cost model): what the statistics say about one relational operator of a plan.
struct OpEstimate {
   /// Rows that reach the operator (a join: the rows of its probe side) and rows it produces
   /// (a filter: passing rows, a join: probe rows with a match, an aggregation: groups).
   double rows_in = 0;
   double rows_out = 0;
   /// False if the statistics cannot estimate the operator. `rows_out` is then the upper bound `rows_in`.
   bool known = false;
   /// A join, an aggregation: bytes of the hash table its lookups touch (a join: the table of its build side, an
   /// aggregation: the table of one worker), from the estimated rows in it: the next power of two of twice the rows
   /// as slots (Join.cpp allocHashTable), each with the row and one tag byte. An aggregation without keys: its one
   /// row of aggregate states. 0 for other operators.
   double table_bytes = 0;
   /// A join: share of its probe rows whose key is in the table of the build side. 1 if not estimated.
   double match = 1;
   /// A join: rows of its build side, the rows in its hash table.
   double build_rows = 0;
   /// An aggregation: share of the most frequent group among `chain_window` consecutive input rows (mean over the
   /// sample; 1 without keys). The updates of one group's state depend on each other through memory, so this
   /// share of the rows cannot overlap in the CPU. Sorted or clustered keys raise it, as few groups do.
   double dominant = 0;
   /// A filter: fraction of its input rows whose outcome (pass or not) differs from the previous row's, in table
   /// order. -1 if not measured: `transitionRate` then assumes independent rows.
   double transitions = -1;
   /// One branch of the fused loop of a filter.
   struct Branch {
      /// Fraction of the filter's input rows that reach the branch (all earlier branches passed).
      double reach = 0;
      /// Pass rate among the rows that reach it.
      double pass = 0;
      /// Fraction of the reaching rows whose outcome differs from the previous reaching row, in table order.
      /// 2 * pass * (1 - pass) on shuffled data, about 0 on data sorted by the predicate's column.
      double transitions = 0;
   };
   /// A filter whose predicate the sample evaluates: the branches of the fused loop, in code order.
   /// Model of the code clang-14 generates for the fused loop, taken from the loops of Q6 and Q14
   /// (results/phase7/notes.md): every conjunct of the predicate is one branch, and a lower and an upper bound on
   /// the same integer or date column next to each other are one range branch.
   std::vector<Branch> branches;

   double passRate() const { return rows_in > 0 ? rows_out / rows_in : 0.0; }
   double transitionRate() const { return transitions >= 0 ? transitions : 2 * passRate() * (1 - passRate()); }
};

using PlanEstimates = std::unordered_map<const RelAlgOp*, OpEstimate>;

/// OpEstimate::dominant: rows of one window. About what an out-of-order CPU holds of a loop that updates one
/// aggregate state per row.
constexpr size_t chain_window = 32;

/// Term project (general cost model): estimate every operator of a plan from the statistics of the scanned relations
/// (storage/TableStatistics.h). Nothing here depends on a particular query:
/// - Predicates are evaluated on the sample of the scanned relation.
/// - A join whose probe key is a foreign key to the driving relation of its build side is evaluated on the joined
///   sample: the build side's plan runs on the rows the sample rows reference, so a predicate on the build side and
///   one on the probe side keep their correlation. Other joins match build rows / distinct key values (containment).
/// - A semi join produces every build row once: distinct matched keys instead of matching probe rows.
/// - The groups of an aggregation are the distinct key values of the surviving sample rows, scaled to the
///   estimated input rows (Haas and Stokes' Duj1, as PostgreSQL's ANALYZE), bounded by the distinct values of the
///   key columns and by the key width.
/// Operators without statistics, and operators above an aggregation, keep their input rows (`known = false`).
PlanEstimates estimatePlan(const RelAlgOp& root);

}

#endif //INKFUSE_PLANESTIMATOR_H
