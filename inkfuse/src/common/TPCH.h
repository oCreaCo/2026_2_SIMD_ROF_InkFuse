#ifndef INKFUSE_TPCH_H
#define INKFUSE_TPCH_H

#include "storage/Relation.h"
#include "algebra/Pipeline.h"
#include "algebra/RelAlgOp.h"
#include "algebra/Print.h"

/// TPCH schemas and supported queries.
namespace inkfuse::tpch {

/// Get the full TPC-H schema containing all relations with all columns.
Schema getTPCHSchema();

/// We implement the physical plans for a subset of interesting TPC-H
/// queries that allows for representative benchmarking.
/// Physical plans are taken from Umbra: https://umbra-db.com/interface/

/// Low-Cardinality Aggregation (4 groups)
std::unique_ptr<Print> q1(const Schema& schema);
/// Join (small build, big probe) ~20x difference
std::unique_ptr<Print> q3(const Schema& schema);
/// Join (very small build, big probe) ~70x difference
std::unique_ptr<Print> q4(const Schema& schema);
/// Join (moderate build, big probe) up to ~100x difference
std::unique_ptr<Print> q5(const Schema& schema);
/// Selective filters
std::unique_ptr<Print> q6(const Schema& schema);
/// Outer join customer <-> order
std::unique_ptr<Print> q13(const Schema& schema);
/// Join (moderate build, moderate probe) ~2x difference
std::unique_ptr<Print> q14(const Schema& schema);
/// High cardinality aggregation.
std::unique_ptr<Print> q18(const Schema& schema);
/// Large computational graphs.
std::unique_ptr<Print> q19(const Schema& schema);

/// Term project: the TPC-H queries upstream does not have (TPCH22.cpp). Query text: reproduce/sql/q<N>.sql.
/// Returned items: revenue per customer, joined back to customer and nation.
std::unique_ptr<Print> q10(const Schema& schema);
/// Important stock: aggregate with a HAVING against a scalar subquery.
std::unique_ptr<Print> q11(const Schema& schema);
/// Shipping modes: selective lineitem filter, join with orders, CASE WHEN counts.
std::unique_ptr<Print> q12(const Schema& schema);
/// Small-quantity-order revenue: correlated subquery as aggregate and join back.
std::unique_ptr<Print> q17(const Schema& schema);
/// The queries below need the engine additions of the term project: LIKE, year and phone prefix expressions,
/// min / max aggregates, group by several keys with strings, anti join.
/// Minimum cost supplier: min per part, joined back (LIKE, min).
std::unique_ptr<Print> q2(const Schema& schema);
/// Volume shipping: six tables, group by two nation names and a year.
std::unique_ptr<Print> q7(const Schema& schema);
/// National market share: eight tables, CASE WHEN as a factor, ratio of two sums per year.
std::unique_ptr<Print> q8(const Schema& schema);
/// Product type profit: join on the composite key of partsupp, group by nation name and year (LIKE).
std::unique_ptr<Print> q9(const Schema& schema);
/// Top supplier: the view is aggregated twice, max over it (max).
std::unique_ptr<Print> q15(const Schema& schema);
/// Parts / supplier relationship: count(distinct) as two aggregations on three keys with strings (NOT LIKE).
std::unique_ptr<Print> q16(const Schema& schema);
/// Potential part promotion: nested IN and a correlated subquery as aggregations joined back (LIKE, max).
std::unique_ptr<Print> q20(const Schema& schema);
/// Suppliers who kept orders waiting: candidate orders first, EXISTS and NOT EXISTS as counts over their lineitems.
std::unique_ptr<Print> q21(const Schema& schema);
/// Global sales opportunity: scalar average, NOT EXISTS as anti join, group by phone prefix.
std::unique_ptr<Print> q22(const Schema& schema);

/// Some interesting custom queries. See /tpch for query text.
std::unique_ptr<Print> q_bigjoin(const Schema& schema);
std::unique_ptr<Print> l_count(const Schema& schema);
std::unique_ptr<Print> l_point(const Schema& schema);

}

#endif //INKFUSE_TPCH_H
