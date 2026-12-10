#include "algebra/Aggregation.h"
#include "algebra/ExpressionOp.h"
#include "algebra/Filter.h"
#include "algebra/Join.h"
#include "algebra/Print.h"
#include "algebra/TableScan.h"
#include "codegen/Value.h"
#include "common/Helpers.h"
#include "common/TPCH.h"

// Term project: the TPC-H queries that upstream InkFuse does not have (TPCH.cpp has 1, 3, 4, 5, 6, 13, 14, 18, 19).
// The plans follow the conventions of TPCH.cpp:
// - no ORDER BY (the engine has no sort) and therefore no LIMIT: every query returns its full result,
// - DECIMAL as double, CHAR(1) as char, other text as string,
// - every join builds its hash table on a unique key (the engine only has primary key joins), so a subquery is
//   aggregated first and joined back on its group key,
// - a plan is a tree: a subplan that the query uses twice is built twice (the functions with a `suffix`).
// The SQL text each plan answers is reproduce/sql/q<N>.sql.
namespace inkfuse::tpch {

namespace {

using Node = ExpressionOp::Node;
using ComputeNode = ExpressionOp::ComputeNode;
using IURefNode = ExpressionOp::IURefNode;
using Type = ComputeNode::Type;
using Agg = AggregateFunctions::Opcode;

const auto t_i4 = IR::SignedInt::build(4);
const auto t_f8 = IR::Float::build(8);

/// An operator of a plan under construction, with its output columns by name.
struct Rel {
   RelAlgOpPtr op;
   std::vector<std::pair<std::string, const IU*>> cols;

   const IU* at(const std::string& name) const {
      for (const auto& [col, iu] : cols) {
         if (col == name) {
            return iu;
         }
      }
      throw std::runtime_error("TPC-H plan: no column " + name);
   }

   std::vector<const IU*> ius(const std::vector<std::string>& names) const {
      std::vector<const IU*> res;
      for (const auto& name : names) {
         res.push_back(at(name));
      }
      return res;
   }

   void add(const std::string& name, const IU* iu) {
      for (const auto& col : cols) {
         if (col.first == name) {
            throw std::runtime_error("TPC-H plan: column " + name + " twice");
         }
      }
      cols.emplace_back(name, iu);
   }
};

std::vector<RelAlgOpPtr> children(RelAlgOpPtr first, RelAlgOpPtr second = nullptr) {
   std::vector<RelAlgOpPtr> res;
   res.push_back(std::move(first));
   if (second) {
      res.push_back(std::move(second));
   }
   return res;
}

/// Scan `columns` of `table`. `prefix` goes in front of the column names (a table that a plan scans twice).
Rel scan(const Schema& schema, const std::string& table, const std::vector<std::string>& columns, const std::string& name, const std::string& prefix = "") {
   auto op = TableScan::build(*schema.at(table), columns, name);
   Rel res;
   for (size_t k = 0; k < columns.size(); ++k) {
      res.add(prefix + columns[k], op->getOutput()[k]);
   }
   res.op = std::move(op);
   return res;
}

IR::ValuePtr date(const char* str) {
   return IR::DateVal::build(helpers::dateStrToInt(str));
}

/// The pieces of a LIKE pattern between its % wildcards (ComputeNode::Type::Like).
IR::ValuePtr likePieces(const std::string& pattern) {
   std::vector<std::string> pieces(1);
   for (const char c : pattern) {
      if (c == '%') {
         pieces.emplace_back();
      } else {
         pieces.back() += c;
      }
   }
   return IR::StringList::build(std::move(pieces));
}

/// The expressions of one ExpressionOp over the columns of `in`.
struct Exprs {
   explicit Exprs(const Rel& in_) : in(in_) {}

   Node* col(const std::string& name) {
      return nodes.emplace_back(std::make_unique<IURefNode>(in.at(name))).get();
   }
   /// a OP b on two columns or expressions.
   Node* op(Type type, Node* a, Node* b) {
      return nodes.emplace_back(std::make_unique<ComputeNode>(type, std::vector<Node*>{a, b})).get();
   }
   /// constant OP child: the constant is the first operand (RuntimeExpressionSubop).
   Node* constOp(Type type, IR::ValuePtr constant, Node* child) {
      return nodes.emplace_back(std::make_unique<ComputeNode>(type, std::move(constant), child)).get();
   }
   Node* cast(IR::TypeArc type, Node* child) {
      return nodes.emplace_back(std::make_unique<ComputeNode>(std::move(type), child)).get();
   }
   /// child < / <= / > / >= / = constant.
   Node* lt(Node* child, IR::ValuePtr constant) { return constOp(Type::Greater, std::move(constant), child); }
   Node* le(Node* child, IR::ValuePtr constant) { return constOp(Type::GreaterEqual, std::move(constant), child); }
   Node* gt(Node* child, IR::ValuePtr constant) { return constOp(Type::Less, std::move(constant), child); }
   Node* ge(Node* child, IR::ValuePtr constant) { return constOp(Type::LessEqual, std::move(constant), child); }
   Node* eq(Node* child, IR::ValuePtr constant) { return constOp(Type::Eq, std::move(constant), child); }
   /// A char column against a character: the runtime expressions have no char constants, so both become integers.
   Node* charEq(Node* child, char c) { return eq(cast(t_i4, child), IR::SI<4>::build(c)); }
   Node* strEq(Node* child, std::string str) { return constOp(Type::StrEquals, IR::StringVal::build(std::move(str)), child); }
   Node* strIn(Node* child, std::vector<std::string> list) { return constOp(Type::InList, IR::StringList::build(std::move(list)), child); }
   /// child like / not like a pattern with % wildcards. Without wildcard: = and <>.
   Node* like(Node* child, const std::string& pattern) { return constOp(Type::Like, likePieces(pattern), child); }
   Node* notLike(Node* child, const std::string& pattern) { return constOp(Type::NotLike, likePieces(pattern), child); }
   /// substring(child from 1 for n) in (list), n the length of the list's strings.
   Node* prefixIn(Node* child, std::vector<std::string> list) { return constOp(Type::PrefixInList, IR::StringList::build(std::move(list)), child); }
   /// cast(substring(child from 1 for length) as integer).
   Node* prefixInt(Node* child, int32_t length) { return constOp(Type::PrefixToInt, IR::SI<4>::build(length), child); }
   /// extract(year from child).
   Node* year(Node* child) { return constOp(Type::DatePart, IR::SI<4>::build(0), child); }
   /// l_extendedprice * (1 - l_discount).
   Node* revenue(const std::string& price, const std::string& discount) {
      return op(Type::Multiply, col(price), constOp(Type::Subtract, IR::F8::build(1.0), col(discount)));
   }
   Node* all(std::vector<Node*> terms) { return chain(Type::And, std::move(terms)); }
   Node* any(std::vector<Node*> terms) { return chain(Type::Or, std::move(terms)); }

   /// Put the ExpressionOp on top of `rel` (the Rel this was built over). `out`: the new columns.
   /// `rel` is moved from only in here, so the caller may still build nodes in the argument list.
   Rel attach(Rel&& rel, const std::string& name, const std::vector<std::pair<std::string, Node*>>& out) {
      std::vector<Node*> roots;
      for (const auto& entry : out) {
         roots.push_back(entry.second);
      }
      auto op = ExpressionOp::build(children(std::move(rel.op)), name, std::move(roots), std::move(nodes));
      for (size_t k = 0; k < out.size(); ++k) {
         rel.add(out[k].first, op->getOutput()[k]);
      }
      rel.op = std::move(op);
      return std::move(rel);
   }

   private:
   Node* chain(Type type, std::vector<Node*> terms) {
      Node* res = terms.at(0);
      for (size_t k = 1; k < terms.size(); ++k) {
         res = op(type, res, terms[k]);
      }
      return res;
   }

   const Rel& in;
   std::vector<ExpressionOp::NodePtr> nodes;
};

/// Keep the rows where column `pred` holds. Only the columns `keep` are available afterwards.
Rel filter(Rel rel, const std::string& name, const std::string& pred, const std::vector<std::string>& keep) {
   auto op = Filter::build(children(std::move(rel.op)), name, rel.ius(keep), *rel.at(pred));
   Rel res;
   for (size_t k = 0; k < keep.size(); ++k) {
      res.add(keep[k], op->getOutput()[k]);
   }
   res.op = std::move(op);
   return res;
}

/// Primary key join: the hash table is built on `build`, whose `build_keys` must be unique.
/// Inner: the columns of both sides. LeftSemi: the rows of `build` with a match, each once.
/// Anti: the rows of `probe` without a match; `build_keys` may repeat and their output columns hold the probe keys.
Rel join(Rel build, Rel probe, const std::string& name, const std::vector<std::string>& build_keys, const std::vector<std::string>& build_payload, const std::vector<std::string>& probe_keys, const std::vector<std::string>& probe_payload, JoinType type = JoinType::Inner) {
   auto op = Join::build(children(std::move(build.op), std::move(probe.op)), name, build.ius(build_keys), build.ius(build_payload), probe.ius(probe_keys), probe.ius(probe_payload), type, true);
   std::vector<std::string> names = build_keys;
   names.insert(names.end(), build_payload.begin(), build_payload.end());
   if (type != JoinType::LeftSemi) {
      names.insert(names.end(), probe_keys.begin(), probe_keys.end());
   }
   names.insert(names.end(), probe_payload.begin(), probe_payload.end());
   Rel res;
   for (size_t k = 0; k < names.size(); ++k) {
      res.add(names[k], op->getOutput()[k]);
   }
   res.op = std::move(op);
   return res;
}

struct AggSpec {
   /// Name of the result column.
   std::string out;
   /// The aggregated column. Count takes any column.
   std::string in;
   Agg code;
};

/// Output: the group keys, then the aggregates.
Rel aggregate(Rel rel, const std::string& name, const std::vector<std::string>& group_by, const std::vector<AggSpec>& aggs) {
   std::vector<AggregateFunctions::Description> description;
   for (const auto& agg : aggs) {
      description.push_back({*rel.at(agg.in), agg.code});
   }
   auto op = Aggregation::build(children(std::move(rel.op)), name, rel.ius(group_by), std::move(description));
   Rel res;
   for (size_t k = 0; k < group_by.size(); ++k) {
      res.add(group_by[k], op->getOutput()[k]);
   }
   for (size_t k = 0; k < aggs.size(); ++k) {
      res.add(aggs[k].out, op->getOutput()[group_by.size() + k]);
   }
   res.op = std::move(op);
   return res;
}

std::unique_ptr<Print> print(Rel rel, const std::vector<std::string>& columns) {
   return Print::build(children(std::move(rel.op)), rel.ius(columns), columns);
}

/// Rename a column, e.g. before a join whose two sides have a column of the same name.
Rel renamed(Rel rel, const std::string& from, const std::string& to) {
   for (auto& col : rel.cols) {
      if (col.first == from) {
         col.first = to;
         return rel;
      }
   }
   throw std::runtime_error("TPC-H plan: no column " + from);
}

/// A column that is 0 in every row: the join key of a subquery that returns one row.
Rel withConstantKey(Rel rel, const std::string& name, const std::string& any_numeric_column, const std::string& key) {
   Exprs e(rel);
   Node* zero = e.constOp(Type::Constant, IR::UI<1>::build(0), e.col(any_numeric_column));
   return e.attach(std::move(rel), name, {{key, zero}});
}

/// A column that holds the integer `value` (at most 255) as a double in every row. A double constant is only exact
/// in compiled code if std::to_string prints it exactly (IR::F8::str, 6 decimals), so 1 / 7.0 cannot be one.
Node* constantColumn(Exprs& e, uint8_t value, const std::string& any_numeric_column) {
   return e.cast(t_f8, e.constOp(Type::Constant, IR::UI<1>::build(value), e.col(any_numeric_column)));
}

/// partsupp of the suppliers of one nation with value = ps_supplycost * ps_availqty (Q11, used twice).
Rel q11NationStock(const Schema& schema, const std::string& suffix) {
   auto nation = scan(schema, "nation", {"n_nationkey", "n_name"}, "scan_nation" + suffix);
   {
      Exprs e(nation);
      nation = e.attach(std::move(nation), "n_filter_expr" + suffix, {{"pred", e.strEq(e.col("n_name"), "GERMANY")}});
      nation = filter(std::move(nation), "n_filter" + suffix, "pred", {"n_nationkey"});
   }
   auto supplier = scan(schema, "supplier", {"s_suppkey", "s_nationkey"}, "scan_supplier" + suffix);
   auto n_s = join(std::move(nation), std::move(supplier), "n_s_join" + suffix, {"n_nationkey"}, {}, {"s_nationkey"}, {"s_suppkey"});
   auto partsupp = scan(schema, "partsupp", {"ps_partkey", "ps_suppkey", "ps_availqty", "ps_supplycost"}, "scan_partsupp" + suffix);
   auto res = join(std::move(n_s), std::move(partsupp), "s_ps_join" + suffix, {"s_suppkey"}, {}, {"ps_suppkey"}, {"ps_partkey", "ps_availqty", "ps_supplycost"});
   Exprs e(res);
   Node* value = e.op(Type::Multiply, e.col("ps_supplycost"), e.cast(t_f8, e.col("ps_availqty")));
   return e.attach(std::move(res), "value_expr" + suffix, {{"value", value}});
}

/// lineitem of the parts of one brand and container (Q17, used twice).
Rel q17PartLineitem(const Schema& schema, const std::string& suffix, const std::vector<std::string>& lineitem_payload) {
   auto part = scan(schema, "part", {"p_partkey", "p_brand", "p_container"}, "scan_part" + suffix);
   {
      Exprs e(part);
      Node* pred = e.all({e.strEq(e.col("p_brand"), "Brand#23"), e.strEq(e.col("p_container"), "MED BOX")});
      part = e.attach(std::move(part), "p_filter_expr" + suffix, {{"pred", pred}});
      part = filter(std::move(part), "p_filter" + suffix, "pred", {"p_partkey"});
   }
   std::vector<std::string> columns{"l_partkey"};
   columns.insert(columns.end(), lineitem_payload.begin(), lineitem_payload.end());
   auto lineitem = scan(schema, "lineitem", columns, "scan_lineitem" + suffix);
   return join(std::move(part), std::move(lineitem), "p_l_join" + suffix, {"p_partkey"}, {}, {"l_partkey"}, lineitem_payload);
}

/// One row of `table` by the value of a string column, only with the columns `keep` (a region or a nation by name).
Rel rowByName(const Schema& schema, const std::string& table, const std::string& column, const std::string& value, const std::vector<std::string>& keep, const std::string& suffix = "") {
   std::vector<std::string> columns = keep;
   columns.push_back(column);
   auto rel = scan(schema, table, columns, "scan_" + table + suffix);
   Exprs e(rel);
   rel = e.attach(std::move(rel), table + "_filter_expr" + suffix, {{"pred", e.strEq(e.col(column), value)}});
   return filter(std::move(rel), table + "_filter" + suffix, "pred", keep);
}

/// The parts of the size and type of Q2 with the columns `keep` (used twice).
Rel q2Parts(const Schema& schema, const std::string& suffix, const std::vector<std::string>& keep) {
   auto part = scan(schema, "part", {"p_partkey", "p_mfgr", "p_type", "p_size"}, "scan_part" + suffix);
   Exprs e(part);
   Node* pred = e.all({e.eq(e.col("p_size"), IR::SI<4>::build(15)), e.like(e.col("p_type"), "%BRASS")});
   part = e.attach(std::move(part), "p_filter_expr" + suffix, {{"pred", pred}});
   return filter(std::move(part), "p_filter" + suffix, "pred", keep);
}

/// The suppliers of the nations of the region of Q2 with n_name and the columns `supplier_payload` (used twice).
Rel q2RegionSuppliers(const Schema& schema, const std::string& suffix, const std::vector<std::string>& supplier_payload) {
   auto region = rowByName(schema, "region", "r_name", "EUROPE", {"r_regionkey"}, suffix);
   auto nation = scan(schema, "nation", {"n_nationkey", "n_name", "n_regionkey"}, "scan_nation" + suffix);
   auto r_n = join(std::move(region), std::move(nation), "r_n_join" + suffix, {"r_regionkey"}, {}, {"n_regionkey"}, {"n_nationkey", "n_name"});
   std::vector<std::string> columns{"s_suppkey", "s_nationkey"};
   columns.insert(columns.end(), supplier_payload.begin(), supplier_payload.end());
   auto supplier = scan(schema, "supplier", columns, "scan_supplier" + suffix);
   std::vector<std::string> payload{"s_suppkey"};
   payload.insert(payload.end(), supplier_payload.begin(), supplier_payload.end());
   return join(std::move(r_n), std::move(supplier), "n_s_join" + suffix, {"n_nationkey"}, {"n_name"}, {"s_nationkey"}, payload);
}

/// The two nations of Q7 as (n_nationkey, `name`): once for the suppliers, once for the customers.
Rel q7Nations(const Schema& schema, const std::string& suffix, const std::string& name) {
   auto nation = scan(schema, "nation", {"n_nationkey", "n_name"}, "scan_nation" + suffix);
   Exprs e(nation);
   nation = e.attach(std::move(nation), "n_filter_expr" + suffix, {{"pred", e.strIn(e.col("n_name"), {"FRANCE", "GERMANY"})}});
   nation = filter(std::move(nation), "n_filter" + suffix, "pred", {"n_nationkey", "n_name"});
   return renamed(std::move(nation), "n_name", name);
}

/// Revenue per supplier in the quarter: the view of Q15 (used twice).
Rel q15Revenue(const Schema& schema, const std::string& suffix) {
   auto lineitem = scan(schema, "lineitem", {"l_suppkey", "l_extendedprice", "l_discount", "l_shipdate"}, "scan_lineitem" + suffix);
   {
      Exprs e(lineitem);
      Node* pred = e.all({e.ge(e.col("l_shipdate"), date("1996-01-01")), e.lt(e.col("l_shipdate"), date("1996-04-01"))});
      lineitem = e.attach(std::move(lineitem), "l_filter_expr" + suffix, {{"pred", pred}});
      lineitem = filter(std::move(lineitem), "l_filter" + suffix, "pred", {"l_suppkey", "l_extendedprice", "l_discount"});
   }
   Exprs e(lineitem);
   lineitem = e.attach(std::move(lineitem), "revenue_expr" + suffix, {{"rev", e.revenue("l_extendedprice", "l_discount")}});
   return aggregate(std::move(lineitem), "agg_supplier" + suffix, {"l_suppkey"}, {{"total_revenue", "rev", Agg::Sum}});
}

/// The customers of the country codes of Q22 with the columns `keep` (used twice). `positive`: only with c_acctbal > 0.
Rel q22Customers(const Schema& schema, const std::string& suffix, bool positive, const std::vector<std::string>& keep) {
   auto customer = scan(schema, "customer", {"c_custkey", "c_phone", "c_acctbal"}, "scan_customer" + suffix);
   Exprs e(customer);
   Node* pred = e.prefixIn(e.col("c_phone"), {"13", "31", "23", "29", "30", "18", "17"});
   if (positive) {
      pred = e.all({pred, e.gt(e.col("c_acctbal"), IR::F8::build(0.0))});
   }
   customer = e.attach(std::move(customer), "c_filter_expr" + suffix, {{"pred", pred}});
   return filter(std::move(customer), "c_filter" + suffix, "pred", keep);
}

}

std::unique_ptr<Print> q2(const Schema& schema) {
   // 1. The subquery: the smallest supply cost of a part among the suppliers of the region.
   auto sub_partsupp = scan(schema, "partsupp", {"ps_partkey", "ps_suppkey", "ps_supplycost"}, "scan_partsupp_1");
   auto sub = join(q2Parts(schema, "_1", {"p_partkey"}), std::move(sub_partsupp), "p_ps_join_1", {"p_partkey"}, {}, {"ps_partkey"}, {"ps_suppkey", "ps_supplycost"});
   sub = join(q2RegionSuppliers(schema, "_1", {}), std::move(sub), "s_ps_join_1", {"s_suppkey"}, {}, {"ps_suppkey"}, {"ps_partkey", "ps_supplycost"});
   auto min_cost = aggregate(std::move(sub), "agg_min", {"ps_partkey"}, {{"min_cost", "ps_supplycost", Agg::Min}});
   min_cost = renamed(std::move(min_cost), "ps_partkey", "min_partkey");
   // 2. The offers of these parts by these suppliers.
   auto partsupp = scan(schema, "partsupp", {"ps_partkey", "ps_suppkey", "ps_supplycost"}, "scan_partsupp_2");
   auto res = join(q2Parts(schema, "_2", {"p_partkey", "p_mfgr"}), std::move(partsupp), "p_ps_join_2", {"p_partkey"}, {"p_mfgr"}, {"ps_partkey"}, {"ps_suppkey", "ps_supplycost"});
   res = join(q2RegionSuppliers(schema, "_2", {"s_name", "s_address", "s_phone", "s_acctbal", "s_comment"}), std::move(res), "s_ps_join_2", {"s_suppkey"}, {"n_name", "s_name", "s_address", "s_phone", "s_acctbal", "s_comment"}, {"ps_suppkey"}, {"p_partkey", "p_mfgr", "ps_supplycost"});
   // 3. Those at the smallest cost. Both sides are values of the column, so the equality is exact.
   res = join(std::move(min_cost), std::move(res), "min_join", {"min_partkey"}, {"min_cost"}, {"p_partkey"}, {"p_mfgr", "ps_supplycost", "n_name", "s_name", "s_address", "s_phone", "s_acctbal", "s_comment"});
   Exprs e(res);
   res = e.attach(std::move(res), "min_filter_expr", {{"pred", e.op(Type::Eq, e.col("ps_supplycost"), e.col("min_cost"))}});
   res = filter(std::move(res), "min_filter", "pred", {"s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"});
   return print(std::move(res), {"s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"});
}

std::unique_ptr<Print> q7(const Schema& schema) {
   // 1. The suppliers and the customers of the two nations.
   auto supplier = scan(schema, "supplier", {"s_suppkey", "s_nationkey"}, "scan_supplier");
   auto suppliers = join(q7Nations(schema, "_1", "supp_nation"), std::move(supplier), "n_s_join", {"n_nationkey"}, {"supp_nation"}, {"s_nationkey"}, {"s_suppkey"});
   auto customer = scan(schema, "customer", {"c_custkey", "c_nationkey"}, "scan_customer");
   auto customers = join(q7Nations(schema, "_2", "cust_nation"), std::move(customer), "n_c_join", {"n_nationkey"}, {"cust_nation"}, {"c_nationkey"}, {"c_custkey"});
   // 2. The orders of these customers.
   auto orders = scan(schema, "orders", {"o_orderkey", "o_custkey"}, "scan_orders");
   auto c_o = join(std::move(customers), std::move(orders), "c_o_join", {"c_custkey"}, {"cust_nation"}, {"o_custkey"}, {"o_orderkey"});
   // 3. The lineitems shipped in the two years, by these suppliers, of these orders.
   auto lineitem = scan(schema, "lineitem", {"l_orderkey", "l_suppkey", "l_extendedprice", "l_discount", "l_shipdate"}, "scan_lineitem");
   {
      Exprs e(lineitem);
      Node* pred = e.all({e.ge(e.col("l_shipdate"), date("1995-01-01")), e.le(e.col("l_shipdate"), date("1996-12-31"))});
      lineitem = e.attach(std::move(lineitem), "l_filter_expr", {{"pred", pred}});
      lineitem = filter(std::move(lineitem), "l_filter", "pred", {"l_orderkey", "l_suppkey", "l_extendedprice", "l_discount", "l_shipdate"});
   }
   auto res = join(std::move(suppliers), std::move(lineitem), "s_l_join", {"s_suppkey"}, {"supp_nation"}, {"l_suppkey"}, {"l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"});
   res = join(std::move(c_o), std::move(res), "o_l_join", {"o_orderkey"}, {"cust_nation"}, {"l_orderkey"}, {"supp_nation", "l_extendedprice", "l_discount", "l_shipdate"});
   // 4. Between the two nations, in either direction.
   {
      Exprs e(res);
      Node* pred = e.any({
         e.all({e.strEq(e.col("supp_nation"), "FRANCE"), e.strEq(e.col("cust_nation"), "GERMANY")}),
         e.all({e.strEq(e.col("supp_nation"), "GERMANY"), e.strEq(e.col("cust_nation"), "FRANCE")}),
      });
      res = e.attach(std::move(res), "pair_filter_expr", {{"pred", pred}});
      res = filter(std::move(res), "pair_filter", "pred", {"supp_nation", "cust_nation", "l_extendedprice", "l_discount", "l_shipdate"});
   }
   // 5. Volume per pair of nations and year.
   {
      Exprs e(res);
      res = e.attach(std::move(res), "volume_expr", {{"l_year", e.year(e.col("l_shipdate"))}, {"volume", e.revenue("l_extendedprice", "l_discount")}});
   }
   res = aggregate(std::move(res), "agg", {"supp_nation", "cust_nation", "l_year"}, {{"revenue", "volume", Agg::Sum}});
   return print(std::move(res), {"supp_nation", "cust_nation", "l_year", "revenue"});
}

std::unique_ptr<Print> q8(const Schema& schema) {
   // 1. The orders of the two years by customers of the region.
   auto region = rowByName(schema, "region", "r_name", "AMERICA", {"r_regionkey"});
   auto nation = scan(schema, "nation", {"n_nationkey", "n_regionkey"}, "scan_nation_1");
   auto r_n = join(std::move(region), std::move(nation), "r_n_join", {"r_regionkey"}, {}, {"n_regionkey"}, {"n_nationkey"});
   auto customer = scan(schema, "customer", {"c_custkey", "c_nationkey"}, "scan_customer");
   auto customers = join(std::move(r_n), std::move(customer), "n_c_join", {"n_nationkey"}, {}, {"c_nationkey"}, {"c_custkey"});
   auto orders = scan(schema, "orders", {"o_orderkey", "o_custkey", "o_orderdate"}, "scan_orders");
   {
      Exprs e(orders);
      Node* pred = e.all({e.ge(e.col("o_orderdate"), date("1995-01-01")), e.le(e.col("o_orderdate"), date("1996-12-31"))});
      orders = e.attach(std::move(orders), "o_filter_expr", {{"pred", pred}});
      orders = filter(std::move(orders), "o_filter", "pred", {"o_orderkey", "o_custkey", "o_orderdate"});
   }
   auto c_o = join(std::move(customers), std::move(orders), "c_o_join", {"c_custkey"}, {}, {"o_custkey"}, {"o_orderkey", "o_orderdate"});
   // 2. The lineitems of the parts of the type, of these orders.
   auto part = rowByName(schema, "part", "p_type", "ECONOMY ANODIZED STEEL", {"p_partkey"});
   auto lineitem = scan(schema, "lineitem", {"l_orderkey", "l_partkey", "l_suppkey", "l_extendedprice", "l_discount"}, "scan_lineitem");
   auto res = join(std::move(part), std::move(lineitem), "p_l_join", {"p_partkey"}, {}, {"l_partkey"}, {"l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"});
   res = join(std::move(c_o), std::move(res), "o_l_join", {"o_orderkey"}, {"o_orderdate"}, {"l_orderkey"}, {"l_suppkey", "l_extendedprice", "l_discount"});
   // 3. The nation of their supplier.
   auto supplier_nation = scan(schema, "nation", {"n_nationkey", "n_name"}, "scan_nation_2");
   auto supplier = scan(schema, "supplier", {"s_suppkey", "s_nationkey"}, "scan_supplier");
   auto suppliers = join(std::move(supplier_nation), std::move(supplier), "n_s_join", {"n_nationkey"}, {"n_name"}, {"s_nationkey"}, {"s_suppkey"});
   res = join(std::move(suppliers), std::move(res), "s_l_join", {"s_suppkey"}, {"n_name"}, {"l_suppkey"}, {"o_orderdate", "l_extendedprice", "l_discount"});
   // 4. Per year: the volume of the nation (CASE WHEN as a 0 / 1 factor) and of all nations.
   {
      Exprs e(res);
      Node* volume = e.revenue("l_extendedprice", "l_discount");
      Node* nation_volume = e.op(Type::Multiply, e.cast(t_f8, e.strEq(e.col("n_name"), "BRAZIL")), volume);
      res = e.attach(std::move(res), "volume_expr", {{"o_year", e.year(e.col("o_orderdate"))}, {"volume", volume}, {"nation_volume", nation_volume}});
   }
   res = aggregate(std::move(res), "agg", {"o_year"}, {{"nation_sum", "nation_volume", Agg::Sum}, {"sum", "volume", Agg::Sum}});
   Exprs e(res);
   res = e.attach(std::move(res), "share_expr", {{"mkt_share", e.op(Type::Divide, e.col("nation_sum"), e.col("sum"))}});
   return print(std::move(res), {"o_year", "mkt_share"});
}

std::unique_ptr<Print> q9(const Schema& schema) {
   // 1. partsupp of the parts with the colour in their name.
   auto part = scan(schema, "part", {"p_partkey", "p_name"}, "scan_part");
   {
      Exprs e(part);
      part = e.attach(std::move(part), "p_filter_expr", {{"pred", e.like(e.col("p_name"), "%green%")}});
      part = filter(std::move(part), "p_filter", "pred", {"p_partkey"});
   }
   auto partsupp = scan(schema, "partsupp", {"ps_partkey", "ps_suppkey", "ps_supplycost"}, "scan_partsupp");
   auto p_ps = join(std::move(part), std::move(partsupp), "p_ps_join", {"p_partkey"}, {}, {"ps_partkey"}, {"ps_suppkey", "ps_supplycost"});
   // 2. Their lineitems: (ps_partkey, ps_suppkey) is the key of partsupp, so this join also picks the parts.
   auto lineitem = scan(schema, "lineitem", {"l_orderkey", "l_partkey", "l_suppkey", "l_quantity", "l_extendedprice", "l_discount"}, "scan_lineitem");
   auto res = join(std::move(p_ps), std::move(lineitem), "ps_l_join", {"ps_partkey", "ps_suppkey"}, {"ps_supplycost"}, {"l_partkey", "l_suppkey"}, {"l_orderkey", "l_quantity", "l_extendedprice", "l_discount"});
   // 3. The nation of the supplier and the date of the order.
   auto nation = scan(schema, "nation", {"n_nationkey", "n_name"}, "scan_nation");
   auto supplier = scan(schema, "supplier", {"s_suppkey", "s_nationkey"}, "scan_supplier");
   auto suppliers = join(std::move(nation), std::move(supplier), "n_s_join", {"n_nationkey"}, {"n_name"}, {"s_nationkey"}, {"s_suppkey"});
   res = join(std::move(suppliers), std::move(res), "s_l_join", {"s_suppkey"}, {"n_name"}, {"l_suppkey"}, {"l_orderkey", "l_quantity", "l_extendedprice", "l_discount", "ps_supplycost"});
   auto orders = scan(schema, "orders", {"o_orderkey", "o_orderdate"}, "scan_orders");
   res = join(std::move(orders), std::move(res), "o_l_join", {"o_orderkey"}, {"o_orderdate"}, {"l_orderkey"}, {"n_name", "l_quantity", "l_extendedprice", "l_discount", "ps_supplycost"});
   // 4. Profit per nation and year.
   {
      Exprs e(res);
      Node* amount = e.op(Type::Subtract, e.revenue("l_extendedprice", "l_discount"), e.op(Type::Multiply, e.col("ps_supplycost"), e.col("l_quantity")));
      res = e.attach(std::move(res), "amount_expr", {{"o_year", e.year(e.col("o_orderdate"))}, {"amount", amount}});
   }
   res = aggregate(std::move(res), "agg", {"n_name", "o_year"}, {{"sum_profit", "amount", Agg::Sum}});
   res = renamed(std::move(res), "n_name", "nation");
   return print(std::move(res), {"nation", "o_year", "sum_profit"});
}

std::unique_ptr<Print> q15(const Schema& schema) {
   // 1. The largest revenue of a supplier: one row, joined on a constant key.
   auto top = aggregate(q15Revenue(schema, "_2"), "agg_max", {}, {{"max_revenue", "total_revenue", Agg::Max}});
   top = withConstantKey(std::move(top), "max_key_expr", "max_revenue", "max_key");
   auto revenue = withConstantKey(q15Revenue(schema, "_1"), "revenue_key_expr", "total_revenue", "revenue_key");
   auto res = join(std::move(top), std::move(revenue), "max_join", {"max_key"}, {"max_revenue"}, {"revenue_key"}, {"l_suppkey", "total_revenue"});
   // 2. total_revenue = max_revenue. The two sides are sums of doubles from two aggregations, whose threads add in
   //    a different order, so equal means: within 1e-12 of the maximum (relative). 1e-12 is not exact as a constant of
   //    compiled code (see constantColumn), 0.000001 is.
   {
      Exprs e(res);
      Node* tolerance = e.constOp(Type::Multiply, IR::F8::build(0.000001), e.constOp(Type::Multiply, IR::F8::build(0.000001), e.col("max_revenue")));
      Node* pred = e.op(Type::GreaterEqual, e.op(Type::Add, e.col("total_revenue"), tolerance), e.col("max_revenue"));
      res = e.attach(std::move(res), "max_filter_expr", {{"pred", pred}});
      res = filter(std::move(res), "max_filter", "pred", {"l_suppkey", "total_revenue"});
   }
   // 3. The supplier.
   auto supplier = scan(schema, "supplier", {"s_suppkey", "s_name", "s_address", "s_phone"}, "scan_supplier");
   res = join(std::move(res), std::move(supplier), "r_s_join", {"l_suppkey"}, {"total_revenue"}, {"s_suppkey"}, {"s_name", "s_address", "s_phone"});
   return print(std::move(res), {"s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"});
}

std::unique_ptr<Print> q16(const Schema& schema) {
   // 1. The parts.
   auto part = scan(schema, "part", {"p_partkey", "p_brand", "p_type", "p_size"}, "scan_part");
   {
      Exprs e(part);
      std::vector<Node*> sizes;
      for (const int32_t size : {49, 14, 23, 45, 19, 3, 36, 9}) {
         sizes.push_back(e.eq(e.col("p_size"), IR::SI<4>::build(size)));
      }
      Node* pred = e.all({e.notLike(e.col("p_brand"), "Brand#45"), e.notLike(e.col("p_type"), "MEDIUM POLISHED%"), e.any(std::move(sizes))});
      part = e.attach(std::move(part), "p_filter_expr", {{"pred", pred}});
      part = filter(std::move(part), "p_filter", "pred", {"p_partkey", "p_brand", "p_type", "p_size"});
   }
   auto partsupp = scan(schema, "partsupp", {"ps_partkey", "ps_suppkey"}, "scan_partsupp");
   auto res = join(std::move(part), std::move(partsupp), "p_ps_join", {"p_partkey"}, {"p_brand", "p_type", "p_size"}, {"ps_partkey"}, {"ps_suppkey"});
   // 2. NOT IN: ps_suppkey is never null, so it is a join with the suppliers that are not in the list.
   auto supplier = scan(schema, "supplier", {"s_suppkey", "s_comment"}, "scan_supplier");
   {
      Exprs e(supplier);
      supplier = e.attach(std::move(supplier), "s_filter_expr", {{"pred", e.notLike(e.col("s_comment"), "%Customer%Complaints%")}});
      supplier = filter(std::move(supplier), "s_filter", "pred", {"s_suppkey"});
   }
   res = join(std::move(supplier), std::move(res), "s_ps_join", {"s_suppkey"}, {}, {"ps_suppkey"}, {"p_brand", "p_type", "p_size"});
   // 3. count(distinct ps_suppkey): the distinct suppliers of a group, then their number.
   res = aggregate(std::move(res), "agg_distinct", {"p_brand", "p_type", "p_size", "ps_suppkey"}, {{"offers", "ps_suppkey", Agg::Count}});
   res = aggregate(std::move(res), "agg", {"p_brand", "p_type", "p_size"}, {{"supplier_cnt", "ps_suppkey", Agg::Count}});
   return print(std::move(res), {"p_brand", "p_type", "p_size", "supplier_cnt"});
}

std::unique_ptr<Print> q20(const Schema& schema) {
   // 1. partsupp of the parts with the name.
   auto part = scan(schema, "part", {"p_partkey", "p_name"}, "scan_part");
   {
      Exprs e(part);
      part = e.attach(std::move(part), "p_filter_expr", {{"pred", e.like(e.col("p_name"), "forest%")}});
      part = filter(std::move(part), "p_filter", "pred", {"p_partkey"});
   }
   auto partsupp = scan(schema, "partsupp", {"ps_partkey", "ps_suppkey", "ps_availqty"}, "scan_partsupp");
   auto p_ps = join(std::move(part), std::move(partsupp), "p_ps_join", {"p_partkey"}, {}, {"ps_partkey"}, {"ps_suppkey", "ps_availqty"});
   // 2. The correlated subquery: the quantity shipped in the year per (part, supplier). ps_availqty is the same in
   //    all rows of a pair and comes along as its maximum. A pair without lineitem has no row: its sum would be null.
   auto lineitem = scan(schema, "lineitem", {"l_partkey", "l_suppkey", "l_quantity", "l_shipdate"}, "scan_lineitem");
   {
      Exprs e(lineitem);
      Node* pred = e.all({e.ge(e.col("l_shipdate"), date("1994-01-01")), e.lt(e.col("l_shipdate"), date("1995-01-01"))});
      lineitem = e.attach(std::move(lineitem), "l_filter_expr", {{"pred", pred}});
      lineitem = filter(std::move(lineitem), "l_filter", "pred", {"l_partkey", "l_suppkey", "l_quantity"});
   }
   auto res = join(std::move(p_ps), std::move(lineitem), "ps_l_join", {"ps_partkey", "ps_suppkey"}, {"ps_availqty"}, {"l_partkey", "l_suppkey"}, {"l_quantity"});
   res = aggregate(std::move(res), "agg_pair", {"l_partkey", "l_suppkey"}, {{"quantity", "l_quantity", Agg::Sum}, {"availqty", "ps_availqty", Agg::Max}});
   // 3. ps_availqty > 0.5 * sum(l_quantity).
   {
      Exprs e(res);
      Node* pred = e.op(Type::Greater, e.cast(t_f8, e.col("availqty")), e.constOp(Type::Multiply, IR::F8::build(0.5), e.col("quantity")));
      res = e.attach(std::move(res), "pair_filter_expr", {{"pred", pred}});
      res = filter(std::move(res), "pair_filter", "pred", {"l_suppkey"});
   }
   // 4. s_suppkey IN: every supplier once.
   res = aggregate(std::move(res), "agg_supplier", {"l_suppkey"}, {{"pairs", "l_suppkey", Agg::Count}});
   // 5. The suppliers of the nation among them.
   auto nation = rowByName(schema, "nation", "n_name", "CANADA", {"n_nationkey"});
   auto supplier = scan(schema, "supplier", {"s_suppkey", "s_name", "s_address", "s_nationkey"}, "scan_supplier");
   auto suppliers = join(std::move(nation), std::move(supplier), "n_s_join", {"n_nationkey"}, {}, {"s_nationkey"}, {"s_suppkey", "s_name", "s_address"});
   res = join(std::move(res), std::move(suppliers), "in_join", {"l_suppkey"}, {}, {"s_suppkey"}, {"s_name", "s_address"});
   return print(std::move(res), {"s_name", "s_address"});
}

std::unique_ptr<Print> q21(const Schema& schema) {
   // The plan first finds the few orders that can hold an l1, then reads all lineitems of only these orders. An
   // aggregation per order over all of lineitem (one group per order) would dominate the query.
   // 1. The late lineitems of the suppliers of the nation, per order. If they are of several suppliers, each has
   //    a late l3 of another supplier, so the order is out. Otherwise they are the l1 candidates of the order,
   //    all of one supplier (min = max).
   auto nation = rowByName(schema, "nation", "n_name", "SAUDI ARABIA", {"n_nationkey"});
   auto nation_supplier = scan(schema, "supplier", {"s_suppkey", "s_nationkey"}, "scan_supplier_1");
   auto suppliers = join(std::move(nation), std::move(nation_supplier), "n_s_join", {"n_nationkey"}, {}, {"s_nationkey"}, {"s_suppkey"});
   auto late = scan(schema, "lineitem", {"l_orderkey", "l_suppkey", "l_commitdate", "l_receiptdate"}, "scan_lineitem_1");
   {
      Exprs e(late);
      late = e.attach(std::move(late), "late_filter_expr", {{"pred", e.op(Type::Greater, e.col("l_receiptdate"), e.col("l_commitdate"))}});
      late = filter(std::move(late), "late_filter", "pred", {"l_orderkey", "l_suppkey"});
   }
   auto cand = join(std::move(suppliers), std::move(late), "s_l_join", {"s_suppkey"}, {}, {"l_suppkey"}, {"l_orderkey"});
   cand = aggregate(std::move(cand), "agg_late", {"l_orderkey"}, {{"supp", "l_suppkey", Agg::Min}, {"max_supp", "l_suppkey", Agg::Max}, {"late_lines", "l_suppkey", Agg::Count}});
   {
      Exprs e(cand);
      cand = e.attach(std::move(cand), "one_filter_expr", {{"pred", e.op(Type::Eq, e.col("supp"), e.col("max_supp"))}});
      cand = filter(std::move(cand), "one_filter", "pred", {"l_orderkey", "supp", "late_lines"});
   }
   cand = renamed(std::move(cand), "l_orderkey", "cand_orderkey");
   // 2. Those with status F. cand_orderkey is unique on the build side, so every order matches once.
   auto orders = scan(schema, "orders", {"o_orderkey", "o_orderstatus"}, "scan_orders");
   {
      Exprs e(orders);
      orders = e.attach(std::move(orders), "o_filter_expr", {{"pred", e.charEq(e.col("o_orderstatus"), 'F')}});
      orders = filter(std::move(orders), "o_filter", "pred", {"o_orderkey"});
   }
   cand = join(std::move(cand), std::move(orders), "c_o_join", {"cand_orderkey"}, {"supp", "late_lines"}, {"o_orderkey"}, {});
   // 3. All lineitems of these orders: how many are of another supplier (l2), and how many of them are late (l3).
   //    supp and late_lines are the same in all rows of an order and come along as their maximum.
   auto all = scan(schema, "lineitem", {"l_orderkey", "l_suppkey", "l_commitdate", "l_receiptdate"}, "scan_lineitem_2");
   auto res = join(std::move(cand), std::move(all), "c_l_join", {"cand_orderkey"}, {"supp", "late_lines"}, {"l_orderkey"}, {"l_suppkey", "l_commitdate", "l_receiptdate"});
   {
      Exprs e(res);
      Node* other = e.op(Type::Neq, e.col("l_suppkey"), e.col("supp"));
      Node* other_late = e.op(Type::And, other, e.op(Type::Greater, e.col("l_receiptdate"), e.col("l_commitdate")));
      res = e.attach(std::move(res), "other_expr", {{"other", e.cast(t_i4, other)}, {"other_late", e.cast(t_i4, other_late)}});
   }
   res = aggregate(std::move(res), "agg_order", {"l_orderkey"}, {{"others", "other", Agg::Sum}, {"others_late", "other_late", Agg::Sum}, {"supp", "supp", Agg::Max}, {"late_lines", "late_lines", Agg::Max}});
   {
      // exists l2 and not exists l3.
      Exprs e(res);
      Node* pred = e.all({e.gt(e.col("others"), IR::SI<4>::build(0)), e.eq(e.col("others_late"), IR::SI<4>::build(0))});
      res = e.attach(std::move(res), "exists_filter_expr", {{"pred", pred}});
      res = filter(std::move(res), "exists_filter", "pred", {"supp", "late_lines"});
   }
   // 4. count(*) counts the l1 rows: the late lineitems of the supplier in these orders.
   auto supplier = scan(schema, "supplier", {"s_suppkey", "s_name"}, "scan_supplier_2");
   res = join(std::move(supplier), std::move(res), "s_c_join", {"s_suppkey"}, {"s_name"}, {"supp"}, {"late_lines"});
   res = aggregate(std::move(res), "agg", {"s_name"}, {{"numwait", "late_lines", Agg::Sum}});
   return print(std::move(res), {"s_name", "numwait"});
}

std::unique_ptr<Print> q22(const Schema& schema) {
   // 1. The average positive balance: one row, joined on a constant key.
   auto avg = aggregate(q22Customers(schema, "_2", true, {"c_acctbal"}), "agg_avg", {}, {{"avg_acctbal", "c_acctbal", Agg::Avg}});
   avg = withConstantKey(std::move(avg), "avg_key_expr", "avg_acctbal", "avg_key");
   auto customers = withConstantKey(q22Customers(schema, "_1", false, {"c_custkey", "c_phone", "c_acctbal"}), "customer_key_expr", "c_acctbal", "customer_key");
   auto res = join(std::move(avg), std::move(customers), "avg_join", {"avg_key"}, {"avg_acctbal"}, {"customer_key"}, {"c_custkey", "c_phone", "c_acctbal"});
   // 2. The customers above it.
   {
      Exprs e(res);
      res = e.attach(std::move(res), "avg_filter_expr", {{"pred", e.op(Type::Greater, e.col("c_acctbal"), e.col("avg_acctbal"))}});
      res = filter(std::move(res), "avg_filter", "pred", {"c_custkey", "c_phone", "c_acctbal"});
   }
   // 3. NOT EXISTS: those without an order.
   auto orders = scan(schema, "orders", {"o_custkey"}, "scan_orders");
   res = join(std::move(orders), std::move(res), "o_c_anti_join", {"o_custkey"}, {}, {"c_custkey"}, {"c_phone", "c_acctbal"}, JoinType::Anti);
   // 4. Per country code, the first two characters of the phone number.
   {
      Exprs e(res);
      res = e.attach(std::move(res), "code_expr", {{"cntrycode", e.prefixInt(e.col("c_phone"), 2)}});
   }
   res = aggregate(std::move(res), "agg", {"cntrycode"}, {{"numcust", "c_acctbal", Agg::Count}, {"totacctbal", "c_acctbal", Agg::Sum}});
   return print(std::move(res), {"cntrycode", "numcust", "totacctbal"});
}

std::unique_ptr<Print> q10(const Schema& schema) {
   // 1. Orders of the quarter.
   auto orders = scan(schema, "orders", {"o_orderkey", "o_custkey", "o_orderdate"}, "scan_orders");
   {
      Exprs e(orders);
      Node* pred = e.all({e.ge(e.col("o_orderdate"), date("1993-10-01")), e.lt(e.col("o_orderdate"), date("1994-01-01"))});
      orders = e.attach(std::move(orders), "o_filter_expr", {{"pred", pred}});
      orders = filter(std::move(orders), "o_filter", "pred", {"o_orderkey", "o_custkey"});
   }
   // 2. Returned lineitems of these orders.
   auto lineitem = scan(schema, "lineitem", {"l_orderkey", "l_extendedprice", "l_discount", "l_returnflag"}, "scan_lineitem");
   {
      Exprs e(lineitem);
      lineitem = e.attach(std::move(lineitem), "l_filter_expr", {{"pred", e.charEq(e.col("l_returnflag"), 'R')}});
      lineitem = filter(std::move(lineitem), "l_filter", "pred", {"l_orderkey", "l_extendedprice", "l_discount"});
   }
   auto o_l = join(std::move(orders), std::move(lineitem), "o_l_join", {"o_orderkey"}, {"o_custkey"}, {"l_orderkey"}, {"l_extendedprice", "l_discount"});
   // 3. Revenue per customer. c_custkey determines the other group keys of the query, they are joined afterwards.
   {
      Exprs e(o_l);
      o_l = e.attach(std::move(o_l), "revenue_expr", {{"rev", e.revenue("l_extendedprice", "l_discount")}});
   }
   auto agg = aggregate(std::move(o_l), "agg", {"o_custkey"}, {{"revenue", "rev", Agg::Sum}});
   // 4. The customers and their nations.
   auto customer = scan(schema, "customer", {"c_custkey", "c_name", "c_address", "c_nationkey", "c_phone", "c_acctbal", "c_comment"}, "scan_customer");
   auto a_c = join(std::move(agg), std::move(customer), "agg_c_join", {"o_custkey"}, {"revenue"}, {"c_custkey"}, {"c_name", "c_address", "c_nationkey", "c_phone", "c_acctbal", "c_comment"});
   auto nation = scan(schema, "nation", {"n_nationkey", "n_name"}, "scan_nation");
   auto res = join(std::move(nation), std::move(a_c), "n_c_join", {"n_nationkey"}, {"n_name"}, {"c_nationkey"}, {"c_custkey", "c_name", "revenue", "c_acctbal", "c_address", "c_phone", "c_comment"});
   return print(std::move(res), {"c_custkey", "c_name", "revenue", "c_acctbal", "n_name", "c_address", "c_phone", "c_comment"});
}

std::unique_ptr<Print> q11(const Schema& schema) {
   // 1. Value per part.
   auto parts = aggregate(q11NationStock(schema, "_1"), "agg_part", {"ps_partkey"}, {{"value", "value", Agg::Sum}});
   // 2. The total value: one row, joined on a constant key.
   auto total = aggregate(q11NationStock(schema, "_2"), "agg_total", {}, {{"total", "value", Agg::Sum}});
   total = withConstantKey(std::move(total), "total_key_expr", "total", "total_key");
   parts = withConstantKey(std::move(parts), "part_key_expr", "value", "part_key");
   auto res = join(std::move(total), std::move(parts), "total_join", {"total_key"}, {"total"}, {"part_key"}, {"ps_partkey", "value"});
   // 3. HAVING value > total * 0.0001 / SF, written as value * (10000 * SF) > total: 10000 * SF is the number of
   //    suppliers, an integer, while the fraction is not exact as a constant of compiled code (see constantColumn).
   const double suppliers = schema.at("supplier")->getColumn(0).second.length();
   Exprs e(res);
   Node* scaled = e.constOp(Type::Multiply, IR::F8::build(suppliers), e.col("value"));
   res = e.attach(std::move(res), "having_expr", {{"pred", e.op(Type::Greater, scaled, e.col("total"))}});
   res = filter(std::move(res), "having", "pred", {"ps_partkey", "value"});
   return print(std::move(res), {"ps_partkey", "value"});
}

std::unique_ptr<Print> q12(const Schema& schema) {
   // 1. Lineitems received in the year, shipped by the two modes, committed and received late.
   auto lineitem = scan(schema, "lineitem", {"l_orderkey", "l_shipdate", "l_commitdate", "l_receiptdate", "l_shipmode"}, "scan_lineitem");
   {
      Exprs e(lineitem);
      Node* pred = e.all({
         e.ge(e.col("l_receiptdate"), date("1994-01-01")),
         e.lt(e.col("l_receiptdate"), date("1995-01-01")),
         e.op(Type::Less, e.col("l_commitdate"), e.col("l_receiptdate")),
         e.op(Type::Less, e.col("l_shipdate"), e.col("l_commitdate")),
         e.strIn(e.col("l_shipmode"), {"MAIL", "SHIP"}),
      });
      lineitem = e.attach(std::move(lineitem), "l_filter_expr", {{"pred", pred}});
      lineitem = filter(std::move(lineitem), "l_filter", "pred", {"l_orderkey", "l_shipmode"});
   }
   // 2. Their orders. The hash table is on orders: the join needs a unique build key.
   auto orders = scan(schema, "orders", {"o_orderkey", "o_orderpriority"}, "scan_orders");
   auto res = join(std::move(orders), std::move(lineitem), "o_l_join", {"o_orderkey"}, {"o_orderpriority"}, {"l_orderkey"}, {"l_shipmode"});
   // 3. CASE WHEN as 0 / 1 and its complement.
   {
      Exprs e(res);
      Node* high = e.cast(t_i4, e.strIn(e.col("o_orderpriority"), {"1-URGENT", "2-HIGH"}));
      Node* low = e.constOp(Type::Subtract, IR::SI<4>::build(1), high);
      res = e.attach(std::move(res), "case_expr", {{"high", high}, {"low", low}});
   }
   res = aggregate(std::move(res), "agg", {"l_shipmode"}, {{"high_line_count", "high", Agg::Sum}, {"low_line_count", "low", Agg::Sum}});
   return print(std::move(res), {"l_shipmode", "high_line_count", "low_line_count"});
}

std::unique_ptr<Print> q17(const Schema& schema) {
   // 1. The subquery: 0.2 * avg(l_quantity) per part of the brand and container.
   auto avg = aggregate(q17PartLineitem(schema, "_1", {"l_quantity"}), "agg_part", {"l_partkey"}, {{"avg_quantity", "l_quantity", Agg::Avg}});
   {
      Exprs e(avg);
      avg = e.attach(std::move(avg), "limit_expr", {{"quantity_limit", e.constOp(Type::Multiply, IR::F8::build(0.2), e.col("avg_quantity"))}});
   }
   avg = renamed(std::move(avg), "l_partkey", "avg_partkey");
   // 2. The lineitems of these parts below the limit of their part.
   auto res = join(std::move(avg), q17PartLineitem(schema, "_2", {"l_quantity", "l_extendedprice"}), "avg_l_join", {"avg_partkey"}, {"quantity_limit"}, {"l_partkey"}, {"l_quantity", "l_extendedprice"});
   {
      Exprs e(res);
      res = e.attach(std::move(res), "l_filter_expr", {{"pred", e.op(Type::Less, e.col("l_quantity"), e.col("quantity_limit"))}});
      res = filter(std::move(res), "l_filter", "pred", {"l_extendedprice"});
   }
   res = aggregate(std::move(res), "agg", {}, {{"sum_price", "l_extendedprice", Agg::Sum}});
   // 3. sum / 7.0.
   Exprs e(res);
   Node* seven = constantColumn(e, 7, "sum_price");
   res = e.attach(std::move(res), "avg_yearly_expr", {{"avg_yearly", e.op(Type::Divide, e.col("sum_price"), seven)}});
   return print(std::move(res), {"avg_yearly"});
}

}
