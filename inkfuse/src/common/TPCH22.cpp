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
//   aggregated first and joined back on its group key.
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
