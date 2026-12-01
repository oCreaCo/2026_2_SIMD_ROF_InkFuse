#include "exec/Calibration.h"
#include "algebra/Aggregation.h"
#include "algebra/ExpressionOp.h"
#include "algebra/Filter.h"
#include "algebra/Join.h"
#include "algebra/TableScan.h"
#include "codegen/Value.h"
#include <cstring>
#include <numeric>
#include <random>

namespace inkfuse {

namespace {

using Type = ExpressionOp::ComputeNode::Type;
using Node = ExpressionOp::Node;
using Opcode = AggregateFunctions::Opcode;

const auto t_i4 = IR::SignedInt::build(4);
const auto t_f8 = IR::Float::build(8);
const auto t_char = IR::Char::build();
const auto t_date = IR::Date::build();

const std::vector<std::string> strings = {"AIR", "RAIL", "TRUCK", "REG AIR", "DELIVER IN PERSON", "COLLECT COD", "TAKE BACK RETURN", "NONE OF THE LISTED MODES"};

/// Attach a column of `rows` values `value(row)`. The loader of the storage layer parses text; this writes the
/// values.
template <class T, class F>
void fill(StoredRelation& rel, const std::string& name, const IR::TypeArc& type, size_t rows, F&& value) {
   auto& storage = rel.attachPODColumn(name, type).getStorage();
   storage.resize(rows * sizeof(T));
   for (size_t row = 0; row < rows; ++row) {
      const T v = value(row);
      std::memcpy(storage.data() + row * sizeof(T), &v, sizeof(T));
   }
}

/// The nodes of one expression operator.
struct Nodes {
   std::vector<ExpressionOp::NodePtr> nodes;
   Node* ref(const IU* iu) { return nodes.emplace_back(std::make_unique<ExpressionOp::IURefNode>(iu)).get(); }
   Node* op(Type code, Node* a, Node* b) {
      return nodes.emplace_back(std::make_unique<ExpressionOp::ComputeNode>(code, std::vector<Node*>{a, b})).get();
   }
   Node* op(Type code, IR::ValuePtr constant, Node* a) {
      return nodes.emplace_back(std::make_unique<ExpressionOp::ComputeNode>(code, std::move(constant), a)).get();
   }
};

/// A plan under construction: the operator on top and the columns it and the operators below provide.
struct Builder {
   RelAlgOpPtr op;
   std::vector<const IU*> cols;

   static Builder scan(const Schema& schema, const std::string& table, std::vector<std::string> columns) {
      Builder builder;
      builder.op = TableScan::build(*schema.at(table), std::move(columns), "scan_" + table);
      builder.cols = builder.op->getOutput();
      return builder;
   }

   /// Expressions over the columns: `make` returns the output nodes. Their columns are appended to `cols`.
   Builder& expr(const std::function<std::vector<Node*>(Nodes&, const std::vector<const IU*>&)>& make) {
      Nodes nodes;
      std::vector<Node*> out = make(nodes, cols);
      op = ExpressionOp::build(children(), "expr", std::move(out), std::move(nodes.nodes));
      cols.insert(cols.end(), op->getOutput().begin(), op->getOutput().end());
      return *this;
   }

   /// Filter on `condition`; only the columns `keep` stay.
   Builder& filter(const IU* condition, std::vector<const IU*> keep) {
      op = Filter::build(children(), "filter", std::move(keep), *condition);
      cols = op->getOutput();
      return *this;
   }

   /// A filter that passes every row and keeps every column (`column` never has the value `absent`). The operators
   /// behind it find the rows in the cache, as behind the filter of a real pipeline.
   Builder& passAll(size_t column, IR::ValuePtr absent) {
      const std::vector<const IU*> keep = cols;
      expr([&](Nodes& nodes, const std::vector<const IU*>& cols) {
         return std::vector<Node*>{nodes.op(Type::Neq, std::move(absent), nodes.ref(cols[column]))};
      });
      return filter(cols.back(), keep);
   }

   /// Aggregation; the columns are the keys, then the aggregates.
   Builder& agg(std::vector<const IU*> keys, const std::vector<std::pair<const IU*, Opcode>>& aggregates) {
      std::vector<AggregateFunctions::Description> descriptions;
      for (const auto& [iu, code] : aggregates) {
         descriptions.push_back({*iu, code});
      }
      op = Aggregation::build(children(), "agg", std::move(keys), std::move(descriptions));
      cols = op->getOutput();
      return *this;
   }

   /// Primary key join of `build` (keys, then payload) with `probe`; the columns are the build keys, the build
   /// payload, the probe keys (not for a semi join) and the probe payload.
   static Builder join(Builder build, Builder probe, std::vector<const IU*> keys_build, std::vector<const IU*> payload_build, std::vector<const IU*> keys_probe, std::vector<const IU*> payload_probe, JoinType type) {
      std::vector<RelAlgOpPtr> children;
      children.push_back(std::move(build.op));
      children.push_back(std::move(probe.op));
      Builder builder;
      builder.op = Join::build(std::move(children), "join", std::move(keys_build), std::move(payload_build), std::move(keys_probe), std::move(payload_probe), type, true);
      builder.cols = builder.op->getOutput();
      return builder;
   }

   std::unique_ptr<Print> print() {
      std::vector<std::string> names;
      for (size_t k = 0; k < cols.size(); ++k) {
         names.push_back("c" + std::to_string(k));
      }
      return Print::build(children(), cols, std::move(names));
   }

   private:
   std::vector<RelAlgOpPtr> children() {
      std::vector<RelAlgOpPtr> result;
      result.push_back(std::move(op));
      return result;
   }
};

/// A numeric column type of `fact`: two columns of it and its constants.
struct ValueType {
   std::string name;
   std::string col_0;
   std::string col_1;
   std::function<IR::ValuePtr(int)> constant;
};

const std::vector<ValueType> value_types = {
   {"i4", "i0", "i1", [](int v) { return IR::SI<4>::build(v); }},
   {"f8", "f0", "f1", [](int v) { return IR::F8::build(v); }},
   {"date", "d0", "d1", [](int v) { return IR::DateVal::build(v); }},
};

const std::vector<std::pair<std::string, Type>> comparisons = {
   {"eq", Type::Eq}, {"neq", Type::Neq}, {"lt", Type::Less}, {"le", Type::LessEqual}, {"gt", Type::Greater}, {"ge", Type::GreaterEqual}};
const std::vector<std::pair<std::string, Type>> arithmetic = {
   {"add", Type::Add}, {"sub", Type::Subtract}, {"mul", Type::Multiply}, {"div", Type::Divide}};

/// scan -> condition(columns) and condition(columns) -> filter -> sum of f2.
/// The condition is evaluated twice: its second instance finds the rows in the cache.
CalibrationPlan filterPlan(std::string name, std::vector<std::string> columns, std::function<Node*(Nodes&, const std::vector<const IU*>&)> condition) {
   columns.push_back("f2");
   return {std::move(name), [columns, condition](const Schema& schema) {
              auto plan = Builder::scan(schema, "fact", columns);
              const IU* sum = plan.cols.back();
              plan.expr([&](Nodes& nodes, const std::vector<const IU*>& cols) {
                 Node* first = condition(nodes, cols);
                 return std::vector<Node*>{nodes.op(Type::And, first, condition(nodes, cols))};
              });
              plan.filter(plan.cols.back(), {sum});
              plan.agg({}, {{plan.cols[0], Opcode::Sum}});
              return plan.print();
           }};
}

/// scan -> value(columns), twice -> sum of both. The second instance finds the rows in the cache.
CalibrationPlan sumPlan(std::string name, std::vector<std::string> columns, std::function<Node*(Nodes&, const std::vector<const IU*>&)> value) {
   return {std::move(name), [columns, value](const Schema& schema) {
              auto plan = Builder::scan(schema, "fact", columns);
              plan.expr([&](Nodes& nodes, const std::vector<const IU*>& cols) {
                 Node* first = value(nodes, cols);
                 return std::vector<Node*>{first, value(nodes, cols)};
              });
              plan.agg({}, {{plan.cols[plan.cols.size() - 2], Opcode::Sum}, {plan.cols.back(), Opcode::Sum}});
              return plan.print();
           }};
}

/// scan -> filter (passes all) -> aggregation by `keys` (count; sum and average of f0 .. f<values - 1>)
/// -> aggregation over the groups.
CalibrationPlan aggPlan(std::string name, std::vector<std::string> keys, size_t values = 1) {
   return {std::move(name), [keys, values](const Schema& schema) {
              auto columns = keys;
              for (size_t k = 0; k < values; ++k) {
                 columns.push_back("f" + std::to_string(k));
              }
              auto plan = Builder::scan(schema, "fact", columns);
              plan.passAll(keys.size(), IR::F8::build(-1.0));
              std::vector<std::pair<const IU*, Opcode>> aggregates{{plan.cols[keys.size()], Opcode::Count}};
              for (size_t k = 0; k < values; ++k) {
                 aggregates.emplace_back(plan.cols[keys.size() + k], Opcode::Sum);
                 aggregates.emplace_back(plan.cols[keys.size() + k], Opcode::Avg);
              }
              plan.agg(std::vector<const IU*>(plan.cols.begin(), plan.cols.begin() + keys.size()), aggregates);
              // Reads every group: its keys and its aggregates.
              std::vector<std::pair<const IU*, Opcode>> over_groups;
              for (size_t k = 0; k < keys.size(); ++k) {
                 over_groups.emplace_back(plan.cols[k], Opcode::Count);
              }
              for (size_t k = keys.size(); k < plan.cols.size(); ++k) {
                 over_groups.emplace_back(plan.cols[k], Opcode::Sum);
              }
              plan.agg({}, over_groups);
              return plan.print();
           }};
}

/// fact joined with dim<bits> on its foreign key -> sum of (dimension payload * f0), or the count of the matched
/// dimension rows for a semi join.
/// `miss`: the probe key is shifted out of the dimension's keys, no row finds a partner.
CalibrationPlan joinPlan(std::string name, size_t bits, JoinType type, bool miss = false) {
   return {std::move(name), [bits, type, miss](const Schema& schema) {
              auto build = Builder::scan(schema, "dim" + std::to_string(bits), {"key", "pay"});
              const bool semi = type == JoinType::LeftSemi;
              auto probe = Builder::scan(schema, "fact", semi ? std::vector<std::string>{"k" + std::to_string(bits)} : std::vector<std::string>{"k" + std::to_string(bits), "f0"});
              build.passAll(0, IR::SI<4>::build(-1));
              probe.passAll(0, IR::SI<4>::build(-1));
              const std::vector<const IU*> build_cols = build.cols;
              std::vector<const IU*> probe_cols = probe.cols;
              if (miss) {
                 probe.expr([bits](Nodes& nodes, const std::vector<const IU*>& cols) {
                    return std::vector<Node*>{nodes.op(Type::Add, IR::SI<4>::build(1 << bits), nodes.ref(cols[0]))};
                 });
                 probe_cols[0] = probe.cols.back();
              }
              auto plan = Builder::join(std::move(build), std::move(probe), {build_cols[0]}, {build_cols[1]}, {probe_cols[0]}, semi ? std::vector<const IU*>{} : std::vector<const IU*>{probe_cols[1]}, type);
              if (semi) {
                 plan.agg({}, {{plan.cols[1], Opcode::Sum}});
              } else {
                 plan.expr([](Nodes& nodes, const std::vector<const IU*>& cols) {
                    return std::vector<Node*>{nodes.op(Type::Multiply, nodes.ref(cols[1]), nodes.ref(cols[3]))};
                 });
                 plan.agg({}, {{plan.cols.back(), Opcode::Sum}});
              }
              return plan.print();
           }};
}

}

Schema calibrationSchema(size_t rows) {
   Schema schema;
   std::mt19937_64 gen(42);
   // Uniform in [0, bound[.
   auto below = [&](uint64_t bound) { return static_cast<int32_t>((static_cast<unsigned __int128>(gen()) * bound) >> 64); };
   auto value = [&]() { return 1 + below(calibration_domain); };

   auto fact = std::make_unique<StoredRelation>();
   for (const std::string name : {"i0", "i1", "i2", "i3"}) {
      fill<int32_t>(*fact, name, t_i4, rows, [&](size_t) { return value(); });
   }
   for (const std::string name : {"f0", "f1", "f2", "f3"}) {
      fill<double>(*fact, name, t_f8, rows, [&](size_t) { return static_cast<double>(value()); });
   }
   for (const std::string name : {"d0", "d1", "d2", "d3"}) {
      fill<int32_t>(*fact, name, t_date, rows, [&](size_t) { return value(); });
   }
   for (const std::string name : {"c0", "c1"}) {
      fill<char>(*fact, name, t_char, rows, [&](size_t) { return static_cast<char>('A' + below(2)); });
   }
   auto& s0 = fact->attachStringColumn("s0");
   for (size_t row = 0; row < rows; ++row) {
      const std::string& str = strings[below(strings.size())];
      s0.loadValue(str.data(), str.size());
   }
   for (const size_t bits : calibration_group_bits) {
      fill<int32_t>(*fact, "g" + std::to_string(bits), t_i4, rows, [&](size_t) { return below(1ull << bits); });
   }
   for (const size_t bits : calibration_dim_bits) {
      const std::string dim_name = "dim" + std::to_string(bits);
      const uint64_t dim_rows = calibrationDimRows(bits);
      fill<int32_t>(*fact, "k" + std::to_string(bits), t_i4, rows, [&](size_t) { return below(dim_rows); });
      fact->foreign_keys.push_back({{"k" + std::to_string(bits)}, dim_name, {"key"}});

      auto dim = std::make_unique<StoredRelation>();
      std::vector<int32_t> keys(dim_rows);
      std::iota(keys.begin(), keys.end(), 0);
      std::shuffle(keys.begin(), keys.end(), gen);
      fill<int32_t>(*dim, "key", t_i4, keys.size(), [&](size_t row) { return keys[row]; });
      fill<double>(*dim, "pay", t_f8, keys.size(), [&](size_t) { return static_cast<double>(value()); });
      fill<int32_t>(*dim, "tag", t_i4, keys.size(), [&](size_t) { return value(); });
      schema.emplace(dim_name, std::move(dim));
   }
   schema.emplace("fact", std::move(fact));
   return schema;
}

std::vector<CalibrationPlan> calibrationPlans() {
   std::vector<CalibrationPlan> plans;
   const int half = calibration_domain / 2;
   for (const auto& type : value_types) {
      for (const auto& comparison : comparisons) {
         // (No structured binding: clang-14 cannot capture one in a lambda.)
         const std::string& op_name = comparison.first;
         const Type code = comparison.second;
         plans.push_back(filterPlan("rcmp_" + type.name + "_" + op_name, {type.col_0}, [type, code](Nodes& nodes, const std::vector<const IU*>& cols) {
            return nodes.op(code, type.constant(half), nodes.ref(cols[0]));
         }));
         plans.push_back(filterPlan("ccmp_" + type.name + "_" + op_name, {type.col_0, type.col_1}, [code](Nodes& nodes, const std::vector<const IU*>& cols) {
            return nodes.op(code, nodes.ref(cols[0]), nodes.ref(cols[1]));
         }));
      }
      if (type.name == "date") {
         continue;
      }
      for (const auto& operation : arithmetic) {
         const std::string& op_name = operation.first;
         const Type code = operation.second;
         plans.push_back(sumPlan("rarith_" + type.name + "_" + op_name, {type.col_0}, [type, code](Nodes& nodes, const std::vector<const IU*>& cols) {
            return nodes.op(code, type.constant(3), nodes.ref(cols[0]));
         }));
         plans.push_back(sumPlan("carith_" + type.name + "_" + op_name, {type.col_0, type.col_1}, [code](Nodes& nodes, const std::vector<const IU*>& cols) {
            return nodes.op(code, nodes.ref(cols[0]), nodes.ref(cols[1]));
         }));
      }
   }
   for (const auto& logic : std::vector<std::pair<std::string, Type>>{{"and", Type::And}, {"or", Type::Or}}) {
      const std::string& op_name = logic.first;
      const Type code = logic.second;
      plans.push_back(filterPlan("logic_" + op_name, {"i0", "i1"}, [code, half](Nodes& nodes, const std::vector<const IU*>& cols) {
         return nodes.op(code, nodes.op(Type::Less, IR::SI<4>::build(half), nodes.ref(cols[0])), nodes.op(Type::Less, IR::SI<4>::build(half), nodes.ref(cols[1])));
      }));
   }
   // Filters by pass rate, passing a column of every type. The thresholds are symmetric: the set of pass rates
   // does not depend on the direction of the comparison.
   for (const int percent : {1, 5, 15, 30, 50, 70, 85, 95, 99}) {
      plans.push_back({"filter_" + std::to_string(percent), [percent](const Schema& schema) {
                          auto plan = Builder::scan(schema, "fact", {"i0", "i1", "f2", "d1", "c0", "s0"});
                          const std::vector<const IU*> keep(plan.cols.begin() + 1, plan.cols.end());
                          plan.expr([&](Nodes& nodes, const std::vector<const IU*>& cols) {
                             return std::vector<Node*>{nodes.op(Type::Greater, IR::SI<4>::build(1 + calibration_domain * percent / 100), nodes.ref(cols[0]))};
                          });
                          plan.filter(plan.cols.back(), keep);
                          plan.agg({}, {{plan.cols[0], Opcode::Sum}, {plan.cols[1], Opcode::Sum}, {plan.cols[2], Opcode::Count}, {plan.cols[3], Opcode::Count}, {plan.cols[4], Opcode::Count}});
                          return plan.print();
                       }});
   }
   plans.push_back(filterPlan("str_eq", {"s0"}, [](Nodes& nodes, const std::vector<const IU*>& cols) {
      return nodes.op(Type::StrEquals, IR::StringVal::build(strings[4]), nodes.ref(cols[0]));
   }));
   plans.push_back(filterPlan("str_in", {"s0"}, [](Nodes& nodes, const std::vector<const IU*>& cols) {
      return nodes.op(Type::InList, IR::StringList::build({strings[0], strings[3]}), nodes.ref(cols[0]));
   }));
   for (const size_t bits : calibration_dim_bits) {
      plans.push_back(joinPlan("join_" + std::to_string(bits), bits, JoinType::Inner));
      plans.push_back(joinPlan("semi_" + std::to_string(bits), bits, JoinType::LeftSemi));
      plans.push_back(joinPlan("joinmiss_" + std::to_string(bits), bits, JoinType::Inner, true));
      plans.push_back(joinPlan("semimiss_" + std::to_string(bits), bits, JoinType::LeftSemi, true));
   }
   for (const size_t bits : calibration_group_bits) {
      plans.push_back(aggPlan("agg_" + std::to_string(bits), {"g" + std::to_string(bits)}));
   }
   plans.push_back(aggPlan("agg_char", {"c0", "c1"}));
   // The same with more aggregates: the SIMD aggregation's code grows with groups x aggregate states.
   plans.push_back(aggPlan("agg_char_2", {"c0", "c1"}, 2));
   plans.push_back(aggPlan("agg_char_4", {"c0", "c1"}, 4));
   plans.push_back(aggPlan("agg_date", {"d0"}));
   plans.push_back(aggPlan("agg_str", {"s0"}));
   for (const size_t length : {4, 16, 64}) {
      plans.push_back(sumPlan("chain_" + std::to_string(length), {"f0"}, [length](Nodes& nodes, const std::vector<const IU*>& cols) {
         Node* node = nodes.ref(cols[0]);
         for (size_t k = 0; k < length; ++k) {
            node = nodes.op(Type::Add, IR::F8::build(1.0), node);
         }
         return node;
      }));
   }
   return plans;
}

}
