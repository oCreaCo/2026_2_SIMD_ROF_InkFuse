#include "algebra/PlanEstimator.h"
#include "algebra/Aggregation.h"
#include "algebra/ExpressionOp.h"
#include "algebra/Filter.h"
#include "algebra/Join.h"
#include "algebra/TableScan.h"
#include "codegen/Value.h"
#include "storage/TableStatistics.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <deque>
#include <optional>

namespace inkfuse {

using Node = ExpressionOp::Node;
using ComputeNode = ExpressionOp::ComputeNode;
using IURefNode = ExpressionOp::IURefNode;
using ExprType = ComputeNode::Type;

struct PlanEstimator {
   using Numbers = std::vector<double>;
   using Strings = std::vector<std::string>;

   /// The sample rows an operator is evaluated on: the sample of a relation (`node` is its root), or the rows these
   /// reference through foreign keys (`node` is a reference below that root). Both have one position per sample row
   /// of the root relation.
   struct Context {
      const RelationSample* node = nullptr;
      /// Rows of the root relation per sample row.
      double scale = 0;
      /// Positions [k * run_length, (k + 1) * run_length[ are consecutive rows of the root relation.
      size_t run_length = 1;
   };

   /// The column of a sample an IU's values are read from.
   struct Lineage {
      const RelationSample* node = nullptr;
      size_t column = 0;
   };

   /// The output of an operator.
   struct Batch {
      /// Estimated rows.
      double rows = 0;
      /// With a sample: per position the probability that the row is in the output, and the values of the IUs.
      bool sampled = false;
      Numbers* weight = nullptr;
      /// A string IU has the indexes into its dictionary as values.
      std::unordered_map<const IU*, const Numbers*> numbers;
      std::unordered_map<const IU*, const Strings*> dictionaries;
      std::unordered_map<const IU*, Lineage> lineage;
      /// Term project (TPC-H 22 queries): upper bound of the distinct values of an IU that is the count or the
      /// integer sum of an aggregation.
      std::unordered_map<const IU*, double> value_bounds;

      /// `to` carries the values `from` has in `source`.
      void alias(const Batch& source, const IU* from, const IU* to) {
         if (auto it = source.numbers.find(from); it != source.numbers.end()) {
            const Numbers* values = it->second;
            numbers[to] = values;
         }
         if (auto it = source.dictionaries.find(from); it != source.dictionaries.end()) {
            const Strings* values = it->second;
            dictionaries[to] = values;
         }
         if (auto it = source.lineage.find(from); it != source.lineage.end()) {
            const Lineage values = it->second;
            lineage[to] = values;
         }
      }

      size_t size() const { return weight ? weight->size() : 0; }

      double weightSum() const {
         // Eight partial sums: one chain of additions would cost more than the vectorized loops around it.
         double sums[8] = {};
         const size_t n = size();
         const double* w = n ? weight->data() : nullptr;
         size_t k = 0;
         for (; k + 8 <= n; k += 8) {
            for (size_t j = 0; j < 8; ++j) {
               sums[j] += w[k + j];
            }
         }
         for (; k < n; ++k) {
            sums[0] += w[k];
         }
         return ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
      }

      /// Estimated rows of a sampled output. A sample cannot show less than about one row: when no sample row
      /// survives, the estimate stays at half a sample row instead of 0.
      double sampledRows(double scale) const { return scale * std::max(weightSum(), 0.5); }
   };

   PlanEstimates estimates;
   /// Buffers of computed values, kept across plans: a vector of the sample's size comes from mmap, and touching
   /// its fresh pages costs more than computing the values.
   static thread_local std::deque<Numbers> pool;
   size_t pool_used = 0;

   Numbers& buffer(size_t n) {
      if (pool_used == pool.size()) {
         pool.emplace_back();
      }
      Numbers& res = pool[pool_used++];
      res.resize(n);
      return res;
   }

   /// The expression node that computes an IU.
   std::unordered_map<const IU*, const ComputeNode*> compute_nodes;
   /// The output of a subtree on the sample of its own driving relation.
   std::unordered_map<const RelAlgOp*, Batch> root_batches;

   /// The scan whose rows drive the pipeline that produces the output of `op`.
   static const TableScan* drivingScan(const RelAlgOp& op) {
      const RelAlgOp* cur = &op;
      for (;;) {
         if (auto scan = dynamic_cast<const TableScan*>(cur)) {
            return scan;
         }
         if (cur->getChildren().empty()) {
            return nullptr;
         }
         // The probe side of a join.
         cur = (dynamic_cast<const Join*>(cur) ? cur->getChildren()[1] : cur->getChildren()[0]).get();
      }
   }

   static const RelationSample* rootSample(const StoredRelation& rel) {
      return rel.statistics ? &rel.statistics->sample : nullptr;
   }

   /// Evaluate `op` on the sample of its driving relation and record the estimates of its operators.
   const Batch& evalRoot(const RelAlgOp& op) {
      if (auto it = root_batches.find(&op); it != root_batches.end()) {
         return it->second;
      }
      Context ctx;
      const TableScan* scan = drivingScan(op);
      if (scan && scan->rel.statistics) {
         const auto& stats = *scan->rel.statistics;
         ctx.node = &stats.sample;
         ctx.scale = stats.sample.valid.empty() ? 0.0 : static_cast<double>(stats.rows) / static_cast<double>(stats.sample.valid.size());
         ctx.run_length = stats.run_length;
      }
      Batch batch = eval(op, ctx, true);
      return root_batches.emplace(&op, std::move(batch)).first->second;
   }

   Batch eval(const RelAlgOp& op, const Context& ctx, bool record) {
      if (auto scan = dynamic_cast<const TableScan*>(&op)) {
         return evalScan(*scan, ctx, record);
      }
      if (auto expr = dynamic_cast<const ExpressionOp*>(&op)) {
         Batch batch = eval(*expr->getChildren()[0], ctx, record);
         for (const auto& node : expr->nodes) {
            if (auto compute = dynamic_cast<const ComputeNode*>(node.get())) {
               compute_nodes[&compute->out] = compute;
            }
         }
         if (batch.sampled) {
            for (const Node* out : expr->out) {
               numbers(batch, *out);
            }
         }
         return batch;
      }
      if (auto filter = dynamic_cast<const Filter*>(&op)) {
         return evalFilter(*filter, ctx, record);
      }
      if (auto join = dynamic_cast<const Join*>(&op)) {
         return evalJoin(*join, ctx, record);
      }
      if (auto agg = dynamic_cast<const Aggregation*>(&op)) {
         return evalAggregation(*agg, ctx, record);
      }
      // Print and anything else with one input: the rows pass through.
      return op.getChildren().empty() ? Batch{} : eval(*op.getChildren()[0], ctx, record);
   }

   Batch evalScan(const TableScan& scan, const Context& ctx, bool record) {
      Batch batch;
      batch.rows = scan.rel.columnCount() ? static_cast<double>(scan.rel.getColumn(0).second.length()) : 0.0;
      if (record) {
         estimates[&scan] = OpEstimate{batch.rows, batch.rows, true};
      }
      if (!ctx.node || ctx.node->rel != &scan.rel) {
         return batch;
      }
      batch.sampled = true;
      batch.weight = &buffer(ctx.node->valid.size());
      std::copy(ctx.node->valid.begin(), ctx.node->valid.end(), batch.weight->begin());
      for (const auto& [name, iu] : scan.cols) {
         const size_t column = scan.rel.getColumnId(name);
         const auto& values = ctx.node->columns[column];
         batch.numbers[&iu] = &values.numbers;
         if (dynamic_cast<const IR::String*>(iu.type.get())) {
            batch.dictionaries[&iu] = &values.dictionary;
         }
         batch.lineage[&iu] = Lineage{ctx.node, column};
      }
      return batch;
   }

   /// A constant of an expression as a number.
   static std::optional<double> constant(IR::Value& value) {
      const auto type = value.getType();
      const void* raw = value.rawData();
      const size_t width = type->numBytes();
      if (dynamic_cast<const IR::Float*>(type.get())) {
         return width == 4 ? static_cast<double>(*static_cast<const float*>(raw)) : *static_cast<const double*>(raw);
      }
      const bool is_signed = dynamic_cast<const IR::SignedInt*>(type.get()) || dynamic_cast<const IR::Date*>(type.get()) || dynamic_cast<const IR::Char*>(type.get());
      if (!is_signed && !dynamic_cast<const IR::UnsignedInt*>(type.get()) && !dynamic_cast<const IR::Bool*>(type.get())) {
         return std::nullopt;
      }
      uint64_t bits = 0;
      std::memcpy(&bits, raw, width);
      if (is_signed && width < 8) {
         // Sign extend.
         const unsigned shift = 64 - 8 * static_cast<unsigned>(width);
         return static_cast<double>(static_cast<int64_t>(bits << shift) >> shift);
      }
      return is_signed ? static_cast<double>(static_cast<int64_t>(bits)) : static_cast<double>(bits);
   }

   /// Run `loop` with the function of a binary expression. `loop` is instantiated per function, so its loop over
   /// the sample is a plain loop the compiler vectorizes. False for expressions without a numeric function.
   template <typename Loop>
   static bool withFunction(ExprType code, Loop&& loop) {
      switch (code) {
         case ExprType::Add: loop([](double a, double b) { return a + b; }); return true;
         case ExprType::Subtract: loop([](double a, double b) { return a - b; }); return true;
         case ExprType::Multiply: loop([](double a, double b) { return a * b; }); return true;
         case ExprType::Divide: loop([](double a, double b) { return a / b; }); return true;
         case ExprType::Eq: loop([](double a, double b) { return static_cast<double>(a == b); }); return true;
         case ExprType::Neq: loop([](double a, double b) { return static_cast<double>(a != b); }); return true;
         case ExprType::Less: loop([](double a, double b) { return static_cast<double>(a < b); }); return true;
         case ExprType::LessEqual: loop([](double a, double b) { return static_cast<double>(a <= b); }); return true;
         case ExprType::Greater: loop([](double a, double b) { return static_cast<double>(a > b); }); return true;
         case ExprType::GreaterEqual: loop([](double a, double b) { return static_cast<double>(a >= b); }); return true;
         case ExprType::And: loop([](double a, double b) { return static_cast<double>((a != 0) & (b != 0)); }); return true;
         case ExprType::Or: loop([](double a, double b) { return static_cast<double>((a != 0) | (b != 0)); }); return true;
         default: return false;
      }
   }

   /// SQL LIKE on the pieces of a pattern between its % wildcards (like_pattern of the generated code).
   static bool likePattern(const std::vector<std::string>& pieces, const std::string& arg) {
      if (pieces.size() == 1) {
         return arg == pieces[0];
      }
      if (arg.compare(0, pieces[0].size(), pieces[0]) != 0) {
         return false;
      }
      size_t pos = pieces[0].size();
      for (size_t i = 1; i + 1 < pieces.size(); ++i) {
         pos = arg.find(pieces[i], pos);
         if (pos == std::string::npos) {
            return false;
         }
         pos += pieces[i].size();
      }
      const std::string& last = pieces.back();
      return arg.size() - pos >= last.size() && arg.compare(arg.size() - last.size(), last.size(), last) == 0;
   }

   /// A part of a date, 0 year, 1 month, 2 day (date_part of the generated code).
   static double datePart(int32_t part, int32_t days) {
      const int32_t z = days + 719468;
      const int32_t era = (z >= 0 ? z : z - 146096) / 146097;
      const int32_t doe = z - era * 146097;
      const int32_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
      const int32_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
      const int32_t mp = (5 * doy + 2) / 153;
      const int32_t month = mp < 10 ? mp + 3 : mp - 9;
      if (part == 0) {
         return yoe + era * 400 + (month <= 2);
      }
      return part == 1 ? month : doy - (153 * mp + 2) / 5 + 1;
   }

   /// The values of an expression node on the sample, nullptr if it cannot be evaluated.
   const Numbers* numbers(Batch& batch, const Node& node) {
      if (auto ref = dynamic_cast<const IURefNode*>(&node)) {
         auto it = batch.numbers.find(ref->child);
         return it == batch.numbers.end() ? nullptr : it->second;
      }
      const auto& compute = static_cast<const ComputeNode&>(node);
      if (auto it = batch.numbers.find(&compute.out); it != batch.numbers.end()) {
         return it->second;
      }
      const Numbers* res = computeNumbers(batch, compute);
      if (res) {
         batch.numbers[&compute.out] = res;
      }
      return res;
   }

   const Numbers* computeNumbers(Batch& batch, const ComputeNode& node) {
      const size_t n = batch.size();
      const bool pattern = node.code == ExprType::Like || node.code == ExprType::NotLike || node.code == ExprType::PrefixInList || node.code == ExprType::PrefixToInt;
      if (node.code == ExprType::StrEquals || node.code == ExprType::InList || pattern) {
         // A string against a constant or a list of constants: once per string of the dictionary.
         auto ref = dynamic_cast<const IURefNode*>(node.children[0]);
         auto dictionary = ref ? batch.dictionaries.find(ref->child) : batch.dictionaries.end();
         if (dictionary == batch.dictionaries.end() || !node.opt_runtime_param) {
            return nullptr;
         }
         const Strings& strings = *dictionary->second;
         std::vector<double> match(strings.size() + 1, 0.0);
         if (auto single = dynamic_cast<const IR::StringVal*>(node.opt_runtime_param->get())) {
            for (size_t d = 0; d < strings.size(); ++d) {
               match[d] = strings[d] == single->value;
            }
         } else if (auto list = dynamic_cast<const IR::StringList*>(node.opt_runtime_param->get()); list && node.code == ExprType::InList) {
            for (size_t d = 0; d < strings.size(); ++d) {
               match[d] = std::find(list->strings.begin(), list->strings.end(), strings[d]) != list->strings.end();
            }
         } else if (list && (node.code == ExprType::Like || node.code == ExprType::NotLike)) {
            for (size_t d = 0; d < strings.size(); ++d) {
               match[d] = likePattern(list->strings, strings[d]) == (node.code == ExprType::Like);
            }
         } else if (list && node.code == ExprType::PrefixInList) {
            for (size_t d = 0; d < strings.size(); ++d) {
               match[d] = std::any_of(list->strings.begin(), list->strings.end(), [&](const std::string& prefix) { return strings[d].compare(0, prefix.size(), prefix) == 0; });
            }
         } else if (const auto length = node.code == ExprType::PrefixToInt ? constant(**node.opt_runtime_param) : std::nullopt) {
            // The integer in front of the string.
            for (size_t d = 0; d < strings.size(); ++d) {
               double value = 0;
               for (size_t c = 0; c < static_cast<size_t>(*length) && c < strings[d].size() && std::isdigit(static_cast<unsigned char>(strings[d][c])); ++c) {
                  value = 10 * value + (strings[d][c] - '0');
               }
               match[d] = value;
            }
         } else {
            return nullptr;
         }
         const Numbers& codes = *batch.numbers.at(ref->child);
         Numbers& res = buffer(n);
         for (size_t k = 0; k < n; ++k) {
            res[k] = match[static_cast<size_t>(codes[k])];
         }
         return &res;
      }
      if (node.code == ExprType::Cast) {
         const Numbers* child = numbers(batch, *node.children[0]);
         const IR::Type* to = node.out.type.get();
         if (!child || dynamic_cast<const IR::Float*>(to)) {
            return child;
         }
         Numbers& res = buffer(n);
         for (size_t k = 0; k < n; ++k) {
            res[k] = std::trunc((*child)[k]);
         }
         return &res;
      }
      for (const Node* child : node.children) {
         // Numeric functions do not apply to dictionary indexes.
         auto ref = dynamic_cast<const IURefNode*>(child);
         if (ref && batch.dictionaries.count(ref->child)) {
            return nullptr;
         }
      }
      if (node.opt_runtime_param) {
         // The constant is the first operand (RuntimeExpressionSubop).
         const auto first = constant(**node.opt_runtime_param);
         const Numbers* second = numbers(batch, *node.children[0]);
         if (first && node.code == ExprType::Constant) {
            // Term project (TPC-H 22 queries): the constant itself, whatever the operand holds.
            Numbers& res = buffer(n);
            std::fill(res.begin(), res.end(), *first);
            return &res;
         }
         if (!first || !second) {
            return nullptr;
         }
         Numbers& res = buffer(n);
         const double a = *first;
         const double* b = second->data();
         if (node.code == ExprType::DatePart) {
            for (size_t k = 0; k < n; ++k) {
               res[k] = datePart(static_cast<int32_t>(a), static_cast<int32_t>(b[k]));
            }
            return &res;
         }
         const bool known = withFunction(node.code, [&](auto fct) {
            for (size_t k = 0; k < n; ++k) {
               res[k] = fct(a, b[k]);
            }
         });
         return known ? &res : nullptr;
      }
      if (node.children.size() != 2) {
         return nullptr;
      }
      const Numbers* first = numbers(batch, *node.children[0]);
      const Numbers* second = numbers(batch, *node.children[1]);
      if (!first || !second) {
         return nullptr;
      }
      Numbers& res = buffer(n);
      const double* a = first->data();
      const double* b = second->data();
      const bool known = withFunction(node.code, [&](auto fct) {
         for (size_t k = 0; k < n; ++k) {
            res[k] = fct(a[k], b[k]);
         }
      });
      return known ? &res : nullptr;
   }

   /// Is `node` a bound of an integer or date column against a constant? Returns the column and whether it is
   /// a lower bound.
   static std::optional<std::pair<const IU*, bool>> rangeBound(const Node& node) {
      auto compute = dynamic_cast<const ComputeNode*>(&node);
      if (!compute || !compute->opt_runtime_param) {
         return std::nullopt;
      }
      auto ref = dynamic_cast<const IURefNode*>(compute->children[0]);
      if (!ref) {
         return std::nullopt;
      }
      const IR::Type* type = ref->child->type.get();
      if (!dynamic_cast<const IR::SignedInt*>(type) && !dynamic_cast<const IR::UnsignedInt*>(type) && !dynamic_cast<const IR::Date*>(type)) {
         return std::nullopt;
      }
      // constant < column, constant <= column: a lower bound of the column.
      switch (compute->code) {
         case ExprType::Less:
         case ExprType::LessEqual:
            return std::make_pair(ref->child, true);
         case ExprType::Greater:
         case ExprType::GreaterEqual:
            return std::make_pair(ref->child, false);
         default:
            return std::nullopt;
      }
   }

   /// Rows that reach a branch and what it does with them.
   struct BranchCounts {
      size_t reaching = 0;
      size_t passing = 0;
      /// Reaching rows with a previous reaching row in the same run, and those whose outcome differs from it.
      size_t pairs = 0;
      size_t changes = 0;

      double pass() const { return reaching ? static_cast<double>(passing) / static_cast<double>(reaching) : 0.0; }
      /// No two reaching rows in one run: independent outcomes.
      double transitions() const { return pairs ? static_cast<double>(changes) / static_cast<double>(pairs) : 2 * pass() * (1 - pass()); }
   };

   /// Count the outcomes of a branch over the rows with `reach` > 0 (counted in rows: the rows in front of a filter
   /// have weight 0 or 1). `advance`: afterwards only the passing rows reach.
   /// Without data dependent branches: on a predicate that half of the rows pass, a branch per row would cost
   /// more than the rest of the estimation.
   static BranchCounts countBranch(double* reach, const double* outcome, size_t n, size_t run_length, bool advance) {
      BranchCounts counts;
      for (size_t run = 0; run < n; run += run_length) {
         // Consecutive rows of the relation: compare every reaching row with the previous reaching one.
         size_t has_previous = 0;
         size_t previous = 0;
         const size_t end = std::min(n, run + run_length);
         for (size_t k = run; k < end; ++k) {
            const size_t reaches = reach[k] > 0;
            const size_t passes = outcome[k] != 0;
            counts.reaching += reaches;
            counts.passing += reaches & passes;
            counts.pairs += reaches & has_previous;
            counts.changes += reaches & has_previous & (passes ^ previous);
            previous = reaches ? passes : previous;
            has_previous |= reaches;
         }
         if (advance) {
            for (size_t k = run; k < end; ++k) {
               reach[k] *= static_cast<double>(outcome[k] != 0);
            }
         }
      }
      return counts;
   }

   void conjuncts(const Node& node, std::vector<const Node*>& out) {
      auto compute = dynamic_cast<const ComputeNode*>(&node);
      if (compute && compute->code == ExprType::And && !compute->opt_runtime_param) {
         conjuncts(*compute->children[0], out);
         conjuncts(*compute->children[1], out);
      } else {
         out.push_back(&node);
      }
   }

   /// The branches of the fused loop of a filter on `filter_iu` (see OpEstimate::branches). Empty if a conjunct
   /// cannot be evaluated.
   std::vector<OpEstimate::Branch> branches(Batch& batch, const IU& filter_iu, const Context& ctx) {
      auto root = compute_nodes.find(&filter_iu);
      if (root == compute_nodes.end()) {
         return {};
      }
      std::vector<const Node*> leaves;
      conjuncts(*root->second, leaves);
      // The outcome vectors of every branch.
      std::vector<std::vector<const Numbers*>> parts;
      std::optional<std::pair<const IU*, bool>> last_bound;
      for (const Node* leaf : leaves) {
         const Numbers* outcome = numbers(batch, *leaf);
         if (!outcome) {
            return {};
         }
         const auto bound = rangeBound(*leaf);
         if (bound && last_bound && bound->first == last_bound->first && bound->second != last_bound->second) {
            // The other bound of the previous branch's column: one range branch.
            parts.back().push_back(outcome);
            last_bound.reset();
         } else {
            parts.push_back({outcome});
            last_bound = bound;
         }
      }
      const size_t n = batch.size();
      Numbers& reach = buffer(n);
      reach = *batch.weight;
      Numbers& outcome = buffer(n);
      size_t input = 0;
      for (size_t k = 0; k < n; ++k) {
         input += reach[k] > 0;
      }
      std::vector<OpEstimate::Branch> res;
      for (const auto& part : parts) {
         std::fill(outcome.begin(), outcome.end(), 1.0);
         for (const Numbers* values : part) {
            const double* v = values->data();
            for (size_t k = 0; k < n; ++k) {
               outcome[k] = static_cast<double>((outcome[k] != 0) & (v[k] != 0));
            }
         }
         const BranchCounts counts = countBranch(reach.data(), outcome.data(), n, ctx.run_length, true);
         res.push_back({input > 0 ? static_cast<double>(counts.reaching) / static_cast<double>(input) : 0.0, counts.pass(), counts.transitions()});
      }
      return res;
   }

   Batch evalFilter(const Filter& filter, const Context& ctx, bool record) {
      Batch batch = eval(*filter.getChildren()[0], ctx, record);
      OpEstimate est;
      est.rows_in = batch.rows;
      auto cond = batch.numbers.find(&filter.filter_iu);
      if (batch.sampled && cond != batch.numbers.end()) {
         if (record) {
            est.branches = branches(batch, filter.filter_iu, ctx);
            est.transitions = countBranch(batch.weight->data(), cond->second->data(), batch.size(), ctx.run_length, false).transitions();
         }
         const double* passes = cond->second->data();
         double* weight = batch.weight->data();
         for (size_t k = 0; k < batch.size(); ++k) {
            weight[k] *= static_cast<double>(passes[k] != 0);
         }
         batch.rows = batch.sampledRows(ctx.scale);
         est.known = true;
      }
      est.rows_out = batch.rows;
      for (size_t k = 0; k < filter.redefined.size(); ++k) {
         batch.alias(batch, filter.to_redefine[k], &filter.redefined[k]);
      }
      if (record) {
         estimates[&filter] = std::move(est);
      }
      return batch;
   }

   static double distinct(const Lineage& lineage) {
      return lineage.node->rel->statistics->distinct[lineage.column];
   }

   /// If the probe keys of the join contain a foreign key to the driving relation of the build side: the sample of
   /// the referenced rows, and the keys the foreign key covers.
   const RelationSample* referencedSample(const Join& join, const Batch& probe, const Batch& build_root, std::vector<bool>& covered) {
      const TableScan* build_scan = drivingScan(*join.getChildren()[0]);
      const RelationSample* build_node = build_scan ? rootSample(build_scan->rel) : nullptr;
      if (!build_node) {
         return nullptr;
      }
      for (size_t j = 0; j < join.keys_right.size(); ++j) {
         auto probe_key = probe.lineage.find(join.keys_right[j]);
         if (probe_key == probe.lineage.end()) {
            continue;
         }
         const RelationSample* node = probe_key->second.node;
         const auto& fks = node->rel->foreign_keys;
         for (size_t f = 0; f < fks.size(); ++f) {
            const RelationSample* target = node->references[f].get();
            if (!target || target->rel != build_node->rel) {
               continue;
            }
            // Every column of the foreign key is a probe key whose build key is the referenced column.
            std::vector<bool> used(join.keys_right.size(), false);
            bool all = true;
            for (size_t c = 0; c < fks[f].columns.size() && all; ++c) {
               const size_t column = node->rel->getColumnId(fks[f].columns[c]);
               const size_t ref_column = build_node->rel->getColumnId(fks[f].ref_columns[c]);
               bool found = false;
               for (size_t i = 0; i < join.keys_right.size() && !found; ++i) {
                  auto left = build_root.lineage.find(join.keys_left[i]);
                  auto right = probe.lineage.find(join.keys_right[i]);
                  found = left != build_root.lineage.end() && right != probe.lineage.end() && left->second.node == build_node &&
                     left->second.column == ref_column && right->second.node == node && right->second.column == column;
                  used[i] = used[i] || found;
               }
               all = found;
            }
            if (all) {
               covered = used;
               return target;
            }
         }
      }
      return nullptr;
   }

   /// OpEstimate::table_bytes of a hash table with `rows` rows of `row_bytes`.
   static double tableBytes(double rows, size_t row_bytes) {
      return std::exp2(std::ceil(std::log2(std::max(2.0, 2 * rows)))) * static_cast<double>(row_bytes + 1);
   }

   Batch evalJoin(const Join& join, const Context& ctx, bool record) {
      const RelAlgOp& build_op = *join.getChildren()[0];
      Batch batch = eval(*join.getChildren()[1], ctx, record);
      // The build side on its own sample: its rows, and where its keys come from.
      const Batch& build_root = evalRoot(build_op);
      OpEstimate est;
      est.rows_in = batch.rows;
      est.table_bytes = tableBytes(build_root.rows, join.key_size_left + join.payload_size_left);
      est.build_rows = build_root.rows;
      const size_t keys = join.keys_right.size();
      if (join.type == JoinType::Anti) {
         // Term project. Containment: a probe row finds its key with probability distinct build keys / distinct
         // values of the key; the rows that do not find it pass. The build keys may repeat.
         double domain = 1;
         double build_keys = 1;
         for (size_t j = 0; j < keys && domain > 0; ++j) {
            auto left = build_root.lineage.find(join.keys_left[j]);
            auto right = batch.lineage.find(join.keys_right[j]);
            const double left_values = left == build_root.lineage.end() ? 0.0 : distinct(left->second);
            build_keys *= left_values;
            domain *= std::max(left_values, right == batch.lineage.end() ? 0.0 : distinct(right->second));
         }
         if (domain > 0) {
            const double pass = 1.0 - std::min(1.0, std::min(build_root.rows, build_keys) / domain);
            for (size_t k = 0; k < batch.size(); ++k) {
               (*batch.weight)[k] *= pass;
            }
            batch.rows *= pass;
            est.known = true;
            est.match = pass;
         }
         // The outputs of the build keys hold the probe keys.
         auto left_out = join.keys_left_out.begin();
         for (const IU* key : join.keys_right) {
            batch.alias(batch, key, &*left_out++);
         }
      } else if (join.type != JoinType::LeftOuter) {
         std::vector<bool> covered;
         const RelationSample* target = batch.sampled ? referencedSample(join, batch, build_root, covered) : nullptr;
         if (target) {
            // The build side's plan on the rows the probe rows reference.
            Batch build = eval(build_op, Context{target, ctx.scale, ctx.run_length}, false);
            for (size_t j = 0; j < keys; ++j) {
               if (covered[j]) {
                  continue;
               }
               // A further key: an equality between a probe and a build value.
               auto left = build.numbers.find(join.keys_left[j]);
               auto right = batch.numbers.find(join.keys_right[j]);
               if (left == build.numbers.end() || right == batch.numbers.end() || build.dictionaries.count(join.keys_left[j])) {
                  // Not in the sample, or strings of two dictionaries.
                  continue;
               }
               for (size_t k = 0; k < batch.size(); ++k) {
                  if ((*left->second)[k] != (*right->second)[k]) {
                     (*build.weight)[k] = 0;
                  }
               }
            }
            for (size_t k = 0; k < batch.size(); ++k) {
               (*batch.weight)[k] *= (*build.weight)[k];
            }
            auto left_out = join.keys_left_out.begin();
            for (const IU* key : join.keys_left) {
               batch.alias(build, key, &*left_out++);
            }
            left_out = join.payload_left_out.begin();
            for (const IU* payload : join.payload_left) {
               batch.alias(build, payload, &*left_out++);
            }
            batch.rows = batch.sampledRows(ctx.scale);
            est.known = true;
         } else {
            // Containment: a probe row matches with probability build rows / distinct values of the key.
            double domain = 1;
            for (size_t j = 0; j < keys && domain > 0; ++j) {
               auto left = build_root.lineage.find(join.keys_left[j]);
               auto right = batch.lineage.find(join.keys_right[j]);
               const double values = std::max(left == build_root.lineage.end() ? 0.0 : distinct(left->second), right == batch.lineage.end() ? 0.0 : distinct(right->second));
               domain *= values;
            }
            if (domain > 0) {
               const double match = std::min(1.0, build_root.rows / domain);
               for (size_t k = 0; k < batch.size(); ++k) {
                  (*batch.weight)[k] *= match;
               }
               batch.rows *= match;
               est.known = true;
            }
         }
         if (est.known && est.rows_in > 0) {
            est.match = std::min(1.0, batch.rows / est.rows_in);
         }
         if (est.known && join.type == JoinType::LeftSemi && batch.rows > 0 && build_root.rows > 0) {
            // Every build row is produced once, by its first matching probe row: the distinct build rows hit by
            // `batch.rows` matching probe rows.
            const double produced = build_root.rows * -std::expm1(-batch.rows / build_root.rows);
            const double first = produced / batch.rows;
            for (size_t k = 0; k < batch.size(); ++k) {
               (*batch.weight)[k] *= first;
            }
            batch.rows = produced;
         }
      }
      if (join.type == JoinType::LeftOuter) {
         // Term project (TPC-H 22 queries): every build row comes out, with a probe row here or alone in the
         // continuation. The outputs of the build keys take every value of the build keys.
         auto left_out = join.keys_left_out.begin();
         for (const IU* key : join.keys_left) {
            if (auto it = build_root.lineage.find(key); it != build_root.lineage.end()) {
               batch.lineage[&*left_out] = it->second;
            }
            ++left_out;
         }
      }
      if (join.type != JoinType::LeftSemi) {
         auto right_out = join.keys_right_out.begin();
         for (const IU* key : join.keys_right) {
            batch.alias(batch, key, &*right_out++);
         }
         right_out = join.payload_right_out.begin();
         for (const IU* payload : join.payload_right) {
            batch.alias(batch, payload, &*right_out++);
         }
      }
      est.rows_out = batch.rows;
      if (record) {
         estimates[&join] = std::move(est);
      }
      return batch;
   }

   Batch evalAggregation(const Aggregation& agg, const Context& ctx, bool record) {
      const Batch in = eval(*agg.getChildren()[0], ctx, record);
      OpEstimate est;
      est.rows_in = in.rows;
      double groups = in.rows;
      if (agg.group_by.empty()) {
         groups = 1;
         est.known = true;
      } else {
         // Bounds: the distinct values of the key columns, the key width.
         double product = 1;
         bool sample_keys = in.sampled;
         for (const IU* key : agg.group_by) {
            auto lineage = in.lineage.find(key);
            auto bound = in.value_bounds.find(key);
            const double values = lineage != in.lineage.end() ? distinct(lineage->second) : bound != in.value_bounds.end() ? bound->second : 0.0;
            product = product * values;
            sample_keys = sample_keys && in.numbers.count(key);
         }
         if (product > 0 && product < groups) {
            groups = product;
            est.known = true;
         }
         if (const size_t width_bound = agg.maxGroupsFromKeyWidth(); static_cast<double>(width_bound) < groups) {
            groups = static_cast<double>(width_bound);
            est.known = true;
         }
         if (sample_keys) {
            // Distinct key values of the surviving sample rows, and how many of them occur once. The values of a
            // row are hashed into one 64 bit key (a string: its dictionary index).
            std::vector<const double*> key_values;
            for (const IU* key : agg.group_by) {
               key_values.push_back(in.numbers.at(key)->data());
            }
            size_t slots = 64;
            while (slots < 2 * in.size()) {
               slots *= 2;
            }
            std::vector<std::pair<uint64_t, uint32_t>> table(slots, {0, 0});
            // Per key: the last window of `chain_window` surviving rows it occurred in (+ 1) and its rows there.
            std::vector<std::pair<uint32_t, uint32_t>> in_window(slots, {0, 0});
            size_t window_max = 0;
            size_t dominant_rows = 0;
            size_t n = 0;
            size_t distinct_keys = 0;
            size_t once = 0;
            for (size_t k = 0; k < in.size(); ++k) {
               if ((*in.weight)[k] <= 0) {
                  continue;
               }
               uint64_t hash = 0;
               for (const double* values : key_values) {
                  uint64_t bits;
                  std::memcpy(&bits, &values[k], sizeof(bits));
                  hash = (hash ^ bits) * 0x9e3779b97f4a7c15ull;
                  hash ^= hash >> 32;
               }
               // 0 marks an empty slot.
               hash |= 1;
               size_t slot = hash & (slots - 1);
               while (table[slot].first != 0 && table[slot].first != hash) {
                  slot = (slot + 1) & (slots - 1);
               }
               table[slot].first = hash;
               const uint32_t count = ++table[slot].second;
               distinct_keys += count == 1;
               once += count == 1;
               once -= count == 2;
               if (n % chain_window == 0) {
                  dominant_rows += window_max;
                  window_max = 0;
               }
               auto& [window, window_count] = in_window[slot];
               if (window != n / chain_window + 1) {
                  window = n / chain_window + 1;
                  window_count = 0;
               }
               window_max = std::max<size_t>(window_max, ++window_count);
               ++n;
            }
            dominant_rows += window_max;
            if (n > 0) {
               est.dominant = static_cast<double>(dominant_rows) / static_cast<double>(n);
            }
            if (n > 0) {
               // Haas and Stokes' Duj1: D = n d / (n - f1 + f1 n / N) for d distinct values, f1 of them seen once,
               // in n sample rows of N rows.
               const double d = static_cast<double>(distinct_keys);
               const double f1 = static_cast<double>(once);
               const double sampled_rows = static_cast<double>(n);
               const double total = std::max(in.rows, sampled_rows);
               const double scaled = sampled_rows * d / (sampled_rows - f1 + f1 * sampled_rows / total);
               groups = std::min(groups, std::max(d, scaled));
            } else {
               groups = std::min(groups, 1.0);
            }
            est.known = true;
         }
      }
      est.rows_out = groups;
      if (agg.group_by.empty()) {
         est.dominant = 1;
      } else if (est.dominant == 0) {
         // No sample of the keys: independent rows, groups of one size.
         est.dominant = 1 / std::max(1.0, groups);
      }
      // Without keys: the one row of aggregate states.
      est.table_bytes = agg.group_by.empty() ? static_cast<double>(agg.entryBytes()) : tableBytes(groups, agg.entryBytes());
      if (record) {
         estimates[&agg] = std::move(est);
      }
      // The groups are read by another pipeline; their values are not in the sample.
      Batch out;
      out.rows = groups;
      // Term project (TPC-H 22 queries): counts and sums of integers that are not negative. D distinct values of
      // that kind add up to at least D (D - 1) / 2, and all groups together add up to `total`.
      auto result = agg.out_aggregate_ius.begin();
      for (const auto& [code, argument] : agg.out_aggregate_functions) {
         const IU& iu = *result++;
         double total = -1;
         if (code == AggregateFunctions::Opcode::Count) {
            total = in.rows;
         } else if (auto values = in.numbers.find(argument); code == AggregateFunctions::Opcode::Sum && values != in.numbers.end() &&
                    (dynamic_cast<const IR::SignedInt*>(iu.type.get()) || dynamic_cast<const IR::UnsignedInt*>(iu.type.get()))) {
            double sum = 0;
            double weights = 0;
            bool negative = false;
            for (size_t k = 0; k < in.size(); ++k) {
               const double w = (*in.weight)[k];
               const double v = (*values->second)[k];
               sum += w * v;
               weights += w;
               negative |= w > 0 && v < 0;
            }
            if (!negative && weights > 0) {
               total = in.rows * sum / weights;
            }
         }
         if (total >= 0) {
            out.value_bounds[&iu] = std::floor((1 + std::sqrt(1 + 8 * total)) / 2);
         }
      }
      return out;
   }
};

thread_local std::deque<PlanEstimator::Numbers> PlanEstimator::pool;

PlanEstimates estimatePlan(const RelAlgOp& root) {
   PlanEstimator estimator;
   estimator.evalRoot(root);
   return std::move(estimator.estimates);
}

}
