#include "algebra/SimdSplit.h"
#include "algebra/Aggregation.h"
#include "algebra/Pipeline.h"
#include "algebra/suboperators/ColumnFilter.h"
#include "algebra/suboperators/RuntimeFunctionSubop.h"
#include "algebra/suboperators/expressions/ExpressionSubop.h"
#include "algebra/suboperators/expressions/RuntimeExpressionSubop.h"
#include "algebra/suboperators/row_layout/KeyPackerSubop.h"
#include "algebra/suboperators/sinks/FuseChunkSink.h"
#include "algebra/suboperators/sources/ScratchPadIUProvider.h"
#include "algebra/suboperators/sources/TableScanSource.h"
#include "codegen/Type.h"
#include "exec/MachineProfile.h"
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace inkfuse {

namespace {

using ROFStrategy = Suboperator::OptimizationProperties::ROFStrategy;
using ExprType = ExpressionOp::ComputeNode::Type;

/// Fixed-size scalar types the C compiler can keep in SIMD registers.
bool isSimdType(const IU* iu) {
   const IR::Type* t = iu->type.get();
   return dynamic_cast<const IR::SignedInt*>(t) || dynamic_cast<const IR::UnsignedInt*>(t) ||
      dynamic_cast<const IR::Float*>(t) || dynamic_cast<const IR::Bool*>(t) ||
      dynamic_cast<const IR::Char*>(t) || dynamic_cast<const IR::Date*>(t);
}

bool isPredicateType(ExprType type) {
   switch (type) {
      case ExprType::Eq:
      case ExprType::Neq:
      case ExprType::Less:
      case ExprType::LessEqual:
      case ExprType::Greater:
      case ExprType::GreaterEqual:
      case ExprType::And:
      case ExprType::Or:
         return true;
      default:
         return false;
   }
}

/// Would a cut at `cut` make the boundary sink and a FuseChunkSink after the cut write the same IU column?
/// The boundary sinks write every IU produced before the cut and used after it into its FuseChunk column.
/// A FuseChunkSink after the cut (e.g. of a Print) on such an IU appends to the same column again.
bool sinksBoundaryIU(const Pipeline& pipe, size_t cut) {
   const auto& subops = pipe.getSubops();
   std::unordered_set<const Suboperator*> front;
   for (size_t k = 0; k < cut; ++k) {
      front.insert(subops[k].get());
   }
   for (size_t k = cut; k < subops.size(); ++k) {
      if (!dynamic_cast<const FuseChunkSink*>(subops[k].get())) {
         continue;
      }
      for (const IU* iu : subops[k]->getSourceIUs()) {
         if (front.count(&pipe.getProvider(*iu))) {
            return true;
         }
      }
   }
   return false;
}

/// Is this suboperator a comparison / AND / OR over SIMD-able IUs?
bool isSimdPredicate(const Suboperator& op) {
   std::optional<ExprType> type;
   if (auto expr = dynamic_cast<const ExpressionSubop*>(&op)) {
      type = expr->getType();
   } else if (auto rt_expr = dynamic_cast<const RuntimeExpressionSubop*>(&op)) {
      type = rt_expr->getType();
   }
   if (!type || !isPredicateType(*type)) {
      return false;
   }
   for (const IU* iu : op.getSourceIUs()) {
      if (!isSimdType(iu)) {
         return false;
      }
   }
   for (const IU* iu : op.getIUs()) {
      if (!isSimdType(iu)) {
         return false;
      }
   }
   return true;
}

/// The first ColumnFilterScope behind a prefix of scan IU providers and at least one SIMD-able predicate (§5.2).
std::optional<size_t> findPredicateFilter(const Pipeline& pipe) {
   const auto& subops = pipe.getSubops();
   if (subops.empty() || !dynamic_cast<const TScanDriver*>(subops[0].get())) {
      return std::nullopt;
   }
   size_t num_predicates = 0;
   for (size_t k = 1; k < subops.size(); ++k) {
      const Suboperator& op = *subops[k];
      if (op.getOptimizationProperties().rof_strategy != ROFStrategy::Default) {
         // Reached an existing ROF interval before the first filter.
         return std::nullopt;
      }
      if (dynamic_cast<const ColumnFilterScope*>(&op)) {
         if (num_predicates == 0) {
            return std::nullopt;
         }
         return k;
      }
      if (dynamic_cast<const TScanIUProvider*>(&op)) {
         continue;
      }
      if (!isSimdPredicate(op)) {
         return std::nullopt;
      }
      ++num_predicates;
   }
   return std::nullopt;
}

/// The cut: behind the ColumnFilterLogic suboperators of the scope.
std::optional<size_t> cutAfterFilter(const Pipeline& pipe, size_t scope) {
   const auto& subops = pipe.getSubops();
   size_t cut = scope + 1;
   while (cut < subops.size() && dynamic_cast<const ColumnFilterLogic*>(subops[cut].get())) {
      ++cut;
   }
   if (cut == scope + 1 || cut >= subops.size() || subops[cut]->incomingStrongLinks() ||
       subops[cut - 1]->outgoingStrongLinks() ||
       subops[cut]->getOptimizationProperties().rof_strategy != ROFStrategy::Default) {
      return std::nullopt;
   }
   if (auto rtf = dynamic_cast<const RuntimeFunctionSubop*>(subops[cut].get()); rtf && rtf->fname() == "materialize_tuple") {
      // Pipeline::repipeRequired drops all but the first input IU of a leading materialize_tuple (HACKFIX).
      return std::nullopt;
   }
   if (sinksBoundaryIU(pipe, cut)) {
      return std::nullopt;
   }
   return cut;
}

/// Bytes per row of the IUs produced before `cut` and used at or after it (what the boundary sinks write).
size_t boundaryBytes(const Pipeline& pipe, size_t cut) {
   const auto& subops = pipe.getSubops();
   std::unordered_set<const IU*> produced;
   for (size_t k = 0; k < cut; ++k) {
      produced.insert(subops[k]->getIUs().begin(), subops[k]->getIUs().end());
   }
   std::unordered_set<const IU*> crossing;
   for (size_t k = cut; k < subops.size(); ++k) {
      for (const IU* iu : subops[k]->getSourceIUs()) {
         if (produced.count(iu)) {
            crossing.insert(iu);
         }
      }
   }
   size_t bytes = 0;
   for (const IU* iu : crossing) {
      bytes += iu->type->numBytes();
   }
   return bytes;
}

/// Does the fused loop (up to the next ROF interval or the next filter) pack two or more values into one scratch pad
/// key behind the filter scope `from`? Behind a second filter only the rows passing both filters reach the packers,
/// and their pass rate is not in the statistics: the stall term is then left out (Q19 with the filter split).
bool packsIntoScratchPad(const Pipeline& pipe, size_t from) {
   const auto& subops = pipe.getSubops();
   std::unordered_map<const IU*, size_t> packs;
   for (size_t k = from; k < subops.size(); ++k) {
      if (subops[k]->getOptimizationProperties().rof_strategy == ROFStrategy::BeginVectorized) {
         break;
      }
      if (k > from && dynamic_cast<const ColumnFilterScope*>(subops[k].get())) {
         break;
      }
      if (!dynamic_cast<const KeyPackerSubop*>(subops[k].get())) {
         continue;
      }
      const IU* key = subops[k]->getSourceIUs()[1];
      if (dynamic_cast<const ScratchPadIUProvider*>(&pipe.getProvider(*key)) && ++packs[key] >= 2) {
         return true;
      }
   }
   return false;
}

/// Decide with the cost model whether the legal cut is made (see SimdCutChoice).
std::optional<size_t> chooseCut(const Pipeline& pipe, size_t scope, const PlanEstimates* estimates, SimdCutChoice& c) {
   c.cut = cutAfterFilter(pipe, scope);
   if (c.cut) {
      c.bytes = boundaryBytes(pipe, *c.cut);
   }
   c.multi_pack = packsIntoScratchPad(pipe, scope);
   // The estimates of the relational operator the filter comes from.
   const OpEstimate* stats = nullptr;
   if (estimates) {
      const auto it = estimates->find(pipe.getSubops()[scope]->getSourceOp());
      if (it != estimates->end() && it->second.known && !it->second.branches.empty()) {
         stats = &it->second;
      }
   }
   c.has_stats = stats != nullptr;
   if (!stats) {
      return std::nullopt;
   }
   const MachineProfile& machine = machineProfile();
   const double p = stats->passRate();
   for (const auto& branch : stats->branches) {
      c.s_fused += machine.branch_miss_cycles * branch.reach * machine.branchMissRate(branch.pass, branch.transitions);
   }
   c.h = c.multi_pack ? p * machine.stlf_cycles_per_passing_row : 0.0;
   const double fused = std::max(c.h, c.s_fused);
   if (c.cut) {
      c.gain = fused - c.h - machine.boundary_cycles_per_byte * p * c.bytes;
      if (*c.gain > SimdCutChoice::min_gain) {
         c.chosen = c.cut;
      }
   }
   return c.chosen;
}

}

SimdSplitConfig& simdSplitConfig() {
   static SimdSplitConfig config;
   return config;
}

size_t simdAggGroups(const Pipeline& pipe, const PlanEstimates* estimates) {
   const auto& subops = pipe.getSubops();
   // The aggregation's suboperators end the pipeline that feeds it.
   const auto* agg = subops.empty() ? nullptr : dynamic_cast<const Aggregation*>(subops.back()->getSourceOp());
   if (!agg || !estimates || agg->simpleKeyBytes() == 0 || agg->simpleKeyBytes() > 8) {
      return 0;
   }
   const auto it = estimates->find(agg);
   if (it == estimates->end() || !it->second.known) {
      return 0;
   }
   const double groups = std::ceil(it->second.rows_out);
   return groups <= static_cast<double>(simdSplitConfig().simd_agg_max_groups) ? static_cast<size_t>(groups) : 0;
}

std::optional<size_t> simdSplitCut(const Pipeline& pipe, const PlanEstimates* estimates, SimdCutChoice* choice) {
   // Decided before: the marked suboperator is no legal cut of a second choice, which would find none or another.
   const auto& subops = pipe.getSubops();
   for (size_t k = 0; k < subops.size(); ++k) {
      if (subops[k]->getOptimizationProperties().rof_strategy == ROFStrategy::SplitJIT) {
         return k;
      }
   }
   const auto scope = findPredicateFilter(pipe);
   if (!scope) {
      return std::nullopt;
   }
   SimdCutChoice c;
   const auto cut = chooseCut(pipe, *scope, estimates, c);
   if (choice) {
      *choice = c;
   }
   return cut;
}

std::optional<size_t> markSimdSplit(Pipeline& pipe, const PlanEstimates* estimates, SimdCutChoice* choice) {
   const auto cut = simdSplitCut(pipe, estimates, choice);
   if (cut) {
      pipe.getSubops()[*cut]->setROFStrategy(ROFStrategy::SplitJIT);
   }
   return cut;
}

}
