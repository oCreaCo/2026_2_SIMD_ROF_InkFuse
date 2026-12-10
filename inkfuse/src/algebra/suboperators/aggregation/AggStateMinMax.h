#ifndef INKFUSE_AGGSTATEMINMAX_H
#define INKFUSE_AGGSTATEMINMAX_H

#include "algebra/suboperators/aggregation/AggState.h"

namespace inkfuse {

/// Min / max state for aggregates (term project, TPC-H Q2, Q15, Q21), same return type as the type being aggregated.
/// 16 bytes: the value, then a 64 bit flag that is set once the group has seen a row. With the flag the state
/// works on zero-initialized memory like the other states, and the result is read like a sum (AggComputeUnpack).
struct AggStateMinMax : public ZeroInitializedAggState {
   AggStateMinMax(IR::TypeArc type_, bool is_min_);

   void updateState(IR::FunctionBuilder& builder, const IR::Stmt& ptr, const IR::Stmt& val) const override;

   size_t getStateSize() const override;

   std::string id() const override;

   /// Offset of the flag within the state.
   static constexpr size_t seen_offset = 8;

   private:
   bool is_min;
};

}

#endif //INKFUSE_AGGSTATEMINMAX_H
