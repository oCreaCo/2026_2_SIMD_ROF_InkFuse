#include "algebra/suboperators/aggregation/AggStateMinMax.h"
#include "algebra/CompilationContext.h"
#include "codegen/Statement.h"

namespace inkfuse {

AggStateMinMax::AggStateMinMax(IR::TypeArc type_, bool is_min_)
   : ZeroInitializedAggState(std::move(type_)), is_min(is_min_) {
}

void AggStateMinMax::updateState(IR::FunctionBuilder& builder, const IR::Stmt& ptr, const IR::Stmt& val) const {
   auto value = [&]() {
      return IR::DerefExpr::build(IR::CastExpr::build(IR::VarRefExpr::build(ptr), IR::Pointer::build(type)));
   };
   auto seen = [&]() {
      auto seen_ptr = IR::ArithmeticExpr::build(IR::VarRefExpr::build(ptr), IR::ConstExpr::build(IR::UI<2>::build(seen_offset)), IR::ArithmeticExpr::Opcode::Add);
      return IR::DerefExpr::build(IR::CastExpr::build(std::move(seen_ptr), IR::Pointer::build(IR::SignedInt::build(8))));
   };
   // if (seen == 0 || val < value) value = val; (min)
   auto first = IR::ArithmeticExpr::build(seen(), IR::ConstExpr::build(IR::SI<8>::build(0)), IR::ArithmeticExpr::Opcode::Eq);
   auto better = IR::ArithmeticExpr::build(IR::VarRefExpr::build(val), value(), is_min ? IR::ArithmeticExpr::Opcode::Less : IR::ArithmeticExpr::Opcode::Greater);
   {
      auto if_first_or_better = builder.buildIf(IR::ArithmeticExpr::build(std::move(first), std::move(better), IR::ArithmeticExpr::Opcode::Or));
      builder.appendStmt(IR::AssignmentStmt::build(value(), IR::VarRefExpr::build(val)));
      if_first_or_better.End();
   }
   // seen = 1;
   builder.appendStmt(IR::AssignmentStmt::build(seen(), IR::ConstExpr::build(IR::SI<8>::build(1))));
}

size_t AggStateMinMax::getStateSize() const {
   return 16;
}

std::string AggStateMinMax::id() const {
   return (is_min ? "agg_state_min_" : "agg_state_max_") + type->id();
}

}
