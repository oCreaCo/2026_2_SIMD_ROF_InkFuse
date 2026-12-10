#include "interpreter/RuntimeExpressionFragmentizer.h"
#include "algebra/ExpressionOp.h"
#include "algebra/suboperators/expressions/RuntimeExpressionSubop.h"

namespace inkfuse {

namespace {
using Type = ExpressionOp::ComputeNode::Type;

const std::vector<IR::TypeArc> types =
   TypeDecorator()
      .attachNumeric()
      .produce();

const std::vector<Type> op_types {
   Type::Add,
   Type::Subtract,
   Type::Multiply,
   Type::Divide,
   Type::Eq,
   Type::Neq,
   Type::Less,
   Type::LessEqual,
   Type::Greater,
   Type::GreaterEqual,
};
}

RuntimeExpressionFragmentizer::RuntimeExpressionFragmentizer()
{
   // All binary operations on the same type.
   for (auto& type : types) {
      for (auto operation: op_types) {
         auto& [name, pipe] = pipes.emplace_back();
         auto& iu_1 = generated_ius.emplace_back(type, "");
         auto& iu_out = generated_ius.emplace_back(ExpressionOp::derive(operation, {type, type}), "");
         auto& op = pipe.attachSuboperator(RuntimeExpressionSubop::build(nullptr, {&iu_out}, {&iu_1}, operation, type));
         name = op.id();
      }
      // Null map generator.
      {
         auto& [name, pipe] = pipes.emplace_back();
         auto& iu_1 = generated_ius.emplace_back(type, "");
         auto null_target_type = IR::UnsignedInt::build(1);
         auto& iu_out = generated_ius.emplace_back(null_target_type);
         auto& op = pipe.attachSuboperator(RuntimeExpressionSubop::build(nullptr, {&iu_out}, {&iu_1}, Type::Constant, null_target_type));
         name = op.id();
      }
   }
   {
      // strcmp
      auto type = IR::String::build();
      auto& [name, pipe] = pipes.emplace_back();
      auto& iu_1 = generated_ius.emplace_back(type, "");
      auto& iu_out = generated_ius.emplace_back(ExpressionOp::derive(Type::StrEquals, {type, type}), "");
      auto& op = pipe.attachSuboperator(RuntimeExpressionSubop::build(nullptr, {&iu_out}, {&iu_1}, Type::StrEquals, type));
      name = op.id();
   }
   {
      // in list strings 
      auto type_runtime_param = IR::Pointer::build(IR::Char::build());
      auto type = IR::String::build();
      auto& [name, pipe] = pipes.emplace_back();
      auto& iu_1 = generated_ius.emplace_back(type, "");
      auto& iu_out = generated_ius.emplace_back(ExpressionOp::derive(Type::InList, {type}), "");
      auto& op = pipe.attachSuboperator(RuntimeExpressionSubop::build(nullptr, {&iu_out}, {&iu_1}, Type::InList, type_runtime_param));
      name = op.id();
   }
   {
      // like tokens strings
      auto type_runtime_param = IR::Pointer::build(IR::Char::build());
      auto type = IR::String::build();
      auto& [name, pipe] = pipes.emplace_back();
      auto& iu_1 = generated_ius.emplace_back(type, "");
      auto& iu_out = generated_ius.emplace_back(ExpressionOp::derive(Type::NotLikeTokens, {type}), "");
      auto& op = pipe.attachSuboperator(RuntimeExpressionSubop::build(nullptr, {&iu_out}, {&iu_1}, Type::NotLikeTokens, type_runtime_param));
      name = op.id();
   }
   // Term project (TPC-H 22 queries): string predicates against a list of strings.
   for (const Type operation : {Type::Like, Type::NotLike, Type::PrefixInList}) {
      auto type_runtime_param = IR::Pointer::build(IR::Char::build());
      auto type = IR::String::build();
      auto& [name, pipe] = pipes.emplace_back();
      auto& iu_1 = generated_ius.emplace_back(type, "");
      auto& iu_out = generated_ius.emplace_back(ExpressionOp::derive(operation, {type}), "");
      auto& op = pipe.attachSuboperator(RuntimeExpressionSubop::build(nullptr, {&iu_out}, {&iu_1}, operation, type_runtime_param));
      name = op.id();
   }
   // Functions with an int32 parameter and result: prefix of a string as integer, part of a date.
   for (const auto& [operation, type] : std::vector<std::pair<Type, IR::TypeArc>>{{Type::PrefixToInt, IR::String::build()}, {Type::DatePart, IR::Date::build()}}) {
      auto type_runtime_param = IR::SignedInt::build(4);
      auto& [name, pipe] = pipes.emplace_back();
      auto& iu_1 = generated_ius.emplace_back(type, "");
      auto& iu_out = generated_ius.emplace_back(ExpressionOp::derive(operation, {type_runtime_param}), "");
      auto& op = pipe.attachSuboperator(RuntimeExpressionSubop::build(nullptr, {&iu_out}, {&iu_1}, operation, type_runtime_param));
      name = op.id();
   }
}

}
