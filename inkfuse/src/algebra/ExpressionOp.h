#ifndef INKFUSE_EXPRESSIONOP_H
#define INKFUSE_EXPRESSIONOP_H

#include "algebra/RelAlgOp.h"
#include "codegen/Value.h"
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace inkfuse {

/// Relational algebra operator for evaluating a set of expressions.
struct ExpressionOp : public RelAlgOp {
   struct Node {
      virtual ~Node() = default;
      Node(IR::TypeArc output_type_) : output_type(std::move(output_type_)){};

      const IR::TypeArc output_type;
   };

   using NodePtr = std::unique_ptr<Node>;

   /// Reference to a provided IU.
   struct IURefNode : public Node {
      IURefNode(const IU* child_);

      const IU* child;
   };

   /// Single compute node which is part of a larger expression tree.
   struct ComputeNode : public Node {
      /// ExpressionOp types.
      enum class Type {
         Add,
         Cast,
         Subtract,
         Multiply,
         Divide,
         Eq,
         Neq,
         Less,
         And,
         Or,
         LessEqual,
         Greater,
         GreaterEqual,
         Constant,
         StrEquals,
         InList,
         NotLikeTokens,
         // Term project (TPC-H 22 queries). All four take a runtime parameter as first operand.
         /// SQL LIKE with % wildcards. The parameter is the list of the pattern's pieces between the wildcards
         /// (see like_pattern in codegen/backend_c/FunctionsC.cpp).
         Like,
         NotLike,
         /// Does the string start with one of the strings of the parameter list?
         /// substring(x from 1 for n) in (list) for list entries of n characters.
         PrefixInList,
         /// The first n characters of the string as an integer, n is the parameter (int32):
         /// cast(substring(x from 1 for n) as integer).
         PrefixToInt,
         /// A part of a date as int32. The parameter (int32) picks it: 0 year, 1 month, 2 day.
         DatePart,
      };

      // Constructor for regular binary operations.
      ComputeNode(Type code, std::vector<Node*> children);
      // Constructor for cast operations.
      ComputeNode(IR::TypeArc casted, Node* child);
      // Constructor for operation with runtime parameter.
      ComputeNode(Type code, IR::ValuePtr arg_1, Node* arg_2);

      // Which expression?
      Type code;
      // Output IU on this node.
      IU out;
      // Children of this expression. Pointers are useful for DAG-shaped expression trees.
      std::vector<Node*> children;
      // Optional constant second argument if this is turns into a RuntimeExpressionSubop.
      std::optional<IR::ValuePtr> opt_runtime_param;
   };

   ExpressionOp(
      std::vector<std::unique_ptr<RelAlgOp>> children_,
      std::string op_name_,
      std::vector<Node*>
         out_,
      std::vector<NodePtr>
         nodes_);

   static std::unique_ptr<ExpressionOp> build(
      std::vector<std::unique_ptr<RelAlgOp>> children_,
      std::string op_name_,
      std::vector<Node*>
         out_,
      std::vector<NodePtr>
         nodes_);

   void decay(PipelineDAG& dag) const override;

   /// Derive the output type of an expression.
   static IR::TypeArc derive(ComputeNode::Type code, const std::vector<Node*>& nodes);
   /// Derive the output type of an expression.
   static IR::TypeArc derive(ComputeNode::Type code, const std::vector<IR::TypeArc>& types);

   protected:
   /// Helper for decaying the expression DAG without duplicate subops.
   void decayNode(
      Node* node,
      std::unordered_map<Node*, const IU*>& built,
      PipelineDAG& dag) const;

   private:
   friend struct PlanEstimator;
   // Output nodes which actually generate columns.
   std::vector<Node*> out;
   /// Compute nodes which have to be evaluated.
   std::vector<NodePtr> nodes;
};

}

#endif //INKFUSE_EXPRESSIONOP_H
