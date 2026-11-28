#ifndef INKFUSE_COMPILATIONCONTEXT_H
#define INKFUSE_COMPILATIONCONTEXT_H

#include "algebra/Pipeline.h"
#include "codegen/IR.h"
#include "codegen/Value.h"
#include "exec/FuseChunk.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>

namespace inkfuse {

struct Suboperator;

/// Hints that can be used during the code generation to generate more optimized
/// code. Examples:
///
/// When we are generating `OperatorFusing` code, we do not issue prefetch instructions.
/// These are exclusively used in the vectorized backends to issue independent loads
/// and hide cache miss latency for followup operators.
struct OptimizationHints {
   enum class CodegenMode {
      OperatorFusing,
      Vectorized,
   };

   CodegenMode mode = CodegenMode::OperatorFusing;

   /// FuseChunkSinks count rows in a local variable and write the size back after the loop,
   /// instead of incrementing the column size through a pointer for every row. The pointer
   /// increment may alias the output buffers and blocks auto-vectorization.
   /// Only enabled for the JIT fragments of the ROFSimd / HybridROFSimd modes (term project, Step 2a).
   bool sink_local_counter = false;

   /// The driving loop gets `#pragma clang loop vectorize(enable)`. Clang keeps its runtime alias checks
   /// but ignores their count limit. Only enabled for the predicate fragment cut by the SIMD split pass.
   bool force_vectorize_loop = false;

   /// The C backend lowers the driving loop to AVX-512 intrinsics if every statement in it is supported
   /// (term project, Step 2b). Only enabled for the predicate fragment cut by the SIMD split pass.
   bool explicit_simd_loop = false;
   /// SIMD aggregation (term project, Phase 9): the C backend lowers a driving loop that ends in a simple-key
   /// hash aggregation to AVX-512 with up to this many groups in registers (0: off). Set from the estimated
   /// group count for the JIT fragments of the ROFSimd mode (simdAggGroups).
   size_t simd_agg_groups = 0;
};

/// Context for compiling a single pipeline.
struct CompilationContext {
   /// Set up a compilation context for generating code for a full given pipeline.
   CompilationContext(std::string program_name, const Pipeline& pipeline_, OptimizationHints hints_ = OptimizationHints{});
   /// Set up a compilation context which will generate the code within a specific IR program for the full pipeline.
   CompilationContext(IR::ProgramArc program_, std::string fct_name_, const Pipeline& pipeline_, OptimizationHints hints_ = OptimizationHints{});

   /// Compile the code for this context.
   void compile();

   /// Notify the compilation context that the IUs of a given sub-operator are ready to be consumed.
   void notifyIUsReady(Suboperator& op);
   /// Request a specific IU.
   void requestIU(Suboperator& op, const IU& iu);
   /// Notify that one of the operators closed.
   void notifyOpClosed(Suboperator& op);

   /// Declare an IU within the context of the given suboperator.
   void declareIU(const IU& iu, const IR::Stmt& stmt);
   /// Get a unique IU identifier for a producing operator.
   std::string buildIUIdentifier(const IU& iu);
   /// Get an IU declaration.
   const IR::Stmt& getIUDeclaration(const IU& iu);

   /// Access the local state of the given sub-operator. Returns a void pointer.
   IR::ExprPtr accessGlobalState(const Suboperator& op) const;
   /// Get a function from the inkfuse runtime.
   IR::FunctionArc getRuntimeFunction(std::string_view name) const;

   /// Get the current function builder.
   const IR::Program& getProgram();
   IR::FunctionBuilder& getFctBuilder();

   /// Get the optimization hints for the generated program.
   const OptimizationHints& getOptimizationHints() const;

   /// Add a statement that runs once after the pipeline loop, right before the function returns.
   /// Used by FuseChunkSinks with `sink_local_counter` to write their row count back.
   void appendEpilogue(IR::StmtPtr stmt);

   private:
   static IR::FunctionBuilder createFctBuilder(IR::IRBuilder& program, std::string fct_name);

   struct Builder {
      Builder(IR::Program& program, std::string fct_name);

      IR::IRBuilder ir_builder;
      IR::FunctionBuilder fct_builder;
   };

   struct NodeProperties {
      /// How many of the children IUs were serviced already?
      size_t serviced_requests = 0;
      /// How many requests for this operator's IUs were there?
      size_t upstream_requests = 0;
   };

   /// The pipeline in whose context we generate the code.
   const Pipeline& pipeline;
   /// The function name.
   const std::string fct_name;
   /// The backing IR program.
   IR::ProgramArc program;
   /// Optimization hints that can be used during code generation.
   OptimizationHints optimization_hints;
   /// The function builder for the generated code.
   std::optional<Builder> builder;
   /// Which sub-operators were computed already? Needed to prevent double-computation in DAGs.
   std::set<const Suboperator*> computed;
   /// Properties of the different nodes in the suboperator dag.
   std::unordered_map<Suboperator*, NodeProperties> properties;
   /// The open IU requests which need to be mapped. (from -> to)
   std::unordered_map<Suboperator*, std::pair<Suboperator*, const IU*>> requests;
   /// Suboperators that proruce IUs where there exists no requestor.
   /// These come from suoperators that have only outgoing pseudo IUs.
   std::unordered_set<const Suboperator*> producing_no_request;
   /// IU declarations.
   std::map<const IU*, const IR::Stmt*> iu_declarations;
   /// Statements appended after the pipeline loop (see `appendEpilogue`).
   std::vector<IR::StmtPtr> epilogue;
};

}

#endif //INKFUSE_COMPILATIONCONTEXT_H
