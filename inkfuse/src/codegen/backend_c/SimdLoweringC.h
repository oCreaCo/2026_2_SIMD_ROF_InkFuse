#ifndef INKFUSE_SIMDLOWERINGC_H
#define INKFUSE_SIMDLOWERINGC_H

#include "codegen/Statement.h"
#include <optional>
#include <string>
#include <vector>

namespace inkfuse {

/// Term project, Step 2b: explicit SIMD code generation for the predicate fragment of the SIMD split.
///
/// Lowers a scan loop `while (idx < end) { ... idx = idx + 1; }` to an AVX-512 loop that processes
/// 8 rows per iteration. The C backend emits it in front of the scalar loop, which then handles the
/// remaining < 8 rows (and all rows if the target has no AVX-512).
///
/// Supported loop body statements (everything else makes the lowering fail):
/// - declarations of fixed-size numeric, date, char and bool variables, and strings (copied as pointers),
/// - column loads `x = *(ptr + idx)`,
/// - comparisons against loop variables, loop-invariant variables or constants, AND / OR of bools,
/// - copies `y = x` (ColumnFilterLogic),
/// - one level of `if (bool) { ... }` without else (a filter),
/// - inside the filter: sink stores `*(raw + count) = x` followed by `count = count + 1` (FuseChunkSink with local
///   counter). They become compaction: the predicate fragment ends behind the filter and only writes passing rows.
/// - the final `idx = idx + 1`.
///
/// Compaction compresses into a register and stores the full vector. The full store writes up to 8 elements
/// behind the compacted rows. That stays inside the sink buffer: the sink count starts at 0 for every morsel
/// (PipelineExecutor::cleanUp), never exceeds the rows read so far, the vector loop only runs while 8 rows remain,
/// and a table scan morsel has at most DEFAULT_CHUNK_SIZE rows = the buffer capacity.
/// @param failure_reason set to the first unsupported construct if the lowering fails.
/// @return the lines of the vector loop, or nullopt if a statement is not supported.
std::optional<std::vector<std::string>> lowerSimdWhile(const IR::WhileStmt& loop, std::string* failure_reason = nullptr);

/// Preprocessor condition under which the lowered loop is compiled.
extern const char* simd_lowering_guard;

}

#endif //INKFUSE_SIMDLOWERINGC_H
