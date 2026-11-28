#ifndef INKFUSE_SIMDLOWERINGC_H
#define INKFUSE_SIMDLOWERINGC_H

#include "codegen/Statement.h"
#include <functional>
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

/// SIMD aggregation (term project, Phase 9): lowers a loop that ends in a simple-key hash aggregation with few groups
/// to an AVX-512 loop that keeps the aggregates of up to `max_groups` groups in registers.
///
/// Supported loop body (everything else makes the lowering fail): the statements of lowerSimdWhile without sink stores and
/// counters, `+ - * /` on doubles and `+ -` on 64-bit integers, and one aggregation of the shape
/// - key stores `*(T*) (scratch + offset) = v` of integer / char / date vectors, at most 8 bytes in total,
/// - `ptr = ht_sk_lookup_or_insert(obj, scratch)` with a loop-invariant `obj`,
/// - state pointers `state = ptr + offset` and updates `*(T*) state = x + *(T*) state` (SUM of a double / 64-bit vector x,
///   COUNT for a constant x), all under the same filter as the key stores.
/// Per 8 rows the packed keys are compared with a dictionary of up to `max_groups` known keys. A matching row is added
/// to its group's accumulator registers (SUM) or counter (COUNT). A batch with a row without a match leaves the hot loop
/// before it updates any register (the hot loop has no calls, so the accumulators stay in registers): the unknown keys join
/// the dictionary if there is room, and all 8 rows run `scalar_row_body`, the original scalar statements of the loop body,
/// which update the hash table directly. After the loop every known group is looked up once and its registers are added
/// to the hash table entry.
/// The dictionary is a thread-local variable of the generated code, i.e. a per-thread cache of the keys of earlier
/// morsels; a group without rows in the morsel is not flushed. The summation order differs from the scalar loop.
/// @param expr_c C code of an IR expression (for `obj`).
/// @return the lines in front of the scalar loop, or nullopt if the body does not match.
std::optional<std::vector<std::string>> lowerSimdAggWhile(const IR::WhileStmt& loop, size_t max_groups, const std::function<std::string(const IR::Expr&)>& expr_c,
                                                          const std::vector<std::string>& scalar_row_body, std::string* failure_reason = nullptr);

/// Preprocessor condition under which the lowered loop is compiled.
extern const char* simd_lowering_guard;

}

#endif //INKFUSE_SIMDLOWERINGC_H
