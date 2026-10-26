#ifndef INKFUSE_PROBECUT_H
#define INKFUSE_PROBECUT_H

#include "algebra/Pipeline.h"
#include "algebra/PlanEstimator.h"
#include <cstddef>

namespace inkfuse {

/// Probe cut rule (term project, Step 1). InkFuse's ROF plan cuts the probe of every hash join out of the fused loop
/// (Join.cpp, ROFScopeGuard): JIT | interpreted hash with prefetch, and lookup | JIT. Relaxed Operator Fusion itself
/// installs this boundary only in front of an operator whose data structure is estimated to exceed the cache (Menon
/// et al., PVLDB 11(1), Sect. 4.4), and its evaluation shows the reason: prefetching into a hash table that is in
/// the cache makes the query slower (Sect. 5.3, Q1 in Fig. 10). The execution modes of the term project follow the
/// paper instead of InkFuse's default: the probe of a join stays cut only if the join's hash table is estimated to
/// be larger than the cache (OpEstimate::table_bytes, from the table statistics). The ROF backend keeps every cut.

/// Bytes of the cache a hash table has to exceed for its probe to stay cut. Default: the highest level cache of
/// CPU 0 as sysfs reports it, the cache all workers that share it read the table from. 0 if the size is unknown:
/// every probe then stays cut, as in InkFuse. Tests set it.
size_t& probeCutCacheBytes();

/// Apply the rule to a plan: remove the ROF markers of every probe whose hash table is estimated to fit into
/// probeCutCacheBytes(). Such a probe is compiled into the JIT fragment around it, as in the Fused backend. A probe
/// whose join has no estimate stays cut. Called once per query, before its pipelines are set up: everything that
/// reads the markers then sees the plan that runs.
/// @return the number of probes that are no longer cut.
size_t applyProbeCutRule(PipelineDAG& dag, const PlanEstimates& estimates);

}

#endif //INKFUSE_PROBECUT_H
