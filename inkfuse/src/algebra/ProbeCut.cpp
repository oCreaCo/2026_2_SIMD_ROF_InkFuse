#include "algebra/ProbeCut.h"
#include "algebra/suboperators/Suboperator.h"
#include <fstream>
#include <string>

namespace inkfuse {

namespace {

using ROFStrategy = Suboperator::OptimizationProperties::ROFStrategy;

/// Bytes of the highest level cache of CPU 0, 0 if sysfs does not have it. Not sysconf(_SC_LEVEL3_CACHE_SIZE):
/// on the AMD CPU of the measurements glibc returns the L3 caches of the whole package (256 MiB instead of the
/// 16 MiB eight cores share).
size_t lastLevelCacheBytes() {
   size_t bytes = 0;
   int highest = 0;
   for (size_t index = 0;; ++index) {
      const std::string dir = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(index) + "/";
      std::ifstream level_file(dir + "level");
      std::ifstream size_file(dir + "size");
      int level = 0;
      size_t size = 0;
      if (!(level_file >> level) || !(size_file >> size)) {
         return bytes;
      }
      // "16384K"
      char unit = 0;
      size_file >> unit;
      if (level > highest) {
         highest = level;
         bytes = size << (unit == 'K' ? 10 : unit == 'M' ? 20 : unit == 'G' ? 30 : 0);
      }
   }
}

}

size_t& probeCutCacheBytes() {
   static size_t bytes = lastLevelCacheBytes();
   return bytes;
}

size_t applyProbeCutRule(PipelineDAG& dag, const PlanEstimates& estimates) {
   const double cache = static_cast<double>(probeCutCacheBytes());
   size_t removed = 0;
   for (const auto& pipe : dag.getPipelines()) {
      // Inside a ROF interval whose markers are removed.
      bool remove = false;
      for (const auto& subop : pipe->getSubops()) {
         const ROFStrategy strategy = subop->getOptimizationProperties().rof_strategy;
         if (strategy == ROFStrategy::BeginVectorized) {
            const auto est = estimates.find(subop->getSourceOp());
            remove = est != estimates.end() && est->second.table_bytes > 0 && est->second.table_bytes <= cache;
            removed += remove;
         }
         if (remove && (strategy == ROFStrategy::BeginVectorized || strategy == ROFStrategy::EndVectorized)) {
            subop->setROFStrategy(ROFStrategy::Default);
         }
         if (strategy == ROFStrategy::EndVectorized) {
            remove = false;
         }
      }
   }
   return removed;
}

}
