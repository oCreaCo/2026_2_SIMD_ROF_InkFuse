// Term project, Phase 3: dump the suboperator DAG of TPC-H pipelines and simulate JIT | JIT cuts.
// Does not execute anything. For every pipeline it prints the suboperators with their strong links
// and ROF strategy. For every cut k (default: before each ColumnFilterScope and right after its
// ColumnFilterLogics) it repipes [0, k[ and [k, n[ with `repipeRequired`, the same call the ROF
// backend uses, prints the boundary IUs and writes the generated C of both fragments.
#include "algebra/CompilationContext.h"
#include "algebra/Pipeline.h"
#include "algebra/suboperators/ColumnFilter.h"
#include "algebra/suboperators/sinks/FuseChunkSink.h"
#include "codegen/backend_c/BackendC.h"
#include "common/TPCH.h"
#include "exec/PipelineExecutor.h"
#include "gflags/gflags.h"
#include <cxxabi.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>

DEFINE_string(queries, "q6,q19", "comma separated TPC-H queries");
DEFINE_string(out, "plan_dump", "output directory for the generated C fragments");

namespace {

using namespace inkfuse;
using ROFStrategy = Suboperator::OptimizationProperties::ROFStrategy;

const std::map<std::string, decltype(tpch::q1)*> queries = {
   {"q1", tpch::q1}, {"q3", tpch::q3}, {"q4", tpch::q4}, {"q5", tpch::q5}, {"q6", tpch::q6},
   {"q13", tpch::q13}, {"q14", tpch::q14}, {"q19", tpch::q19}, {"q_bigjoin", tpch::q_bigjoin},
   {"q10", tpch::q10}, {"q11", tpch::q11}, {"q12", tpch::q12}, {"q17", tpch::q17},
   {"q2", tpch::q2}, {"q7", tpch::q7}, {"q8", tpch::q8}, {"q9", tpch::q9}, {"q15", tpch::q15},
   {"q16", tpch::q16}, {"q20", tpch::q20}, {"q21", tpch::q21}, {"q22", tpch::q22}};

std::string className(const Suboperator& op) {
   int status = 0;
   char* name = abi::__cxa_demangle(typeid(op).name(), nullptr, nullptr, &status);
   std::string res = status == 0 ? name : typeid(op).name();
   free(name);
   return res.substr(res.rfind("::") == std::string::npos ? 0 : res.rfind("::") + 2);
}

/// Stable short names for IUs: the IU name if it has one, otherwise iu<N> in order of appearance.
std::map<const IU*, std::string> names;

std::string iuName(const IU* iu) {
   if (!names.count(iu)) {
      const std::string fresh = iu->name.empty() ? "iu" + std::to_string(names.size()) : iu->name;
      names[iu] = fresh;
   }
   return names[iu];
}

std::string iuDesc(const IU* iu) {
   return iuName(iu) + ":" + iu->type->id() + "(" + std::to_string(iu->type->numBytes()) + "B)";
}

const char* rofName(ROFStrategy s) {
   switch (s) {
      case ROFStrategy::Default: return "";
      case ROFStrategy::BeginVectorized: return "BeginVec";
      case ROFStrategy::EndVectorized: return "EndVec";
   }
   return "?";
}

void printSubops(const Pipeline& pipe, const std::string& indent) {
   const auto& subops = pipe.getSubops();
   for (size_t k = 0; k < subops.size(); ++k) {
      const auto& op = *subops[k];
      std::cout << indent << k << "\t" << className(op) << "\t" << op.id()
                << "\tstrong_in=" << op.incomingStrongLinks() << " strong_out=" << op.outgoingStrongLinks()
                << "\trof=" << rofName(op.getOptimizationProperties().rof_strategy) << "\tin=[";
      for (auto iu : op.getSourceIUs()) std::cout << iuDesc(iu) << " ";
      std::cout << "]\tout=[";
      for (auto iu : op.getIUs()) std::cout << iuDesc(iu) << " ";
      std::cout << "]\n";
   }
}

/// Repipe [start, end[ like the ROF backend, print it and dump its C code.
void dumpFragment(const Pipeline& pipe, size_t start, size_t end, const std::string& name) {
   auto frag = pipe.repipeRequired(start, end);
   size_t sink_bytes = 0;
   std::cout << "    fragment [" << start << "," << end << "[ -> " << name << ".c\n";
   printSubops(*frag, "      ");
   for (const auto& op : frag->getSubops()) {
      if (dynamic_cast<const FuseChunkSink*>(op.get())) sink_bytes += op->getSourceIUs()[0]->type->numBytes();
   }
   std::cout << "      materialized bytes per row (FuseChunkSinks): " << sink_bytes << "\n";
   // Codegen aborts the process (uncatchable) if an input IU has no provider, so check first.
   bool complete = true;
   for (const auto& op : frag->getSubops()) {
      for (auto iu : op->getSourceIUs()) {
         if (!frag->tryGetProvider(*iu)) {
            std::cout << "      MISSING PROVIDER: " << op->id() << " needs " << iuDesc(iu) << "\n";
            complete = false;
         }
      }
   }
   if (!complete) {
      std::cout << "      CODEGEN SKIPPED\n";
      return;
   }
   BackendC backend;
   CompilationContext comp(name, *frag);
   comp.compile();
   auto program = backend.generate(comp.getProgram());
   program->dump();
   std::filesystem::copy_file("/tmp/" + name + ".c", FLAGS_out + "/" + name + ".c", std::filesystem::copy_options::overwrite_existing);
}

}

int main(int argc, char* argv[]) {
   gflags::ParseCommandLineFlags(&argc, &argv, true);
   std::filesystem::create_directories(FLAGS_out);
   auto schema = tpch::getTPCHSchema();
   std::stringstream qs(FLAGS_queries);
   std::string q;
   while (std::getline(qs, q, ',')) {
      names.clear();
      auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(queries.at(q)(schema));
      const auto& pipes = control_block->dag.getPipelines();
      for (size_t p = 0; p < pipes.size(); ++p) {
         const auto& pipe = *pipes[p];
         std::cout << "== " << q << " pipeline " << p << " (" << pipe.getSubops().size() << " suboperators)\n";
         printSubops(pipe, "  ");
         // Candidate cuts: before every ColumnFilterScope (A) and after its ColumnFilterLogics (B).
         const auto& subops = pipe.getSubops();
         for (size_t k = 0; k < subops.size(); ++k) {
            if (!dynamic_cast<const ColumnFilterScope*>(subops[k].get())) continue;
            size_t b = k + 1;
            while (b < subops.size() && dynamic_cast<const ColumnFilterLogic*>(subops[b].get())) ++b;
            for (auto [label, cut] : {std::pair{"A", k}, std::pair{"B", b}}) {
               if (cut == 0 || cut >= subops.size()) continue;
               const std::string base = "plandump_" + q + "_p" + std::to_string(p) + "_cut" + label + std::to_string(cut);
               std::cout << "  -- cut " << label << " at " << cut << " (scope at " << k << ")\n";
               dumpFragment(pipe, 0, cut, base + "_a");
               dumpFragment(pipe, cut, subops.size(), base + "_b");
            }
         }
      }
   }
   return 0;
}
